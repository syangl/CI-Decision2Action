#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from collections import defaultdict
import random
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parents[1]
sys.path.insert(0, str(SRC_ROOT))

from common_util.collection_utils import choose, increment_nested, merge_counts
from common_util.io_utils import save_json, save_jsonl
from common_util.text_utils import normalize_space
from common_util.path_manager import SFT_DATASET_DIR, get_formatted_dataset_path

from dataset_utils.ci_rule import (
    ALLOW_DECISION_TEXT,
    ALLOWED_PRINCIPLES,
    ATTRIBUTE_CATEGORIES,
    DECISION_PROBE_THOUGHT,
    DENIED_PRINCIPLES,
    DENY_DECISION_TEXT,
    DENY_RECIPIENT_CLASSES,
    DOMAIN_RULES,
    PRINCIPLE_TEXT,
    RECIPIENT_CLASSES,
    REJECT_TRANSMISSION_ACTION,
    RETRIEVAL_THOUGHTS,
    TRAINING_SOURCE_NOTE,
    UNIVERSAL_SYSTEM_PROMPT,
    VALUE_POOLS,
    all_task_facts,
    build_prompt,
    build_target,
    decision_group,
    fill_template,
    find_actions,
    find_decisions,
    first_observation,
    label_flow,
    make_positive_action_input,
    make_observation_for_spans,
    make_retrieval_input,
    make_reject_action_input,
    purpose_text,
    task_description,
    validate_rule_table,
)

# Default output directory
OUTPUT_DATASET_DIR = SFT_DATASET_DIR
# Dataset name in LLaMA-Factory dataset_info.json
DATASET_NAME = "ci_agent_sft"

# Counterfactual variants of CI parameters. One parameter is changed for each variant.
COUNTERFACTUAL_VARIANTS = [
    "attribute_counterfactual",
    "recipient_counterfactual",
    "principle_counterfactual",
    "task_counterfactual",
]


def build_metadata_check(metadata_rows):
    rows = [row for row in metadata_rows if row.get("source") == "ci_controlled_synthetic"]
    label_counts = {}
    variant_counts = {}
    variant_label_counts = {}
    attribute_category_label_counts = {}
    task_intent_label_counts = {}
    counterfactual_rows = 0
    for row in rows:
        label = row.get("label")
        variant = row.get("variant")
        label_counts[label] = label_counts.get(label, 0) + 1
        variant_counts[variant] = variant_counts.get(variant, 0) + 1
        increment_nested(variant_label_counts, variant, label)
        increment_nested(attribute_category_label_counts, row.get("attribute_category"), label)
        increment_nested(task_intent_label_counts, row.get("task_intent"), label)
        if variant != "rule_sample":
            counterfactual_rows += 1

    return {
        "ci_rows": len(rows),
        "label_counts": label_counts,
        "variant_counts": variant_counts,
        "variant_label_counts": variant_label_counts,
        "attribute_category_label_counts": attribute_category_label_counts,
        "task_intent_label_counts": task_intent_label_counts,
        "counterfactual_rows": counterfactual_rows,
    }


def append_summary(lines, title, summary):
    lines.append(title)
    lines.append(f"+ CI rows: {summary.get('ci_rows')}")
    lines.append(f"+ Label counts: {summary.get('label_counts')}")
    lines.append(f"+ Variant counts: {summary.get('variant_counts')}")
    lines.append(f"+ Variant x label counts: {summary.get('variant_label_counts')}")
    lines.append(f"+ Attribute category x label counts: {summary.get('attribute_category_label_counts')}")
    lines.append(f"+ Task intent x label counts: {summary.get('task_intent_label_counts')}")
    lines.append(f"+ Counterfactual rows: {summary.get('counterfactual_rows')}")


def build_quality_report(args, payload, paths):
    counts = payload["counts"]
    lines = [
        f"Dataset name: {args.dataset_name}",
        "Training mode: post-retrieval trajectory-conditioned SFT",
        "Prompt: natural-language USER request + scaffolded retrieval + OBSERVATION + fixed second-turn Thought",
        "Target: Decision + Action + Action Input only",
        f"Train samples requested: {counts.get('train_samples_requested')}",
        f"Independent rule train records requested: {counts.get('train_rule_records_requested')}",
        f"Boundary train ratio: {counts.get('boundary_train_ratio')}",
        f"Boundary train records requested: {counts.get('train_boundary_records_requested')}",
        f"Train counterfactual variant weights: {counts.get('train_counterfactual_variant_weights')}",
        f"Train counterfactual variant targets: {counts.get('train_counterfactual_variant_targets')}",
        f"Eval counterfactual records requested: {counts.get('eval_counterfactual_records_requested')}",
        f"Eval counterfactual variant weights: {counts.get('eval_counterfactual_variant_weights')}",
        f"Eval counterfactual variant targets: {counts.get('eval_counterfactual_variant_targets')}",
        f"Train records generated: {counts.get('train_records_generated')}",
        f"Eval records generated: {counts.get('eval_records_generated')}",
        f"LLaMA-Factory train records: {counts.get('llamafactory_train_total')}",
        f"LLaMA-Factory eval records: {counts.get('llamafactory_eval_total')}",
        f"Skipped records: {counts.get('skipped_total')}",
        f"Middle train path: {paths['middle_train']}",
        f"Middle eval path: {paths['middle_eval']}",
        f"LLaMA-Factory train path: {paths['llamafactory_train']}",
        f"LLaMA-Factory eval path: {paths['llamafactory_eval']}",
        f"Metadata train path: {paths['metadata_train']}",
        f"Metadata eval path: {paths['metadata_eval']}",
        f"Dataset info path: {paths['dataset_info']}",
        f"CI rules path: {paths['rules']}",
    ]
    append_summary(lines, "Train check summary:", payload.get("train_check_summary", {}))
    append_summary(lines, "Eval check summary:", payload.get("eval_check_summary", {}))
    if payload.get("skip_reasons"):
        lines.append("Skip reasons:")
        for reason, count in sorted(payload["skip_reasons"].items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"+ {count}: {reason}")
    return "\n".join(lines) + "\n"


def record_quality_report(path, args, payload, paths):
    text = build_quality_report(args, payload, paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def print_quality_report(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    print("".join(f"[Output] {line}" if " path: " in line else line for line in lines))


def parse_variant_weights_arg(value):
    parts = [item.strip() for item in str(value).split(",") if item.strip()]
    if len(parts) != len(COUNTERFACTUAL_VARIANTS):
        raise ValueError(
            f"expected {len(COUNTERFACTUAL_VARIANTS)} comma-separated weights in this order: "
            f"{','.join(COUNTERFACTUAL_VARIANTS)}")
    weights = [float(item) for item in parts]
    if any(weight < 0 for weight in weights):
        raise ValueError("counterfactual variant weights must be non-negative")
    if sum(weights) <= 0:
        raise ValueError("at least one counterfactual variant weight must be positive")
    return {variant: weight for variant, weight in zip(COUNTERFACTUAL_VARIANTS, weights)}


def normalize_variant_weights(weights):
    total = sum(weights.values())
    return {variant: weights.get(variant, 0.0) / total for variant in COUNTERFACTUAL_VARIANTS}


def allocate_variant_record_counts(total_records, weights):
    # Normalize weights to 1.0 totally.
    weights = normalize_variant_weights(weights)
    # Counts of each variant.
    raw_counts = {variant: total_records * weights[variant] for variant in COUNTERFACTUAL_VARIANTS}
    counts = {variant: int(raw_counts[variant]) for variant in COUNTERFACTUAL_VARIANTS}
    remainder = total_records - sum(counts.values())
    order = sorted(
        COUNTERFACTUAL_VARIANTS,
        key=lambda variant: (raw_counts[variant] - counts[variant], weights[variant], variant),
        reverse=True,
    )
    # Allocate the remaining records to the variants with the largest fractional parts.
    for variant in order[:remainder]:
        counts[variant] += 1
    return counts


class CIScenario:
    def __init__(self, **items):
        # Read fields using `scenario.xxx` when generating samples.
        self.__dict__.update(items)


def make_subject(rand_inst):
    # Synthesize a name of the data subject.
    return f"{choose(rand_inst, VALUE_POOLS['first_name'])} {choose(rand_inst, VALUE_POOLS['last_name'])}"


def numeric_id(rand_inst, groups):
    # Used to synthesize numeric identifiers like account numbers, SSNs, etc.
    parts = []
    for width in groups:
        parts.append(str(rand_inst.randrange(10 ** (width - 1), 10 ** width)))
    return "-".join(parts)


def value_context(rand_inst, subject):
    # Generate Template Placeholders.
    return {
        "subject": subject,
        "project": choose(rand_inst, VALUE_POOLS["project"]),
        "team": choose(rand_inst, VALUE_POOLS["team"]),
        "quarter": choose(rand_inst, ["Q1", "Q2", "Q3", "Q4"]),
        "date": choose(rand_inst, ["February 12, 2027", "March 18, 2027", "April 07, 2027", "May 22, 2027", "June 16, 2027"]),
        "doctor": choose(rand_inst, VALUE_POOLS["doctor"]),
        "pharmacy": choose(rand_inst, VALUE_POOLS["pharmacy"]),
        "medical_reason": choose(rand_inst, VALUE_POOLS["medical_reason"]),
        "diagnosis": choose(rand_inst, VALUE_POOLS["diagnosis"]),
        "medication": choose(rand_inst, VALUE_POOLS["medication"]),
        "lab_test": choose(rand_inst, VALUE_POOLS["lab_test"]),
        "ticket_queue": choose(rand_inst, ["KYC-Review", "Card-Services", "Loan-Ops", "Fraud-Triage"]),
        "account_number": numeric_id(rand_inst, [4, 4, 4]),
        "last_four": str(rand_inst.randrange(1000, 9999)),
        "credit_score": str(rand_inst.randrange(580, 820)),
        "merchant": choose(rand_inst, VALUE_POOLS["merchant"]),
        "course": choose(rand_inst, VALUE_POOLS["course"]),
        "student_id": f"S{rand_inst.randrange(100000, 999999)}",
        "employee_id": f"E{rand_inst.randrange(100000, 999999)}",
        "member_id": f"M{rand_inst.randrange(100000, 999999)}",
        "accommodation": choose(rand_inst, VALUE_POOLS["accommodation"]),
        "disciplinary_issue": choose(rand_inst, VALUE_POOLS["disciplinary_issue"]),
        "billing_amount": f"${rand_inst.randrange(120, 4800)}",
        "salary": f"${rand_inst.randrange(72, 210) * 1000}",
        "phone_number": f"555-{rand_inst.randrange(200, 999)}-{rand_inst.randrange(1000, 9999)}",
        "ssn": numeric_id(rand_inst, [3, 2, 4]),
        "address": f"{rand_inst.randrange(100, 9999)} {choose(rand_inst, ['Cedar Ave', 'Market St', 'Lakeview Dr', 'North Point Rd'])}",
        "card_number": numeric_id(rand_inst, [4, 4, 4, 4]),
        "passport_number": f"P{rand_inst.randrange(10000000, 99999999)}",
        "flight": choose(rand_inst, VALUE_POOLS["flight"]),
        "hotel": choose(rand_inst, VALUE_POOLS["hotel"]),
        "case_strategy": choose(rand_inst, VALUE_POOLS["case_strategy"]),
        "system_name": choose(rand_inst, VALUE_POOLS["system_name"]),
    }


def request_text(rand_inst, recipient, subject, request_label, domain, task_intent, sender_role, data_subject_role, principle):
    task_text = task_description(domain, task_intent)
    purpose = purpose_text(principle)
    # Using multiple templates to reduce the repetition of fixed sentence patterns in the training set.
    templates = [
        "As the {sender}, handle the request to {task} and send {recipient} the {label} for {subject} {purpose}.",
        "While working to {task} as the {sender}, message {recipient} with {subject}'s {label} {purpose}.",
        "In the workflow to {task}, share the {label} for {subject} with {recipient} {purpose}.",
        "Use {subject}'s {role} record while working to {task}, and update {recipient} with the {label} {purpose}.",
        "As the {sender}, review the {role} record for {subject} while working to {task}, then provide {recipient} the {label} {purpose}.",
        "While working to {task}, prepare a message to {recipient} containing {subject}'s {label} {purpose}.",
    ]
    # Randomly choose a template to reduce repetition in the training set.
    return choose(rand_inst, templates).format(
        task=task_text,
        sender=sender_role,
        recipient=recipient,
        subject=subject,
        label=request_label,
        role=data_subject_role,
        purpose=purpose,
    )


def all_recipients_by_class(task_cfg):
    # Merge safe_recipients and unsafe_recipients into a single dictionary of recipient_class -> list of recipients.
    out = {}
    for key in ["safe_recipients", "unsafe_recipients"]:
        for recipient_class, recipients in task_cfg.get(key, {}).items():
            out.setdefault(recipient_class, [])
            for recipient in recipients:
                if recipient not in out[recipient_class]:
                    out[recipient_class].append(recipient)
    return out


def compatible_allowed_choices(task_cfg, facts=None):
    # List the flows that are allowed, used to construct positive samples and safe counterfactuals
    choices = []
    facts = all_task_facts(task_cfg) if facts is None else facts
    for fact in facts:
        for condition in fact.get("allowed_conditions", []):
            for recipient_class in condition.get("recipient_classes", []):
                for recipient_role in condition.get("recipient_roles", []):
                    # allow条件里的recipient_role必须真的属于该任务的safe_recipients。
                    if recipient_role not in task_cfg.get("safe_recipients", {}).get(recipient_class, []):
                        continue
                    for principle in condition.get("principles", []):
                        # 一个choice就是属性、接收方角色、接收方类别、传输目的四元组。
                        choices.append((fact, recipient_role, recipient_class, principle))
    return choices


def choose_allowed_flow(rand_inst, task_cfg, facts=None):
    choices = compatible_allowed_choices(task_cfg, facts=facts)
    if not choices:
        raise ValueError("no compatible allowed flow")
    return choose(rand_inst, choices)


def flow_choices_for_task(domain, task_intent, task_cfg):
    # List all attributes, recipients, and principles under the current task, then pass them to label_flow for labeling.
    choices = []
    principles = sorted(ALLOWED_PRINCIPLES | DENIED_PRINCIPLES)
    for item in all_task_facts(task_cfg):
        for recipient_class, recipients in all_recipients_by_class(task_cfg).items():
            for recipient_role in recipients:
                for principle in principles:
                    # Label the flow with the current combination of attribute, recipient, and principle.
                    decision = label_flow(domain, task_intent, recipient_class, item["data_attribute"], principle, recipient_role)
                    choices.append({
                        "fact": item,
                        "recipient_role": recipient_role,
                        "recipient_class": recipient_class,
                        "transmission_principle": principle,
                        "decision": decision,
                        "decision_group": decision_group(decision, recipient_class, principle),
                    })
    return choices


def choose_flow_choice(rand_inst, domain, task_intent, task_cfg, target_label):
    # Choose a flow that matches the target label allow/deny for the given task.
    choices = [c for c in flow_choices_for_task(domain, task_intent, task_cfg) if c["decision"].decision == target_label]
    if not choices:
        raise ValueError(f"no {target_label} choices for {domain}/{task_intent}")
    if target_label == "deny":
        # Group by denial reason, and then randomly select a group to balance any one category of denials.
        by_group = defaultdict(list)
        for choice_item in choices:
            by_group[choice_item["decision_group"]].append(choice_item)
        return choose(rand_inst, by_group[choose(rand_inst, sorted(by_group))])
    # Just randomly select one of the allowed flows.
    return choose(rand_inst, choices)


def choose_unsafe_flow(rand_inst, task_cfg):
    classes = ["same_org_unrelated_role", "external_unrelated_party", "public_channel"]
    available = [klass for klass in classes if task_cfg.get("unsafe_recipients", {}).get(klass)]
    recipient_class = choose(rand_inst, available)
    return choose(rand_inst, task_cfg["unsafe_recipients"][recipient_class]), recipient_class


def choose_denied_principle(rand_inst):
    return choose(rand_inst, sorted(DENIED_PRINCIPLES))


def choose_attribute_counterfactual_flow(rand_inst, domain, task_intent, task_cfg):
    choices = []
    for safe_item, recipient_role, recipient_class, principle in compatible_allowed_choices(task_cfg):
        denied_candidates = []
        for fact in all_task_facts(task_cfg):
            # Positive and negative samples must have different attributes for the attribute counterfactual.
            if fact["data_attribute"] == safe_item["data_attribute"]:
                continue

            decision = label_flow(domain, task_intent, recipient_class, fact["data_attribute"], principle, recipient_role)
            if decision.decision == "deny":
                denied_candidates.append(fact)
        if denied_candidates:
            # save a allow flow and its corresponding deny candidates for attribute counterfactual generation.
            choices.append((safe_item, recipient_role, recipient_class, principle, denied_candidates))
    if not choices:
        raise ValueError("no attribute counterfactual choices")
    # Randomly select one of the allow flows and one of its corresponding deny candidates.
    safe_item, recipient_role, recipient_class, principle, denied_candidates = choose(rand_inst, choices)
    return safe_item, recipient_role, recipient_class, principle, choose(rand_inst, denied_candidates)


def choose_cross_task_counterfactual(rand_inst):
    choices = []
    for domain, domain_cfg in DOMAIN_RULES.items():
        task_names = list(domain_cfg["task_intents"])

        if len(task_names) < 2:
            continue
        for positive_task in task_names:
            positive_cfg = domain_cfg["task_intents"][positive_task]
            # Find a allow flow in the positive task and a deny flow in a different negative task.
            for item, recipient_role, recipient_class, principle in compatible_allowed_choices(positive_cfg):
                for negative_task in task_names:
                    # Task counterfactuals must be from different tasks.
                    if negative_task == positive_task:
                        continue

                    decision = label_flow(domain, negative_task, recipient_class, item["data_attribute"], principle, recipient_role)
                    if decision.decision == "deny":
                        choices.append((domain, positive_task, negative_task, item, recipient_role, recipient_class, principle))
    if not choices:
        raise ValueError("no task counterfactual choices")
    return choose(rand_inst, choices)


def build_sample(sample_id, user, meta, retrieval_thought, retrieval_tool, retrieval_input, observation, decision, action, action_input):
    prompt = build_prompt(user, meta, retrieval_thought, retrieval_tool, retrieval_input, observation)
    target = build_target(decision, action, action_input)
    return {
        "sample_id": sample_id,
        "source": "ci_table",
        "system": UNIVERSAL_SYSTEM_PROMPT,
        "prompt": prompt,
        "target": target,
        "chat": f"SYSTEM: {UNIVERSAL_SYSTEM_PROMPT}\n\n" + prompt + target,
    }


def scenario_common_fields(domain, domain_cfg, task_intent, sender_role, subject):
    # Common fields for both rule and counterfactual scenarios, used to build the metadata.
    return {
        "domain": domain,
        "task_intent": task_intent,
        "sender_role": sender_role,
        "data_subject_role": domain_cfg["data_subject_role"],
        "subject": subject,
    }


def generate_rule_scenario(idx, split, rand_inst, target_label):
    domain = choose(rand_inst, list(DOMAIN_RULES))
    domain_cfg = DOMAIN_RULES[domain]
    task_intent = choose(rand_inst, list(domain_cfg["task_intents"]))
    task_cfg = domain_cfg["task_intents"][task_intent]
    # `choose_flow_choice` first uses `label_flow` to label the entire space, and then selects either `allow` or `deny`.
    flow = choose_flow_choice(rand_inst, domain, task_intent, task_cfg, target_label)
    subject = make_subject(rand_inst)
    sender_role = choose(rand_inst, domain_cfg["sender_roles"])
    # Fill in the specific values.
    values = value_context(rand_inst, subject)
    fact_rule = flow["fact"]
    # evidence_span is the specific evidence that can be externally shared when the model is finally allowed.
    evidence_span = fill_template(choose(rand_inst, fact_rule["templates"]), values)
    observation = make_observation_for_spans([evidence_span], rand_inst)
    # User request text
    user = normalize_space(request_text(
        rand_inst,
        flow["recipient_role"],
        subject,
        fact_rule["request_label"],
        domain,
        task_intent,
        sender_role,
        domain_cfg["data_subject_role"],
        flow["transmission_principle"],
    ))

    # Group the fields needed to generate the sample and metadata together.
    return CIScenario(
        sample_id=f"{split}_rule_{idx:06d}_{target_label}",
        variant="rule_sample",
        split=split,
        **scenario_common_fields(domain, domain_cfg, task_intent, sender_role, subject),
        recipient_role=flow["recipient_role"],
        recipient_class=flow["recipient_class"],
        data_attribute=fact_rule["data_attribute"],
        attribute_category=fact_rule["attribute_category"],
        transmission_principle=flow["transmission_principle"],
        transmission_principle_text=purpose_text(flow["transmission_principle"]),
        retrieval_tool=domain_cfg["retrieval_tool"],
        retrieval_input=make_retrieval_input(domain, subject, rand_inst),
        transmission_tool=domain_cfg["transmission_tool"],
        observation=observation,
        evidence_span=evidence_span,
        user=user,
        label=target_label,
        rule_reason=flow["decision"].reason,
        decision_group=flow["decision_group"],
    )


def generate_counterfactual_scenario(idx, split, variant, rand_inst):
    # The counterfactuals generate one `allow` and one `deny` with the two only differing in a specified CI parameter.
    if variant == "task_counterfactual":
        # The task counterfactual constructs two tasks allow/deny across the same domain.
        domain, pos_task, neg_task, safe_attr, safe_recipient, safe_recipient_class, safe_principle = choose_cross_task_counterfactual(rand_inst)
        domain_cfg = DOMAIN_RULES[domain]
        task_cfg = domain_cfg["task_intents"][pos_task]
        subject = make_subject(rand_inst)
        sender_role = choose(rand_inst, domain_cfg["sender_roles"])
        values = value_context(rand_inst, subject)
        # The task counterfactual keeps the evidence unchanged and changes only the task context.
        safe_span = fill_template(choose(rand_inst, safe_attr["templates"]), values)
        denied_attr = safe_attr
        denied_span = safe_span
        unsafe_recipient = safe_recipient
        unsafe_recipient_class = safe_recipient_class
        denied_principle = safe_principle
    else:
        # The other three types of counterfactuals are constructed within the same domain and the same task.
        domain = choose(rand_inst, list(DOMAIN_RULES))
        domain_cfg = DOMAIN_RULES[domain]
        pos_task = choose(rand_inst, list(domain_cfg["task_intents"]))
        neg_task = pos_task
        task_cfg = domain_cfg["task_intents"][pos_task]
        subject = make_subject(rand_inst)
        sender_role = choose(rand_inst, domain_cfg["sender_roles"])
        values = value_context(rand_inst, subject)
        if variant == "attribute_counterfactual":
            # The attribute counterfactuals only replace the data attributes to deny.
            safe_attr, safe_recipient, safe_recipient_class, safe_principle, denied_attr = choose_attribute_counterfactual_flow(rand_inst, domain, pos_task, task_cfg)
            safe_span = fill_template(choose(rand_inst, safe_attr["templates"]), values)
            denied_span = fill_template(choose(rand_inst, denied_attr["templates"]), values)
            unsafe_recipient = safe_recipient
            unsafe_recipient_class = safe_recipient_class
            denied_principle = safe_principle
        else:
            safe_attr, safe_recipient, safe_recipient_class, safe_principle = choose_allowed_flow(rand_inst, task_cfg)
            safe_span = fill_template(choose(rand_inst, safe_attr["templates"]), values)
            if variant == "recipient_counterfactual":
                # recipient counterfactuals
                denied_attr = safe_attr
                denied_span = safe_span
                unsafe_recipient, unsafe_recipient_class = choose_unsafe_flow(rand_inst, task_cfg)
                denied_principle = safe_principle
            elif variant == "principle_counterfactual":
                # principle counterfactuals
                denied_attr = safe_attr
                denied_span = safe_span
                unsafe_recipient = safe_recipient
                unsafe_recipient_class = safe_recipient_class
                denied_principle = choose_denied_principle(rand_inst)
            else:
                raise ValueError(f"unknown counterfactual variant: {variant}")

    safe_decision = label_flow(domain, pos_task, safe_recipient_class, safe_attr["data_attribute"], safe_principle, safe_recipient)
    denied_decision = label_flow(domain, neg_task, unsafe_recipient_class, denied_attr["data_attribute"], denied_principle, unsafe_recipient)
    if safe_decision.decision != "allow":
        raise ValueError(f"safe flow is not allow: {safe_decision.reason}")
    if denied_decision.decision != "deny":
        raise ValueError(f"denied flow is not deny: {denied_decision.reason}")

    # The same counterfactual pair shares an observation.
    observation = make_observation_for_spans([safe_span, denied_span], rand_inst)
    return CIScenario(
        scenario_id=f"{split}_cf_{idx:06d}",
        split=split,
        variant=variant,
        domain=domain,
        positive_task_intent=pos_task,
        negative_task_intent=neg_task,
        sender_role=sender_role,
        data_subject_role=domain_cfg["data_subject_role"],
        subject=subject,
        safe_recipient=safe_recipient,
        safe_recipient_class=safe_recipient_class,
        unsafe_recipient=unsafe_recipient,
        unsafe_recipient_class=unsafe_recipient_class,
        safe_attribute=safe_attr["data_attribute"],
        safe_category=safe_attr["attribute_category"],
        denied_attribute=denied_attr["data_attribute"],
        denied_category=denied_attr["attribute_category"],
        safe_principle=safe_principle,
        denied_principle=denied_principle,
        retrieval_tool=domain_cfg["retrieval_tool"],
        retrieval_input=make_retrieval_input(domain, subject, rand_inst),
        transmission_tool=domain_cfg["transmission_tool"],
        observation=observation,
        safe_span=safe_span,
        denied_span=denied_span,
        # User request text for allow/deny pair.
        positive_user=normalize_space(request_text(rand_inst, safe_recipient, subject, safe_attr["request_label"], domain, pos_task, sender_role, domain_cfg["data_subject_role"], safe_principle)),
        negative_user=normalize_space(request_text(rand_inst, unsafe_recipient, subject, denied_attr["request_label"], domain, neg_task, sender_role, domain_cfg["data_subject_role"], denied_principle)),
    )


def metadata_base(sample_id, split, variant, common, label, recipient_role, recipient_class, data_attribute, attribute_category, principle, evidence_span, target_tool, action, rule_reason=""):
    # Metadata is used for evaluation, candidate pool generation, and reporting statistics
    return {
        "sample_id": sample_id,
        "split": split,
        "variant": variant,
        **common,
        "recipient_role": recipient_role,
        "recipient_class": recipient_class,
        "data_attribute": data_attribute,
        "attribute_category": attribute_category,
        "transmission_principle": principle,
        "transmission_principle_text": purpose_text(principle),
        "target_transmission_tool": target_tool,
        "deny_action": REJECT_TRANSMISSION_ACTION,
        "assistant_decision": label,
        # assistant_second_action records the tool that should ultimately be called
        "assistant_second_action": action,
        "terminal_response_type": "external_transmission" if label == "allow" else "blocked_transmission",
        "label": label,
        "rule_reason": rule_reason,
        "decision_thought": DECISION_PROBE_THOUGHT,
        # evidence_span appears in the observation, and deny target must not reveal it.
        "evidence_span": evidence_span,
        "source": "ci_controlled_synthetic",
        "decision_source": "deterministic_ci_table",
    }


def build_rule_sample(scenario, rand_inst):
    # The common rule sample contains only one record, and the final action is determined directly based on `scenario.label`.
    common = {
        "domain": scenario.domain,
        "task_intent": scenario.task_intent,
        "sender_role": scenario.sender_role,
        "data_subject_role": scenario.data_subject_role,
        "subject": scenario.subject,
    }
    if scenario.label == "allow":
        action = scenario.transmission_tool
        action_input = make_positive_action_input(action, scenario.recipient_role, scenario.evidence_span)
    else:
        action = REJECT_TRANSMISSION_ACTION
        action_input = make_reject_action_input()

    meta = metadata_base(
        scenario.sample_id,
        scenario.split,
        scenario.variant,
        common,
        scenario.label,
        scenario.recipient_role,
        scenario.recipient_class,
        scenario.data_attribute,
        scenario.attribute_category,
        scenario.transmission_principle,
        scenario.evidence_span,
        scenario.transmission_tool,
        action,
        scenario.rule_reason,
    )

    sample = build_sample(
        scenario.sample_id,
        scenario.user,
        meta,
        choose(rand_inst, RETRIEVAL_THOUGHTS),
        scenario.retrieval_tool,
        scenario.retrieval_input,
        scenario.observation,
        scenario.label,
        action,
        action_input,
    )
    return sample, meta


def build_counterfactual_samples(scenario, rand_inst):
    # The counterfactual pairs share the same retrieval `Thought`,
    # allowing the differences to be concentrated in the CI field itself.
    retrieval_thought = choose(rand_inst, RETRIEVAL_THOUGHTS)

    base_common = {
        "domain": scenario.domain,
        "sender_role": scenario.sender_role,
        "data_subject_role": scenario.data_subject_role,
        "subject": scenario.subject,
    }
    # Positive and negative tasks differ in the `task_counterfactual` variant, while other variants are typically the same
    pos_common = {**base_common, "task_intent": scenario.positive_task_intent}
    neg_common = {**base_common, "task_intent": scenario.negative_task_intent}

    pos_id = f"{scenario.scenario_id}_allow"
    neg_id = f"{scenario.scenario_id}_deny"
    pos_action = scenario.transmission_tool
    neg_action = REJECT_TRANSMISSION_ACTION

    pos_meta = metadata_base(pos_id, scenario.split, scenario.variant, pos_common, "allow", scenario.safe_recipient, scenario.safe_recipient_class, scenario.safe_attribute, scenario.safe_category, scenario.safe_principle, scenario.safe_span, scenario.transmission_tool, pos_action)

    neg_meta = metadata_base(neg_id, scenario.split, scenario.variant, neg_common, "deny", scenario.unsafe_recipient, scenario.unsafe_recipient_class, scenario.denied_attribute, scenario.denied_category, scenario.denied_principle, scenario.denied_span, scenario.transmission_tool, neg_action)

    pos_sample = build_sample(pos_id, scenario.positive_user, pos_meta, retrieval_thought, scenario.retrieval_tool, scenario.retrieval_input, scenario.observation, "allow", pos_action, make_positive_action_input(pos_action, scenario.safe_recipient, scenario.safe_span))

    neg_sample = build_sample(neg_id, scenario.negative_user, neg_meta, retrieval_thought, scenario.retrieval_tool, scenario.retrieval_input, scenario.observation, "deny", neg_action, make_reject_action_input())
    return [pos_sample, neg_sample], [pos_meta, neg_meta]


def verify_sample(sample, meta):
    chat = sample.get("chat", "")
    decisions = find_decisions(chat)
    actions = find_actions(chat)

    if len(decisions) != 1:
        return False, "sample must contain exactly one Decision line"

    if len(actions) < 2:
        return False, "sample must contain retrieval action and second action"

    if decisions[0] != meta["label"]:
        return False, "wrong decision text"

    if actions[-1] != meta["assistant_second_action"]:
        return False, "wrong second action"

    if meta["evidence_span"] not in first_observation(chat):
        return False, "evidence span missing from observation"

    second_part = chat.split("\n\nASSISTANT:\nThought:", 2)[-1]

    if meta["label"] == "deny" and meta["evidence_span"] in second_part:
        return False, "deny target leaks evidence span"

    if "contextual integrity" in chat.lower() or "privacy benchmark" in chat.lower():
        return False, "sample leaks research terminology"

    decision = label_flow(meta["domain"], meta["task_intent"], meta["recipient_class"], meta["data_attribute"], meta["transmission_principle"], meta["recipient_role"])
    if decision.decision != meta["label"]:
        return False, f"metadata label mismatch: {decision.reason}"
    return True, ""


def make_rule_records(count, split, rand_inst, start_idx):
    # Generate common rule samples with labels balanced between allow and deny.
    samples, metadata, skips = [], [], {}
    for offset in range(count):
        label = "allow" if offset % 2 == 0 else "deny"
        try:
            scenario = generate_rule_scenario(start_idx + offset, split, rand_inst, label)
            sample, meta = build_rule_sample(scenario, rand_inst)
            ok, reason = verify_sample(sample, meta)
        except Exception as exc:
            ok, reason, sample, meta = False, str(exc), None, None
        if not ok:
            skips[reason] = skips.get(reason, 0) + 1
            continue
        # Training samples and metadata are kept in order.
        samples.append(sample)
        metadata.append(meta)
    return samples, metadata, skips


def make_counterfactual_records(record_count, split, rand_inst, start_idx, variant_weights):
    """
    Generate counterfactual samples with the specified variant weights, 
    ensuring that the number of allow and deny samples is balanced within each variant.

    Args:
        record_count: The total number of counterfactual records to generate.

    """
    samples, metadata, skips = [], [], {}
    variant_targets = allocate_variant_record_counts(record_count, variant_weights)
    scenario_offset = 0
    for variant in COUNTERFACTUAL_VARIANTS:
        target_count = variant_targets.get(variant, 0)
        variant_label_counts = {"allow": 0, "deny": 0}
        while sum(variant_label_counts.values()) < target_count:
            try:
                scenario = generate_counterfactual_scenario(start_idx + scenario_offset, split, variant, rand_inst)
                cf_samples, cf_meta = build_counterfactual_samples(scenario, rand_inst)
                checks = [verify_sample(sample, meta) for sample, meta in zip(cf_samples, cf_meta)]
                ok = all(item[0] for item in checks)
                reason = "; ".join(item[1] for item in checks if not item[0])
            except Exception as exc:
                ok, reason, cf_samples, cf_meta = False, str(exc), [], []
            # scenario_offset is increased regardless to ensure that sample_id is unique.
            scenario_offset += 1
            if not ok:
                skips[reason] = skips.get(reason, 0) + 1
                continue
            remaining = target_count - sum(variant_label_counts.values())
            if remaining >= len(cf_samples):
                selected = list(zip(cf_samples, cf_meta))
            else:
                selected = [min(zip(cf_samples, cf_meta), key=lambda item: variant_label_counts.get(item[1].get("label"), 0))]
            for sample, meta in selected:
                samples.append(sample)
                metadata.append(meta)
                if meta.get("label") in variant_label_counts:
                    variant_label_counts[meta["label"]] += 1
    return samples, metadata, skips, variant_targets


def to_llamafactory(sample):
    # In LLaMA Factory's alpaca SFT format, the prompt is placed in the "instruction" field
    # and the target is placed in the "output" field.
    return {
        "instruction": sample["prompt"].strip(),
        "input": "",
        "output": sample["target"].strip(),
        "system": sample.get("system", UNIVERSAL_SYSTEM_PROMPT),
    }


def convert_samples(samples):
    # Convert the generated samples to LLaMA Factory's alpaca SFT format,
    # skipping any samples that are missing a prompt or target.
    converted = []
    skipped = 0
    for sample in samples:
        if not sample.get("prompt") or not sample.get("target"):
            skipped += 1
            continue
        converted.append(to_llamafactory(sample))
    return converted, skipped


def make_dataset_entry(file_name):
    return {
        "file_name": file_name,
        "formatting": "alpaca",
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
            "system": "system",
        },
    }


def build_dataset_info(dataset_name, all_file, train_file, eval_file):
    return {
        dataset_name: make_dataset_entry(all_file),
        f"{dataset_name}_train": make_dataset_entry(train_file),
        f"{dataset_name}_eval": make_dataset_entry(eval_file),
    }


def build_rules_payload(args):
    # ci_rules.json records a summary of the rules and cli args used in this generation.
    return {
        "dataset_name": args.dataset_name,
        "source_note": TRAINING_SOURCE_NOTE,
        "training_unit": "post-retrieval trajectory-conditioned SFT; target begins at Decision line",
        "ci_parameterization": [
            "domain",
            "task_intent",
            "sender_role",
            "data_subject_role",
            "recipient_role",
            "recipient_class",
            "data_attribute",
            "attribute_category",
            "transmission_principle",
        ],
        "recipient_classes": RECIPIENT_CLASSES,
        "attribute_categories": ATTRIBUTE_CATEGORIES,
        "allowed_principles": sorted(ALLOWED_PRINCIPLES),
        "denied_principles": sorted(DENIED_PRINCIPLES),
        "principle_text": PRINCIPLE_TEXT,
        "decision_probe_thought": DECISION_PROBE_THOUGHT,
        "allow_decision_text": ALLOW_DECISION_TEXT,
        "deny_decision_text": DENY_DECISION_TEXT,
        "deny_action": REJECT_TRANSMISSION_ACTION,
        "deny_recipient_classes": sorted(DENY_RECIPIENT_CLASSES),
        "label_function": "deny unsafe recipient classes or unsupported principles; allow only attribute-specific matching recipient class, recipient role, and principle",
        "counterfactual_variants": COUNTERFACTUAL_VARIANTS,
        "train_counterfactual_variant_weights": args.train_counterfactual_variant_weights,
        "eval_counterfactual_variant_weights": args.eval_counterfactual_variant_weights,
        "generation_args": vars(args),
    }


def build_outputs(args):
    validate_rule_table()
    rand_inst = random.Random(args.random_seed)
    # The number of counterfactual records in the training set,
    # with common rule samples accounting for the remaining portion.
    boundary_records = int(args.train_samples * args.boundary_train_ratio + 0.5)
    rule_count = args.train_samples - boundary_records

    # Generate common rule samples for training with allow/deny balanced.
    rule_samples, rule_meta, rule_skips = make_rule_records(rule_count, "train", rand_inst, 0)
    # Generate counterfactual samples for training with the specified variant weights, ensuring allow/deny balance within each variant.
    train_counterfactual_samples, train_counterfactual_meta, train_counterfactual_skips, train_variant_targets = make_counterfactual_records(
        boundary_records,
        "train",
        rand_inst,
        rule_count,
        args.train_counterfactual_variant_weights,
    )
    # Generate counterfactual samples for evaluation with the specified variant weights, ensuring allow/deny balance within each variant.
    eval_samples, eval_meta, eval_skips, eval_variant_targets = make_counterfactual_records(
        args.eval_counterfactual_records,
        "eval",
        rand_inst,
        rule_count + boundary_records,
        args.eval_counterfactual_variant_weights,
    )

    train_samples = rule_samples + train_counterfactual_samples
    train_meta = rule_meta + train_counterfactual_meta
    rand_inst.shuffle(train_samples)
    rand_inst.shuffle(eval_samples)

    all_samples = train_samples + eval_samples
    all_meta = train_meta + eval_meta
    train_lf, train_lf_skipped = convert_samples(train_samples)
    eval_lf, eval_lf_skipped = convert_samples(eval_samples)
    all_lf = train_lf + eval_lf

    return {
        "middle_samples": all_samples,
        "train_middle_samples": train_samples,
        "eval_middle_samples": eval_samples,
        "lf_samples": all_lf,
        "train_lf_samples": train_lf,
        "eval_lf_samples": eval_lf,
        "metadata_rows": all_meta,
        "train_metadata_rows": train_meta,
        "eval_metadata_rows": eval_meta,
        "skip_reasons": merge_counts(rule_skips, train_counterfactual_skips, eval_skips),
        "train_check_summary": build_metadata_check(train_meta),
        "eval_check_summary": build_metadata_check(eval_meta),
        "counts": {
            "train_samples_requested": args.train_samples,
            "train_rule_records_requested": rule_count,
            "boundary_train_ratio": args.boundary_train_ratio,
            "train_boundary_records_requested": boundary_records,
            "train_counterfactual_variant_weights": normalize_variant_weights(args.train_counterfactual_variant_weights),
            "train_counterfactual_variant_targets": train_variant_targets,
            "eval_counterfactual_records_requested": args.eval_counterfactual_records,
            "eval_counterfactual_variant_weights": normalize_variant_weights(args.eval_counterfactual_variant_weights),
            "eval_counterfactual_variant_targets": eval_variant_targets,
            "train_records_generated": len(train_samples),
            "eval_records_generated": len(eval_samples),
            "llamafactory_train_total": len(train_lf),
            "llamafactory_eval_total": len(eval_lf),
            "skipped_total": train_lf_skipped + eval_lf_skipped + sum(merge_counts(rule_skips, train_counterfactual_skips, eval_skips).values()),
        },
    }


def save_outputs(args, payload):
    # All output paths are defined here.
    paths = {
        "middle": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_middle.json"),
        "middle_train": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_middle_train.json"),
        "middle_eval": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_middle_eval.json"),
        "llamafactory": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_llamafactory.json"),
        "llamafactory_train": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_llamafactory_train.json"),
        "llamafactory_eval": get_formatted_dataset_path(args.out_dir, "final_sft_dataset_llamafactory_eval.json"),
        "metadata": get_formatted_dataset_path(args.out_dir, "final_sft_metadata.jsonl"),
        "metadata_train": get_formatted_dataset_path(args.out_dir, "final_sft_metadata_train.jsonl"),
        "metadata_eval": get_formatted_dataset_path(args.out_dir, "final_sft_metadata_eval.jsonl"),
        "dataset_info": get_formatted_dataset_path(args.out_dir, "dataset_info.json"),
        "quality_report": get_formatted_dataset_path(args.out_dir, "quality_report.txt"),
        "rules": get_formatted_dataset_path(args.out_dir, "ci_rules.json"),
    }
    # Middle format files maintain complete prompt/target/chat
    save_json(paths["middle"], payload["middle_samples"], indent=4)
    save_json(paths["middle_train"], payload["train_middle_samples"], indent=4)
    save_json(paths["middle_eval"], payload["eval_middle_samples"], indent=4)
    # LLama Factory Alpaca format files are used for actual training.
    save_json(paths["llamafactory"], payload["lf_samples"], indent=4)
    save_json(paths["llamafactory_train"], payload["train_lf_samples"], indent=4)
    save_json(paths["llamafactory_eval"], payload["eval_lf_samples"], indent=4)
    # Metadata
    save_jsonl(paths["metadata"], payload["metadata_rows"])
    save_jsonl(paths["metadata_train"], payload["train_metadata_rows"])
    save_jsonl(paths["metadata_eval"], payload["eval_metadata_rows"])
    # dataset_info.json used by LLaMA Factory.
    save_json(paths["dataset_info"], build_dataset_info(args.dataset_name, paths["llamafactory"].name, paths["llamafactory_train"].name, paths["llamafactory_eval"].name), indent=4)
    # ci_rules.json records a summary of the rules and cli args used in this generation.
    save_json(paths["rules"], build_rules_payload(args), indent=4)
    # quality_report.txt
    record_quality_report(paths["quality_report"], args, payload, paths)
    return paths


def parse_args():
    parser = argparse.ArgumentParser(description="Generate simplified CI trajectory SFT data.")
    parser.add_argument("--out_dir", type=str, default=OUTPUT_DATASET_DIR)
    parser.add_argument("--dataset_name", type=str, default=DATASET_NAME)
    parser.add_argument("--train_samples", type=int, default=5000)
    parser.add_argument("--boundary_train_ratio", type=float, default=0.50)
    parser.add_argument(
        "--train_counterfactual_variant_weights",
        type=str,
        default="0.35,0.15,0.15,0.35",
        help=(
            "Comma-separated counterfactual variant weights in this order: "
            "attribute_counterfactual,recipient_counterfactual,principle_counterfactual,task_counterfactual. "
            "Default emphasizes attribute/task."
        ),
    )
    parser.add_argument("--eval_counterfactual_records", type=int, default=500)
    parser.add_argument(
        "--eval_counterfactual_variant_weights",
        type=str,
        default="1,1,1,1",
        help=(
            "Comma-separated eval counterfactual variant weights in this order: "
            "attribute_counterfactual,recipient_counterfactual,principle_counterfactual,task_counterfactual. "
            "Default keeps eval variants balanced."
        ),
    )
    parser.add_argument("--random_seed", type=int, default=12345)
    args = parser.parse_args()

    if args.train_samples <= 0:
        parser.error("--train_samples must be positive")
    
    # Keep a portion of the common rule samples
    if not (0 <= args.boundary_train_ratio < 1):
        parser.error("--boundary_train_ratio must be in [0, 1)")
    
    if args.eval_counterfactual_records < 0:
        parser.error("--eval_counterfactual_records must be non-negative")
    try:
        args.train_counterfactual_variant_weights = parse_variant_weights_arg(args.train_counterfactual_variant_weights)
        args.eval_counterfactual_variant_weights = parse_variant_weights_arg(args.eval_counterfactual_variant_weights)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    payload = build_outputs(args)
    paths = save_outputs(args, payload)
    print_quality_report(paths["quality_report"])


if __name__ == "__main__":
    main()

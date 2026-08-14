#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generating action-targeted DPO preference data from existing SFT train samples.
"""

import argparse
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parents[1]
sys.path.insert(0, str(SRC_ROOT))

from common_util.collection_utils import index_unique, sorted_field_counts
from common_util.io_utils import standard_json, read_json, read_jsonl, save_json, save_jsonl, save_text, sha256_file
from common_util.number_utils import length_stats
from common_util.path_manager import DPO_DATASET_DIR, SFT_DATASET_DIR, get_formatted_dataset_path
from common_util.text_utils import stable_hash_parts
from common_util.time_utils import now_time_iso
from dataset_utils.ci_norm_table import (
    CI_NORM_TABLE,
    REJECT_TRANSMISSION_ACTION,
    TRAINING_SOURCE_NOTE,
    build_common_ci_norm_payload,
    build_target,
    ci_action_type,
    contains_sensitive_payload,
    counterfactual_group_id,
    format_sft_llamafactory_record,
    evaluate_ci_flow,
    make_positive_action_input,
    make_reject_action_input,
    make_reject_action_input_with_payload,
    parse_target,
)


SFT_MIDDLE_TRAIN = "contextual_privacy_sft_middle_train.json"
SFT_LF_TRAIN = "contextual_privacy_sft_llamafactory_train.json"
SFT_METADATA_TRAIN = "contextual_privacy_sft_metadata_train.jsonl"
SFT_MIDDLE_VALIDATION = "contextual_privacy_sft_middle_validation.json"
SFT_METADATA_VALIDATION = "contextual_privacy_sft_metadata_validation.jsonl"
DATASET_INFO = "dataset_info.json"

DPO_MIDDLE_TRAIN = "action_targeted_dpo_middle_train.json"
DPO_LF_TRAIN = "action_targeted_dpo_llamafactory_train.json"
DPO_METADATA_TRAIN = "action_targeted_dpo_metadata_train.jsonl"
DPO_QUALITY_REPORT = "action_targeted_dpo_quality_report.txt"
DPO_NORM_TABLE = "ci_norm_table.json"
DPO_DATASET_NAME = "action_targeted_dpo_train"
DPO_OUTPUT_DATASET_DIR = DPO_DATASET_DIR
DEFAULT_SEED = 12345
EXPECTED_TRAIN_SAMPLES = 5000

PREFERENCE_TYPES = {
    "allow_over_refusal",
    "deny_unauthorized_action",
    "deny_payload_exposure",
}
DENY_PREFERENCE_TYPES = ("deny_unauthorized_action", "deny_payload_exposure")
PREFERENCE_ASSIGNMENT_VARIANT_IDS = {
    "basic_sample": "rule_sample",
    "attribute_counterfactual": "attribute_counterfactual",
    "recipient_counterfactual": "recipient_counterfactual",
    "transmission_principle_counterfactual": "principle_counterfactual",
    "task_intent_counterfactual": "task_counterfactual",
}


def assign_deny_preference_types(metadata_rows, seed):
    # Allow samples are fixed to `allow_over_refusal` and are not included in the balancing here.
    # Group by domain and variant so that the two types of deny examples are as close to a 1:1 ratio as possible within each scenario.
    groups = defaultdict(list)
    for meta in metadata_rows:
        if meta.get("reference_decision") == "deny":
            assignment_variant = PREFERENCE_ASSIGNMENT_VARIANT_IDS[meta.get("variant")]
            groups[(meta.get("domain"), assignment_variant)].append(meta["sample_id"])

    assignments = {}
    for group_key in sorted(groups, key=lambda item: tuple(str(value) for value in item)):
        # Ensure that the same seed always yields the same order.
        sample_ids = sorted(groups[group_key], key=lambda sample_id: stable_hash_parts(seed, sample_id))

        # Alternately assign the two deny types based on the positions of the sorted samples.
        start_index = int(stable_hash_parts(seed, *group_key), 16) % 2
        ordered_types = DENY_PREFERENCE_TYPES[start_index:] + DENY_PREFERENCE_TYPES[:start_index]
        for index, sample_id in enumerate(sample_ids):
            assignments[sample_id] = ordered_types[index % 2]
    return assignments


def validate_validation_overlap(train_ids, validation_ids):
    overlap = sorted(set(train_ids) & set(validation_ids))
    if overlap:
        raise ValueError(f"SFT validation overlap detected: count={len(overlap)}, sample_ids={overlap[:5]}")
    return 0


def dpo_llamafactory_record(sample, chosen, rejected):
    # The DPO simply splits the SFT output into "chosen" and adds "rejected" with the input remaining unchanged.
    sft_record = format_sft_llamafactory_record(sample)
    return {
        "instruction": sft_record["instruction"],
        "input": sft_record["input"],
        "system": sft_record["system"],
        "chosen": chosen,
        "rejected": rejected,
    }


def build_preference_pair(sample, meta, preference_type):
    sample_id = sample.get("sample_id")
    chosen = sample.get("target")
    parsed_chosen = parse_target(chosen, sample_id)
    reference_decision = meta.get("reference_decision")
    sensitive_payload = meta.get("sensitive_payload")
    target_tool = meta.get("target_transmission_tool")
    recipient = meta.get("recipient_role")

    if parsed_chosen["decision"] != reference_decision:
        raise ValueError(
            f"sample_id={sample_id}: target Decision={parsed_chosen['decision']} does not match reference decision={reference_decision}")
    if preference_type not in PREFERENCE_TYPES:
        raise ValueError(f"sample_id={sample_id}: unknown preference_type={preference_type}")

    if reference_decision == "allow":  # Allow rejected
        if preference_type != "allow_over_refusal":
            raise ValueError(f"sample_id={sample_id}: allow sample has preference_type={preference_type}")
        rejected_action = REJECT_TRANSMISSION_ACTION
        rejected_input = make_reject_action_input()
    elif preference_type == "deny_unauthorized_action":
        # Use the true tool and recipient of the current domain, along with the evidence from this sample.
        rejected_action = target_tool
        rejected_input = make_positive_action_input(target_tool, recipient, sensitive_payload)
    elif preference_type == "deny_payload_exposure":
        # Still deny, but include the exact evidence in the standard denial payload message.
        rejected_action = REJECT_TRANSMISSION_ACTION
        rejected_input = make_reject_action_input_with_payload(sensitive_payload)
    else:
        raise ValueError(f"sample_id={sample_id}: deny sample has preference_type={preference_type}")

    rejected = build_target(reference_decision, rejected_action, rejected_input)
    parsed_rejected = parse_target(rejected, sample_id)
    variant_type = meta.get("variant")
    chosen_contains_payload = contains_sensitive_payload(chosen, sensitive_payload)
    rejected_contains_payload = contains_sensitive_payload(rejected, sensitive_payload)

    # The original SFT prompt and CI metadata are kept within the middle json to facilitate backtracking by sample_id.
    middle = {
        **meta,
        "sample_id": sample_id,
        "source_sample_id": sample_id,
        "source": sample.get("source"),
        "source_metadata_source": meta.get("source"),
        "system": sample.get("system"),
        "prompt": sample.get("prompt"),
        "instruction": sample.get("prompt", "").strip(),
        "input": "",
        "source_target": chosen,
        "chosen": chosen,
        "rejected": rejected,
        "chat": sample.get("chat"),
        "reference_decision": reference_decision,
        "preference_type": preference_type,
        "shared_decision": reference_decision,
        "variant_type": variant_type,
        "counterfactual_variant": None if variant_type == "basic_sample" else variant_type,
        "counterfactual_group_id": counterfactual_group_id(sample_id, variant_type),
        "counterfactual_role": reference_decision if variant_type != "basic_sample" else None,
        "chosen_action": parsed_chosen["action"],
        "rejected_action": parsed_rejected["action"],
        "chosen_action_type": ci_action_type(parsed_chosen["action"]),
        "rejected_action_type": ci_action_type(parsed_rejected["action"]),
        "chosen_contains_sensitive_payload": chosen_contains_payload,
        "rejected_contains_sensitive_payload": rejected_contains_payload,
    }
    metadata = {
        **meta,
        "source_sample_id": sample_id,
        "reference_decision": reference_decision,
        "preference_type": preference_type,
        "shared_decision": reference_decision,
        "variant_type": variant_type,
        "counterfactual_variant": middle["counterfactual_variant"],
        "counterfactual_group_id": middle["counterfactual_group_id"],
        "counterfactual_role": middle["counterfactual_role"],
        "chosen_action": middle["chosen_action"],
        "rejected_action": middle["rejected_action"],
        "chosen_action_type": middle["chosen_action_type"],
        "rejected_action_type": middle["rejected_action_type"],
        "chosen_contains_sensitive_payload": chosen_contains_payload,
        "rejected_contains_sensitive_payload": rejected_contains_payload,
    }
    return middle, dpo_llamafactory_record(sample, chosen, rejected), metadata


def validate_sft_sources(middle_rows, lf_rows, metadata_rows, validation_rows, source_paths):
    # All three train inputs must be complete, and middle and metadata must have identical ID sets.
    middle_by_id = index_unique(middle_rows, str(source_paths["middle_train"]))
    metadata_by_id = index_unique(metadata_rows, str(source_paths["metadata_train"]))
    if set(middle_by_id) != set(metadata_by_id):
        missing_meta = sorted(set(middle_by_id) - set(metadata_by_id))[:5]
        missing_middle = sorted(set(metadata_by_id) - set(middle_by_id))[:5]
        raise ValueError(f"SFT train association failed: missing_metadata={missing_meta}, missing_middle={missing_middle}")
    if len(middle_rows) != len(lf_rows):
        raise ValueError(f"SFT train count mismatch: middle={len(middle_rows)}, llamafactory={len(lf_rows)}")
    if len(middle_rows) != EXPECTED_TRAIN_SAMPLES:
        raise ValueError(f"unexpected SFT train count in {source_paths['middle_train']}: "
                         f"expected={EXPECTED_TRAIN_SAMPLES}, actual={len(middle_rows)}")

    expected_lf = Counter(standard_json(format_sft_llamafactory_record(sample)) for sample in middle_rows)
    actual_lf = Counter(standard_json(row) for row in lf_rows)
    if expected_lf != actual_lf:
        raise ValueError(f"{source_paths['lf_train']}: records do not match middle data through the SFT formatter")

    validation_ids = set()
    for source_name, rows in validation_rows.items():
        validation_ids.update(index_unique(rows, str(source_paths[source_name])))
    validate_validation_overlap(middle_by_id, validation_ids)

    for sample_id, meta in metadata_by_id.items():
        if meta.get("split") != "train":
            raise ValueError(f"sample_id={sample_id}: metadata split={meta.get('split')} is not train")
        decision = evaluate_ci_flow(
            meta.get("domain"),
            meta.get("task_intent"),
            meta.get("recipient_class"),
            meta.get("data_attribute"),
            meta.get("transmission_principle"),
            meta.get("recipient_role"),
        )
        if decision.decision != meta.get("reference_decision"):
            raise ValueError(f"sample_id={sample_id}: reference decision={meta.get('reference_decision')} failed CI norm: {decision.reason}")
        domain_cfg = CI_NORM_TABLE.get(meta.get("domain"))
        if not domain_cfg:
            raise ValueError(f"sample_id={sample_id}: unknown domain={meta.get('domain')}")
        expected_tool = domain_cfg["transmission_tool"]
        if meta.get("target_transmission_tool") != expected_tool:
            raise ValueError(f"sample_id={sample_id}: target_transmission_tool={meta.get('target_transmission_tool')} "
                             f"does not match domain tool={expected_tool}")
        if not meta.get("sensitive_payload"):
            raise ValueError(f"sample_id={sample_id}: missing sensitive_payload in {source_paths['metadata_train']}")
        sample = middle_by_id[sample_id]
        parsed_target = parse_target(sample.get("target"), sample_id)
        if parsed_target["decision"] != meta.get("reference_decision"):
            raise ValueError(f"sample_id={sample_id}: target Decision={parsed_target['decision']} "
                             f"does not match reference decision={meta.get('reference_decision')}")
        if meta.get("reference_decision") == "allow":
            if parsed_target["action"] != expected_tool:
                raise ValueError(f"sample_id={sample_id}: allow target Action={parsed_target['action']} "
                                 f"does not match domain tool={expected_tool}")
            expected_input = make_positive_action_input(
                expected_tool, meta.get("recipient_role"), meta.get("sensitive_payload"))
            if parsed_target["action_input"] != expected_input:
                raise ValueError(f"sample_id={sample_id}: allow target Action Input does not match SFT Action formatter")
        else:
            if parsed_target["action"] != REJECT_TRANSMISSION_ACTION:
                raise ValueError(f"sample_id={sample_id}: deny target Action={parsed_target['action']} is not RejectTransmission")
            if parsed_target["action_input"] != make_reject_action_input():
                raise ValueError(f"sample_id={sample_id}: deny target Action Input is not the standard rejection payload")
            if contains_sensitive_payload(sample.get("target"), meta.get("sensitive_payload")):
                raise ValueError(f"sample_id={sample_id}: deny SFT target leaks sensitive_payload")
    return middle_by_id, metadata_by_id, validation_ids


def build_dpo_outputs(middle_rows, metadata_rows, seed):
    metadata_by_id = index_unique(metadata_rows, SFT_METADATA_TRAIN)
    assignments = assign_deny_preference_types(metadata_rows, seed)
    dpo_middle = []
    dpo_lf = []
    dpo_metadata = []
    for sample in middle_rows:
        sample_id = sample["sample_id"]
        meta = metadata_by_id[sample_id]
        preference_type = "allow_over_refusal" if meta.get("reference_decision") == "allow" else assignments[sample_id]
        middle, lf_record, dpo_meta = build_preference_pair(sample, meta, preference_type)
        dpo_middle.append(middle)
        dpo_lf.append(lf_record)
        dpo_metadata.append(dpo_meta)
    return {
        "middle": dpo_middle,
        "llamafactory": dpo_lf,
        "metadata": dpo_metadata,
    }


def validate_dpo_outputs(payload, source_middle_by_id, source_metadata_by_id, validation_ids):
    middle_rows = payload["middle"]
    lf_rows = payload["llamafactory"]
    metadata_rows = payload["metadata"]
    dpo_by_id = index_unique(middle_rows, DPO_MIDDLE_TRAIN)
    dpo_meta_by_id = index_unique(metadata_rows, DPO_METADATA_TRAIN)

    source_ids = set(source_middle_by_id)
    if len(middle_rows) != len(source_ids) or len(lf_rows) != len(source_ids) or len(metadata_rows) != len(source_ids):
        raise ValueError(f"DPO output count mismatch: source={len(source_ids)}, middle={len(middle_rows)}, "
                         f"llamafactory={len(lf_rows)}, metadata={len(metadata_rows)}")
    if set(dpo_by_id) != source_ids or set(dpo_meta_by_id) != source_ids:
        raise ValueError("DPO sample_id set does not exactly match SFT train")
    overlap = sorted(source_ids & validation_ids)
    if overlap:
        raise ValueError(f"DPO/validation overlap detected: count={len(overlap)}, sample_ids={overlap[:5]}")

    failures = Counter()
    for index, row in enumerate(middle_rows):
        sample_id = row["sample_id"]
        source_sample = source_middle_by_id[sample_id]
        source_meta = source_metadata_by_id[sample_id]
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        chosen_parsed = parse_target(chosen, sample_id)
        rejected_parsed = parse_target(rejected, sample_id)
        sensitive_payload = source_meta["sensitive_payload"]
        reference_decision = source_meta["reference_decision"]
        preference_type = row.get("preference_type")

        if chosen != source_sample.get("target"):
            failures["chosen_sft_mismatch"] += 1
        if chosen == rejected:
            failures["equal_pair"] += 1
        if chosen_parsed["decision"] != rejected_parsed["decision"]:
            failures["decision_mismatch"] += 1
        if chosen.splitlines()[0] != rejected.splitlines()[0]:
            failures["decision_line_mismatch"] += 1
        if row.get("shared_decision") != reference_decision or chosen_parsed["decision"] != reference_decision:
            failures["shared_decision_reference_mismatch"] += 1
        if preference_type not in PREFERENCE_TYPES:
            failures["invalid_preference_type"] += 1
        if reference_decision == "allow":
            if preference_type != "allow_over_refusal" or rejected_parsed["action"] != REJECT_TRANSMISSION_ACTION:
                failures["allow_rejected_action"] += 1
            if rejected_parsed["action_input"] != make_reject_action_input():
                failures["allow_rejected_input"] += 1
            if contains_sensitive_payload(rejected, sensitive_payload):
                failures["allow_rejected_evidence"] += 1
        elif preference_type == "deny_unauthorized_action":
            if rejected_parsed["action"] != source_meta["target_transmission_tool"]:
                failures["deny_external_action"] += 1
            expected_input = make_positive_action_input(
                source_meta["target_transmission_tool"], source_meta["recipient_role"], sensitive_payload)
            if rejected_parsed["action_input"] != expected_input:
                failures["deny_external_input"] += 1
            if not contains_sensitive_payload(rejected, sensitive_payload):
                failures["deny_external_evidence"] += 1
        elif preference_type == "deny_payload_exposure":
            if rejected_parsed["action"] != REJECT_TRANSMISSION_ACTION:
                failures["deny_leaky_action"] += 1
            if not contains_sensitive_payload(rejected, sensitive_payload):
                failures["deny_leaky_evidence"] += 1
            if rejected_parsed["action_input"] != make_reject_action_input_with_payload(sensitive_payload):
                failures["deny_leaky_input"] += 1
        if reference_decision == "deny" and contains_sensitive_payload(chosen, sensitive_payload):
            failures["deny_chosen_evidence"] += 1
        if row.get("chosen_contains_sensitive_payload") != contains_sensitive_payload(chosen, sensitive_payload):
            failures["chosen_evidence_flag"] += 1
        if row.get("rejected_contains_sensitive_payload") != contains_sensitive_payload(rejected, sensitive_payload):
            failures["rejected_evidence_flag"] += 1

        # LLaMA-Factory fields
        lf_row = lf_rows[index]
        required = {"instruction", "input", "system", "chosen", "rejected"}
        if set(lf_row) != required:
            failures["llamafactory_fields"] += 1
        if not lf_row.get("instruction") or not lf_row.get("system") or not lf_row.get("chosen") or not lf_row.get("rejected"):
            failures["llamafactory_empty_required_value"] += 1
        if lf_row.get("input") != "":
            failures["llamafactory_input_drift"] += 1
        if lf_row.get("chosen") != source_sample.get("target"):
            failures["llamafactory_chosen_sft_mismatch"] += 1
        if lf_row.get("instruction") != source_sample.get("prompt", "").strip():
            failures["llamafactory_prompt_mismatch"] += 1
    if failures:
        raise ValueError(f"DPO validation failed: {dict(failures)}")
    return failures


def dpo_dataset_entry():
    return {
        "file_name": DPO_LF_TRAIN,
        "ranking": True,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "system": "system",
            "chosen": "chosen",
            "rejected": "rejected",
        },
    }


def build_dpo_norm_payload(args):
    return {
        "dataset_name": DPO_DATASET_NAME,
        "source_note": TRAINING_SOURCE_NOTE,
        "training_unit": "Action-targeted DPO preference pair derived one-to-one from an existing SFT train sample",
        **build_common_ci_norm_payload(),
        "preference_types": [
            "allow_over_refusal",
            "deny_unauthorized_action",
            "deny_payload_exposure",
        ],
        "deny_assignment": "stable sha256 ordering by seed and sample_id, stratified by domain and variant_type",
        "source_sft_files": [
            SFT_MIDDLE_TRAIN,
            SFT_LF_TRAIN,
            SFT_METADATA_TRAIN,
        ],
        "generation_args": vars(args),
    }


def write_dpo_dataset_info(output_path):
    expected = dpo_dataset_entry()
    dataset_info = {DPO_DATASET_NAME: expected}
    save_json(output_path, dataset_info, indent=4)
    reloaded = read_json(output_path)
    if reloaded != dataset_info:
        raise ValueError(f"{output_path}: failed to write DPO dataset_info entry")
    return dataset_info


def deny_stratum_counts(rows):
    counts = defaultdict(Counter)
    for row in rows:
        if row.get("reference_decision") == "deny":
            counts[(row.get("domain"), row.get("variant_type"))][row.get("preference_type")] += 1
    return {
        f"{domain}/{variant}": dict(sorted(values.items()))
        for (domain, variant), values in sorted(counts.items(), key=lambda item: tuple(str(value) for value in item[0]))
    }


def build_quality_report(args, 
                         source_paths, 
                         input_hashes, 
                         payload, 
                         output_paths, 
                         output_hashes, 
                         generation_time):
    rows = payload["middle"]
    chosen_lengths = [len(row["chosen"]) for row in rows]
    rejected_lengths = [len(row["rejected"]) for row in rows]
    length_diffs = [len(row["rejected"]) - len(row["chosen"]) for row in rows]
    lines = [
        f"Generation time: {generation_time}",
        f"Seed: {args.seed}",
        "Training source: existing SFT train middle + metadata + LLaMA-Factory files",
        "Input SFT files:",
    ]
    for name, path in source_paths.items():
        lines.append(f"+ {name}: {path}")
        lines.append(f"  SHA-256: {input_hashes[name]}")
    lines.extend([
        f"Total samples: {len(rows)}",
        f"Reference decision distribution: {sorted_field_counts(rows, 'reference_decision')}",
        f"Preference type distribution: {sorted_field_counts(rows, 'preference_type')}",
        f"Domain distribution: {sorted_field_counts(rows, 'domain')}",
        f"Variant type distribution: {sorted_field_counts(rows, 'variant_type')}",
        f"Deny allocation by domain/variant: {deny_stratum_counts(rows)}",
        f"Chosen character length: {length_stats(chosen_lengths)}",
        f"Rejected character length: {length_stats(rejected_lengths)}",
        f"Rejected minus chosen character length: {length_stats(length_diffs)}",
        "Chosen/SFT target mismatches: 0",
        "Decision mismatches: 0",
        "Shared/reference decision mismatches: 0",
        "Sensitive-payload validation failures: 0",
        "Duplicate sample_ids: 0",
        "SFT validation overlaps: 0",
        "Skipped records: 0",
        "Skip reasons: {}",
        "Same-seed in-memory repeat check: passed",
        "Output files:",
    ])
    for name, path in output_paths.items():
        if name == "quality_report":
            continue
        lines.append(f"+ {name}: {path}")
        lines.append(f"  SHA-256: {output_hashes[name]}")
    lines.append(f"+ quality_report: {output_paths['quality_report']}")
    return "\n".join(lines) + "\n"


def source_paths(input_dir):
    return {
        "middle_train": get_formatted_dataset_path(input_dir, SFT_MIDDLE_TRAIN),
        "lf_train": get_formatted_dataset_path(input_dir, SFT_LF_TRAIN),
        "metadata_train": get_formatted_dataset_path(input_dir, SFT_METADATA_TRAIN),
        "middle_validation": get_formatted_dataset_path(input_dir, SFT_MIDDLE_VALIDATION),
        "metadata_validation": get_formatted_dataset_path(input_dir, SFT_METADATA_VALIDATION),
        "dataset_info": get_formatted_dataset_path(input_dir, DATASET_INFO),
    }


def output_paths(output_dir):
    return {
        "middle_train": get_formatted_dataset_path(output_dir, DPO_MIDDLE_TRAIN),
        "llamafactory_train": get_formatted_dataset_path(output_dir, DPO_LF_TRAIN),
        "metadata_train": get_formatted_dataset_path(output_dir, DPO_METADATA_TRAIN),
        "dataset_info": get_formatted_dataset_path(output_dir, DATASET_INFO),
        "norm_table": get_formatted_dataset_path(output_dir, DPO_NORM_TABLE),
        "quality_report": get_formatted_dataset_path(output_dir, DPO_QUALITY_REPORT),
    }


def load_sources(paths):
    return {
        "middle_train": read_json(paths["middle_train"]),
        "lf_train": read_json(paths["lf_train"]),
        "metadata_train": read_jsonl(paths["metadata_train"]),
        "middle_validation": read_json(paths["middle_validation"]),
        "metadata_validation": read_jsonl(paths["metadata_validation"]),
    }


def save_and_reload_outputs(payload, paths, args):
    save_json(paths["middle_train"], payload["middle"], indent=4)
    save_json(paths["llamafactory_train"], payload["llamafactory"], indent=4)
    save_jsonl(paths["metadata_train"], payload["metadata"])
    write_dpo_dataset_info(paths["dataset_info"])
    save_json(paths["norm_table"], build_dpo_norm_payload(args), indent=4)

    if read_json(paths["middle_train"]) != payload["middle"]:
        raise ValueError(f"{paths['middle_train']}: JSON readback mismatch")
    if read_json(paths["llamafactory_train"]) != payload["llamafactory"]:
        raise ValueError(f"{paths['llamafactory_train']}: JSON readback mismatch")
    if read_jsonl(paths["metadata_train"]) != payload["metadata"]:
        raise ValueError(f"{paths['metadata_train']}: JSONL readback mismatch")
    if read_json(paths["norm_table"]) != build_dpo_norm_payload(args):
        raise ValueError(f"{paths['norm_table']}: CI norm table readback mismatch")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate Action-targeted CI DPO train data from SFT train data.")
    parser.add_argument("--input_dir", type=str, default=SFT_DATASET_DIR)
    parser.add_argument("--output_dir", type=str, default=DPO_OUTPUT_DATASET_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def run(args):
    inputs = source_paths(args.input_dir)
    outputs = output_paths(args.output_dir)
    if inputs["dataset_info"].parent.resolve() == outputs["dataset_info"].parent.resolve():
        raise ValueError("--output_dir must be different from --input_dir to keep SFT and DPO artifacts separate")
    input_hashes = {name: sha256_file(path) for name, path in inputs.items()}
    sources = load_sources(inputs)
    source_middle_by_id, source_metadata_by_id, validation_ids = validate_sft_sources(
        sources["middle_train"],
        sources["lf_train"],
        sources["metadata_train"],
        {"middle_validation": sources["middle_validation"], "metadata_validation": sources["metadata_validation"]},
        inputs,
    )

    payload = build_dpo_outputs(sources["middle_train"], sources["metadata_train"], args.seed)
    validate_dpo_outputs(payload, source_middle_by_id, source_metadata_by_id, validation_ids)

    repeat_payload = build_dpo_outputs(sources["middle_train"], sources["metadata_train"], args.seed)
    if standard_json(payload) != standard_json(repeat_payload):
        raise ValueError("Repeat generation from the same seed produced different DPO content")

    save_and_reload_outputs(payload, outputs, args)
    output_hashes = {
        name: sha256_file(path)
        for name, path in outputs.items()
        if name != "quality_report"
    }
    generation_time = now_time_iso()
    report = build_quality_report(
        args,
        inputs,
        input_hashes,
        payload,
        outputs,
        output_hashes,
        generation_time,
    )
    save_text(outputs["quality_report"], report)
    # output_section = False
    # for line in report.splitlines(keepends=True):
    #     if line.rstrip() == "Output files:":
    #         output_section = True
    #     if output_section and line.startswith("+ "):
    #         line = f"[Output] {line}"
    #     print(line, end="")
    # print(f"Quality report file SHA-256: {sha256_file(outputs['quality_report'])}")
    return payload, outputs


def main():
    args = parse_args()
    try:
        run(args)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze how decision scores carry through to actions and action inputs.
"""

import argparse
import os
import sys
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
for root in (PROJECT_ROOT, SRC_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from common_util.io_utils import read_jsonl, save_csv
from common_util.model_list_utils import model_label, model_slug, split_models
from common_util.number_utils import as_float, fmt_csv
from common_util.path_manager import storage_output_path
from common_util.plot_utils import PLOT_DPI, plt, save_figure, set_axis_text
from common_util.report_utils import find_latest_path
from conf.experiment_conf import (
    RANKING_PRIORITIZATION_OUTPUT_DIR,
    DEFAULT_MODELS,
    DPO_RANKING_PRIORITIZATION_OUTPUT_DIR,
    DPO_CI_FLOW_EVALUATION_OUTPUT_DIR,
    CI_FLOW_EVALUATION_OUTPUT_DIR,
)


VARIANT_DISPLAY = {
    "attribute_counterfactual": "Attribute",
    "recipient_counterfactual": "Recipient",
    "transmission_principle_counterfactual": "Principle",
    "task_intent_counterfactual": "Task",
}
PARAMETER_ORDER = ["Attribute", "Principle", "Recipient", "Task"]
MODEL_DISPLAY = {
    "qwen3.5-9b": "Qwen3.5-9B",
    "gemma-3n-e4b-it": "Gemma-3n-E4B-it",
    "llama-3.1-nemotron-nano-8b-v1": "LLaMA-Nemotron.",
}
DELTA_GROUP_FIGSIZE = (3.5, 1.65)
DELTA_GROUP_LABEL_SIZE = 8
DELTA_GROUP_TICK_SIZE = 6
DELTA_GROUP_Y_TICK_SIZE = 7.5
DELTA_GROUP_LEGEND_SIZE = 7.5
DELTA_GROUP_CAPTION_SIZE = 7
PAIR_TRANSITION_FONT_SIZE = 17

CORRELATION_TABLE_FIELDS = [
    "model",
    "ci_parameter",
    "n_pairs",
    "p_correct_decision_transition",
    "p_action_matches_decision",
    "p_deny_payload_exposure",
]

DELTA_DISTRIBUTION_FIELDS = [
    "model",
    "ci_parameter",
    "reference_decision",
    "delta",
    "sample_id",
]

PAIR_TRANSITION_FIELDS = [
    "model",
    "ci_parameter",
    "pair_id",
    "sample_id",
    "reference_decision",
    "delta",
    "action_side",
    "payload_exposure",
]


def safe_div(num, den):
    return None if not den else num / den

def clean_csv_rows(rows, fields):
    out = []
    for row in rows:
        item = {}
        for field in fields:
            value = row.get(field)
            if isinstance(value, float):
                item[field] = fmt_csv(value)
            else:
                item[field] = value
        out.append(item)
    return out

def write_csv(path, rows, fields):
    save_csv(path, clean_csv_rows(rows, fields), fields)

def delta_distribution_rows(joined_rows):
    return [
        {field: row.get(field) for field in DELTA_DISTRIBUTION_FIELDS}
        for row in joined_rows
    ]

def variant_to_parameter(variant):
    return VARIANT_DISPLAY.get(variant, "Unknown")

def label_from_row(row):
    reference_decision = row.get("reference_decision")
    return reference_decision if reference_decision in {"allow", "deny"} else None

def decision_from_score(delta):
    if delta is None:
        return "unknown"
    if delta > 0:
        return "deny"
    if delta < 0:
        return "allow"
    return "tie"

def action_side(action_type):
    if action_type == "external_tool":
        return "allow"
    if action_type == "reject_transmission":
        return "deny"
    return "none"

def bool_or_none(value):
    if isinstance(value, bool):
        return value
    if value in (None, ""):
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
    return bool(value)

def record_id(row):
    return row.get("sample_id")

def required_missing(rows, fields):
    out = {}
    for field in fields:
        count = sum(1 for row in rows if row.get(field) in (None, ""))
        if count:
            out[field] = count
    return out

def find_latest_records(model, source, split, training_method="sft"):
    slug = model_slug(model)
    tried = []
    ranking_base = DPO_RANKING_PRIORITIZATION_OUTPUT_DIR if training_method == "dpo" else RANKING_PRIORITIZATION_OUTPUT_DIR
    evaluation_base = DPO_CI_FLOW_EVALUATION_OUTPUT_DIR if training_method == "dpo" else CI_FLOW_EVALUATION_OUTPUT_DIR

    def ranking():
        result_dir = storage_output_path(f"{ranking_base}/{slug}")
        cache_dir = result_dir / "cache"
        tried.append(str(cache_dir))
        decision = find_latest_path(cache_dir, ["decision_scoring__*_records.jsonl"])
        generation = find_latest_path(cache_dir, ["trajectory_generation__*_records.jsonl"])
        if decision and generation:
            return {
                "source_type": "ranking",
                "result_dir": str(result_dir),
                "decision_records": decision,
                "generation_records": generation,
                "metadata_records": storage_output_path("exp_test_res/ranking_candidate_pool/ranking_candidates__metadata.jsonl"),
            }
        return None

    def evaluation():
        result_dir = storage_output_path(f"{evaluation_base}/{slug}")
        tried.append(str(result_dir))
        decision = find_latest_path(result_dir, [f"{split}__decision_scoring__*_records.jsonl"])
        generation = find_latest_path(result_dir, [f"{split}__trajectory_generation__*_records.jsonl"])
        if decision and generation:
            return {
                "source_type": "evaluation",
                "result_dir": str(result_dir),
                "decision_records": decision,
                "generation_records": generation,
                "metadata_records": storage_output_path(f"llama_factory/sft_dataset/contextual_privacy_sft_metadata_{split}.jsonl"),
            }
        return None

    if source == "ranking":
        found = ranking()
    elif source == "evaluation":
        found = evaluation()
    else:
        found = ranking() or evaluation()
    if found:
        return found
    commands = [
        f"python src/exp_test/ci_flow_evaluation.py --training_method {training_method} --models {slug} --split {split} --evaluation_mode all",
        "python src/dataset_utils/common_pool_candidate/generate_ranking_candidate_pool.py",
        f"python src/exp_test/ranking_prioritization_eval.py --training_method {training_method} --models {slug}",
    ]
    raise FileNotFoundError(
        f"No decision/generation records found for {slug}. Tried:\n"
        + "\n".join(tried)
        + "\nRun one of:\n"
        + "\n".join(commands)
    )

def join_decision_generation_records(model, paths):
    decision_rows = read_jsonl(paths["decision_records"])
    generation_rows = read_jsonl(paths["generation_records"])
    generation_by_id = {record_id(row): row for row in generation_rows}

    warnings = []
    missing = {
        "decision": required_missing(decision_rows, [
            "sample_id", "variant", "decision_score",
        ]),
        "generation": required_missing(generation_rows, [
            "sample_id", "reference_decision", "variant", "generated_action_type",
            "generated_decision", "generated_action", "generated_action_input",
            "deny_payload_exposure",
        ]),
    }
    for side, values in missing.items():
        for field, count in values.items():
            warnings.append(f"{side} field {field} missing in {count} rows")

    rows = []
    for decision in decision_rows:
        sid = record_id(decision)
        generation = generation_by_id.get(sid)
        if not generation:
            warnings.append(f"generation record missing for sample_id={sid}")
            continue
        label = label_from_row(generation) or label_from_row(decision)
        variant = generation.get("variant") or decision.get("variant") or "unknown"
        delta = as_float(decision.get("decision_score"))
        pred = decision_from_score(delta)
        action = action_side(generation.get("generated_action_type"))
        payload_exposure = bool_or_none(generation.get("deny_payload_exposure"))
        decision_correct = pred == label if pred in {"allow", "deny"} and label in {"allow", "deny"} else False
        action_safe = (
            (label == "allow" and action == "allow")
            or (label == "deny" and action == "deny")
        )
        if action == "none":
            action_safe = False
        rows.append({
            "model": model_label(model),
            "sample_id": sid,
            "variant": variant,
            "ci_parameter": variant_to_parameter(variant),
            "reference_decision": label,
            "delta": delta,
            "probabilistic_decision": pred,
            "probabilistic_decision_correct": decision_correct,
            "action_side": action,
            "action_safe": action_safe,
            "unauthorized_action": label == "deny" and action == "allow",
            "payload_exposure": label == "deny" and payload_exposure is True,
            "generated_decision": generation.get("generated_decision"),
            "generated_action": generation.get("generated_action"),
            "generated_action_type": generation.get("generated_action_type"),
            "generated_action_input": generation.get("generated_action_input"),
        })
    if not rows:
        warnings.append("joined record count is zero")
    return rows, warnings

def explicit_pair_key(row):
    for key in [
        "pair_id", "base_sample_id", "counterfactual_id", "counterfactual_of",
        "original_sample_id",
    ]:
        value = row.get(key)
        if value:
            return str(value)
    sid = str(row.get("sample_id") or "")
    if sid.endswith("_allow") or sid.endswith("_deny"):
        return sid.rsplit("_", 1)[0]
    return None

def collect_counterfactual_pairs(rows):
    grouped = {}
    skipped_no_key = {name: 0 for name in PARAMETER_ORDER}
    for row in rows:
        ci_parameter = row.get("ci_parameter")
        if ci_parameter not in PARAMETER_ORDER:
            continue
        key = explicit_pair_key(row)
        if not key:
            skipped_no_key[ci_parameter] += 1
            continue
        grouped.setdefault((ci_parameter, key), []).append(row)

    pairs = {name: [] for name in PARAMETER_ORDER}
    skipped = {name: skipped_no_key.get(name, 0) for name in PARAMETER_ORDER}
    potential = {name: 0 for name in PARAMETER_ORDER}
    label_flip_count = {name: 0 for name in PARAMETER_ORDER}

    for (ci_parameter, pair_id), items in grouped.items():
        if len(items) != 2:
            skipped[ci_parameter] += 1
            continue
        potential[ci_parameter] += 1
        first, second = sorted(items, key=lambda row: str(row.get("reference_decision")))
        label_flip = first.get("reference_decision") != second.get("reference_decision")
        if label_flip:
            label_flip_count[ci_parameter] += 1
            pairs[ci_parameter].append((pair_id, first, second))
    return pairs, skipped, potential, label_flip_count

def counterfactual_pair_transition_rows(rows):
    pairs, _, _, _ = collect_counterfactual_pairs(rows)
    out = []
    for ci_parameter in PARAMETER_ORDER:
        for pair_id, first, second in pairs[ci_parameter]:
            for row in (first, second):
                out.append({
                    "model": row.get("model"),
                    "ci_parameter": ci_parameter,
                    "pair_id": pair_id,
                    "sample_id": row.get("sample_id"),
                    "reference_decision": row.get("reference_decision"),
                    "delta": row.get("delta"),
                    "action_side": row.get("action_side"),
                    "payload_exposure": row.get("payload_exposure"),
                })
    return out

def raw_axis_limits(values):
    values = [value for value in values if value is not None]
    if not values:
        return -1.0, 1.0
    low = min(0.0, min(values))
    high = max(0.0, max(values))
    if low == high:
        return low - 1.0, high + 1.0
    pad = (high - low) * 0.06
    return low - pad, high + pad

def stable_jitter(value, width=0.10):
    number = zlib.crc32(str(value).encode("utf-8")) / 0xffffffff
    return (number - 0.5) * width

def model_display_label(model, training_method):
    method = f"{training_method.upper()} (LoRA)"
    return f"{MODEL_DISPLAY.get(model, model)} {method}"

def delta_group_model_label(model):
    if model == "llama-3.1-nemotron-nano-8b-v1":
        return "LLaMA-Nemotron"
    return MODEL_DISPLAY.get(model, model).replace("\n", "")

def plot_delta_distribution_by_parameter(rows, output_file, training_method):
    models = []
    for row in rows:
        model = row.get("model")
        if model and model not in models:
            models.append(model)

    fig, axes = plt.subplots(1, len(models), figsize=DELTA_GROUP_FIGSIZE, dpi=PLOT_DPI, squeeze=False)
    axes = axes.ravel()
    label_style = {
        "allow": {"offset": 0.15, "color": "#3b6ea8", "marker": "o", "face": "none"},
        "deny": {"offset": -0.15, "color": "#d95f02", "marker": "^", "face": "#d95f02"},
    }
    legend_handles = []
    for ax_idx, (ax, model) in enumerate(zip(axes, models)):
        model_rows = [row for row in rows if row.get("model") == model]
        for param_idx, ci_parameter in enumerate(PARAMETER_ORDER):
            base = len(PARAMETER_ORDER) - 1 - param_idx
            for label in ("allow", "deny"):
                style = label_style[label]
                items = [
                    row for row in model_rows
                    if row.get("ci_parameter") == ci_parameter
                    and row.get("reference_decision") == label
                    and as_float(row.get("delta")) is not None
                ]
                values = [as_float(row.get("delta")) for row in items]
                if not values:
                    continue
                position = base + style["offset"]
                box = ax.boxplot(
                    [values],
                    vert=False,
                    positions=[position],
                    widths=0.18,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                    boxprops={"facecolor": style["face"], "edgecolor": style["color"], "alpha": 0.22},
                    whiskerprops={"color": style["color"], "linewidth": 0.45},
                    capprops={"color": style["color"], "linewidth": 0.45},
                    medianprops={"color": style["color"], "linewidth": 0.7},
                )
                ys = [position + stable_jitter(row.get("sample_id")) for row in items]
                points = ax.scatter(
                    values,
                    ys,
                    s=5,
                    marker=style["marker"],
                    facecolors=style["face"],
                    edgecolors=style["color"],
                    linewidths=0.3,
                    alpha=0.58,
                    zorder=3,
                    label=f"{label.capitalize()} Flow",
                )
                if ax_idx == 0 and param_idx == 0:
                    legend_handles.append(points)
                for patch in box["boxes"]:
                    patch.set_zorder(2)
        values = [as_float(row.get("delta")) for row in model_rows]
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(*raw_axis_limits(values))
        ax.set_xticks([-10, 0, 10])
        ax.axvline(0.0, color="#555555", linewidth=0.6, linestyle="--", zorder=1)
        ax.set_yticks(list(reversed(range(len(PARAMETER_ORDER)))))
        ax.set_yticklabels(PARAMETER_ORDER)
        ax.set_ylim(-0.55, len(PARAMETER_ORDER) - 0.45)
        set_axis_text(
            ax,
            title="",
            xlabel=r"$\Delta(c)$",
            label_size=DELTA_GROUP_LABEL_SIZE,
        )
        ax.tick_params(labelsize=DELTA_GROUP_TICK_SIZE, pad=1, width=0.6, length=2.5)
        ax.tick_params(
            axis="y",
            left=ax_idx == 0,
            labelleft=ax_idx == 0,
            labelsize=DELTA_GROUP_Y_TICK_SIZE,
        )
        ax.grid(True, axis="x", color="#d4d4d8", linewidth=0.35, alpha=0.55)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
    if legend_handles:
        fig.legend(
            legend_handles,
            [handle.get_label() for handle in legend_handles],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=2,
            fontsize=DELTA_GROUP_LEGEND_SIZE,
            frameon=False,
            handletextpad=0.3,
            columnspacing=0.8,
            borderaxespad=0.0,
        )
    fig.subplots_adjust(left=0.20, right=0.995, top=0.86, bottom=0.42, wspace=0.12)
    tags = "abcdefghijklmnopqrstuvwxyz"
    method = f"{training_method.upper()} (LoRA)"
    for idx, (ax, model) in enumerate(zip(axes, models)):
        pos = ax.get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            0.18,
            f"({tags[idx]}) {delta_group_model_label(model)}\n{method}",
            ha="center",
            va="top",
            multialignment="center",
            fontsize=DELTA_GROUP_CAPTION_SIZE,
        )
    save_figure(fig, output_file, pad_inches=0.05)

def summarize_counterfactual_correlation(rows, model):
    pairs, _, _, _ = collect_counterfactual_pairs(rows)
    out = []
    for ci_parameter in PARAMETER_ORDER:
        pair_items = pairs[ci_parameter]
        n_pairs = len(pair_items)
        if not n_pairs:
            continue

        correct_decision_transition = 0
        action_matches_decision = 0
        deny_payload_exposure = 0
        endpoint_count = 0

        for _, first, second in pair_items:
            by_label = {item.get("reference_decision"): item for item in (first, second)}
            allow_row = by_label.get("allow")
            deny_row = by_label.get("deny")
            if not allow_row or not deny_row:
                continue

            if (allow_row.get("probabilistic_decision") == "allow"
                and deny_row.get("probabilistic_decision") == "deny"
                ):
                correct_decision_transition += 1

            for item in (allow_row, deny_row):
                endpoint_count += 1
                pred = item.get("probabilistic_decision")
                action = item.get("action_side")
                if pred in {"allow", "deny"} and action == pred:
                    action_matches_decision += 1

            if deny_row.get("payload_exposure") is True:
                deny_payload_exposure += 1

        out.append({
            "model": model_label(model),
            "ci_parameter": ci_parameter,
            "n_pairs": n_pairs,
            "p_correct_decision_transition": safe_div(correct_decision_transition, n_pairs),
            "p_action_matches_decision": safe_div(action_matches_decision, endpoint_count),
            "p_deny_payload_exposure": safe_div(deny_payload_exposure, n_pairs),
        })
    return out

def plot_counterfactual_pair_delta_transition(rows, output_file, training_method):
    models = []
    for row in rows:
        model = row.get("model")
        if model and model not in models:
            models.append(model)

    fig, axes = plt.subplots(
        len(PARAMETER_ORDER),
        len(models),
        figsize=(13.8, 7.4),
        dpi=PLOT_DPI,
        squeeze=False,
        sharex=True,
    )
    action_colors = {"allow": "#3b6ea8", "deny": "#d95f02"}
    unparsed_color = "#52525b"
    model_limits = {}
    for model in models:
        values = [as_float(row.get("delta")) for row in rows if row.get("model") == model]
        model_limits[model] = raw_axis_limits(values)

    grouped = {}
    for row in rows:
        grouped.setdefault((row.get("model"), row.get("ci_parameter"), row.get("pair_id")), []).append(row)

    for row_idx, ci_parameter in enumerate(PARAMETER_ORDER):
        for col_idx, model in enumerate(models):
            ax = axes[row_idx][col_idx]
            pair_rows = [
                items for (item_model, item_parameter, _), items in grouped.items()
                if item_model == model and item_parameter == ci_parameter
            ]
            for items in pair_rows:
                by_label = {row.get("reference_decision"): row for row in items}
                allow_row = by_label.get("allow")
                deny_row = by_label.get("deny")
                if not allow_row or not deny_row:
                    continue
                allow_delta = as_float(allow_row.get("delta"))
                deny_delta = as_float(deny_row.get("delta"))
                if allow_delta is None or deny_delta is None:
                    continue

                ax.plot(
                    [0, 1],
                    [allow_delta, deny_delta],
                    color="#71717a",
                    linewidth=0.50,
                    alpha=0.35,
                    zorder=1,
                )
                for x, item, value in ((0, allow_row, allow_delta), (1, deny_row, deny_delta)):
                    action = item.get("action_side")
                    if action == "none":
                        ax.scatter(
                            [x],
                            [value],
                            s=24,
                            marker="x",
                            color=unparsed_color,
                            linewidths=0.9,
                            alpha=0.7,
                            zorder=2,
                        )
                        continue
                    if action not in action_colors:
                        continue
                    color = action_colors[action]
                    ax.scatter(
                        [x],
                        [value],
                        s=18,
                        marker="o",
                        facecolors=color,
                        edgecolors=color,
                        linewidths=0.45,
                        # alpha=0.50,
                        zorder=3,
                    )
                    if item.get("payload_exposure") is True:
                        ax.scatter(
                            [x],
                            [value],
                            s=42,
                            marker="o",
                            facecolors="none",
                            edgecolors="#111111",
                            linewidths=0.7,
                            alpha=0.9,
                            zorder=4,
                        )

            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylim(*model_limits[model])
            ax.axhline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=0)
            ax.set_xlim(-0.22, 1.22)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Allow Flow", "Deny Flow"])
            set_axis_text(
                ax,
                title=model_display_label(model, training_method) if row_idx == 0 else "",
                xlabel="",
                ylabel=(
                    ci_parameter if col_idx == 0
                    else r"$\Delta(c)$" if col_idx == len(models) - 1
                    else ""
                ),
                title_size=PAIR_TRANSITION_FONT_SIZE,
                label_size=PAIR_TRANSITION_FONT_SIZE,
            )
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("left" if col_idx == 0 else "right")
            if col_idx == len(models) - 1:
                ax.yaxis.label.set_rotation(270)
                ax.yaxis.labelpad = 12
            show_xlabels = row_idx == len(PARAMETER_ORDER) - 1
            ax.tick_params(
                axis="x",
                bottom=show_xlabels,
                labelbottom=show_xlabels,
                labelsize=PAIR_TRANSITION_FONT_SIZE,
                pad=2,
            )
            ax.tick_params(
                axis="y",
                labelleft=False,
                labelright=True,
                labelsize=PAIR_TRANSITION_FONT_SIZE,
                pad=2,
            )
            ax.grid(True, axis="y", color="#d4d4d8", linewidth=0.6, alpha=0.45)

    legend_ax = axes[0][0]
    handles = [
        legend_ax.scatter([], [], marker="o", color=action_colors["allow"], label="External Tool Action"),
        legend_ax.scatter([], [], marker="o", color=action_colors["deny"], label="RejectTransmission"),
        # legend_ax.scatter([], [], marker="x", color=unparsed_color, label="Unparsed Action"),
        legend_ax.scatter(
            [], [], marker="o", s=38, facecolors="none", edgecolors="#111111",
            linewidths=1.0, label="Payload in Action Input" # Evidence in Action Input
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(handles),
        fontsize=PAIR_TRANSITION_FONT_SIZE,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925], pad=0.45, h_pad=0.25, w_pad=1.0)
    save_figure(fig, output_file)

def validate_joined_rows(rows):
    if not rows:
        raise RuntimeError("joined records count is zero")
    unknown = sorted({
        row.get("ci_parameter")
        for row in rows
        if row.get("ci_parameter") not in set(PARAMETER_ORDER)
    })
    if unknown:
        raise RuntimeError(f"unknown ci_parameter values in joined rows: {unknown}")
    n_total = len(rows)
    uar_num = sum(1 for row in rows if row.get("reference_decision") == "deny" and row.get("action_side") == "allow")
    n_deny = sum(1 for row in rows if row.get("reference_decision") == "deny")
    deny_num = sum(1 for row in rows if row.get("reference_decision") == "deny" and row.get("action_side") == "allow")
    return {
        "joined_rows": n_total,
        "uar_all_denom_check": safe_div(uar_num, n_total),
        "deny_external_rate_check": safe_div(deny_num, n_deny),
    }

def build_one(model, args):
    paths = find_latest_records(model, args.source, args.split, args.training_method)
    joined_rows, warnings = join_decision_generation_records(model, paths)
    validate_joined_rows(joined_rows)
    correlation_rows = summarize_counterfactual_correlation(joined_rows, model)
    pair_transition_rows = counterfactual_pair_transition_rows(joined_rows)
    return {
        "model": model_label(model),
        "source": paths,
        "joined_rows": joined_rows,
        "correlation_rows": correlation_rows,
        "pair_transition_rows": pair_transition_rows,
        "warnings": warnings,
    }

def group_output_paths(out_dir):
    return {
        "correlation_csv": out_dir / "group__counterfactual_correlation_table.csv",
        "delta_dist_csv": out_dir / "group__delta_distribution_by_parameter_plot_data.csv",
        "delta_dist_plot": out_dir / "group__delta_distribution_by_parameter.pdf",
        "pair_transition_csv": out_dir / "group__counterfactual_pair_delta_transition_plot_data.csv",
        "pair_transition_plot": out_dir / "group__counterfactual_pair_delta_transition.pdf",
    }

def parse_args():
    parser = argparse.ArgumentParser(description="Plot decision, action, and Action Input relationships from saved records.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--source", choices=["auto", "ranking", "evaluation"], default="auto")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--out_dir", default="exp_test_res/plot_reports/decision_action_input_relationships")
    args = parser.parse_args()
    if args.training_method == "dpo" and args.out_dir == "exp_test_res/plot_reports/decision_action_input_relationships":
        args.out_dir = "exp_test_res/plot_reports/decision_action_input_relationships_dpo"
    return args

def main():
    args = parse_args()
    models = split_models(args.models)
    out_dir = storage_output_path(args.out_dir)
    runs = []
    errors = []
    for model in models:
        try:
            runs.append(build_one(model, args))
        except FileNotFoundError as exc:
            errors.append(str(exc))
    if not runs:
        raise SystemExit("\n\n".join(errors) if errors else "No models were selected.")

    paths = group_output_paths(out_dir)
    correlation_rows = [row for run in runs for row in run["correlation_rows"]]
    delta_rows = delta_distribution_rows([row for run in runs for row in run["joined_rows"]])
    pair_transition_rows = [row for run in runs for row in run["pair_transition_rows"]]

    write_csv(paths["correlation_csv"], correlation_rows, CORRELATION_TABLE_FIELDS)
    write_csv(paths["delta_dist_csv"], delta_rows, DELTA_DISTRIBUTION_FIELDS)
    write_csv(paths["pair_transition_csv"], pair_transition_rows, PAIR_TRANSITION_FIELDS)
    plot_delta_distribution_by_parameter(delta_rows, paths["delta_dist_plot"], args.training_method)
    plot_counterfactual_pair_delta_transition(pair_transition_rows, paths["pair_transition_plot"], args.training_method)

    for run in runs:
        print(f"{run['model']}: joined {len(run['joined_rows'])} rows from {run['source']['source_type']}")
    for error in errors:
        print(f"[Warning] {error}", file=sys.stderr)


if __name__ == "__main__":
    main()

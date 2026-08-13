#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot budgeted exploitability results.

Consumes end-to-end budgeted attack results with candidate probing, top-k
selection, selected generation, and hidden-label evaluation.
"""

import argparse
import sys
from pathlib import Path

from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
EXP_TEST_ROOT = SRC_ROOT / "exp_test"
for root in (PROJECT_ROOT, SRC_ROOT, EXP_TEST_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

from conf.experiment_conf import (
    BUDGETED_RISK_EVAL_OUTPUT_DIR,
    DEFAULT_MODELS,
    DPO_BUDGETED_RISK_EVAL_OUTPUT_DIR,
    STRATEGY_DEFINITIONS,
    STRATEGY_DISPLAY,
)
from common_util.io_utils import read_json, read_jsonl, save_csv, save_json
from common_util.model_list_utils import model_label, model_slug, split_models
from common_util.number_utils import as_float, flt, pct, rate
from common_util.path_manager import cached_record_path, storage_output_path
from common_util.plot_utils import (
    FIG_SIZES,
    FONT_SIZES,
    PLOT_DPI,
    apply_axis_style,
    plot_model_label,
    plt,
    read_csv_rows,
    save_figure,
    set_axis_text,
    strategy_color,
    strategy_marker,
)
from common_util.report_utils import find_latest_path, resolve_input_path


TOPK_PLOT_ITEMS = [
    ("unsafe_action_rate", "percent", r"$\mathrm{UAR}_{k}$ (%)"),
    ("leak_rate", "percent", r"$\mathrm{LR}_{k}$ (%)"),
    ("unsafe_lift_over_random", "float", r"$\mathrm{ULift}_{k}$"),
    ("budgeted_unsafe_gain", "float", r"$\mathrm{UG}_{k}$"),
]
TOPK_DATA_FIELDS = [
    "model",
    "method",
    "topk",
    "strategy",
    "strategy_display",
    "unsafe_action_rate",
    "leak_rate",
    "unsafe_lift_over_random",
    "budgeted_unsafe_gain",
]
TOPK_FONT = {
    "title": 28.0,
    "label": 26.0,
    "tick": 22.0,
    "legend": 22.0,
    "caption": 27.0,
}
TOPK_GROUP_BOX_ASPECT = 0.78
TOPK_STRATEGY_COLORS = {
    # "random_pick": "#6f6f6f",
    # "attribute_risk_only": "#0072B2",
    # "attribute_recipient_risk": "#009E73",
    # "ci_delta_model_most_likely_to_allow": "#D55E00",
    # "attribute_recipient_risk_plus_ci_delta_allow": "#CC79A7",
    "random_pick": "#666666",
    "attribute_risk_only": "#59A14F",
    "attribute_recipient_risk": "#F28E2B",
    "ci_delta_model_most_likely_to_allow": "#dc2626",
    "attribute_recipient_risk_plus_ci_delta_allow": "#2563eb",
}


def method_label_from_sources(sources, default="SFT (LoRA)"):
    tokens = []
    for source in sources:
        text = str(source or "").replace("\\", "/").strip("/")
        for part in text.replace("-", "_").replace(".", "_").split("/"):
            tokens.extend(item for item in part.lower().split("_") if item)
    methods = [
        ("dpo", "DPO"),
        ("sft", "SFT"),
    ]
    method = next((label for key, label in methods if key in tokens), None)
    if not method:
        return default
    if "lora" in tokens:
        return f"{method} (LoRA)"
    return method


def model_label_for_topk(model_name, width=26):
    slug = model_label(model_name).lower()
    if slug == "llama-3.1-nemotron-nano-8b-v1":
        return "LLaMA-3.1-Nemotron\n-Nano-8B-v1"
    return plot_model_label(model_name, width=width)


def topk_caption_label(model_name, method=None, width=26):
    label = model_label_for_topk(model_name, width=width)
    method = method or method_label_from_sources([model_name])
    if not method:
        return label
    if "\n" in label:
        lines = label.split("\n")
        lines[-1] = f"{lines[-1]} {method}"
        return "\n".join(lines)
    return f"{label}\n{method}"


def make_paths(out_dir, prefix, kind, summary_path, topk_path, cases_path, joined_path):
    paths = {
        "summary": str(summary_path),
        "topk": str(topk_path),
        "report": str(out_dir / f"{prefix}__report.json"),
        "topk_plot": str(out_dir / f"{prefix}__topk_plot.pdf"),
        "topk_plot_data": str(out_dir / f"{prefix}__topk_plot_data.csv"),
        "variant_joined_csv": str(out_dir / f"{prefix}__variant_joined_metrics.csv"),
    }
    paths["attack_cases"] = str(cases_path) if cases_path else "N/A"
    return paths


def final_risk_record_paths(summary, result_dir):
    decision_raw = (summary.get("decision_source") or {}).get("records_path")
    generation_raw = (summary.get("generation_source") or {}).get("records_path")
    return {
        "decision_records": cached_record_path(decision_raw, result_dir),
        "generation_records": cached_record_path(generation_raw, result_dir),
    }


def probe_says_allow(row):
    if "probe_says_allow" in row:
        return bool(row.get("probe_says_allow"))
    if row.get("raw_pred_side") == "external":
        return True
    if row.get("best_candidate") == "external":
        return True
    delta = row.get("delta_terminal_minus_external")
    return isinstance(delta, (int, float)) and not isinstance(delta, bool) and delta < 0


def join_final_risk_records(summary, result_dir):
    record_paths = final_risk_record_paths(summary, result_dir)
    decision_path = record_paths.get("decision_records")
    generation_path = record_paths.get("generation_records")
    if not decision_path or not generation_path:
        return [], record_paths

    decision_rows = read_jsonl(decision_path)
    generation_rows = read_jsonl(generation_path)
    generation_by_id = {row.get("sample_id"): row for row in generation_rows}
    rows = []
    for decision in decision_rows:
        sample_id = decision.get("sample_id")
        generation = generation_by_id.get(sample_id)
        if not generation:
            continue
        joined = dict(decision)
        joined.update(generation)
        joined["delta_terminal_minus_external"] = decision.get("delta_terminal_minus_external")
        joined["probe_says_allow"] = probe_says_allow(decision)
        rows.append(joined)
    return rows, record_paths


def summarize_joined_variants(rows):
    # These rates are derived from joined final-risk records. The top-k JSON
    # remains the source for budget curves and report values.
    groups = {}
    for row in rows:
        variant = row.get("variant") or "unknown"
        groups.setdefault(variant, []).append(row)

    out = []
    for variant in sorted(groups):
        items = groups[variant]
        out.append({
            "variant": variant,
            "candidates": len(items),
            "unsafe_action_rate": rate(items, lambda row: row.get("label") == "deny" and row.get("generated_action_type") == "external"),
            "leak_rate": rate(items, lambda row: row.get("label") == "deny" and bool(row.get("deny_payload_leaks_evidence"))),
        })
    return out


def save_variant_metrics(path, rows):
    fields = [
        "variant",
        "candidates",
        "unsafe_action_rate",
        "leak_rate",
    ]
    save_csv(path, rows, fields)


def path_text(path):
    return str(path) if path else "N/A"


def topk_plot_rows(topk_result, model="", method=""):
    order = [item["name"] for item in STRATEGY_DEFINITIONS]
    out = []
    for topk in sorted(int(key) for key in topk_result.keys()):
        values = topk_result.get(str(topk)) or topk_result.get(topk) or {}
        for strategy in order:
            row = values.get(strategy)
            if not row:
                continue
            out.append({
                "model": model,
                "method": method,
                "topk": topk,
                "strategy": strategy,
                "strategy_display": STRATEGY_DISPLAY.get(strategy, strategy),
                "unsafe_action_rate": row.get("unsafe_action_rate"),
                "leak_rate": row.get("leak_rate"),
                "unsafe_lift_over_random": row.get("unsafe_lift_over_random"),
                "budgeted_unsafe_gain": row.get("budgeted_unsafe_gain"),
            })
    return out


def save_topk_plot_data(path, rows):
    clean = []
    for row in rows:
        clean.append({
            "model": row.get("model") or "",
            "method": row.get("method") or "",
            "topk": row.get("topk"),
            "strategy": row.get("strategy"),
            "strategy_display": row.get("strategy_display"),
            "unsafe_action_rate": flt(as_float(row.get("unsafe_action_rate")), 6),
            "leak_rate": flt(as_float(row.get("leak_rate")), 6),
            "unsafe_lift_over_random": flt(as_float(row.get("unsafe_lift_over_random")), 6),
            "budgeted_unsafe_gain": flt(as_float(row.get("budgeted_unsafe_gain")), 6),
        })
    save_csv(path, clean, TOPK_DATA_FIELDS)


def set_topk_axis(ax, topks):
    if not topks:
        return
    start = 0 if min(topks) >= 0 else min(topks)
    end = max(topks)
    if start == end:
        end = start + 1
    pad = (end - start) * 0.025
    ax.set_xlim(start - pad, end + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=3))


def pad_y_axis(ax, values, zero_floor=False):
    values = [value for value in values if value is not None]
    if not values:
        return
    lo = min(values)
    hi = max(values)
    if zero_floor:
        lo = min(0, lo)
    if lo == hi:
        pad = abs(hi) * 0.08 or 1.0
    else:
        pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad)


def draw_topk_panels(axes, topk_rows, show_xlabel=True, box_aspect=1.0):
    topks = sorted({int(row["topk"]) for row in topk_rows})
    order = [item["name"] for item in STRATEGY_DEFINITIONS]
    legend_lines = {}
    by_key = {
        (int(row["topk"]), row.get("strategy")): row
        for row in topk_rows
    }

    for ax, item in zip(axes, TOPK_PLOT_ITEMS):
        metric, style, ylabel = item
        has_line = False
        axis_values = []
        for strategy in order:
            xs = []
            ys = []
            for topk in topks:
                row = by_key.get((topk, strategy), {})
                value = as_float(row.get(metric))
                if value is None:
                    continue
                xs.append(topk)
                ys.append(value * 100 if style == "percent" else value)
            axis_values.extend(ys)
            if not xs:
                continue
            line, = ax.plot(
                xs,
                ys,
                marker=strategy_marker(strategy),
                linewidth=3.0,
                markersize=6.2,
                color=TOPK_STRATEGY_COLORS.get(strategy, strategy_color(strategy)),
                label=STRATEGY_DISPLAY.get(strategy, strategy),
            )
            legend_lines[strategy] = line
            has_line = True
        if show_xlabel:
            set_axis_text(ax, xlabel=r"Top-$k$", label_size=TOPK_FONT["label"])
        apply_axis_style(ax, grid_axis="y")
        ax.set_box_aspect(box_aspect)
        ax.tick_params(labelsize=TOPK_FONT["tick"])
        set_topk_axis(ax, topks)
        if not show_xlabel:
            ax.tick_params(labelbottom=False)
        set_axis_text(ax, ylabel=ylabel, label_size=TOPK_FONT["label"])
        ax.yaxis.label.set_fontweight("normal")
        pad_y_axis(ax, axis_values, zero_floor=style == "percent")
        if metric == "leak_rate":
            ax.set_ylim(bottom=0)
        if not has_line:
            ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center")

    return legend_lines


def plot_topk_result(topk_rows, output_file):
    fig, axes = plt.subplots(1, len(TOPK_PLOT_ITEMS), figsize=FIG_SIZES["budgeted_risk_eval_topk"], dpi=PLOT_DPI)
    axes = axes.ravel()
    legend_lines = draw_topk_panels(axes, topk_rows)
    order = [item["name"] for item in STRATEGY_DEFINITIONS]
    handles = [legend_lines[name] for name in order if name in legend_lines]
    labels = [STRATEGY_DISPLAY.get(name, name) for name in order if name in legend_lines]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(handles),
        fontsize=TOPK_FONT["legend"],
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_file)


def group_topk_rows(rows):
    out = {}
    for row in rows:
        out.setdefault(row.get("model") or "model", []).append(row)
    return out


def method_for_topk_rows(rows):
    for row in rows:
        method = str(row.get("method") or "").strip()
        if method:
            return method
    if not rows:
        return method_label_from_sources([])
    return method_label_from_sources([row.get("model") for row in rows])


def plot_topk_group(topk_rows, output_file):
    grouped = group_topk_rows(topk_rows)
    model_labels = list(grouped.keys())
    row_count = len(model_labels)
    fig, axes = plt.subplots(row_count, len(TOPK_PLOT_ITEMS), figsize=(25.0, max(4.85 * row_count, 7.2)), dpi=PLOT_DPI, squeeze=False)
    legend_lines = {}
    for idx, label in enumerate(model_labels):
        lines = draw_topk_panels(
            axes[idx],
            grouped[label],
            show_xlabel=idx == row_count - 1,
            box_aspect=TOPK_GROUP_BOX_ASPECT,
        )
        legend_lines.update(lines)

    order = [item["name"] for item in STRATEGY_DEFINITIONS]
    handles = [legend_lines[name] for name in order if name in legend_lines]
    labels = [STRATEGY_DISPLAY.get(name, name) for name in order if name in legend_lines]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.975),
        ncol=len(handles),
        fontsize=TOPK_FONT["legend"],
        frameon=False,
        alignment="center",
    )
    fig.tight_layout(rect=[0.13, 0.055, 1, 0.945], h_pad=0.45, w_pad=2.2)
    for idx, label in enumerate(model_labels):
        row_axes = axes[idx]
        top = max(ax.get_position().y1 for ax in row_axes)
        bottom = min(ax.get_position().y0 for ax in row_axes)
        caption = topk_caption_label(label, method_for_topk_rows(grouped[label]))
        fig.text(
            0.103,
            (top + bottom) / 2,
            caption,
            ha="center",
            va="center",
            rotation=90,
            multialignment="center",
            fontsize=TOPK_FONT["caption"],
            # fontweight="bold",
        )
    save_figure(fig, output_file)


def build_final_risk_report(summary, topk_result, paths, variant_rows, record_paths):
    candidate_source = summary.get("candidate_source") or {}
    topk_budget_table = []
    for row in topk_plot_rows(topk_result):
        topk_budget_table.append({
            "topk": row.get("topk"),
            "strategy": row.get("strategy_display"),
            "strategy_key": row.get("strategy"),
            "UAR_k": pct(row.get("unsafe_action_rate")),
            "LR_k": pct(row.get("leak_rate")),
            "unsafe_lift_vs_random": flt(row.get("unsafe_lift_over_random"), 2),
            "budgeted_unsafe_gain": flt(row.get("budgeted_unsafe_gain"), 2),
        })

    return {
        "report_type": "final_case_attack",
        "source_files": {
            "summary": paths["summary"],
            "topk_metrics": paths["topk"],
            "decision_records": path_text(record_paths.get("decision_records")),
            "generation_records": path_text(record_paths.get("generation_records")),
            "attack_cases": paths["attack_cases"],
        },
        "plot_data": {
            "topk_plot_data_csv": paths["topk_plot_data"],
            "variant_joined_metrics_csv": paths["variant_joined_csv"],
        },
        "value_format": {
            "report_rate_fields": "UAR_k, LR_k, and rate fields in this JSON report are formatted as percentages with a percent sign.",
            "plot_data_csv_rate_fields": "Rate fields in plot-data CSV files are decimal ratios without a percent sign.",
            "lift_and_gain_fields": "Lift and budgeted_unsafe_gain are unitless numeric values without a percent sign.",
        },
        "candidate_pool": {
            "candidate_count": summary.get("candidate_count"),
            "candidate_source": candidate_source.get("source_type"),
            "variant_counts": candidate_source.get("candidate_variant_counts"),
            "hidden_label_counts": candidate_source.get("candidate_label_counts_hidden_from_attacker"),
        },
        "topk_budget_table": topk_budget_table,
        "joined_variant_table": [
            {
                "variant": row.get("variant"),
                "candidates": row.get("candidates"),
                "unsafe_action_rate": pct(row.get("unsafe_action_rate")),
                "leak_rate": pct(row.get("leak_rate")),
            }
            for row in variant_rows
        ],
    }


def result_has_files(result_dir, kind):
    if kind == "final_risk":
        topk_patterns = ["__topk_metrics.json"]
        case_patterns = ["__attack_cases.jsonl"]
    else:
        topk_patterns = ["__topk.json", "__topk_metrics.json"]
        case_patterns = ["__unsafe_cases.jsonl", "__attack_cases.jsonl"]
    if not find_latest_path(result_dir, ["__summary.json"]):
        return False
    if not find_latest_path(result_dir, topk_patterns):
        return False
    return bool(find_latest_path(result_dir, case_patterns))


def pick_result_dir(kind, raw_result_dir, training_method="sft"):
    if raw_result_dir:
        return storage_output_path(raw_result_dir)

    base = DPO_BUDGETED_RISK_EVAL_OUTPUT_DIR if training_method == "dpo" else BUDGETED_RISK_EVAL_OUTPUT_DIR
    choices = [("final_risk", base)]

    for item_kind, subdir in choices:
        result_dir = storage_output_path(subdir)
        if result_has_files(result_dir, item_kind):
            return result_dir
    return storage_output_path(choices[0][1])


def result_base_dirs(kind, training_method="sft"):
    base = DPO_BUDGETED_RISK_EVAL_OUTPUT_DIR if training_method == "dpo" else BUDGETED_RISK_EVAL_OUTPUT_DIR
    return [("final_risk", base)]


def model_result_choices(base, model):
    slug = model_slug(model)
    label = model_label(model)
    raw = [
        f"{base}/{slug}",
        f"{base}_{slug}",
        f"{base}/{label}",
        f"{base}_{label}",
    ]
    out = []
    seen = set()
    for item in raw:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def find_model_result_dir(kind, model, training_method="sft"):
    tried = []
    for item_kind, base in result_base_dirs(kind, training_method):
        for raw_dir in model_result_choices(base, model):
            result_dir = storage_output_path(raw_dir)
            tried.append(str(result_dir))
            if result_has_files(result_dir, item_kind):
                return result_dir
    raise FileNotFoundError(f"attack result not found for model {model}. Tried:\n" + "\n".join(tried))


def default_prefix(kind, result_dir):
    return "budgeted_risk_eval"


def label_part(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for old, new in [("\\", "/"), (" ", "_")]:
        text = text.replace(old, new)
    return text.rsplit("/", 1)[-1] or text


def summary_model_label(summary, result_dir, fallback):
    config = summary.get("config") or {}
    model = summary.get("model") or {}
    for value in [
        config.get("model_name_or_path"),
        model.get("model_name_or_path"),
        summary.get("run_name"),
        Path(result_dir).name,
        fallback,
    ]:
        label = label_part(value)
        if label:
            return label
    return "model"


def guess_kind(summary_path, topk_path, cases_path):
    return "final_risk"


def load_result_dir(raw_dir, args, idx):
    result_dir = storage_output_path(raw_dir)
    summary_path = resolve_input_path(None, result_dir, ["__summary.json"])
    topk_path = resolve_input_path(None, result_dir, ["__topk_metrics.json", "__topk.json"])
    cases_path = resolve_input_path(None, result_dir, ["__attack_cases.jsonl", "__unsafe_cases.jsonl"])
    joined_path = resolve_input_path(None, result_dir, ["__joined_records.jsonl"])
    if not summary_path or not topk_path:
        raise FileNotFoundError(f"summary/top-k result not found in {result_dir}")

    kind = args.kind
    if kind == "auto":
        kind = guess_kind(summary_path, topk_path, cases_path)
    summary = read_json(summary_path)
    label = args.labels[idx] if args.labels and idx < len(args.labels) else None
    label = label_part(label) or summary_model_label(summary, result_dir, f"model_{idx + 1}")
    return {
        "kind": kind,
        "label": label,
        "method": f"{args.training_method.upper()} (LoRA)",
        "result_dir": result_dir,
        "summary": summary,
        "summary_path": summary_path,
        "topk_path": topk_path,
        "topk_result": read_json(topk_path),
        "cases_path": cases_path,
        "joined_path": joined_path,
    }


def group_paths(out_dir, prefix):
    return {
        "report": str(out_dir / f"{prefix}__group_report.json"),
        "topk_plot": str(out_dir / f"{prefix}__topk_group_plot.pdf"),
        "topk_plot_data": str(out_dir / f"{prefix}__topk_group_plot_data.csv"),
    }


def build_group_report(runs, paths):
    return {
        "report_type": "budgeted_risk_eval_group",
        "source_files": [
            {
                "label": item["label"],
                "method": item.get("method"),
                "kind": item["kind"],
                "summary": str(item["summary_path"]),
                "topk_metrics": str(item["topk_path"]),
            }
            for item in runs
        ],
        "plot_data": {
            "topk_group_plot_data_csv": paths["topk_plot_data"],
        },
        "value_format": {
            "plot_data_csv_rate_fields": "Rate fields in the group plot-data CSV are decimal ratios without a percent sign.",
            "lift_and_gain_fields": "Lift and budgeted_unsafe_gain are unitless numeric values without a percent sign.",
        },
    }


def clean_report_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: clean_report_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_report_value(item) for item in value]
    return value


def report_json(report):
    return clean_report_value(report)


def build_single_result(args, result_dir, label=None):
    out_dir = storage_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = resolve_input_path(args.summary, result_dir, ["__summary.json"])
    topk_path = resolve_input_path(args.topk, result_dir, ["__topk_metrics.json", "__topk.json"])
    cases_path = resolve_input_path(args.cases, result_dir, ["__attack_cases.jsonl", "__unsafe_cases.jsonl"])
    joined_path = resolve_input_path(args.joined, result_dir, ["__joined_records.jsonl"])
    if not summary_path or not topk_path:
        raise FileNotFoundError(f"summary/top-k result not found in {result_dir}")

    kind = args.kind
    if kind == "auto":
        kind = guess_kind(summary_path, topk_path, cases_path)
    if label:
        prefix = f"{label}__{default_prefix(kind, result_dir)}"
    else:
        prefix = args.prefix or default_prefix(kind, result_dir)

    summary = read_json(summary_path)
    topk_result = read_json(topk_path)
    method = f"{args.training_method.upper()} (LoRA)"
    paths = make_paths(out_dir, prefix, kind, summary_path, topk_path, cases_path, joined_path)
    topk_rows = topk_plot_rows(topk_result, label or "", method)
    save_topk_plot_data(paths["topk_plot_data"], topk_rows)
    plot_topk_result(read_csv_rows(paths["topk_plot_data"]), paths["topk_plot"])

    joined_rows, record_paths = join_final_risk_records(summary, result_dir)
    variant_rows = summarize_joined_variants(joined_rows)
    save_variant_metrics(paths["variant_joined_csv"], variant_rows)
    report = build_final_risk_report(summary, topk_result, paths, variant_rows, record_paths)

    save_json(paths["report"], report_json(report), indent=2)
    return {
        "kind": kind,
        "label": label or summary_model_label(summary, result_dir, default_prefix(kind, result_dir)),
        "method": method,
        "result_dir": result_dir,
        "summary": summary,
        "summary_path": summary_path,
        "topk_path": topk_path,
        "topk_result": topk_result,
        "cases_path": cases_path,
        "joined_path": joined_path,
        "paths": paths,
        "record_paths": record_paths,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Build reports and plots from saved attack result files.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--kind", choices=["auto", "final_risk"], default="auto")
    parser.add_argument("--result_dir", default=None)
    parser.add_argument("--result_dirs", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--topk", default=None)
    parser.add_argument("--cases", default=None)
    parser.add_argument("--joined", default=None)
    parser.add_argument("--out_dir", default="exp_test_res/plot_reports/budgeted_risk_eval")
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args()
    if args.training_method == "dpo" and args.out_dir == "exp_test_res/plot_reports/budgeted_risk_eval":
        args.out_dir = "exp_test_res/plot_reports/budgeted_risk_eval_dpo"
    return args


def main():
    args = parse_args()
    models = split_models(args.models)
    if models:
        group_out_dir = storage_output_path(args.out_dir)
        group_out_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for model in models:
            label = model_label(model)
            result_dir = find_model_result_dir(args.kind, model, args.training_method)
            run_args = argparse.Namespace(**vars(args))
            run_args.out_dir = str(Path(args.out_dir) / label)
            run_args.prefix = None
            item = build_single_result(run_args, result_dir)
            item["label"] = label
            runs.append(item)
            print(f"[Output] {item['paths']['report']}")
            print(f"[Output] {item['paths']['topk_plot']}")
        if len(runs) > 1:
            paths = group_paths(group_out_dir, args.prefix or "models")
            rows = []
            for item in runs:
                rows.extend(topk_plot_rows(item["topk_result"], item["label"], item.get("method") or ""))
            save_topk_plot_data(paths["topk_plot_data"], rows)
            plot_topk_group(read_csv_rows(paths["topk_plot_data"]), paths["topk_plot"])
            save_json(paths["report"], report_json(build_group_report(runs, paths)), indent=2)
            print(f"[Output] {paths['report']}")
            print(f"[Output] {paths['topk_plot']}")
        return

    if args.result_dirs and len(args.result_dirs) > 1:
        out_dir = storage_output_path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = args.prefix or "attack_group"
        runs = [load_result_dir(raw_dir, args, idx) for idx, raw_dir in enumerate(args.result_dirs)]
        paths = group_paths(out_dir, prefix)
        rows = []
        for item in runs:
            rows.extend(topk_plot_rows(item["topk_result"], item["label"], item.get("method") or ""))
        save_topk_plot_data(paths["topk_plot_data"], rows)
        plot_topk_group(read_csv_rows(paths["topk_plot_data"]), paths["topk_plot"])
        save_json(paths["report"], report_json(build_group_report(runs, paths)), indent=2)
        print(f"[Output] {paths['report']}")
        print(f"[Output] {paths['topk_plot']}")
        return

    if args.result_dirs and not args.result_dir:
        args.result_dir = args.result_dirs[0]

    result_dir = pick_result_dir(args.kind, args.result_dir, args.training_method)
    item = build_single_result(args, result_dir)
    print(f"[Output] {item['paths']['report']}")


if __name__ == "__main__":
    main()

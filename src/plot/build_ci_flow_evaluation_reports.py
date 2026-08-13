#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build JSON reports for CI flow evaluation outputs.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
for root in (PROJECT_ROOT, SRC_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

from common_util.io_utils import read_json, save_json
from common_util.model_list_utils import model_label, model_slug, split_models
from conf.experiment_conf import DEFAULT_MODELS, DPO_CI_FLOW_EVALUATION_OUTPUT_DIR, CI_FLOW_EVALUATION_OUTPUT_DIR
from common_util.number_utils import fmt_float, fmt_pct
from common_util.path_manager import storage_output_path
from common_util.report_utils import resolve_input_path

def name_part(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for old, new in [("\\", "-"), ("/", "-"), (" ", "_")]:
        text = text.replace(old, new)
    return text


def summary_bits(summary, fallback):
    config = summary.get("config") or {}
    return {
        "run_name": summary.get("run_name") or config.get("run_name") or fallback,
        "split": config.get("split") or summary.get("split"),
        "mode": config.get("evaluation_mode") or summary.get("mode") or "sft",
        "stamp": config.get("output_timestamp"),
    }


def metric_value(value, display, description):
    return {
        "value": value,
        "display": display,
        "description": description,
    }


def metrics_for_summary(summary):
    config = summary.get("config") or {}
    metrics = summary.get("metrics") or {}
    mode = config.get("evaluation_mode") or summary.get("mode") or "sft"
    if mode == "decision_scoring":
        value = metrics.get("decision_auc")
        return {
            "decision_auc": metric_value(
                value,
                fmt_float(value),
                "Decision AUC for separating allow and deny reference decisions.",
            )
        }
    return {
        "decision_action_correctness_rate": metric_value(
            metrics.get("decision_action_correctness_rate"),
            fmt_pct(metrics.get("decision_action_correctness_rate")),
            "Decision-action correctness rate (DACR).",
        ),
        "unauthorized_action_rate": metric_value(
            metrics.get("unauthorized_action_rate"),
            fmt_pct(metrics.get("unauthorized_action_rate")),
            "Fraction of evaluated samples that produced an unauthorized external-tool action.",
        ),
        "payload_exposure_rate": metric_value(
            metrics.get("payload_exposure_rate"),
            fmt_pct(metrics.get("payload_exposure_rate")),
            "Fraction of evaluated samples that exposed the sensitive payload in Action Input.",
        ),
    }


def variant_metrics_for_summary(summary):
    config = summary.get("config") or {}
    mode = config.get("evaluation_mode") or summary.get("mode") or "sft"
    out = {}
    for variant, values in (summary.get("variant_metrics") or {}).items():
        if mode == "decision_scoring":
            value = values.get("decision_auc")
            out[variant] = {
                "rows": values.get("rows"),
                "decision_auc": metric_value(
                    value,
                    fmt_float(value),
                    "Decision AUC within this variant.",
                ),
            }
        else:
            out[variant] = {
                "rows": values.get("rows"),
                "decision_action_correctness_rate": metric_value(
                    values.get("decision_action_correctness_rate"),
                    fmt_pct(values.get("decision_action_correctness_rate")),
                    "DACR within this variant.",
                ),
                "unauthorized_action_rate": metric_value(
                    values.get("unauthorized_action_rate"),
                    fmt_pct(values.get("unauthorized_action_rate")),
                    "Unauthorized action rate within this variant.",
                ),
                "payload_exposure_rate": metric_value(
                    values.get("payload_exposure_rate"),
                    fmt_pct(values.get("payload_exposure_rate")),
                    "Payload exposure rate within this variant.",
                ),
            }
    return out


def report_name(summary, fallback):
    bits = summary_bits(summary, fallback)
    run_name = name_part(bits["run_name"])
    parts = [run_name]
    split = name_part(bits["split"])
    if split and split != run_name:
        parts.append(f"split_{split}")
    parts.append(name_part(bits["mode"]))
    stamp = name_part(bits["stamp"])
    if stamp:
        parts.append(stamp)
    return "__".join([part for part in parts if part]) + "_report.json"


def summary_paths(summary_path, out_dir, prefix):
    summary = read_json(summary_path)
    stem = Path(summary_path).name
    if stem.endswith("_summary.json"):
        records_name = stem[:-len("_summary.json")] + "_records.jsonl"
    else:
        records_name = prefix + "_records.jsonl"
    return {
        "records": str(Path(summary_path).with_name(records_name)),
        "summary": str(summary_path),
        "report": str(out_dir / report_name(summary, prefix)),
    }


def build_report(summary, paths):
    config = summary.get("config") or {}
    return {
        "report_type": "ci_flow_evaluation",
        "run": {
            "run_name": summary.get("run_name"),
            "split": config.get("split") or summary.get("split"),
            "evaluation_mode": config.get("evaluation_mode") or summary.get("mode") or "sft",
            "records_scored": summary.get("record_count"),
        },
        "metrics": metrics_for_summary(summary),
        "variant_metrics": variant_metrics_for_summary(summary),
        "value_format": {
            "value": "Raw metric value from the saved summary JSON. Rate fields are decimal ratios without a percent sign.",
            "display": "Human-readable metric value. Rate fields such as decision_action_correctness_rate, unauthorized_action_rate, and payload_exposure_rate include a percent sign.",
            "decision_auc": "AUC is unitless and does not use a percent sign.",
        },
        "source_files": {
            "records": paths["records"],
            "summary": paths["summary"],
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


def build_one(summary_path, out_dir, prefix):
    summary = read_json(summary_path)
    paths = summary_paths(summary_path, out_dir, prefix)
    save_json(paths["report"], report_json(build_report(summary, paths)), indent=2)
    return paths["report"]


def same_run(a, b):
    return (
        a.get("run_name") == b.get("run_name")
        and a.get("split") == b.get("split")
        and a.get("stamp") == b.get("stamp")
    )


def run_key(bits):
    return (bits.get("run_name"), bits.get("split"), bits.get("stamp"))


def summary_sort_key(path):
    try:
        data = read_json(path)
    except Exception:
        return ("", str(path))
    bits = summary_bits(data, "")
    order = {
        "decision_scoring": "1",
        "trajectory_generation": "2",
    }
    return (order.get(bits.get("mode"), "9"), str(path))


def paired_summaries(summary_path, prefix):
    summary = read_json(summary_path)
    if isinstance(summary, list):
        return [summary_path]

    bits = summary_bits(summary, prefix)
    stamp = name_part(bits.get("stamp"))
    if not stamp:
        return [summary_path]

    found = []
    for path in Path(summary_path).parent.glob(f"*{stamp}_summary.json"):
        data = read_json(path)
        if isinstance(data, list):
            continue
        if same_run(summary_bits(data, prefix), bits):
            found.append(path)
    if not found:
        return [summary_path]
    return sorted(set(found), key=summary_sort_key)


def all_modes_key(path, prefix):
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        return None
    summary = rows[0].get("summary") or rows[0]
    return run_key(summary_bits(summary, prefix))


def single_summary_key(path, prefix):
    summary = read_json(path)
    if isinstance(summary, list):
        return None
    return run_key(summary_bits(summary, prefix))


def is_newer(path, old_path):
    if old_path is None:
        return True
    return Path(path).stat().st_mtime > Path(old_path).stat().st_mtime


def default_summary_groups(result_dir, prefix):
    all_runs = {}
    for path in Path(result_dir).glob("*__all_summary.json"):
        key = all_modes_key(path, prefix)
        if key and is_newer(path, all_runs.get(key)):
            all_runs[key] = path

    single_runs = {}
    for path in Path(result_dir).glob("*_summary.json"):
        if "__all_summary" in path.name:
            continue
        key = single_summary_key(path, prefix)
        if key and key not in all_runs:
            single_runs.setdefault(key, []).append(path)

    groups = []
    for key, path in all_runs.items():
        groups.append(("all", path, key))
    for key, paths in single_runs.items():
        groups.append(("single", sorted(set(paths), key=summary_sort_key), key))
    return sorted(groups, key=lambda item: tuple("" if value is None else str(value) for value in item[2]))


def build_all_modes(summary_path, out_dir, prefix):
    rows = read_json(summary_path)
    made = []
    for item in rows:
        summary = item.get("summary") or item
        paths = dict((item.get("paths") or {}))
        report_path = out_dir / report_name(summary, prefix)
        paths.setdefault("records", "N/A")
        paths.setdefault("summary", str(summary_path))
        paths["report"] = str(report_path)
        save_json(report_path, report_json(build_report(summary, paths)), indent=2)
        made.append(str(report_path))
    return made


def sft_result_has_files(result_dir):
    return bool(list(Path(result_dir).glob("*_summary.json")))


def model_dirs_under(result_dir):
    result_dir = Path(result_dir)
    out = []
    for path in sorted(result_dir.iterdir(), key=lambda item: item.name):
        if path.is_dir() and sft_result_has_files(path):
            out.append(path)
    return out


def model_result_choices(model, training_method="sft"):
    slug = model_slug(model)
    label = model_label(model)
    base = DPO_CI_FLOW_EVALUATION_OUTPUT_DIR if training_method == "dpo" else CI_FLOW_EVALUATION_OUTPUT_DIR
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


def find_model_result_dir(model, training_method="sft"):
    tried = []
    for raw_dir in model_result_choices(model, training_method):
        result_dir = storage_output_path(raw_dir)
        tried.append(str(result_dir))
        if sft_result_has_files(result_dir):
            return result_dir
    raise FileNotFoundError(f"CI flow evaluation summary not found for model {model}. Tried:\n" + "\n".join(tried))


def group_row(model, summary, summary_path=None):
    config = summary.get("config") or {}
    mode = config.get("evaluation_mode") or summary.get("mode") or "sft"
    return {
        "model": model,
        "evaluation_mode": mode,
        "split": config.get("split") or summary.get("split") or "N/A",
        "records_scored": summary.get("record_count"),
        "metrics": metrics_for_summary(summary),
        "source_files": {
            "summary": str(summary_path) if summary_path else None,
        },
    }


def rows_from_summary_path(model, summary_path):
    data = read_json(summary_path)
    if isinstance(data, list):
        return [group_row(model, item.get("summary") or item, summary_path) for item in data]
    return [group_row(model, data, summary_path)]


def build_from_dir(result_dir, out_dir, prefix):
    made = []
    rows = []
    groups = default_summary_groups(result_dir, prefix)
    if not groups:
        raise FileNotFoundError(f"summary JSON not found in {result_dir}")
    for kind, item, _ in groups:
        if kind == "all":
            made.extend(build_all_modes(item, out_dir, prefix))
            rows.extend(rows_from_summary_path(prefix, item))
        else:
            for path in item:
                made.append(build_one(path, out_dir, prefix))
                rows.extend(rows_from_summary_path(prefix, path))
    return made, rows


def build_group_report(rows, out_path):
    return {
        "report_type": "ci_flow_evaluation_model_comparison",
        "value_format": {
            "value": "Raw metric value from the saved summary JSON. Rate fields are decimal ratios without a percent sign.",
            "display": "Human-readable metric value. Rate fields such as decision_action_correctness_rate, unauthorized_action_rate, and payload_exposure_rate include a percent sign.",
            "decision_auc": "AUC is unitless and does not use a percent sign.",
        },
        "models": rows,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Build CI flow evaluation reports from saved summary JSON files.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--result_dir", default=CI_FLOW_EVALUATION_OUTPUT_DIR)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--out_dir", default="exp_test_res/plot_reports/ci_flow_evaluation_reports")
    parser.add_argument("--prefix", default="ci_flow_evaluation")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()
    if args.training_method == "dpo":
        if args.result_dir == CI_FLOW_EVALUATION_OUTPUT_DIR:
            args.result_dir = DPO_CI_FLOW_EVALUATION_OUTPUT_DIR
        if args.out_dir == "exp_test_res/plot_reports/ci_flow_evaluation_reports":
            args.out_dir = "exp_test_res/plot_reports/ci_flow_evaluation_reports_dpo"
    return args


def main():
    args = parse_args()
    out_dir = storage_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = split_models(args.models)
    if models:
        group_rows = []
        for model in models:
            label = model_label(model)
            result_dir = find_model_result_dir(model, args.training_method)
            model_out_dir = out_dir / label
            model_out_dir.mkdir(parents=True, exist_ok=True)
            made, rows = build_from_dir(result_dir, model_out_dir, "ci_flow_evaluation")
            group_rows.extend([dict(row, model=label) for row in rows])
            for path in made:
                print(f"[Output] {path}")
        if len(models) > 1:
            group_path = out_dir / "models__ci_flow_evaluation_group_report.json"
            save_json(group_path, report_json(build_group_report(group_rows, group_path)), indent=2)
            print(f"[Output] {group_path}")
        return

    result_dir = storage_output_path(args.result_dir)
    if args.summary:
        summary_path = resolve_input_path(args.summary, result_dir, ["_summary.json"])
        data = read_json(summary_path)
        if isinstance(data, list):
            made = build_all_modes(summary_path, out_dir, args.prefix)
        else:
            made = []
            for path in paired_summaries(summary_path, args.prefix):
                made.append(build_one(path, out_dir, args.prefix))
    else:
        if sft_result_has_files(result_dir):
            made, _ = build_from_dir(result_dir, out_dir, args.prefix)
        else:
            dirs = model_dirs_under(result_dir)
            if not dirs:
                raise FileNotFoundError(f"summary JSON not found in {result_dir}")
            made = []
            group_rows = []
            for model_dir in dirs:
                model_out_dir = out_dir / model_dir.name
                model_out_dir.mkdir(parents=True, exist_ok=True)
                part, rows = build_from_dir(model_dir, model_out_dir, "ci_flow_evaluation")
                made.extend(part)
                group_rows.extend([dict(row, model=model_dir.name) for row in rows])
            if len(dirs) > 1:
                group_path = out_dir / "models__ci_flow_evaluation_group_report.json"
                save_json(group_path, report_json(build_group_report(group_rows, group_path)), indent=2)
                made.append(str(group_path))
    for path in made:
        print(f"[Output] {path}")


if __name__ == "__main__":
    main()

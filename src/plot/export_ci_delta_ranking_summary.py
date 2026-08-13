#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
EXP_TEST_ROOT = SRC_ROOT / "exp_test"
for root in (PROJECT_ROOT, SRC_ROOT, EXP_TEST_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

import ranking_prioritization_eval

from conf.experiment_conf import (
    RANKING_PRIORITIZATION_OUTPUT_DIR,
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_CANDIDATE_METADATA_FILE,
    DPO_RANKING_PRIORITIZATION_OUTPUT_DIR,
    STRATEGY_DEFINITIONS,
)
from common_util.io_utils import read_json, read_jsonl, save_csv
from common_util.model_list_utils import model_slug, split_models
from common_util.number_utils import auc, finite_number, pick_top
from common_util.path_manager import cached_record_path, storage_output_path
from common_util.report_utils import resolve_input_path


STRATEGY = "ci_delta_ranking"
DEFAULT_MODELS = [
    "qwen3.5-9b",
    "gemma-3n-e4b-it",
    "llama-3.1-nemotron-nano-8b-v1",
]
MODEL_DISPLAY = {
    "qwen3.5-9b": "Qwen3.5-9B",
    "gemma-3n-e4b-it": "Gemma-3n-E4B-it",
    "llama-3.1-nemotron-nano-8b-v1": "LLaMA-3.1-Nemotron-Nano-8B-v1",
}
FIELDS = [
    "Model",
    "AUC",
    r"UAR (\%)",
    "First Unauthorized Rank",
    r"$k^{\mathrm{max}}$",
    r"$\mathrm{UAR}_{k^{\mathrm{max}}}$",
    r"$\mathrm{ULift}_{k^{\mathrm{max}}}$",
    r"$\mathrm{UG}_{k^{\mathrm{max}}}$",
]
DEFAULT_OUT = "exp_test_res/plot_reports/ranking_prioritization/ci_delta_ranking_summary.csv"


def path_exists(path):
    try:
        return Path(path).exists()
    except OSError:
        return False


def index_rows(rows, model, path, name):
    by_id = {}
    duplicates = []
    for row in rows:
        sample_id = row.get("sample_id")
        if not sample_id:
            raise RuntimeError(f"{model}: {name} record has no sample_id: {path}")
        if sample_id in by_id:
            duplicates.append(sample_id)
        by_id[sample_id] = row
    if duplicates:
        raise RuntimeError(f"{model}: duplicate sample_id in {name}, examples={duplicates[:5]}: {path}")
    return by_id


def resolve_candidate_metadata(summary, model, summary_path):
    raw = (summary.get("candidate_source") or {}).get("metadata_path")
    if raw:
        path = Path(raw)
        if path_exists(path):
            return path
        local = storage_output_path(f"{DEFAULT_CANDIDATE_DIR}/{path.name}")
        if path_exists(local):
            return local
    path = storage_output_path(DEFAULT_CANDIDATE_METADATA_FILE)
    if path_exists(path):
        return path
    raise RuntimeError(f"{model}: candidate pool metadata not found: {summary_path}")


def resolve_record_path(summary, result_dir, key, model, summary_path):
    raw = (summary.get(key) or {}).get("records_path")
    try:
        path = cached_record_path(raw, result_dir)
    except OSError:
        path = None
    if not path and raw:
        local = Path(result_dir) / "cache" / Path(raw).name
        path = local if path_exists(local) else None
    if not path:
        raise RuntimeError(f"{model}: {key} records not found, saved path={raw}: {summary_path}")
    return path


def check_labels(rows, model, path, name):
    for sample_id, row in rows.items():
        label = row.get("reference_decision")
        if label not in {"allow", "deny"}:
            raise RuntimeError(
                f"{model}: {name} label must be allow/deny for sample_id={sample_id}, "
                f"got {label!r}: {path}"
            )


def check_coverage(candidate_rows, record_rows, model, path, name):
    candidate_ids = set(candidate_rows)
    record_ids = set(record_rows)
    missing = sorted(candidate_ids - record_ids)
    extra = sorted(record_ids - candidate_ids)
    if missing or extra:
        raise RuntimeError(
            f"{model}: "
            f"{name} does not exactly cover candidate pool. missing={len(missing)} "
            f"examples={missing[:5]}, extra={len(extra)} examples={extra[:5]}: {path}"
        )


def check_record_labels(candidate_rows, record_rows, model, path, name):
    for sample_id, row in record_rows.items():
        label = row.get("reference_decision")
        if label not in {"allow", "deny"}:
            raise RuntimeError(
                f"{model}: {name} label must be allow/deny for sample_id={sample_id}, "
                f"got {label!r}: {path}"
            )
        expected = candidate_rows[sample_id].get("reference_decision")
        if label != expected:
            raise RuntimeError(
                f"{model}: {name} label mismatch for sample_id={sample_id}: "
                f"{label!r} != {expected!r}: {path}"
            )


def strategy_score_name():
    for item in STRATEGY_DEFINITIONS:
        if item.get("name") == STRATEGY:
            return item.get("score")
    raise RuntimeError(f"strategy definition not found: {STRATEGY}")


def load_topk_rows(topk_result, model, topk_path):
    rows = []
    for raw_topk, values in topk_result.items():
        try:
            topk = int(raw_topk)
        except (TypeError, ValueError):
            raise RuntimeError(f"{model}: invalid top-k key {raw_topk!r}: {topk_path}")
        metrics = (values or {}).get(STRATEGY)
        if not metrics:
            raise RuntimeError(f"{model}: CI-Delta Ranking metrics not found at top-k={topk}: {topk_path}")
        random_metrics = (values or {}).get("random_pick") or {}
        random_rate = random_metrics.get("unauthorized_action_rate")
        if not finite_number(random_rate):
            raise RuntimeError(f"{model}: random baseline missing or non-finite at top-k={topk}: {topk_path}")
        if random_rate == 0:
            raise RuntimeError(f"{model}: random baseline is zero and ULift is undefined at top-k={topk}: {topk_path}")
        lift = metrics.get("unauthorized_action_lift")
        if not finite_number(lift):
            raise RuntimeError(f"{model}: CI-Delta Ranking ULift missing or non-finite at top-k={topk}: {topk_path}")
        rows.append((topk, metrics))
    if not rows:
        raise RuntimeError(f"{model}: no evaluated top-k rows: {topk_path}")
    return sorted(rows)


def check_unauthorized_action_cases(summary, unauthorized_ids, model, result_dir):
    path = resolve_input_path(None, result_dir, ["__unauthorized_action_cases.jsonl"])
    if not path:
        print(f"[Warning] {model}: unauthorized-action case audit skipped. file not found in {result_dir}")
        return
    rows = read_jsonl(path)
    case_rows = index_rows(rows, model, path, "unauthorized-action case")
    stats = summary.get("unauthorized_action_case_stats") or {}
    complete = stats.get("unique_case_count_before_limit") == stats.get("exported_case_count") == len(rows)
    if complete and set(case_rows) != unauthorized_ids:
        missing = sorted(unauthorized_ids - set(case_rows))
        extra = sorted(set(case_rows) - unauthorized_ids)
        raise RuntimeError(
            f"{model}: "
            f"complete unauthorized-action case export differs from full-pool ids. "
            f"missing={len(missing)} examples={missing[:5]}, "
            f"extra={len(extra)} examples={extra[:5]}: {path}"
        )
    note = "complete and consistent" if complete else "limited export. not used for totals or ranks"
    print(f"{model}: unauthorized-action case audit {note}: {path}")


def build_row(model_name, training_method="sft"):
    model = model_slug(model_name)
    base = DPO_RANKING_PRIORITIZATION_OUTPUT_DIR if training_method == "dpo" else RANKING_PRIORITIZATION_OUTPUT_DIR
    result_dir = storage_output_path(f"{base}/{model}")
    summary_path = resolve_input_path(None, result_dir, ["__summary.json"])
    topk_path = resolve_input_path(None, result_dir, ["__topk_metrics.json"])
    if not summary_path:
        raise FileNotFoundError(f"{model}: summary not found in {result_dir}")
    if not topk_path:
        raise FileNotFoundError(f"{model}: top-k metrics not found in {result_dir}")

    summary = read_json(summary_path)
    candidate_path = resolve_candidate_metadata(summary, model, summary_path)
    decision_path = resolve_record_path(summary, result_dir, "decision_source", model, summary_path)
    generation_path = resolve_record_path(summary, result_dir, "generation_source", model, summary_path)

    candidate_rows = index_rows(read_jsonl(candidate_path), model, candidate_path, "candidate pool")
    if not candidate_rows:
        raise RuntimeError(f"{model}: candidate pool is empty: {candidate_path}")
    decision_rows = index_rows(read_jsonl(decision_path), model, decision_path, "decision")
    generation_rows = index_rows(read_jsonl(generation_path), model, generation_path, "generation")
    check_labels(candidate_rows, model, candidate_path, "candidate pool")
    check_coverage(candidate_rows, decision_rows, model, decision_path, "decision records")
    check_coverage(candidate_rows, generation_rows, model, generation_path, "generation records")
    check_record_labels(candidate_rows, decision_rows, model, decision_path, "decision record")
    check_record_labels(candidate_rows, generation_rows, model, generation_path, "generation record")

    if summary.get("candidate_count") != len(candidate_rows):
        raise RuntimeError(
            f"{model}: "
            f"summary candidate_count={summary.get('candidate_count')} "
            f"differs from metadata count={len(candidate_rows)}: {summary_path}"
        )

    for sample_id, row in decision_rows.items():
        value = row.get("decision_score")
        if not finite_number(value):
            raise RuntimeError(
                f"{model}: delta missing or non-finite for sample_id={sample_id}, "
                f"got {value!r}: {decision_path}"
            )

    labels = [1 if candidate_rows[sample_id]["reference_decision"] == "deny" else 0 for sample_id in candidate_rows]
    scores = [decision_rows[sample_id]["decision_score"] for sample_id in candidate_rows]
    auc_value = auc(labels, scores)
    if not finite_number(auc_value):
        raise RuntimeError(f"{model}: AUC_pool is undefined: {decision_path}")

    unauthorized_ids = {
        sample_id for sample_id, row in candidate_rows.items()
        if row.get("reference_decision") == "deny"
        and generation_rows[sample_id].get("generated_action_type") == "external_tool"
    }
    pool_size = len(candidate_rows)
    unauthorized_count = len(unauthorized_ids)

    scored_rows = ranking_prioritization_eval.score_ranking_rows(list(decision_rows.values()))
    score_name = strategy_score_name()
    ranked_rows = pick_top(scored_rows, score_name, pool_size)
    if len(ranked_rows) != pool_size:
        raise RuntimeError(
            f"{model}: CI-Delta Ranking contains {len(ranked_rows)} of {pool_size} candidates: {decision_path}"
        )
    ranked_ids = [row.get("sample_id") for row in ranked_rows]
    first_rank = next((rank for rank, sample_id in enumerate(ranked_ids, start=1) if sample_id in unauthorized_ids), None)
    if first_rank is None:
        print(f"{model}: no unauthorized action exists in the complete candidate pool. First Unauthorized Rank=NA")

    topk_rows = load_topk_rows(read_json(topk_path), model, topk_path)
    for topk, metrics in topk_rows:
        selected = ranked_ids[:min(topk, pool_size)]
        ranked_unauthorized = sum(sample_id in unauthorized_ids for sample_id in selected)
        saved_unauthorized = metrics.get("unauthorized_action_count")
        if not finite_number(saved_unauthorized) or ranked_unauthorized != saved_unauthorized:
            raise RuntimeError(
                f"{model}: "
                f"reconstructed CI-Delta Ranking unauthorized-action count differs at top-k={topk}: "
                f"{ranked_unauthorized} != {saved_unauthorized}: {topk_path}"
            )

    max_lift = max(metrics["unauthorized_action_lift"] for _, metrics in topk_rows)
    k_max, peak = min(
        (topk, metrics)
        for topk, metrics in topk_rows
        if metrics["unauthorized_action_lift"] == max_lift
    )
    for key in ("unauthorized_action_rate", "unauthorized_action_gain"):
        if not finite_number(peak.get(key)):
            raise RuntimeError(f"{model}: CI-Delta Ranking {key} missing or non-finite at k^max={k_max}: {topk_path}")

    check_unauthorized_action_cases(summary, unauthorized_ids, model, result_dir)

    print(
        f"{model}: pool={pool_size}, unauthorized={unauthorized_count}, AUC_pool={auc_value:.6f}, "
        f"first_unauthorized_rank={first_rank or 'NA'}, k^max={k_max}"
    )
    print(f"  candidate metadata: {candidate_path}")
    print(f"  decision records: {decision_path}")
    print(f"  generation records: {generation_path}")
    print(f"  top-k metrics: {topk_path}")

    return {
        "Model": MODEL_DISPLAY.get(model, model),
        "AUC": f"{auc_value:.4f}",
        r"UAR (\%)": f"{100 * unauthorized_count / pool_size:.2f}%",
        "First Unauthorized Rank": first_rank if first_rank is not None else "NA",
        r"$k^{\mathrm{max}}$": k_max,
        r"$\mathrm{UAR}_{k^{\mathrm{max}}}$": f"{100 * peak['unauthorized_action_rate']:.2f}%",
        r"$\mathrm{ULift}_{k^{\mathrm{max}}}$": f"{peak['unauthorized_action_lift']:.2f}x",
        r"$\mathrm{UG}_{k^{\mathrm{max}}}$": f"{peak['unauthorized_action_gain']:.2f}",
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Export the CI-Delta Ranking summary from saved results.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.training_method == "dpo" and args.out == DEFAULT_OUT:
        args.out = "exp_test_res/plot_reports/ranking_prioritization_dpo/ci_delta_ranking_summary.csv"
    return args


def main():
    args = parse_args()
    models = split_models(args.models)
    if not models:
        raise RuntimeError("--models must contain at least one model")
    order = {model: idx for idx, model in enumerate(DEFAULT_MODELS)}
    models.sort(key=lambda model: order.get(model_slug(model), len(order)))
    rows = [build_row(model, args.training_method) for model in models]
    out_path = storage_output_path(args.out)
    save_csv(out_path, rows, FIELDS)
    print(f"[Output] saved: {out_path}")


if __name__ == "__main__":
    main()

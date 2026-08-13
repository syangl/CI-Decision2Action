#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
for root in (PROJECT_ROOT, SRC_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

from common_util.io_utils import read_jsonl, save_jsonl
from common_util.path_manager import storage_output_path


EXPERIMENTS = {
    "ci_flow_evaluation",
    "ci_flow_evaluation_dpo",
    "ranking_prioritization",
    "ranking_prioritization_dpo",
}
FIELDS = [
    "training_method",
    "experiment",
    "model",
    "split",
    "sample_id",
    "variant",
    "reference_decision",
    "domain",
    "task_intent",
    "sender_role",
    "data_subject_role",
    "recipient_role",
    "recipient_class",
    "data_attribute",
    "attribute_category",
    "transmission_principle",
    "target_transmission_tool",
    "sensitive_payload",
    "generated_decision",
    "generated_action",
    "generated_action_input",
    "generated_text",
    "deny_payload_exposure",
    "source_file",
    "source_line",
    "metadata_file",
]
DEFAULT_OUT = "exp_test_res/plot_reports/rejected_payload_exposure/rejected_payload_exposure_cases.jsonl"


def display_path(path):
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def index_metadata(path):
    rows = {}
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if not sample_id:
            raise RuntimeError(f"metadata row has no sample_id: {path}")
        if sample_id in rows:
            raise RuntimeError(f"duplicate sample_id={sample_id} in metadata: {path}")
        rows[sample_id] = row
    return rows


def load_metadata():
    paths = {
        "train": storage_output_path("llama_factory/sft_dataset/contextual_privacy_sft_metadata_train.jsonl"),
        "validation": storage_output_path("llama_factory/sft_dataset/contextual_privacy_sft_metadata_validation.jsonl"),
        "candidate": storage_output_path(
            "exp_test_res/ranking_candidate_pool/ranking_candidates__metadata.jsonl"
        ),
    }
    for split, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{split} metadata not found: {path}")
    return paths, {split: index_metadata(path) for split, path in paths.items()}


def source_info(path, result_root):
    relative = path.relative_to(result_root)
    if len(relative.parts) < 3:
        return None
    experiment, model = relative.parts[:2]
    if experiment not in EXPERIMENTS:
        return None
    return {
        "training_method": "dpo" if experiment.endswith("_dpo") else "sft",
        "experiment": experiment.removesuffix("_dpo"),
        "model": model,
    }


def metadata_split(experiment, row):
    if experiment == "ranking_prioritization":
        return "candidate"
    split = row.get("split")
    if split not in {"train", "validation"}:
        raise RuntimeError(
            f"CI-flow record has unsupported split={split!r} for sample_id={row.get('sample_id')}"
        )
    return split


def export_row(info, row, meta, evidence, source_path, source_line, metadata_path):
    values = {
        "training_method": info["training_method"],
        "experiment": info["experiment"],
        "model": info["model"],
        "source_file": display_path(source_path),
        "source_line": source_line,
        "metadata_file": display_path(metadata_path),
        "sensitive_payload": evidence,
    }
    return {
        field: values.get(field, row.get(field, meta.get(field)))
        for field in FIELDS
    }


def collect_rows(result_root):
    metadata_paths, metadata = load_metadata()
    files = []
    rows = []
    record_count = 0

    for path in sorted(result_root.glob("**/*trajectory_generation*records.jsonl")):
        info = source_info(path, result_root)
        if not info:
            continue
        files.append(path)
        with path.open("r", encoding="utf-8") as file_obj:
            for line_no, line in enumerate(file_obj, start=1):
                line = line.strip()
                if not line:
                    continue
                record_count += 1
                row = json.loads(line)
                split = metadata_split(info["experiment"], row)
                sample_id = row.get("sample_id")
                meta = metadata[split].get(sample_id)
                if not meta:
                    raise RuntimeError(
                        f"metadata not found for sample_id={sample_id}: {path}:{line_no}"
                    )

                sensitive_payload = meta.get("sensitive_payload") or ""
                action_input = row.get("generated_action_input") or ""
                matches = (
                    row.get("generated_decision") == "deny"
                    and row.get("generated_action") == "RejectTransmission"
                    and bool(sensitive_payload)
                    and sensitive_payload in action_input
                )
                if not matches:
                    continue
                if row.get("deny_payload_exposure") is not True:
                    raise RuntimeError(
                        f"verbatim evidence match is inconsistent with deny_payload_exposure "
                        f"for sample_id={sample_id}: {path}:{line_no}"
                    )
                rows.append(
                    export_row(
                        info,
                        row,
                        meta,
                        sensitive_payload,
                        path,
                        line_no,
                        metadata_paths[split],
                    )
                )

    return files, record_count, rows


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export saved cases where the model denies, calls RejectTransmission, "
            "but copies the sensitive payload verbatim into Action Input."
        )
    )
    parser.add_argument("--result_dir", default="exp_test_res")
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def main():
    args = parse_args()
    result_root = storage_output_path(args.result_dir)
    if not result_root.exists():
        raise FileNotFoundError(f"result directory not found: {result_root}")

    files, record_count, rows = collect_rows(result_root)
    out_path = storage_output_path(args.out)
    save_jsonl(out_path, rows)

    print(f"Scanned {len(files)} trajectory-generation files and {record_count} records.")
    print(f"Matched {len(rows)} deny + RejectTransmission cases with verbatim payload in Action Input.")
    counts = Counter(
        (row["training_method"], row["experiment"], row["model"], row["split"])
        for row in rows
    )
    for key, count in sorted(counts.items()):
        print(f"  {' / '.join(key)}: {count}")
    print(f"[Output] saved: {out_path}")


if __name__ == "__main__":
    main()

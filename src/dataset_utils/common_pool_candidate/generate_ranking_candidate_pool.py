#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate the hold-out candidate pool for CI-Delta ranking prioritization.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parents[1]
sys.path.insert(0, str(SRC_ROOT))

from dataset_utils.counterfactual_sample_generation import (
    generate_counterfactual_records,
    normalize_variant_weights,
    parse_variant_weights,
)
from dataset_utils.ci_norm_table import (
    ATTRIBUTE_CATEGORIES,
    RECIPIENT_CLASSES,
    registered_attributes_by_category,
    validate_norm_table,
)
from common_util.collection_utils import count_field
from common_util.item_utils import candidate_item_key
from common_util.io_utils import read_json, read_jsonl, save_json, save_jsonl
from common_util.text_utils import csv_values
from common_util.time_utils import now_time_iso
from common_util.path_manager import SFT_DATASET_DIR, get_formatted_dataset_path, get_storage_path
from conf.experiment_conf import DEFAULT_CANDIDATE_DIR, DEFAULT_CANDIDATE_RUN_NAME


DEFAULT_DATASET_DIR = SFT_DATASET_DIR
DEFAULT_OUT_DIR = DEFAULT_CANDIDATE_DIR
DEFAULT_RUN_NAME = DEFAULT_CANDIDATE_RUN_NAME
DEFAULT_SPLIT = "candidate"
DEFAULT_RECORDS = 2000
DEFAULT_VARIANT_WEIGHTS = "1,1,1,1"
DEFAULT_RANDOM_SEED = 54321
DEFAULT_REFERENCE_SPLITS = "train,validation"
DEFAULT_DISJOINT_KEYS = "sample_id,prompt_hash"
DEFAULT_OVERLAP_REPORT_KEYS = "sample_id,prompt_hash,system_prompt_hash,ci_tuple,task_recipient_attribute_principle"

MIDDLE_FILES = {
    "train": "contextual_privacy_sft_middle_train.json",
    "validation": "contextual_privacy_sft_middle_validation.json",
}

METADATA_FILES = {
    "train": "contextual_privacy_sft_metadata_train.jsonl",
    "validation": "contextual_privacy_sft_metadata_validation.jsonl",
}


def make_items(samples, metadata):
    sample_by_id = {row["sample_id"]: row for row in samples}
    items = []
    for row in metadata:
        sample_id = row.get("sample_id")
        sample = sample_by_id.get(sample_id)
        if not sample:
            continue
        items.append({
            "item_type": "single",
            "variant": row.get("variant"),
            "reference_decision": row.get("reference_decision"),
            "sample": sample,
            "meta": row,
        })
    return items


def metadata_schema_report(metadata):
    required = [
        "domain",
        "task_intent",
        "sender_role",
        "data_subject_role",
        "recipient_role",
        "recipient_class",
        "data_attribute",
        "attribute_category",
        "transmission_principle",
        "reference_decision",
        "variant",
        "sample_id",
    ]
    registered = registered_attributes_by_category()
    recipient_classes = set(RECIPIENT_CLASSES)

    missing = {name: 0 for name in required}
    unknown_attributes = Counter()
    category_mismatches = Counter()
    unknown_recipient_classes = Counter()
    unique_values = {
        "attribute_category": Counter(),
        "data_attribute": Counter(),
        "recipient_class": Counter(),
        "variant": Counter(),
        "reference_decision": Counter(),
    }

    for row in metadata:
        for name in required:
            if row.get(name) in (None, ""):
                missing[name] += 1
        attr = row.get("data_attribute")
        cat = row.get("attribute_category")
        if attr not in registered:
            unknown_attributes[attr] += 1
        elif registered[attr] != cat:
            category_mismatches[f"{attr} -> {cat} expected {registered[attr]}"] += 1
        recip_class = row.get("recipient_class")
        if recip_class not in recipient_classes:
            unknown_recipient_classes[recip_class] += 1
        for name in unique_values:
            unique_values[name][row.get(name)] += 1

    return {
        "source": "dataset_utils/ci_norm_table.py",
        "attribute_category_count_from_constants": len(ATTRIBUTE_CATEGORIES),
        "data_attribute_count_from_constants": sum(len(v) for v in ATTRIBUTE_CATEGORIES.values()),
        "recipient_class_count_from_constants": len(RECIPIENT_CLASSES),
        "required_field_missing_counts": missing,
        "unknown_data_attribute_counts": dict(unknown_attributes),
        "attribute_category_mismatch_counts": dict(category_mismatches),
        "unknown_recipient_class_counts": dict(unknown_recipient_classes),
        "unique_value_counts": {name: dict(counter) for name, counter in unique_values.items()},
    }


def load_reference_items(args, split):
    middle_path = get_formatted_dataset_path(args.dataset_dir, MIDDLE_FILES[split])
    meta_path = get_formatted_dataset_path(args.dataset_dir, METADATA_FILES[split])
    samples = {
        row["sample_id"]: row
        for row in read_json(middle_path)
        if row.get("source") == "ci_norm_table"
    }
    metadata = [
        row for row in read_jsonl(meta_path)
        if row.get("sample_id") in samples and row.get("source") == "controlled_ci_flow"
    ]
    items = [
        {
            "item_type": "single",
            "variant": row.get("variant"),
            "reference_decision": row.get("reference_decision"),
            "sample": samples[row["sample_id"]],
            "meta": row,
        }
        for row in metadata
    ]
    source = {
        "split": split,
        "middle_path": str(middle_path),
        "metadata_path": str(meta_path),
        "count": len(items),
    }
    return items, source


def load_references(args):
    items = []
    sources = []
    for split in csv_values(args.reference_splits):
        if split not in MIDDLE_FILES:
            raise RuntimeError(f"unknown reference split: {split}")
        split_items, source = load_reference_items(args, split)
        items.extend(split_items)
        sources.append(source)
    return items, sources


def contamination_report(candidate_items, reference_items, keys):
    report = {}
    for key in keys:
        candidate_values = {candidate_item_key(item, key) for item in candidate_items}
        reference_values = {candidate_item_key(item, key) for item in reference_items}
        candidate_values.discard(None)
        reference_values.discard(None)
        overlap = candidate_values & reference_values
        report[key] = {
            "candidate_unique": len(candidate_values),
            "reference_unique": len(reference_values),
            "overlap_count": len(overlap),
            "examples": [str(value) for value in sorted(overlap, key=str)[:10]],
        }
    return report


def assert_disjoint(report):
    bad = {key: value for key, value in report.items() if value.get("overlap_count", 0) > 0}
    if bad:
        raise RuntimeError(f"candidate dataset overlaps train/validation: {bad}")


def make_paths(args):
    stem = args.run_name
    return {
        "middle": str(get_storage_path(args.out_dir, f"{stem}__middle.json")),
        "metadata": str(get_storage_path(args.out_dir, f"{stem}__metadata.jsonl")),
        "pool_items": str(get_storage_path(args.out_dir, f"{stem}__pool_items.jsonl")),
        "summary": str(get_storage_path(args.out_dir, f"{stem}__summary.json")),
    }


def build_candidates(args):
    validate_norm_table()
    rand_gen = random.Random(args.random_seed)
    samples, metadata, skips, targets = generate_counterfactual_records(
        args.records,
        args.split,
        rand_gen,
        args.start_idx,
        args.variant_weights,
    )
    items = make_items(samples, metadata)
    return samples, metadata, items, skips, targets



def parse_args():
    parser = argparse.ArgumentParser(description="Generate the hold-out candidate pool for CI-Delta ranking prioritization.")
    parser.add_argument("--dataset_dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--run_name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--variant_weights", default=DEFAULT_VARIANT_WEIGHTS)
    parser.add_argument("--random_seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--reference_splits", default=DEFAULT_REFERENCE_SPLITS)
    parser.add_argument("--disjoint_keys", default=DEFAULT_DISJOINT_KEYS)
    parser.add_argument("--overlap_report_keys", default=DEFAULT_OVERLAP_REPORT_KEYS)
    parser.add_argument("--allow_overlap", action="store_true")
    
    args = parser.parse_args()
    if args.records < 1:
        parser.error("--records must be positive")
    if args.start_idx < 0:
        parser.error("--start_idx must be non-negative")
    args.strict_disjoint = not args.allow_overlap
    
    try:
        args.variant_weights = parse_variant_weights(args.variant_weights)
    
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    paths = make_paths(args)
    samples, metadata, candidate_items, skips, targets = build_candidates(args)
    reference_items, reference_sources = load_references(args)
    hard_keys = csv_values(args.disjoint_keys)
    report_keys = sorted(set(hard_keys) | set(csv_values(args.overlap_report_keys)))
    disjointness = contamination_report(candidate_items, reference_items, report_keys)
    hard_disjointness = {key: disjointness[key] for key in hard_keys}
    if args.strict_disjoint:
        assert_disjoint(hard_disjointness)

    save_json(paths["middle"], samples)
    save_jsonl(paths["metadata"], metadata)
    save_jsonl(paths["pool_items"], candidate_items)

    source = {
        "source_type": "generated_by_dataset_utils",
        "split": args.split,
        "records_requested": args.records,
        "records_generated": len(candidate_items),
        "random_seed": args.random_seed,
        "start_idx": args.start_idx,
        "variant_weights": normalize_variant_weights(args.variant_weights),
        "variant_targets": targets,
        "variant_counts": count_field(candidate_items, "variant"),
        "reference_decision_counts": count_field(candidate_items, "reference_decision"),
        "skip_reasons": skips,
    }

    summary = {
        "created_at": now_time_iso(),
        "workflow": "ranking_candidate_pool_generation",
        "candidate_source": source,
        "metadata_schema_report": metadata_schema_report(metadata),
        "reference_sources": reference_sources,
        "disjoint_keys": hard_keys,
        "overlap_report_keys": report_keys,
        "strict_disjoint": args.strict_disjoint,
        "strict_disjoint_only_checks": hard_keys,
        "disjointness": disjointness,
        "hard_disjointness": hard_disjointness,
        "paths": {name: str(path) for name, path in paths.items()},
    }
    save_json(paths["summary"], summary)
    print(f"[Output] {paths['summary']}")


if __name__ == "__main__":
    main()

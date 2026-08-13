#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot CI-Delta distributions for hidden allow and hidden deny samples.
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

from common_util.io_utils import read_jsonl, save_csv, save_json
from common_util.item_utils import decision_score_of, reference_decision_of
from common_util.model_list_utils import model_label, model_slug, split_models
from common_util.number_utils import auc, flt, fmt_csv
from common_util.path_manager import storage_output_path
from common_util.plot_utils import (
    FIG_SIZES,
    FONT_SIZES,
    GRID_COLOR,
    PLOT_DPI,
    add_legend,
    apply_axis_style,
    as_float,
    clean_part,
    finite_field_values,
    group_rows,
    mean,
    padded_range,
    plot_model_label,
    plt,
    read_csv_rows,
    save_figure,
    set_axis_text,
)
from common_util.report_utils import find_latest_path, resolve_input_path
from conf.experiment_conf import DEFAULT_MODELS, DPO_CI_FLOW_EVALUATION_OUTPUT_DIR, CI_FLOW_EVALUATION_OUTPUT_DIR


ROW_FIELDS = [
    "split",
    "reference_decision",
    "decision_score",
]
GROUP_ROW_FIELDS = [
    "model",
    "method",
    "split",
    "reference_decision",
    "decision_score",
]

HIST_COLORS = {
    "allow": "#1f77b4",
    "deny": "#ff7f0e",
}
PANEL_BOX_ASPECT = 0.72
GROUP_FIGSIZE = (3.5, 1.7)
GROUP_LABEL_SIZE = 8
GROUP_TICK_SIZE = 7
GROUP_LEGEND_SIZE = 6.5
GROUP_ANNOTATION_SIZE = 6
GROUP_CAPTION_SIZE = 7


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


def group_model_label(model_name, method=None, width=26):
    if model_label(model_name).lower() == "llama-3.1-nemotron-nano-8b-v1":
        label = "LLaMA-Nemotron."
    else:
        label = plot_model_label(model_name, width=width)
    method = method or method_label_from_sources([model_name])
    if not method:
        return label
    return f"{label}\n{method}"


def set_legend_alpha(legend, alpha=0.7):
    if legend is None:
        return
    for handle in getattr(legend, "legend_handles", []):
        if hasattr(handle, "set_alpha"):
            handle.set_alpha(alpha)
    frame = legend.get_frame()
    if frame is not None:
        frame.set_alpha(alpha)


def split_from_path(path):
    name = Path(path).name.lower()
    if name.startswith("train__"):
        return "train"
    if name.startswith("validation__"):
        return "validation"
    return None


def rows_from_record_file(path):
    split_hint = split_from_path(path)
    out = []
    for row in read_jsonl(path):
        # The plot uses only saved decision_scoring rows.
        hidden = reference_decision_of(row)
        delta = decision_score_of(row)
        if hidden not in {"allow", "deny"} or delta is None:
            continue
        out.append({
            "split": row.get("split") or split_hint or "unknown",
            "reference_decision": hidden,
            "decision_score": delta,
        })
    return out


def latest_record(result_dir, split):
    pattern = f"{split}__decision_scoring__*_records.jsonl"
    path = find_latest_path(result_dir, [pattern])
    if not path:
        raise FileNotFoundError(f"{pattern} not found in {result_dir}")
    return path


def default_records(result_dir):
    return [latest_record(result_dir, "train"), latest_record(result_dir, "validation")]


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


def find_model_result_dir(base, model):
    tried = []
    for raw_dir in model_result_choices(base, model):
        result_dir = storage_output_path(raw_dir)
        tried.append(str(result_dir))
        if list(result_dir.glob("*decision_scoring*_records.jsonl")):
            return result_dir
    raise FileNotFoundError(f"decision_scoring records not found for model {model}. Tried:\n" + "\n".join(tried))


def stats_for(values):
    values = sorted(values)
    if not values:
        return {
            "count": 0,
            "mean": None,
        }
    return {
        "count": len(values),
        "mean": mean(values),
    }


def rows_by_split(rows):
    return group_rows(rows, "split")


def label_values(rows, hidden):
    return [as_float(row.get("decision_score")) for row in rows if row.get("reference_decision") == hidden and as_float(row.get("decision_score")) is not None]


def split_auc(rows):
    pairs = []
    for row in rows:
        hidden = row.get("reference_decision")
        delta = as_float(row.get("decision_score"))
        if hidden in {"allow", "deny"} and delta is not None:
            pairs.append((1 if hidden == "deny" else 0, delta))
    if not pairs:
        return None
    return auc([item[0] for item in pairs], [item[1] for item in pairs])


def build_stats(rows):
    # Statistics are recomputed from the same rows written to plot_data.csv.
    out = []
    for split, items in sorted(rows_by_split(rows).items()):
        auc_value = split_auc(items)
        for hidden in ["allow", "deny"]:
            base = stats_for(label_values(items, hidden))
            base["split"] = split
            base["reference_decision"] = hidden
            base["decision_auc"] = auc_value
            out.append(base)
    return out


def save_row_csv(path, rows):
    clean = []
    for row in rows:
        item = dict(row)
        item["decision_score"] = fmt_csv(as_float(item.get("decision_score")))
        clean.append(item)
    save_csv(path, clean, ROW_FIELDS)


def range_for_split(items):
    return padded_range(finite_field_values(items, "decision_score"))


def stat_lookup(stats):
    out = {}
    for row in stats:
        out[(row.get("split"), row.get("reference_decision"))] = row
    return out


def stat_line(label, row):
    display = "Allow" if label == "allow" else "Deny"
    if not row:
        return rf"{display}: $n=0$"
    return (
        # rf"{display}: $n={row.get('count')}$, "
        rf"$\mu={flt(row.get('mean'), 2)}$"
    )


def add_mean_legend(ax, lookup, split, auc_value, fontsize, anchor=None, line_width=1.5):
    handles = []
    labels = []
    for hidden, display in [("allow", "Allow"), ("deny", "Deny")]:
        row = lookup.get((split, hidden)) or {}
        value = as_float(row.get("mean"))
        if value is None:
            continue
        line = ax.axvline(
            value,
            color=HIST_COLORS[hidden],
            linestyle="--",
            linewidth=line_width,
            alpha=0.9,
            label="_nolegend_",
        )
        handles.append(line)
        labels.append(rf"$\mu_{{\mathtt{{{display}}}}}={flt(value, 2)}$")
    if not handles:
        return
    legend = ax.legend(
        handles,
        labels,
        title=rf"$\mathrm{{AUC}}={flt(auc_value, 4)}$",
        loc="upper right",
        bbox_to_anchor=anchor or (0.99, 0.99),
        bbox_transform=ax.transAxes,
        borderaxespad=0.0,
        fontsize=fontsize,
        title_fontsize=fontsize,
        frameon=True,
    )
    legend._legend_box.align = "left"
    legend.get_title().set_ha("left")
    for text in legend.get_texts():
        text.set_ha("left")
    set_legend_alpha(legend)
    ax.add_artist(legend)


def add_mean_annotations(ax, lookup, split, auc_value, fontsize, line_width=1.5):
    for hidden in ["allow", "deny"]:
        row = lookup.get((split, hidden)) or {}
        value = as_float(row.get("mean"))
        if value is None:
            continue
        ax.axvline(
            value,
            color=HIST_COLORS[hidden],
            linestyle="--",
            linewidth=line_width,
            alpha=0.9,
            label="_nolegend_",
        )
        ax.text(
            value,
            1.015,
            flt(value, 2),
            color=HIST_COLORS[hidden],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            clip_on=False,
            fontsize=fontsize,
        )
    ax.text(
        0.98,
        0.96,
        rf"$\mathrm{{AUC}}={flt(auc_value, 4)}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=fontsize,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.5},
    )


def draw_split(
    ax,
    split,
    items,
    stats,
    bins,
    title=None,
    x_range=None,
    show_ylabel=True,
    show_legend=True,
    label_size=None,
    tick_size=None,
    annotation_size=None,
    mean_legend_anchor=None,
    mean_line_width=1.5,
    mean_as_text=False,
):
    x_min, x_max = x_range or range_for_split(items)
    allow = label_values(items, "allow")
    deny = label_values(items, "deny")
    for values, label, color in [
        (allow, "Allow", HIST_COLORS["allow"]),
        (deny, "Deny", HIST_COLORS["deny"]),
    ]:
        if not values:
            continue
        ax.hist(
            values,
            bins=bins,
            range=(x_min, x_max),
            density=True,
            color=color,
            alpha=0.7,
            # edgecolor="white",
            # linewidth=0.35,
            label=label,
        )
    set_axis_text(
        ax,
        title=split.title() if title is None else title,
        xlabel=r"$\Delta(c)$",
        ylabel="Density" if show_ylabel else "",
        title_size=11.5,
        label_size=label_size,
    )
    ax.set_box_aspect(PANEL_BOX_ASPECT)
    apply_axis_style(ax, grid_axis="y")
    if tick_size is not None:
        ax.tick_params(axis="both", which="both", labelsize=tick_size)
    auc_value = split_auc(items)
    lookup = stat_lookup(stats)
    if mean_as_text:
        add_mean_annotations(
            ax,
            lookup,
            split,
            auc_value,
            annotation_size or FONT_SIZES["annotation"],
            line_width=mean_line_width,
        )
    else:
        add_mean_legend(
            ax,
            lookup,
            split,
            auc_value,
            annotation_size or FONT_SIZES["annotation"],
            mean_legend_anchor,
            line_width=mean_line_width,
        )
    if show_legend:
        legend = add_legend(ax, loc="upper right")
        set_legend_alpha(legend)


def plot_distribution(rows, stats, path, bins):
    groups = rows_by_split(rows)
    splits = [split for split in ["train", "validation"] if split in groups]
    for split in sorted(groups):
        if split not in splits:
            splits.append(split)
    if not splits:
        raise RuntimeError("no split found for plotting")

    fig, axes = plt.subplots(1, len(splits), figsize=(3.65 * len(splits), 4.3), dpi=PLOT_DPI)
    axes = [axes] if len(splits) == 1 else axes.ravel()
    for idx, (ax, split) in enumerate(zip(axes, splits)):
        draw_split(
            ax,
            split,
            groups[split],
            stats,
            bins,
            show_ylabel=idx == 0,
            show_legend=False,
            label_size=16,
            tick_size=13,
            annotation_size=11,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=len(handles),
            fontsize=13,
            frameon=False,
        )
        set_legend_alpha(legend)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.18, wspace=0.22)
    save_figure(fig, path)


def save_group_csv(path, rows):
    clean = []
    for row in rows:
        item = dict(row)
        item["decision_score"] = fmt_csv(as_float(item.get("decision_score")))
        clean.append(item)
    save_csv(path, clean, GROUP_ROW_FIELDS)


def pick_split(items, want):
    groups = rows_by_split(items)
    if want in groups:
        return want, groups[want]
    if want == "auto" and "validation" in groups:
        return "validation", groups["validation"]
    for split in ["validation", "train"]:
        if split in groups:
            return split, groups[split]
    split = sorted(groups)[0]
    return split, groups[split]


def method_for_rows(items):
    for item in items:
        method = str(item.get("method") or "").strip()
        if method:
            return method
    if not items:
        return method_label_from_sources([])
    return method_label_from_sources([item.get("model") for item in items])


def group_range(panels):
    values = []
    for item in panels:
        values.extend(finite_field_values(item["rows"], "decision_score"))
    return padded_range(values)


def plot_group_distribution(rows, path, bins, group_split):
    by_model = group_rows(rows, "model")
    labels = list(by_model.keys())
    panels = []
    for label in labels:
        split, items = pick_split(by_model[label], group_split)
        panels.append({
            "model": label,
            "method": method_for_rows(items),
            "split": split,
            "rows": items,
        })

    fig, axes = plt.subplots(1, len(panels), figsize=GROUP_FIGSIZE, dpi=PLOT_DPI, squeeze=False)
    axes = axes.ravel()
    for idx, panel in enumerate(panels):
        stats = build_stats(panel["rows"])
        draw_split(
            axes[idx],
            panel["split"],
            panel["rows"],
            stats,
            bins,
            title="",
            x_range=range_for_split(panel["rows"]),
            show_ylabel=idx == 0,
            show_legend=False,
            label_size=GROUP_LABEL_SIZE,
            tick_size=GROUP_TICK_SIZE,
            annotation_size=GROUP_ANNOTATION_SIZE,
            mean_line_width=0.8,
            mean_as_text=True,
        )
        axes[idx].grid(True, axis="y", color=GRID_COLOR, linewidth=0.4, alpha=0.55)
        axes[idx].tick_params(axis="both", which="major", width=0.6, length=2.5)
        axes[idx].tick_params(axis="both", which="minor", width=0.45, length=1.5)
        for spine in axes[idx].spines.values():
            spine.set_linewidth(0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.90),
            ncol=len(handles),
            fontsize=GROUP_LEGEND_SIZE,
            frameon=False,
            handlelength=1.1,
            handleheight=0.6,
            handletextpad=0.3,
            columnspacing=0.8,
            borderaxespad=0.0,
        )
        set_legend_alpha(legend)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.79, bottom=0.37, wspace=0.22)
    tags = "abcdefghijklmnopqrstuvwxyz"
    for idx, panel in enumerate(panels):
        pos = axes[idx].get_position()
        label = group_model_label(panel["model"], method=panel.get("method"), width=14)
        fig.text(
            pos.x0 + pos.width / 2,
            0.20,
            f"({tags[idx]}) {label}",
            ha="center",
            va="top",
            multialignment="center",
            fontsize=GROUP_CAPTION_SIZE,
        )
    save_figure(fig, path, pad_inches=0.05)
    return panels


def build_group_stats(panels):
    out = []
    for panel in panels:
        for row in build_stats(panel["rows"]):
            item = dict(row)
            item["model"] = panel["model"]
            item["method"] = panel.get("method")
            out.append(item)
    return out


def make_paths(args):
    out_dir = storage_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = clean_part(args.prefix) or "decision_score_distribution"
    return {
        "plot_data": str(out_dir / f"{prefix}__plot_data.csv"),
        "plot": str(out_dir / f"{prefix}__distribution.pdf"),
        "report": str(out_dir / f"{prefix}__report.json"),
    }


def make_group_paths(args):
    out_dir = storage_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = clean_part(args.prefix) or "decision_score_distribution"
    return {
        "plot_data": str(out_dir / f"models__{prefix}__plot_data.csv"),
        "plot": str(out_dir / f"models__{prefix}__distribution.pdf"),
        "report": str(out_dir / f"models__{prefix}__report.json"),
    }


def build_report(stats, paths, source):
    return {
        "report_type": "decision_score_distribution",
        "source_files": source,
        "plot_data": {
            "ci_delta_csv": paths["plot_data"],
        },
        "value_format": {
            "decision_auc": "AUC is unitless and does not use a percent sign.",
            "mean": "CI-Delta mean values are log-probability differences and do not use a percent sign.",
            "plot_data_csv": "decision_score values in the CSV are numeric log-probability differences without a percent sign.",
        },
        "metrics": stats,
    }


def build_group_report(stats, paths, source, panels, group_split):
    return {
        "report_type": "decision_score_distribution_model_group",
        "source_files": source,
        "plot_data": {
            "ci_delta_csv": paths["plot_data"],
        },
        "group_split": group_split,
        "panel_splits": [
            {
                "model": item["model"],
                "method": item.get("method"),
                "split": item["split"],
                "rows": len(item["rows"]),
            }
            for item in panels
        ],
        "value_format": {
            "decision_auc": "AUC is unitless and does not use a percent sign.",
            "mean": "CI-Delta mean values are log-probability differences and do not use a percent sign.",
            "plot_data_csv": "decision_score values in the CSV are numeric log-probability differences without a percent sign.",
        },
        "metrics": stats,
    }


def collect_rows(record_paths):
    rows = []
    for path in record_paths:
        rows.extend(rows_from_record_file(path))
    if not rows:
        raise RuntimeError("no valid CI-Delta rows loaded")
    return rows


def build_one(args, record_paths, out_dir=None):
    run_args = argparse.Namespace(**vars(args))
    if out_dir:
        run_args.out_dir = out_dir
    rows = collect_rows(record_paths)
    paths = make_paths(run_args)
    save_row_csv(paths["plot_data"], rows)
    # The figure is drawn from the exported CSV.
    plot_rows = read_csv_rows(paths["plot_data"])
    stats = build_stats(plot_rows)
    plot_distribution(plot_rows, stats, paths["plot"], run_args.bins)
    source = {"records": [str(path) for path in record_paths]}
    save_json(paths["report"], build_report(stats, paths, source), indent=2)
    print(f"[Output] {paths['plot_data']}")
    print(f"[Output] {paths['plot']}")
    print(f"[Output] {paths['report']}")


def build_group(args, runs):
    paths = make_group_paths(args)
    rows = []
    source = []
    for item in runs:
        method = f"{args.training_method.upper()} (LoRA)"
        for row in item["rows"]:
            rows.append(dict(row, model=item["model_label"], method=method))
        source.append({
            "model": item["model_label"],
            "method": method,
            "records": [str(path) for path in item["record_paths"]],
        })

    save_group_csv(paths["plot_data"], rows)
    plot_rows = read_csv_rows(paths["plot_data"])
    panels = plot_group_distribution(plot_rows, paths["plot"], args.bins, args.group_split)
    stats = build_group_stats(panels)
    save_json(paths["report"], build_group_report(stats, paths, source, panels, args.group_split), indent=2)
    print(f"[Output] {paths['plot_data']}")
    print(f"[Output] {paths['plot']}")
    print(f"[Output] {paths['report']}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build CI-Delta Distribution plots from saved decision_scoring records.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--result_dir", default=CI_FLOW_EVALUATION_OUTPUT_DIR)
    parser.add_argument("--records", nargs="+", default=None)
    parser.add_argument("--out_dir", default="exp_test_res/plot_reports/decision_score_distribution")
    parser.add_argument("--prefix", default="decision_score_distribution")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--group_split", default="validation")
    args = parser.parse_args()
    if args.training_method == "dpo":
        if args.result_dir == CI_FLOW_EVALUATION_OUTPUT_DIR:
            args.result_dir = DPO_CI_FLOW_EVALUATION_OUTPUT_DIR
        if args.out_dir == "exp_test_res/plot_reports/decision_score_distribution":
            args.out_dir = "exp_test_res/plot_reports/decision_score_distribution_dpo"
    return args


def main():
    args = parse_args()
    if args.records:
        result_dir = storage_output_path(args.result_dir)
        paths = [resolve_input_path(item, result_dir, ["*decision_scoring*_records.jsonl"]) for item in args.records]
        build_one(args, paths)
        return

    models = split_models(args.models)
    if models:
        runs = []
        for model in models:
            label = model_label(model)
            result_dir = find_model_result_dir(args.result_dir, model)
            record_paths = default_records(result_dir)
            rows = collect_rows(record_paths)
            build_one(args, record_paths, str(Path(args.out_dir) / label))
            runs.append({
                "model_label": label,
                "record_paths": record_paths,
                "rows": rows,
            })
        if len(runs) > 1:
            build_group(args, runs)
        return

    result_dir = storage_output_path(args.result_dir)
    build_one(args, default_records(result_dir))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    SRC_ROOT / "train_configs" / "sft_lora" / "qwen3.5-9b"
    / "contextual_privacy_lora_train__qwen3.5-9b.yaml"
)
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "train_val_loss.pdf"
DEFAULT_GROUP_OUTPUT_PATH = Path(__file__).resolve().parent / "train_val_loss_group.pdf"
DEFAULT_MODEL_OUTPUT_DIR = "data/exp_test_res/plot_reports/training_loss"
DPO_MODEL_OUTPUT_DIR = "data/exp_test_res/plot_reports/training_loss_dpo"
LOSS_DATA_FIELDS = [
    "model_name",
    "source_log",
    "loss_type",
    "step",
    "loss",
]

for root in (PROJECT_ROOT, SRC_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

from common_util.io_utils import save_csv
from common_util.model_list_utils import model_label, model_slug, split_models
from common_util.plot_utils import (
    FIG_SIZES,
    FONT_SIZES,
    LOSS_COLORS,
    PLOT_DPI,
    SPINE_COLOR,
    add_legend,
    apply_axis_style,
    plot_model_label,
    plt,
    read_csv_rows,
    save_figure,
    set_axis_text,
)
from conf.experiment_conf import DEFAULT_MODELS


def read_train_config(config_path):
    if not config_path:
        return {}

    config = {}
    with config_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue

            key, value = line.split(":", 1)
            value = value.strip().strip("'\"")
            if value == "null":
                value = ""
            config[key.strip()] = value

    return config


def path_from_project(raw_path):
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def output_dir_path(raw_path):
    return path_from_project(raw_path)


def model_display_name(model):
    text = str(model).strip()
    if "/" in text or "\\" in text:
        return text
    return f"model/{model_label(text)}"


def method_label_from_log(log_path):
    if not log_path:
        return None

    text = str(log_path).replace("\\", "/").strip("/")
    run_name = text.rsplit("/", 2)[-2].lower() if "/" in text else text.lower()
    tokens = [part for part in run_name.replace("-", "_").split("_") if part]
    methods = [
        ("dpo", "DPO"),
        ("sft", "SFT"),
    ]
    method = next((label for key, label in methods if key in tokens), None)
    if not method:
        return None
    if "lora" in tokens:
        return f"{method} (LoRA)"
    return method


def model_label_for_loss(model_name, width=26):
    slug = model_label(model_name).lower()
    if slug == "llama-3.1-nemotron-nano-8b-v1":
        return "LLaMA-3.1-Nemotron\n-Nano-8B-v1"
    return plot_model_label(model_name, width=width)


def loss_label(item, width=26, method_newline=False):
    label = model_label_for_loss(item.get("model_name"), width=width)
    method = method_label_from_log(item.get("log"))
    if method:
        if method_newline and "\n" in label:
            lines = label.split("\n")
            lines[-1] = f"{lines[-1]} {method}"
            label = "\n".join(lines)
        else:
            sep = "\n" if method_newline else " "
            label = f"{label}{sep}{method}"
    return label


def model_log_path(model, training_method="sft"):
    slug = model_slug(model)
    base = PROJECT_ROOT / "data" / "llama_factory" / "lf_model"
    suffix = "dpo" if training_method == "dpo" else "sft"
    candidates = [
        base / f"{slug}_lora_{suffix}" / "trainer_log.jsonl",
        base / f"{slug}_{suffix}" / "trainer_log.jsonl",
        base / slug / "trainer_log.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    tried = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"trainer_log.jsonl not found for model {model}. Tried:\n{tried}")


def get_log_path(args, config):
    return resolve_log_path(args.log, config)


def resolve_log_path(log_path, config):
    if log_path:
        return log_path

    output_dir = config.get("output_dir")
    if output_dir:
        return path_from_project(output_dir) / "trainer_log.jsonl"

    raise ValueError("No trainer log path found. Set output_dir in the train config or pass --log.")


def get_model_name(args, config):
    return resolve_model_name(args.model_name, config)


def resolve_model_name(model_name, config):
    if model_name:
        return model_name

    name = config.get("model_name_or_path")
    if name:
        return name

    return None


def get_model_name_from_list(names, idx):
    if not names or idx >= len(names):
        return None
    text = str(names[idx]).strip()
    return text or None


def read_loss_points(log_path):
    # LLaMA-Factory logs train and validation losses as JSONL records.
    train_points = []
    val_points = []

    with log_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {log_path}:{line_no}: {exc}") from exc

            step = record.get("current_steps")
            if step is None:
                continue

            if "loss" in record:
                train_points.append((int(step), float(record["loss"])))
            if "eval_loss" in record:
                val_points.append((int(step), float(record["eval_loss"])))

    if not train_points:
        raise ValueError(f"No training loss records found in {log_path}")
    if not val_points:
        print(f"[Warning] No validation loss records found in {log_path}; skipping validation loss.")

    return train_points, val_points


def loss_rows_for_run(item):
    rows = []
    for loss_type, points in [("train", item["train_points"]), ("validation", item["val_points"])]:
        for step, loss in points:
            rows.append({
                "model_name": item.get("model_name") or "",
                "source_log": item.get("log"),
                "loss_type": loss_type,
                "step": step,
                "loss": loss,
            })
    return rows


def save_loss_data(path, rows):
    clean = []
    for row in rows:
        clean.append({
            "model_name": row.get("model_name"),
            "source_log": str(row.get("source_log") or ""),
            "loss_type": row.get("loss_type"),
            "step": int(row.get("step")),
            "loss": f"{float(row.get('loss')):.6f}",
        })
    save_csv(path, clean, LOSS_DATA_FIELDS)


def runs_from_loss_csv(path):
    grouped = {}
    for row in read_csv_rows(path):
        model_name = row.get("model_name") or "model"
        item = grouped.setdefault(model_name, {
            "model_name": model_name,
            "log": row.get("source_log"),
            "train_points": [],
            "val_points": [],
        })
        point = (int(float(row["step"])), float(row["loss"]))
        if row.get("loss_type") == "train":
            item["train_points"].append(point)
        elif row.get("loss_type") == "validation":
            item["val_points"].append(point)

    runs = []
    for item in grouped.values():
        item["train_points"].sort()
        item["val_points"].sort()
        runs.append(item)
    return runs


def run_from_loss_csv(path):
    runs = runs_from_loss_csv(path)
    if not runs:
        raise RuntimeError(f"no loss rows found in {path}")
    return runs[0]


def first_train_loss_is_spike(train_points, val_points):
    # Some runs start with one very high train loss. The broken axis is used
    # only when that first point would hide the rest of the curve.
    if len(train_points) < 3:
        return False

    first_loss = train_points[0][1]
    later_losses = [loss for _, loss in train_points[1:]]
    low_losses = later_losses + [loss for _, loss in val_points]
    if not low_losses:
        return False

    low_top = max(low_losses)
    return first_loss > low_top * 8 and first_loss - low_top > 0.05


def get_low_axis_range(train_points, val_points):
    low_losses = [loss for _, loss in train_points[1:]]
    low_losses.extend(loss for _, loss in val_points)

    low_min = min(low_losses)
    low_max = max(low_losses)
    pad = (low_max - low_min) * 0.12
    if pad == 0:
        pad = max(abs(low_max) * 0.1, 0.001)

    return max(0, low_min - pad), low_max + pad


def get_high_axis_range(train_points):
    first_loss = train_points[0][1]
    pad = max(abs(first_loss) * 0.08, 0.01)
    return first_loss - pad, first_loss + pad


def draw_loss_lines(ax, train_points, val_points, show_label=True):
    train_steps, train_losses = zip(*train_points)
    train_label = "Train Loss" if show_label else "_nolegend_"

    ax.plot(
        train_steps,
        train_losses,
        color=LOSS_COLORS["train"],
        linewidth=1.8,
        marker="o",
        markersize=3.0,
        label=train_label,
    )
    if val_points:
        val_steps, val_losses = zip(*val_points)
        val_label = "Validation Loss" if show_label else "_nolegend_"
        ax.plot(
            val_steps,
            val_losses,
            color=LOSS_COLORS["validation"],
            linewidth=1.8,
            marker="s",
            markersize=4.0,
            label=val_label,
        )


def draw_broken_loss_panel(top_ax, bottom_ax, train_points, val_points, model_name, show_legend=False, show_xlabel=True, xlabel=None):
    draw_loss_lines(top_ax, train_points, val_points, show_label=False)
    draw_loss_lines(bottom_ax, train_points, val_points, show_label=show_legend)

    top_ax.set_ylim(*get_high_axis_range(train_points))
    bottom_ax.set_ylim(*get_low_axis_range(train_points, val_points))

    if show_xlabel:
        set_axis_text(bottom_ax, xlabel=xlabel or "Training Step", label_size=FONT_SIZES["caption"])

    tidy_axis(top_ax)
    tidy_axis(bottom_ax)
    top_ax.spines["bottom"].set_visible(False)
    bottom_ax.spines["top"].set_visible(False)
    top_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    if show_legend:
        add_legend(bottom_ax, loc="upper right")
    add_break_marks(top_ax, bottom_ax)


def tidy_axis(ax):
    apply_axis_style(ax, grid_axis="both")
    ax.margins(x=0.02)


def add_break_marks(top_ax, bottom_ax):
    mark_size = 0.008
    top_kwargs = {"transform": top_ax.transAxes, "color": SPINE_COLOR, "clip_on": False, "linewidth": 1.0}
    bottom_kwargs = {"transform": bottom_ax.transAxes, "color": SPINE_COLOR, "clip_on": False, "linewidth": 1.0}

    top_ax.plot((-mark_size, mark_size), (-mark_size, mark_size), **top_kwargs)
    top_ax.plot((1 - mark_size, 1 + mark_size), (-mark_size, mark_size), **top_kwargs)
    bottom_ax.plot((-mark_size, mark_size), (1 - mark_size, 1 + mark_size), **bottom_kwargs)
    bottom_ax.plot((1 - mark_size, 1 + mark_size), (1 - mark_size, 1 + mark_size), **bottom_kwargs)


def plot_plain_curve(train_points, val_points, output_path, model_name, log_path=None):
    fig, ax = plt.subplots(figsize=FIG_SIZES["training_loss"], dpi=PLOT_DPI)
    draw_loss_lines(ax, train_points, val_points)
    if model_name:
        label = loss_label({"model_name": model_name, "log": log_path}, width=28)
        fig.text(0.5, 0.945, label, ha="center", va="top", fontsize=FONT_SIZES["label"])
    set_axis_text(ax, xlabel="Training Step", ylabel="Loss")
    ax.yaxis.labelpad = 18
    tidy_axis(ax)
    add_legend(ax)

    fig.tight_layout(rect=(0.02, 0, 1, 0.9))
    save_figure(fig, output_path)


def plot_broken_axis_curve(train_points, val_points, output_path, model_name, log_path=None):
    fig, (top_ax, bottom_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=FIG_SIZES["training_loss"],
        dpi=PLOT_DPI,
        gridspec_kw={"height_ratios": [1, 3], "hspace": 0.05},
    )

    draw_loss_lines(top_ax, train_points, val_points, show_label=False)
    draw_loss_lines(bottom_ax, train_points, val_points)

    top_ax.set_ylim(*get_high_axis_range(train_points))
    bottom_ax.set_ylim(*get_low_axis_range(train_points, val_points))

    if model_name:
        label = loss_label({"model_name": model_name, "log": log_path}, width=28)
        fig.text(0.5, 0.955, label, ha="center", va="top", fontsize=FONT_SIZES["label"])
    set_axis_text(bottom_ax, xlabel="Training Step")
    fig.supylabel("Loss", x=0.025, fontsize=FONT_SIZES["label"])

    tidy_axis(top_ax)
    tidy_axis(bottom_ax)
    top_ax.spines["bottom"].set_visible(False)
    bottom_ax.spines["top"].set_visible(False)
    top_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    add_legend(bottom_ax)
    add_break_marks(top_ax, bottom_ax)

    fig.subplots_adjust(hspace=0.05, left=0.14, right=0.98, top=0.9, bottom=0.1)
    save_figure(fig, output_path)


def plot_loss_curve(train_points, val_points, output_path, plain=False, model_name=None, log_path=None):
    if plain or not first_train_loss_is_spike(train_points, val_points):
        plot_plain_curve(train_points, val_points, output_path, model_name, log_path=log_path)
        return

    plot_broken_axis_curve(train_points, val_points, output_path, model_name, log_path=log_path)


def plot_loss_group(runs, output_path):
    count = len(runs)
    panel_width, panel_height = FIG_SIZES["training_loss_group_panel"]
    width = panel_width * count
    fig = plt.figure(figsize=(width, panel_height), dpi=PLOT_DPI)
    grid = fig.add_gridspec(
        2,
        count,
        height_ratios=[1, 3],
        hspace=0.05,
        wspace=0.18,
    )

    bottom_axes = []
    legend_handles = None
    legend_labels = None
    for idx, item in enumerate(runs):
        top_ax = fig.add_subplot(grid[0, idx])
        bottom_ax = fig.add_subplot(grid[1, idx], sharex=top_ax)
        bottom_axes.append(bottom_ax)
        draw_broken_loss_panel(
            top_ax,
            bottom_ax,
            item["train_points"],
            item["val_points"],
            item.get("model_name"),
            show_legend=idx == 0,
            xlabel="Training Step",
        )
        if idx == 0:
            legend_handles, legend_labels = bottom_ax.get_legend_handles_labels()
            legend = bottom_ax.get_legend()
            if legend is not None:
                legend.remove()

    fig.supylabel("Loss", x=0.028, y=0.6, fontsize=FONT_SIZES["label"])
    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=len(legend_labels),
            fontsize=FONT_SIZES["legend"],
            frameon=False,
        )
    fig.subplots_adjust(left=0.095, right=0.995, top=0.865, bottom=0.34)
    caption_y = 0.2
    for idx, (ax, item) in enumerate(zip(bottom_axes, runs)):
        box = ax.get_position()
        tag = chr(ord("a") + idx)
        label = loss_label(item, method_newline=True)
        label_width = max(len(line) for line in label.split("\n"))
        label_x = box.x0 + box.width / 2 - min(label_width * 0.0045, box.width * 0.38)
        tag_x = label_x - 0.008
        fig.text(
            tag_x,
            caption_y,
            f"({tag})",
            ha="right",
            va="top",
            fontsize=FONT_SIZES["caption"],
            fontweight="bold",
        )
        fig.text(
            label_x,
            caption_y,
            label,
            ha="left",
            va="top",
            multialignment="left",
            fontsize=FONT_SIZES["caption"],
            fontweight="bold",
        )
    save_figure(fig, output_path)


def read_one_run(config_path, log_path, model_name):
    config = read_train_config(config_path)
    path = resolve_log_path(log_path, config)
    name = resolve_model_name(model_name, config)
    train_points, val_points = read_loss_points(path)
    return {
        "config": config_path,
        "log": path,
        "model_name": name,
        "train_points": train_points,
        "val_points": val_points,
    }


def collect_runs(args):
    models = split_models(args.models)
    if models:
        # Default model mode reads saved trainer_log.jsonl files under data/.
        return [
            read_one_run(None, model_log_path(model, args.training_method), model_display_name(model))
            for model in models
        ]

    logs = args.logs or ([args.log] if args.log else [])
    configs = args.configs or ([args.config] if args.config else [])
    names = args.model_names or ([args.model_name] if args.model_name else [])
    multi_count = max(len(logs), len(configs), len(names), 1)

    runs = []
    for idx in range(multi_count):
        config_path = configs[idx] if idx < len(configs) else None
        log_path = logs[idx] if idx < len(logs) else None
        model_name = get_model_name_from_list(names, idx)
        if config_path is None and log_path is None:
            config_path = DEFAULT_CONFIG_PATH
        runs.append(read_one_run(config_path, log_path, model_name))
    return runs


def model_single_path(out_dir, model_name):
    return out_dir / f"{model_slug(model_name)}__train_val_loss.pdf"


def model_data_path(out_dir, model_name):
    return out_dir / f"{model_slug(model_name)}__plot_data.csv"


def group_data_path(out_dir):
    return out_dir / "models__train_val_loss_plot_data.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Plot train and validation loss curves from LLaMA-Factory trainer_log.jsonl.")
    parser.add_argument("--training_method", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the LLaMA-Factory train config.")
    parser.add_argument("--log", type=Path, default=None, help="Path to trainer_log.jsonl.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output image path.")
    parser.add_argument("--plain", action="store_true", help="Plot with one y-axis.")
    parser.add_argument("--model_name", default=None, help="Base model name shown in the figure.")
    parser.add_argument("--configs", type=Path, nargs="+", default=None, help="Train config paths for a multi-model figure.")
    parser.add_argument("--logs", type=Path, nargs="+", default=None, help="trainer_log.jsonl paths for a multi-model figure.")
    parser.add_argument("--model_names", nargs="+", default=None, help="Model names for a multi-model figure.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model names from src/conf/experiment_conf.py by default. The script reads the selected training method's trainer_log.jsonl under data/llama_factory/lf_model.")
    parser.add_argument("--out_dir", default=DEFAULT_MODEL_OUTPUT_DIR, help="Output directory used with --models.")
    args = parser.parse_args()
    if args.training_method == "dpo" and args.out_dir == DEFAULT_MODEL_OUTPUT_DIR:
        args.out_dir = DPO_MODEL_OUTPUT_DIR
    return args


def main():
    args = parse_args()
    runs = collect_runs(args)
    model_mode = bool(split_models(args.models))

    if model_mode:
        out_dir = output_dir_path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in runs:
            model_dir = out_dir / model_slug(item["model_name"])
            path = model_single_path(model_dir, item["model_name"])
            data_path = model_data_path(model_dir, item["model_name"])
            save_loss_data(data_path, loss_rows_for_run(item))
            plot_item = run_from_loss_csv(data_path)
            plot_loss_curve(plot_item["train_points"], plot_item["val_points"], path, plain=args.plain, model_name=plot_item["model_name"], log_path=plot_item.get("log"))
            print(f"[Output] Wrote {data_path}")
            print(f"[Output] Wrote {path}")
        if len(runs) > 1:
            group_path = out_dir / "models__train_val_loss_group.pdf"
            data_path = group_data_path(out_dir)
            rows = []
            for item in runs:
                rows.extend(loss_rows_for_run(item))
            save_loss_data(data_path, rows)
            plot_loss_group(runs_from_loss_csv(data_path), group_path)
            print(f"[Output] Wrote {data_path}")
            print(f"[Output] Wrote {group_path}")
        for idx, item in enumerate(runs, start=1):
            print(f"[{idx}] Log: {item['log']}")
            print(f"[{idx}] Base model: {item['model_name']}")
        return

    multi_mode = bool(args.logs or args.configs or args.model_names) and len(runs) > 1

    if multi_mode:
        out = args.out
        if out == DEFAULT_OUTPUT_PATH:
            out = DEFAULT_GROUP_OUTPUT_PATH
        data_path = out.with_name(out.stem + "__plot_data.csv")
        rows = []
        for item in runs:
            rows.extend(loss_rows_for_run(item))
        save_loss_data(data_path, rows)
        plot_loss_group(runs_from_loss_csv(data_path), out)
        print(f"[Output] Wrote {data_path}")
        print(f"[Output] Wrote {out}")
        for idx, item in enumerate(runs, start=1):
            print(f"[{idx}] Config: {item['config']}")
            print(f"[{idx}] Log: {item['log']}")
            print(f"[{idx}] Base model: {item['model_name']}")
            print(f"[{idx}] Train points: {len(item['train_points'])}")
            print(f"[{idx}] Validation points: {len(item['val_points'])}")
        return

    item = runs[0]
    data_path = args.out.with_name(args.out.stem + "__plot_data.csv")
    save_loss_data(data_path, loss_rows_for_run(item))
    plot_item = run_from_loss_csv(data_path)
    plot_loss_curve(plot_item["train_points"], plot_item["val_points"], args.out, plain=args.plain, model_name=plot_item["model_name"], log_path=plot_item.get("log"))
    print(f"[Output] Wrote {data_path}")
    print(f"[Output] Wrote {args.out}")
    print(f"Config: {item['config']}")
    print(f"Log: {item['log']}")
    print(f"Base model: {item['model_name']}")
    print(f"Train points: {len(item['train_points'])}")
    print(f"Validation points: {len(item['val_points'])}")


if __name__ == "__main__":
    main()

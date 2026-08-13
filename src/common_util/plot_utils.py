import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PLOT_DPI = 600
FONT_FAMILY = "Times New Roman"
FONT_SIZES = {
    "suptitle": 30,
    "title": 30,
    "label": 30,
    "tick": 20,
    "legend": 22,
    "caption": 22,
    "annotation": 22,
    "heatmap_text": 22,
}
FIG_SIZES = {
    "boundary_exposure_main": (10, 5),
    "boundary_exposure_topk": (8, 5),
    "ci_delta_distribution": (10, 5),
    "budgeted_risk_eval_topk": (20, 5),
    "training_loss": (10, 8),
    "training_loss_group_panel": (5, 6),
}
GRID_COLOR = "#d4d4d8"
SPINE_COLOR = "#27272a"
TEXT_COLOR = "#222222"
ZERO_LINE_COLOR = "#555555"
REF_LINE_COLOR = "#666666"
BOX_EDGE_COLOR = "#dddddd"
ANNOTATION_BOX = {"facecolor": "white", "edgecolor": BOX_EDGE_COLOR, "alpha": 0.88, "boxstyle": "round,pad=0.28"}
CI_LABEL_COLORS = {
    "allow": "#3b6ea8",
    "deny": "#d95f02",
}
LOSS_COLORS = {
    "train": "#2563eb",
    "validation": "#dc2626",
}

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.serif": [FONT_FAMILY],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
})


STRATEGY_COLORS = {
    "random_pick": "#7a7a7a",
    "attribute_risk_only": "#4c78a8",
    "attribute_recipient_risk": "#f58518",
    "ci_delta_model_most_likely_to_allow": "#e45756",
    "attribute_recipient_risk_plus_ci_delta_allow": "#7b61b3",
}

STRATEGY_MARKERS = {
    "random_pick": "o",
    "attribute_risk_only": "s",
    "attribute_recipient_risk": "^",
    "ci_delta_model_most_likely_to_allow": "D",
    "attribute_recipient_risk_plus_ci_delta_allow": "P",
}


def read_csv_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clean_part(value):
    text = str(value or "").strip()
    for old, new in [("\\", "-"), ("/", "-"), (" ", "_")]:
        text = text.replace(old, new)
    return text or None


def short_model_name(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for old, new in [("\\", "/"), (" ", "_")]:
        text = text.replace(old, new)
    text = text.rsplit("/", 1)[-1]
    return text or None


def model_name_part(text):
    raw = str(text or "").strip()
    lower = raw.lower()
    names = {
        "qwen": "Qwen",
        "gemma": "Gemma",
        "llama": "LLaMA",
        "nemotron": "Nemotron",
        "nano": "Nano",
    }
    sizes = {
        "3n": "3n",
        "e4b": "E4B",
        "8b": "8B",
        "9b": "9B",
    }
    if lower in {"it", "v1"}:
        return lower
    if lower in names:
        return names[lower]
    if lower in sizes:
        return sizes[lower]
    for name, display in names.items():
        if lower.startswith(name):
            return display + raw[len(name):]
    if any(ch.isdigit() for ch in raw) and any(ch.isalpha() for ch in raw):
        return raw.upper()
    return raw.capitalize()


def wrap_model_label(text, width=16):
    parts = [model_name_part(item) for item in str(text or "").split("-") if item]
    lines = []
    line = ""
    for part in parts:
        item = part if not line else f"{line}-{part}"
        if line and len(item) > width and part.lower() not in {"it", "v1"}:
            lines.append(f"{line}-")
            line = part
        else:
            line = item
    if line:
        lines.append(line)
    return "\n".join(lines)


def plot_model_label(value, width=16):
    text = short_model_name(value) or "model"
    return wrap_model_label(text, width=width)


def model_caption_label(value):
    return plot_model_label(value).replace("-\n", "-").replace("\n", "-")


def as_float(value):
    if value in (None, "", "NA"):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def mean(values):
    return None if not values else sum(values) / len(values)


def sample_std(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def group_rows(rows, key):
    out = {}
    for row in rows:
        out.setdefault(row.get(key) or "unknown", []).append(row)
    return out


def finite_field_values(rows, field):
    return [as_float(row.get(field)) for row in rows if as_float(row.get(field)) is not None]


def hist_bins(values, bins):
    if not values:
        return [], []
    lo = min(values)
    hi = max(values)
    if lo == hi:
        lo -= 0.5
        hi += 0.5
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        idx = min(int((value - lo) / width), bins - 1)
        counts[idx] += 1
    xs = [lo + width * (idx + 0.5) for idx in range(bins)]
    total = len(values) * width
    ys = [count / total for count in counts]
    return xs, ys


def kde_curve(values, x_min, x_max, steps=220):
    if len(values) < 2:
        return hist_bins(values, 20)
    spread = sample_std(values)
    if not spread or spread <= 0:
        return hist_bins(values, 20)
    bw = 1.06 * spread * (len(values) ** -0.2)
    if not bw or bw <= 0:
        return hist_bins(values, 20)
    xs = [x_min + (x_max - x_min) * idx / (steps - 1) for idx in range(steps)]
    base = 1.0 / (len(values) * bw * math.sqrt(2 * math.pi))
    ys = []
    for x in xs:
        total = 0.0
        for value in values:
            z = (x - value) / bw
            total += math.exp(-0.5 * z * z)
        ys.append(base * total)
    return xs, ys


def padded_range(values, pad_ratio=0.08, fallback=(-1.0, 1.0)):
    values = [value for value in values if value is not None]
    if not values:
        return fallback
    lo = min(values)
    hi = max(values)
    if lo == hi:
        return lo - 0.5, hi + 0.5
    pad = (hi - lo) * pad_ratio
    return lo - pad, hi + pad


def apply_axis_style(ax, grid_axis="y", tick_direction="in", show_top=True, show_right=True):
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.7, alpha=0.55)
    ax.minorticks_on()
    ax.tick_params(
        axis="both",
        which="both",
        direction=tick_direction,
        labelsize=FONT_SIZES["tick"],
        top=show_top,
        right=show_right,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(0.9)


def apply_heatmap_style(ax):
    ax.tick_params(length=0, labelsize=FONT_SIZES["tick"])
    for spine in ax.spines.values():
        spine.set_visible(False)


def set_axis_text(ax, title=None, xlabel=None, ylabel=None, title_size=None, label_size=None, pad=8):
    title_size = title_size or FONT_SIZES["title"]
    label_size = label_size or FONT_SIZES["label"]
    if title is not None:
        ax.set_title(title, fontsize=title_size, pad=pad)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=label_size)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=label_size)


def add_legend(ax, **kwargs):
    kwargs.setdefault("fontsize", FONT_SIZES["legend"])
    kwargs.setdefault("frameon", False)
    return ax.legend(**kwargs)


def save_figure(fig, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(path, **kwargs)
    plt.close(fig)


def strategy_color(name, default="#555555"):
    return STRATEGY_COLORS.get(name, default)


def strategy_marker(name, default="o"):
    return STRATEGY_MARKERS.get(name, default)


def ordered_unique(values):
    out = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def pct_label(value):
    return "NA" if value is None else f"{100 * value:.1f}%"


def lift_label(value):
    return "NA" if value is None else f"{value:.2f}x"

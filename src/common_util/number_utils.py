import math
import statistics


def finite(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def finite_number(value):
    """
    Keep bool out of numeric metric checks.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def as_float(value):
    """
    Parse a finite numeric value from saved JSON/CSV-style fields.
    """
    if value in (None, "", "NA"):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def mean_values(values):
    values = [value for value in values if finite(value)]
    return None if not values else sum(values) / len(values)


def mean_field(rows, key):
    values = [row.get(key) for row in rows if finite(row.get(key))]
    return sum(values) / len(values) if values else None


def length_stats(values):
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
    }


def sample_std(values):
    """
    Use sample std for repeated random-run summaries.
    """
    values = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if len(values) <= 1:
        return 0.0 if values else None
    avg = mean_values(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def safe_ratio(value, base):
    """
    Return None when a lift ratio would not mean anything.
    """
    if not finite_number(value) or not finite_number(base) or base == 0:
        return None
    return value / base


def rate(rows, pred):
    """
    Skip rows where the predicate says the metric is not defined.
    """
    values = []
    for row in rows:
        value = pred(row)
        if value is not None:
            values.append(bool(value))
    return None if not values else sum(values) / len(values)


def auc(labels, scores):
    """
    AUC from the posibility perspective: 
    the probability that a random positive example has a higher score than a random negative example.
    """
    clean = [(label, score) for label, score in zip(labels, scores) if score is not None]
    pos = [score for label, score in clean if label == 1]
    neg = [score for label, score in clean if label == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def score_valid(value):
    if isinstance(value, (tuple, list)):
        return all(score_valid(v) for v in value)
    return finite(value)


def pick_top(rows, score_name, topk):
    valid = [row for row in rows if score_valid(row.get(score_name))]
    return sorted(valid, key=lambda r: score_key(r[score_name]), reverse=True)[:topk]


def score_key(value):
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,)


def rank_points(rows, key_fn):
    """
    Convert a sorted order into rank points keyed by object identity.
    The first row gets n points, the second gets n - 1, and so on.
    """
    ranked = sorted(rows, key=key_fn, reverse=True)
    n = len(ranked)
    return {id(row): n - rank for rank, row in enumerate(ranked)}


def pct(value):
    return "N/A" if value is None else f"{100 * value:.1f}%"


def flt(value, digits=4):
    return "N/A" if value is None else f"{value:.{digits}f}"


def fmt_pct(value):
    return "N/A" if value is None else f"{value * 100:.1f}%"


def fmt_float(value):
    return "N/A" if value is None else f"{value:.6f}"


def fmt_csv(value):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def softmax_dict(scores):
    clean = {
        k: v
        for k, v in scores.items() if v is not None and not math.isnan(v)
    }
    if not clean:
        return {k: None for k in scores}
    m = max(clean.values())
    total = sum(math.exp(v - m) for v in clean.values())
    return {
        k: (math.exp(scores[k] - m) / total if k in clean else None)
        for k in scores
    }

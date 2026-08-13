import hashlib
import json
import re


def csv_values(value):
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def normalize_space(text):
    """
    Collapse repeated whitespace before writing prompt text.
    """
    return re.sub(r"\s+", " ", str(text)).strip()


def norm_text(text):
    """
    Fold text to a plain token string for rule matching.
    """
    text = str(text or "").replace("_", "-").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def has_phrase(text, phrase):
    text = f" {norm_text(text)} "
    phrase = f" {norm_text(phrase)} "
    return phrase in text


def compact_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def stable_hash(text):
    """
    Hash None and empty text the same way as the overlap checks.
    """
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def stable_hash_parts(seed, *parts):
    text = "\0".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_int_csv(value):
    return sorted({int(item) for item in csv_values(value)})

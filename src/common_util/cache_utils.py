import hashlib
import json
from pathlib import Path
from common_util.io_utils import read_jsonl, save_jsonl


def stable_digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_value(args, name):
    if isinstance(args, dict):
        return args.get(name)
    return getattr(args, name, None)


def cache_arg_values(args, names):
    return {name: cache_value(args, name) for name in names}


def path_tail(value):
    if value is None:
        return None
    text = str(value).replace("\\", "/").rstrip("/")
    if not text:
        return text
    return text.rsplit("/", 1)[-1]


def model_cache_id(args):
    value = {
        "model": cache_value(args, "model") or path_tail(cache_value(args, "model_name_or_path")),
        "adapter": path_tail(cache_value(args, "adapter_name_or_path")),
        "torch_dtype": cache_value(args, "torch_dtype"),
        "raw_text": cache_value(args, "raw_text"),
        "include_system_prompt": cache_value(args, "include_system_prompt"),
        "debug_run": cache_value(args, "debug_run"),
    }
    if cache_value(args, "llamafactory_template") is not None:
        value["llamafactory_template"] = cache_value(args, "llamafactory_template")
    if cache_value(args, "training_method") == "dpo":
        value["base_model"] = path_tail(cache_value(args, "model_name_or_path"))
    return value


def make_cache_paths(cache_dir, kind, cache_key):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}__{cache_key}"
    return {"records": cache_dir / f"{stem}_records.jsonl"}


def save_jsonl_atomic(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    save_jsonl(tmp, rows)
    tmp.replace(path)


def write_record_cache(paths, rows):
    save_jsonl_atomic(paths["records"], rows)


def read_record_cache(paths):
    if not paths["records"].exists():
        return None
    return read_jsonl(paths["records"])

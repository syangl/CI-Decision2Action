from pathlib import Path
from common_util.path_manager import storage_output_path


def find_latest_path(result_dir, patterns):
    result_dir = Path(result_dir)
    found = []
    for pattern in patterns:
        if "*" in pattern:
            found.extend(result_dir.glob(pattern))
        else:
            found.extend(result_dir.glob(f"*{pattern}"))
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def resolve_input_path(raw, result_dir, patterns):
    if raw:
        path = Path(raw)
        if path.exists():
            return path
        stored = storage_output_path(raw)
        if stored.exists():
            return stored
        raise FileNotFoundError(raw)
    return find_latest_path(result_dir, patterns)

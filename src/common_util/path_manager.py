from pathlib import Path
from common_util.model_list_utils import model_slug

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
# Default output directory
SFT_DATASET_DIR = "llama_factory/sft_dataset"
DPO_DATASET_DIR = "llama_factory/dpo_dataset"
# Default Glaive loading path
GLAIVE_DEFAULT_DATASET_DIR = SFT_DATASET_DIR


def get_storage_path(sub, filename=None, create_dir=True):
    base = DATA_DIR if sub in (None, "", ".") else DATA_DIR / str(sub)
    path = base if filename in (None, "", ".") else base / str(filename)
    if create_dir:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_formatted_dataset_path(dataset_name, filename):
    return get_storage_path(dataset_name, filename)


def storage_output_path(text):
    return Path(get_storage_path(text))


def storage_dir_path(text):
    return get_storage_path(str(text), ".", create_dir=True)


def path_under_root(root, name):
    path = Path(str(name).strip())
    if path.is_absolute():
        return str(path)
    return str(Path(root) / path)


def model_dir(base_dir, model_name):
    if not model_name:
        return base_dir
    return str(Path(base_dir) / model_slug(model_name))


def data_path(text, project_root):
    path = Path(text)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    project_path = project_root / path
    if project_path.exists():
        return project_path
    return get_storage_path(str(path), ".", create_dir=False)


def relative_to_parent(path, parent_path):
    parent_dir = Path(parent_path).parent
    path = Path(path)
    try:
        return path.relative_to(parent_dir).as_posix()
    except ValueError:
        return path.as_posix()


def path_or_none(value, output_path_fn):
    """
    Try a literal path first, then fall back to the project output lookup.
    """
    if not value:
        return None
    path = Path(value)
    return path if path.exists() else output_path_fn(value)


def optional_path(value, output_path_fn):
    """
    Return None when neither the literal path nor the output lookup exists.
    """
    if not value:
        return None
    path = Path(value)
    if path.exists():
        return path
    path = output_path_fn(value)
    return path if path.exists() else None


def cached_record_path(raw_path, result_dir, cache_dir="cache"):
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.exists():
        return path
    cached = Path(result_dir) / cache_dir / path.name
    if cached.exists():
        return cached
    text = str(raw_path)
    if path.is_absolute() or text.startswith(("/", "\\")):
        return None
    stored = storage_output_path(text)
    return stored if stored.exists() else None


def looks_like_local_path(value):
    """
    Check if a string looks like a local path.
    """
    text = str(value or "")
    return text.startswith(("/", "\\")) or (len(text) > 1 and text[1] == ":")


DATA_DIR.mkdir(parents=True, exist_ok=True)

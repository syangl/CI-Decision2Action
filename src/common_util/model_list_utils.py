from pathlib import Path

def split_models(values):
    out = []
    for value in values or []:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                out.append(item)
    return out


def model_slug(model):
    text = str(model).strip().replace("\\", "/")
    text = text.rsplit("/", 1)[-1]
    for old, new in [(" ", "_"), (":", "-")]:
        text = text.replace(old, new)
    return text


def model_label(model):
    return model_slug(model)

def model_names_from_args(args):
    return split_models(getattr(args, "models", None))

def adapter_path_for_model(args, model_name):
    if getattr(args, "adapter_name_or_path", None):
        return args.adapter_name_or_path
    return str(Path(args.adapter_root) / f"{model_slug(model_name)}{args.adapter_suffix}")

from collections import Counter


def choose(rand_inst, values):
    """
    Randomly choose a value from a set of values.
    """
    values = list(values)
    if not values:
        raise ValueError("cannot choose from an empty sequence")
    return values[rand_inst.randrange(len(values))]


def increment_nested(counter, key_a, key_b):
    counter.setdefault(key_a, {})
    counter[key_a][key_b] = counter[key_a].get(key_b, 0) + 1


def merge_counts(*dicts):
    """
    Combine small count maps without touching the originals.
    """
    out = {}
    for data in dicts:
        for key, value in data.items():
            out[key] = out.get(key, 0) + value
    return out


def count_items(items, func):
    return dict(Counter(func(item) for item in items))


def count_field(items, name):
    return dict(Counter(item.get(name) for item in items))


def index_unique(rows, source_name, key="sample_id"):
    indexed = {}
    for row_num, row in enumerate(rows, 1):
        item_id = row.get(key)
        if not item_id:
            raise ValueError(f"{source_name}: row={row_num}: missing {key}")
        if item_id in indexed:
            raise ValueError(f"{source_name}: duplicate {key}={item_id}")
        indexed[item_id] = row
    return indexed


def sorted_field_counts(rows, field):
    return dict(sorted(Counter(row.get(field) for row in rows).items(), key=lambda item: str(item[0])))

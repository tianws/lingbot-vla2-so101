"""Local episode partitions used by SO101 training and replay."""

import json
import random


def prepared_manifest(root):
    path = root / "runs/data/episodes.json"
    if path.is_file():
        return path
    # Existing prepared datasets bind their checkpoint to this earlier location.
    return root / "configs/episodes.json"


def make_split(sources, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = random.Random(seed)
    groups = {}
    for name in ("dish", "palm_static", "palm_moving"):
        info = json.loads((sources / name / "meta/info.json").read_text())
        count = info["total_episodes"]
        if count < 2:
            raise ValueError(f"{name} needs at least two episodes for a disjoint split")
        size = min(count - 1, max(1, round(count * validation_fraction)))
        held_out = set(rng.sample(range(count), size))
        groups[name] = {
            "source": name,
            "train": [i for i in range(count) if i not in held_out],
            "validation": sorted(held_out),
        }
    return groups

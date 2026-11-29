"""Identify an export by its shard hashes and compare its action projection."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def action_projection(path):
    key = "model.action_out_proj.weight"
    index = json.loads((path / "model.safetensors.index.json").read_text())
    with safe_open(
        path / index["weight_map"][key], framework="pt", device="cpu"
    ) as weights:
        return weights.get_tensor(key).float()


def compare(before, after):
    # Use the training parameter precision for both sides to exclude simple dtype conversions.
    first = action_projection(before).bfloat16().float()
    second = action_projection(after).bfloat16().float()
    difference = (second - first).abs()
    if not torch.isfinite(difference).all() or not difference.any():
        raise ValueError(
            "The action output projection has no finite evidence of a weight update"
        )
    return {
        "tensor": "model.action_out_proj.weight",
        "comparison_precision": "bfloat16",
        "elements": first.numel(),
        "changed_elements": int(difference.count_nonzero()),
        "max_absolute_update": float(difference.max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    report = {
        "previous": args.previous.parent.name
        if args.previous.name == "hf_ckpt"
        else args.previous.name,
        "checkpoint": args.checkpoint.parent.name,
        "action_projection": compare(args.previous, args.checkpoint),
        "sha256": {name: sha256(args.checkpoint / name) for name in shards},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

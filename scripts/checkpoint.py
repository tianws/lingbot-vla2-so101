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


def verification_receipt(base, export, replay):
    manifest = Path(__file__).resolve().parents[1] / "configs/base.sha256"
    for line in manifest.read_text().splitlines():
        expected, filename = line.split()
        if sha256(base / filename) != expected:
            raise ValueError(
                f"Base weight differs from the official release: {filename}"
            )
    if (
        not export["sha256"]
        or replay["weight_sha256"] != export["sha256"]
        or replay["model_class"] != "LingBotVlaV2InferencePolicy"
        or replay["mode"] != "open_loop"
        or not replay["finite_outputs"]
        or replay["action_chunks"] < 1
    ):
        raise ValueError("The replay does not verify this LingBot export")
    return {
        "base_model": "robbyant/lingbot-vla-v2-6b",
        "base_revision": "11c703bf6a5c1f45b3b69168482da11fdbba53d7",
        "base_shards_verified": True,
        "updated_tensor": export["action_projection"]["tensor"],
        "robot": "SO101",
        "policy_class": replay["model_class"],
        "inference_mode": "offline replay of recorded robot observations",
        "device": replay["gpu"],
        "precision": replay["inference_precision"],
        "output_shape": [replay["chunk"], 6],
        "inference_completed_with_finite_actions": True,
        "export_matches_loaded_weights": True,
        "weight_sha256": export["sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Verify against a local replay and emit a model identity receipt",
    )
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
    if args.replay:
        report = verification_receipt(
            args.previous, report, json.loads(args.replay.read_text())
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

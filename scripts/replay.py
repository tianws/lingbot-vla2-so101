"""Evaluate the exported LingBot policy on held-out SO101 camera observations."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from checkpoint import sha256
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
from lingbotvla.data.vla_data.base_dataset import LeRobotDataset
from prepare_data import ROOT, TASKS
from splits import prepared_manifest


def mean_errors(errors):
    means = np.concatenate(errors).mean(axis=0)
    return {
        "joint_mae_degrees": float(means[:5].mean()),
        "gripper_mae_points": float(means[5]),
        "mae_per_dimension": means.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="Exported global_step_N/hf_ckpt"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs/replay.json")
    parser.add_argument("--task", choices=["all", "dish", "palm"], default="all")
    parser.add_argument(
        "--chunk", type=int, default=50, choices=range(1, 51), metavar="1..50"
    )
    parser.add_argument("--episodes-per-group", type=int)
    args = parser.parse_args()
    if args.episodes_per_group is not None and args.episodes_per_group <= 0:
        parser.error("--episodes-per-group must be positive")
    ckpt = args.checkpoint.resolve(strict=True)
    out = args.output.resolve()
    os.chdir(ROOT)  # Upstream reset() looks up configs/robot_configs/<name>.yaml here.
    torch.manual_seed(42)
    stats = ROOT / "runs/data/norm_stats.json"
    signature = json.loads((ckpt.parents[2] / "so101_inputs.json").read_text())
    for key, digest in signature.items():
        if hashlib.sha256((ROOT / key).read_bytes()).hexdigest() != digest:
            parser.error(f"Training input differs from checkpoint: {key}")
    index = ckpt / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    if set(shards) != {p.name for p in ckpt.glob("*.safetensors")}:
        parser.error("Checkpoint directory and shard index disagree")
    weight_sha256 = {name: sha256(ckpt / name) for name in shards}
    policy = LingbotVLAv2Server(
        str(ckpt),
        robot_norm_path=str(stats),
        use_length=args.chunk,
        chunk_ret=True,
        use_bf16=True,
        use_fp32=False,
        use_compile=False,
    )
    if args.chunk > policy.config.chunk_size:
        parser.error(f"Checkpoint horizon is {policy.config.chunk_size}")
    report = {
        "model_class": type(policy.vla).__name__,
        "checkpoint": ckpt.parent.name,
        "checkpoint_index_sha256": sha256(index),
        "weight_sha256": weight_sha256,
        "normalization_sha256": hashlib.sha256(stats.read_bytes()).hexdigest(),
        "mode": "open_loop",
        "inference_precision": "bfloat16",
        "gpu": torch.cuda.get_device_name(),
        "seed": 42,
        "chunk": args.chunk,
        "groups": {},
    }
    splits = json.loads(prepared_manifest(ROOT).read_text())
    times = []
    for group, split in splits.items():
        task = "dish" if group == "dish" else "palm"
        if args.task not in ("all", task):
            continue
        path = ROOT / "runs/data" / group / "validation"
        dataset = LeRobotDataset(group, root=path)
        predicted_errors, hold_errors, episodes = [], [], []
        for ep, original in enumerate(
            sorted(split["validation"])[: args.episodes_per_group]
        ):
            meta = dataset.meta.episodes[ep]
            start, end = meta["dataset_from_index"], meta["dataset_to_index"]
            policy.reset("so101")
            for i in range(start, end, args.chunk):
                row = dataset[i]
                assert row["task"] == TASKS[task]
                state = row["observation.state"].numpy()
                observation = {"observation.state": state, "task": row["task"]}
                for cam in ("top", "wrist"):
                    key = f"observation.images.{cam}"
                    observation[key] = row[key].permute(1, 2, 0).contiguous().numpy()
                t0 = time.perf_counter()
                prediction = np.asarray(policy.infer(observation)["action"])
                times.append(time.perf_counter() - t0)
                if (
                    prediction.shape != (args.chunk, 6)
                    or not np.isfinite(prediction).all()
                ):
                    raise ValueError(
                        f"Invalid output for {group}:{original}:{i}: {prediction.shape}"
                    )
                n = min(args.chunk, end - i)
                target = torch.stack(dataset.hf_dataset[i : i + n]["action"]).numpy()
                predicted_errors.append(np.abs(prediction[:n] - target))
                hold_errors.append(np.abs(state - target))
            episodes.append({"source_episode": original, "frames": end - start})
            print(f"{group} episode {original}: {end - start} frames", flush=True)
        report["groups"][group] = {
            "episodes": episodes,
            "frames": sum(x["frames"] for x in episodes),
            "policy": mean_errors(predicted_errors),
            "hold_current_state": mean_errors(hold_errors),
        }
    report.update(
        action_chunks=len(times),
        median_seconds_per_chunk=float(np.median(times)),
        p95_seconds_per_chunk=float(np.percentile(times, 95)),
        peak_pytorch_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        finite_outputs=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()

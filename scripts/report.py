"""Produce a portable validation report and figure from the two-stage local run."""

import csv
import json
import re
import statistics
from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")
import numpy as np
import yaml
from matplotlib import pyplot as plt
from prepare_data import ROOT

RUN = ROOT / "runs"
RESULT = ROOT / "results"


def read_json(path):
    return json.loads(path.read_text())


def training_metrics():
    rows = []
    logs = [
        (RUN / "logs/train2.log").read_text(),
        (RUN / "logs/train100.log").read_text(),
    ]
    if not re.search(
        r"Load distributed checkpoint from [^\n]*global_step_2 successfully", logs[1]
    ):
        raise ValueError("Missing distributed checkpoint restore at step 2")
    for log in logs:
        for step, metrics in re.findall(r"Step (\d+)/\d+, Epoch \d+, ([^\n\r]+)", log):
            values = dict(re.findall(r"(\w+) +([-+.\deE]+)", metrics))
            rows.append(
                {
                    "step": int(step),
                    "loss": float(values["Loss"]),
                    "action_loss": float(values["VLA_Loss"]),
                    "gradient_norm": float(values["GradNorm"]),
                    "seconds": float(values["StepTime"]),
                    "skipped_batches": int(values["Ignore_Batch_Num"]),
                }
            )
    if [row["step"] for row in rows] != list(range(1, 101)):
        raise ValueError(
            "Expected one log record for every optimizer step 1 through 100"
        )
    if any(
        row["skipped_batches"] or not np.isfinite(list(row.values())).all()
        for row in rows
    ):
        raise ValueError("Invalid training metrics")
    return rows


def figure(rows, replay):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#26384b",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 5.1), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.73, wspace=0.35)
    fig.text(
        0.075,
        0.90,
        "LingBot-VLA 2.0  /  SO101 wristband tasks",
        size=21,
        weight="bold",
        color="#182b41",
    )
    frames = sum(g["frames"] for g in replay["groups"].values())
    fig.text(
        0.075,
        0.82,
        f"2 × RTX 3090 training  ·  Step 100 checkpoint  ·  Single-GPU replay on {frames:,} held-out frames",
        size=12,
        color="#435467",
    )
    x = [r["step"] for r in rows]
    y = [r["loss"] for r in rows]
    left.plot(x, y, color="#94b4ba", linewidth=1, label="Per step")
    left.plot(
        x[9:],
        np.convolve(y, np.ones(10) / 10, mode="valid"),
        color="#006863",
        lw=2,
        label="10-step mean",
    )
    left.set(xlabel="Optimizer step", ylabel="Training loss", xlim=(1, 100))
    left.legend(frameon=False)
    groups = list(replay["groups"].values())
    ix = np.arange(len(groups))
    right.bar(
        ix - 0.19,
        [g["policy"]["joint_mae_degrees"] for g in groups],
        width=0.38,
        color="#006863",
        label="LingBot",
    )
    right.bar(
        ix + 0.19,
        [g["hold_current_state"]["joint_mae_degrees"] for g in groups],
        width=0.38,
        color="#adb7c1",
        label="Hold state",
    )
    right.set(
        ylabel="Joint MAE (degrees)",
        xticks=ix,
        xticklabels=["Dish", "Still palm", "Moving palm"],
    )
    right.set_ylim(0, right.get_ylim()[1] * 1.21)
    right.legend(frameon=False, ncol=2, loc="upper center")
    for ax in [left, right]:
        ax.grid(axis="y", color="#e1e7eb")
        ax.set_axisbelow(True)
    fig.text(
        0.075,
        0.075,
        f"Loaded class: {replay['model_class']}     |     First export shard SHA-256: {next(iter(replay['weight_sha256'].values()))[:24]}…",
        color="#435467",
        size=10,
    )
    fig.text(
        0.075,
        0.030,
        "Replay uses recorded observations. Hold state repeats the measured joint positions throughout a chunk.",
        color="#435467",
        size=10,
    )
    fig.savefig(RESULT / "verification.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    rows = training_metrics()
    replay = read_json(RUN / "replay.json")
    a, b = (read_json(RUN / f"checkpoint{step}.json") for step in (2, 100))
    splits = read_json(RUN / "data/summary.json")
    binding = read_json(RUN / "train/so101_inputs.json")
    training_config = yaml.safe_load((RUN / "train/lingbotvla_cli.yaml").read_text())[
        "train"
    ]
    if (
        replay["checkpoint"] != b["checkpoint"]
        or replay["normalization_sha256"] != splits["norm_stats_sha256"]
    ):
        raise ValueError("Replay and training artifacts differ")
    if replay["weight_sha256"] != b["sha256"]:
        raise ValueError("Loaded weights differ from the hashed training export")
    if not replay["finite_outputs"] or set(replay["groups"]) != {
        "dish",
        "palm_static",
        "palm_moving",
    }:
        raise ValueError("Incomplete replay")
    for key, group in replay["groups"].items():
        if splits[key]["validation"] != {
            "episodes": len(group["episodes"]),
            "frames": group["frames"],
        }:
            raise ValueError(f"Replay did not cover all held-out frames in {key}")
    report = {
        "base_model": "robbyant/lingbot-vla-v2-6b",
        "base_revision": "11c703bf6a5c1f45b3b69168482da11fdbba53d7",
        "upstream_revision": "be969b8fd117fb70550c5d4bf4bc328211b5b1b6",
        "packages": {
            k: version(k)
            for k in [
                "torch",
                "torchvision",
                "torchcodec",
                "lerobot",
                "transformers",
                "flash_attn",
            ]
        },
        "split": splits,
        "training_input_sha256": binding,
        "mapping": read_json(RUN / "mapping.json"),
        "training": {
            "gpus": 2,
            "settings": {
                k: training_config[k]
                for k in (
                    "data_parallel_mode",
                    "train_expert_only",
                    "freeze_vision_encoder",
                    "enable_gradient_checkpointing",
                    "micro_batch_size",
                    "global_batch_size",
                    "optimizer",
                    "lr",
                    "use_moe_expert_lr",
                    "chunk_size",
                    "seed",
                )
            },
            "optimizer_steps": len(rows),
            "resume_step": 2,
            "median_step_seconds": statistics.median(r["seconds"] for r in rows),
            "first_10_mean_loss": statistics.mean(r["loss"] for r in rows[:10]),
            "last_10_mean_loss": statistics.mean(r["loss"] for r in rows[-10:]),
            "skipped_batches": sum(r["skipped_batches"] for r in rows),
        },
        "checkpoints": [a, b],
        "replay": replay,
        "physical_rollout": "not evaluated",
    }
    RESULT.mkdir(exist_ok=True)
    (RESULT / "local-run.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (RESULT / "training.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    figure(rows, replay)


if __name__ == "__main__":
    main()

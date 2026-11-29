"""Run official LingBot-VLA 2.0 action-expert post-training on two local GPUs."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from splits import prepared_manifest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "be969b8fd117fb70550c5d4bf4bc328211b5b1b6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, required=True, help="Total optimizer steps for this run"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    upstream = Path(os.environ["LINGBOT_ROOT"]).resolve(strict=True)
    assets = Path(os.environ["CHECKPOINT_ROOT"]).resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", upstream, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM:
        parser.error(f"LingBot checkout must be at {UPSTREAM}")
    output = ROOT / "runs/train"
    output.mkdir(parents=True, exist_ok=True)
    lock_file = (output / ".lock").open("a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"A training process is already using {output}")
    os.set_inheritable(lock_file.fileno(), True)
    checkpoints = list((output / "checkpoints").glob("global_step_*"))
    if checkpoints and not args.resume:
        parser.error("A checkpoint already exists. Use --resume to continue training.")
    if args.resume and not checkpoints:
        parser.error("No checkpoint is available to resume.")
    if args.resume and args.steps <= max(
        int(p.name.removeprefix("global_step_")) for p in checkpoints
    ):
        parser.error("--steps must exceed the saved step when resuming")
    data = ROOT / "runs/data"
    stats = (data / "norm_stats.json").resolve(strict=True)
    binding = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            stats,
            ROOT / "configs/robot_configs/so101.yaml",
            prepared_manifest(ROOT),
        )
    }
    signature = output / "so101_inputs.json"
    if signature.exists() and json.loads(signature.read_text()) != binding:
        parser.error(
            "Existing training output uses different SO101 data or configuration."
        )
    signature.write_text(json.dumps(binding, indent=2) + "\n")
    train_list = data / "train.txt"
    groups = ["dish", "palm_static", "palm_moving"]
    train_list.write_text(
        "".join(
            f"so101 {(data / group / 'train').resolve(strict=True)}\n"
            for group in groups
        )
    )
    config = yaml.safe_load(
        (upstream / "configs/vla/robotwin/robotwin.yaml").read_text()
    )
    base = assets / "lingbot-vla-v2-6b"
    config["model"].update(
        model_path=str(base), tokenizer_path=str(assets / "Qwen3-VL-4B-Instruct")
    )
    config["data"].update(
        train_path=str(train_list),
        robot_config_root=str(ROOT / "configs/robot_configs"),
        norm_stats_file=str(stats),
        num_workers=2,
        prompt_type="global",
    )
    train = config["train"]
    train.update(
        output_dir=str(output),
        data_parallel_mode="fsdp2",
        enable_full_shard=True,
        enable_gradient_checkpointing=True,
        enable_mixed_precision=False,
        enable_fp32=False,
        init_device="cuda",
        train_expert_only=True,
        freeze_vision_encoder=True,
        micro_batch_size=1,
        gradient_accumulation_steps=1,
        global_batch_size=2,
        optimizer="anyprecision_adamw",
        lr=5e-5,
        lr_min=5e-5,
        lr_decay_style="constant",
        use_compile=False,
        use_wandb=False,
        max_steps=args.steps,
        save_steps=args.steps,
        save_hf_weights=True,
        async_save_hf_weights=False,
        enable_resume=args.resume,
        seed=42,
        empty_cache_steps=10,
    )
    align = train["align_params"]
    align["depth"].update(
        moge_path=str(assets / "moge-2-vitb-normal/model.pt"),
        morgbd_path=str(base / "depth/model.pt"),
    )
    align["video"].update(
        ckpt_path=str(base / "dino_video/teacher_step_10000.pth"),
        config_path=str(base / "dino_video/config.yaml"),
    )
    align["visual_steps"] = 10000
    config_path = ROOT / f"runs/train-{args.steps}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    os.chdir(ROOT)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(upstream), os.environ.get("PYTHONPATH")])
    )
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(upstream / "tasks/vla/train_lingbotvla.py"),
            str(config_path),
        ],
    )


if __name__ == "__main__":
    main()

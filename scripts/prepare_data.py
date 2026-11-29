"""Create lossless indexed LeRobot v3 splits and SO101 train-only statistics."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets import dataset_tools
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from splits import make_split

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
TASKS = {
    "dish": "Pick up the wristband from the table and place it in the dish.",
    "palm": "Pick up the wristband and place it on the person's open palm.",
}


def link_videos(source, destination, episode_mapping):
    # Preserve the original AV1 frames and timestamps in the shared v3 video files.
    metadata = {}
    for old, new in episode_mapping.items():
        episode = source.meta.episodes[old]
        metadata[new] = {k: v for k, v in episode.items() if k.startswith("videos/")}
        for camera in source.meta.video_keys:
            relative = source.meta.get_video_file_path(old, camera)
            link = destination.root / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to((source.root / relative).resolve(strict=True))
    return metadata


def statistics(samples):
    array = np.concatenate(samples).astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Dataset contains non-finite joint values")
    values = {
        "mean": array.mean(0),
        "std": array.std(0),
        "min": array.min(0),
        "max": array.max(0),
    }
    for q in (1, 2, 98, 99):
        values[f"q{q:02}"] = np.percentile(array, q, axis=0)
    return {key: value.tolist() for key, value in values.items()}


def prepare(sources, out, groups):
    if set(groups) != {"dish", "palm_static", "palm_moving"}:
        raise ValueError(
            "The episode manifest must include dish, palm_static and palm_moving"
        )
    (out / "episodes.json").write_text(json.dumps(groups, indent=2) + "\n")
    samples = {"action": [], "observation.state": []}
    report = {}
    for name, group in groups.items():
        source = sources / group["source"]
        dataset = LeRobotDataset(source.name, root=source)
        info = dataset.meta.info
        for key in samples:
            assert info["features"][key]["names"] == JOINTS
        for camera, shape in [("top", [480, 640, 3]), ("wrist", [640, 480, 3])]:
            assert (
                list(info["features"][f"observation.images.{camera}"]["shape"]) == shape
            )
        assert info["fps"] == 30 and info["codebase_version"] == "v3.0"
        split_ids = {k: group[k] for k in ("train", "validation")}
        combined = sorted(split_ids["train"] + split_ids["validation"])
        assert combined == list(range(dataset.num_episodes))
        task = TASKS["dish" if name == "dish" else "palm"]
        assert all(dataset.meta.episodes[i]["tasks"] == [task] for i in combined)
        with patch.object(dataset_tools, "_copy_and_reindex_videos", link_videos):
            splits = dataset_tools.split_dataset(
                dataset, split_ids, output_dir=out / name
            )
        report[name] = {}
        for split, subset in splits.items():
            selected = sorted(split_ids[split])
            assert len(selected) == subset.num_episodes
            frames = 0
            for idx, original in enumerate(selected):
                before = dataset.meta.episodes[original]
                after = subset.meta.episodes[idx]
                assert after["length"] == before["length"]
                assert all(
                    after[k] == v for k, v in before.items() if k.startswith("videos/")
                )
                frames += after["length"]
            assert frames == len(subset)
            report[name][split] = {"episodes": len(selected), "frames": frames}
        for filename in sorted((out / name / "train/data").rglob("*.parquet")):
            table = pq.read_table(filename, columns=list(samples))
            for key, values in samples.items():
                values.append(np.asarray(table[key].to_pylist()))
    stats = {}
    for key, arrays in samples.items():
        for joint, span in [
            ("arm.position", slice(0, 5)),
            ("effector.position", slice(5, 6)),
        ]:
            stats[f"{key}.{joint}"] = statistics([a[:, span] for a in arrays])
    (out / "norm_stats.json").write_text(
        json.dumps({"norm_stats": stats}, indent=2) + "\n"
    )
    report["norm_stats_sha256"] = hashlib.sha256(
        (out / "norm_stats.json").read_bytes()
    ).hexdigest()
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", type=Path, help="Directory containing the three source datasets"
    )
    parser.add_argument(
        "--splits", type=Path, help="Use an existing local episode manifest"
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = ROOT / "runs/data"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f"{output} already exists; prepared data can be reused")
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "data"
        staged.mkdir()
        sources = args.sources.resolve(strict=True)
        manifest = args.splits or ROOT / "configs/episodes.json"
        groups = (
            json.loads(manifest.read_text())
            if args.splits or manifest.is_file()
            else make_split(sources, args.validation_fraction, args.seed)
        )
        prepare(sources, staged, groups)
        staged.rename(output)

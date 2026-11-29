"""Check the upstream SO101 transform against real recordings without a GPU."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from lingbotvla.data.vla_data.base_dataset import LeRobotDataset
from lingbotvla.data.vla_data.utils import FeatureTransform
from prepare_data import ROOT
from splits import prepared_manifest


def check(sources):
    groups = json.loads(prepared_manifest(ROOT).read_text())
    recipe = Path(os.environ["LINGBOT_ROOT"]) / "configs/vla/robotwin/robotwin.yaml"
    data = yaml.safe_load(recipe.read_text())["data"]
    config = SimpleNamespace(
        joints=list(map(str, data["joints"])),
        cameras=data["cameras"],
        norm_type=list(map(str, data["norm_type"])),
    )
    transform = FeatureTransform(
        ROOT / "configs/robot_configs/so101.yaml",
        config,
        None,
        None,
        disabled_image_features=True,
        norm_stats_path=ROOT / "runs/data/norm_stats.json",
    )
    report = {}
    for name, group in groups.items():
        original = sources / group["source"]
        raw = LeRobotDataset(original.name, root=original)
        folder = ROOT / "runs/data" / name / "validation"
        subset = LeRobotDataset(folder.name, root=folder)
        worst = 0.0
        for idx, old in enumerate(sorted(group["validation"])):
            meta = subset.meta.episodes[idx]
            offset = meta["length"] // 2
            i = meta["dataset_from_index"] + offset
            row = subset[i]
            source = raw[raw.meta.episodes[old]["dataset_from_index"] + offset]
            for key in (
                "observation.images.wrist",
                "observation.images.top",
                "action",
                "observation.state",
            ):
                torch.testing.assert_close(row[key], source[key], rtol=0, atol=0)
            assert source["task"] == row["task"]
            actions = torch.stack(
                subset.hf_dataset[i : min(i + 50, meta["dataset_to_index"])]["action"]
            )
            if len(actions) < 50:
                actions = torch.cat(
                    [actions, actions[-1:].expand(50 - len(actions), -1)]
                )
            row.update(
                action=actions.clone(), action_is_pad=torch.zeros(50, dtype=torch.bool)
            )
            mapped = transform.convert_features(row, w_action=True)
            mapped = transform.normalizer.normalize(mapped)
            packed = transform.pad_and_concat(mapped)
            assert packed["action_joint_mask"].nonzero().flatten().tolist() == [
                0,
                1,
                2,
                3,
                4,
                28,
            ]
            inputs = {
                "state": packed["state"],
                "actions": packed["action"],
                "state_joint_mask": packed["state_joint_mask"],
                "action_joint_mask": packed["action_joint_mask"],
            }
            restored = transform.unapply(
                {
                    k: torch.nn.functional.pad(v, (0, 55 - v.shape[-1]))
                    for k, v in inputs.items()
                }
            )
            for key, expected in (
                ("observation.state", source["observation.state"]),
                ("action", actions),
            ):
                actual = restored[key]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
                worst = max(worst, float((actual - expected).abs().max()))
        report[name] = {
            "source_and_split_frames_matched": len(group["validation"]),
            "max_roundtrip_error_native_units": worst,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    report = check(args.sources.resolve(strict=True))
    (ROOT / "runs/mapping.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

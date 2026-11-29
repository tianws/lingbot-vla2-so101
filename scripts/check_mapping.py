"""Check the upstream SO101 transform against real recordings without a GPU."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lingbotvla.data.vla_data.base_dataset import LeRobotDataset
from lingbotvla.data.vla_data.utils import FeatureTransform

from prepare_data import ROOT


def check(sources):
    groups = json.loads((ROOT / "configs/episodes.json").read_text())
    config = SimpleNamespace(joints=["{'arm.position': 14}", "{'end.position': 14}", "{'effector.position': 2}"],
                             cameras=["camera_top", "camera_wrist_left", "camera_wrist_right"],
                             norm_type=["{'arm.position':'bounds_99_woclip'}", "{'effector.position':'bounds_99_woclip'}"])
    transform = FeatureTransform(ROOT / "configs/robot_configs/so101.yaml", config, None, None,
                                 disabled_image_features=True, norm_stats_path=ROOT / "runs/data/norm_stats.json")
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
            for key in ("observation.images.wrist", "observation.images.top", "action", "observation.state"):
                torch.testing.assert_close(row[key], source[key], rtol=0, atol=0)
            assert source["task"] == row["task"]
            actions = torch.stack(subset.hf_dataset[i:min(i + 50, meta["dataset_to_index"])]["action"])
            if len(actions) < 50:
                actions = torch.cat([actions, actions[-1:].expand(50 - len(actions), -1)])
            row.update(action=actions.clone(), action_is_pad=torch.zeros(50, dtype=torch.bool))
            mapped = transform.convert_features(row, w_action=True)
            mapped = transform.normalizer.normalize(mapped)
            packed = transform.pad_and_concat(mapped)
            assert packed["action_joint_mask"].nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 28]
            pad = torch.nn.functional.pad
            restored = transform.unapply({"state": pad(packed["state"], (0, 25)),
                                          "actions": pad(packed["action"], (0, 25)),
                                          "state_joint_mask": pad(packed["state_joint_mask"], (0, 25)),
                                          "action_joint_mask": pad(packed["action_joint_mask"], (0, 25))})
            for key, expected in (("observation.state", source["observation.state"]), ("action", actions)):
                actual = restored[key]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
                worst = max(worst, float((actual - expected).abs().max()))
        report[name] = {"source_and_split_frames_matched": len(group["validation"]),
                        "max_roundtrip_error_native_units": worst}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    report = check(args.sources.resolve(strict=True))
    (ROOT / "runs/mapping.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

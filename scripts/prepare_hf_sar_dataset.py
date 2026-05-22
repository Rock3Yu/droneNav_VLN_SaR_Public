#!/usr/bin/env python3
"""Prepare the Part A SAR trajectory collection for Hugging Face upload."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ACTION_NAMES = {
    0: "stop",
    1: "forward_3",
    2: "turn_left",
    3: "turn_right",
    4: "up",
    5: "down",
    6: "strafe_left",
    7: "strafe_right",
    8: "forward_6",
    9: "forward_9",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repack train/collect_out/part_a into hf/sar_traj_dataset."
    )
    parser.add_argument("--collect_dir", default="train/collect_out/part_a")
    parser.add_argument("--config", default="configs/train_sar_airsim16.json")
    parser.add_argument("--out_dir", default="hf/sar_traj_dataset")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing output directory before writing.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    with path.open("w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def action_names(actions: list[int]) -> list[str]:
    return [ACTION_NAMES.get(a, str(a)) for a in actions]


def route_type_from_image_path(image_path: str) -> str:
    parts = image_path.split("/")
    if "astar_data" in parts:
        idx = parts.index("astar_data") + 1
        if idx < len(parts):
            return parts[idx]
    return "unknown"


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * q))))
    return float(arr[idx])


def draw_map(item: dict[str, Any], save_path: Path) -> None:
    search_pos = np.array([p[:2] for p in item["pos"]], dtype=float)
    return_pos = np.array([p[:2] for p in item["return_traj"]["pos"]], dtype=float)

    fig, ax = plt.subplots(figsize=(5, 5))

    # User-facing convention for this HF package: red = search, blue = return.
    ax.plot(
        search_pos[:, 0],
        search_pos[:, 1],
        color="#d62728",
        marker="o",
        markersize=3,
        linewidth=1.6,
        label="search",
    )
    ax.plot(
        return_pos[:, 0],
        return_pos[:, 1],
        color="#1f77b4",
        marker="s",
        markersize=3,
        linewidth=1.6,
        linestyle="--",
        label="return",
    )
    ax.scatter(search_pos[0, 0], search_pos[0, 1], color="#2ca02c", marker="^", s=70, label="start")
    ax.scatter(search_pos[-1, 0], search_pos[-1, 1], color="#111111", marker="x", s=70, label="target")

    ax.set_title(item.get("pair_id", ""), fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def write_readme(path: Path) -> None:
    text = """---
task_categories:
- robotics
- visual-question-answering
language:
- en
size_categories:
- 1K<n<10K
---

# SAR Drone VLN Return Trajectory Dataset

This dataset contains 3,000 search-and-rescue drone navigation trajectories
prepared from the project Part A collection. Each trajectory keeps the original
`pair_id` such as `traj_4775`; IDs are not renumbered because this subset was
sampled from a larger SAR configuration.

本数据集包含 3,000 条无人机搜救导航轨迹，来自项目 Part A 采集结果。每条轨迹保留原始
`pair_id`，例如 `traj_4775`；因为该子集是从更大的 SAR 配置中抽样得到的，所以不会重新编号。

## Files / 文件结构

```text
sar_traj_dataset/
├── README.md
├── ANALYSIS.md
├── metadata.json
└── data/
    └── traj_xxxx/
        ├── images/
        ├── map.png
        └── trajectory.json
```

There are no predefined train/validation/test splits. Users should create their
own splits according to their experiments.

本版本不提供固定的 train/validation/test 划分，用户可以按自己的实验需求自行划分。

## Per-Trajectory Contents / 单条轨迹内容

- `images/`: return-stage RGB observations resized to 224 x 224.
- `map.png`: 2D trajectory overview. Red is the search path, blue is the return path.
- `trajectory.json`: original search trajectory, generated return trajectory, and training samples.

- `images/`：返航阶段的 RGB 观测图，尺寸为 224 x 224。
- `map.png`：二维轨迹示意图。红色表示 search，蓝色表示 return。
- `trajectory.json`：原始搜索轨迹、生成的返航轨迹和训练样本。

## Metadata / 元数据

`metadata.json` stores dataset-level statistics, action definitions, source
paths, route-type counts, action counts, and one compact summary record for each
trajectory.

`metadata.json` 保存数据集级统计、动作定义、来源路径、路线类型分布、动作分布，以及每条轨迹的一条简要摘要。

The original Part A distribution report is moved to `ANALYSIS.md`.

原 Part A 分布分析报告已移到 `ANALYSIS.md`。
"""
    path.write_text(text, encoding="utf-8")


def write_gitattributes(path: Path) -> None:
    text = """*.png filter=lfs diff=lfs merge=lfs -text
*.jpg filter=lfs diff=lfs merge=lfs -text
*.jpeg filter=lfs diff=lfs merge=lfs -text
*.mp4 filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    collect_dir = Path(args.collect_dir)
    config_path = Path(args.config)
    out_dir = Path(args.out_dir)

    samples_path = collect_dir / "samples.json"
    images_dir = collect_dir / "images"
    source_readme = collect_dir / "README.md"

    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} already exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)

    print(f"Loading samples: {samples_path}")
    samples = load_json(samples_path)
    print(f"Loading config: {config_path}")
    config_items = load_json(config_path)

    pair_to_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        pair_to_samples[sample["pair_id"]].append(sample)
    for rows in pair_to_samples.values():
        rows.sort(key=lambda row: row["step"])

    config_by_pair = {item["pair_id"]: (idx, item) for idx, item in enumerate(config_items)}
    missing = sorted(set(pair_to_samples) - set(config_by_pair))
    if missing:
        raise KeyError(f"{len(missing)} pair_id values are missing from {config_path}: {missing[:5]}")

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True)
    write_readme(out_dir / "README.md")
    write_gitattributes(out_dir / ".gitattributes")
    if source_readme.exists():
        shutil.copy2(source_readme, out_dir / "ANALYSIS.md")

    route_counts: Counter[str] = Counter()
    search_action_counts: Counter[str] = Counter()
    return_action_counts: Counter[str] = Counter()
    sample_action_counts: Counter[str] = Counter()
    trajectory_summaries = []
    return_lengths = []
    search_lengths = []

    pair_ids = sorted(pair_to_samples)
    total = len(pair_ids)
    for n, pair_id in enumerate(pair_ids, start=1):
        config_index, item = config_by_pair[pair_id]
        rows = pair_to_samples[pair_id]
        traj_dir = data_dir / pair_id
        traj_img_dir = traj_dir / "images"
        traj_img_dir.mkdir(parents=True)

        for row in rows:
            src = collect_dir / row["image"]
            dst = traj_dir / row["image"]
            shutil.copy2(src, dst)

        draw_map(item, traj_dir / "map.png")

        route_type = route_type_from_image_path(item.get("image_path", ""))
        route_counts[route_type] += 1
        search_actions = item["action"]
        return_actions = item["return_traj"]["action"]
        for name in action_names(search_actions):
            search_action_counts[name] += 1
        for name in action_names(return_actions):
            return_action_counts[name] += 1
        for row in rows:
            sample_action_counts[ACTION_NAMES.get(row["action"], str(row["action"]))] += 1

        prompt = rows[0].get("prompt", "") if rows else ""
        history = rows[0].get("history", "") if rows else ""
        search_lengths.append(len(search_actions))
        return_lengths.append(len(return_actions))

        trajectory = {
            "schema_version": "1.0",
            "pair_id": pair_id,
            "source": {
                "collect_dir": str(collect_dir),
                "config": str(config_path),
                "config_index": config_index,
                "image_path": item.get("image_path", ""),
                "route_type": route_type,
            },
            "gpt_instruction": item.get("gpt_instruction", ""),
            "search": {
                "actions": search_actions,
                "action_names": action_names(search_actions),
                "positions": item["pos"],
                "yaw": item["yaw"],
                "index_list": item.get("index_list", []),
            },
            "return": {
                "instruction": item["return_traj"].get("gpt_instruction", "Return to the starting point."),
                "actions": return_actions,
                "action_names": action_names(return_actions),
                "positions": item["return_traj"]["pos"],
                "yaw": item["return_traj"]["yaw"],
                "phase": item["return_traj"].get("phase", "return"),
            },
            "training_samples": [
                {
                    "step": row["step"],
                    "image": row["image"],
                    "image_prev": row["image_prev"],
                    "image_first": row["image_first"],
                    "prompt": row["prompt"],
                    "action": row["action"],
                    "action_name": ACTION_NAMES.get(row["action"], str(row["action"])),
                    "history": row["history"],
                    "is_first": row["is_first"],
                    "is_last": row["is_last"],
                }
                for row in rows
            ],
        }
        dump_json(traj_dir / "trajectory.json", trajectory)

        trajectory_summaries.append(
            {
                "pair_id": pair_id,
                "source_config_index": config_index,
                "route_type": route_type,
                "num_search_steps": len(search_actions),
                "num_return_steps": len(return_actions),
                "num_images": len(rows),
                "instruction": item.get("gpt_instruction", ""),
                "history": history,
                "prompt_sha256_16": hash_text(prompt),
                "trajectory_path": f"data/{pair_id}/trajectory.json",
                "map_path": f"data/{pair_id}/map.png",
                "image_dir": f"data/{pair_id}/images",
            }
        )

        if n == 1 or n % 100 == 0 or n == total:
            print(f"[{n}/{total}] wrote {pair_id}")

    metadata = {
        "dataset_name": "sar_traj_dataset",
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "collect_dir": str(collect_dir),
            "samples_json": str(samples_path),
            "config": str(config_path),
            "source_readme": str(source_readme),
        },
        "has_predefined_splits": False,
        "num_trajectories": len(pair_ids),
        "num_training_samples": len(samples),
        "files_per_trajectory": ["images/", "map.png", "trajectory.json"],
        "action_space": {str(k): v for k, v in ACTION_NAMES.items()},
        "statistics": {
            "search_steps": {
                "min": min(search_lengths),
                "mean": mean(search_lengths),
                "median": median(search_lengths),
                "p90": percentile(search_lengths, 0.90),
                "max": max(search_lengths),
            },
            "return_steps": {
                "min": min(return_lengths),
                "mean": mean(return_lengths),
                "median": median(return_lengths),
                "p90": percentile(return_lengths, 0.90),
                "max": max(return_lengths),
            },
            "route_type_counts": dict(sorted(route_counts.items())),
            "search_action_counts": dict(sorted(search_action_counts.items())),
            "return_action_counts": dict(sorted(return_action_counts.items())),
            "training_sample_action_counts": dict(sorted(sample_action_counts.items())),
        },
        "notes": [
            "No train/validation/test split is provided; users should define splits themselves.",
            "Trajectory directory names preserve original pair_id values from the source config.",
            "In map.png, red denotes search and blue denotes return.",
            "ANALYSIS.md contains the original Part A distribution report.",
        ],
        "trajectories": trajectory_summaries,
    }
    dump_json(out_dir / "metadata.json", metadata)
    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()

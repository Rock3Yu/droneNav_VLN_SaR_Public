#!/usr/bin/env python3
"""
download_openfly.py — 从 HuggingFace 下载 OpenFly 训练数据集（parquet，含图像）

默认只下载 traj/env_airsim_16/（254 GB），支持按轨迹类型过滤。
下载可中断续传（huggingface_hub 自动处理）。

Run from project root:
    conda activate openfly
    python scripts/download_openfly.py --out /home/rock/data/openfly
    python scripts/download_openfly.py --out /home/rock/data/openfly --types low_long low_short
"""

import argparse
import os
import time
from pathlib import Path

REPO_ID   = "IPEC-COMMUNITY/OpenFly"
ALL_TYPES = [
    "high_average", "high_long", "high_short",
    "low_average",  "low_average_updown",
    "low_long",     "low_long_updown",
    "low_short",    "low_short_updown",
    "medium_average", "medium_average_updown",
    "medium_long",  "medium_long_updown",
    "medium_short", "medium_short_updown",
]

# Approximate sizes (GB) per type for progress estimation
TYPE_SIZES = {
    "high_average": 29.4, "high_long": 28.9, "high_short": 16.3,
    "low_average": 14.4,  "low_average_updown": 20.4,
    "low_long": 11.4,     "low_long_updown": 13.6,
    "low_short": 5.7,     "low_short_updown": 10.0,
    "medium_average": 26.4, "medium_average_updown": 6.6,
    "medium_long": 37.9,  "medium_long_updown": 8.8,
    "medium_short": 14.2, "medium_short_updown": 10.6,
}


def human_size(path):
    """Return total size of all files under path in human-readable form."""
    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    for unit in ["B", "KB", "MB", "GB"]:
        if total < 1024:
            return f"{total:.1f} {unit}"
        total /= 1024
    return f"{total:.1f} TB"


def main():
    ap = argparse.ArgumentParser(description="Download OpenFly traj/env_airsim_16 from HuggingFace")
    ap.add_argument("--out",   required=True,
                    help="Local output directory (e.g. /home/rock/data/openfly)")
    ap.add_argument("--env",   default="env_airsim_16",
                    help="Environment name (default: env_airsim_16)")
    ap.add_argument("--types", nargs="+", default=None, metavar="TYPE",
                    help=f"Trajectory types to download. Default: all {len(ALL_TYPES)} types.\n"
                         f"Available: {', '.join(ALL_TYPES)}")
    ap.add_argument("--token", default=None,
                    help="HuggingFace token (optional, only needed for private repos)")
    args = ap.parse_args()

    types = args.types or ALL_TYPES
    invalid = [t for t in types if t not in ALL_TYPES]
    if invalid:
        ap.error(f"Unknown trajectory types: {invalid}\nAvailable: {ALL_TYPES}")

    # Build allow_patterns for snapshot_download
    patterns = [f"traj/{args.env}/astar_data/{t}/*.parquet" for t in types]

    est_gb = sum(TYPE_SIZES.get(t, 0) for t in types)
    print(f"Target  : {REPO_ID}")
    print(f"Env     : {args.env}")
    print(f"Types   : {', '.join(types)}")
    print(f"Est.size: ~{est_gb:.1f} GB")
    print(f"Out dir : {args.out}")
    print()
    print("Starting download (resumable — safe to Ctrl+C and re-run) ...")
    print()

    from huggingface_hub import snapshot_download

    t0 = time.time()
    local_dir = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=args.out,
        local_dir_use_symlinks=False,
        token=args.token,
    )

    elapsed = time.time() - t0
    out_path = Path(args.out) / "traj" / args.env
    size_str = human_size(out_path) if out_path.exists() else "?"
    n_files  = sum(1 for _ in out_path.rglob("*.parquet")) if out_path.exists() else 0

    print()
    print(f"Done in {elapsed/3600:.1f}h")
    print(f"Files   : {n_files} parquet files")
    print(f"Size    : {size_str}")
    print(f"Path    : {out_path}")


if __name__ == "__main__":
    main()

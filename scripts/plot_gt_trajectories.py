#!/usr/bin/env python3
"""
plot_gt_trajectories.py — batch-visualize GT search+return trajectories in 3D.

Same visual style as plot_eval_trajectories.py:
  green : GT search
  red   : GT return
Markers: ★ start, ▲ search endpoint = return start, ▼ return endpoint.
Output filename: {pair_id}_gt.png

Run:
    python scripts/plot_gt_trajectories.py \\
        --gt_config configs/eval_sar_test.json \\
        --out_dir   doc/figs/traj_gt \\
        --max 100
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_eval_trajectories import plot_episode  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Batch-plot GT trajectories in 3D.")
    p.add_argument("--gt_config", default="configs/eval_sar_test.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--elev", type=float, default=25.0)
    p.add_argument("--azim", type=float, default=-60.0)
    return p.parse_args()


def _gt_to_eval_format(gt_ep):
    """Convert a GT episode to the eval-result episode schema used by plot_episode."""
    return {
        "pair_id": gt_ep["pair_id"],
        "search": {
            "SR": 1, "NE": 0.0,
            "trajectory": [
                {"x": p[0], "y": p[1], "z": p[2]} for p in gt_ep["pos"]
            ],
        },
        "return": {
            "SR": 1, "NE": 0.0,
            "trajectory": [
                {"x": p[0], "y": p[1], "z": p[2]} for p in gt_ep["return_traj"]["pos"]
            ],
        },
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    gt = json.load(open(args.gt_config))
    if args.max:
        gt = gt[:args.max]

    for i, gt_ep in enumerate(gt, 1):
        ep = _gt_to_eval_format(gt_ep)
        fig = plt.figure(figsize=(7.5, 6.5))
        ax = fig.add_subplot(111, projection="3d")
        plot_episode(ax, ep)
        ax.view_init(elev=args.elev, azim=args.azim)

        ax.set_title(f"{gt_ep['pair_id']}   GT (search={len(gt_ep['pos'])} steps, "
                     f"return={len(gt_ep['return_traj']['pos'])} steps)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        fig.tight_layout()

        out = os.path.join(args.out_dir, f"{gt_ep['pair_id']}_gt.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        if i % 20 == 0:
            print(f"  {i}/{len(gt)} ...")

    print(f"Done. {len(gt)} figures → {args.out_dir}")


if __name__ == "__main__":
    main()

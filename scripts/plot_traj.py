#!/usr/bin/env python3
"""
plot_traj.py — 2D trajectory visualisation for a single SAR sample.

Draws the search path (blue) and return path (red) on an x-y plane.

Run from project root:
    python scripts/plot_traj.py --idx 1
    python scripts/plot_traj.py --idx 1 --input configs/eval_sar_test.json
    python scripts/plot_traj.py --idx 1 --save doc/traj_sample1.png
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def plot_sample(item, ax=None, title=None):
    search_pos = np.array([p[:2] for p in item["pos"]])        # x-y only
    return_pos = np.array([p[:2] for p in item["return_traj"]["pos"]])

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
        standalone = True
    else:
        standalone = False

    # Search trajectory (blue)
    ax.plot(search_pos[:, 0], search_pos[:, 1], "b-o", markersize=4,
            linewidth=1.5, label="search (A→B)")
    # Return trajectory (red)
    ax.plot(return_pos[:, 0], return_pos[:, 1], "r--s", markersize=4,
            linewidth=1.5, label="return (B→A)")

    # Start / end markers
    ax.plot(*search_pos[0],  "g^", markersize=10, zorder=5, label="start (A)")
    ax.plot(*search_pos[-1], "rx", markersize=10, zorder=5, markeredgewidth=2, label="end (B)")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    pair_id = item.get("pair_id", "")
    instr   = item.get("gpt_instruction", "")[:60]
    t = title or f"{pair_id}\n\"{instr}...\""
    ax.set_title(t, fontsize=8)

    s_steps = len(item["action"])
    r_steps = len(item["return_traj"]["action"])
    ax.text(0.02, 0.02, f"search {s_steps} steps / return {r_steps} steps",
            transform=ax.transAxes, fontsize=7, color="gray")

    if standalone:
        plt.tight_layout()
    return ax


def main():
    ap = argparse.ArgumentParser(description="Plot 2D SAR trajectory for one sample")
    ap.add_argument("--input", default="configs/eval_sar_test.json",
                    help="SAR JSON file (default: configs/eval_sar_test.json)")
    ap.add_argument("--idx",   type=int, default=1,
                    help="Sample index (0-based, default: 1)")
    ap.add_argument("--save",  default=None,
                    help="Save path (.png/.pdf). If omitted, shows interactive window.")
    args = ap.parse_args()

    with open(args.input) as f:
        items = json.load(f)

    if args.idx < 0 or args.idx >= len(items):
        raise ValueError(f"--idx {args.idx} out of range (file has {len(items)} entries)")

    item = items[args.idx]
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_sample(item, ax=ax)
    plt.tight_layout()

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        plt.savefig(args.save, dpi=150)
        print(f"Saved → {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()

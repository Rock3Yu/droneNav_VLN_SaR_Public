#!/usr/bin/env python3
"""
plot_eval_trajectories.py — batch-visualize search/return trajectories in 3D.

Each plot is a 3D top-down-ish view showing only:
  green : real search trajectory (what the agent flew)
  red   : real return trajectory (what the agent flew)

Markers: ★ start, ▲ search endpoint = return start, ▼ return endpoint.
Output filename: {pair_id}_s{0|1}_r{0|1}.png

Run:
    python scripts/plot_eval_trajectories.py \\
        --eval_json train/eval_sar_out/lora_part_a_10k_3ep_8500_100/sar_vllm_lora_20260505_214245.json \\
        --out_dir   doc/figs/traj_lora_landmark
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)


def parse_args():
    p = argparse.ArgumentParser(description="Batch-plot eval trajectories in 3D.")
    p.add_argument("--eval_json", required=True,
                   help="A sar_vllm*.json or sar_baseline*.json eval result file")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max", type=int, default=None,
                   help="Limit number of episodes (debugging)")
    p.add_argument("--elev", type=float, default=25.0, help="3D elevation angle")
    p.add_argument("--azim", type=float, default=-60.0, help="3D azimuth angle")
    return p.parse_args()


def _xyz(traj_dicts):
    return ([t["x"] for t in traj_dicts],
            [t["y"] for t in traj_dicts],
            [t["z"] for t in traj_dicts])


def plot_episode(ax, ep, alpha=1.0):
    """Draw search (green dashed) + return (red solid) in 3D.

    The return line is offset by 0.2m on each axis so it remains visible when
    search and return overlap (e.g. GT search vs GT return are by construction
    reverse paths along the same waypoints)."""
    sx, sy, sz = _xyz(ep["search"]["trajectory"])
    rx, ry, rz = _xyz(ep["return"]["trajectory"])
    rx = [v + 0.2 for v in rx]
    ry = [v + 0.2 for v in ry]
    rz = [v + 0.2 for v in rz]

    if sx:
        ax.plot(sx, sy, sz, color="green", linewidth=2.0, linestyle="--",
                alpha=alpha, label="Search")
    if rx:
        ax.plot(rx, ry, rz, color="red", linewidth=2.0, linestyle="-",
                alpha=alpha, label="Return (+0.2m offset)")

    # Start (search beginning)
    if sx:
        ax.scatter([sx[0]], [sy[0]], [sz[0]], color="blue",
                   marker="*", s=180, edgecolor="black",
                   depthshade=False, label="Start")
    # Transition (search end = return start)
    if sx:
        ax.scatter([sx[-1]], [sy[-1]], [sz[-1]], color="orange",
                   marker="^", s=90, edgecolor="black",
                   depthshade=False, label="Search end")
    # Return end
    if rx:
        ax.scatter([rx[-1]], [ry[-1]], [rz[-1]], color="red",
                   marker="v", s=90, edgecolor="black",
                   depthshade=False, label="Return end")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    eval_data = json.load(open(args.eval_json))
    eps = eval_data["per_episode"]
    if args.max:
        eps = eps[:args.max]

    n = 0
    for ep in eps:
        pair_id = ep["pair_id"]
        s_sr = int(ep["search"]["SR"])
        r_sr = int(ep["return"]["SR"])

        fig = plt.figure(figsize=(7.5, 6.5))
        ax = fig.add_subplot(111, projection="3d")
        plot_episode(ax, ep)
        ax.view_init(elev=args.elev, azim=args.azim)

        title = (f"{pair_id}   search SR={s_sr}, NE={ep['search']['NE']:.1f}m"
                 f"   |   return SR={r_sr}, NE={ep['return']['NE']:.1f}m")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        fig.tight_layout()

        out = os.path.join(args.out_dir, f"{pair_id}_s{s_sr}_r{r_sr}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        n += 1
        if n % 20 == 0:
            print(f"  {n}/{len(eps)} ...")

    print(f"Done. {n} figures → {args.out_dir}")


if __name__ == "__main__":
    main()

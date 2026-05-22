#!/usr/bin/env python3
"""
validate_return_traj.py — Phase 1a

Simulate every return trajectory in eval_sar_test.json and check whether the
final position is close enough to the search start point (threshold: 20m).

Run from project root:
    python scripts/validate_return_traj.py
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_return_traj import simulate_sequence


SUCCESS_THRESH = 20.0   # metres


def dist3(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _percentile(sorted_vals, p):
    idx = min(int(len(sorted_vals) * p), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _len_stats(lengths):
    s = sorted(lengths)
    n = len(s)
    return {
        "min": s[0], "p25": _percentile(s, 0.25), "median": _percentile(s, 0.5),
        "p75": _percentile(s, 0.75), "p90": _percentile(s, 0.9),
        "max": s[-1], "mean": sum(s) / n,
    }


def validate(in_path="configs/eval_sar_test.json"):
    with open(in_path) as f:
        items = json.load(f)

    errors        = []
    search_lens   = []
    return_lens   = []
    n_ok          = 0

    for item in items:
        ret  = item["return_traj"]
        start_pos = ret["pos"][0]
        goal_pos  = ret["pos"][-1]
        start_yaw = ret["yaw"][0]

        final_pose = simulate_sequence(
            [start_pos[0], start_pos[1], start_pos[2], start_yaw],
            ret["action"]
        )
        final_pos = final_pose[:3]

        err = dist3(final_pos, goal_pos)
        errors.append(err)
        if err < SUCCESS_THRESH:
            n_ok += 1

        search_lens.append(len(item["action"]))
        return_lens.append(len(ret["action"]))

    n = len(items)
    errors_sorted = sorted(errors)

    print(f"Validated {n} return trajectories")
    print(f"  Pass rate (< {SUCCESS_THRESH}m) : {n_ok}/{n}  ({100*n_ok/n:.1f}%)")
    print(f"  Mean error   : {sum(errors)/n:.1f} m")
    print(f"  Median error : {_percentile(errors_sorted, 0.5):.1f} m")
    print(f"  P90 error    : {_percentile(errors_sorted, 0.9):.1f} m")
    print(f"  Max error    : {max(errors):.1f} m")

    # Trajectory length distribution
    ss = _len_stats(search_lens)
    rs = _len_stats(return_lens)
    print(f"\n  Search action length : "
          f"min={ss['min']}  p25={ss['p25']}  median={ss['median']}  "
          f"p75={ss['p75']}  p90={ss['p90']}  max={ss['max']}  mean={ss['mean']:.1f}")
    print(f"  Return action length : "
          f"min={rs['min']}  p25={rs['p25']}  median={rs['median']}  "
          f"p75={rs['p75']}  p90={rs['p90']}  max={rs['max']}  mean={rs['mean']:.1f}")

    # Per-sample detail for failures
    failures = [(i, e) for i, e in enumerate(errors) if e >= SUCCESS_THRESH]
    if failures:
        print(f"\n  Failures ({len(failures)}):")
        for idx, err in failures[:10]:
            item = items[idx]
            n_acts = len(item["return_traj"]["action"])
            print(f"    pair_id={item['pair_id']}  err={err:.1f}m  return_steps={n_acts}")
        if len(failures) > 10:
            print(f"    ... and {len(failures)-10} more")

    return errors


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="configs/eval_sar_test.json")
    args = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    validate(args.input)

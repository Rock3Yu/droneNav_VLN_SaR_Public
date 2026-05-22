#!/usr/bin/env python3
"""
build_return_traj.py — Phase 1a

Read configs/eval_test.json (search trajectories), generate a return trajectory
for each sample by reversing the waypoint sequence and computing the action
sequence needed to navigate B→A within the 10-action discrete space.

Output: configs/eval_sar_test.json
Run from project root:
    python scripts/build_return_traj.py
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Action IDs (mirrors eval.py)
# ---------------------------------------------------------------------------
STOP         = 0
FORWARD_3    = 1
TURN_LEFT    = 2   # +30°
TURN_RIGHT   = 3   # -30°
UP           = 4   # +2m
DOWN         = 5   # -2m
FORWARD_6    = 8
FORWARD_9    = 9

TURN_STEP    = math.radians(30)   # one turn action = 30°
TURN_TOL     = math.radians(15)   # acceptable residual yaw error

# ---------------------------------------------------------------------------
# Geometry helpers  (mirrors eval.py:getPoseAfterMakeAction)
# ---------------------------------------------------------------------------

def _normalize(angle):
    """Wrap angle to (-π, π]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def simulate(pose, action):
    """Apply one action to [x, y, z, yaw] and return new pose."""
    x, y, z, yaw = pose
    s = 3.0
    if action == FORWARD_3:
        x += s * math.cos(yaw);     y += s * math.sin(yaw)
    elif action == TURN_LEFT:
        yaw += TURN_STEP
    elif action == TURN_RIGHT:
        yaw -= TURN_STEP
    elif action == UP:
        z += 2.0
    elif action == DOWN:
        z -= 2.0
    elif action == FORWARD_6:
        x += 2 * s * math.cos(yaw); y += 2 * s * math.sin(yaw)
    elif action == FORWARD_9:
        x += 3 * s * math.cos(yaw); y += 3 * s * math.sin(yaw)
    # STOP: no change
    return [x, y, z, _normalize(yaw)]


def simulate_sequence(start_pose, actions):
    """Simulate a full action sequence from start_pose. Returns final pose."""
    pose = list(start_pose)
    for a in actions:
        pose = simulate(pose, a)
    return pose


# ---------------------------------------------------------------------------
# Return action planner
# ---------------------------------------------------------------------------

def _turn_actions(delta_yaw):
    """
    Generate the minimum sequence of TURN_LEFT / TURN_RIGHT actions to align
    with delta_yaw (already normalized to (-π, π]).
    Stops when residual <= TURN_TOL.
    """
    acts = []
    remaining = delta_yaw
    for _ in range(12):                     # max 12 turns = 360°
        if abs(remaining) <= TURN_TOL:
            break
        if remaining > 0:
            acts.append(TURN_LEFT)
            remaining -= TURN_STEP
        else:
            acts.append(TURN_RIGHT)
            remaining += TURN_STEP
    return acts


def _forward_actions(distance):
    """
    Greedily fill horizontal distance using the largest available forward step.
    distance should be non-negative (horizontal distance to target).
    """
    acts = []
    d = distance
    while d > 1.5:                          # 1.5m = half of smallest step (3m)
        if d >= 7.5:
            acts.append(FORWARD_9)
            d -= 9.0
        elif d >= 4.5:
            acts.append(FORWARD_6)
            d -= 6.0
        else:
            acts.append(FORWARD_3)
            d -= 3.0
    return acts


def _vertical_actions(dz):
    """Generate UP / DOWN actions to cover vertical displacement dz."""
    acts = []
    remaining = dz
    while abs(remaining) > 1.0:            # 1.0m = half of step (2m)
        if remaining > 0:
            acts.append(UP)
            remaining -= 2.0
        else:
            acts.append(DOWN)
            remaining += 2.0
    return acts


def compute_return_actions(pos_list, yaw_list):
    """
    Given search trajectory pos_list (list of [x,y,z] or [x,y,z,yaw]) and
    yaw_list (radians), compute a return action sequence navigating pos[-1]→pos[0].

    Some entries in pos_list have a 4th yaw value (data format quirk); we take
    only the first 3 elements. Entries corresponding to action=-1/-2 (take-off /
    landing) are included as waypoints but treated purely geometrically.

    Strategy:
      - Reverse the waypoint sequence as navigation sub-goals
      - Initial heading = yaw[-1] + π  (face back toward origin)
      - For each consecutive waypoint pair: turn → move horizontal → adjust altitude
    """
    # Normalise: always use first 3 elements of each pos entry
    clean_pos = [p[:3] for p in pos_list]
    rev_pos = list(reversed(clean_pos))
    current_yaw = _normalize(yaw_list[-1] + math.pi)
    actions = []

    for i in range(len(rev_pos) - 1):
        cx, cy, cz = rev_pos[i]
        tx, ty, tz = rev_pos[i + 1]

        dx, dy, dz = tx - cx, ty - cy, tz - cz
        h_dist = math.sqrt(dx * dx + dy * dy)

        # 1. Turn to face target (horizontal)
        if h_dist > 0.5:
            target_heading = math.atan2(dy, dx)
            delta_yaw = _normalize(target_heading - current_yaw)
            turn_acts = _turn_actions(delta_yaw)
            actions.extend(turn_acts)
            current_yaw = _normalize(current_yaw + sum(
                TURN_STEP if a == TURN_LEFT else -TURN_STEP for a in turn_acts
            ))

        # 2. Move horizontal
        fwd_acts = _forward_actions(h_dist)
        actions.extend(fwd_acts)

        # 3. Adjust altitude
        vert_acts = _vertical_actions(dz)
        actions.extend(vert_acts)

    actions.append(STOP)
    return actions


# ---------------------------------------------------------------------------
# Build paired item
# ---------------------------------------------------------------------------

def _movement_yaw(pos_a, pos_b, fallback):
    """Heading from pos_a to pos_b; fallback if they are nearly coincident."""
    dx, dy = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
    if math.sqrt(dx * dx + dy * dy) > 0.5:
        return _normalize(math.atan2(dy, dx))
    return fallback


def build_return_traj(item, pair_id):
    pos_list = item["pos"]
    yaw_list = item["yaw"]

    ret_actions = compute_return_actions(pos_list, yaw_list)
    ret_pos     = [p[:3] for p in reversed(pos_list)]

    # Compute yaw at each return waypoint from movement direction (pos[i] → pos[i+1]).
    # reversed(yaw_list) would give search-direction yaws which all point the wrong way.
    initial_yaw = _normalize(yaw_list[-1] + math.pi)
    ret_yaw = []
    for i in range(len(ret_pos)):
        if i < len(ret_pos) - 1:
            yaw = _movement_yaw(ret_pos[i], ret_pos[i + 1],
                                ret_yaw[-1] if ret_yaw else initial_yaw)
        else:
            yaw = ret_yaw[-1] if ret_yaw else initial_yaw
        ret_yaw.append(yaw)

    return_traj = {
        "gpt_instruction": "Return to the starting point.",
        "action": ret_actions,
        "pos":    ret_pos,
        "yaw":    ret_yaw,
        "phase":  "return",
    }

    out = dict(item)
    out["pair_id"]     = pair_id
    out["return_traj"] = return_traj
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build search+return trajectory pairs")
    ap.add_argument("--input",  default="configs/eval_test.json",
                    help="Input JSON (eval_test.json or train.json)")
    ap.add_argument("--output", default="configs/eval_sar_test.json",
                    help="Output JSON path")
    ap.add_argument("--filter", default=None,
                    help="Only include items whose image_path starts with this prefix (e.g. env_airsim_16)")
    args = ap.parse_args()

    print(f"Reading {args.input} ...")
    with open(args.input) as f:
        items = json.load(f)

    if args.filter:
        before = len(items)
        items = [item for item in items if item["image_path"].startswith(args.filter)]
        print(f"  Filtered {before} → {len(items)} items (prefix: {args.filter})")

    results = []
    for i, item in enumerate(items):
        paired = build_return_traj(item, pair_id=f"traj_{i:04d}")
        results.append(paired)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    n = len(results)
    avg_search_len = sum(len(r["action"])                   for r in results) / n
    avg_return_len = sum(len(r["return_traj"]["action"])    for r in results) / n
    print(f"Done. {n} pairs written to {args.output}")
    print(f"  avg search actions : {avg_search_len:.1f}")
    print(f"  avg return actions : {avg_return_len:.1f}")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()

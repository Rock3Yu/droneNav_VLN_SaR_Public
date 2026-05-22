#!/usr/bin/env python3
"""
collect_part_b.py — Phase 4 Part B

Let OpenFly-Agent execute real search trajectories, compute GT return actions
from the agent's actual endpoint, build landmark memory from the SEARCH trajectory,
then replay and capture return training samples.

Pipeline per episode:
  Phase A: search (real agent)
  Phase B: del policy → BLIP2 caption search memory →
           build_return_prompt(reverse=True) → del BLIP2
  Phase C: compute GT return trajectory from actual endpoint
  Phase D: return replay → capture 224×224 training images (no policy needed)
  Phase E: build samples; reload policy for next episode

Run from project root:
    conda run -n openfly python train/collect_part_b.py --samples 3
"""

import argparse
import gc
import json
import math
import os
import sys

import cv2
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_return_traj import compute_return_actions

from eval import AirsimBridge, calculate_distance, get_action, getPoseAfterMakeAction
from eval_sar import load_blip2, load_policy
from landmark_memory import LandmarkMemory
from return_signal import ReturnSignal


def parse_args():
    p = argparse.ArgumentParser(description="Phase 4 Part B: collect real-agent return training data")
    p.add_argument("--config",         default="configs/train_sar_airsim16.json")
    p.add_argument("--out_dir",        default="train/collect_out/part_b")
    p.add_argument("--samples",        type=int, default=500)
    p.add_argument("--max_steps",      type=int, default=100)
    p.add_argument("--return_reserve", type=int, default=30)
    p.add_argument("--sample_every_m", type=float, default=10.0)
    return p.parse_args()


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _normalize(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _movement_yaw(pos_a, pos_b, fallback):
    dx, dy = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
    if math.sqrt(dx * dx + dy * dy) > 0.5:
        return _normalize(math.atan2(dy, dx))
    return fallback


def build_return_trajectory(actual_pos: list, actual_yaw: list):
    """Compute return actions + waypoint positions + yaws from actual search trajectory."""
    ret_actions = compute_return_actions(actual_pos, actual_yaw)
    ret_pos = list(reversed(actual_pos))

    initial_yaw = _normalize(actual_yaw[-1] + math.pi)
    ret_yaw = []
    for i in range(len(ret_pos)):
        if i < len(ret_pos) - 1:
            yaw = _movement_yaw(ret_pos[i], ret_pos[i + 1],
                                ret_yaw[-1] if ret_yaw else initial_yaw)
        else:
            yaw = ret_yaw[-1] if ret_yaw else initial_yaw
        ret_yaw.append(yaw)

    return ret_actions, ret_pos, ret_yaw


# ── History helper ────────────────────────────────────────────────────────────

ACTION_NAMES = {
    0: "stop", 1: "forward_3", 2: "turn_left", 3: "turn_right",
    4: "up", 5: "down", 6: "strafe_left", 7: "strafe_right",
    8: "forward_6", 9: "forward_9",
}


def _history(action_list: list) -> str:
    if not action_list:
        return ""
    names = [ACTION_NAMES.get(a, str(a)) for a in action_list]
    result = []
    i = 0
    while i < len(names):
        count = 1
        while i + count < len(names) and names[i + count] == names[i]:
            count += 1
        result.append(f"{names[i]}×{count}" if count > 1 else names[i])
        i += count
    return " then ".join(result)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    samples_path = os.path.join(args.out_dir, "samples.json")

    with open(args.config) as f:
        episodes = json.load(f)
    if args.samples:
        episodes = episodes[:args.samples]
    print(f"Loaded {len(episodes)} episodes from {args.config}")

    memory = LandmarkMemory(blip2_model=None, blip2_processor=None,
                            sample_every_m=args.sample_every_m)
    signal = ReturnSignal(max_steps=args.max_steps, return_reserve=args.return_reserve)

    print("Loading OpenFly-Agent...")
    policy, processor = load_policy()

    env_bridge = AirsimBridge("env_airsim_16", skip_launch=True)

    all_samples: list = []

    for item in tqdm(episodes, desc="episodes"):
        pair_id = item.get("pair_id", f"ep{len(all_samples)}")
        start_pos = item["pos"][0]
        start_yaw = item["yaw"][0]
        pitch = -45.0 if "high" in item["image_path"] else 0.0
        search_instruction = item["gpt_instruction"]

        # ── Phase A: search (real agent) ──────────────────────────────────────
        new_pose = [start_pos[0], start_pos[1], start_pos[2], start_yaw]
        env_bridge.set_camera_pose(start_pos[0], start_pos[1], start_pos[2],
                                   pitch, math.degrees(start_yaw), 0)
        image_list, acts, traj = [], [], []
        actual_pos, actual_yaw = [new_pose[:3]], [new_pose[3]]
        trigger = None
        last_search_image = None
        memory.reset()

        for step in range(args.max_steps - args.return_reserve):
            try:
                image = env_bridge.get_camera_data()
            except Exception as e:
                print(f"  [search] camera error step={step}: {e}")
                break
            last_search_image = image
            image_list.append(image)

            action = get_action(policy, processor, image_list, search_instruction,
                                acts, if_his=True, his_step=2)
            trigger = signal.check(step, action)

            image_left = image_right = None
            if memory.will_observe(new_pose[:3], step, action):
                yaw_deg = math.degrees(new_pose[3])
                env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                           pitch, yaw_deg + 90, 0)
                image_left = env_bridge.get_camera_data()
                env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                           pitch, yaw_deg - 90, 0)
                image_right = env_bridge.get_camera_data()

            memory.observe(image, new_pose[:3], step, action,
                           image_left=image_left, image_right=image_right)

            acts.append(action)
            traj.append({"x": new_pose[0], "y": new_pose[1], "z": new_pose[2],
                         "yaw": new_pose[3]})
            if trigger:
                break
            new_pose = getPoseAfterMakeAction(new_pose, action)
            actual_pos.append(new_pose[:3])
            actual_yaw.append(new_pose[3])
            env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                       pitch, math.degrees(new_pose[3]), 0)

        if last_search_image is None:
            print(f"  {pair_id}: no images captured, skip")
            continue

        env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                   pitch, math.degrees(new_pose[3]), 0)
        end_image = env_bridge.get_camera_data()
        env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                   pitch, math.degrees(new_pose[3]) + 90, 0)
        end_left = env_bridge.get_camera_data()
        env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                   pitch, math.degrees(new_pose[3]) - 90, 0)
        end_right = env_bridge.get_camera_data()
        memory.finalize(end_image, new_pose[:3], len(acts),
                        image_left=end_left, image_right=end_right)

        reason = trigger.reason if trigger else "timeout"
        print(f"  {pair_id}: search steps={len(acts)} trigger={reason} "
              f"NE={calculate_distance(item['pos'][-1], new_pose[:3]):.1f}m")

        # ── Phase B: compute return trajectory, caption search memory ─────────
        if len(actual_pos) < 2:
            print(f"  {pair_id}: trajectory too short, skip")
            continue

        ret_actions, ret_pos, ret_yaw = build_return_trajectory(actual_pos, actual_yaw)

        del policy, processor
        gc.collect()
        torch.cuda.empty_cache()

        blip2_model, blip2_proc = load_blip2()
        memory.caption_all(blip2_model=blip2_model, blip2_processor=blip2_proc)
        memory.build_return_prompt(reverse=True)

        del blip2_model, blip2_proc
        gc.collect()
        torch.cuda.empty_cache()

        policy, processor = load_policy()

        full_history = _history(ret_actions)

        # ── Phase C: replay return trajectory → capture training images ────────
        current_pose = [ret_pos[0][0], ret_pos[0][1], ret_pos[0][2], ret_yaw[0]]
        return_steps = []
        for act in ret_actions:
            env_bridge.set_camera_pose(current_pose[0], current_pose[1], current_pose[2],
                                       pitch, math.degrees(current_pose[3]), 0)
            image = cv2.resize(env_bridge.get_camera_data(), (224, 224))
            return_steps.append((image, act))
            if act != 0:
                current_pose = getPoseAfterMakeAction(current_pose, act)

        # ── Phase D: build training samples ───────────────────────────────────
        base_prompt = memory.get_fixed_return_prompt()
        prompt = (base_prompt + ". Search-ordered history: " + full_history) if full_history else base_prompt

        first_img_file = None
        episode_samples = []

        for i, (image, act) in enumerate(return_steps):
            img_file = f"{pair_id}_r{i:02d}.png"
            cv2.imwrite(os.path.join(img_dir, img_file), image)

            if i == 0:
                first_img_file = img_file

            prev_file = f"{pair_id}_r{max(0, i - 1):02d}.png"

            episode_samples.append({
                "pair_id":     pair_id,
                "step":        i,
                "image":       os.path.join("images", img_file),
                "image_prev":  os.path.join("images", prev_file),
                "image_first": os.path.join("images", first_img_file),
                "prompt":      prompt,
                "action":      act,
                "history":     full_history,
                "is_first":    (i == 0),
                "is_last":     (i == len(return_steps) - 1),
            })

        all_samples.extend(episode_samples)
        print(f"  {pair_id}: {len(episode_samples)} return steps, "
              f"{len(memory.buffer)} landmarks")

    with open(samples_path, "w") as f:
        json.dump(all_samples, f, indent=2)

    print(f"\nDone. {len(all_samples)} samples → {samples_path}")


if __name__ == "__main__":
    main()

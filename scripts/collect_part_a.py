#!/usr/bin/env python3
"""
collect_part_a.py — Phase 4 Part A

Replay ground-truth search trajectories to build landmark memory, then replay
ground-truth return trajectories to capture return training images/actions.

Pipeline per episode:
  1. Replay search trajectory → build landmark memory (triview at key points)
  2. BLIP2 caption + build_return_prompt(reverse=True)
  3. Replay return trajectory → capture 224x224 training images
  4. Write samples.json

No policy inference needed: BLIP2 stays loaded throughout.

Run from project root:
    python scripts/collect_part_a.py \
    --shuffle --seed 42 --samples 1000

Use nohup to run in background:
    nohup python scripts/collect_part_a.py \
    --shuffle --seed 42 --samples 1000 > collect_part_a.log 2>&1 &
"""

import argparse
import json
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from eval import AirsimBridge, getPoseAfterMakeAction
from eval_sar import load_blip2
from landmark_memory import LandmarkMemory


def parse_args():
    p = argparse.ArgumentParser(description="Phase 4 Part A: collect return training data")
    p.add_argument("--config",         default="configs/train_sar_airsim16.json")
    p.add_argument("--out_dir",        default="train/collect_out/part_a")
    p.add_argument("--samples",        type=int, default=None)
    p.add_argument("--no_resume",      action="store_true",
                   help="Ignore existing samples.json and start fresh")
    p.add_argument("--sample_every_m", type=float, default=10.0)
    p.add_argument("--shuffle",        action="store_true",
                   help="Randomly sample episodes instead of taking first N")
    p.add_argument("--seed",           type=int, default=42)
    return p.parse_args()


def _atomic_save(path: str, data: list):
    """Write JSON atomically: temp file → rename, so a crash can't corrupt the file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    args = parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    samples_path = os.path.join(args.out_dir, "samples.json")

    all_samples: list = []
    done_pairs: set = set()
    if not args.no_resume and os.path.exists(samples_path):
        with open(samples_path) as f:
            all_samples = json.load(f)
        done_pairs = {s["pair_id"] for s in all_samples}
        print(f"Resuming: {len(done_pairs)} pairs already done")

    with open(args.config) as f:
        episodes = json.load(f)
    if args.shuffle:
        import random
        random.seed(args.seed)
        random.shuffle(episodes)
    if args.samples:
        episodes = episodes[:args.samples]
    print(f"Loaded {len(episodes)} episodes from {args.config}")

    print("Loading BLIP2 (stays loaded — no policy needed for Part A)...")
    blip2_model, blip2_proc = load_blip2()

    env_bridge = AirsimBridge("env_airsim_16", skip_launch=True)
    memory = LandmarkMemory(blip2_model=None, blip2_processor=None,
                            sample_every_m=args.sample_every_m)

    n_new = 0

    for item in episodes:
        pair_id = item.get("pair_id", f"ep{len(all_samples)}")
        if pair_id in done_pairs:
            continue

        return_traj = item["return_traj"]
        ret_pos  = return_traj["pos"]
        ret_yaw  = return_traj["yaw"]
        ret_acts = return_traj["action"]
        pitch = -45.0 if "high" in item["image_path"] else 0.0

        # ── Step 1: replay search trajectory → build landmark memory ──────────
        memory.reset()
        search_pos = [p[:3] for p in item["pos"]]
        search_yaw = item["yaw"]
        search_acts = item["action"]

        for step, (pos, yaw) in enumerate(zip(search_pos, search_yaw)):
            act = search_acts[step] if step < len(search_acts) else 0
            yaw_deg = math.degrees(yaw)
            env_bridge.set_camera_pose(pos[0], pos[1], pos[2], pitch, yaw_deg, 0)
            image = env_bridge.get_camera_data()

            image_left = image_right = None
            if memory.will_observe(pos, step, act):
                env_bridge.set_camera_pose(pos[0], pos[1], pos[2], pitch, yaw_deg + 90, 0)
                image_left = env_bridge.get_camera_data()
                env_bridge.set_camera_pose(pos[0], pos[1], pos[2], pitch, yaw_deg - 90, 0)
                image_right = env_bridge.get_camera_data()

            memory.observe(image, pos, step, act,
                           image_left=image_left, image_right=image_right)

        end_pos = search_pos[-1]
        end_yaw_deg = math.degrees(search_yaw[-1])
        env_bridge.set_camera_pose(end_pos[0], end_pos[1], end_pos[2], pitch, end_yaw_deg, 0)
        end_image = env_bridge.get_camera_data()
        env_bridge.set_camera_pose(end_pos[0], end_pos[1], end_pos[2], pitch, end_yaw_deg + 90, 0)
        end_left = env_bridge.get_camera_data()
        env_bridge.set_camera_pose(end_pos[0], end_pos[1], end_pos[2], pitch, end_yaw_deg - 90, 0)
        end_right = env_bridge.get_camera_data()
        memory.finalize(end_image, end_pos, len(search_acts),
                        image_left=end_left, image_right=end_right)

        # ── Step 2: BLIP2 caption + build return prompt ───────────────────────
        memory.caption_all(blip2_model=blip2_model, blip2_processor=blip2_proc)
        memory.build_return_prompt(reverse=True)
        full_history = _history(ret_acts)

        # ── Step 3: full return replay → capture training images ──────────────
        current_pose = [ret_pos[0][0], ret_pos[0][1], ret_pos[0][2], ret_yaw[0]]
        return_steps = []
        for act in ret_acts:
            env_bridge.set_camera_pose(current_pose[0], current_pose[1], current_pose[2],
                                       pitch, math.degrees(current_pose[3]), 0)
            image = cv2.resize(env_bridge.get_camera_data(), (224, 224))
            return_steps.append((image, act))
            if act != 0:
                current_pose = getPoseAfterMakeAction(current_pose, act)

        # ── Step 4: build training samples ────────────────────────────────────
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
        done_pairs.add(pair_id)
        n_new += len(episode_samples)
        _atomic_save(samples_path, all_samples)
        print(f"  {pair_id}: {len(episode_samples)} steps, {len(memory.buffer)} landmarks "
              f"[total={len(all_samples)}]")

    print(f"\nDone. {n_new} new samples → {samples_path}")
    print(f"Total: {len(all_samples)} samples")


def _history(action_list: list) -> str:
    ACTION_NAMES = {
        0: "stop", 1: "forward_3", 2: "turn_left", 3: "turn_right",
        4: "up", 5: "down", 6: "strafe_left", 7: "strafe_right",
        8: "forward_6", 9: "forward_9",
    }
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


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()

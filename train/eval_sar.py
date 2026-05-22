import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# eval.py lives in the same directory; importing it triggers OpenFlyConfig registration
from eval import (
    AirsimBridge,
    calculate_distance,
    convert_to_action_id,
    get_images,
    getPoseAfterMakeAction,
    kill_env_process,
)
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    Blip2ForConditionalGeneration,
    Blip2Processor,
)

from landmark_memory import LandmarkMemory
from return_signal import ReturnSignal

MODEL_PATH = "train/weights/openfly-agent-7b"
BLIP2_PATH = "Salesforce/blip2-opt-2.7b"
FIXED_RETURN_PROMPT = "Return to the starting point."
LANDMARK_IMAGE_KEYS = {"image", "image_left", "image_right"}
NON_STOP_ACTIONS = np.arange(1, 10)


# ── Model loading ────────────────────────────────────────────────────────────

def _load_return_action_stats(adapter_path):
    stats_path = os.path.join(adapter_path, "return_action_stats.json")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Missing {stats_path}; return LoRA eval needs return action stats."
        )
    with open(stats_path) as f:
        return json.load(f)


def _set_policy_norm_stats(policy, norm_stats):
    candidates = [policy]
    for attr in ("base_model", "model"):
        obj = getattr(policy, attr, None)
        if obj is not None:
            candidates.append(obj)
            nested = getattr(obj, "model", None)
            if nested is not None:
                candidates.append(nested)

    seen = set()
    for obj in candidates:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if hasattr(obj, "norm_stats"):
            obj.norm_stats = norm_stats
        config = getattr(obj, "config", None)
        if config is not None and hasattr(config, "norm_stats"):
            config.norm_stats = norm_stats


def load_policy(model_path=MODEL_PATH, return_lora_path=None):
    processor = AutoProcessor.from_pretrained(model_path)
    policy = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        load_in_8bit=True,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cuda:0",
    )
    if return_lora_path:
        from peft import PeftModel

        policy = PeftModel.from_pretrained(policy, return_lora_path, is_trainable=False)
        return_stats = _load_return_action_stats(return_lora_path)
        _set_policy_norm_stats(policy, return_stats)
        print(f"Loaded return LoRA adapter: {return_lora_path}")
    return policy, processor


def _predict_policy_action(policy, **kwargs):
    if hasattr(policy, "predict_action"):
        return policy.predict_action(**kwargs)

    base_model = getattr(policy, "base_model", None)
    if base_model is not None:
        if hasattr(base_model, "predict_action"):
            return base_model.predict_action(**kwargs)
        wrapped = getattr(base_model, "model", None)
        if wrapped is not None and hasattr(wrapped, "predict_action"):
            return wrapped.predict_action(**kwargs)

    raise AttributeError("Policy does not expose predict_action().")


def get_action_sar(policy, processor, image_list, text, if_his=False,
                   his_step=0, unnorm_key="vlnv1"):
    image_list = get_images(image_list, if_his, his_step)

    if isinstance(image_list, np.ndarray):
        img = Image.fromarray(image_list)
        images = [img, img, img]
    else:
        images = [Image.fromarray(img) for img in image_list]

    inputs = processor(text, images).to("cuda:0", dtype=torch.bfloat16)
    action = _predict_policy_action(
        policy,
        **inputs,
        unnorm_key=unnorm_key,
        do_sample=False,
    )
    print("raw action:", action)
    action = action.round().astype(int)
    action_id = convert_to_action_id(action)
    print("Action:", action_id)
    return action_id


def load_blip2():
    proc  = Blip2Processor.from_pretrained(BLIP2_PATH)
    model = Blip2ForConditionalGeneration.from_pretrained(
        BLIP2_PATH, torch_dtype=torch.float16
    ).to("cuda")
    return model, proc


def sample_random_action(rng, stop_prob):
    if rng.random() < stop_prob:
        return 0
    return int(rng.choice(NON_STOP_ACTIONS))


# ── Search phase ─────────────────────────────────────────────────────────────

def run_search(policy, processor, item, memory, signal, env_bridge, args, rng=None):
    """
    Returns (search_result_dict, current_pose_list, last_image_ndarray).
    search_result_dict keys: trigger, steps, NE, SR, actions, trajectory.
    """
    pos_list = item["pos"]
    start_pos = pos_list[0]
    start_yaw = item["yaw"][0]
    search_goal = pos_list[-1]
    search_instruction = item["gpt_instruction"]
    pitch = -45.0 if "high" in item["image_path"] else 0.0

    new_pose = [start_pos[0], start_pos[1], start_pos[2], start_yaw]
    env_bridge.set_camera_pose(
        start_pos[0], start_pos[1], start_pos[2],
        pitch, np.rad2deg(start_yaw), 0,
    )
    memory.reset()
    image_list, acts, traj = [], [], []
    trigger = None
    last_image = last_image_left = last_image_right = None

    for step in range(args.max_steps - args.return_reserve):
        if args.policy == "random":
            image = None
            if args.random_search_mode == "gt":
                if step >= len(item["action"]):
                    break
                action = int(item["action"][step])
            else:
                action = sample_random_action(rng, args.random_stop_prob)
        else:
            try:
                image = env_bridge.get_camera_data()
            except Exception as e:
                print(f"  [search] camera error step={step}: {e}")
                break
            last_image = image
            image_list.append(image)

            action = get_action_sar(
                policy, processor, image_list, search_instruction,
                if_his=True, his_step=2, unnorm_key=args.search_unnorm_key,
            )

        image_left = image_right = None
        if args.policy != "random" and not args.no_landmark and memory.will_observe(new_pose[:3], step, action):
            yaw_deg = np.rad2deg(new_pose[3])
            env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                       pitch, yaw_deg + 90, 0)
            image_left = env_bridge.get_camera_data()
            env_bridge.set_camera_pose(new_pose[0], new_pose[1], new_pose[2],
                                       pitch, yaw_deg - 90, 0)
            image_right = env_bridge.get_camera_data()
            last_image_left = image_left
            last_image_right = image_right

        if args.policy != "random":
            memory.observe(image, new_pose[:3], step, action,
                           image_left=image_left, image_right=image_right)
        trigger = signal.check(step, action)
        acts.append(action)
        traj.append({"x": new_pose[0], "y": new_pose[1], "z": new_pose[2],
                     "yaw": new_pose[3], "action": action})
        if trigger:
            break
        new_pose = getPoseAfterMakeAction(new_pose, action)
        env_bridge.set_camera_pose(
            new_pose[0], new_pose[1], new_pose[2],
            pitch, np.rad2deg(new_pose[3]), 0,
        )

    ne = calculate_distance(search_goal, new_pose[:3])
    sr = 1 if ne < 20 else 0
    reason = trigger.reason if trigger else "timeout"
    print(f"  [search] steps={len(acts)} trigger={reason} NE={ne:.1f}m SR={sr}")

    if args.policy != "random":
        memory.finalize(last_image, new_pose[:3], len(acts),
                        image_left=last_image_left, image_right=last_image_right)

    result = {
        "trigger": reason,
        "steps": len(acts),
        "NE": round(ne, 2),
        "SR": sr,
        "actions": acts,
        "trajectory": traj,
    }
    return result, new_pose


# ── Return phase ─────────────────────────────────────────────────────────────

def run_return(policy, processor, item, memory, env_bridge, args, current_pose, rng=None):
    """
    Returns return_result_dict.
    Keys: prompt_mode, steps, NE, SR, actions, trajectory, landmark_buffer.
    """
    start_pos = item["pos"][0]
    pitch = -45.0 if "high" in item["image_path"] else 0.0

    new_pose = list(current_pose)
    image_list, acts, traj = [], [], []

    for ret_step in range(args.return_reserve):
        if args.policy == "random":
            action = sample_random_action(rng, args.random_stop_prob)
        else:
            try:
                image = env_bridge.get_camera_data()
            except Exception as e:
                print(f"  [return] camera error step={ret_step}: {e}")
                break
            image_list.append(image)

            if args.no_landmark:
                prompt = FIXED_RETURN_PROMPT
            else:
                prompt = memory.get_fixed_return_prompt()

            return_unnorm_key = (
                args.return_unnorm_key if args.return_lora_path else args.search_unnorm_key
            )
            action = get_action_sar(
                policy, processor, image_list, prompt,
                if_his=True, his_step=2, unnorm_key=return_unnorm_key,
            )
        acts.append(action)
        traj.append({"x": new_pose[0], "y": new_pose[1], "z": new_pose[2],
                     "yaw": new_pose[3], "action": action})
        if action == 0:
            break
        new_pose = getPoseAfterMakeAction(new_pose, action)
        env_bridge.set_camera_pose(
            new_pose[0], new_pose[1], new_pose[2],
            pitch, np.rad2deg(new_pose[3]), 0,
        )

    ne = calculate_distance(start_pos, new_pose[:3])
    sr = 1 if ne < 20 else 0
    mode = "random" if args.policy == "random" else ("fixed" if args.no_landmark else "landmark")
    print(f"  [return] steps={len(acts)} prompt={mode} NE={ne:.1f}m SR={sr}")

    return {
        "prompt_mode": mode,
        "steps": len(acts),
        "NE": round(ne, 2),
        "SR": sr,
        "actions": acts,
        "trajectory": traj,
        "landmark_buffer": [
            {k: v for k, v in e.items() if k not in LANDMARK_IMAGE_KEYS}
            for e in memory.buffer
        ],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Two-phase SAR evaluation")
    p.add_argument("--config",         default="configs/eval_sar_test.json")
    p.add_argument("--out_dir",        default="train/eval_sar_out")
    p.add_argument("--model_path",     default=MODEL_PATH)
    p.add_argument("--return_lora_path", default=None,
                   help="Optional PEFT adapter path for return-phase policy")
    p.add_argument("--search_unnorm_key", default="vlnv1",
                   help="Action stats key for base search policy")
    p.add_argument("--return_unnorm_key", default="vln_return",
                   help="Action stats key for return LoRA policy")
    p.add_argument("--samples",        type=int, default=None,
                   help="Limit to first N episodes (debug)")
    p.add_argument("--no_landmark",    action="store_true",
                   help="Baseline: use fixed return prompt, skip BLIP2")
    p.add_argument("--max_steps",      type=int, default=100)
    p.add_argument("--return_reserve", type=int, default=30,
                   help="Steps reserved for return phase")
    p.add_argument("--sample_every_m", type=float, default=10.0,
                   help="LandmarkMemory distance trigger (meters)")
    p.add_argument("--resume_json",    default=None,
                   help="Resume an interrupted eval JSON; completed pair_id entries are skipped and the same file is updated.")
    p.add_argument("--policy",         choices=("agent", "random"), default="agent",
                   help="Policy backend. 'random' samples uniform non-stop actions with a configurable stop probability.")
    p.add_argument("--random_stop_prob", type=float, default=0.05,
                   help="Per-step stop probability for --policy random; otherwise sample uniformly from actions 1..9.")
    p.add_argument("--random_seed",    type=int, default=42,
                   help="Base random seed for --policy random. Episode ep_idx uses random_seed + ep_idx.")
    p.add_argument("--random_search_mode", choices=("gt", "random"), default="gt",
                   help="Search behavior for --policy random. Default replays GT search actions and randomizes only return.")
    return p.parse_args()


def save_eval_summary(out_path, args, mode_tag, results, t_start, elapsed_offset=0.0):
    elapsed = elapsed_offset + time.time() - t_start
    n = len(results)
    search_sr = sum(r["search"]["SR"] for r in results) / n if n else 0.0
    return_sr = sum(r["return"]["SR"] for r in results) / n if n else 0.0
    return_ne = sum(r["return"]["NE"] for r in results) / n if n else 0.0
    summary = {
        "config":        args.config,
        "mode":          mode_tag,
        "model_path":    args.model_path,
        "return_lora_path": args.return_lora_path,
        "policy":        args.policy,
        "random_stop_prob": args.random_stop_prob if args.policy == "random" else None,
        "random_seed":   args.random_seed if args.policy == "random" else None,
        "random_search_mode": args.random_search_mode if args.policy == "random" else None,
        "search_unnorm_key": args.search_unnorm_key,
        "return_unnorm_key": args.return_unnorm_key if args.return_lora_path else args.search_unnorm_key,
        "n_episodes":    n,
        "elapsed_sec":   round(elapsed, 1),
        "search_SR":     round(search_sr, 4),
        "return_SR":     round(return_sr, 4),
        "return_NE":     round(return_ne, 2),
        "per_episode":   results,
    }
    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_path, out_path)
    return summary


def main():
    args = parse_args()
    if args.policy == "random" and args.return_lora_path:
        raise ValueError("--return_lora_path is only valid with --policy agent.")
    if not 0.0 <= args.random_stop_prob <= 1.0:
        raise ValueError("--random_stop_prob must be in [0, 1].")

    with open(args.config) as f:
        episodes = json.load(f)
    if args.samples:
        episodes = episodes[:args.samples]
    print(f"Loaded {len(episodes)} episodes from {args.config}")
    if args.policy == "random":
        print(
            "Mode: uniform random return policy "
            f"(search={args.random_search_mode}, stop_prob={args.random_stop_prob})"
        )
    else:
        print(f"Mode: {'baseline (fixed prompt)' if args.no_landmark else 'VLLM landmark prompt'}")
    if args.return_lora_path:
        print(f"Return LoRA: {args.return_lora_path}")

    memory = LandmarkMemory(blip2_model=None, blip2_processor=None,
                            sample_every_m=args.sample_every_m)
    signal = ReturnSignal(max_steps=args.max_steps, return_reserve=args.return_reserve)

    policy = processor = None
    if args.policy == "agent":
        print("Loading OpenFly-Agent...")
        policy, processor = load_policy(args.model_path)
    else:
        print("Using uniform random policy; skipping OpenFly-Agent/BLIP2 loading.")

    env_bridge = AirsimBridge("env_airsim_16", skip_launch=True)

    if args.policy == "random":
        mode_tag = "random_uniform"
    else:
        mode_tag = "baseline" if args.no_landmark else "vllm"
        if args.return_lora_path:
            mode_tag += "_lora"

    results = []
    elapsed_offset = 0.0
    if args.resume_json:
        out_path = args.resume_json
        with open(out_path) as f:
            prev_summary = json.load(f)
        results = prev_summary.get("per_episode", [])
        elapsed_offset = float(prev_summary.get("elapsed_sec", 0.0))
        print(f"Resuming {out_path}: {len(results)} completed episodes")
    else:
        os.makedirs(args.out_dir, exist_ok=True)
        from datetime import datetime
        tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(args.out_dir, f"sar_{mode_tag}_{tag}.json")

    completed_pair_ids = {r.get("pair_id") for r in results}
    t_start = time.time()

    for ep_idx, item in enumerate(tqdm(episodes, desc="episodes")):
        pair_id = item.get("pair_id", f"ep{len(results)}")
        if pair_id in completed_pair_ids:
            print(f"\n── {pair_id} ──")
            print("  [resume] skipping completed episode")
            continue
        print(f"\n── {pair_id} ──")
        rng = np.random.default_rng(args.random_seed + ep_idx)

        # Phase A: search (finalize() is called inside run_search)
        search_result, current_pose = run_search(
            policy, processor, item, memory, signal, env_bridge, args, rng=rng)

        # Phase B: deferred caption
        if args.policy == "agent" and not args.no_landmark:
            del policy, processor
            torch.cuda.empty_cache()

            print("  [caption] loading BLIP2...")
            blip2_model, blip2_proc = load_blip2()
            memory.caption_all(blip2_model=blip2_model, blip2_processor=blip2_proc)
            memory.build_return_prompt()
            del blip2_model, blip2_proc
            gc.collect()
            torch.cuda.empty_cache()

            print("  [caption] reloading OpenFly-Agent for return...")
            policy, processor = load_policy(args.model_path, args.return_lora_path)
        elif args.policy == "agent" and args.return_lora_path:
            del policy, processor
            gc.collect()
            torch.cuda.empty_cache()
            print("  [return] loading OpenFly-Agent with return LoRA...")
            policy, processor = load_policy(args.model_path, args.return_lora_path)

        # Phase C: return
        return_result = run_return(
            policy, processor, item, memory, env_bridge, args, current_pose, rng=rng)

        results.append({
            "pair_id": pair_id,
            "search": search_result,
            "return": return_result,
        })
        save_eval_summary(out_path, args, mode_tag, results, t_start, elapsed_offset)
        print(f"  [save] updated results → {out_path}")

        if args.policy == "agent" and args.return_lora_path and ep_idx < len(episodes) - 1:
            del policy, processor
            gc.collect()
            torch.cuda.empty_cache()
            print("  [search] reloading base OpenFly-Agent for next episode...")
            policy, processor = load_policy(args.model_path)

    elapsed = elapsed_offset + time.time() - t_start
    n = len(results)
    search_sr = sum(r["search"]["SR"] for r in results) / n
    return_sr = sum(r["return"]["SR"]  for r in results) / n
    return_ne = sum(r["return"]["NE"]  for r in results) / n
    print(f"\n{'='*50}")
    print(f"Episodes: {n}  Elapsed: {elapsed/60:.1f}min")
    print(f"Search SR={search_sr:.1%}")
    print(f"Return SR={return_sr:.1%}  Return NE={return_ne:.1f}m")

    save_eval_summary(out_path, args, mode_tag, results, t_start, elapsed_offset)
    print(f"Results → {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
replay.py — Replay a trajectory in AirSim and record an MP4 video.

Model prediction mode:
    python train/replay.py --result train/eval_out/env_airsim_16_<ts>.json
    python train/replay.py --result train/eval_out/env_airsim_16_<ts>.json --sample 1

Reference trajectory mode (ground-truth from eval_test.json):
    python train/replay.py --ref --sample 2
    python train/replay.py --ref --sample 2 --phase return --eval_test configs/eval_sar_test.json

SAR full round-trip (search → title card → return):
    python train/replay.py --ref --sample 2 --phase both --eval_test configs/eval_sar_test.json
"""

import argparse
import json
import math
import os
import time
from datetime import datetime

import airsim
import cv2
import numpy as np
from tqdm import tqdm

try:
    from scipy.interpolate import CubicSpline
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTION_LABELS = {
    0: "stop",
    1: "forward 3m",
    2: "turn left 30°",
    3: "turn right 30°",
    4: "up 2m",
    5: "down 2m",
    6: "strafe left 5m",
    7: "strafe right 5m",
    8: "forward 6m",
    9: "forward 9m",
}


# ---------------------------------------------------------------------------
# Trajectory math  (mirrors eval.py:getPoseAfterMakeAction exactly)
# ---------------------------------------------------------------------------

def _apply_action(pose, action):
    x, y, z, yaw = pose
    s = 3.0
    if action == 1:
        x += s * math.cos(yaw);  y += s * math.sin(yaw)
    elif action == 2:
        yaw += math.radians(30)
    elif action == 3:
        yaw -= math.radians(30)
    elif action == 4:
        z += s
    elif action == 5:
        z -= s
    elif action == 6:
        x -= s * math.sin(yaw);  y += s * math.cos(yaw)
    elif action == 7:
        x += s * math.sin(yaw);  y -= s * math.cos(yaw)
    elif action == 8:
        x += s * math.cos(yaw) * 2;  y += s * math.sin(yaw) * 2
    elif action == 9:
        x += s * math.cos(yaw) * 3;  y += s * math.sin(yaw) * 3
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return [x, y, z, yaw]


def _build_waypoints(start_x, start_y, start_z, start_yaw, actions):
    """Reconstruct waypoints from start pose + action sequence (dead reckoning)."""
    pose = [start_x, start_y, start_z, start_yaw]
    wps = [{"x": pose[0], "y": pose[1], "z": pose[2], "yaw": pose[3]}]
    for action in actions:
        pose = _apply_action(pose, action)
        wps.append({"x": pose[0], "y": pose[1], "z": pose[2], "yaw": pose[3], "action": action})
    return wps


def _lerp_yaw(y0, y1, t):
    """Shortest-arc yaw interpolation, handles ±π wrap."""
    diff = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
    return y0 + t * diff


def interpolate_waypoints(waypoints, fps, step_sec, use_spline=False):
    """
    Generate per-frame pose list by interpolating between waypoints.

    Each consecutive waypoint pair produces n = int(fps * step_sec) frames.
    Returns list of dicts: {x, y, z, yaw, action, step_idx}.
    """
    n = max(1, int(fps * step_sec))

    if use_spline and _SCIPY_OK and len(waypoints) >= 4:
        ts = np.arange(len(waypoints), dtype=float)
        cs_x = CubicSpline(ts, [w["x"] for w in waypoints])
        cs_y = CubicSpline(ts, [w["y"] for w in waypoints])
        cs_z = CubicSpline(ts, [w["z"] for w in waypoints])

        frames = []
        for i in range(len(waypoints) - 1):
            action = waypoints[i + 1].get("action", 0)
            for j in range(n):
                t = i + j / n
                frames.append({
                    "x": float(cs_x(t)), "y": float(cs_y(t)), "z": float(cs_z(t)),
                    "yaw": _lerp_yaw(waypoints[i]["yaw"], waypoints[i + 1]["yaw"], j / n),
                    "action": action, "step_idx": i,
                })
    else:
        frames = []
        for i in range(len(waypoints) - 1):
            p0, p1 = waypoints[i], waypoints[i + 1]
            action = p1.get("action", 0)
            for j in range(n):
                t = j / n
                frames.append({
                    "x": p0["x"] + t * (p1["x"] - p0["x"]),
                    "y": p0["y"] + t * (p1["y"] - p0["y"]),
                    "z": p0["z"] + t * (p1["z"] - p0["z"]),
                    "yaw": _lerp_yaw(p0["yaw"], p1["yaw"], t),
                    "action": action, "step_idx": i,
                })

    # Hold final pose for one extra frame
    last = waypoints[-1]
    frames.append({
        "x": last["x"], "y": last["y"], "z": last["z"], "yaw": last["yaw"],
        "action": last.get("action", 0), "step_idx": len(waypoints) - 1,
    })
    return frames


# ---------------------------------------------------------------------------
# AirSim helpers  (inlined to avoid AirsimBridge subprocess/thread deps)
# ---------------------------------------------------------------------------

def connect_airsim():
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    return client


def set_pose(client, x, y, z, pitch_deg, yaw_rad, settle_sec=0.0):
    """
    Teleport drone to given pose.
    settle_sec: seconds to wait after teleport for the renderer to catch up.
    Note: eval.py uses moveByVelocityBodyFrameAsync before simSetVehiclePose to
    suppress physics drift during navigation; for replay we skip that call since
    it races with simSetVehiclePose and causes a visible camera jitter.
    """
    yaw_deg = math.degrees(yaw_rad)
    pose = airsim.Pose(
        airsim.Vector3r(x, -y, -z),
        airsim.to_quaternion(math.radians(pitch_deg), 0, math.radians(-yaw_deg)),
    )
    client.simSetVehiclePose(pose, True)
    if settle_sec > 0:
        time.sleep(settle_sec)


def get_frame(client):
    """Capture front_custom camera image. Returns BGR numpy array (H×W×3)."""
    responses = client.simGetImages([
        airsim.ImageRequest("front_custom", airsim.ImageType.Scene, False, False)
    ])
    resp = responses[0]
    img = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
    return img.reshape(resp.height, resp.width, 3)


# ---------------------------------------------------------------------------
# Video overlay
# ---------------------------------------------------------------------------

def make_title_card(fw, fh, fps, text="arrived and return", duration_sec=1.0):
    """Generate black frames with centered white text."""
    n = max(1, int(fps * duration_sec))
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x = (fw - tw) // 2
    y = (fh + th) // 2
    frames = []
    for _ in range(n):
        f = np.zeros((fh, fw, 3), dtype=np.uint8)
        cv2.putText(f, text, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        frames.append(f)
    return frames


def draw_overlay(frame, instruction, step_idx, n_steps, action_id,
                 sr=None, ne=None, ref_mode=False):
    h, w = frame.shape[:2]
    out = frame.copy()

    # Semi-transparent black strips at top and bottom
    mask = out.copy()
    cv2.rectangle(mask, (0, 0),      (w, 66),  (0, 0, 0), -1)
    cv2.rectangle(mask, (0, h - 38), (w, h),   (0, 0, 0), -1)
    out = cv2.addWeighted(mask, 0.55, out, 0.45, 0)

    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1

    # Instruction text (top, wrap at 95 chars per line)
    line1 = instruction[:95]
    line2 = instruction[95:190] if len(instruction) > 95 else ""
    cv2.putText(out, line1, (8, 20), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    if line2:
        cv2.putText(out, line2, (8, 44), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    # Step + action label (bottom left)
    label = ACTION_LABELS.get(action_id, str(action_id))
    cv2.putText(out, f"Step {step_idx}/{n_steps}   Action: {label}",
                (8, h - 12), font, scale, (160, 255, 160), thick, cv2.LINE_AA)

    # Bottom right: REF label or SR/NE metrics
    if ref_mode:
        metrics = f"REF   {n_steps} steps"
    else:
        sr_str = "SR=1" if sr == 1 else "SR=0"
        metrics = f"{sr_str}   NE={ne:.1f}m"
    tw = cv2.getTextSize(metrics, font, scale, thick)[0][0]
    cv2.putText(out, metrics, (w - tw - 8, h - 12), font, scale, (255, 200, 160), thick, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ref_sample(eval_test_path, sample_arg):
    """
    Load a reference trajectory directly from eval_test.json.
    Returns (eval_item, env_name).
    --sample accepts an integer index (0-based).
    """
    with open(eval_test_path) as f:
        eval_test = json.load(f)

    idx = int(sample_arg)
    if idx < 0 or idx >= len(eval_test):
        raise ValueError(f"--sample {idx} out of range (eval_test has {len(eval_test)} entries)")
    item = eval_test[idx]

    # Derive env_name from image_path prefix (e.g. "env_airsim_16")
    env_name = item["image_path"].split("/")[0]
    return item, env_name


def build_ref_waypoints(eval_item):
    """
    Build waypoint list directly from eval_test.json pos/yaw arrays.
    wp[0] has no incoming action; wp[i>0] carries action[i-1].
    """
    pos_list = eval_item["pos"]
    yaw_list = eval_item["yaw"]
    actions  = eval_item["action"]

    wps = []
    for i, (pos, yaw) in enumerate(zip(pos_list, yaw_list)):
        wp = {"x": pos[0], "y": pos[1], "z": pos[2], "yaw": yaw}
        if i > 0 and i - 1 < len(actions):
            wp["action"] = actions[i - 1]
        wps.append(wp)
    return wps


def build_saved_waypoints(traj):
    """
    Build waypoint list from eval_sar.py saved trajectory records.
    Each record stores the pose before executing its action.
    """
    if not traj:
        return []

    wps = []
    for i, rec in enumerate(traj):
        wp = {
            "x": rec["x"],
            "y": rec["y"],
            "z": rec["z"],
            "yaw": rec["yaw"],
        }
        if i > 0:
            wp["action"] = traj[i - 1].get("action", 0)
        wps.append(wp)

    last = traj[-1]
    final_pose = _apply_action(
        [last["x"], last["y"], last["z"], last["yaw"]],
        last.get("action", 0),
    )
    wps.append({
        "x": final_pose[0],
        "y": final_pose[1],
        "z": final_pose[2],
        "yaw": final_pose[3],
        "action": last.get("action", 0),
    })
    return wps


def load_sar_sample(result_path, sample_arg, eval_test_path):
    """
    Load a search-and-return eval result produced by train/eval_sar.py.
    --sample accepts an integer per_episode index or a pair_id such as traj_0038.
    """
    with open(result_path) as f:
        result = json.load(f)
    per_episode = result["per_episode"]

    if sample_arg == "best":
        matches = [
            (idx, item)
            for idx, item in enumerate(per_episode)
            if item["search"]["SR"] == 1 and item["return"]["SR"] == 1
        ]
        if matches:
            sample_idx, sample = matches[0]
        else:
            sample_idx, sample = 0, per_episode[0]
            print("[warn] No SAR-success sample; defaulting to idx=0")
    else:
        try:
            idx = int(sample_arg)
            sample_idx, sample = idx, per_episode[idx]
        except ValueError:
            matches = [
                (idx, item)
                for idx, item in enumerate(per_episode)
                if item.get("pair_id") == sample_arg
            ]
            if not matches:
                raise ValueError(f"pair_id={sample_arg} not found in {result_path}")
            sample_idx, sample = matches[0]

    with open(eval_test_path) as f:
        eval_test = json.load(f)
    eval_by_pair = {item.get("pair_id"): item for item in eval_test}
    eval_item = eval_by_pair.get(sample["pair_id"])
    if eval_item is None:
        raise ValueError(f"{sample['pair_id']} not found in {eval_test_path}")

    env_name = eval_item["image_path"].split("/")[0]
    return sample_idx, sample, eval_item, env_name


def load_sample(result_path, sample_arg, eval_test_path="configs/eval_test.json"):
    """
    Load result JSON, select target sample, and fetch its eval_test entry.
    Returns (sample_dict, eval_item_dict, env_name).
    """
    with open(result_path) as f:
        result = json.load(f)
    env_name   = result["scene"]
    per_sample = result["per_sample"]

    if sample_arg == "best":
        sr1  = [s for s in per_sample if s["SR"]  == 1]
        osr1 = [s for s in per_sample if s["OSR"] == 1]
        if sr1:
            sample = sr1[0]
        elif osr1:
            sample = osr1[0]
            print("[warn] No SR=1 sample; using first OSR=1 sample")
        else:
            sample = per_sample[0]
            print("[warn] No successful sample; defaulting to idx=0")
    else:
        idx = int(sample_arg)
        matches = [s for s in per_sample if s["idx"] == idx]
        if not matches:
            raise ValueError(f"Sample idx={idx} not found in {result_path}")
        sample = matches[0]

    with open(eval_test_path) as f:
        eval_test = json.load(f)
    env_items = [item for item in eval_test if item["image_path"].startswith(env_name)]

    tidx = sample["idx"]
    if tidx >= len(env_items):
        raise ValueError(f"idx={tidx} out of range for {env_name} ({len(env_items)} items total)")

    return sample, env_items[tidx], env_name


def resolve_waypoints(sample, eval_item):
    """Use saved trajectory if present; otherwise reconstruct from actions."""
    if "trajectory" in sample and sample["trajectory"]:
        print(f"  Using saved trajectory ({len(sample['trajectory'])} waypoints)")
        return sample["trajectory"]

    print("  No trajectory in JSON — reconstructing from eval_test.json start pose + actions")
    pos = eval_item["pos"][0]
    yaw = eval_item["yaw"][0]
    wps = _build_waypoints(pos[0], pos[1], pos[2], yaw, sample["actions"])
    print(f"  Reconstructed {len(wps)} waypoints from {len(sample['actions'])} actions")
    return wps


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Replay eval trajectory → MP4 video")
    ap.add_argument("--result",    default=None,
                    help="Path to eval result JSON (model prediction mode)")
    ap.add_argument("--ref",       action="store_true",
                    help="Reference mode: replay ground-truth trajectory from eval_test.json")
    ap.add_argument("--eval_test", default="configs/eval_test.json",
                    help="Path to eval_test.json or eval_sar_test.json (used in --ref mode)")
    ap.add_argument("--phase",     default="search", choices=["search", "return", "both"],
                    help='"search" (default), "return", or "both" (SAR full round-trip, requires eval_sar_test.json)')
    ap.add_argument("--sample",    default="best",
                    help='Sample idx (int) or "best" (model mode only; ref mode requires int)')
    ap.add_argument("--fps",       type=int,   default=25,
                    help="Output video FPS (default 25)")
    ap.add_argument("--step_sec",  type=float, default=1.0,
                    help="Video seconds per action step (default 1.0)")
    ap.add_argument("--spline",    action="store_true",
                    help="CubicSpline xyz interpolation for smoother camera path (requires scipy)")
    ap.add_argument("--settle",    type=float, default=0.5,
                    help="Seconds to wait after each teleport before capturing frame (default 0.5)")
    ap.add_argument("--output",    default="train/eval_out/replays/",
                    help="Output directory or full .mp4 path (default: train/eval_out/replays/)")
    args = ap.parse_args()

    if not args.ref and args.result is None:
        ap.error("Provide --result <path> (model mode) or --ref (reference mode)")

    # ── Load ───────────────────────────────────────────────────────────────
    sar_result_mode = False
    if not args.ref and args.result is not None:
        with open(args.result) as f:
            result_probe = json.load(f)
        sar_result_mode = "per_episode" in result_probe

    if args.ref:
        print(f"[REF mode / {args.phase}] Loading sample {args.sample} from {args.eval_test}")
        eval_item, env_name = load_ref_sample(args.eval_test, args.sample)
        sample_idx = int(args.sample)

        if args.phase in ("return", "both"):
            if "return_traj" not in eval_item:
                raise ValueError(f"Sample {sample_idx} has no 'return_traj' field — use eval_sar_test.json")

        if args.phase == "return":
            traj        = eval_item["return_traj"]
            instruction = traj["gpt_instruction"]
            waypoints   = build_ref_waypoints(traj)
            print(f"  idx={sample_idx}  phase=return  steps={len(traj['action'])}")
            print(f"  Instruction: {instruction[:90]}")
        elif args.phase == "both":
            traj_s      = eval_item
            traj_r      = eval_item["return_traj"]
            waypoints   = None   # handled separately below
            instruction = traj_s["gpt_instruction"]
            print(f"  idx={sample_idx}  phase=both  "
                  f"search_steps={len(traj_s['action'])}  return_steps={len(traj_r['action'])}")
        else:
            traj        = eval_item
            instruction = traj["gpt_instruction"]
            waypoints   = build_ref_waypoints(traj)
            print(f"  idx={sample_idx}  phase=search  steps={len(traj['action'])}")
            print(f"  Instruction: {instruction[:90]}")

        ref_mode = True
        sr, ne   = None, None
    elif sar_result_mode:
        print(f"[SAR result mode / {args.phase}] Loading {args.result}")
        sample_idx, sample, eval_item, env_name = load_sar_sample(
            args.result, args.sample, args.eval_test
        )
        if args.phase == "search":
            phase_sample = sample["search"]
            waypoints = build_saved_waypoints(phase_sample["trajectory"])
            instruction = eval_item["gpt_instruction"]
            sr, ne = phase_sample["SR"], phase_sample["NE"]
            print(f"  idx={sample_idx}  pair_id={sample['pair_id']}  phase=search  "
                  f"SR={sr}  NE={ne:.1f}m  steps={phase_sample['steps']}")
        elif args.phase == "return":
            phase_sample = sample["return"]
            waypoints = build_saved_waypoints(phase_sample["trajectory"])
            instruction = "Return to the starting point."
            sr, ne = phase_sample["SR"], phase_sample["NE"]
            print(f"  idx={sample_idx}  pair_id={sample['pair_id']}  phase=return  "
                  f"SR={sr}  NE={ne:.1f}m  steps={phase_sample['steps']}")
        else:
            traj_s = sample["search"]
            traj_r = sample["return"]
            waypoints = None
            instruction = eval_item["gpt_instruction"]
            sr, ne = None, None
            print(f"  idx={sample_idx}  pair_id={sample['pair_id']}  phase=both  "
                  f"search_SR={traj_s['SR']} search_NE={traj_s['NE']:.1f}m  "
                  f"return_SR={traj_r['SR']} return_NE={traj_r['NE']:.1f}m")
        ref_mode = False
    else:
        print(f"Loading {args.result}")
        sample, eval_item, env_name = load_sample(args.result, args.sample)
        print(f"  idx={sample['idx']}  SR={sample['SR']}  OSR={sample['OSR']}  "
              f"NE={sample['NE']:.1f}m  steps={len(sample['actions'])}")
        print(f"  Instruction: {sample['instruction'][:90]}")
        print(f"  Actions: {sample['actions']}")
        instruction = sample["instruction"]
        sample_idx  = sample["idx"]
        waypoints   = resolve_waypoints(sample, eval_item)
        ref_mode    = False
        sr, ne      = sample["SR"], sample["NE"]

    # ── Interpolate ────────────────────────────────────────────────────────
    if args.spline and not _SCIPY_OK:
        print("[warn] scipy not available; falling back to linear interpolation")

    if args.phase == "both":
        if sar_result_mode:
            wps_s = build_saved_waypoints(traj_s["trajectory"])
            wps_r = build_saved_waypoints(traj_r["trajectory"])
        else:
            wps_s = build_ref_waypoints(traj_s)
            wps_r = build_ref_waypoints(traj_r)
        frames_s = interpolate_waypoints(wps_s, args.fps, args.step_sec, use_spline=args.spline)
        frames_r = interpolate_waypoints(wps_r, args.fps, args.step_sec, use_spline=args.spline)
        total_frames = len(frames_s) + args.fps + len(frames_r)  # title card = 1s = fps frames
        print(f"\n  search {len(wps_s)-1} steps + 1s card + return {len(wps_r)-1} steps"
              f" → {total_frames} frames ({total_frames/args.fps:.1f}s video)")
    else:
        frames_meta = interpolate_waypoints(waypoints, args.fps, args.step_sec, use_spline=args.spline)
        n_steps     = len(waypoints) - 1
        total_frames = len(frames_meta)
        print(f"\n  {n_steps} steps × {args.step_sec}s × {args.fps}fps"
              f" → {total_frames} frames ({total_frames/args.fps:.1f}s video)")

    # ── Camera pitch (mirrors eval.py logic) ───────────────────────────────
    pitch_deg = -45.0 if "high" in eval_item["image_path"] else 0.0
    scene_tag = eval_item["image_path"].split("/")[2] if "/" in eval_item["image_path"] else ""
    print(f"  Camera pitch: {pitch_deg}°   scene: {scene_tag}")

    # ── Connect AirSim ─────────────────────────────────────────────────────
    print("\nConnecting to AirSim ...")
    client = connect_airsim()
    print("  Connected.")

    # ── Output path ────────────────────────────────────────────────────────
    if args.output.endswith(".mp4"):
        out_path = args.output
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    else:
        os.makedirs(args.output, exist_ok=True)
        tag      = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode_tag = f"ref_{args.phase}" if ref_mode else ("sar_pred" if sar_result_mode else "pred")
        out_path = os.path.join(args.output, f"{env_name}_{mode_tag}_sample{sample_idx}_{tag}.mp4")

    # ── Probe frame size ───────────────────────────────────────────────────
    wp0 = (wps_s[0] if args.phase == "both" else waypoints[0])
    set_pose(client, wp0["x"], wp0["y"], wp0["z"], pitch_deg, wp0["yaw"], settle_sec=0.4)
    probe = get_frame(client)
    fh, fw = probe.shape[:2]
    print(f"  Frame size: {fw}×{fh}")

    # ── Record ─────────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, args.fps, (fw, fh))

    print(f"\nRecording {total_frames} frames → {out_path}")
    t_start = time.time()

    def _record_segment(frames_meta, instr, n_steps, seg_sr=sr, seg_ne=ne):
        for fm in frames_meta:
            cur_settle = args.settle * 3 if fm.get("action") in (4, 5) else args.settle
            set_pose(client, fm["x"], fm["y"], fm["z"], pitch_deg, fm["yaw"], settle_sec=cur_settle)
            frame = get_frame(client)
            frame = draw_overlay(
                frame,
                instruction=instr,
                step_idx=fm["step_idx"],
                n_steps=n_steps,
                action_id=fm.get("action", 0),
                sr=seg_sr, ne=seg_ne, ref_mode=ref_mode,
            )
            writer.write(frame)
            pbar.update(1)

    with tqdm(total=total_frames, unit="frame",
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
        if args.phase == "both":
            search_instr = eval_item["gpt_instruction"] if sar_result_mode else traj_s["gpt_instruction"]
            return_instr = "Return to the starting point." if sar_result_mode else traj_r["gpt_instruction"]
            search_sr = traj_s.get("SR") if sar_result_mode else sr
            search_ne = traj_s.get("NE") if sar_result_mode else ne
            return_sr = traj_r.get("SR") if sar_result_mode else sr
            return_ne = traj_r.get("NE") if sar_result_mode else ne
            _record_segment(frames_s, search_instr, len(wps_s) - 1, search_sr, search_ne)
            for card_frame in make_title_card(fw, fh, args.fps):
                writer.write(card_frame)
                pbar.update(1)
            _record_segment(frames_r, return_instr, len(wps_r) - 1, return_sr, return_ne)
        else:
            _record_segment(frames_meta, instruction, n_steps)

    writer.release()
    elapsed = time.time() - t_start
    total_sec = total_frames / args.fps
    abs_path = os.path.abspath(out_path)
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Video: {out_path}  ({total_sec:.1f}s, {fw}×{fh}, {args.fps}fps)")
    print(f"\nDownload:\n  scp -P 22 'rock@100.64.19.53:{abs_path}' ~/Downloads/drone/\n")


if __name__ == "__main__":
    main()

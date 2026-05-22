import argparse
import json
import os
import random
import socket
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

import yaml
from openai import OpenAI


def load_aim_endpoint(env_name: str, config_file: Optional[str] = None) -> Tuple[str, int]:
    """
    Load sim_ip and aim_port from configs/<env>.yaml.
    This mirrors the behavior in teleop_airsim.py so that we talk to the same env_bridge.
    """
    if config_file is None:
        config_file = os.path.join("configs", f"{env_name}.yaml")

    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with open(config_file, "r") as f:
        cfg = yaml.safe_load(f)

    threads = cfg.get("thread_params", [])
    if not threads:
        raise ValueError(f"No thread_params found in {config_file}")

    first = threads[0]
    sim_ip = first.get("sim_ip", "127.0.0.1")
    aim_port = int(first.get("aim_port", 9999))
    return sim_ip, aim_port


def send_pose(sock: socket.socket, pose) -> None:
    x, y, z, pitch, yaw, roll = pose
    msg = f"{x},{y},{z},{pitch},{yaw},{roll}\n"
    sock.sendall(msg.encode("utf-8"))


def send_path(sock: socket.socket, path: str) -> None:
    if not path.endswith("/"):
        path = path + "/"
    msg = f"path:{path}\n"
    sock.sendall(msg.encode("utf-8"))


def distance(pose_a, pose_b) -> float:
    ax, ay, az, *_ = pose_a
    bx, by, bz, *_ = pose_b
    return ((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2) ** 0.5


def simple_rule_policy(current_pose, goal_pose):
    """
    A simple hand-crafted policy as a placeholder before wiring LLM:
    move along x/y towards the goal, keep z fixed, ignore angles.
    Returns one of: 'FORWARD', 'BACKWARD', 'LEFT', 'RIGHT', 'STOP'.
    """
    cx, cy, *_ = current_pose
    gx, gy, *_ = goal_pose
    dx = gx - cx
    dy = gy - cy

    thresh = 0.5
    if abs(dx) < thresh and abs(dy) < thresh:
        return "STOP"

    if abs(dx) >= abs(dy):
        return "FORWARD" if dx > 0 else "BACKWARD"
    else:
        return "LEFT" if dy > 0 else "RIGHT"


def apply_action(current_pose, action: str, step_pos: float, step_z: float):
    x, y, z, pitch, yaw, roll = current_pose

    if action == "FORWARD":
        x += step_pos
    elif action == "BACKWARD":
        x -= step_pos
    elif action == "LEFT":
        y += step_pos
    elif action == "RIGHT":
        y -= step_pos
    elif action == "UP":
        z += step_z
    elif action == "DOWN":
        z -= step_z
    elif action == "STOP":
        pass

    return (x, y, z, pitch, yaw, roll)


def get_latest_image(path: str) -> Optional[str]:
    """
    Return the latest .png file in the given directory, or None if none exists.
    """
    if not os.path.isdir(path):
        return None

    candidates = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if f.lower().endswith(".png")
    ]
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def call_llm_action(
    client: OpenAI,
    model: str,
    current_pose,
    goal_pose,
    image_path: Optional[str],
    last_action: Optional[str],
) -> str:
    """
    Call the LLM to decide the next action.
    For simplicity and robustness, we treat this as text-only and pass image_path as metadata.
    """
    payload = {
        "current_pose": list(current_pose),
        "goal_pose": list(goal_pose),
        "last_action": last_action,
        "image_path": image_path,
        "action_space": [
            "FORWARD",
            "BACKWARD",
            "LEFT",
            "RIGHT",
            "UP",
            "DOWN",
            "STOP",
        ],
    }

    system_prompt = (
        "You are a drone navigation controller. "
        "Given the current pose, goal pose, previous action and optionally an image path, "
        "you must choose ONE action from the provided action_space that moves the drone "
        "roughly towards the goal while avoiding unnecessary movement. "
        "Always respond with a single-line JSON object, strictly of the form: "
        '{"action": "<ONE_OF_ACTION_SPACE>"} with no extra text.'
    )

    user_prompt = (
        "Decide the next action for the drone.\n\n"
        f"Input (JSON):\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        "Remember to only output JSON with the key 'action'."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content.strip()
        data = json.loads(content)
        action = data.get("action", "STOP")
        if not isinstance(action, str):
            return "STOP"
        action = action.upper()
        if action not in payload["action_space"]:
            return "STOP"
        return action
    except Exception as exc:
        print(f"[llm_nav] LLM call failed, fallback to STOP: {exc}", file=sys.stderr)
        return "STOP"


def main():
    parser = argparse.ArgumentParser(
        description="Toy LLM-based (currently rule-based) navigation client for OpenFly env_bridge."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="env_airsim_18",
        help="Environment name, must match configs/<env>.yaml and env_bridge --env.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional explicit path to config yaml (defaults to configs/<env>.yaml).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="uav_vln_data/llm_demo",
        help=(
            "Base directory for image saving; a timestamped subdirectory will be created "
            "inside and sent via 'path:<dir>' to env_bridge."
        ),
    )
    parser.add_argument(
        "--start",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "PITCH", "YAW", "ROLL"),
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        help="Initial pose (x y z pitch yaw roll).",
    )
    parser.add_argument(
        "--goal",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "PITCH", "YAW", "ROLL"),
        default=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        help="Goal pose (x y z pitch yaw roll).",
    )
    parser.add_argument(
        "--step-pos",
        type=float,
        default=1.0,
        help="Position step (meters) per action on x/y.",
    )
    parser.add_argument(
        "--step-z",
        type=float,
        default=0.5,
        help="Position step (meters) per action on z.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum number of navigation steps.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Sleep time (seconds) after sending pose to allow env to capture image.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="If set, use OpenAI LLM to choose actions instead of the built-in rule policy.",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default="gpt-4.1-mini",
        help="OpenAI chat completion model to use when --use-llm is enabled.",
    )

    args = parser.parse_args()

    start_pose = tuple(args.start)
    goal_pose = tuple(args.goal)

    client: Optional[OpenAI] = None
    if args.use_llm:
        try:
            client = OpenAI()  # reads api key from OPENAI_API_KEY
            print("[llm_nav] OpenAI client initialized (using environment configuration).")
        except Exception as exc:
            print(f"[llm_nav] Failed to initialize OpenAI client: {exc}", file=sys.stderr)
            sys.exit(1)

    try:
        sim_ip, aim_port = load_aim_endpoint(args.env, args.config)
    except Exception as exc:
        print(f"[llm_nav] Failed to load endpoint from config: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[llm_nav] Connecting to env_bridge at {sim_ip}:{aim_port} ...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((sim_ip, aim_port))
    except Exception as exc:
        print(f"[llm_nav] Failed to connect: {exc}", file=sys.stderr)
        sys.exit(1)

    print("[llm_nav] Connected.")

    # Ensure base directory exists, create a timestamped subdirectory,
    # and inform env_bridge where to write images.
    effective_save_dir: Optional[str] = None
    if args.save_dir is not None:
        base_dir = args.save_dir
        os.makedirs(base_dir, exist_ok=True)

        now = datetime.now()
        suffix = f"{now.year}-{now.month}-{now.day}_{now.hour}-{now.minute}-{now.second}_{random.randint(0, 10**9 - 1)}"
        effective_save_dir = os.path.join(base_dir, suffix)
        os.makedirs(effective_save_dir, exist_ok=True)

        try:
            send_path(sock, effective_save_dir)
            print(f"[llm_nav] Sent image save path: {effective_save_dir}")
        except Exception as exc:
            print(f"[llm_nav] Failed to send path: {exc}", file=sys.stderr)

    current_pose = start_pose
    last_action = None

    try:
        for step in range(args.max_steps):
            dist = distance(current_pose, goal_pose)
            print(f"[llm_nav] Step {step} | dist to goal: {dist:.3f} m | pose: {current_pose}")

            if dist < 1.0:
                print("[llm_nav] Reached goal within threshold, stopping.")
                break

            latest_image = get_latest_image(effective_save_dir) if effective_save_dir else None

            if args.use_llm and client is not None:
                action = call_llm_action(
                    client=client,
                    model=args.openai_model,
                    current_pose=current_pose,
                    goal_pose=goal_pose,
                    image_path=latest_image,
                    last_action=last_action,
                )
                if action == "STOP":
                    # If LLM fails (e.g. quota error) or returns STOP, fall back to rule-based
                    print("[llm_nav] LLM returned STOP or failed, falling back to rule-based policy.")
                    action = simple_rule_policy(current_pose, goal_pose)
            else:
                action = simple_rule_policy(current_pose, goal_pose)
            print(f"[llm_nav] Chosen action: {action} (last: {last_action})")

            if action == "STOP":
                print("[llm_nav] Policy returned STOP, stopping.")
                break

            # Apply action locally to derive next pose.
            next_pose = apply_action(current_pose, action, args.step_pos, args.step_z)

            try:
                send_pose(sock, next_pose)
            except Exception as exc:
                print(f"[llm_nav] Error sending pose: {exc}", file=sys.stderr)
                break

            # Sleep to allow env_bridge to move camera and capture image.
            time.sleep(args.sleep)

            last_action = action
            current_pose = next_pose

        print("[llm_nav] Navigation loop finished.")
    finally:
        sock.close()
        print("[llm_nav] Disconnected.")


if __name__ == "__main__":
    main()


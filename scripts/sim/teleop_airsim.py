import argparse
import curses
import os
import socket
import sys
from typing import Tuple

import yaml


def load_aim_endpoint(env_name: str, config_file: str = None) -> Tuple[str, int]:
    """
    Load sim_ip and aim_port from configs/<env>.yaml.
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

    # Use the first thread's endpoint by default
    first = threads[0]
    sim_ip = first.get("sim_ip", "127.0.0.1")
    aim_port = int(first.get("aim_port", 9999))
    return sim_ip, aim_port


def send_pose(sock: socket.socket, pose) -> None:
    x, y, z, pitch, yaw, roll = pose
    msg = f"{x},{y},{z},{pitch},{yaw},{roll}\n"
    sock.sendall(msg.encode("utf-8"))


def send_path(sock: socket.socket, path: str) -> None:
    # Ensure trailing slash for consistency
    if not path.endswith("/"):
        path = path + "/"
    msg = f"path:{path}\n"
    sock.sendall(msg.encode("utf-8"))


def teleop_loop(stdscr, sock: socket.socket, init_pose, step_pos: float, step_yaw: float):
    """
    Curses-based keyboard teleop loop.

    Controls (in focus on this terminal):
      - W/S: move forward/backward (x)
      - A/D: move left/right (y)
      - R/F: move up/down (z)
      - Q/E: yaw left/right (degrees)
      - Arrow keys: fine tuning (same as WASD but半步)
      - Space: send current pose again
      - X: exit
    """
    curses.cbreak()
    stdscr.nodelay(False)
    stdscr.keypad(True)

    x, y, z, pitch, yaw, roll = init_pose

    help_lines = [
        "Airsim teleop (via env_bridge TCP)",
        "",
        "Controls:",
        "  W/S: +x / -x (forward / backward)",
        "  A/D: +y / -y (left / right)",
        "  R/F: +z / -z (up / down)",
        "  Q/E: +yaw / -yaw (turn left / right, degrees)",
        "  Arrow keys: fine position adjust (half step)",
        "  SPACE: resend current pose",
        "  X: exit",
        "",
        "Press a key to start controlling...",
    ]

    while True:
        stdscr.clear()
        for i, line in enumerate(help_lines):
            stdscr.addstr(i, 0, line)

        stdscr.addstr(len(help_lines) + 1, 0, f"Current pose: x={x:.2f}, y={y:.2f}, z={z:.2f}, "
                                              f"pitch={pitch:.1f}, yaw={yaw:.1f}, roll={roll:.1f}")
        stdscr.addstr(len(help_lines) + 3, 0, "Waiting for key (WASD/RF/QE/arrows/SPACE/X)...")
        stdscr.refresh()

        ch = stdscr.getch()

        dx = dy = dz = dyaw = 0.0
        fine = step_pos * 0.5

        if ch in (ord("x"), ord("X")):
            break
        elif ch in (ord("w"), ord("W")):
            dx += step_pos
        elif ch in (ord("s"), ord("S")):
            dx -= step_pos
        elif ch in (ord("a"), ord("A")):
            y += step_pos
        elif ch in (ord("d"), ord("D")):
            y -= step_pos
        elif ch in (ord("r"), ord("R")):
            z += step_pos
        elif ch in (ord("f"), ord("F")):
            z -= step_pos
        elif ch in (ord("q"), ord("Q")):
            dyaw += step_yaw
        elif ch in (ord("e"), ord("E")):
            dyaw -= step_yaw
        elif ch == curses.KEY_UP:
            dx += fine
        elif ch == curses.KEY_DOWN:
            dx -= fine
        elif ch == curses.KEY_LEFT:
            y += fine
        elif ch == curses.KEY_RIGHT:
            y -= fine
        elif ch == ord(" "):
            # Just resend current pose
            pass
        else:
            # Unhandled key, continue loop without sending
            continue

        x += dx
        y += dy
        z += dz
        yaw += dyaw

        try:
            send_pose(sock, (x, y, z, pitch, yaw, roll))
        except Exception as exc:
            stdscr.addstr(len(help_lines) + 5, 0, f"Error sending pose: {exc}")
            stdscr.refresh()
            break


def main():
    parser = argparse.ArgumentParser(
        description="Keyboard teleop client for AirSim via OpenFly env_bridge TCP interface."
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
        "--step-pos",
        type=float,
        default=1.0,
        help="Position step (meters) per key press for WASD/RF.",
    )
    parser.add_argument(
        "--step-yaw",
        type=float,
        default=5.0,
        help="Yaw step (degrees) per Q/E key press.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Optional directory for image saving. If set, sends 'path:<dir>' to env_bridge once.",
    )
    parser.add_argument(
        "--init",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "PITCH", "YAW", "ROLL"),
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        help="Initial pose (x y z pitch yaw roll). Defaults to all zeros.",
    )

    args = parser.parse_args()

    try:
        sim_ip, aim_port = load_aim_endpoint(args.env, args.config)
    except Exception as exc:
        print(f"Failed to load endpoint from config: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[teleop] Connecting to env_bridge at {sim_ip}:{aim_port} ...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((sim_ip, aim_port))
    except Exception as exc:
        print(f"[teleop] Failed to connect: {exc}", file=sys.stderr)
        sys.exit(1)

    print("[teleop] Connected.")

    # Optionally set output path for images
    if args.save_dir is not None:
        try:
            send_path(sock, args.save_dir)
            print(f"[teleop] Sent image save path: {args.save_dir}")
        except Exception as exc:
            print(f"[teleop] Failed to send path: {exc}", file=sys.stderr)

    try:
        curses.wrapper(
            teleop_loop,
            sock,
            tuple(args.init),
            args.step_pos,
            args.step_yaw,
        )
    finally:
        sock.close()
        print("[teleop] Disconnected.")


if __name__ == "__main__":
    main()


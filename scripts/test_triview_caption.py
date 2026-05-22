#!/usr/bin/env python3
"""
test_triview_caption.py — 验证三向采图 + BLIP2 caption 质量

在已知地标位置，分别向前/左90°/右90° 拍图，观察 BLIP2 对不同朝向的描述差异。
需要 AirSim 已启动。

Run from project root:
    conda run -n openfly python scripts/test_triview_caption.py
"""

import math
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from eval import AirsimBridge
from eval_sar import load_blip2
from landmark_memory import LandmarkMemory

# traj_0000 landmark positions from Phase 3 eval (step=0/6/12, varied captions)
TEST_POINTS = [
    {"label": "traj_0000_step0 (start)",   "pos": [-1081.49, -209.82, 30.46], "yaw_deg": 90.0},
    {"label": "traj_0000_step6 (mid)",     "pos": [-1081.49, -155.82, 30.46], "yaw_deg": 90.0},
    {"label": "traj_0000_step12 (end)",    "pos": [-1081.49, -110.82, 30.46], "yaw_deg": 90.0},
]

DIRECTIONS = [
    ("forward",    0),
    ("left  +90°", 90),
    ("right -90°", -90),
]


def run_blip2(model, proc, bgr):
    from landmark_memory import CAPTION_PROMPT, _decode_png, _encode_png
    import cv2
    from PIL import Image
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    inputs = proc(images=pil, text=CAPTION_PROMPT, return_tensors="pt").to("cuda", torch.float16)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    n = inputs.get("input_ids").shape[1]
    return proc.decode(out[0][n:], skip_special_tokens=True).strip()


def main():
    print("Loading BLIP2...")
    blip2_model, blip2_proc = load_blip2()

    print("Connecting to AirSim...")
    env_bridge = AirsimBridge("env_airsim_16", skip_launch=True)

    out_dir = "train/collect_out/triview_test"
    os.makedirs(out_dir, exist_ok=True)

    for pt in TEST_POINTS:
        print(f"\n{'='*60}")
        print(f"Position: {pt['label']}")
        print(f"  xyz={pt['pos']}  base_yaw={pt['yaw_deg']}°")

        for dir_name, yaw_offset in DIRECTIONS:
            yaw_deg = pt["yaw_deg"] + yaw_offset
            env_bridge.set_camera_pose(
                pt["pos"][0], pt["pos"][1], pt["pos"][2],
                0.0, yaw_deg, 0
            )
            bgr = env_bridge.get_camera_data()
            caption = run_blip2(blip2_model, blip2_proc, bgr)

            # save image for manual inspection
            fname = f"{pt['label'].split()[0]}_{dir_name.split()[0]}.png"
            cv2.imwrite(os.path.join(out_dir, fname), cv2.resize(bgr, (224, 224)))

            print(f"  [{dir_name}]  →  \"{caption}\"")

    print(f"\nImages saved to {out_dir}/")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()

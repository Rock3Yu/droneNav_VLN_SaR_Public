import math

import cv2
import numpy as np
from PIL import Image


# VQA-style prompt works correctly with BLIP2-OPT (continuation model, not instruction-following)
CAPTION_PROMPT = "Question: What is the most prominent navigation landmark visible? Answer:"

BLUR_THRESHOLD = 100.0  # Laplacian variance below this → skip frame


def _dist(p1: list, p2: list) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1[:3], p2[:3])))


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    return buf.tobytes() if ok else b""


def _decode_png(png_bytes: bytes) -> np.ndarray:
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _is_blurry(bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_THRESHOLD


class LandmarkMemory:
    def __init__(self, blip2_model, blip2_processor, sample_every_m: float = 10.0):
        self._model = blip2_model
        self._processor = blip2_processor
        self._sample_every_m = sample_every_m
        self._buf: list = []
        self._last_sample_pos: list | None = None
        self._return_prompt: str | None = None  # built once by build_return_prompt()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def observe(self, image: np.ndarray, pos: list, step: int, action: int,
                image_left: np.ndarray | None = None,
                image_right: np.ndarray | None = None):
        """Call every step during search. image is the forward-facing BGR frame.
        image_left/image_right are optional 90° rotated views for richer prompts.
        """
        trigger = self._should_sample(pos, step, action)
        if trigger:
            self._sample(image, pos, step, trigger, action, image_left, image_right)

    def finalize(self, image: np.ndarray, pos: list, step: int,
                 image_left: np.ndarray | None = None,
                 image_right: np.ndarray | None = None):
        """Force-capture the endpoint frame. Call when search ends."""
        self._sample(image, pos, step, "end", action=0,
                     image_left=image_left, image_right=image_right)

    def caption_all(self, blip2_model=None, blip2_processor=None):
        """Batch-caption all buffered frames with BLIP2 (forward + left + right).

        Call after finalize() and before build_return_prompt().
        Pass blip2_model/blip2_processor to use a temporarily loaded instance.
        """
        if blip2_model is not None:
            self._model = blip2_model
            self._processor = blip2_processor
        for entry in self._buf:
            if not entry["caption"]:
                entry["caption"] = self._run_blip2(_decode_png(entry["image"]))
            if entry["image_left"] and not entry["caption_left"]:
                entry["caption_left"] = self._run_blip2(_decode_png(entry["image_left"]))
            if entry["image_right"] and not entry["caption_right"]:
                entry["caption_right"] = self._run_blip2(_decode_png(entry["image_right"]))
        # Release references so the caller can free GPU memory after this call
        self._model = None
        self._processor = None

    def build_return_prompt(self, reverse: bool = True) -> str:
        """Generate the full fixed return route description (call once after caption_all).

        reverse=True (default): buffer is in search order; reverse it, swap left/right,
          flip turn/altitude directions, use return-route semantics.
        reverse=False: buffer is already in return order (built during return replay);
          use as-is, no swap, no flip.

        Consecutive non-waypoint entries are collapsed into one description;
        consecutive same descriptions are suppressed.
        """
        if not self._buf:
            self._return_prompt = "You are returning to the starting point."
            return self._return_prompt

        buf = list(reversed(self._buf)) if reverse else list(self._buf)
        direction = "Behind you"
        segments = []

        i = 0
        while i < len(buf):
            entry = buf[i]

            cf = entry["caption"] or "the area"
            if reverse:
                ret_left  = entry["caption_right"] or ""
                ret_right = entry["caption_left"]  or ""
            else:
                ret_left  = entry["caption_left"]  or ""
                ret_right = entry["caption_right"] or ""

            desc = f"{direction}: {cf}"
            if ret_left:
                desc += f", left-side: {ret_left}"
            if ret_right:
                desc += f", right-side: {ret_right}"

            if not segments or segments[-1] != desc:
                segments.append(desc)

            if entry["trigger"] in ("turn", "altitude"):
                action = entry.get("action", 0)
                count = 1
                while (i + count < len(buf) and
                       buf[i + count]["trigger"] == entry["trigger"] and
                       buf[i + count].get("action", 0) == action):
                    count += 1
                if entry["trigger"] == "turn":
                    deg = count * 30
                    if reverse:
                        if action == 2: segments.append(f"turning right {deg}°")
                        elif action == 3: segments.append(f"turning left {deg}°")
                    else:
                        if action == 2: segments.append(f"turning left {deg}°")
                        elif action == 3: segments.append(f"turning right {deg}°")
                else:
                    metres = count * 2
                    if reverse:
                        if action == 4: segments.append(f"going down {metres}m")
                        elif action == 5: segments.append(f"going up {metres}m")
                    else:
                        if action == 4: segments.append(f"going up {metres}m")
                        elif action == 5: segments.append(f"going down {metres}m")
                i += count
            else:
                i += 1
                while i < len(buf) and buf[i]["trigger"] not in ("turn", "altitude"):
                    i += 1

        self._return_prompt = "You are returning to the starting point. " + "; ".join(segments)
        return self._return_prompt

    def get_fixed_return_prompt(self) -> str:
        """Return the pre-built fixed prompt. Call build_return_prompt() first."""
        return self._return_prompt or "Return to the starting point."

    def get_current_landmark_feature(self) -> np.ndarray | None:
        raise NotImplementedError(
            "Landmark visual feature embeddings are not implemented. "
            "Current pipeline uses text-only landmark memory plus policy visual inputs."
        )

    def will_observe(self, pos: list, step: int, action: int) -> bool:
        """Return True if observe() would trigger a sample (ignores blur check)."""
        return self._should_sample(pos, step, action) is not None

    def reset(self):
        """Clear buffer. Call at the start of each episode."""
        self._buf.clear()
        self._last_sample_pos = None
        self._return_prompt = None

    @property
    def buffer(self) -> list:
        """Read-only view of the full buffer for persistence in eval_sar.py."""
        return list(self._buf)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _should_sample(self, pos: list, step: int, action: int) -> str | None:
        if step == 0:
            return "start"
        if action in (2, 3):
            return "turn"
        if action in (4, 5):
            return "altitude"
        if self._last_sample_pos is not None:
            if _dist(pos, self._last_sample_pos) >= self._sample_every_m:
                return "distance"
        return None

    def _sample(self, image: np.ndarray, pos: list, step: int, trigger: str,
                action: int = 0,
                image_left: np.ndarray | None = None,
                image_right: np.ndarray | None = None):
        if trigger not in ("start", "end") and _is_blurry(image):
            return
        entry = {
            "image":         _encode_png(image),
            "image_left":    _encode_png(image_left)  if image_left  is not None else b"",
            "image_right":   _encode_png(image_right) if image_right is not None else b"",
            "feature":       None,
            "caption":       "",
            "caption_left":  "",
            "caption_right": "",
            "pos":           list(pos[:3]),
            "step":          step,
            "trigger":       trigger,
            "action":        action,
        }
        self._buf.append(entry)
        self._last_sample_pos = list(pos[:3])

    def _run_blip2(self, bgr: np.ndarray) -> str:
        if self._model is None:
            return "aerial landmark"
        import torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._processor(
            images=pil_img, text=CAPTION_PROMPT, return_tensors="pt"
        ).to("cuda", torch.float16)
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, max_new_tokens=50)
        input_len = inputs.get("input_ids", torch.zeros((1, 0))).shape[1]
        return self._processor.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()

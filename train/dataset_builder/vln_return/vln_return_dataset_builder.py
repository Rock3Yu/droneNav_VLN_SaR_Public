"""
vln_return_dataset_builder.py — Phase 4 RLDS builder

Converts collect_part_a.py / collect_part_b.py output (samples.json + images/)
into a TFDS dataset for return LoRA training.

Run on cluster from project root:
    cd train/dataset_builder/vln_return
    tfds build --data_dir <TFDS_DATA_DIR>

samples.json format (list of dicts):
    pair_id, step, image, image_prev, image_first, prompt, action,
    history, is_first, is_last
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image


ACTION_DICT = {
    0: np.array([1, 0,  0,  0, 0, 0, 0, 0], dtype=np.float32),  # stop
    1: np.array([0, 3,  0,  0, 0, 0, 0, 0], dtype=np.float32),  # forward 3m
    2: np.array([0, 0, 15,  0, 0, 0, 0, 0], dtype=np.float32),  # turn left
    3: np.array([0, 0,  0, 15, 0, 0, 0, 0], dtype=np.float32),  # turn right
    4: np.array([0, 0,  0,  0, 2, 0, 0, 0], dtype=np.float32),  # up
    5: np.array([0, 0,  0,  0, 0, 2, 0, 0], dtype=np.float32),  # down
    6: np.array([0, 0,  0,  0, 0, 0, 5, 0], dtype=np.float32),  # strafe left
    7: np.array([0, 0,  0,  0, 0, 0, 0, 5], dtype=np.float32),  # strafe right
    8: np.array([0, 6,  0,  0, 0, 0, 0, 0], dtype=np.float32),  # forward 6m
    9: np.array([0, 9,  0,  0, 0, 0, 0, 0], dtype=np.float32),  # forward 9m
}

IMAGE_SIZE = (224, 224)

# Path to the directory containing samples.json (set via COLLECT_DIR env var or default)
COLLECT_DIRS = os.environ.get(
    "COLLECT_DIRS",
    "train/collect_out/part_a,train/collect_out/part_b",
).split(",")


def _load_image(base_dir: str, rel_path: str) -> np.ndarray:
    full_path = os.path.join(base_dir, rel_path)
    img = Image.open(full_path).convert("RGB")
    return np.array(img, dtype=np.uint8)


class Builder(tfds.core.GeneratorBasedBuilder):
    """RLDS dataset for drone return navigation (LoRA training)."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Initial release."}

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description="Return-phase training samples for drone SAR navigation.",
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "action": tfds.features.Tensor(shape=(8,), dtype=tf.float32),
                    "history": tfds.features.Text(),
                    "is_terminal": tfds.features.Scalar(dtype=tf.bool),
                    "is_last": tfds.features.Scalar(dtype=tf.bool),
                    "language_instruction": tfds.features.Text(),
                    "observation": {
                        "image_1": tfds.features.Image(shape=(224, 224, 3), encoding_format="png"),
                        "image_2": tfds.features.Image(shape=(224, 224, 3), encoding_format="png"),
                        "image_3": tfds.features.Image(shape=(224, 224, 3), encoding_format="png"),
                    },
                    "is_first": tfds.features.Scalar(dtype=tf.bool),
                    "discount": tfds.features.Scalar(dtype=tf.float32),
                    "reward": tfds.features.Scalar(dtype=tf.float32),
                }),
                "episode_metadata": {
                    "has_image_1": tfds.features.Scalar(dtype=tf.bool),
                    "has_image_2": tfds.features.Scalar(dtype=tf.bool),
                    "has_image_3": tfds.features.Scalar(dtype=tf.bool),
                    "has_image_0": tfds.features.Scalar(dtype=tf.bool),
                    "has_language": tfds.features.Scalar(dtype=tf.bool),
                    "file_path": tfds.features.Text(),
                    "episode_id": tfds.features.Scalar(dtype=tf.int32),
                },
            }),
            supervised_keys=None,
            homepage="",
            citation="",
        )

    def _split_generators(self, dl_manager):
        return {"train": self._generate_examples(COLLECT_DIRS)}

    def _generate_examples(self, collect_dirs):
        episode_id = 0
        for base_dir in collect_dirs:
            base_dir = base_dir.strip()
            samples_path = os.path.join(base_dir, "samples.json")
            if not os.path.exists(samples_path):
                print(f"  [skip] {samples_path} not found")
                continue

            with open(samples_path) as f:
                samples = json.load(f)

            # Group by pair_id, preserve step order
            episodes: dict = defaultdict(list)
            for s in samples:
                episodes[s["pair_id"]].append(s)
            for pid in episodes:
                episodes[pid].sort(key=lambda x: x["step"])

            for pid, steps in episodes.items():
                episode_steps = []
                for s in steps:
                    img1 = _load_image(base_dir, s["image"])
                    img2 = _load_image(base_dir, s["image_prev"])
                    img3 = _load_image(base_dir, s["image_first"])
                    action_vec = ACTION_DICT.get(s["action"], ACTION_DICT[0])

                    episode_steps.append({
                        "action": action_vec,
                        "history": s.get("history", ""),
                        "is_terminal": s["is_last"],
                        "is_last": s["is_last"],
                        "language_instruction": s["prompt"],
                        "observation": {
                            "image_1": img1,
                            "image_2": img2,
                            "image_3": img3,
                        },
                        "is_first": s["is_first"],
                        "discount": 1.0,
                        "reward": 0.0,
                    })

                yield f"vln_return/{episode_id}", {
                    "steps": episode_steps,
                    "episode_metadata": {
                        "has_image_1": True,
                        "has_image_2": True,
                        "has_image_3": True,
                        "has_image_0": False,
                        "has_language": True,
                        "file_path": base_dir,
                        "episode_id": episode_id,
                    },
                }
                episode_id += 1

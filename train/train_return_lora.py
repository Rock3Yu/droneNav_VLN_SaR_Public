#!/usr/bin/env python3
"""
Phase 5 draft: LoRA fine-tuning for return navigation from Part A samples.

This intentionally bypasses the older OpenFly FSDP training entry because that
entry expects the original .pt checkpoint format. This script loads the current
HuggingFace-style OpenFly-Agent weights and trains a PEFT LoRA adapter directly
from collect_part_a/collect_part_b samples.json.
"""

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

try:
    from peft import LoraConfig, get_peft_model
except ImportError as exc:
    raise ImportError("train_return_lora.py requires `pip install peft`.") from exc

sys.path.insert(0, os.path.dirname(__file__))
from extern.hf.configuration_prismatic import OpenFlyConfig
from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from model.action_tokenizer import ActionTokenizer
from model.prompt_llama2 import LLaMa2ChatPromptBuilder


AutoConfig.register("openvla", OpenFlyConfig)
AutoImageProcessor.register(OpenFlyConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenFlyConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenFlyConfig, OpenVLAForActionPrediction)


IGNORE_INDEX = -100

ACTION_VECTORS = {
    0: np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),  # stop
    1: np.array([0, 3, 0, 0, 0, 0, 0, 0], dtype=np.float32),  # forward 3m
    2: np.array([0, 0, 15, 0, 0, 0, 0, 0], dtype=np.float32),  # turn left
    3: np.array([0, 0, 0, 15, 0, 0, 0, 0], dtype=np.float32),  # turn right
    4: np.array([0, 0, 0, 0, 2, 0, 0, 0], dtype=np.float32),  # up
    5: np.array([0, 0, 0, 0, 0, 2, 0, 0], dtype=np.float32),  # down
    6: np.array([0, 0, 0, 0, 0, 0, 5, 0], dtype=np.float32),  # strafe left
    7: np.array([0, 0, 0, 0, 0, 0, 0, 5], dtype=np.float32),  # strafe right
    8: np.array([0, 6, 0, 0, 0, 0, 0, 0], dtype=np.float32),  # forward 6m
    9: np.array([0, 9, 0, 0, 0, 0, 0, 0], dtype=np.float32),  # forward 9m
}

RETURN_ACTION_Q01 = np.zeros(8, dtype=np.float32)
RETURN_ACTION_Q99 = np.array([1, 9, 15, 15, 2, 2, 5, 5], dtype=np.float32)


@dataclass
class Sample:
    prompt: str
    action: int
    image: str
    image_prev: str
    image_first: str


def parse_args():
    parser = argparse.ArgumentParser(description="Draft return LoRA trainer for OpenFly-Agent.")
    parser.add_argument("--samples_json", default="train/collect_out/part_a_10k_snapshot/samples.json")
    parser.add_argument("--collect_dir", default="train/collect_out/part_a_10k_snapshot")
    parser.add_argument("--model_path", default="train/weights/openfly-agent-7b")
    parser.add_argument("--output_dir", default="train/runs/return_lora_draft")
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--attn_implementation", default="eager",
                        choices=["eager", "flash_attention_2"])
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target module names.",
    )
    return parser.parse_args()


def load_samples(path: str, max_samples: int | None, shuffle: bool, seed: int) -> list[Sample]:
    with open(path) as f:
        rows = json.load(f)
    if shuffle:
        random.Random(seed).shuffle(rows)
    if max_samples is not None:
        rows = rows[:max_samples]
    return [
        Sample(
            prompt=row["prompt"],
            action=int(row["action"]),
            image=row["image"],
            image_prev=row["image_prev"],
            image_first=row["image_first"],
        )
        for row in rows
    ]


def normalize_return_action(action_id: int) -> np.ndarray:
    raw = ACTION_VECTORS.get(action_id, ACTION_VECTORS[0])
    denom = RETURN_ACTION_Q99 - RETURN_ACTION_Q01
    normalized = np.zeros_like(raw)
    valid = denom > 0
    normalized[valid] = 2.0 * (raw[valid] - RETURN_ACTION_Q01[valid]) / denom[valid] - 1.0
    normalized[~valid] = raw[~valid]
    return np.clip(normalized, -1.0, 1.0)


def build_training_text(prompt: str, normalized_action: np.ndarray, action_tokenizer: ActionTokenizer) -> str:
    prompt_builder = LLaMa2ChatPromptBuilder("prismatic")
    prompt_builder.add_turn("human", f"What action should the robot take to {prompt.lower()}?")
    prompt_builder.add_turn("gpt", action_tokenizer(normalized_action))
    return prompt_builder.get_prompt()


def load_images(collect_dir: str, sample: Sample) -> list[Image.Image]:
    images = []
    for rel_path in (sample.image, sample.image_prev, sample.image_first):
        path = os.path.join(collect_dir, rel_path)
        images.append(Image.open(path).convert("RGB"))
    return images


def iter_samples(samples: list[Sample]) -> Iterable[Sample]:
    while True:
        for sample in samples:
            yield sample


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def save_return_action_stats(output_dir: str):
    stats = {
        "vln_return": {
            "action": {
                "q01": RETURN_ACTION_Q01.tolist(),
                "q99": RETURN_ACTION_Q99.tolist(),
                "mask": [True] * 8,
            }
        }
    }
    with open(os.path.join(output_dir, "return_action_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this draft LoRA trainer.")

    os.makedirs(args.output_dir, exist_ok=True)
    torch_dtype = dtype_from_name(args.torch_dtype)
    device = torch.device("cuda:0")

    print(f"Loading samples from {args.samples_json}")
    samples = load_samples(args.samples_json, args.max_samples, args.shuffle, args.seed)
    print(f"Loaded {len(samples)} samples")

    print(f"Loading processor/model from {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path,
        attn_implementation=args.attn_implementation,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False

    target_modules = [name.strip() for name in args.target_modules.split(",") if name.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    action_tokenizer = ActionTokenizer(processor.tokenizer)
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)

    progress = tqdm(range(args.max_steps), desc="return-lora")
    sample_iter = iter_samples(samples)
    optimizer.zero_grad(set_to_none=True)

    for step in progress:
        total_loss = 0.0
        for _ in range(args.gradient_accumulation_steps):
            sample = next(sample_iter)
            normalized_action = normalize_return_action(sample.action)
            training_text = build_training_text(sample.prompt, normalized_action, action_tokenizer)
            images = load_images(args.collect_dir, sample)

            inputs = processor(training_text, images).to(device, dtype=torch_dtype)
            labels = inputs["input_ids"].clone()
            labels[:, :-9] = IGNORE_INDEX
            inputs["labels"] = labels

            outputs = model(**inputs)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            total_loss += float(loss.detach().cpu())

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        progress.set_postfix(loss=f"{total_loss:.4f}")

        global_step = step + 1
        if global_step % args.save_steps == 0 or global_step == args.max_steps:
            save_dir = os.path.join(args.output_dir, f"step-{global_step:06d}")
            os.makedirs(save_dir, exist_ok=True)
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            save_return_action_stats(save_dir)
            print(f"Saved adapter to {save_dir}")

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    save_return_action_stats(final_dir)
    print(f"Done. Final adapter saved to {final_dir}")


if __name__ == "__main__":
    main()

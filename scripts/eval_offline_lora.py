#!/usr/bin/env python3
"""
eval_offline_lora.py — offline (AirSim-free) LoRA checkpoint evaluation.

Loads images + GT actions collected by collect_eval_offline.py, runs the policy
(optionally with a LoRA adapter) on each sample, and reports:
  - mean cross-entropy loss on action tokens (same masking as training)
  - top-1 discrete action accuracy (greedy autoregressive prediction)
  - stop precision / recall
  - per-episode action accuracy

Each sample is processed twice per step:
  1. Forward with `labels[:, :-9] = IGNORE_INDEX` → outputs.loss (teacher-forced)
  2. predict_action on the prompt only → discrete action id (greedy decode)

Run a LoRA checkpoint:
    python scripts/eval_offline_lora.py \
        --eval_dir       train/eval_offline \
        --checkpoint_dir train/runs/return_lora_part_a_10k_3ep_flash/step-008500 \
        --out_dir        train/eval_offline_out/step-008500

Run the base model (no LoRA):
    python scripts/eval_offline_lora.py \
        --eval_dir train/eval_offline \
        --no_lora \
        --out_dir  train/eval_offline_out/base
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from eval import convert_to_action_id  # noqa: E402
from eval_sar import MODEL_PATH, _predict_policy_action, load_policy  # noqa: E402
from train_return_lora import (  # noqa: E402
    IGNORE_INDEX,
    build_training_text,
    normalize_return_action,
)
from model.action_tokenizer import ActionTokenizer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Offline LoRA checkpoint evaluation.")
    p.add_argument("--eval_dir", default="train/eval_offline",
                   help="Dir containing samples.json + images/")
    p.add_argument("--checkpoint_dir", default=None,
                   help="LoRA adapter dir. Omit (with --no_lora) for base model.")
    p.add_argument("--no_lora", action="store_true",
                   help="Eval base OpenFly-Agent without any LoRA adapter")
    p.add_argument("--model_path", default=MODEL_PATH)
    p.add_argument("--out_dir", required=True,
                   help="Where to write metrics.json + per_sample.json")
    p.add_argument("--max_samples", type=int, default=None,
                   help="Limit number of samples (smoke test)")
    return p.parse_args()


def _load_pil(eval_dir, rel_path):
    return Image.open(os.path.join(eval_dir, rel_path)).convert("RGB")


def main():
    args = parse_args()
    if args.no_lora and args.checkpoint_dir:
        raise ValueError("--no_lora and --checkpoint_dir are mutually exclusive")
    if not args.no_lora and not args.checkpoint_dir:
        raise ValueError("Must specify --checkpoint_dir or --no_lora")

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load samples ──────────────────────────────────────────────────────────
    samples_path = os.path.join(args.eval_dir, "samples.json")
    print(f"Loading samples from {samples_path}")
    with open(samples_path) as f:
        samples = json.load(f)
    if args.max_samples is not None:
        samples = samples[:args.max_samples]
    print(f"Loaded {len(samples)} samples")

    # ── Load model ────────────────────────────────────────────────────────────
    lora_path = None if args.no_lora else args.checkpoint_dir
    print(f"Loading policy (LoRA: {lora_path or 'NONE'})")
    policy, processor = load_policy(args.model_path, return_lora_path=lora_path)
    policy.eval()
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # For base, OpenFly's default action stats key is "vlnv1"; LoRA uses "vln_return".
    unnorm_key = "vlnv1" if args.no_lora else "vln_return"
    print(f"unnorm_key = {unnorm_key}")

    # ── Eval loop ─────────────────────────────────────────────────────────────
    per_sample = []
    total_loss = 0.0
    n_correct = 0
    n_total = 0
    stop_tp = stop_fp = stop_fn = stop_tn = 0
    per_episode = defaultdict(lambda: {"correct": 0, "total": 0})
    confusion = np.zeros((10, 10), dtype=int)  # rows = GT, cols = pred

    t0 = time.time()
    for s in tqdm(samples, desc="eval"):
        gt_action = int(s["action"])
        prompt = s["prompt"]
        pair_id = s["pair_id"]

        try:
            img      = _load_pil(args.eval_dir, s["image"])
            img_prev = _load_pil(args.eval_dir, s["image_prev"])
            img_first = _load_pil(args.eval_dir, s["image_first"])
        except FileNotFoundError as e:
            print(f"  skip {pair_id} step {s['step']}: {e}")
            continue
        images = [img, img_prev, img_first]

        # 1. Loss: build full text with GT action tokens, mask all but last 9
        norm_action = normalize_return_action(gt_action)
        full_text = build_training_text(prompt, norm_action, action_tokenizer)
        inputs_loss = processor(full_text, images).to("cuda:0", dtype=torch.bfloat16)
        labels = inputs_loss["input_ids"].clone()
        labels[:, :-9] = IGNORE_INDEX
        inputs_loss["labels"] = labels

        with torch.no_grad():
            outputs = policy(**inputs_loss)
            loss = float(outputs.loss.detach().cpu())

            # 2. Action prediction: prompt only, greedy decode via predict_action
            inputs_pred = processor(prompt, images).to("cuda:0", dtype=torch.bfloat16)
            pred_vec = _predict_policy_action(
                policy, **inputs_pred, unnorm_key=unnorm_key, do_sample=False,
            )
        pred_vec = pred_vec.round().astype(int)
        pred_action = convert_to_action_id(pred_vec)

        total_loss += loss
        n_total += 1
        if pred_action == gt_action:
            n_correct += 1
        confusion[gt_action, pred_action] += 1

        gt_stop = (gt_action == 0)
        pred_stop = (pred_action == 0)
        if gt_stop and pred_stop:           stop_tp += 1
        elif not gt_stop and pred_stop:     stop_fp += 1
        elif gt_stop and not pred_stop:     stop_fn += 1
        else:                               stop_tn += 1

        per_episode[pair_id]["total"] += 1
        if pred_action == gt_action:
            per_episode[pair_id]["correct"] += 1

        per_sample.append({
            "pair_id":     pair_id,
            "step":        s["step"],
            "gt_action":   gt_action,
            "pred_action": pred_action,
            "loss":        loss,
            "is_last":     s.get("is_last", False),
        })

    elapsed = time.time() - t0

    # ── Summarize ─────────────────────────────────────────────────────────────
    def _safe_div(a, b):
        return float(a) / b if b else 0.0

    mean_loss = _safe_div(total_loss, n_total)
    accuracy = _safe_div(n_correct, n_total)
    stop_prec = _safe_div(stop_tp, stop_tp + stop_fp)
    stop_rec = _safe_div(stop_tp, stop_tp + stop_fn)
    episode_accs = [
        v["correct"] / v["total"] for v in per_episode.values() if v["total"]
    ]
    mean_ep_acc = float(np.mean(episode_accs)) if episode_accs else 0.0

    metrics = {
        "eval_dir":       args.eval_dir,
        "checkpoint_dir": args.checkpoint_dir,
        "no_lora":        args.no_lora,
        "n_samples":      n_total,
        "n_episodes":     len(per_episode),
        "elapsed_sec":    elapsed,
        "mean_loss":      mean_loss,
        "action_accuracy": accuracy,
        "stop_precision": stop_prec,
        "stop_recall":    stop_rec,
        "mean_episode_accuracy": mean_ep_acc,
        "confusion":      confusion.tolist(),
        "action_counts":  {
            "gt":   confusion.sum(axis=1).tolist(),
            "pred": confusion.sum(axis=0).tolist(),
        },
    }

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out_dir, "per_sample.json"), "w") as f:
        json.dump(per_sample, f, indent=2)

    print()
    print(f"== Offline eval summary ({n_total} samples, {len(per_episode)} episodes, "
          f"{elapsed/60:.1f} min) ==")
    print(f"  mean loss:        {mean_loss:.4f}")
    print(f"  action accuracy:  {accuracy:.4f}")
    print(f"  stop precision:   {stop_prec:.4f}")
    print(f"  stop recall:      {stop_rec:.4f}")
    print(f"  mean ep accuracy: {mean_ep_acc:.4f}")
    print(f"  → {args.out_dir}/metrics.json")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()

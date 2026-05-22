#!/usr/bin/env python3
"""
Analyze Phase 4 Part A collection distribution.

Default behavior analyzes all obs-prompt samples from:
  train/collect_out/part_a/samples.json

It reports sample/episode coverage, action distribution, prompt/history stats,
config-index/type distribution, and image reference integrity.

Way to run:
    python scripts/analyze_part_a_distribution.py \
    --output train/collect_out/part_a/README.md
"""

import argparse
import contextlib
import io
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any


ACTION_NAMES = {
    0: "stop",
    1: "forward_3",
    2: "turn_left",
    3: "turn_right",
    4: "up",
    5: "down",
    6: "strafe_left",
    7: "strafe_right",
    8: "forward_6",
    9: "forward_9",
}

ACTION_GROUPS = {
    0: "stop",
    1: "forward",
    2: "turn",
    3: "turn",
    4: "vertical",
    5: "vertical",
    6: "strafe",
    7: "strafe",
    8: "forward",
    9: "forward",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze obs-prompt samples from Phase 4 Part A output."
    )
    parser.add_argument(
        "--samples_json",
        default="train/collect_out/part_a/samples.json",
        help="Path to Part A samples.json",
    )
    parser.add_argument(
        "--out_dir",
        default="train/collect_out/part_a",
        help="Part A output dir used to resolve relative image paths",
    )
    parser.add_argument(
        "--config",
        default="configs/train_sar_airsim16.json",
        help="Optional SAR train config for pair_id index/type distribution",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Analyze first N obs-prompt samples, not trajectories. Defaults to all samples.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Number of top rows to print for long-tail counters",
    )
    parser.add_argument(
        "--no_image_check",
        action="store_true",
        help="Skip checking referenced image files exist",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the report, for example train/collect_out/part_a/README.md",
    )
    return parser.parse_args()


def pct(count: int, total: int) -> str:
    return "0.00%" if total == 0 else f"{count / total * 100:.2f}%"


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def describe_ints(values: list[int]) -> str:
    if not values:
        return "n=0"
    return (
        f"n={len(values)} min={min(values)} mean={statistics.mean(values):.2f} "
        f"median={statistics.median(values):.2f} p90={percentile(values, 0.90):.2f} "
        f"p95={percentile(values, 0.95):.2f} max={max(values)}"
    )


def print_counter(title: str, counter: Counter, total: int, top_k: int):
    print(f"\n{title}")
    if not counter:
        print("  (empty)")
        return
    width = max(len(str(k)) for k in counter.keys())
    for key, count in counter.most_common(top_k):
        print(f"  {str(key):<{width}}  {count:>6}  {pct(count, total)}")
    omitted = len(counter) - top_k
    if omitted > 0:
        print(f"  ... {omitted} more")


def load_config_meta(config_path: str) -> dict[str, dict[str, Any]]:
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path) as f:
        episodes = json.load(f)

    meta = {}
    for idx, item in enumerate(episodes):
        pair_id = item.get("pair_id")
        if not pair_id:
            continue
        image_path = item.get("image_path", "")
        route_type = "unknown"
        parts = image_path.split("/")
        if "astar_data" in parts:
            route_i = parts.index("astar_data") + 1
            if route_i < len(parts):
                route_type = parts[route_i]
        meta[pair_id] = {
            "config_index": idx,
            "route_type": route_type,
            "image_path": image_path,
        }
    return meta


def route_bucket(index: int, bucket_size: int = 500) -> str:
    start = index // bucket_size * bucket_size
    end = start + bucket_size - 1
    return f"{start:04d}-{end:04d}"


def extract_landmarks(prompt: str) -> list[str]:
    landmarks = []
    for match in re.finditer(r"(?:Behind you|left-side|right-side): ([^,;.]+)", prompt):
        value = match.group(1).strip()
        if value:
            landmarks.append(value)
    return landmarks


def main(args=None):
    if args is None:
        args = parse_args()
    with open(args.samples_json) as f:
        all_samples = json.load(f)

    analyzed = all_samples if args.limit is None else all_samples[: args.limit]
    pair_to_samples = defaultdict(list)
    for sample in analyzed:
        pair_to_samples[sample.get("pair_id", "")].append(sample)

    config_meta = load_config_meta(args.config)

    action_counter = Counter()
    action_group_counter = Counter()
    first_action_counter = Counter()
    last_action_counter = Counter()
    route_type_by_sample = Counter()
    route_type_by_episode = Counter()
    index_bucket_by_episode = Counter()
    prompt_counter = Counter()
    history_counter = Counter()
    landmark_counter = Counter()
    image_counter = Counter()

    missing_images = Counter()
    checked_image_refs = 0
    bad_prompt_pairs = []
    inconsistent_prompt_pairs = []
    inconsistent_history_pairs = []
    step_lengths = []
    config_indices = []
    partial_pairs = []

    for sample in analyzed:
        action = sample.get("action")
        action_counter[action] += 1
        action_group_counter[ACTION_GROUPS.get(action, "unknown")] += 1

        prompt = sample.get("prompt", "")
        history = sample.get("history", "")
        prompt_counter[prompt] += 1
        history_counter[history] += 1
        landmark_counter.update(extract_landmarks(prompt))
        if sample.get("image"):
            image_counter[sample["image"]] += 1

        if ". Search-ordered history: " not in prompt:
            bad_prompt_pairs.append((sample.get("pair_id"), sample.get("step")))

        pair_id = sample.get("pair_id")
        meta = config_meta.get(pair_id)
        if meta:
            route_type_by_sample[meta["route_type"]] += 1

        if not args.no_image_check:
            for key in ("image", "image_prev", "image_first"):
                rel_path = sample.get(key)
                if not rel_path:
                    missing_images[key] += 1
                    continue
                checked_image_refs += 1
                path = os.path.join(args.out_dir, rel_path)
                if not os.path.exists(path):
                    missing_images[key] += 1

    for pair_id, samples in pair_to_samples.items():
        samples_sorted = sorted(samples, key=lambda s: s.get("step", -1))
        steps = [s.get("step") for s in samples_sorted]
        step_lengths.append(len(samples_sorted))

        first_action_counter[samples_sorted[0].get("action")] += 1
        last_action_counter[samples_sorted[-1].get("action")] += 1

        prompts = {s.get("prompt", "") for s in samples_sorted}
        histories = {s.get("history", "") for s in samples_sorted}
        if len(prompts) > 1:
            inconsistent_prompt_pairs.append(pair_id)
        if len(histories) > 1:
            inconsistent_history_pairs.append(pair_id)

        has_first = any(s.get("is_first") for s in samples_sorted)
        has_last = any(s.get("is_last") for s in samples_sorted)
        continuous = steps == list(range(min(steps), max(steps) + 1)) if steps else False
        starts_at_zero = bool(steps) and min(steps) == 0
        if not (has_first and has_last and continuous and starts_at_zero):
            partial_pairs.append(pair_id)

        meta = config_meta.get(pair_id)
        if meta:
            route_type_by_episode[meta["route_type"]] += 1
            index_bucket_by_episode[route_bucket(meta["config_index"])] += 1
            config_indices.append(meta["config_index"])

    print("# Part A Distribution Report")
    print(f"samples_json: {args.samples_json}")
    print(f"requested_limit: {'all' if args.limit is None else args.limit}")
    print(f"loaded_samples: {len(all_samples)}")
    print(f"analyzed_samples: {len(analyzed)}")
    print(f"analyzed_episodes: {len(pair_to_samples)}")
    print(f"complete_episodes_in_slice: {len(pair_to_samples) - len(partial_pairs)}")
    print(f"partial_episodes_in_slice: {len(partial_pairs)}")

    if config_indices:
        print(
            f"config_index_span: min={min(config_indices)} max={max(config_indices)} "
            f"mean={statistics.mean(config_indices):.1f}"
        )

    print(f"\nSamples per episode in analyzed slice: {describe_ints(step_lengths)}")

    print_counter("Action distribution by sample", action_counter, len(analyzed), args.top_k)
    print_counter("Action group distribution by sample", action_group_counter, len(analyzed), args.top_k)
    print_counter("First action distribution by episode", first_action_counter, len(pair_to_samples), args.top_k)
    print_counter("Last action distribution by episode", last_action_counter, len(pair_to_samples), args.top_k)

    print_counter("Route type distribution by sample", route_type_by_sample, len(analyzed), args.top_k)
    print_counter("Route type distribution by episode", route_type_by_episode, len(pair_to_samples), args.top_k)
    print_counter("Config index bucket distribution by episode", index_bucket_by_episode, len(pair_to_samples), args.top_k)

    prompt_lengths = [len(s.get("prompt", "")) for s in analyzed]
    history_lengths = [len(s.get("history", "")) for s in analyzed]
    print(f"\nPrompt char length: {describe_ints(prompt_lengths)}")
    print(f"History char length: {describe_ints(history_lengths)}")
    print(f"unique_prompts: {len(prompt_counter)}")
    print(f"unique_histories: {len(history_counter)}")
    print(f"unique_current_images: {len(image_counter)}")
    print(f"duplicate_current_image_refs: {sum(c - 1 for c in image_counter.values() if c > 1)}")
    print(f"pairs_with_inconsistent_prompt: {len(inconsistent_prompt_pairs)}")
    print(f"pairs_with_inconsistent_history: {len(inconsistent_history_pairs)}")
    print(f"prompt_missing_sentence_boundary_history: {len(bad_prompt_pairs)}")

    print_counter("Top histories by sample", history_counter, len(analyzed), min(args.top_k, 10))
    print_counter("Top landmark phrases in prompts", landmark_counter, sum(landmark_counter.values()), args.top_k)

    if not args.no_image_check:
        image_dir = os.path.join(args.out_dir, "images")
        png_count = 0
        if os.path.isdir(image_dir):
            png_count = sum(1 for name in os.listdir(image_dir) if name.endswith(".png"))
        print("\nImage reference check")
        print(f"  png_files_in_dir: {png_count}")
        print(f"  checked_refs: {checked_image_refs}")
        print(f"  missing_refs: {sum(missing_images.values())}")
        for key, count in sorted(missing_images.items()):
            print(f"  {key}: {count}")

    if partial_pairs:
        preview = ", ".join(partial_pairs[: args.top_k])
        print(f"\nPartial episode ids in slice: {preview}")
    if inconsistent_prompt_pairs:
        preview = ", ".join(inconsistent_prompt_pairs[: args.top_k])
        print(f"Inconsistent prompt episode ids: {preview}")
    if inconsistent_history_pairs:
        preview = ", ".join(inconsistent_history_pairs[: args.top_k])
        print(f"Inconsistent history episode ids: {preview}")
    if bad_prompt_pairs:
        preview = ", ".join(f"{p}:{s}" for p, s in bad_prompt_pairs[: args.top_k])
        print(f"Prompt format problem examples: {preview}")


if __name__ == "__main__":
    parsed_args = parse_args()
    if parsed_args.output:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(parsed_args)
        command = "python " + " ".join(sys.argv)
        report = (
            "# Part A Collection Analysis\n\n"
            f"Generated by: `scripts/analyze_part_a_distribution.py`\n\n"
            "Command:\n\n"
            "```bash\n"
            f"{command}\n"
            "```\n\n"
            + buffer.getvalue()
        )
        output_dir = os.path.dirname(parsed_args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(parsed_args.output, "w") as f:
            f.write(report)
        print(report, end="")
    else:
        main(parsed_args)

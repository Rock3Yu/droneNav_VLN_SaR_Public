#!/usr/bin/env python3
"""
collect_eval_offline.py — collect offline eval data (images + GT actions).

Thin wrapper around scripts/collect_part_a.py with eval defaults:
  --config  configs/eval_sar_test.json
  --out_dir train/eval_offline

Same pipeline (replay search → landmark memory + BLIP2 captions → replay return
→ save 224x224 images + GT actions). Resume logic and atomic JSON save are
inherited; no need to pass --shuffle / --samples for the full 240 episodes.

Run from project root:
    python scripts/collect_eval_offline.py
"""
import os
import sys

# Insert defaults; user-supplied flags later in argv override via argparse "last wins".
_DEFAULTS = [
    "--config", "configs/eval_sar_test.json",
    "--out_dir", "train/eval_offline",
]
sys.argv = [sys.argv[0]] + _DEFAULTS + sys.argv[1:]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_part_a import main  # noqa: E402

if __name__ == "__main__":
    main()

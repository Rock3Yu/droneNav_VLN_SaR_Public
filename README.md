# Vision-and-Language Navigation for Autonomous Drone Search-and-Return in Urban Environments

**Kunyi Yu** — M.S. Computer Science, University of California, Riverside, June 2026  
Advisor: Professor Jiachen Li

[[Project Page](https://sar.rock3yu.com)] [[Dataset](https://huggingface.co/datasets/rockyu33/sar-drone-vln-3k)]

---

## Overview

This repository contains the code for my M.S. thesis, which extends [OpenFly-Agent](https://github.com/SHAILAB-IPEC/OpenFly-Platform) with a **search-and-return** capability. A drone follows a natural-language instruction to a target (*search phase*), then autonomously navigates back to its starting point (*return phase*) using only observations collected during the search.

**To our knowledge, this is the first work to explicitly model the return phase as a separate component in language-guided aerial navigation.**

### Key Contributions

| Component | File |
|---|---|
| Return Trigger | `train/return_signal.py` |
| Landmark Memory | `train/landmark_memory.py` |
| Return LoRA | `train/train_return_lora.py` |
| SAR Evaluator | `train/eval_sar.py` |
| Dataset Builder | `train/dataset_builder/vln_return/` |

---

## Installation

### Prerequisites

- Linux (Ubuntu 22.04 recommended)
- Python 3.10, CUDA
- ROS2 Humble (for toolchain only; not required for training/eval)

### Python Environment

```bash
conda create -n openfly python=3.10 -y
conda activate openfly
pip install -r requirements.txt
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation

# Install dlimp (RLDS loader)
git clone https://github.com/kvablack/dlimp && cd dlimp && pip install -e . && cd ..
```

### (Optional) ROS2 Toolchain

Only needed for point-cloud / trajectory generation from the simulator. Build in a **clean shell without conda active**:

```bash
source /opt/ros/humble/setup.bash
cd tool_ws
colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
```

---

## Quick Start

### Run SAR Evaluation

```bash
conda activate openfly

# Baseline: search only (no return module)
python train/eval_sar.py \
    --model_path IPEC-COMMUNITY/openfly-agent-7b \
    --config configs/eval_sar_test.json \
    --mode baseline

# With landmark memory (BLIP2 captions → return instruction)
python train/eval_sar.py \
    --model_path IPEC-COMMUNITY/openfly-agent-7b \
    --config configs/eval_sar_test.json \
    --mode vllm

# With landmark memory + LoRA return adapter
python train/eval_sar.py \
    --model_path IPEC-COMMUNITY/openfly-agent-7b \
    --lora_path <path/to/return-lora> \
    --config configs/eval_sar_test.json \
    --mode vllm_lora
```

### Train Return LoRA

```bash
python train/train_return_lora.py \
    --model_path IPEC-COMMUNITY/openfly-agent-7b \
    --data_dir <TFDS_DATA_DIR> \
    --output_dir <output_dir>
```

---

## License

See [LICENSE](LICENSE).

# TRON2 Fast-RUA

**English** · [简体中文](README.zh-CN.md) · [Isaac cabinet transfer](#cabinet-to-table-in-isaac-sim) · [Gripper preview](#oem-gripper-preview) · [Dynamic pickup](#controller-driven-pickup) · [Model-driven pick and place](#model-driven-pick-and-place) · [Pickup trials](#two-turn-pickup) · [Fast-RUA setup](#installation)

This fork connects [Fast-RUA](https://github.com/roboterax/Fast-RUA) to the TRON2 dual-arm robot in simulation. Use the MuJoCo preview to check a pose or an API call. Use the RoboDojo experiment to measure a pickup with a parallel gripper.

## Cabinet to table in Isaac Sim

### One instruction and unannotated camera frames

**The [D405 rerun](docs/tron2/single-task-d405.json) did not extract the 500 g part.** With both LimX camera housings and brackets installed, the same sampling setup produced 12 gripper commands and two wrist-image targets. Both targets landed on the cabinet and failed motion checks. There was no base command. [PhysX](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task-d405.json) recorded 0 mm lift. Use [matching camera calibration](docs/tron2/single-task.md#running-an-episode) on both hosts.

**The 500 g part stayed in the cabinet in the three earlier trials.** [Fast-RUA-4B-SFT received one task sentence](docs/tron2/single-task.md) and the original head and wrist images. Free decoding produced a written plan. With a fixed motor format and full history, it requested left gripper closure 14 times. Sampling from the latest view produced 11 gripper commands and three infeasible arm targets. None of the three trials produced a base command. [All 29 model calls](docs/tron2/single-task-run.json) match the [independent PhysX records](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task.json) by trace digest.

### Earlier transfer with geometric guidance

The earlier client supplied feasible actions, their predicted effects and the desired displacement in every distance question.

**Fast-RUA-4B-SFT** uses native Isaac head and wrist images, depth measurements and robot feedback to select the part, angled grasp, chassis motion and landing area. The Harness checks reachability, rail clearance and finger loads. The model chooses among feasible poses and discrete travel distances without a fixed action sequence or supplied table coordinates.

Start PhysX and RTX with the [Mani-Sim camera guide](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md), then follow the [client instructions](docs/tron2/native-cabinet.md) for `rua_harness.benches.tron2.native_cabinet`. The official V2.8.7 controller drives the arms. Mani-Sim controls the wheels, lift and fingers.

The [fourth trial](docs/tron2/native-cabinet-run.json) recorded 23 model calls and 12 action decisions. The model chose 50° pitch and −55° yaw to extract a **500 g** part with the left gripper. After two leftward moves it selected a new landing area and requested a 153 mm correction to the right. The Harness rejected an early `FINISH` while the gripper still held the part. The model chose to release on the next observation. [Independent physics checks](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/native-cabinet.json) confirmed **1.108 s** of stable placement.

The first three development attempts did not complete the task. All four used the same sampled table position, an open cabinet, a fixed head and a translating base. This result covers one simulated layout.

## OEM gripper preview

The [TRON2 Harness](harness/src/rua_harness/benches/tron2) uses the [six-chapter prompt](harness/prompts/tron2), three RGB-D cameras and the four-bar grippers from [TRON2-Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/tree/main). It follows the [deployment interface](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0). Positions are in metres in `base_Link`. The grasp point is 30 mm along the SDK TCP's local negative Z axis.

Run from this repository's root on macOS or Linux with Python 3.12. The first three commands prepare fresh sibling checkouts. Skip them if you already have matching versions. The mesh installer downloads the external assets.

```bash
git clone https://github.com/zengxiong111/tron2-mani-sim.git ../tron2-mani-sim
git clone https://github.com/bcTiann/Fast-RUA-TRON2.git ../Fast-RUA-TRON2
git -C ../Fast-RUA-TRON2 checkout 67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0
python3.12 -m venv .venvs/tron2
source .venvs/tron2/bin/activate
python -m pip install -r harness/requirements-tron2.txt
python ../Fast-RUA-TRON2/harness/scripts/tron2/fetch_mujoco_assets.py
export TRON2_OEM_ROOT="$PWD/../Fast-RUA-TRON2/harness/src/rua_harness/assets/tron2/DACH_TRON2A"
export PYTHONPATH="$PWD/harness/src:$PWD/../tron2-mani-sim"
python -m rua_harness.benches.tron2 --smoke --out results/tron2-oem
```

Check `smoke_passed` in the run's `result.json` and inspect `frames/`. The fixed test locates two blocks, closes and opens a gripper, moves both hands 10 cm above the blocks and returns home. It runs without an LLM, a controller VM or robot hardware. The blocks are fixed. This checks kinematics only. It cannot establish grasp force or pickup success.

[Harness setup and Linux model runs (Chinese)](docs/tron2/harness.zh-CN.md) · [Interface comparison (Chinese)](docs/tron2/alignment.zh-CN.md)

### Head and wrist cameras

The three RGB-D views accept the [deployment calibration bundle](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/calibration.py). Set `TRON2_CAMERA_BUNDLE` to `calibration_bundle.json` and keep the original intrinsic and extrinsic JSON files beside it. Calibration data stays outside Git. After explicit selection, discovery checks the default path below and then `~/.local/share/tron2/active/sp_vision/data/final_calibration_20261209/calibration_bundle.json`. Missing automatic paths select nominal geometry. Invalid explicit paths fail. Set `TRON2_CAMERA_BUNDLE=nominal` for the previous views.

`head`, `left_wrist` and `right_wrist` follow the head pitch and two wrist roll links. Poses use exposure-time joints and calibration offsets. Rectified frames use color-camera intrinsics and optical Z depth in metres. Optical axes point right, down and forward. The simulated DAM shares DACH upper-body mounts and uses the moving `base_Link` transform. A different physical unit needs its own calibration.

```bash
export TRON2_CAMERA_BUNDLE="$HOME/tron2_camera_calibration/sp_vision/data/final_calibration_20261209/calibration_bundle.json"
python -m rua_harness.benches.tron2 --smoke --camera-bundle "$TRON2_CAMERA_BUNDLE" --out results/cameras
```

Check the source and bundle fingerprint in `camera_profile.json` and exposure poses in `events.jsonl`.

## Controller-driven pickup

After the preview setup, prepare the [V2.8.7 guest and model](https://github.com/zengxiong111/tron2-mani-sim/blob/main/README.md#ubuntu-quick-start) through `runtime/prepare.py`. Use matching checkouts with `tron2_sim/oem_runtime.py`. The [dynamic backend](harness/src/rua_harness/benches/tron2/dynamic.py) starts its own QEMU guest. On Apple Silicon set `export USE_HVF=1`. For headless Linux with EGL set `export MUJOCO_GL=egl`.

```bash
export TRON2_RUNTIME="$PWD/../tron2-mani-sim/runtime"
python -m rua_harness.benches.tron2 --pickup --out results/oem
python -m rua_harness.benches.tron2 --pickup --open-gripper --out results/oem
python -m rua_harness.benches.tron2 --pick-place --out results/oem
```

The [fixed RGB-D policy](harness/src/rua_harness/benches/tron2/pickup.py) goes through the Harness robot proxy. It starts near Prepare and uses the Arm plugin to drive 14 joints. Simulated gripper motors close the four-bar jaws on a free 40 mm, 50 g cube. Pickup requires at least 60 mm of lift and uninterrupted contact on both left jaws for the final 0.5 s. The open control must leave the cube on the table. The last run carries the cube 80 mm along +Y, releases it and retracts.

Inspect `result.json`, `trace.json` and `frames/`. For the open control expect `success=false` and `check_passed=true`. These scripted runs need no LLM. Use `--dynamic` with `--script` or `--api-base` on Linux to run the dynamic six-chapter pickup task. The gripper torque and friction settings are simulation assumptions. See the [run notes and limits (Chinese)](docs/tron2/harness.zh-CN.md#原厂控制器闭环抓取).

[Controller trial records](validation/tron2/oem/) · [Left wrist during lift](validation/tron2/oem/lift_left_wrist.jpg) · [Head camera after release](validation/tron2/oem/settle_head.jpg)

## Model-driven pick and place

Complete the controller setup above. In a second terminal, set `weights` to your local checkpoint directory and start a llama.cpp server with multimodal and GBNF support.

```bash
weights=/path/to/Fast-RUA-4B-SFT
model=Fast-RUA-4B-SFT
llama-server --offline --host 127.0.0.1 --port 18187 --alias "$model" \
  --model "$weights/$model-Q8_0.gguf" --mmproj "$weights/mmproj-$model-F16.gguf" \
  --chat-template-file "$weights/chat_template.jinja" --threads 4 --ctx-size 16384 \
  --parallel 1 --reasoning off --skip-chat-parsing
```

Run this in the terminal configured for simulation.

```bash
python -m rua_harness.benches.tron2 --agent --max-turns 14 --out results/agent
```

Fast-RUA identifies the red cube in the head image and selects one action per turn from wrist RGB, pose, finger feedback and action history. The Harness proposes two saturated objects, projects the chosen pixel using depth and supplies grasp poses and an 80 mm transfer offset. This mode is specific to the two-block scene and executes no generated Python. Review `transcript.json` and `pictures/` for model inputs and outputs. The [judge](harness/src/rua_harness/benches/tron2/judge.py) scores continuous grip, lift, transport, release, settling and retreat from `trace.json` and `final.json`.

### DAM mobile manipulator

Keep the model service, OEM grasper meshes and V2.8.7 guest configured above. Use a Mani-Sim checkout with `tron2_sim/oem_mobile.py`. Fetch the [DAM description](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DAM_TRON2A) below or skip the Git steps and set `DAM_XML="$TRON2_RUNTIME/build/DAM_TRON2A/xml/robot.xml"` for the matching firmware assets.

```bash
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-robot-description
git -C ../tron2-robot-description checkout 0b68a827353edadec31fcbc06a6c731310654a45
export DAM_XML="$PWD/../tron2-robot-description/tron2a/DAM_TRON2A/xml/robot.xml"
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --max-turns 14 --out results/mobile
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --mirror --max-turns 14 --out results/mobile
```

Start 16 cm behind the work position. Fast-RUA chooses forward, backward or stop from head RGB and measured depth. The Harness computes travel and slide targets. Mani-Sim drives and brakes the chassis. A fresh red cube selection determines the arm. The default trial transfers 8 cm along +Y with the left arm. `--mirror` swaps the blocks and tests the right arm along −Y. Each trial uses one hand after a straight approach to a fixed workbench. Inspect `evaluation.mobile` in `result.json`, world-frame placement error and the decisions in `transcript.json`.

### Cabinet extraction

The command below runs the 260 g MuJoCo extraction example. For the 500 g full-body transfer use the [native Isaac camera client](#cabinet-to-table-in-isaac-sim).

Use the DAM, camera and model setup above. The guard starts open. One of five fixtures holds a free stepped puck. Defaults of 68 mm upper diameter, 34 mm height, 260 g mass and 0.6 friction are assumptions. The model selects a bay and subsequent actions. Depth localizes the visible disk. The trial ends holding the part outside the cabinet and checks grip, height and clearance.

```bash
python -m rua_harness.benches.tron2.cabinet --dam-xml "$DAM_XML" --diameter 68 --height 34 --mass 260 --friction 0.6 --out results/cabinet
```

[Trial results and limitations (Chinese)](docs/tron2/cabinet.zh-CN.md)

The [live Isaac Sim cabinet client](docs/tron2/isaac-cabinet.md) uses a 500 g puck with a friction coefficient of 0.25.
The [angled pickup and placement baseline](docs/tron2/angled-cabinet.md) uses a fixed table and action prerequisites.

## Two-turn pickup

In one RoboDojo episode, Fast-RUA first decides whether to close the fingers around the scissors. A fresh image and measured finger travel inform the second decision to lift or abort. The gripper starts aligned and the lift path is fixed.

[![A calibrated RGB-D point informs the first gripper decision. A fresh frame and finger travel inform a second decision to lift or abort.](docs/tron2/turns.svg)](docs/tron2/turns.svg)

[Setup (Chinese)](TRON2.zh-CN.md) · [RGB-D and SAM3 trials (Chinese)](VISION.zh-CN.md) · [Two-turn results (Chinese)](TURNS.zh-CN.md) · [Client](src/fast_rua/envs/tron2/guided.py) · [Host](src/fast_rua/envs/tron2/multiturn.py) · [Single-action baseline](docs/tron2/architecture.svg) · [RoboDojo architecture](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/docs/tron2/architecture.svg)

---

<div align="center">

## <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA: Post-Training a Real-Time Robot-Use Agent

The following sections cover the upstream [Fast-RUA project](https://github.com/roboterax/Fast-RUA) and its **[paper](https://arxiv.org/abs/2612.06021)**.

<a href="https://arxiv.org/abs/2612.06021"><img src="assets/badges/arxiv.svg" height="22" alt="arXiv: 2612.06021" /></a>
<a href="https://roboterax.github.io/Fast-RUA/"><img src="assets/badges/project-page.svg" height="22" alt="Project Page" /></a>
<a href="https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935"><img src="assets/badges/huggingface.svg" height="22" alt="Hugging Face" /></a>
<a href="https://www.modelscope.cn/collections/haodong123/Fast-RUA"><img src="assets/badges/modelscope.svg" height="22" alt="ModelScope" /></a>
<a href="https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5"><img src="assets/badges/wechat.svg" height="22" alt="Join Fast-RUA WeChat Group 5" /></a>

</div>

## Upstream news

- **[2026-12-13]** We updated **Fast-RUA-SFT-Action-Reasoning** with improved data quality. Available on [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) and [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning).
- **[2026-12-11]** We added a [guide for integrating new robot hardware with Fast-RUA](docs/real_robot_adaptation.md), covering single- and dual-arm setups, camera calibration, and a staged workflow for building adapters with coding agents and validating them on your own hardware.

<!--
- **[2026-12-10]** We released **Fast-RUA-SFT-Action-Reasoning**, a new simulation Action SFT dataset with concise reasoning before tool calls, on [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) and [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning).
- **[2026-12-09] [Important Notice — Please `git pull`]** We unified `examples/eval/` and `serving/` into one-command **3D `rua_harness`** evaluation scripts with **non-thinking mode** (`enable_thinking=false`) and **DFlash2 speculative decoding** (`SPEC_METHOD=dflash`) enabled by default. **If you cloned the repo before commit [`351192a`](https://github.com/roboterax/Fast-RUA/commit/351192a) (Dec 9, 2026), please run `git pull`** — earlier README evaluation commands were already valid, whereas the older standalone `examples/eval/` scripts were separate Ray/veRL cluster recipes (`enable_thinking=true`, without DFlash2) that could be confused with the 3D `rua_harness` workflow and run much slower.
- **[2026-12-09]** We released the 50:50 VQA co-training teacher dataset **Fast-RUA-SFT-VQA** (`100,722` thinking-mode VQA turns filtered to `<= 8,192` answer tokens from FineVision & LLaVA-OneVision-1.5) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA).
- **[2026-12-07]** We released the simulation Action SFT dataset **Fast-RUA-SFT-Action** (33,932 train + 255 val concise decision turns across LIBERO/LIBERO-PRO, RoboCasa, RoboTwin 2.0, and RoboDojo) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action), along with the unified episode-to-SFT exporter (`sft/scripts/export_episodes_to_sft.py`).
- **[2026-12-07]** We released **Fast-RUA-Qwen4-35B-A3B-SFT** on [Hugging Face](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and [ModelScope](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT), with a higher RoboLab success rate and less than half the median inference latency of **Fast-RUA-27B-SFT**.
- **[2026-12-05]** We open-sourced the full Fast-RUA training/inference codebase and released all 5 model checkpoints (**27B-RL**, **27B-Real**, **27B-SFT**, **9B-SFT**, **4B-SFT**) on [Hugging Face](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935) and [ModelScope](https://www.modelscope.cn/collections/haodong123/Fast-RUA).
- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2612.06021) and [project page](https://roboterax.github.io/Fast-RUA/) are now available.
-->

## Overview

> [!IMPORTANT]
> **🤖 TL;DR — Build Your Own RUA**
>
> Fast-RUA is a **fully open-source pipeline** that helps you build your own robot-use agent (RUA), **deploy it locally**, and **run it in real time!**
>
> **What this repo contains:**
>
> - **[GPT teacher trajectories](#datasets):** All GPT-generated teacher trajectories used for training.
> - **[General VQA data](#datasets):** General-purpose VQA data for co-training.
> - **[Harness](harness/):** A unified harness with code-as-action and 3D perception tools.
> - **[SFT](sft/) + [RL](rl/) code:** The complete supervised fine-tuning and online reinforcement learning codebase.
> - **[Model checkpoints](#model-checkpoints):** SFT checkpoints at multiple model sizes, plus RL and real-robot checkpoints.
>
> **Recommended Minimum Computational Resources:**
>
> - **Inference:** RTX 4090 / 5090.
> - **Post-training:**
>   - **Qwen 4B / 9B models:** 2–4 nodes A100 GPUs.
>   - **Qwen 27B models:** 2–4 nodes H100 GPUs.

**TL;DR — Method & Results:** Built on **Qwen3.8-27B**, Fast-RUA combines **3D perception**, **SFT on concise expert traces**, and **simulation RL** to enable **sub-second tool calls**, **efficient post-training**, and **zero-shot transfer** to unseen simulation tasks and long-horizon real-world tasks.

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA overview: simulation post-training, efficient robot-use decisions, and transfer to a physical robot." width="75%"></a>
</p>

See the [project page](https://roboterax.github.io/Fast-RUA/) for the method, experiments, and robot demonstrations.

## Installation

Fast-RUA separates its runtimes cleanly into modular environments (using a PEAR-style `scripts/install.sh` pinned installer under a shared `WORK_DIR`, plus standalone benchmark setup scripts under `harness/scripts/setup/`):

```bash
# 1. 3D perception & control harness (+ SAM3 service)
pip install -r harness/requirements.txt

# 2. RL training, vLLM serving & pinned simulator runtimes (brings its own uv + micromamba)
export WORK_DIR=/path/to/fast-rua-work
bash scripts/install.sh libero_run    # verl + LIBERO + GPU verification (or: verl, server, robolab, robodojo)

# 3. Optional standalone benchmark venvs for 3D rua_harness evaluation (creates harness/.venvs/bench-*)
bash harness/scripts/setup/setup_libero.sh
bash harness/scripts/setup/setup_robocasa.sh
bash harness/scripts/setup/setup_robotwin.sh
```

See [`docs/getting_started/installation.md`](docs/getting_started/installation.md) for the full target table (`verl`, `server`, `robolab`, `robodojo`, `evalscope`, `rua_harness_host`, etc.), CPU-node build instructions, SFT / DFlash2 serving requirements, and [`harness/config/env.example.sh`](harness/config/env.example.sh) environment variables.

## Quick Start

[All model checkpoints](#model-checkpoints) · [All datasets](#datasets) · [Detailed setup](docs/getting_started/quickstart.md)

### 1. LIBERO Evaluation

Download: [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) · [SAM3](https://huggingface.co/facebook/sam3) · [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). Use the local paths in the command below.

Run a LIBERO episode with local serving ([configuration and multi-node evaluation](docs/getting_started/quickstart.md#libero-evaluation)):

```bash
# One-click single-node evaluation via 3D rua_harness (add MODE=batch for full sweeps)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh
```

### 2. RoboLab-120 & Multi-Simulator Evaluation

Reuse the [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL), [SAM3](https://huggingface.co/facebook/sam3), and [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) checkpoints from the LIBERO example.

Evaluate zero-shot transfer on **[RoboLab](https://github.com/NVlabs/RoboLab)-120** ([configuration and batch runs](docs/getting_started/quickstart.md#robolab-120-evaluation)):

```bash
# Run a single RoboLab episode
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
WORK_DIR=/path/to/fast-rua-work \
TASK=AnimalsInBinTask SEED=0 \
  bash examples/eval/eval_robolab.sh
```

For **RoboTwin 2.0**, **RoboCasa**, and **RoboDojo**, see the [benchmark guide](docs/getting_started/quickstart.md#other-simulation-benchmarks).

### 3. Real-Robot Testing (Franka FR3)

Download: [Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) · [SAM3](https://huggingface.co/facebook/sam3) · [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).

Test Fast-RUA on **Franka FR3 + Robotiq 2F-85** ([setup and calibration](docs/real_robot.md)):

```bash
# 1) Read-only camera & safety check (default; no robot motion)
ROBOT_CONFIG=harness/config/fr3.local.json \
  bash examples/eval/eval_franka_real.sh

# 2) Run a task (press 'q' or Ctrl+C to stop)
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math \
TASK="Solve the equation on the whiteboard and write the answer." \
  bash examples/eval/eval_franka_real.sh
```

See the [deployment guide](docs/real_robot.md) for remote serving and task skills, or the [adaptation guide](docs/real_robot_adaptation.md) for other single- or dual-arm robots.

### 4. SFT Training on Teacher Trajectories (`sft/`)

Base model: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

Download [Fast-RUA-SFT-Action](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and extract its image shards into the dataset directory. For optional 50:50 VQA co-training, add [Fast-RUA-SFT-VQA](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA). See [all datasets](#datasets) for the reasoning variant and ModelScope downloads.

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # optional: enables 50:50 VQA co-training
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# Dry-run dataset & supervision boundary check (no GPU required)
bash sft/scripts/run_sft_qwen27b.sh --check-data

# Launch multi-GPU DeepSpeed ZeRO-2 SFT (Qwen3.8-27B)
bash sft/scripts/run_sft_qwen27b.sh

# Optional: Qwen3.5-4B (2x8 GPUs) or Qwen3.5-9B (4x8 GPUs)
bash sft/scripts/run_sft_qwen35.sh 4B   # or: 9B
```

See [`sft/README.md`](sft/README.md) for dataset formatting, VQA teacher preparation, and 4B/9B/27B training details.

### 5. Online RL Training on LIBERO (`rl/`)

Start from your SFT checkpoint or [Fast-RUA-27B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT). Launch [SAM3](https://huggingface.co/facebook/sam3) and run online GRPO RL across all four [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) suites:

```bash
pip install -r harness/requirements.txt
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

export MODEL=/path/to/fast-rua-sft-checkpoint
export WORK_DIR=/path/to/fast-rua-work
export RUA_HARNESS_BENCH=libero   # or libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

See [`rl/README.md`](rl/README.md) for multi-node rollout setup (`rl/scripts/start_rollout_node.sh`).

## Model Checkpoints

All Fast-RUA checkpoints are released in standard Hugging Face `safetensors` format (with `config.json` and tokenizer/processor files) on both **Hugging Face** ([Fast-RUA Collection](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)) and **ModelScope** ([Fast-RUA Collection](https://www.modelscope.cn/collections/haodong123/Fast-RUA)):

| Model | Backbone | Training Stage | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-27B-RL** *(Recommended — Sim)* | Qwen3.8-27B | SFT + Online GRPO RL (LIBERO, 44 updates) | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) |
| **Fast-RUA-27B-Real** *(Recommended — Real FR3)* | Qwen3.8-27B | SFT + Custom Simulation Environments (for real FR3) | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real) |
| **Fast-RUA-27B-SFT** | Qwen3.8-27B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-SFT) |
| **Fast-RUA-Qwen4-35B-A3B-SFT** | Qwen4-35B-A3B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | [Download](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) |
| **Fast-RUA-9B-SFT** | Qwen3.5-9B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-9B-SFT) |
| **Fast-RUA-4B-SFT** | Qwen3.5-4B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) |

- **3D Perception Backbone**: [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3)
- **DFlash2 Draft Model**: [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)

```bash
# Download from Hugging Face
huggingface-cli download Haodong082399/Fast-RUA-27B-RL --local-dir ./checkpoints/Fast-RUA-27B-RL
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2

# Or download Fast-RUA checkpoints from ModelScope
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir ./checkpoints/Fast-RUA-27B-RL
```

## Datasets

| Dataset | Description | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- |
| **Fast-RUA-SFT-Action** (used in paper) | Action SFT data with direct tool call | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action) |
| **Fast-RUA-SFT-Action-Reasoning** | Action SFT data with concise reasoning before tool calls | [Download](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) | [Download](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) |
| **Fast-RUA-SFT-VQA** | Teacher data for optional 50:50 VQA co-training | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA) |

See [`sft/README.md`](sft/README.md) for data preparation and training details.

## Features

- **Full SFT + Online RL Infrastructure for Different VLM Backbones**: End-to-end SFT and online RL post-training infrastructure supporting multiple VLM backbones and model scales (**Qwen3.8-27B**, **Qwen3.5-9B**, **Qwen3.5-4B**), designed to extend cleanly to additional VLM foundation models.
- **Unified 3D Perception & Control Harness (`harness/`)**: Shared Python 3D perception and control interface supporting multiple simulation environments and physical robot deployment.
- **Real-Time Local Serving (`serving/`)**: Production-ready local vLLM (`serve_vllm.sh`) with `<1 s` DFlash2 speculative decoding by default (`SPEC_METHOD=dflash|mtp|none`, `serve_dflash.py`) and a local capture gateway (`local_gateway.py`).

## Repository Structure

```text
Fast-RUA/
├── harness/        # 3D perception & control Python harness (`src/rua_harness`, SAM3, prompts, sim & FR3 backends)
├── sft/            # Concise robot-use SFT + 50:50 VQA co-training, data preparation, DeepSpeed configs
├── rl/             # Online GRPO RL & LIBERO/RoboLab evaluation launchers
├── serving/        # Local vLLM serving with <1s DFlash2 speculative decoding (default) / MTP / standard vLLM, gateway
├── src/            # Core distributed RL, rollout & environment engine (`fast_rua`)
├── 3rdparty/       # Third-party RL patches (verl, LMCache)
├── scripts/        # Environment installation, checkpoint export & Ray cluster utilities
├── examples/       # Base model training & benchmark evaluation examples
└── docs/           # Installation and quickstart guides
```

## TODO

- [x] Release full SFT, online RL, local serving, and real-robot FR3 harness code
- [x] Release Fast-RUA model checkpoints (`27B-RL`, `27B-Real`, `27B-SFT`, `9B-SFT`, `4B-SFT`) on Hugging Face and ModelScope
- [ ] Explore and support additional open-source VLM foundation backbones with our SFT + RL infrastructure

## Community

[Fast-RUA WeChat groups](https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5)

Scan the QR code to join **Group 5** and discuss Fast-RUA. **Group 4 is full**. Groups 1–3 require an invitation from a current member.

<p>
  <a href="https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5"><img src="https://roboterax.github.io/Fast-RUA/join/group-5.jpg?v=9b6f150d" alt="Fast-RUA 交流群（五群）· Scan to join Group 5" width="23%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-4"><img src="https://roboterax.github.io/Fast-RUA/join/group-4.jpg?v=12077c0d" alt="Fast-RUA 交流群（四群）· Group 4 is full" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-3"><img src="https://roboterax.github.io/Fast-RUA/join/group-3.jpg?v=f6ad47c1" alt="Fast-RUA 交流群（三群）· Group 3 is invitation-only" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-2"><img src="https://roboterax.github.io/Fast-RUA/join/group.jpg?v=aacf0ec3" alt="Fast-RUA 交流群（二群）· Group 2 is invitation-only" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-1"><img src="https://roboterax.github.io/Fast-RUA/join/group-1.jpg?v=1cd5161a" alt="Fast-RUA 交流群（一群）· Group 1 is invitation-only" width="17%" align="top"></a>
</p>

## Acknowledgements & License

This repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

We gratefully acknowledge the open-source projects that made Fast-RUA possible:
- Our distributed RL training and rollout codebase builds upon **[PEAR](https://github.com/mit-han-lab/pear)** (MIT-Han-Lab).
- Our 3D perception and control harness architecture builds upon **[HexaShell](https://github.com/HexaFuture/HexaShell)**.
- We also thank the teams behind **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, **[vLLM](https://github.com/vllm-project/vllm)**, **[SAM3](https://github.com/facebookresearch/sam3)**, **[verl](https://github.com/volcengine/verl)**, **[LMCache](https://github.com/LMCache/LMCache)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)**, **[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)**, **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[RoboCasa](https://github.com/robocasa/robocasa)**, and **[RoboLab](https://github.com/NVlabs/RoboLab)**.

## Citation

If you find Fast-RUA useful in your research, please cite our [paper](https://arxiv.org/abs/2612.06021)
([BibTeX](CITATION.bib)):

```bibtex
@misc{guo2026fastrua,
  title = {Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author = {Yanjiang Guo and Haodong Yan and Zhide Zhong and Tun Ban and
            Xiang Ji and Chenxin Liu and Yichen Liu and Qingzhou Lu and
            Yibo Ma and Chengming Shi and Qingyuan Yang and Puzhen Yuan and
            Shunkai Zhou and Xiang Zhu and Haoang Li and Jianyu Chen},
  year = {2026},
  eprint = {2612.06021},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.06021}
}
```

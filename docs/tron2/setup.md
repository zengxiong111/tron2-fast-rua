# TRON2 simulation tasks and model service

**English** · [简体中文](setup.zh-CN.md) · [Project home](../../README.md)

Complete the [gripper preview](../../README.md#oem-gripper-preview). Run the commands below from the `tron2-fast-rua` root in the same shell with `SIM`, `PYTHONPATH` and `TRON2_OEM_ROOT` set. The model server can run in a separate shell with just llama.cpp and the local weights.

For tabletop tests, run [scripted pickup](#controller-driven-pickup), [model-driven placement](#model-driven-pick-and-place) or the [mobile example](#dam-mobile-manipulator). For the Isaac cabinet, prepare the cameras, model server and DAM assets. [Start Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md) and choose the [single-instruction](single-task.md) or [geometry-assisted](native-cabinet.md) client.

The Python tool mode of the [TRON2 Harness](../../harness/src/rua_harness/benches/tron2) uses the [six-chapter prompt](../../harness/prompts/tron2), three RGB-D cameras and the four-bar grippers from [TRON2-Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/tree/main). It follows the [deployment interface](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0). Positions are in metres in `base_Link`. The grasp point is 30 mm along the SDK TCP's local negative Z axis.

The single-instruction client sends only the task sentence and original images. Action checks add no guidance to the model input.

## Head and wrist cameras

The three RGB-D views accept the [deployment calibration bundle](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/calibration.py). Set `TRON2_CAMERA_BUNDLE` to `calibration_bundle.json` and keep the original intrinsic and extrinsic JSON files beside it. Calibration data stays outside Git. After explicit selection, discovery checks the default path below and then `~/.local/share/tron2/active/sp_vision/data/final_calibration_20261209/calibration_bundle.json`. Missing automatic paths select nominal geometry. Invalid explicit paths fail. Set `TRON2_CAMERA_BUNDLE=nominal` for the nominal 15° wrist mounts.

`head`, `left_wrist` and `right_wrist` follow the head pitch and two wrist roll links. Poses use exposure-time joints and calibration offsets. Rectified frames use color-camera intrinsics and optical Z depth in metres. Optical axes point right, down and forward. The simulated DAM shares DACH upper-body mounts and uses the moving `base_Link` transform. A different physical unit needs its own calibration.

```bash
export TRON2_CAMERA_BUNDLE="$HOME/tron2_camera_calibration/sp_vision/data/final_calibration_20261209/calibration_bundle.json"
python -m rua_harness.benches.tron2 --smoke --camera-bundle "$TRON2_CAMERA_BUNDLE" --out results/cameras
```

Check the source and bundle fingerprint in `camera_profile.json` and exposure poses in `events.jsonl`.

## Controller-driven pickup

After the preview setup, prepare the [V2.8.7 guest and model](https://github.com/zengxiong111/tron2-mani-sim/blob/main/docs/setup.md#ubuntu-quick-start) through `runtime/prepare.py`. Use matching checkouts with `tron2_sim/oem_runtime.py`. The [dynamic backend](../../harness/src/rua_harness/benches/tron2/dynamic.py) starts its own QEMU guest. On Apple Silicon set `export USE_HVF=1`. For headless Linux with EGL set `export MUJOCO_GL=egl`.

```bash
export TRON2_RUNTIME="$SIM/runtime"
python -m rua_harness.benches.tron2 --pickup --out results/oem
python -m rua_harness.benches.tron2 --pickup --open-gripper --out results/oem
python -m rua_harness.benches.tron2 --pick-place --out results/oem
```

The [fixed RGB-D policy](../../harness/src/rua_harness/benches/tron2/pickup.py) goes through the Harness robot proxy. It starts near Prepare and uses the Arm plugin to drive 14 joints. Simulated gripper motors close the four-bar jaws on a free 40 mm, 50 g cube. Pickup requires at least 60 mm of lift and uninterrupted contact on both left jaws for the final 0.5 s. The open control must leave the cube on the table. The last run carries the cube 80 mm along +Y, releases it and retracts.

Inspect `result.json`, `trace.json` and `frames/`. For the open control expect `success=false` and `check_passed=true`. These scripted runs need no LLM. Use `--dynamic` with `--script` or `--api-base` on Linux to run the dynamic six-chapter pickup task. The gripper torque and friction settings are simulation assumptions. See the [run notes and limits (Chinese)](harness.zh-CN.md#原厂控制器闭环抓取).

[Controller trial records](../../validation/tron2/oem/) · [Left wrist during lift](../../validation/tron2/oem/lift_left_wrist.jpg) · [Head camera after release](../../validation/tron2/oem/settle_head.jpg)

## Model-driven pick and place

In a second terminal, set `weights` to your local checkpoint directory and start a llama.cpp server with multimodal and GBNF support.

```bash
weights=/path/to/Fast-RUA-4B-SFT
model=Fast-RUA-4B-SFT
llama-server --offline --host 127.0.0.1 --port 18187 --alias "$model" \
  --model "$weights/$model-Q8_0.gguf" --mmproj "$weights/mmproj-$model-F16.gguf" \
  --chat-template-file "$weights/chat_template.jinja" --threads 4 --ctx-size 16384 \
  --parallel 1 --reasoning off --skip-chat-parsing
```

For the Isaac cabinet, keep the server running and continue to [DAM setup](#dam-mobile-manipulator). For the MuJoCo tabletop task, run the following in the shell configured for the controller.

```bash
python -m rua_harness.benches.tron2 --agent --max-turns 14 --out results/agent
```

Fast-RUA identifies the red cube in the head image and selects one action per turn from wrist RGB, pose, finger feedback and action history. The Harness proposes two saturated objects, projects the chosen pixel using depth and supplies grasp poses and an 80 mm transfer offset. This mode is specific to the two-block scene and executes no generated Python. Review `transcript.json` and `pictures/` for model inputs and outputs. The [judge](../../harness/src/rua_harness/benches/tron2/judge.py) scores continuous grip, lift, transport, release, settling and retreat from `trace.json` and `final.json`.

## DAM mobile manipulator

Fetch the [DAM description](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DAM_TRON2A) below. Skip the Git steps for an existing matching checkout. For a firmware DAM, set `DAM_XML="$TRON2_RUNTIME/build/DAM_TRON2A/xml/robot.xml"` and keep the D405 meshes from the LimX checkout.

```bash
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-robot-description
git -C ../tron2-robot-description checkout 0b68a827353edadec31fcbc06a6c731310654a45
export DAM_XML="$PWD/../tron2-robot-description/tron2a/DAM_TRON2A/xml/robot.xml"
export TRON2_DACH_MESHES="$PWD/../tron2-robot-description/tron2a/DACH_TRON2A/meshes"
```

The DACH `wrist_roll_*_Link_cam.STL` pair contains both D405 housings and brackets. Use matching models and calibration for the Isaac exporter and the Harness. Rebuild `robot.usdc` and `camera_profile.json` together after changing calibration.

### Mobile tabletop test

```bash
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --max-turns 14 --out results/mobile
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --mirror --max-turns 14 --out results/mobile
```

Start 16 cm behind the work position. Fast-RUA chooses forward, backward or stop from head RGB and measured depth. The Harness computes travel and slide targets. Mani-Sim drives and brakes the chassis. A fresh red cube selection determines the arm. The default trial transfers 8 cm along +Y with the left arm. `--mirror` swaps the blocks and tests the right arm along −Y. Each trial uses one hand after a straight approach to a fixed workbench. Inspect `evaluation.mobile` in `result.json`, world-frame placement error and the decisions in `transcript.json`.

## Cabinet extraction

The command below runs the 260 g MuJoCo extraction example. For the 500 g full-body transfer use the [native Isaac camera client](../../README.md#cabinet-to-table-in-isaac-sim).

Use the DAM, camera and model setup above. The guard starts open. One of five fixtures holds a free stepped puck. Defaults of 68 mm upper diameter, 34 mm height, 260 g mass and 0.6 friction are assumptions. The model selects a bay and subsequent actions. Depth localizes the visible disk. The trial ends holding the part outside the cabinet and checks grip, height and clearance.

```bash
python -m rua_harness.benches.tron2.cabinet --dam-xml "$DAM_XML" --diameter 68 --height 34 --mass 260 --friction 0.6 --out results/cabinet
```

[Trial results and limitations (Chinese)](cabinet.zh-CN.md)

The [live Isaac Sim cabinet client](isaac-cabinet.md) uses a 500 g puck with a friction coefficient of 0.25.
The [angled pickup and placement baseline](angled-cabinet.md) uses a fixed table and action prerequisites.

## Two-turn pickup

In one RoboDojo episode, Fast-RUA first decides whether to close the fingers around the scissors. A fresh image and measured finger travel inform the second decision to lift or abort. The gripper starts aligned and the lift path is fixed.

[![A calibrated RGB-D point informs the first gripper decision. A fresh frame and finger travel inform a second decision to lift or abort.](turns.svg)](turns.svg)

[Setup (Chinese)](../../TRON2.zh-CN.md) · [RGB-D and SAM3 trials (Chinese)](../../VISION.zh-CN.md) · [Two-turn results (Chinese)](../../TURNS.zh-CN.md) · [Client](../../src/fast_rua/envs/tron2/guided.py) · [Host](../../src/fast_rua/envs/tron2/multiturn.py) · [Single-action baseline](architecture.svg) · [RoboDojo architecture](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/docs/tron2/architecture.svg)

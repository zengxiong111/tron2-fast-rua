# TRON2 Fast-RUA

[English](README.md) · **简体中文** · [Isaac 取件放桌](#isaac-sim-柜内取件放桌) · [夹爪预演](#原厂夹爪预演) · [闭环抓取](#原厂控制器闭环抓取) · [模型自主搬放](#模型自主搬放) · [抓取实测](#两轮抓取实验) · [Fast-RUA 安装](#安装)

本仓库将 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 接入 TRON2 双臂仿真。检查姿态或调试动作接口时，可用 MuJoCo 预演。要测量平行夹爪能否提起剪刀，可运行 RoboDojo 实验。

## Isaac Sim 柜内取件放桌

### 单句指令与三路原图

**[双腕 D405 复测](docs/tron2/single-task-d405.json)未取出 500 克工件。** 装上原厂机身和支架后，沿用此前的采样设置，模型发出 12 条夹爪命令。两次腕图选点都落在柜体上，被运动检查拦截。模型没有发出底盘指令，[PhysX](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task-d405.json) 记录的抬升为 0 毫米。两台主机需要使用[相同的相机标定](docs/tron2/single-task.md#中文)。

**此前三轮实验均未取出 500 克工件。** [单句任务客户端](docs/tron2/single-task.md#中文)只给 Fast-RUA-4B-SFT 一句任务和原生头部、双腕图像。自由回答时，模型描述了计划。固定输出格式并保留历史时，模型连续 14 次要求闭合左夹爪。只看最新三张图并开启采样后，模型给出 11 条夹爪命令和 3 个未通过运动检查的目标。全程没有底盘指令。[29 次模型调用](docs/tron2/single-task-run.json)与[独立物理记录](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task.json)可用轨迹摘要逐轮对应。

### 之前有几何引导的搬放实验

此前客户端会提供可行动作及预期效果，每次询问位移时也会给出期望距离。

**Fast-RUA-4B-SFT** 根据 Isaac 原生头部和双腕彩色图像、深度测量及机器人反馈，选择工件、斜向抓姿、底盘运动和桌面落点。Harness 按可达性、横梁净空和夹指载荷筛选动作，模型从候选抓姿与离散位移中选择。策略没有固定动作顺序，也不接收预设桌位。

先按 [Mani-Sim 实时相机指南](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)启动 PhysX 和 RTX 服务，再按[运行说明](docs/tron2/native-cabinet.md#中文)启动 `rua_harness.benches.tron2.native_cabinet`。原厂 V2.8.7 控制器驱动双臂，Mani-Sim 控制轮组、升降柱和夹指。

[第四轮决策记录](docs/tron2/native-cabinet-run.json)包含 23 次推理和 12 次动作决策。模型选择俯仰 50°、偏航 −55°，用左夹爪取出 **500 克**工件。两次左移后，模型从新视角重新选点，选择向右修正 153 毫米。系统拦截了仍夹持时的 `FINISH` 请求，模型再次观察后选择松爪。[独立物理评测](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/native-cabinet.json)确认工件在桌面连续稳定了 **1.108 秒**。

前三轮调试未完成任务。四轮使用同一随机桌位，柜门预先打开，头部固定，底盘只做平移。这个结果只覆盖该仿真布局。

## 原厂夹爪预演

[TRON2 Harness](harness/src/rua_harness/benches/tron2) 使用[六章提示词](harness/prompts/tron2)、三路 RGB-D 相机和 [TRON2-Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/tree/main) 的四连杆夹爪模型。动作沿用[真机部署接口](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0)的约定。位置以米为单位，坐标系为 `base_Link`。抓取点沿 SDK TCP 的局部负 Z 轴偏移 30 mm。

在 macOS 或 Linux 上用 Python 3.12 从本仓库根目录运行。前三条命令用于在同级目录准备两个新仓库。已有对应版本时可以跳过。网格下载脚本会单独获取模型资产。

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

在本次运行的 `result.json` 中检查 `smoke_passed`，在 `frames/` 中查看图像。固定脚本定位两个方块，测试夹爪闭合和张开，让双手分别悬停在方块上方 10 cm 处，最后归位。全程无需大模型、控制器虚拟机或机器人硬件。方块固定。该测试只检查运动学，无法验证夹持力或抓取成功率。

[Harness 配置与 Linux 模型运行](docs/tron2/harness.zh-CN.md) · [真机接口对照](docs/tron2/alignment.zh-CN.md)

### 头部与双腕相机

三路 RGB-D 使用[真机标定包格式](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/calibration.py)。将 `TRON2_CAMERA_BUNDLE` 指向 `calibration_bundle.json`，并保留同目录的原始内外参 JSON。标定文件不随仓库分发。自动查找顺序为显式配置、下方默认路径、`~/.local/share/tron2/active/sp_vision/data/final_calibration_20261209/calibration_bundle.json`。找不到自动路径时使用名义参数。显式指定无效文件会报错。设置 `TRON2_CAMERA_BUNDLE=nominal` 可复现旧视角。

`head`、`left_wrist`、`right_wrist` 对应头部俯仰连杆和两侧腕部滚转连杆。按曝光时的关节反馈及标定补偿计算光学位姿。图像采用去畸变后的彩色相机内参，深度沿相机 Z 轴，单位为米。OpenCV 光学坐标为右、下、前。DAM 仿真沿用 DACH 上半身安装关系，移动时用当前 `base_Link` 变换。此配置不代表另一台机器已做实测标定。

```bash
export TRON2_CAMERA_BUNDLE="$HOME/tron2_camera_calibration/sp_vision/data/final_calibration_20261209/calibration_bundle.json"
python -m rua_harness.benches.tron2 --smoke --camera-bundle "$TRON2_CAMERA_BUNDLE" --out results/cameras
```

检查 `camera_profile.json` 的来源与标定指纹，及 `events.jsonl` 中每次曝光的相机位姿。

## 原厂控制器闭环抓取

完成预演环境配置后，按 [V2.8.7 安装说明](https://github.com/zengxiong111/tron2-mani-sim/blob/main/README.zh-CN.md#快速复现)执行到 `runtime/prepare.py`，准备虚拟机和模型。配套的 Mani-Sim 需包含 `tron2_sim/oem_runtime.py`。[动力学后端](harness/src/rua_harness/benches/tron2/dynamic.py)自行启动 QEMU。Apple Silicon 上先执行 `export USE_HVF=1`，使用 EGL 的无显示器 Linux 主机上执行 `export MUJOCO_GL=egl`。

```bash
export TRON2_RUNTIME="$PWD/../tron2-mani-sim/runtime"
python -m rua_harness.benches.tron2 --pickup --out results/oem
python -m rua_harness.benches.tron2 --pickup --open-gripper --out results/oem
python -m rua_harness.benches.tron2 --pick-place --out results/oem
```

[固定 RGB-D 策略](harness/src/rua_harness/benches/tron2/pickup.py)通过 Harness 的机器人代理下发动作。从 Prepare 附近起步，由原厂 Arm 插件控制双臂 14 轴，仿真电机驱动四连杆夹爪抓取边长 40 mm、质量 50 g 的自由方块。抓取要求最后 0.5 秒内双指持续接触，且方块升高至少 60 mm。开爪对照要求方块留在桌面。最后一条命令会继续沿 +Y 搬运 80 mm，松爪并撤回。

查看 `result.json`、`trace.json` 和 `frames/`。开爪对照的预期是 `success=false` 且 `check_passed=true`。固定脚本无需大模型。Linux 上可用 `--dynamic` 搭配 `--script` 或 `--api-base` 执行动态版六章抓取任务。夹爪力矩和接触摩擦均为仿真设定，详见[运行记录和限制](docs/tron2/harness.zh-CN.md#原厂控制器闭环抓取)。

[闭环实测记录](docs/tron2/harness.zh-CN.md#闭环实测记录) · [抬升时的左腕视角](validation/tron2/oem/lift_left_wrist.jpg) · [放置后的头部视角](validation/tron2/oem/settle_head.jpg)

## 模型自主搬放

沿用上面的动力学环境。在另一个终端把 `weights` 改为本机权重目录，启动支持多模态和 GBNF 的 llama.cpp 服务。

```bash
weights=/path/to/Fast-RUA-4B-SFT
model=Fast-RUA-4B-SFT
llama-server --offline --host 127.0.0.1 --port 18187 --alias "$model" \
  --model "$weights/$model-Q8_0.gguf" --mmproj "$weights/mmproj-$model-F16.gguf" \
  --chat-template-file "$weights/chat_template.jinja" --threads 4 --ctx-size 16384 \
  --parallel 1 --reasoning off --skip-chat-parsing
```

在已配置仿真环境的终端运行以下命令。

```bash
python -m rua_harness.benches.tron2 --agent --max-turns 14 --out results/agent
```

模型从头部画面中选择红块，再根据腕部图像、夹爪反馈、当前位姿和动作历史逐次选择动作。Harness 用饱和度提取两个候选点，用深度计算坐标，提供固定的抓取姿态和 80 mm 搬运偏移。此模式限定为双块桌面任务，不执行模型生成的 Python。查看 [推理记录和评分说明](docs/tron2/harness.zh-CN.md#模型自主搬放)。

### DAM 移动双臂

沿用上面的模型服务、原厂夹爪网格和 V2.8.7 虚拟机。使用含 `tron2_sim/oem_mobile.py` 的 Mani-Sim。下列命令下载[原厂移动模型](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DAM_TRON2A)。已准备固件版 DAM 时，可跳过克隆和检出，改用 `DAM_XML="$TRON2_RUNTIME/build/DAM_TRON2A/xml/robot.xml"`。

```bash
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-robot-description
git -C ../tron2-robot-description checkout 0b68a827353edadec31fcbc06a6c731310654a45
export DAM_XML="$PWD/../tron2-robot-description/tron2a/DAM_TRON2A/xml/robot.xml"
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --max-turns 14 --out results/mobile
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --mirror --max-turns 14 --out results/mobile
```

机器人从工作位后方 16 cm 出发。Fast-RUA 根据头部图像和深度选择前进、后退或停止。Harness 计算行程和升降量，Mani-Sim 驱动底盘并制动。停稳后重新定位红块，按图像侧别选择手臂。默认左臂向 +Y 搬放 8 cm，`--mirror` 对调方块并测试右臂向 −Y 搬放。每轮只用一只手。查看 `result.json` 的 `evaluation.mobile`、世界坐标落点误差和 `transcript.json` 的逐轮决策。当前任务只覆盖直线接近固定工作台。

### 柜中取件

以下为 MuJoCo 的 260 克取件示例。要运行 500 克整机闭环搬放，请使用 [Isaac 原生相机入口](#isaac-sim-柜内取件放桌)。

沿用上面的 DAM、相机和模型服务。柜门预先打开，五个孔位中的一个装有自由阶梯圆件。默认上部直径 68 mm、高 34 mm、质量 260 g、摩擦系数 0.6，均为照片估算或仿真假设。头部 RGB 选择孔位，深度拟合可见圆面，模型逐轮选择动作。退出后检查双指接触、抬升和柜口余量。任务到持件退出结束。

```bash
python -m rua_harness.benches.tron2.cabinet --dam-xml "$DAM_XML" --diameter 68 --height 34 --mass 260 --friction 0.6 --out results/cabinet
```

[取件实测与局限](docs/tron2/cabinet.zh-CN.md)

[Isaac Sim 在线取件客户端](docs/tron2/isaac-cabinet.md#中文)使用 500 g 工件，摩擦系数为 0.25。
[斜向取件与旁桌放置基线](docs/tron2/angled-cabinet.md#中文)使用固定桌位和动作前置条件。

## 两轮抓取实验

在同一个 RoboDojo 回合中，Fast-RUA 先判断是否闭爪夹住剪刀，再依据新画面和实测夹指行程决定抬升或终止。实验开始时夹爪已对准剪刀，抬升路径固定。

[![第一轮根据标定后的 RGB-D 坐标判断是否闭爪，第二轮结合新画面和夹指行程决定是否抬升。](docs/tron2/turns.svg)](docs/tron2/turns.svg)

[接入说明](TRON2.zh-CN.md) · [RGB-D 与 SAM3 实测](VISION.zh-CN.md) · [两轮结果](TURNS.zh-CN.md) · [推理端](src/fast_rua/envs/tron2/guided.py) · [仿真端](src/fast_rua/envs/tron2/multiturn.py) · [单次动作基线](docs/tron2/architecture.svg) · [RoboDojo 架构](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/docs/tron2/architecture.svg)

---

<div align="center">

## <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA 实时机器人智能体的后训练

以下内容介绍上游 [Fast-RUA 项目](https://github.com/roboterax/Fast-RUA)及其[研究论文](https://arxiv.org/abs/2612.06021)。

<a href="https://arxiv.org/abs/2612.06021"><img src="assets/badges/arxiv.svg" height="22" alt="arXiv: 2612.06021" /></a>
<a href="https://roboterax.github.io/Fast-RUA/"><img src="assets/badges/project-page.svg" height="22" alt="项目主页" /></a>
<a href="https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935"><img src="assets/badges/huggingface.svg" height="22" alt="Hugging Face" /></a>
<a href="https://www.modelscope.cn/collections/haodong123/Fast-RUA"><img src="assets/badges/modelscope.svg" height="22" alt="ModelScope" /></a>
<a href="https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5"><img src="assets/badges/wechat.svg" height="22" alt="加入 Fast-RUA 微信五群" /></a>

</div>

## 上游动态

- **2026-12-13** 更新了 **Fast-RUA-SFT-Action-Reasoning** 数据集，改进了数据质量。可从 [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) 或 [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) 下载。
- **2026-12-11** 新增[机器人硬件接入指南](docs/real_robot_adaptation.md)，涵盖单臂与双臂配置、相机标定、借助编程智能体开发适配器和分阶段验证。

## 概览

> [!IMPORTANT]
> **搭建自己的机器人智能体**
>
> Fast-RUA 提供从训练到本地实时推理的开源工具。可根据任务选择以下组件。
>
> **数据、代码与权重**
>
> - [GPT 专家轨迹](#数据集)包含训练使用的教师示范。
> - [通用视觉问答数据](#数据集)用于联合训练。
> - [Harness](harness/) 让模型以 Python 代码调用三维感知和控制工具。
> - [SFT](sft/) 和 [RL](rl/) 提供监督微调与在线强化学习代码。
> - [模型权重](#模型权重)涵盖多种规模的 SFT 模型、强化学习模型和真机模型。
>
> **上游建议的最低计算资源**
>
> - 本地推理建议使用 RTX 4090 或 5090。
> - 后训练的资源需求随模型规模而变化。
>   - Qwen 4B 和 9B 建议使用 2 至 4 个 A100 GPU 节点。
>   - Qwen 27B 建议使用 2 至 4 个 H100 GPU 节点。

上游研究以 **Qwen3.8-27B** 为基础，结合三维感知、精简专家轨迹上的监督微调和仿真强化学习。论文报告了亚秒级工具调用，以及对未见仿真任务和长程真机任务的零样本迁移结果。

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA 从仿真后训练、实时决策到真机迁移的流程" width="75%"></a>
</p>

[项目主页](https://roboterax.github.io/Fast-RUA/)提供方法说明、实验结果和机器人演示。

## 安装

Fast-RUA 将感知、训练、推理和仿真拆分到独立环境。`scripts/install.sh` 在共享的 `WORK_DIR` 下安装固定版本的依赖，`harness/scripts/setup/` 提供各基准的独立安装脚本。

```bash
# 1. 安装三维感知和控制 Harness 依赖，SAM3 服务另行配置
pip install -r harness/requirements.txt

# 2. 安装强化学习、vLLM 和仿真运行环境，安装脚本自带 uv 和 micromamba
export WORK_DIR=/path/to/fast-rua-work
bash scripts/install.sh libero_run    # 安装 verl、LIBERO 并验证 GPU

# 3. 可选。为各基准创建独立环境 harness/.venvs/bench-*
bash harness/scripts/setup/setup_libero.sh
bash harness/scripts/setup/setup_robocasa.sh
bash harness/scripts/setup/setup_robotwin.sh
```

[安装指南](docs/getting_started/installation.md)列出了 `verl`、`server`、`robolab`、`robodojo`、`evalscope` 和 `rua_harness_host` 等安装目标，以及 CPU 节点构建、SFT 和 DFlash2 推理要求。环境变量见[配置示例](harness/config/env.example.sh)。

## 快速开始

[模型权重](#模型权重) · [数据集](#数据集) · [详细配置](docs/getting_started/quickstart.md)

### 1. LIBERO 评测

下载 [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL)、[SAM3](https://huggingface.co/facebook/sam3)、[DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)，将下方路径换成实际保存位置。

在本地启动模型服务并运行一个 LIBERO 回合。多节点配置见[评测指南](docs/getting_started/quickstart.md#libero-evaluation)。

```bash
# 单机运行三维 Harness。设置 MODE=batch 可批量评测
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh
```

### 2. RoboLab-120 与多仿真器评测

沿用 LIBERO 示例的 [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL)、[SAM3](https://huggingface.co/facebook/sam3)、[DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 权重。

用 [RoboLab](https://github.com/NVlabs/RoboLab)-120 评测零样本迁移。参数配置和批量运行见[说明](docs/getting_started/quickstart.md#robolab-120-evaluation)。

```bash
# 运行一个 RoboLab 回合
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
WORK_DIR=/path/to/fast-rua-work \
TASK=AnimalsInBinTask SEED=0 \
  bash examples/eval/eval_robolab.sh
```

RoboTwin 2.0、RoboCasa 和 RoboDojo 的运行方式见[其他仿真基准](docs/getting_started/quickstart.md#other-simulation-benchmarks)。

### 3. Franka FR3 真机测试

下载 [Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real)、[SAM3](https://huggingface.co/facebook/sam3)、[DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。

以下命令适用于 **Franka FR3 和 Robotiq 2F-85**。请先完成[配置与标定](docs/real_robot.md)。

```bash
# 1. 默认执行只读相机和安全检查，机器人不运动
ROBOT_CONFIG=harness/config/fr3.local.json \
  bash examples/eval/eval_franka_real.sh

# 2. 显式允许运动并执行任务。按 q 或 Ctrl+C 停止
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math \
TASK="Solve the equation on the whiteboard and write the answer." \
  bash examples/eval/eval_franka_real.sh
```

远程推理和任务技能见[部署说明](docs/real_robot.md)。其他单臂或双臂机器人请参考[适配指南](docs/real_robot_adaptation.md)。

### 4. 用专家轨迹进行监督微调（`sft/`）

基础模型为 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)。

下载 [Fast-RUA-SFT-Action](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) 并将图像分片解压到数据集目录。如需按 1:1 混合视觉问答数据，请加入 [Fast-RUA-SFT-VQA](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA)。带推理过程的版本和 ModelScope 下载入口见[数据集](#数据集)。

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # 可选，启用 1:1 视觉问答联合训练
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# 检查数据集和监督标记范围，无需 GPU
bash sft/scripts/run_sft_qwen27b.sh --check-data

# 使用 DeepSpeed ZeRO-2 启动 Qwen3.8-27B 多卡微调
bash sft/scripts/run_sft_qwen27b.sh

# 可选模型为 Qwen3.5-4B（2×8 张 GPU）或 Qwen3.5-9B（4×8 张 GPU）
bash sft/scripts/run_sft_qwen35.sh 4B   # 也可以指定 9B
```

数据格式、视觉问答教师数据准备和各规模模型的训练步骤见 [SFT 说明](sft/README.md)。

### 5. 在 LIBERO 上进行在线强化学习（`rl/`）

使用自己的 SFT 权重或 [Fast-RUA-27B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) 初始化。启动 [SAM3](https://huggingface.co/facebook/sam3) 服务后，在 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 的四套任务上进行在线 GRPO 训练。

```bash
pip install -r harness/requirements.txt
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

export MODEL=/path/to/fast-rua-sft-checkpoint
export WORK_DIR=/path/to/fast-rua-work
export RUA_HARNESS_BENCH=libero   # 也可使用 libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

多节点采样配置和 `rl/scripts/start_rollout_node.sh` 用法见 [RL 说明](rl/README.md)。

## 模型权重

所有权重均采用 Hugging Face 的 `safetensors` 格式，附带 `config.json`、分词器和处理器文件。可在 [Hugging Face 合集](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)和[ModelScope 合集](https://www.modelscope.cn/collections/haodong123/Fast-RUA)中查看。

| 模型 | 骨干模型 | 训练阶段 | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-27B-RL** *(推荐用于仿真)* | Qwen3.8-27B | SFT + 在线 GRPO 强化学习（LIBERO，44 次更新） | [下载](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | [下载](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) |
| **Fast-RUA-27B-Real** *(推荐用于 FR3 真机)* | Qwen3.8-27B | SFT + 面向 FR3 真机的定制仿真环境 | [下载](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) | [下载](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real) |
| **Fast-RUA-27B-SFT** | Qwen3.8-27B | 精简轨迹 SFT 与 1:1 视觉问答联合训练 | [下载](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) | [下载](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-SFT) |
| **Fast-RUA-Qwen4-35B-A3B-SFT** | Qwen4-35B-A3B | 精简轨迹 SFT 与 1:1 视觉问答联合训练 | [下载](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | [下载](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) |
| **Fast-RUA-9B-SFT** | Qwen3.5-9B | 精简轨迹 SFT 与 1:1 视觉问答联合训练 | [下载](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | [下载](https://www.modelscope.cn/models/haodong123/Fast-RUA-9B-SFT) |
| **Fast-RUA-4B-SFT** | Qwen3.5-4B | 精简轨迹 SFT 与 1:1 视觉问答联合训练 | [下载](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | [下载](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) |

- 三维感知模型为 [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3)。
- DFlash2 草稿模型为 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。

```bash
# 从 Hugging Face 下载
huggingface-cli download Haodong082399/Fast-RUA-27B-RL --local-dir ./checkpoints/Fast-RUA-27B-RL
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2

# 或从 ModelScope 下载 Fast-RUA 权重
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir ./checkpoints/Fast-RUA-27B-RL
```

## 数据集

| 数据集 | 说明 | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- |
| **Fast-RUA-SFT-Action** (论文使用) | 直接调用工具的动作微调数据 | [下载](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) | [下载](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action) |
| **Fast-RUA-SFT-Action-Reasoning** | 调用工具前带简短推理的动作微调数据 | [下载](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) | [下载](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) |
| **Fast-RUA-SFT-VQA** | 可选的 1:1 视觉问答联合训练教师数据 | [下载](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) | [下载](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA) |

数据准备与训练细节见 [SFT 说明](sft/README.md)。

## 功能

- **后训练**。监督微调和在线强化学习支持 Qwen3.8-27B、Qwen3.5-9B 和 Qwen3.5-4B，也可接入其他视觉语言模型。
- **三维感知与控制**。`harness/` 通过统一的 Python 接口连接仿真环境和真机后端。
- **本地实时推理**。`serving/serve_vllm.sh` 默认使用 DFlash2 推测解码，可通过 `SPEC_METHOD=dflash|mtp|none` 切换模式。`serve_dflash.py` 和 `local_gateway.py` 分别提供推测解码与本地调用记录。

## 仓库结构

```text
Fast-RUA/
├── harness/        # 三维感知和控制、SAM3、提示词、仿真与 FR3 后端
├── sft/            # 监督微调、视觉问答联合训练、数据准备和 DeepSpeed 配置
├── rl/             # 在线 GRPO 训练与 LIBERO、RoboLab 评测
├── serving/        # 本地 vLLM 推理、DFlash2、MTP 和网关
├── src/            # 分布式强化学习、采样与环境引擎 fast_rua
├── 3rdparty/       # verl 和 LMCache 的第三方补丁
├── scripts/        # 环境安装、权重导出和 Ray 集群工具
├── examples/       # 基础模型训练与基准评测示例
└── docs/           # 安装和快速入门指南
```

## 开发计划

- [x] 发布 SFT、在线强化学习、本地推理和 Franka FR3 真机 Harness 代码。
- [x] 在 Hugging Face 与 ModelScope 发布 27B-RL、27B-Real、27B-SFT、9B-SFT 和 4B-SFT 权重。
- [ ] 将 SFT 和强化学习流程扩展到更多开源视觉语言模型。

## 社区

[Fast-RUA 微信交流群](https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5)

欢迎扫码加入**五群**交流提问。**四群已满**，一至三群需由群成员邀请加入。

<p>
  <a href="https://roboterax.github.io/Fast-RUA/join/?v=9b6f150d#group-5"><img src="https://roboterax.github.io/Fast-RUA/join/group-5.jpg?v=9b6f150d" alt="Fast-RUA 微信交流群（5 群）" width="23%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-4"><img src="https://roboterax.github.io/Fast-RUA/join/group-4.jpg?v=12077c0d" alt="Fast-RUA 微信交流群（4 群）" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-3"><img src="https://roboterax.github.io/Fast-RUA/join/group-3.jpg?v=f6ad47c1" alt="Fast-RUA 微信交流群（3 群）" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-2"><img src="https://roboterax.github.io/Fast-RUA/join/group.jpg?v=aacf0ec3" alt="Fast-RUA 微信交流群（2 群）" width="17%" align="top"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-1"><img src="https://roboterax.github.io/Fast-RUA/join/group-1.jpg?v=1cd5161a" alt="Fast-RUA 微信交流群（1 群）" width="17%" align="top"></a>
</p>

## 致谢与许可

本仓库采用 **Apache License 2.0**，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

感谢以下开源项目和团队对 Fast-RUA 的贡献。
- 分布式强化学习与采样代码基于 MIT-Han-Lab 的 [PEAR](https://github.com/mit-han-lab/pear)。
- 三维感知与控制 Harness 的架构借鉴了 [HexaShell](https://github.com/HexaFuture/HexaShell)。
- 也感谢 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)、[vLLM](https://github.com/vllm-project/vllm)、[SAM3](https://github.com/facebookresearch/sam3)、[verl](https://github.com/volcengine/verl)、[LMCache](https://github.com/LMCache/LMCache)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)、[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)、[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)、[RoboCasa](https://github.com/robocasa/robocasa)、[RoboLab](https://github.com/NVlabs/RoboLab) 团队。

## 引用

研究中使用 Fast-RUA 时，请引用[原论文](https://arxiv.org/abs/2612.06021)。
[下载 BibTeX](CITATION.bib)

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

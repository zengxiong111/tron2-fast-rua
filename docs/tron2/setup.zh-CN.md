# TRON2 仿真任务与模型服务

[English](setup.md) · **简体中文** · [返回首页](../../README.zh-CN.md)

先完成[原厂夹爪预演](../../README.zh-CN.md#原厂夹爪预演)。以下命令均从 `tron2-fast-rua` 根目录执行，在同一终端沿用 `SIM`、`PYTHONPATH` 和 `TRON2_OEM_ROOT`。单独启动模型服务时只需要本地权重和 llama.cpp。

**桌面任务**可依次运行[脚本抓取](#原厂控制器闭环抓取)、[模型搬放](#模型自主搬放)和[移动双臂](#dam-移动双臂)。**Isaac 柜体任务**需配置相机、模型服务和 DAM 资产，并按 [Mani-Sim 指南](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)启动仿真，再进入[单句实验](single-task.md#中文)或[几何引导实验](native-cabinet.md#中文)。

[TRON2 Harness](../../harness/src/rua_harness/benches/tron2) 的 Python 工具模式使用[六章提示词](../../harness/prompts/tron2)、三路 RGB-D 相机和 [TRON2-Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/tree/main) 的四连杆夹爪模型。动作沿用[真机部署接口](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0)的约定。位置以米为单位，坐标系为 `base_Link`。抓取点沿 SDK TCP 的局部负 Z 轴偏移 30 mm。

单句客户端单独构造模型请求，只发送任务句和原图。控制器会校验动作，但不会给模型追加操作提示。

## 头部与双腕相机

三路 RGB-D 使用[真机标定包格式](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/calibration.py)。将 `TRON2_CAMERA_BUNDLE` 指向 `calibration_bundle.json`，并保留同目录的原始内外参 JSON。标定文件不随仓库分发。自动查找顺序为显式配置、下方默认路径、`~/.local/share/tron2/active/sp_vision/data/final_calibration_20261209/calibration_bundle.json`。找不到自动路径时使用名义参数。显式指定无效文件会报错。设置 `TRON2_CAMERA_BUNDLE=nominal` 可使用标称 15° 安装角。

`head`、`left_wrist`、`right_wrist` 对应头部俯仰连杆和两侧腕部滚转连杆。按曝光时的关节反馈及标定补偿计算光学位姿。图像采用去畸变后的彩色相机内参，深度沿相机 Z 轴，单位为米。OpenCV 光学坐标为右、下、前。DAM 仿真沿用 DACH 上半身安装关系，移动时用当前 `base_Link` 变换。此配置不代表另一台机器已做实测标定。

```bash
export TRON2_CAMERA_BUNDLE="$HOME/tron2_camera_calibration/sp_vision/data/final_calibration_20261209/calibration_bundle.json"
python -m rua_harness.benches.tron2 --smoke --camera-bundle "$TRON2_CAMERA_BUNDLE" --out results/cameras
```

检查 `camera_profile.json` 的来源与标定指纹，及 `events.jsonl` 中每次曝光的相机位姿。

## 原厂控制器闭环抓取

完成预演环境配置后，按 [V2.8.7 安装说明](https://github.com/zengxiong111/tron2-mani-sim/blob/main/docs/setup.zh-CN.md#快速复现)执行到 `runtime/prepare.py`，准备虚拟机和模型。配套的 Mani-Sim 需包含 `tron2_sim/oem_runtime.py`。[动力学后端](../../harness/src/rua_harness/benches/tron2/dynamic.py)自行启动 QEMU。Apple Silicon 上先执行 `export USE_HVF=1`，使用 EGL 的无显示器 Linux 主机上执行 `export MUJOCO_GL=egl`。

```bash
export TRON2_RUNTIME="$SIM/runtime"
python -m rua_harness.benches.tron2 --pickup --out results/oem
python -m rua_harness.benches.tron2 --pickup --open-gripper --out results/oem
python -m rua_harness.benches.tron2 --pick-place --out results/oem
```

[固定 RGB-D 策略](../../harness/src/rua_harness/benches/tron2/pickup.py)通过 Harness 的机器人代理下发动作。从 Prepare 附近起步，由原厂 Arm 插件控制双臂 14 轴，仿真电机驱动四连杆夹爪抓取边长 40 mm、质量 50 g 的自由方块。抓取要求最后 0.5 秒内双指持续接触，且方块升高至少 60 mm。开爪对照要求方块留在桌面。最后一条命令会继续沿 +Y 搬运 80 mm，松爪并撤回。

查看 `result.json`、`trace.json` 和 `frames/`。开爪对照的预期是 `success=false` 且 `check_passed=true`。固定脚本无需大模型。Linux 上可用 `--dynamic` 搭配 `--script` 或 `--api-base` 执行动态版六章抓取任务。夹爪力矩和接触摩擦均为仿真设定，详见[运行记录和限制](harness.zh-CN.md#原厂控制器闭环抓取)。

[闭环实测记录](harness.zh-CN.md#闭环实测记录) · [抬升时的左腕视角](../../validation/tron2/oem/lift_left_wrist.jpg) · [放置后的头部视角](../../validation/tron2/oem/settle_head.jpg)

## 模型自主搬放

在另一个终端把 `weights` 改为本机权重目录，启动支持多模态和 GBNF 的 llama.cpp 服务。

```bash
weights=/path/to/Fast-RUA-4B-SFT
model=Fast-RUA-4B-SFT
llama-server --offline --host 127.0.0.1 --port 18187 --alias "$model" \
  --model "$weights/$model-Q8_0.gguf" --mmproj "$weights/mmproj-$model-F16.gguf" \
  --chat-template-file "$weights/chat_template.jinja" --threads 4 --ctx-size 16384 \
  --parallel 1 --reasoning off --skip-chat-parsing
```

做 Isaac 柜体实验时，保持服务运行并继续[配置 DAM](#dam-移动双臂)。若要运行 MuJoCo 桌面任务，在配置好闭环控制器的终端执行下方命令。

```bash
python -m rua_harness.benches.tron2 --agent --max-turns 14 --out results/agent
```

模型从头部画面中选择红块，再根据腕部图像、夹爪反馈、当前位姿和动作历史逐次选择动作。Harness 用饱和度提取两个候选点，用深度计算坐标，提供固定的抓取姿态和 80 mm 搬运偏移。此模式限定为双块桌面任务，不执行模型生成的 Python。查看 [推理记录和评分说明](harness.zh-CN.md#模型自主搬放)。

## DAM 移动双臂

下列命令下载[原厂移动模型](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DAM_TRON2A)。已有这一版原厂仓库时跳过 Git 步骤。若使用固件版 DAM，仍需从原厂仓库获取 D405 网格，可将底盘路径改为 `DAM_XML="$TRON2_RUNTIME/build/DAM_TRON2A/xml/robot.xml"`。

```bash
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-robot-description
git -C ../tron2-robot-description checkout 0b68a827353edadec31fcbc06a6c731310654a45
export DAM_XML="$PWD/../tron2-robot-description/tron2a/DAM_TRON2A/xml/robot.xml"
export TRON2_DACH_MESHES="$PWD/../tron2-robot-description/tron2a/DACH_TRON2A/meshes"
```

相机机身和支架在 DACH 的两份 `wrist_roll_*_Link_cam.STL` 中。Isaac 场景导出和 Harness 要使用相同的模型及相机标定。更换标定后，同时更新 `robot.usdc` 和 `camera_profile.json`。

### 移动底盘与桌面方块

```bash
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --max-turns 14 --out results/mobile
python -m rua_harness.benches.tron2 --agent --dam-xml "$DAM_XML" --mirror --max-turns 14 --out results/mobile
```

机器人从工作位后方 16 cm 出发。Fast-RUA 根据头部图像和深度选择前进、后退或停止。Harness 计算行程和升降量，Mani-Sim 驱动底盘并制动。停稳后重新定位红块，按图像侧别选择手臂。默认左臂向 +Y 搬放 8 cm，`--mirror` 对调方块并测试右臂向 −Y 搬放。每轮只用一只手。查看 `result.json` 的 `evaluation.mobile`、世界坐标落点误差和 `transcript.json` 的逐轮决策。当前任务只覆盖直线接近固定工作台。

## 柜中取件

以下为 MuJoCo 的 260 克取件示例。要运行 500 克整机闭环搬放，请使用 [Isaac 原生相机入口](../../README.zh-CN.md#isaac-sim-柜内取件放桌)。

沿用上面的 DAM、相机和模型服务。柜门预先打开，五个孔位中的一个装有自由阶梯圆件。默认上部直径 68 mm、高 34 mm、质量 260 g、摩擦系数 0.6，均为照片估算或仿真假设。头部 RGB 选择孔位，深度拟合可见圆面，模型逐轮选择动作。退出后检查双指接触、抬升和柜口余量。任务到持件退出结束。

```bash
python -m rua_harness.benches.tron2.cabinet --dam-xml "$DAM_XML" --diameter 68 --height 34 --mass 260 --friction 0.6 --out results/cabinet
```

[取件实测与局限](cabinet.zh-CN.md)

[Isaac Sim 在线取件客户端](isaac-cabinet.md#中文)使用 500 g 工件，摩擦系数为 0.25。
[斜向取件与旁桌放置基线](angled-cabinet.md#中文)使用固定桌位和动作前置条件。

## 两轮抓取实验

在同一个 RoboDojo 回合中，Fast-RUA 先判断是否闭爪夹住剪刀，再依据新画面和实测夹指行程决定抬升或终止。实验开始时夹爪已对准剪刀，抬升路径固定。

[![第一轮根据标定后的 RGB-D 坐标判断是否闭爪，第二轮结合新画面和夹指行程决定是否抬升。](turns.svg)](turns.svg)

[接入说明](../../TRON2.zh-CN.md) · [RGB-D 与 SAM3 实测](../../VISION.zh-CN.md) · [两轮结果](../../TURNS.zh-CN.md) · [推理端](../../src/fast_rua/envs/tron2/guided.py) · [仿真端](../../src/fast_rua/envs/tron2/multiturn.py) · [单次动作基线](architecture.svg) · [RoboDojo 架构](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/docs/tron2/architecture.svg)

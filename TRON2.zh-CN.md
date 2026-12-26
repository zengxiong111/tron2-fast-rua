# 用 Fast-RUA 验证 TRON2 单次抓取

使用真机六章接口进行三路 RGB-D 观察和双臂运动学预演，见[原厂夹爪 Harness](docs/tron2/harness.zh-CN.md)。

[两轮决策与空间判断](TURNS.zh-CN.md)使用闭爪后的新观测决定是否抬升。下文保留单次动作实验。

本分支基于 [Fast-RUA 5fcb7f3](https://github.com/roboterax/Fast-RUA/tree/5fcb7f31287f9276d87aa2b83fcdd54bbccd96e1)。新增的 [Tron2Env](src/fast_rua/envs/tron2/env.py) 使用上游的 StatefulEnv、SimulatorProcess、JsonBlockProtocol 和 Episode。原 X5 接口保持不变。

[接口对照与离线回放](docs/tron2/alignment.zh-CN.md)说明所需仿真分支、像素约定、夹爪行程和 SDK 抓取点。单轮与两轮入口均会在启动 Kit 前检查仿真依赖。

## 视觉决策与执行框架

[![TRON2 视觉决策与执行框架图。Ubuntu 将首帧发往 Mac，先用 SAM3 定位，再由 Fast-RUA 独立选择夹爪动作。Ubuntu 校验后执行，并记录 RoboDojo 奖励。](docs/tron2/architecture.svg)](docs/tron2/architecture.svg)

图中是[视觉实测](VISION.zh-CN.md)使用的双机配置。[仿真端](src/fast_rua/envs/tron2/env.py)启动 Kit 并复位场景。[推理端](src/fast_rua/envs/tron2/vision.py)先用 SAM3 定位剪刀，再将首帧彩色图和文字交给 [Fast-RUA-4B-SFT](src/fast_rua/envs/tron2/infer.py)。定位坐标只用于执行前检查，模型看不到物体真值。

每回合只请求一次模型决策。等待期间，[控制回调](src/fast_rua/envs/tron2/worker.py)按仿真时间以 25 Hz 轮询。到第 4,800 步仍无动作就报超时。接令后由 [RoboDojo 控制闭环](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/docs/tron2/architecture.svg)执行夹爪和抬升命令。[回合入口](src/fast_rua/envs/tron2/__main__.py)将复核后的结果写入 Episode。

下文的脚本基线直接指定夹爪动作，跳过相机和模型。[等待对照](src/fast_rua/envs/tron2/delay.py)则保留首帧，用固定时长模拟推理延迟。

## RTX 5080 实测

2026 年 12 月 23 日在 Ubuntu 24.04 上运行，使用 Isaac Lab 2.3.0、Isaac Sim 5.1.0、CPU PhysX、QEMU TCG 和原厂 V2.8.7 Arm 控制器。每行都重新启动了 Kit、控制器及同一布局。9 个物体的初始位姿、双臂关节角与手指初态在记录精度内一致。

| Fast-RUA 回合 | RoboDojo 轨迹 | 物理步数 | 仿真时间 | 剪刀升高 | 官方奖励 |
| --- | --- | ---: | ---: | ---: | ---: |
| [闭爪试跑](validation/tron2/pilot-episode.json) | [59 周期](validation/tron2/pilot-dojo.json) | 2,360 | 2.36 s | 100.157 mm | 1 |
| [闭爪复测](validation/tron2/close-episode.json) | [59 周期](validation/tron2/close-dojo.json) | 2,360 | 2.36 s | 100.167 mm | 1 |
| [开爪对照](validation/tron2/open-episode.json) | [200 周期](validation/tron2/open-dojo.json) | 8,000 | 8.00 s | 约 0 mm | 0 |

开爪时左臂执行同一抬升轨迹并到位，剪刀留在桌面，任务按步数上限结束。闭爪时目标升高超过 10 cm，原生任务提前结束，未完成的轨迹随会话清理显示为 `reset/episode_ended`。三次进程退出码均为 0。官方得分只使用锁定版的任务结果。`pickup_passed` 额外检查其他物体在 25 Hz 采样点的上升量不超过 5 cm。

试跑和开爪对照启动后，验证器又加入了左臂指令类型、分组、发布帧数和轨迹结束状态检查。闭爪复测使用更新后的验证器。[离线回归](tests/tron2/test_records.py)用最终代码逐帧核对三份原始记录、复算 Episode，并确认把开爪和闭爪指令对调时三份记录均被拒绝。

## 现场复现

1. 在 Ubuntu 安装 Isaac Lab 并按 [RoboDojo 分支的准备步骤](https://github.com/zengxiong111/tron2-robodojo/blob/1f6d61923937f459c030ac0102b8f81108301fe8/TRON2.zh-CN.md) 准备仿真运行时、XPolicyLab、资产与项目依赖。先通过独立的 `--pickup`。
2. 在同一 Bash 会话从三个仓库的父目录执行下列命令。目录已存在时跳过克隆。使用新的输出目录，防止误读旧记录。

```bash
git clone -b tron2 https://github.com/zengxiong111/tron2-fast-rua.git
export RUA="$PWD/tron2-fast-rua" SIM="$PWD/tron2-sim" DOJO="$PWD/tron2-robodojo"
export TRON2_RUNTIME="$SIM/runtime"
export PYTHONPATH="$RUA/src:$DOJO:$SIM:$DOJO/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$RUA"
python -m fast_rua.envs.tron2 --out results/close
python -m fast_rua.envs.tron2 --open-gripper --out results/open
```

闭爪命令要求奖励为 1 且通过附加过滤。开爪对照要求奖励为 0。任一不符时 CLI 会以非零状态退出。每次生成 `episode.json`、`dojo/result.json` 和 `tron2-1.log`。无需启动模型、Ray、SAM3 或训练服务。依赖的仿真代码使用 [TRON2-Mani-Sim 4314769](https://github.com/zengxiong111/tron2-mani-sim/tree/4314769dd67dfd06c1c87b743c828fc47d598400) 中的模型接口和 [TRON2 RoboDojo 1f6d619](https://github.com/zengxiong111/tron2-robodojo/tree/1f6d61923937f459c030ac0102b8f81108301fe8) 中的回调。

## 接口与限制

- [启动入口](src/fast_rua/envs/tron2/__main__.py)使用 Linux 的原生模拟器进程，单个环境、单次动作、每个回合独立初始化。`open()` 返回真实左右臂各 7 轴角度及左侧两指行程，不提供物体真值或图像。
- 首帧后须立即调用 `step({"left": {"close": 1, "lift": 1}})`。将 `close` 改为 0 即保持开爪。只允许一次预设左臂抬升。第 160 个物理步发出夹爪指令，第 800 步发出抬升指令。[执行进程](src/fast_rua/envs/tron2/worker.py)只在首帧等待输入，最长 5 秒，等待时物理步进暂停。
- 一次 Fast-RUA 动作对应一次 Episode 更新。RoboDojo 的 25 Hz 周期数另记于 `control_cycles`，每个周期包含 40 个 1 ms 物理步。
- 目标固定为布局 0 的剪刀，开局已对准。本节仅覆盖单次预设动作。视觉与两轮决策见[后续实测](TURNS.zh-CN.md)。随机场景、吞吐和 GRPO 训练仍未验证。

在本仓库根目录执行 `PYTHONPATH=src python -m unittest discover -s tests/tron2 -v` 即可离线检查记录和接口。Ubuntu 上 10 项全部通过，macOS 会跳过 Linux 进程专用项。

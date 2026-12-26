# TRON2 在同一回合中先夹持，再决定是否抬升

2026 年 12 月 23 日，两次 RoboDojo General Pickup 实测均在同一回合完成两次观测、两次 Fast-RUA-4B-SFT 推理和两次独立发令。每次都先闭爪，再用新图像和两指行程决定抬升，官方奖励序列均为 `[0, 1]`。环境为 Ubuntu RTX 5080、CPU PhysX 和原厂 V2.8.7 控制器，模型与 SAM3 在 Mac 本地运行。

[![两轮决策框架图。首次定位后决定夹爪动作，第二次观察后决定是否抬升，再检查等待期漂移并判分。](docs/tron2/turns.svg)](docs/tron2/turns.svg)

这是固定布局 0、预对准左手、一次夹持和一次抬升的两轮协议。原来的[单次动作基线](VISION.zh-CN.md)仍可使用。新协议不支持任意长度的操作序列、自由接近、重抓或策略训练。两个回合不能估计随机布局下的成功率。

## 两轮实测

| 版本 | 第一次发令 | 第二帧 | 第二次发令 | 终局 | 剪刀升高 | 深度复核 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [试跑](validation/tron2/turns/trial/episode.json) | 2,320 | 3,200 | 3,840 | 5,440 | 103.571 mm | [15 帧通过](validation/tron2/turns/trial/audit.json) |
| [在线漂移检查](validation/tron2/turns/guarded/episode.json) | 2,360 | 3,200 | 3,840 | 5,400 | 100.048 mm | [15 帧通过](validation/tron2/turns/guarded/audit.json) |

表中时间均为从复位算起的 1 ms 物理步。试跑只在回放时补查等待期间的漂移。第二次实测已在下发抬升命令前检查。两次都在达到官方门槛后提前终止，轨迹清理时记录为 `reset/episode_ended`。分别保留[第一条轨迹](validation/tron2/turns/trial/dojo.json)和[第二条轨迹](validation/tron2/turns/guarded/dojo.json)。

| 第 0 步，判断剪刀是否在指间 | 第 3,200 步，复查闭爪后的开口 |
| --- | --- |
| ![第一帧](validation/tron2/turns/guarded/turn-1.png) | ![第二帧](validation/tron2/turns/guarded/turn-2.png) |

1. [推理端](src/fast_rua/envs/tron2/guided.py)先把 [SAM3 检测点](validation/tron2/turns/guarded/location.json)变换到实测手指坐标系。4B 读取本轮彩色图、任务与几何描述，提议 `close` 或 `hold`。距离边界太近、候选不唯一或数据无效时跳过这次模型调用，保持张开。明确在指间外时，检查器会否决闭爪。
2. [仿真端](src/fast_rua/envs/tron2/multiturn.py)收到命令后，至少再运行 640 步，并在下一个 400 步采样点取得新图和新关节反馈。第二次实测中，等待两次决策分别用了 27.20 和 8.39 墙钟秒。仿真一直在推进，25 Hz 回调负责检查是否收到了动作。
3. 第二轮独立请求 `lift` 或 `abort`。该轮两指行程约为 28.71 和 28.63 mm，剩余开口约 22.66 mm。只有上一轮闭爪、两指各移动 5 至 39 mm、两指行程差和中点漂移均不超过 3 mm 才允许抬升。这是当前夹爪的经验条件，无法替代力传感器。中止时不再发抬升命令，等待任务结束。
4. 在闭爪后即将抬升时，宿主再次对比第二帧。任一手指漂移超过 3 mm，或左臂任一关节角偏差超过 0.01 rad，都会拒绝发令。本次最大偏差为 0.026 mm 和 0.000013 rad。随后还需通过 RoboDojo 的手腕、双臂和桌面轨迹预检。此检查不能发现所有持物滑脱。

## 之前的空间反例

[原始对照](VISION.zh-CN.md)中，模型只看 RGB 和相同文字，首帧与抬高后的判断都与指间几何相反。本次在这两张图上开发提示，调整了输入和动作格式，未更新权重。传给模型的是[实测几何关系](https://github.com/zengxiong111/tron2-robodojo/blob/tron2/tron2_robodojo/spatial.py)、局部坐标和边界，未提供物体真值。该对照验证的是加入传感信息后的系统行为，不能说明模型仅凭图像已学会空间判断。

| 物理步 | 位置关系 | 4B 提议 | 检查后动作 |
| --- | --- | --- | --- |
| [0](validation/tron2/turns/probe-v2/frame-0000.json) | 指尖以内 4.36 mm | 闭爪 | 闭爪 |
| [4,000](validation/tron2/turns/intermediate/frame-4000.json) | 指尖以内 4.36 mm | 闭爪 | 闭爪 |
| [4,400](validation/tron2/turns/intermediate/frame-4400.json) | 越过边界约 0.35 mm，小于 2.69 mm 缓冲 | 未调用 | 保持张开 |
| [4,800](validation/tron2/turns/intermediate/frame-4800.json) | 指尖以下 24.01 mm | 保持张开 | 保持张开 |
| [7,600](validation/tron2/turns/probe-v2/frame-7600.json) | 指尖以下 130.67 mm | 保持张开 | 保持张开 |

[第一版提示](validation/tron2/turns/probe-v1/)混淆了目标和夹爪谁在上方，模型在第 7,600 步仍提议闭爪，几何检查成功拦截。第二版明确写出目标在指尖下方。中间三帧是固定提示后另选的过渡位置。五帧均来自同一个空手对照，均为离线推理，没有驱动仿真。仓库保存首末两帧输入和中间帧的定位、摘要与输出，中间原始图像保留在实验机。

## 复现与检查

先按[跨仓库接口对照](docs/tron2/alignment.zh-CN.md)检查仿真分支和 RGB-D 投影。下列版本号保留原实验环境。

沿用[视觉实测的双机准备](VISION.zh-CN.md)，两台机器都更新到本仓库及 [TRON2 RoboDojo fc67a9f](https://github.com/zengxiong111/tron2-robodojo/tree/fc67a9ff1839fbf6c0d7724442f1cff3797a7df8)。推理端也要准备 [TRON2-Mani-Sim](https://github.com/zengxiong111/tron2-mani-sim/tree/codex/embedded-control-runtime) 的 DACH 模型，安装 MuJoCo、NumPy、Pillow 和 SAM3 依赖。推理端使用同一个 Python 环境，`llama-server` 在 PATH 中，`WEIGHTS` 和 `SAM3` 指向本地已获授权的权重目录。从 Fast-RUA 根目录运行，替换 SSH 别名与远端父目录。每次选择新的输出目录。

```bash
export PYTHONPATH="$PWD/src:$PWD/../tron2-robodojo:$PWD/../tron2-sim${PYTHONPATH:+:$PYTHONPATH}"
export TRON2_RUNTIME="$PWD/../tron2-sim/runtime"
export HF_HUB_OFFLINE=1
python -m unittest discover -s tests/tron2 -v
python -m fast_rua.envs.tron2.guided probe --weights "$WEIGHTS" --out results/probe
python -m fast_rua.envs.tron2.guided client --weights "$WEIGHTS" --sam3 "$SAM3" \
  --out results/client -- ssh -T gpu-host \
  'cd /path/to/work && source activate.sh && python -m fast_rua.envs.tron2.multiturn --out results/turns'
```

`probe` 复用已记录的 SAM3 定位，对首末两张图重新运行 4B。`client` 启动实时双向通信。每轮用独立的请求标识、回合编号、物理步和两份文件摘要绑定结果。宿主只接收限定的动作字符串，信任推理端对空间与夹持条件的判断。不要把该接口作为不可信网络服务。两轮的接令截止分别为第 5,200 和 6,320 步，超时按运行故障报告。

[离线回放测试](tests/tron2/test_guided.py)逐步对照执行轨迹，解析原始模型回答，重建两段奖励。第二轮实测的两组 PNG 与 NPZ 随仓库保存。完整深度序列留在实验机，重算全程几何需要使用完整的服务端 `results/turns/dojo` 目录。

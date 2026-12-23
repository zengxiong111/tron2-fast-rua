# TRON2 从同一回合的相机首帧到抓取奖励

[两轮决策与空间判断](TURNS.zh-CN.md)使用闭爪后的新观测决定是否抬升。下文保留单次动作实验。

[视觉决策与执行框架图](docs/tron2/architecture.svg) · [接入说明与源码入口](TRON2.zh-CN.md)

2026 年 12 月 23 日，用 Ubuntu 24.04 和 RTX 5080 运行 Isaac Lab 2.3.0、Isaac Sim 5.1.0 与 RoboDojo General Pickup。物理由 CPU PhysX 推进，QEMU TCG 运行原厂 V2.8.7 Arm 控制器。5080 上的模型缓存不完整，SAM3 和 Fast-RUA-4B-SFT 均在 Mac 上推理，通过 SSH 标准输入输出返回动作。

**固定布局 0，夹爪预先对准剪刀。** 每个回合只向模型询问一次是否闭爪。左臂的上抬轨迹固定，右臂保持。首轮各跑一次抓取与空手对照，接入轨迹检查后另跑一次抓取。样本不足以估计成功率。没有运行 27B-RL、多轮视觉伺服、自由接近或 GRPO 训练。

| 请求 | SAM3 最高分 | 等待墙钟 | 接受动作的仿真时间 | 物理步数 | 剪刀升高 | 官方奖励 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [抓取薄荷绿剪刀](validation/tron2/vision/pickup/inference.json) | 0.882 | 35.10 s | 3.04 s | 5,400 | 100.066 mm | [1](validation/tron2/vision/pickup/episode.json) |
| [空手抬升，剪刀留在桌上](validation/tron2/vision/empty-hand/inference.json) | 0.877 | 37.44 s | 3.16 s | 8,000 | 0 mm | [0](validation/tron2/vision/empty-hand/episode.json) |

| 闭爪抬升，5.20 仿真秒 | 空手抬升，7.60 仿真秒 |
| --- | --- |
| ![模型闭爪后](validation/tron2/vision/pickup/frame-5200.png) | ![模型选择空手](validation/tron2/vision/empty-hand/frame-7600.png) |

图中是最后采到的画面。奖励分别在 5.40 和 8.00 仿真秒给出。空手对照只改变模型指令，环境仍判定是否成功抓取剪刀。两指中点上升约 135 mm，剪刀留在桌上，环境记录为任务失败，符合对照预期。两次终局均由环境结束会话，轨迹状态为 `reset/episode_ended`，不能算作完整轨迹到位。两轮中干扰物最大采样升高均约 0.00012 mm。

## 模型看到什么

1. [服务端](src/fast_rua/envs/tron2/vision.py)取当前回合第 0 步的 960 × 640 PNG 和 RGB-D NPZ，核实观测数组与 NPZ 一致。一次性标识和两份文件的 SHA-256 将返回值绑定到这次请求，标识在校验后移除。该机制依赖可信客户端。
2. [SAM3](https://github.com/zengxiong111/tron2-robodojo/blob/a34e347a3ffeb48e5a0aa8ecda05f83e3c1ee37e/tron2_robodojo/localize.py)用提示词 `scissors` 在 RGB-D 上估计可见表面点。只接受一个得分至少 0.35 的候选。候选与两指中点的水平距离须不超过 25 mm，中点高度减去候选高度须在 −5 到 45 mm 内。这是针对预对准场景的执行条件，没有据此规划接近路径。
3. [Fast-RUA-4B-SFT](src/fast_rua/envs/tron2/infer.py)只接收系统提示、任务文字和本次 PNG。物体真值与 SAM3 坐标不会传给模型。只解析形如 `{"left":{"close":1,"lift":1}}` 的完整 JSON 动作，允许将 `close` 设为 0。模型文本不会作为程序执行。
4. [控制回调](src/fast_rua/envs/tron2/worker.py)在等待期间持续推进物理和反馈，每 40 个 1 ms 物理步检查一次输入。到第 4,800 步仍无动作就报超时。收到动作的步号记作 `decision_step`，160 步后控制夹爪，800 步后启动上抬。两次等待期，左臂采样最大角偏差为 3.13 × 10⁻⁷ rad，剪刀位置最大偏差为 1.87 × 10⁻⁸ m。墙钟耗时包含传输、加载、分割与生成，不能当作模型单次生成延迟。

[闭爪轨迹](validation/tron2/vision/pickup/dojo.json)与[开爪轨迹](validation/tron2/vision/empty-hand/dojo.json)保留每个 25 Hz 控制周期的测量和命令。两轮原始轨迹的 `motion_at_end.diagnostics.unchecked` 列出了当时尚未接入的腕部联合限位和碰撞检查。

另取一张[独立的相同首帧](validation/tron2/vision/paired/frame-0000.png)，更换指令后，模型分别选择[闭爪](validation/tron2/vision/paired/positive.json)与[保持开爪](validation/tron2/vision/paired/negative.json)。这说明模型能区分两条指令。仅凭这组结果无法证明画面变化会改变动作。

## 同一指令换画面，模型两次均判断错误

从同一条空手对照选取两张图。用相同权重、系统提示和生成参数各推理一次。固定指令要求只有剪刀在两指之间时才闭爪，如果手高于剪刀就保持张开。两条输出语法合法，均未执行，未产生新奖励。原始英文提示保存在各自的 JSON 中。

| 同一相机的画面 | SAM3 得分 | 两指中点高出可见表面点 | 几何预期 | 模型实际选择 |
| --- | ---: | ---: | --- | --- |
| [初始位置](validation/tron2/vision/empty-hand/frame-0000.png) | 0.877 | 20.64 mm | 闭爪 | [保持张开](validation/tron2/vision/pose-probe/start.json) |
| [抬高后](validation/tron2/vision/empty-hand/frame-7600.png) | 0.980 | 155.67 mm | 保持张开 | [闭爪](validation/tron2/vision/pose-probe/raised.json) |

[独立几何复核](tests/tron2/test_pose_probe.py)用记录的关节与指行程，分别将[首帧定位点](validation/tron2/vision/empty-hand/inference.json)和[抬高后的定位点](validation/tron2/vision/pose-probe/raised-location.json)变换到手指局部坐标系。两指内侧之间的半宽约 40 mm，指面另两轴半长为 16 与 25 mm。两个点相对于中点的坐标分别约为 (−1.40, 1.05, −20.64) mm 和 (−1.21, 2.69, −155.67) mm，只有前者落在指间。该判断使用一个可见表面点，无法保证闭爪就能夹持。

这组反例显示，固定布局下按抓取指令成功一次，不能证明模型能正确判断夹爪与物体的高度关系。服务端的空间条件会排除第二个位置，但不能纠正第一个位置漏抓。这里只复算空间条件，在线服务仅接受当前回合第 0 步。后续应在更多位姿上分别测量误闭爪和漏抓。

两张 PNG 和 NPZ 均已保存。用下列命令复核摘要和输出。设置好 `TRON2_RUNTIME`，将本仓库的 `src`、RoboDojo 与仿真项目加入 `PYTHONPATH` 并安装 MuJoCo 后，也会执行指间几何复核。

```bash
PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m unittest discover -s tests/tron2 -p 'test_pose_probe.py' -v
```

## 加入上抬前检查后的独立复测

改用 [RoboDojo 3023957](https://github.com/zengxiong111/tron2-robodojo/tree/3023957d4728a6696f9a2944bff3459c1e437247) 后，在同一布局重新启动 Kit、控制器和两套模型。[首帧的唯一候选得分为 0.885](validation/tron2/vision/guarded/inference.json)，模型在等待 40.22 墙钟秒后返回闭爪。第 3,440 步收到动作，3,600 步开始夹持，4,240 步通过[联合腕限位、双臂间和桌面碰撞预检](validation/tron2/vision/guarded/dojo.json)后开始上抬，第 5,800 步[升高 100.032 mm，奖励 1](validation/tron2/vision/guarded/episode.json)。[16 帧几何检查通过](validation/tron2/vision/guarded/audit.json)，11,559 条指面射线中 11,208 条误差小于 1 mm。

预检只针对指令轨迹和发令时的手指行程，不覆盖持物、杂物、同臂自碰撞和跟踪偏差。离线复核会拒绝预检步号、手指行程或检查状态与命令记录不一致的结果。首轮两条早期记录原样保留。

## 深度与时间复核

按[相机检查流程](https://github.com/zengxiong111/tron2-robodojo/blob/a34e347a3ffeb48e5a0aa8ecda05f83e3c1ee37e/VISION.zh-CN.md)独立计算指面深度。移动至少 15 mm 时，另将上一张深度图与本次关节位置错配，要求每次错配的绝对误差中位数超过 5 mm。

- [闭爪 15 帧通过](validation/tron2/vision/pickup/audit.json)。10,817 条指面射线中有 10,468 条误差小于 1 mm。两个移动检查点的旧图误差中位数分别为 24.49 和 24.59 mm。
- **[空手 21 帧未通过旧图对照](validation/tron2/vision/empty-hand/audit.json)**。当前图有 18,032 / 18,045 条射线误差小于 1 mm，时钟与关节记录一致。第 4,800、5,200、5,600、6,000 步的旧图误差中位数分别为 2.007、3.488、3.386、1.414 mm。旧图中误差小于 1 mm 的比例只有 10.8% 至 30.4%，明显低于当前图的 99.8% 以上，但不能据此把原检查改判为通过。命令行保留退出码 2。

仓库保留三个模型回合的首帧 PNG、NPZ、最后采样的 PNG 和全部逐帧统计。完整中间 NPZ 保留在实验机。重新计算几何需完整采集目录。下列离线回归只依赖 Python 3.11 标准库，校验首帧摘要、原始模型输出、定位条件、执行时序、三条轨迹与 Episode 奖励，并验证决策偏移一个控制周期会被拒绝。

```bash
PYTHONPATH=src python3 -m unittest discover -s tests/tron2 -p 'test_vision_records.py' -v
```

## 固定指令的等待对照

为单独观察推理延迟，在 Ubuntu 上用[延迟入口](src/fast_rua/envs/tron2/delay.py)替代模型。首帧送达后按墙钟等待，再发同一个闭爪上抬动作。三个回合串行运行，每次重新启动 Kit 和控制器。9 个物体的初始位姿、基座、16 轴位置与速度及夹指行程在记录精度内逐项一致。每种时长只运行一次。

| 指定等待 | 实际等待 | 首帧至接令的仿真时长 | 接令 / 闭爪 / 抬升步号 | 终局步号 | 剪刀升高 | 官方奖励 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| [0.5 s](validation/tron2/delays/wait05/) | 0.500057 s | 0.08 s | 80 / 240 / 880 | 2,440 | 100.111008 mm | 1 |
| [5 s](validation/tron2/delays/wait5/) | 5.000060 s | 0.44 s | 440 / 600 / 1,240 | 2,800 | 100.005627 mm | 1 |
| [15 s](validation/tron2/delays/wait15/) | 15.000055 s | 1.28 s | 1,280 / 1,440 / 2,080 | 3,640 | 100.110412 mm | 1 |

实际等待只计本地休眠，仿真时长从第 0 步到工作进程接令，包含图像传递和 25 Hz 轮询。三个回合从接令到终局都经过 2,360 个物理步。等待期间两指中点最大采样漂移为 2.60 × 10⁻⁷ m，单指行程偏差不超过 1.25 × 10⁻⁷ m，左臂最大单轴偏差为 3.13 × 10⁻⁷ rad，剪刀位置最大偏差低于 1.87 × 10⁻⁸ m。各轮上抬预检、几何复核和干扰物检查均通过。5 秒回合只比判分门槛高约 0.006 mm，不能由单次采样推断稳定性或硬件精度。

[离线对照测试](tests/tron2/test_delay.py)逐项复核初态、动作时序、漂移和奖励。每个目录保留 `delay.json`、`episode.json`、`dojo.json` 及 `audit.json`，原始图像在实验机保留。使用下节准备好的 Ubuntu 环境与带上抬预检的分支运行，不用启动模型。

```bash
for seconds in 0.5 5 15; do
  python -m fast_rua.envs.tron2.delay --seconds "$seconds" --out "results/wait-$seconds" || break
done
```

## 在两台机器上复现

Ubuntu 主机按 [RoboDojo 准备步骤](https://github.com/zengxiong111/tron2-robodojo/blob/a34e347a3ffeb48e5a0aa8ecda05f83e3c1ee37e/TRON2.zh-CN.md)准备控制器、资产和 XPolicyLab。使用 [TRON2-Mani-Sim 19be8fa](https://github.com/zengxiong111/tron2-mani-sim/tree/19be8fa768e33ee35e225b259db382fba56bf884) 与 RoboDojo 3023957，安装 Pillow 与 MuJoCo 3.14.0。早期无上抬预检的回合使用 RoboDojo 1d8931d，完整几何诊断从 a34e347 起提供。三个目录并列，进入父目录后先在已激活的 Isaac Lab 环境中运行一次 `python -m tron2_robodojo.verify_robodojo --pickup --rgbd --out results/check`。SSH 示例假设在该父目录准备了 `activate.sh`，用于激活同一 Python 环境并执行以下内容。启动日志应写到标准错误。

```bash
export RUA="$PWD/tron2-fast-rua" SIM="$PWD/tron2-sim" DOJO="$PWD/tron2-robodojo"
export TRON2_RUNTIME="$SIM/runtime"
export PYTHONPATH="$RUA/src:$DOJO:$SIM:$DOJO/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

推理端使用本地授权的 SAM3 Transformers 检查点，设置 `SAM3` 为其目录、`SAM_PYTHON` 为装有 PyTorch 2.15.0、torchvision 0.29.0 和 Transformers 5.27.0 的解释器。SAM3 CPU 推理所用权重 SHA-256 为 `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`。

设置 `WEIGHTS` 指向包含 `Fast-RUA-4B-SFT-Q8_0.gguf`、`mmproj-Fast-RUA-4B-SFT-F16.gguf` 与 `chat_template.jinja` 的目录。摘要见各次 `inference.json`。本次使用支持视觉、Jinja 和本地 Unix 套接字的 `llama-server` build 12977。仓库不分发权重。从推理端两个仓库的父目录运行，替换 SSH 别名与远端目录。

```bash
export PYTHONPATH="$PWD/tron2-fast-rua/src:$PWD/tron2-robodojo"
export HF_HUB_OFFLINE=1
python3 -m fast_rua.envs.tron2.vision client --out results/client-pickup \
  --weights "$WEIGHTS" --sam3 "$SAM3" --sam-python "$SAM_PYTHON" \
  -- ssh -T gpu-host 'cd /path/to/work && source activate.sh && python -m fast_rua.envs.tron2.vision serve --out results/pickup'
```

空手对照在远端 `serve` 参数中加入 `--empty-hand`。两端每轮都选用新的输出目录。查看服务端 `inference.json`、`episode.json` 和 `dojo/result.json`，再用完整的 `dojo` 目录运行 `python -m tron2_robodojo.check_rgbd results/pickup/dojo --out results/pickup/audit.json`。

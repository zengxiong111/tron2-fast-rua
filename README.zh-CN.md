# TRON2 Fast-RUA

[English](README.md) · **简体中文** · [快速预演](#原厂夹爪预演) · [产线扫码](#长春职大产线窄柜取件与扫码) · [柜内取件](#isaac-sim-柜内取件放桌) · [上游 Fast-RUA](docs/upstream.zh-CN.md)

让 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 通过头部和双腕相机观察场景，在 **MuJoCo** 或 **Isaac Sim** 中控制 TRON 2 双臂、夹爪、移动底盘和升降柱。

本仓库的 [Harness](harness/src/rua_harness/benches/tron2) 把模型输出转换为动作，并检查可达性和碰撞。[tron2-mani-sim](https://github.com/zengxiong111/tron2-mani-sim/blob/main/README.zh-CN.md) 负责运控和动力学闭环。[真机部署仓库](https://github.com/bcTiann/Fast-RUA-TRON2) 提供接口与原厂资源参考。下方命令只运行仿真。

## 原厂夹爪预演

在 macOS 或 Linux 上使用 Python 3.12。下面以全新目录为例，三个仓库并排放置。已有匹配版本时可跳过克隆和切换版本。

```bash
git clone https://github.com/zengxiong111/tron2-fast-rua.git
git clone https://github.com/zengxiong111/tron2-mani-sim.git
git clone https://github.com/bcTiann/Fast-RUA-TRON2.git
git -C Fast-RUA-TRON2 checkout 67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0
cd tron2-fast-rua

python3.12 -m venv .venvs/tron2
source .venvs/tron2/bin/activate
python -m pip install -r harness/requirements-tron2.txt
export SIM="$PWD/../tron2-mani-sim"
export REAL="$PWD/../Fast-RUA-TRON2"
export PYTHONPATH="$PWD/harness/src:$SIM"
python "$REAL/harness/scripts/tron2/fetch_mujoco_assets.py"
export TRON2_OEM_ROOT="$REAL/harness/src/rua_harness/assets/tron2/DACH_TRON2A"

python -m rua_harness.benches.tron2 --smoke --camera-bundle nominal --out results/tron2-oem
```

预演使用标称相机参数，无需模型权重、控制器虚拟机或 Isaac Sim。双臂依次移动到固定色块上方并归位。打开终端打印的 `result.json`，确认 `smoke_passed` 为 `true`。`frames/` 保存三路画面。预演只验证运动学，抓取能力需用动力学任务验证。

若要显示双腕 D405 的原厂机身和支架，按 [DAM 资产说明](docs/tron2/setup.zh-CN.md#dam-移动双臂)设置 `TRON2_DACH_MESHES`。使用实测标定时，将 `nominal` 换成标定包路径。

## 动力学任务

先按[闭环抓取指南](docs/tron2/setup.zh-CN.md#原厂控制器闭环抓取)准备原厂 V2.8.7 控制器。下表参数接在 `python -m rua_harness.benches.tron2` 后。

| 任务 | 参数 | 运行条件 |
| --- | --- | --- |
| 抓起自由方块 | `--pickup` | 固定策略，无需模型 |
| 抓取、搬运、放下 | `--pick-place` | 固定策略，无需模型 |
| Fast-RUA 桌面搬放 | `--agent` | [模型服务](docs/tron2/setup.zh-CN.md#模型自主搬放) |
| 移动双臂靠近桌面并搬放 | `--agent --dam-xml "$DAM_XML"` | 模型服务和 [DAM 资产](docs/tron2/setup.zh-CN.md#dam-移动双臂) |

## 长春职大产线窄柜取件与扫码

移动 TRON2 通过 Isaac Sim 原生 PhysX 完成窄柜取件、搬运、精放、扫码和退场。第六轮从冷启动连续运行 **45.479 仿真秒**，无续跑。Fast-RUA 根据头部和双腕相机图像逐轮生成受限 Python 调用，20 次调用中有 3 次被拦截后自行纠正，最终调用 `robot.finish()` 并收到确认。

在 200 mm 净空、1 kg 圆件场景中，放置偏差为 **1.997 mm**，读码为 `TEST-CC-001`，底盘后退 174.31 mm。Mani-Sim 记录的转向力矩指令峰值为 9.001 Nm，未触及 10 Nm 硬限。调轮最大前移 7.71 mm，超过原 5 mm 限制，本次空旷工位允许 15 mm。仍依赖详细工序提示、固定进柜角和标定工位，仅验证单场景。

[复现步骤](docs/tron2/changchun/mobile-python.md) · [执行记录](docs/tron2/changchun/cold-start.json) · [扫码图](docs/tron2/changchun/cold-start.png) · [历次实验](docs/tron2/changchun/README.md)

## Isaac Sim 柜内取件放桌

按[相机与模型配置](docs/tron2/setup.zh-CN.md)准备 Fast-RUA-4B-SFT 和移动双臂。再按 [Mani-Sim 实时 RGB-D 指南](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)启动整机物理和 RTX 相机进程。两端需使用一致的标定。

| 策略 | 模型收到的信息 | 500 克工件实测 |
| --- | --- | --- |
| [单句定位与搬放](docs/tron2/visual-grounding.md#中文) | 一句任务和三张原图，模型选点并生成计划，执行器闭环控制 | [完成取件放桌](docs/tron2/single-task-visual.json)，稳定 1.145 秒 |
| [单句逐动作控制](docs/tron2/single-task.md#中文) | 一句任务和头部、左右腕原图 | [双腕 D405 复测](docs/tron2/single-task-d405.json)未抓起工件，抬升 0 毫米 |
| [几何引导](docs/tron2/native-cabinet.md#中文) | 图像、状态、可行抓姿和位移候选 | [第 4 轮](docs/tron2/native-cabinet-run.json)完成取件和放桌，稳定放置 1.108 秒 |

单句实验只发送下面这句任务指令。

> Take the metal workpiece out of the cabinet and place it on the wooden table.

整机实验只验证了一个桌位，柜门已打开，头部固定。几何引导组前三轮未完成任务。

## 更多资料

- **接口与调试**　[相机标定](docs/tron2/setup.zh-CN.md#头部与双腕相机) · [Harness 运行记录](docs/tron2/harness.zh-CN.md) · [真机接口对照](docs/tron2/alignment.zh-CN.md)
- **其他实验**　[MuJoCo 取件](docs/tron2/cabinet.zh-CN.md) · [斜向抓取](docs/tron2/angled-cabinet.md#中文) · [RoboDojo 两轮抓取](TURNS.zh-CN.md)
- **上游项目**　[模型权重](docs/upstream.zh-CN.md#模型权重) · [训练与评测](docs/upstream.zh-CN.md#快速开始) · [论文引用](CITATION.bib)

[文档索引](docs/README.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE)

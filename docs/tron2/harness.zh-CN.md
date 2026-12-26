# TRON2 原厂夹爪与 Fast-RUA Harness

这个入口用 [Fast-RUA-TRON2 67b8b5f 的六章配置](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/prompts/tron2)预演双臂动作。它加载 Mani-Sim 的原厂四连杆模型，复用 Fast-RUA 的持续 Python 会话、相机工具和记录格式。整个过程只修改 MuJoCo 中的关节配置，不加载真机 SDK。

另有[两轮剪刀实验](../../TURNS.zh-CN.md)，使用 RoboDojo 平行夹爪、外置相机、受限 JSON 动作和任务奖励。为了保留历史对照，两条路径使用独立入口。

## 在 Mac 或 Linux 复现

在本仓库根目录运行。需要同一轮修改的 `tron2-mani-sim`，包含 `tron2_sim/oem_gripper.py`。下面假设它在相邻目录 `tron2-sim`。新环境用 Python 3.12 安装依赖，已有环境可直接检查。

```bash
export SIM="$PWD/../tron2-sim"
export PYTHONPATH="$PWD/harness/src:$SIM${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r harness/requirements-tron2.txt
python -m rua_harness.benches.tron2 --smoke --out results/tron2-oem
```

本机已准备好 `$SIM/runtime/build/oem/DACH_TRON2A`。新机器若使用[部署仓库](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0)里的资产目录，可先运行下面的命令，再执行上面的检查。安装脚本只下载清单中缺少的网格。也可通过 `--root` 指定带有 XML、清单和网格的其他完整目录。

```bash
export REAL="$PWD/../Fast-RUA-TRON2"
python "$REAL/harness/scripts/tron2/fetch_mujoco_assets.py"
export TRON2_OEM_ROOT="$REAL/harness/src/rua_harness/assets/tron2/DACH_TRON2A"
python -m rua_harness.benches.tron2 --smoke
```

`--smoke` 用固定的本地调用测试[模型代理](../../harness/src/rua_harness/benches/tron2/proxy.py)、[会话](../../harness/src/rua_harness/benches/tron2/session.py)和[动作后端](../../harness/src/rua_harness/benches/tron2/backend.py)。它不运行模型生成的代码。输出目录中有 `result.json`、状态记录和 `frames/` 下的初始、闭爪、双臂悬停及归位图像。

| 本次 MuJoCo 3.3.7 检查 | 结果 |
| --- | --- |
| 头部 RGB 中定位色块，再从光轴深度投影到基座 | 红色 (0.4711, 0.1406, −0.4400) m，蓝色 (0.4688, −0.1392, −0.4400) m |
| 左手上移 1 cm 的预演 | 可达，未改变姿态和预算 |
| 左手闭合与张开 | 共 24 步 |
| 左右手从 Prepare 到各自色块上方 10 cm | 先预演再执行，每臂 55 步 |
| 双臂归位 | 同时插值时夹指相交，改为逐臂规划，检查完整路径后归位，127 步 |

全程 261 个名义动作步。通过条件看 `smoke_passed`。两块物体固定，`success` 为 null。这个实验无法评估实际搬运。Mac 上的 OpenGL 驱动可能报告 `ARB_clip_control` 不可用，深度精度受限。

## 用 Linux Harness 跑模型

Linux 工作进程需要 Landlock 和 seccomp。模型服务通过兼容 OpenAI 的网关提供，默认模型名为 `fast-rua-qwen27b`。可加 `--sam3-url` 使用独立的 SAM3 服务。也可用 `--script 文件.py` 代替网关，按 `# %%` 分隔持续 Python 单元。

```bash
python -m rua_harness.benches.tron2 --prompt tron2 \
  --api-base http://127.0.0.1:48710/v1 --images-max 20 --max-turns 36 --budget-s 600 \
  --instruction 'Locate the blocks, preview a hover above each, and report your evidence.'
```

[六章提示词](../../harness/prompts/tron2)按顺序加载。第一轮附带三路图片。模型通过 `python` 和 `finish` 工具交互，默认最多 36 轮、600 秒、15,000 个动作步。上限 20 张图片，超出后收缩到 14 张。无自动裁判。

## 与真机的边界

- `robot.state()` 的抓取点位于 SDK TCP 局部 −Z 方向 30 mm 处，单位 m，坐标系为 `base_Link`。关节角为 rad，工具角为度。两臂从部署版 Prepare 姿态开始，头部俯仰 0.78 rad。底座固定，腕部相机外参为示意值。
- `robot.goto` 支持绝对、相对、姿态、同步夹爪、预演和慢速计步。直线模式对位置和旋转插值，逐点求解有界 IK。摆动模式对关节插值。自动模式先试直线。按关节最大增量 0.02 rad 和开度最大增量 0.025 采样，检查联动腕限位、双臂、桌面和方块碰撞。离散检查与计步均为仿真估计，无法代替真机规划和现场检查。
- `robot.gripper` 使用 0 到 1 的开度。独立的 `speed` 和 `force` 参数为 0 到 100 的整数，默认均为 50，只记录设置。开度宽度使用部署版分段估计，`robot.state().left["mesh_gap_m"]` 是刚性网格间隙。全开请求返回 `holding=False`，其他请求返回 `None`。
- `robot.home` 保留开度。`robot.wait` 按 40 ms 计步。`contact=True` 会被拒绝。运动学预演不处理软指、接触力、滑落、原厂控制器响应或真实时间。
- `look/image/camera/to_pixel/to_world` 使用同步 RGB-D。可选的 `find/measure` 依赖 SAM3，模型看不到物体真值。三路相机均为 640×480，使用像素中心坐标。

运行 `PYTHONPATH="harness/src:$SIM" python -m pytest -q harness/tests` 检查会话、提示词、序列化和动作。原厂模型测试需要本地资产。

若部署仓库在相邻的 `Fast-RUA-TRON2`，测试还会解析其六章代理及父类，逐项对照 14 个公开方法和属性的参数名、默认值、关键字限制与属性形式。其他目录可设置 `TRON2_DEPLOY_ROOT` 指向部署仓库根目录。该检查只读 Python 源码，不加载 SDK，也不验证真实控制器行为。

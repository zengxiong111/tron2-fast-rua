# TRON2 原厂夹爪与 Fast-RUA Harness

这个入口用 [Fast-RUA-TRON2 67b8b5f 的六章配置](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/prompts/tron2)预演或执行仿真双臂动作。它加载 Mani-Sim 的原厂四连杆模型，复用 Fast-RUA 的持续 Python 会话、相机工具和记录格式。默认模式执行运动学预演。启用动力学时，QEMU 中的 Arm 插件与 MuJoCo 闭环运行。两种模式均不连接真机。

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

## 原厂控制器闭环抓取

下列命令沿用上文的 `SIM`、`PYTHONPATH`、依赖和网格设置。另需配套的 `tron2_sim/oem_runtime.py`、QEMU 和已构建的 V2.8.7 客体。若尚未准备固件，请按 [Mani-Sim 快速复现](https://github.com/zengxiong111/tron2-mani-sim/blob/main/README.zh-CN.md#快速复现)执行到 `runtime/prepare.py`。`VMPool` 会分配独立端口并启动 QEMU，无需运行 `run_vm.sh`。Apple Silicon 上启用 `USE_HVF=1`，Linux 无显示器且已安装 EGL 时可设 `MUJOCO_GL=egl`。

```bash
export TRON2_RUNTIME="$SIM/runtime"
python -m rua_harness.benches.tron2 --pickup --out results/oem
python -m rua_harness.benches.tron2 --pickup --open-gripper --out results/oem
python -m rua_harness.benches.tron2 --pick-place --out results/oem
TRON2_RUN_OEM_VM=1 python -m pytest -q harness/tests
```

三条命令共用 [Harness 代理](../../harness/src/rua_harness/benches/tron2/proxy.py)和[固定策略](../../harness/src/rua_harness/benches/tron2/pickup.py)。策略从头部 RGB 定位红色区域，在中间像素读取深度，得到方块顶面点。左手从 Prepare 姿态附近出发，先到顶面上方 100 mm，再以朝下姿态到顶面以下 5 mm。闭合后需两指都接触外物才会抬升，抬升后再等待 0.8 秒。开爪对照使用相同的空间目标和路径参数。

| 入口 | 验收条件 |
| --- | --- |
| `--pickup` | 最后连续 0.5 秒红块比初始位置高至少 60 mm，且左爪两指各自对它有正法向力 |
| `--pickup --open-gripper` | 全程采样未见提起或指块接触，最终高度变化小于 1 mm。预期 `success=false`、`check_passed=true` |
| `--pick-place` | 抓取达标后沿基座 +Y 搬运 80 mm，途中保持双指夹持。下降、松爪、撤回，再等待 0.6 秒。搬运水平误差和最终三维位置误差均小于 10 mm，最终高度与初始值相差小于 1 mm，指块接触力归零 |

- [动作后端](../../harness/src/rua_harness/benches/tron2/dynamic.py)将经过限位与碰撞采样的 IK 路点送入 ServoJ，使用反馈判定到位。控制器内部的 `diagnostics.unchecked` 表示未注册其可选路径验证回调。Harness 在提交前独立检查路径，驱动另查腕部联动限位。预检允许指夹与目标接触，夹持时在独立副本里预测负载随手部运动的位置。真实仿真中的物体始终由接触、摩擦与重力驱动。
- 原厂 Arm 插件控制手臂。宿主用速度受限的 PD 控制夹爪，`speed=50` 时参考全行程用时 0.30 秒，`force=50` 对应 1 N·m 转矩上限。指块滑动摩擦系数为 1.0，扭转摩擦参数为 0.005 m。以上均为仿真设定。相机挂载来源见 camera_profile.json。
- 物理线程按 1 ms 仿真步交换反馈，推理期间也持续运行。`dry_run=True` 不下发控制目标，不扣动作预算。`step` 是名义 40 ms 动作单位，不包含规划、渲染和稳定等待。实际时间见 `evaluation` 和 `trace.json`。
- `robot.state().left["contacts"]` 只统计与外物接触的夹指数。触桌也可能读到 2。红块真值、专用接触力和评测结果不作为策略输入。每次 `image` 或无掩码 `look` 更新同步观测，后续反投影沿用该帧。
- 每次运行生成 `result.json`、`states.jsonl`、`events.jsonl`、三路 `frames/` 和每 40 ms 采样的 `trace.json`。固定策略不调用语言模型。Linux 的 `--dynamic` 可与 `--script` 或 `--api-base` 配合使用，加载动态版六章提示词，目标为抓起并保持。预演和动力学都拒绝 `contact=True`。

### 闭环实测记录

在 Apple Silicon、MuJoCo 3.3.7、QEMU HVF 和 V2.8.7 Arm 插件上从 Prepare 开始运行。以下是固定场景、固定策略的单次记录，无法据此估计随机抓取成功率。Mac 渲染器报告缺少 `ARB_clip_control`，深度精度受限。

| 记录 | 方块抬升 | 结果 |
| --- | ---: | --- |
| [抓取保持](../../validation/tron2/oem/pickup.json) | 104.19 mm | 双指持续接触且超过抬升门槛 1.996 s |
| [开爪对照](../../validation/tron2/oem/open-control.json) | −0.005 mm | 两指对方块的法向力均为 0 N |
| [搬运放置](../../validation/tron2/oem/pick-place.json) | 104.20 mm | 搬运结束时已持续夹持在门槛以上 3.602 s，松开并撤回后相对视觉目标的三维误差 1.46 mm |

[抬升时的左腕视角](../../validation/tron2/oem/lift_left_wrist.jpg) · [放置并撤回后的头部视角](../../validation/tron2/oem/settle_head.jpg)

搬运记录中 `evaluation.release.success=false` 表示释放后不再满足空中保持条件。全任务是否完成看顶层 `success`，对照是否符合预期看 `check_passed`。

## 模型自主搬放

按[中文首页](../../README.zh-CN.md#模型自主搬放)启动本机 llama.cpp，再运行 `--agent`。该选项自动启用动力学。默认服务是 `http://127.0.0.1:18187/v1`，默认模型是 `Fast-RUA-4B-SFT`。可通过 `--api-base` 和 `--model` 指定支持同一语法约束的服务。服务将收到仿真图像和文字观察。

1. [策略](../../harness/src/rua_harness/benches/tron2/agent.py)用饱和度和亮度筛选两个候选区域。模型看头部相机的桌面裁剪图，选择左侧或右侧的红块。Harness 用候选区域的中位像素和配对深度反投影。该裁剪和候选条件仅适用于当前布景。
2. 每次推理都使用新左腕图、末端所在区域、夹爪开合与接触、已完成动作列表。九个动作名每轮全部可选，按字母排序。动作参数由观测到的表面坐标、固定姿态和任务偏移确定。Harness 将模型选择转成一次白名单调用，不执行模型代码。抓持搬运动作要求双指接触，异常时不会切换到固定策略。
3. `--max-turns` 计入首次视觉选择和结束决策。`--budget-s` 限制模型决策时间，已下发的控制器动作会执行到返回。仿真在推理期间继续运行。控制器通信超时会使本轮失败。
4. 检查 `transcript.json` 的提示词、原始回复、调用参数、返回值及对应的 `pictures/*.png`。用 `judge.evaluate(trace, final)` 读取同一轮的 `trace.json` 和 `final.json` 可重算评分。模型的 FINISH 只结束决策。评分要求抬升至少 60 mm、双指连续夹持至少 0.5 s 并保持到横移结束、在目标 10 mm 内松爪、静止至少 0.5 s 并撤手。仿真真值用于碰撞校验和评分，不传给模型。

## 用 Linux Harness 跑模型

Linux 工作进程需要 Landlock 和 seccomp。模型服务通过兼容 OpenAI 的网关提供，默认模型名为 `fast-rua-qwen27b`。可加 `--sam3-url` 使用独立的 SAM3 服务。也可用 `--script 文件.py` 代替网关，按 `# %%` 分隔持续 Python 单元。

```bash
python -m rua_harness.benches.tron2 --prompt tron2 \
  --api-base http://127.0.0.1:48710/v1 --images-max 20 --max-turns 36 --budget-s 600 \
  --instruction 'Locate the blocks, preview a hover above each, and report your evidence.'
```

[六章提示词](../../harness/prompts/tron2)按顺序加载。第一轮附带三路图片。模型通过 `python` 和 `finish` 工具交互，默认最多 36 轮、600 秒、15,000 个动作步。上限 20 张图片，超出后收缩到 14 张。无自动裁判。

## 静态预演与真机的边界

- `robot.state()` 的抓取点位于 SDK TCP 局部 −Z 方向 30 mm 处，单位 m，坐标系为 `base_Link`。关节角为 rad，工具角为度。两臂从部署版 Prepare 姿态开始，头部俯仰 0.78 rad。默认底座固定，移动模式下相机随底座运动。
- `robot.goto` 支持绝对、相对、姿态、同步夹爪、预演和慢速计步。直线模式对位置和旋转插值，逐点求解有界 IK。摆动模式对关节插值。自动模式先试直线。按关节最大增量 0.02 rad 和开度最大增量 0.025 采样，检查联动腕限位、双臂、桌面和方块碰撞。离散检查与计步均为仿真估计，无法代替真机规划和现场检查。
- `robot.gripper` 使用 0 到 1 的开度。独立的 `speed` 和 `force` 参数为 0 到 100 的整数，默认均为 50，只记录设置。开度宽度使用部署版分段估计，`robot.state().left["mesh_gap_m"]` 是刚性网格间隙。全开请求返回 `holding=False`，其他请求返回 `None`。
- `robot.home` 保留开度。`robot.wait` 按 40 ms 计步。`contact=True` 会被拒绝。运动学预演不处理软指、接触力、滑落、原厂控制器响应或真实时间。
- `look/image/camera/to_pixel/to_world` 使用同步 RGB-D。可选的 `find/measure` 依赖 SAM3，模型看不到物体真值。三路相机均为 640×480，使用像素中心坐标。

运行 `PYTHONPATH="harness/src:$SIM" python -m pytest -q harness/tests` 检查会话、提示词、序列化和动作。原厂模型测试需要本地资产。

若部署仓库在相邻的 `Fast-RUA-TRON2`，测试还会解析其六章代理及父类，逐项对照 14 个公开方法和属性的参数名、默认值、关键字限制与属性形式。其他目录可设置 `TRON2_DEPLOY_ROOT` 指向部署仓库根目录。该检查只读 Python 源码，不加载 SDK，也不验证真实控制器行为。

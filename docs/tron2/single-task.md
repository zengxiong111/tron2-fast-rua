# One instruction from three Isaac cameras

[Visual grounding and high-level control](visual-grounding.md) · [单句视觉定位与闭环搬放](visual-grounding.md#中文)

[中文](#中文) · [Client](../../harness/src/rua_harness/benches/tron2/native_single_task.py) · [Motor adapter](../../harness/src/rua_harness/benches/tron2/native_servo.py) · [Decisions](single-task-run.json) · [Independent PhysX results](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task.json)

> Take the metal workpiece out of the cabinet and place it on the wooden table.

The instruction above is the only user text in each model request. Every observation contains three original JPEGs in head, left wrist and right wrist order. Each set shares one Isaac simulation step. There are no camera captions, marked pixels, measurements, contact labels, action menus, proposed distances, grasp candidates, recovery messages or success indicators. We disable thinking in the checkpoint template and send no system or tool messages. The context can retain past camera triples and the model’s own exact replies, including refused commands. A zero history window makes each request independent.

## Rerun with LimX D405 housings

The [new episode](single-task-d405.json) repeated the `sample` configuration below with the original cabinet and table. Fast-RUA received 42 JPEGs in 14 requests. Both pixel coordinates came from the left wrist. Decision 1 targeted a rail with the right arm and exceeded the displacement limit. Decision 13 targeted the back panel with the left arm and failed the point-cloud collision check. We identified the surfaces after the run by comparing measured depth with ray intersections in the cabinet USD. None of these labels or projections were in the requests. The remaining 12 commands set gripper openings. There was no base command, grasp or lift.

## Earlier results on the same 500 g scene

All three trials used the same assets as the earlier geometrically assisted [fourth trial](native-cabinet.md). The 29 request digests and 87 newly acquired JPEG inputs were verified offline. No trial commanded the base. Peak lift was 0 mm across all three trials.

| Trial | Calls | Executed | Outcome |
|---|---:|---:|---|
| `free` | 1 | 0 | A four-step written plan contained no motor command. |
| `closed` | 14 | 14 | The left gripper closed in free space. Every reply requested the same closed position. |
| `sample` | 14 | 11 | Both grippers changed opening. Two right-hand pixel targets failed IK. One left-hand target exceeded the 600 mm displacement limit. |

Only one layout was tested. Sampling and history both changed between the two structured trials. These results do not isolate the effect of either change.

## Running an episode

Use the same `TRON2_CAMERA_BUNDLE` and `DAM_XML` as the scene exporter. For the [LimX wrist CAD](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DACH_TRON2A/meshes), point `TRON2_DACH_MESHES` at the original DACH mesh directory. Both native clients check the three image sizes, intrinsic matrices and world poses against local forward kinematics before inference. Rebuild the robot USD and camera profile together after changing mounts. Both the arm and base motion checks include both D405 housings and brackets.

Use the [model service](setup.md#model-driven-pick-and-place), the matching [DAM assets](setup.md#dam-mobile-manipulator) and the [Mani-Sim live RGB-D setup](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md). Both Kit processes need the same scene. Wait for `RTX RGB-D ready` and `READY`. Start each trial with a new physics service and a fresh output path. From the repository root, in the Harness environment with `DAM_XML` set, run one of the three configurations below. The bridge Python on the Isaac host needs NumPy and SciPy. For a local bridge, drop `--host` and use the local asset directory.

```bash
export TRON2_BRIDGE_PYTHON=/absolute/path/to/remote/python
export PYTHONPATH="$PWD/harness/src:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rua_harness.benches.tron2.native_single_task \
  --host isaac-host --folder tron2-full/live --dam-xml "$DAM_XML" \
  --model Fast-RUA-4B-SFT --endpoint http://127.0.0.1:18187/v1 \
  --out results/single-task/closed --steps 14 --history 13
python -m rua_harness.benches.tron2.native_single_audit results/single-task/closed
```

| Trial | Trial options after the output path | Model input |
|---|---|---|
| `free` | `--free` | Unconstrained reply. Prose cannot trigger movement. |
| `closed` | `--steps 14 --history 13` | Fixed output grammar, greedy decoding, full episode history. |
| `sample` | `--steps 14 --history 0 --temperature 0.7 --seed 42` | Same grammar, fresh view at each turn, seed incremented per call. |

Free mode still validates any proposed command before dispatch. No model-generated code runs. The two structured trials use the same llama.cpp GBNF grammar at every turn. This is a fixed restriction on what the model can output. It is part of the simulation interface and adds no text to the conversation. The request contains no explanation of the JSON fields. A syntactically correct reply gives no assurance that the model has learned their physical meaning.

## Motor interface

| Operation | Meaning |
|---|---|
| `arm` | Model chooses left or right. Move the pad midpoint by signed forward, left and up millimetres in the robot base frame. Add pitch, yaw and roll in degrees to the measured tool angles. |
| `pixel` | Model chooses hand, camera, image coordinates in 0–1000, vertical offset in mm and absolute tool angles in degrees. Use the depth at precisely that pixel and the exposure calibration. No search or snapping. |
| `base` | Independent forward and left translations with torso elevation in mm. No steering angle command from the model. |
| `gripper` | Choose hand and absolute opening from 0 to 100 percent. |
| `finish`, `stop` | End the episode. Only the separate physics scorer can establish success. |

Servo converts each command to at most one bridge operation. Joint feedback, inverse kinematics and visible RGB-D points support motion checks. The planner does not insert a task-specific approach waypoint. A rejected motion leaves the target unchanged and the next call gets a fresh observation. Point checks cover the arms against visible geometry, with a small allowance for surfaces between loaded fingers. Occlusions, carried-object motion and full chassis clearance remain limitations. Isaac Sim 5.1 integrates the floating body, sliding fingers and free 500 g part at 1 ms. Mani-Sim runs the V2.8.7 arm controller and wheel, lift and jaw feedback. The head stays fixed and the door starts open.

## Evidence

The offline audit reconstructs HTTP request bytes using the pinned HTTPX version and checks the request digests, original JPEGs, exposure steps, model history and feedback ordering. Keep `frames/`, `protocol.json`, `events.json`, `end.json` and raw calibration local. Check the separately recorded `trace.jsonl` up to the final exposure. Both published summaries identify that file by SHA-256. The simulator records samples every 40 ms and checks grip and placement every millisecond.

## 中文

[加装原厂 D405 的复测](single-task-d405.json)沿用下方 `sample` 设置和此前的柜体、桌位。14 次请求包含 42 张原图。两次选点都使用左腕画面。第 1 次让右臂指向导轨，位移超限。第 13 次让左臂指向背板，点云检查发现路径有碰撞风险。两次动作都未执行。落点通过事后比对深度与柜体 USD 射线交点确定，模型没有收到表面标签和投影标记。其余 12 次均设置夹爪开度。模型没有移动底盘或抓起工件。

> 将金属工件从柜子里取出来，放到木桌上。

实际只发送页首的英文任务句。每次曝光按头部、左腕、右腕的顺序发送三张同一物理步的原始 JPEG。没有额外系统消息、工具说明、标号、目标位置、夹持状态、距离建议、动作筛选、候选抓姿、重试提示或完成提示。模板关闭思考模式。保留历史时，模型只能看到之前的三路图像和自己的原始回复，包含未获执行的命令。拒绝原因仅记入日志。

**此前同一场景的三轮实验均未取出工件。** 已离线核验 29 次请求和 87 张新采集的输入图像。自由输出只得到一段四步计划。带历史的 14 次决策全部要求闭合左夹爪，第一次即空合。单帧采样执行了 11 条夹爪命令，两次右手像素目标的逆解未收敛，一次左手目标超出 600 毫米单步位移限制。三轮均未收到底盘命令，最高抬升为 0 毫米。后两轮同时改变了历史与采样参数，不能据此判断某个因素的单独影响。只验证了一个布局。

使用与场景导出时一致的 `TRON2_CAMERA_BUNDLE`、`DAM_XML`，并将 `TRON2_DACH_MESHES` 指向[原厂 DACH 网格目录](https://github.com/limxdynamics/tron2-robot-description/tree/0b68a827353edadec31fcbc06a6c731310654a45/tron2a/DACH_TRON2A/meshes)。两个原生相机客户端都会在推理前逐路核对图像尺寸、内参和由本地正运动学计算的世界位姿。更换安装标定时需要同步导出机器人 USD 和相机配置。机械臂与底盘运动检查均覆盖双腕 D405 机身和支架。

按 [模型服务](setup.zh-CN.md#模型自主搬放)、[DAM 资产](setup.zh-CN.md#dam-移动双臂)和 [Mani-Sim 原生相机指南](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)准备环境。让两套 Kit 服务使用同一场景，等待相机和物理进程都就绪。在设置了 `DAM_XML` 的 Harness 环境中运行上面的命令。每轮重启物理进程，指定新的输出目录。同机部署时去掉 `--host` 并改用本地场景目录。

- `free` 只加 `--free`，允许自然语言输出。只有符合接口且通过校验的命令才会执行。
- `closed` 使用示例中的 14 次上限，贪心解码，保留此前所有观测与模型回复。
- `sample` 改用 `--steps 14 --history 0 --temperature 0.7 --seed 42`。每次只看当前三张图，采样种子逐次加一。

后两轮的输出语法固定，限制了操作名称、字段和数值格式。语法不进入提示词，无法保证模型理解各字段的物理含义。模型可选择左右手、机械臂相对位移与角度增量、目标相机和像素、绝对抓姿、底盘前后与左右位移、躯干升降、夹爪开度或结束。像素用 0–1000 归一化，位移以毫米计，角度以度计。像素指令只反投影模型选中的点，不搜索附近工件。机械臂以指垫中心为目标，不自动插入预抓取点。底盘未开放转身。

执行层只用本体反馈、标定和深度做坐标转换、逆解及可见障碍检查。无效指令会被拒绝，不自动换动作，也不运行模型生成的代码。点云预检覆盖双臂，对受力夹爪两指间的局部表面留有余量，无法保证遮挡区域、载荷或整个底盘的净空。柜门预先打开，头部固定，滑动夹指为仿真近似。Isaac Sim 5.1 每毫秒推进整机和 500 克自由工件。Mani-Sim 负责 V2.8.7 双臂控制器和轮组、升降柱及夹指反馈控制。

离线审计命令按固定版本的 HTTPX 重建请求，核验请求摘要、三路原图、曝光步号、历史和反馈先后关系。原始图像、标定与详细日志请保留在本地。用末次曝光前的独立物理记录核实夹持、取出、释放和桌面稳定时间。两仓库的摘要通过轨迹 SHA-256 对应。物理进程每毫秒判分，每 40 毫秒保存一条轨迹。

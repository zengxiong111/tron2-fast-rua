# Mobile TRON2 · opening a spring-latched room door

[中文](#中文) · [Measurements](door-results.json) · [Exact prompts](../../harness/src/rua_harness/benches/tron2/door_policy.py) · [Controller](../../harness/src/rua_harness/benches/tron2/native_door.py) · [Audit](../../harness/src/rua_harness/benches/tron2/native_door_audit.py)

| Depressing the lever · 下压执手 | Inside the bedroom · 整机进入卧室 |
| --- | --- |
| ![Right gripper on the lowered spring lever](door-grip.jpg) | ![Robot past the bedroom trim](door-arrival.jpg) |

## What the model controls

Fast-RUA-4B-SFT receives synchronized, unmarked color images from the head D455 and both wrist D405 cameras. The task describes hinge and stop cues, safe handling and the action vocabulary. The model returns colors, a direction and an action list. For safety the Harness only executes grip, press, open, release, stow and enter in that order. Both prompts and both decoder grammars contain no numerals. Neither model call receives a scene ID, true joint state of the door, depth map or annotated target.

The model initially chose **pull in both layouts**. On the push door, the loaded trial pull produced almost no visible swing. A new image set and a prompt describing the blocked direction asked it to try the untested direction if safe. It chose **push**. The controller requires measurable motion in the chosen direction before driving. A repeated blocked choice or stop halts the run. These results demonstrate contact-assisted correction, with no evidence of reliable direction classification from the initial images alone.

The Harness assumes a reachable brass lever, a blue-green door, known width and hinge side, a fixed head and the right gripper. Head RGB-D and right-wrist depth localize the grip. The controller plans the lever arc and uses measured base pose and visual swing for bounded wheel commands. The pull route uses fixed offsets relative to the detected hinge and needs room to back up and pass the free edge. Mani-Sim runs the V2.8.7 arm controller and the mobile base torque loop with a floating robot in Isaac Sim 5.1.

## Recorded trials

| Configuration | Direction from Fast-RUA | Observed result |
| --- | --- | --- |
| Grip level, attempt to push | Motor-only control | Maximum swing 0.12°. The bolt remained engaged. |
| Push into bedroom | Pull, then push | Passed. Lever 22.50°, stroke 22.00 mm, held opening 13.03°, final opening 100°. The rear cleared the frame by 69.3 cm. |
| Pull, early single arc | Pull | Stopped at about 65° with residual finger contact. |
| Pull, split arc and sofa against the side wall | Pull | Unlocked and opened. The door drifted back to 86.72° and the turn exhausted its motion budget. |
| Pull, straight gripper withdrawal with three restarts | Pull | Crossed by 61.2 cm but turned 43.5° off course while braking. Failed. |
| Pull, continuous steering feedback | Pull | Passed. Door at 100.00°. Rear clearance 69.7 cm. |

The pull succeeded in a single run from a latched door. The gripper depressed the lever 22.69° and held the door through 99.62° of travel. The minimum sampled frame gap during passage was 9.9 cm. Final heading was +0.17° relative to the doorway. The change from lateral to forward travel produced a 46.7 cm sideways excursion in the approach lane. Two corrections brought the chassis back to the centerline before it passed the jamb. The smallest sampled gap to the leaf after stowing was 2.2 cm.

In the debugging run the controller resumed after reaching the turn limit, stalling at an intermediate waypoint and failing to align at the door. The simulator kept running across all three restarts. Steering readings crossed from near +2π to −2π while braking. The bridge now unwraps each steering measurement before the Mani-Sim controller reads it. It leaves the simulated joints unchanged.

In the successful push trial the minimum sampled gap to the frame was 2.5 cm during operation and 14.5 cm during passage. The minimum estimated gap to the open door after stowing was 8.0 cm. Earlier fixed-handle results are [archived with their original code](https://github.com/zengxiong111/tron2-fast-rua/tree/026b233/docs/tron2). Development trials with different layouts and controller revisions do not establish a success rate.

## Physics and acceptance

The [scene](../../harness/scripts/tron2_door/build_scene.py) contains an unpowered hinge, a spring-loaded lever, a sliding bolt and a solid strike. The leaf, lever and bolt weigh 18 kg together. The [plant](../../harness/scripts/tron2_door/door_physics.py) moves the bolt's spring seat from the measured lever angle. This one-way cam approximation omits feedback of bolt resistance to the lever. There is no door closer or simulated key lock. The moving door and bolt poses are private to the physics, RTX and evaluation services.

The audit checks each model request and calibrated camera exposure. Before the door swings, both fingers must hold the lever and the bolt must retract at least 13.5 mm. The same grasp must last at least 0.5 s and open the leaf by at least 5°. Release and spring return are required. Physics runs at 1 kHz. The audit reconstructs body, cameras, arms and wheels at 25 Hz. All links must withdraw in front of the sufficiently open door, pass the trim and stops, and end beyond the far frame. Sampled clearance cannot exclude brief contact between frames. The last six trace samples and the final camera exposure must show a settled chassis within 5 mm and 1° over at least 0.2 s. The field `held_push_deg` records travel during a continuous two-finger grasp for either direction.

## Reproduction / 复现

Use [Mani-Sim RGB-D setup, step 1](https://github.com/zengxiong111/tron2-mani-sim/blob/7534412/validation/isaac-native.md) through the mobile robot export and camera profile. Keep `SIM`, `RUN`, `DAM_XML`, the OEM assets and camera calibration in the environment. The recorded run used the measured calibration and original D405 housings. Start [Fast-RUA](setup.md) with Q8_0 weights, the F16 projector and `--image-min-tokens 1024`. Use regular Python with `usd-core` to export the scene.

按 [Mani-Sim 实时相机指南第一节](https://github.com/zengxiong111/tron2-mani-sim/blob/7534412/validation/isaac-native.zh-CN.md)导出移动整机和标定配置，保留 `SIM`、`RUN`、`DAM_XML` 和标定环境变量。按[模型配置](setup.zh-CN.md)启动模型服务。以下命令在同机运行，三个终端需要相同的环境变量与 QEMU 路径。将 `ISAAC_PYTHON` 设为 Isaac Sim 5.1 的 Python 路径。

```bash
# Start in tron2-fast-rua. Set a fresh DOOR path for each episode.
export RUA="$PWD" DOOR="$RUN-bedroom"
export PYTHONPATH="$RUA/harness/src:$SIM${PYTHONPATH:+:$PYTHONPATH}"
export TRON2_RUNTIME="$SIM/runtime" TRON2_ISAAC_GPU=0
python "$RUA/harness/scripts/tron2_door/build_scene.py" "$RUN/robot.usdc" "$DOOR"
cp "$RUN"/{dam.xml,camera_profile.json} "$DOOR/"
python "$RUA/harness/scripts/tron2_door/install_bridge.py" "$SIM/examples" "$DOOR"
```

Start A and B in separate terminals and wait for `RTX RGB-D ready` and `READY`. Then run C. For a pull door, pass `--pull --side-sofa` when building. The sofa is moved against the west wall to leave room to pass around the open leaf. Use a fresh scene directory and new processes for each run.

```bash
# A · RTX
cd "$DOOR"
"$ISAAC_PYTHON" -u isaac_rgbd.py --gpu "$TRON2_ISAAC_GPU" --cabinet render.usdc

# B · PhysX + Mani-Sim
cd "$DOOR"
CUDA_VISIBLE_DEVICES="$TRON2_ISAAC_GPU" "$ISAAC_PYTHON" -u door_physics.py

# C · Fast-RUA
python -m rua_harness.benches.tron2.native_door --folder "$DOOR" --out "$DOOR/run"
(cd "$DOOR" && python -c 'from native_bridge import exchange; print(exchange("isaac.sock", {"op":"stop"}))')
while test -S "$DOOR/isaac.sock"; do sleep 1; done
cp "$DOOR/trace.jsonl" "$DOOR/run/"
python -m rua_harness.benches.tron2.native_door_audit "$DOOR/run"

# Optional external cutaway, used only for playback
(cd "$DOOR" && "$ISAAC_PYTHON" isaac_replay.py --gpu "$TRON2_ISAAC_GPU" \
    --cabinet cutaway.usdc --trace trace.jsonl --out room.mp4 \
    --target .26 .28 1.02 --eye -1.83 -5.62 3.54 --focal 32)
```

The [installer](../../harness/scripts/tron2_door/install_bridge.py) adapts a private copy of Mani-Sim's example scripts. The legacy file `cabinet.usdc` contains the furnished rooms. The private field `puck` is the lever pose. The full scene is visible to the sensors. Only the external `cutaway.usdc` hides the near wall. To run the horizontal grip control on a fresh server, replace the model command in C with `python "$RUA/harness/scripts/tron2_door/locked_control.py" --folder "$DOOR" --out "$DOOR/run"`. Inspect the control's final `score` in the trace instead of running the model audit.

## 中文

**决策分工**　Fast-RUA 查看头部 D455 和左右腕 D405 的同步彩色原图，输出颜色、推拉方向和动作列表。任务提示词说明铰链、门挡和操作方法。受阻时，补充提示词说明哪个方向受阻，要求安全时试探尚未尝试的方向。两条提示词及输出语法均无数字。模型没有收到场景配置、仿真真值或目标标记。Harness 只接受夹持、下压、开门、松爪、收臂、通行这一动作顺序。RGB-D 定位、右臂轨迹和底盘绕行由控制器完成，运控基于 Mani-Sim。

**推门实测**　模型面对两种开向时首选均为拉。推门场景试拉受阻，模型看新图后改选推。执手最大下压 22.50°，锁舌缩回 22.00 毫米。双指持续夹持期间推开 13.03°，松爪后锁舌回弹，门靠惯性开至 100°。停车时整机最后端越过卧室侧门框 69.3 厘米。水平夹持、不下压的对照最多只推动 0.12°。还不能据此推断模型能单凭首帧稳定判断开向。

**拉门实测**　早期版本在约 65° 松爪时仍有单指接触。将沙发移到侧墙，分段拉门后可解锁并松手，但收臂后门回摆，底盘原地转向达到上限，未通行。改用直线退爪后，调试轮在转向、侧移和门前对正时共续跑三次，未重置物理状态。整机越过门框 61.2 厘米，停车偏航 43.5°，未通过。现已在桥接层将转向轮编码器的跨圈读数转换为连续角度，保持物理关节状态不变。完整重跑时门扇开度 100.00°，整机越过 69.7 厘米，验收通过。这次从锁舌扣住到停车连续执行，执手最大下压 22.69°，夹持期间拉开 99.62°。整机通行时与门框的最小采样间隙为 9.9 厘米，停车朝向相对通道偏差 0.17°。侧移切换前进时，底盘一度偏离门洞中线 46.7 厘米，经两次修正后才进门。收臂后整机与门扇的最小采样间隙为 2.2 厘米。

**仿真与验收**　门轴无动力。执手的实测转角带动滑动锁舌的弹簧座，锁舌与扣板存在实体碰撞。单向凸轮近似未把锁舌阻力传回执手。验收要求双指夹住执手时锁舌实际退出扣板，开门后松爪、回弹，整机穿过门框。按 25 Hz 采样核验门挡、门扇和整机外廓，无法排除采样间的瞬时接触。停车时复核最后六帧及末次相机曝光，至少 0.2 秒内相对终点的偏移须在 5 毫米内，朝向变化不超过 1°。固定头部、右臂、已知门宽和铰链侧、预留绕行空间均为当前限制。尚未实机验证。

**复现**　按上方命令准备全新目录，先启动 A、B，等到相机和物理服务都就绪后运行 C。默认门向卧室内推。拉门版本在构建命令后加 `--pull --side-sofa`。文件名 `cabinet.usdc` 和私有字段 `puck` 沿用桥接协议，分别代表住宅场景与执手。仅外部回放隐藏近侧墙。

# Mobile TRON2 · entering a bedroom

[中文](#中文) · [Measurements](door-results.json) · [Controller](../../harness/src/rua_harness/benches/tron2/native_door.py) · [Offline checks](../../harness/src/rua_harness/benches/tron2/native_door_audit.py)

> Open the door by its handle and go into the next room.

| Handle contact · 夹住横把手 | Inside the bedroom · 整机进入卧室 |
| --- | --- |
| ![Right gripper holding the handle](door-grip.jpg) | ![TRON2 beyond the open door](door-arrival.jpg) |

Fast-RUA-4B-SFT receives that sentence once, followed by the original synchronized head D455 and two wrist D405 images. The decoder specifies three fields with free-text values for door color, handle color and actions. The model identified a teal door and yellow handle. It returned `grip handle`, `pull door open` and `enter room`.

**Who chose the direction?** Fast-RUA chose the wrong direction. The controller tested a short pull, observed no significant swing while both fingers were loaded, then switched to an inward push. This recovery is programmed. There is no second model call.

The skill assumes a blue-green slab, a brass-colored fixed horizontal handle, a known slab width and a left hinge. It locates the grip in head RGB-D, verifies the front face with right-wrist depth and estimates the hinge from the visible latch edge. It chooses the right arm and a horizontal approach with the fingers above and below the grip. Four-wheel steering follows an arc about the estimated hinge. The jaws release while rolling. The unpowered door coasts on its own inertia. The chassis realigns, waits for a visual opening over 92° and drives through using odometry. This is a task-specific skill for an initially aligned, unobstructed route.

## Fixture and checks

- The [scene](../../harness/scripts/tron2_door/build_scene.py) has a living room, bedroom, 1.00 m clear opening, 0.98 × 2.046 m leaf and 18 kg moving assembly. The door starts closed and swings into the bedroom up to 100°. The horizontal handle is fixed to the leaf. There is no latch, return spring or motor on the hinge. Real hardware and doors requiring handle rotation are untested.
- [Isaac Sim physics](../../harness/scripts/tron2_door/door_physics.py) uses the floating mobile TRON2 and Mani-Sim V2.8.7 controller. Each right finger must apply at least 0.5 N to the handle alone for one uninterrupted interval of at least 0.5 s with at least 5° of opening gained. PhysX samples at 1 kHz. Only the evaluation and rendering processes see the true door transforms.
- The offline audit checks the original model request, camera synchronization, grasp, release, swing and traversal. It reconstructs visual and collision bounds for the head, both arms, cameras, base and wheels at 25 Hz. The entire robot must start on the living-room side and end beyond the far trim. It checks jamb and header clearance during passage and refines near-frame bounds using mesh triangles during manipulation. These sampled estimates cannot exclude inter-frame contact. A completed command sequence alone does not establish success.

## Recorded runs

The final run opened the door 12.23° during 2.16 s of continuous gripping. The door then coasted to 100°. The camera measured 95.15° when the base started crossing. The robot stopped with its trailing edge 69.8 cm beyond the frame. Estimated minimum frame clearance was 2.5 cm during manipulation and 6.7 cm while driving through.

| Run | Furniture and wheel control | Result |
| --- | --- | --- |
| Obstruction | Bed corner in swing path, 1.40 s arc | Peak 87.28°. The robot waited in the living room. |
| First crossing | Bed shifted 41 cm, 1.40 s arc | Crossed, but wrist geometry overlapped the frame estimate by 1.2 mm during opening. Excluded from clean passes. |
| Final | Bed clear, 1.08 s arc, release requested after 0.84 s | Grip, release and full-body passage passed the checks. |

These are engineering trials with different settings. The current controller uses the final timing. The first two use an earlier 1.15 s release delay.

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
cp "$SIM"/examples/{isaac_full.py,isaac_replay.py,isaac_rgbd.py,native_bridge.py} "$DOOR/"
cp "$RUA/harness/scripts/tron2_door/door_physics.py" "$DOOR/"
```

Start A and B in separate terminals and wait for `RTX RGB-D ready` and `READY`. Then run C. Add `--tight` to the build command to put the corner of the bed into the swing path.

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
cp "$DOOR/trace.jsonl" "$DOOR/run/"
python -m rua_harness.benches.tron2.native_door_audit "$DOOR/run"

# Optional external cutaway, used only for playback
(cd "$DOOR" && "$ISAAC_PYTHON" isaac_replay.py --gpu "$TRON2_ISAAC_GPU" \
    --cabinet cutaway.usdc --trace trace.jsonl --out room.mp4 \
    --target .26 .28 1.02 --eye -1.83 -5.62 3.54 --focal 32)
```

The legacy server loads its scene from `cabinet.usdc` and transports the measured handle pose in the private `puck` field. Here these names carry a residential door and its handle. The RTX worker uses `render.usdc`, a paused copy of the rigid assembly. Only the external `cutaway.usdc` view hides the near wall. The controller receives calibrated RGB-D and robot feedback through the existing native bridge.

## 中文

**单句指令与分工**　Fast-RUA 只收到文首一句英文指令和同步的头部 D455、左右腕 D405 原图。输出格式只约束门颜色、把手颜色和动作列表三个字段。模型识别出青绿色门、黄色把手，给出「握把手、拉门、进入房间」。门向内开，模型选错了方向。控制器试拉后从深度图确认门基本没动，夹持仍有效，按预设纠错逻辑改推。整个过程只调用模型一次。

执行器用头部深度定位横把手，用右腕复核握持面，根据可见门边和已知门宽估算左侧铰链。右臂上下夹持，四轮转向底盘沿弧线推进，运动中松爪。门靠惯性继续转动。底盘回正后，头部相机估计开度超过 92° 才向前通行。使用原厂 V2.8.7 控制器，运控基于 Mani-Sim。

**实测结果**　床角挡住门时，门最大开度为 87.28°，机器人留在客厅。床沿墙移开 41 厘米后，整机第一次通过，但推门时腕部模型与门框估计重叠约 1.2 毫米。最终版把底盘跟进从 1.40 秒缩短到 1.08 秒，松爪指令从第 1.15 秒提前到第 0.84 秒。

最终连续夹持 2.16 秒，夹持期间推开 12.23°。视觉估计开度达到 95.15° 后开始通行，物理开度最终为 100°。推门和穿门时估算的最小门框间隙分别为 2.5 和 6.7 厘米。停车时整机最后端已越过门框 69.8 厘米。这些调试结果不能用来估计多场景成功率。

**试验边界**　这是客厅通往卧室的内开门，净宽 1 米，门扇宽 98 厘米、高约 2.05 米，含把手总重 18 千克，最大开度 100°。横把手固定，门无锁舌、闭门器或主动驱动。已知门宽、铰链侧、门扇与把手的外观范围。起点在可达位置，通道没有其他障碍。尚未验证按压解锁、旋钮、自由起点和实机。

**如何判定**　右爪两指对握杆的接触力各至少 0.5 N，连续夹持至少 0.5 秒且推动至少 5°。松手后整机须穿过门框。离线审计以 25 Hz 重建头部、相机、双臂、底盘和车轮外廓，逐帧检查门框间隙，以最后端越过卧室侧门框作为完成条件。采样几何检查无法排除两帧之间的短暂接触。`end.json` 仅记录动作执行状态，最终以审计结果为准。

按上方步骤启动 A、B，分别等到 `RTX RGB-D ready` 和 `READY` 再运行 C。构建时加 `--tight` 可复现床角妨碍开门的布局。`cabinet.usdc` 和 `puck` 是沿用的桥接协议名称，分别对应住宅场景和把手位姿。外部回放隐藏近侧墙体以便观察，模型看到的是完整场景。

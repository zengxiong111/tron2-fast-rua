# Live cabinet extraction with Isaac Sim

[中文](#中文)

The [client](../../harness/src/rua_harness/benches/tron2/isaac_cabinet.py) runs the [cabinet policy](../../harness/src/rua_harness/benches/tron2/cabinet.py) against a live simulation. Isaac Sim PhysX advances the mobile robot, jaws and free workpiece. The local MuJoCo model renders RGB-D from returned poses and checks IK, limits and collisions. The simulator uses sliding jaws. The rendered four-bar jaws approximate their openings.

Start the local [model service](../../README.md#model-driven-pick-and-place) and configure the [DAM assets](../../README.md#dam-mobile-manipulator) and [camera calibration](../../README.md#head-and-wrist-cameras). The server needs a fresh [Mani-Sim Isaac scene](https://github.com/zengxiong111/tron2-mani-sim/blob/main/examples/isaac_full.py) with the V2.8.7 Arm guest. Wait for `READY`. The fixed workpiece has a 68 mm upper diameter, 34 mm height, 500 g mass and a friction coefficient of 0.25. The client rejects mismatched parameters.

Run from this checkout. Replace `isaac-host` with an SSH host configured for batch authentication. The remote directory `~/tron2-full` must contain [isaac_rpc.py](../../harness/src/rua_harness/benches/tron2/isaac_rpc.py) and the server's `isaac.sock`. One SSH session carries JSON requests throughout the trial.

```bash
export TRON2_ISAAC_HOST=isaac-host
python -m rua_harness.benches.tron2.isaac_cabinet \
  --dam-xml "$DAM_XML" --api-base http://127.0.0.1:18187/v1 \
  --model Fast-RUA-4B-SFT --out results/isaac_cabinet
```

For a local server, unset `TRON2_ISAAC_HOST` and set `TRON2_ISAAC_SOCKET` to the socket's absolute path. Start a fresh scene for each trial. The client connects to the current robot state and issues no reset.

The model selects a bay from the head image and chooses each action. Depth locates the disk. The Harness converts its observed position to world coordinates at exposure, then uses fresh base feedback for each reach. It supplies grasp poses and sends timed 14-joint trajectories. The model receives images, action history and finger contact counts. The server computes the verdict. A successful exit requires both jaws touching the part for the final 0.5 s, over 20 mm of lift and over 10 mm of cabinet clearance.

For a diagonal approach the Isaac planner tries a vertical final segment with 35, 15 or 8 mm of clearance, then checks the direct route if needed. The lift target is 40 mm above the observed surface, 35 mm above the grasp pose. The shorter lift avoids the shelf lip. Force command 80 limits each simulated finger actuator to 17 N. This mapping is an estimate and has not been calibrated against a hardware force sensor.

Inspect `result.json` for the verdict, `final.json` for final feedback, `trace.json` for snapshots at RPC boundaries and `transcript.json` for model decisions. The server records denser motion samples. A failed trial or transport error exits nonzero. For an offline protocol test with synthetic replies, run `python -m pytest -q harness/tests/test_tron2_isaac_cabinet.py`. The rendering test needs local meshes, DAM XML and an offscreen graphics context.

## 中文

[在线客户端](../../harness/src/rua_harness/benches/tron2/isaac_cabinet.py)复用[柜中取件策略](../../harness/src/rua_harness/benches/tron2/cabinet.py)。Isaac Sim PhysX 推进底盘、双臂、夹爪与自由工件。本机 MuJoCo 按回传位姿渲染 RGB-D，求解逆运动学并预检关节限位与碰撞。PhysX 使用直线夹指，本机四连杆网格按开度近似显示。

先配置本机[模型服务](../../README.zh-CN.md#模型自主搬放)、[DAM 资产](../../README.zh-CN.md#dam-移动双臂)与[三路相机](../../README.zh-CN.md#头部与双腕相机)。每轮在服务端重新启动含 V2.8.7 Arm 虚拟机的 [Mani-Sim Isaac 场景](https://github.com/zengxiong111/tron2-mani-sim/blob/main/examples/isaac_full.py)，等到服务端打印 `READY`。工件上部直径 68 mm、高 34 mm、质量 500 g、摩擦系数 0.25。客户端拒绝与此配置冲突的参数。

在仓库根目录运行上方命令。将 `isaac-host` 替换成可免交互登录的 SSH 主机。远端 `~/tron2-full` 下需有 [isaac_rpc.py](../../harness/src/rua_harness/benches/tron2/isaac_rpc.py) 与服务端的 `isaac.sock`。同一轮的 JSON 请求复用一个 SSH 连接。使用本机服务时，取消设置 `TRON2_ISAAC_HOST`，将 `TRON2_ISAAC_SOCKET` 设为套接字绝对路径。客户端连接当前状态，不会重置场景。

模型根据头部图像选孔位，再结合图像、动作历史和夹指接触数逐轮选择动作。Harness 用深度拟合工件顶面，按曝光时的底盘位姿换算到世界系，每次伸手前按最新底盘反馈换回基座系。抓取姿态由 Harness 提供，双臂轨迹按 14 轴路点与时间戳发送。服务端判定成功需最后 0.5 秒双指持续接触工件、最终抬高超过 20 mm、工件越过柜口的余量超过 10 mm。

斜向进柜时，Isaac 规划器优先尝试在目标上方 35、15 或 8 毫米处转为垂直下探，必要时再检查直线路径。为避开柜沿，抬升目标设在视觉测得的顶面上方 40 毫米，比抓取位置高 35 毫米。力度指令 80 对应每指执行器上限 17 牛，属于仿真估算，未经真机力传感器标定。

查看 `result.json` 中的判定、`final.json` 中的终态、`trace.json` 中各次通信的反馈快照，以及 `transcript.json` 中的模型决策。更密集的物理步采样由服务端保存。任务失败或通信异常时返回非零退出码。运行 `python -m pytest -q harness/tests/test_tron2_isaac_cabinet.py` 可用合成反馈离线测试，渲染测试需本机网格、DAM XML 和离屏图形环境。

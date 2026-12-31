# 移动 TRON2 · Python 控制实验

沿用[固定底盘部署](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5f)的 Python 调用习惯，每次给 Fast-RUA 一张头部、双腕拼图和实测反馈，模型生成一个调用。新增 `robot.base` 和 `robot.lift`，复用 `robot.goto` 和 `robot.gripper`。仅用于 Isaac Sim，未连接真机。

## 控制分工

- [mobile_line.py](../../../harness/src/rua_harness/benches/tron2/mobile_line.py) 包含任务、API、详细工序、当前状态提示和语法。模型选择料位并逐轮生成调用。提示给出进柜角度、抬升量和退出量。工位已标定，左臂进柜目标由深度和固定几何算出。失败重试时限制重复目标。
- [mobile_python.py](../../../harness/src/rua_harness/benches/tron2/mobile_python.py) 解释白名单 Python 语法树。没有部署仓库的完整 Python 运行环境。禁止任意导入和直接写仿真状态。
- `robot.base.move_to('scanner')` 包含搬运和扫码相机视觉纠偏。读码由 OpenCV 完成。[退场控制](../../../harness/src/rua_harness/benches/tron2/mobile_departure.py)检查松爪、抬手、转向、位移和停车。验收范围为后退 150–200 mm、横向偏移不超过 30 mm、偏航变化不超过 0.10 rad。未实现通用避障。
- Mani-Sim 接收运动请求并回传实际状态，原厂 Arm 虚拟机负责手臂控制。PhysX 计算整机和工件运动，独立 RTX 进程按曝光步渲染。相机参数为标称值。

## 复现与记录

按[原生闭环](README.md#启动与复核)准备新场景和环境变量。模型服务需支持图像和 llama.cpp grammar。

```bash
python -m rua_harness.benches.tron2.mobile_line --dam-xml "$DAM_XML" \
  --api-base http://127.0.0.1:18248/v1 --model Fast-RUA-4B-SFT --out results/mobile-python
```

查看 python-*/python.json 中的生成记录和错误、pictures 下的模型输入、result.json 中的动作与退场实测、scan.json 和 scanner.png 中的最终曝光。沿用原生闭环的 trace.jsonl 和审计脚本复核放置。独立审计只检查工件与扫码，任务成功还要求退场和结束。

调试时可传 `--resume 上一轮记录目录`，仅用于同一运行中的物理场景。关节、基座和物理步检查无法恢复旧场景。保留每轮目录以追踪全部尝试，续跑不计为单轮成功。

## 冷启动与断线处理

冷启动使用新建的 PhysX 场景、新客户端、空动作历史和新模型上下文，不传 `--resume`。同步更新 Isaac 主机的 `changchun_live_server.py`、`isaac_rpc.py`、Mani-Sim 的 `examples/isaac_full.py` 与 `tron2_sim/mobile.py`。运行期间保持主机唤醒。macOS 可在上述 Python 命令前加 `caffeinate -is`。

SSH 中继开启保活。服务端用场景标识和请求编号区分重发与新动作。同一客户端串行操作时，如果最近一次运动的回执丢失，客户端可重连读取缓存回执。旧场景、过期请求和内容不一致的重试会被拒绝。物理进程退出后需要从新场景开始。没有去重能力的旧服务端不自动重发运动。

首条模型动作前，Mani-Sim 开启转向速度平滑控制，用舵角误差生成有界目标速度并保留速度反馈。硬限仍为 10 Nm。每个 1 ms 物理步记录送入仿真关节的转向力矩指令绝对值峰值，达到 9.99 Nm 计一次。退场前再次读取累计值，计数不会清零。这里验证的是仿真执行器指令，未做实机扭矩测量。

检查 result.json 的 `steering_profile`、`steering_ok`、`finish_acknowledged` 和 `success`。要求四轮全程无触限且计数覆盖开启至最终曝光。客户端同时要求模型主动调用 `robot.finish()`、退场成功、松爪无接触、工件最终稳定落座且平面偏差小于 5 mm、目标码匹配。执行被拦截的调用后，模型可在同一轮重新观察并继续选择。

本轮长任务在隔离仿真目录使用 `TRON2_IDLE_S=7200 HIL_VM_TIMEOUT=10800 PHYSICS_GPU=5 VISION_GPU=6 bash changchun_launch.sh start`，复现时按空闲 GPU 修改编号。默认空闲超时 720 秒。延长超时只保留运行中的服务，不能阻止合盖休眠或恢复已退出的原厂虚拟机。长时间断连可能导致夹持或场景变化，不能假定停留在断线前的状态。完成后用同目录的 `bash changchun_launch.sh stop` 释放资源。

## 全程转向控制复测

在同一 200 mm 净空、1 kg 圆件、第二料位场景，调试共启动六轮。首轮开启退场转向控制后完成任务，此前横移和纠偏仍出现触限。第二轮起全程启用。中间四轮依次遇到客户端休眠超时、底盘微调后制动失败、负载误差反复出现、退场制动未稳定。末轮使用新场景、全新模型进程和一次客户端运行，未使用续跑或外部动作指令。不能用不同版本的调试轮次估算成功率。

末段光学纠偏由左臂完成，基于上次指令位置累加扫码相机测量残差，重新曝光核对。退场调轮需要在已知空旷区域内完成，允许短时前移 15 mm（之前为 5 mm），仍要求净后退 150–200 mm。首次停车检查未通过时保持零速再等待 400 ms，要求复测轮速不超过 0.1 rad/s。若前轮仍有较大转角误差，采用额外的直线滚动调整。该策略不适用于未知障碍物附近。

末轮用时 45.479 仿真秒。Fast-RUA 生成 20 次调用，三次被拒绝后自行纠正。放置偏差 1.997 mm，扫码 TEST-CC-001，后退 174.31 mm、右偏 3.52 mm，偏航变化 1.675°。25 Hz 轨迹最大前移 7.71 mm，超过原先 5 mm。全程运动覆盖 44,729 个 1 ms 采样，四轮峰值 8.873、9.001、8.628、8.823 Nm，零触限。模型主动生成 finish()，客户端正常收到确认。

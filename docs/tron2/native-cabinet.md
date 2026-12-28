# Fast-RUA with native Isaac RGB-D

[中文](#中文) · [Policy](../../harness/src/rua_harness/benches/tron2/native_cabinet.py) · [RGB-D proposals](../../harness/src/rua_harness/benches/tron2/native_vision.py) · [Robot IK](../../harness/src/rua_harness/benches/tron2/native_motion.py)

Start the [model service](setup.md#model-driven-pick-and-place) with Fast-RUA-4B-SFT and prepare the [DAM robot](setup.md#dam-mobile-manipulator). Follow the [Mani-Sim camera and physics guide](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md) in the matching checkout. Select the deployment calibration bundle during export. Generate the table once per scene and use the same USD files for both Kit processes. For a new random layout omit the seed when generating the cabinet. Wait for both services. The client requires the same robot XML and OEM assets as the server.

Run from this repository with the Harness environment active. The SSH folder is relative to the remote home or absolute. The remote Python needs NumPy and SciPy. On a single machine omit `--host` and pass a local folder. Start each trial with a fresh physics service and output directory.

```bash
export TRON2_BRIDGE_PYTHON=/absolute/path/to/remote/python
python -m rua_harness.benches.tron2.native_cabinet \
  --host isaac-host --folder tron2-full/live --dam-xml "$DAM_XML" \
  --endpoint http://127.0.0.1:18187/v1 --model Fast-RUA-4B-SFT \
  --out results/isaac_native
```

At each decision the model sees the latest head and both wrist images together with proprioception and measurements from calibrated depth. It selects the source, validates landing patches, chooses a motor tool and selects its parameters from proposals. A corner can guide exploration. Placement requires a visible free circle of at least 60 mm radius. There is no previous-action prerequisite graph. The client recomputes constraints from reachability, the observed rack, lift travel, finger loads and support clearance. It estimates the blue rail from head depth near wrist height and reserves 62 mm on the approach side when selecting a landing center. A blocked motion, a premature stop and a failed grasp remain possible. A FINISH request while still holding the part is declined and the policy receives another exposure. STOP remains available. No policy reset, hidden fallback trajectory or simulator score is sent to the model.

The action space uses the left hand, an open cabinet facing the robot, a neutral disk with 68 mm top diameter and 34 mm height, a warm wooden horizontal table, oblique IK candidates and bounded straight drives. The disk weighs 500 g and has simulated friction 0.25. Tool distances are quantized around geometric estimates. The chassis selects translation along either body axis without turning. MuJoCo checks robot-only IK and visible obstacle points. Isaac Sim supplies every image and integrates a free rigid workpiece, floating base, arms and sliding jaws. Mani-Sim runs the Arm guest, wheel and lift feedback. The hand model and force mapping are approximations. Hidden obstacles, sensor noise and heavy slip are outside this test.

Inspect `frames/` for calibrated RGB-D and proprioception at each exposure, `pictures/` for the actual model inputs, `turns.json` for prompts, choices and original responses, and `events.json` for the motion commands and feedback. Compare the final step to the isolated physics log `trace.jsonl`. Require `score.success`, including extraction, release and at least 0.5 s of stable placement. A model answer of FINISH alone cannot validate the trial. Protect raw calibration files and recordings locally.

## Recorded transfer

The V2.8.7 controller drives the arms. Mani-Sim controls the wheels, lift and fingers.

The [fourth trial](native-cabinet-run.json) recorded 23 model calls and 12 action decisions. The model chose 50° pitch and −55° yaw to extract a **500 g** part with the left gripper. After two leftward moves it selected a new landing area and requested a 153 mm correction to the right. The Harness rejected an early `FINISH` while the gripper still held the part. The model chose to release on the next observation. [Independent physics checks](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/native-cabinet.json) confirmed **1.108 s** of stable placement.

The first three development attempts did not complete the task. All four used the same sampled table position, an open cabinet, a fixed head and a translating base. This result covers one simulated layout.

## 中文

启动 [Fast-RUA-4B-SFT 服务](setup.zh-CN.md#模型自主搬放)并按 [DAM 说明](setup.zh-CN.md#dam-移动双臂)准备机器人。使用配套的 [Mani-Sim 原生相机与物理服务](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)，导出时指定真机标定包。柜子和侧桌只生成一次，两套 Kit 进程共用同一份 USD。生成时省略种子可随机采样新桌位。等待两个服务就绪，使用同一套机器人 XML 和原厂网格。

在本仓库根目录激活 Harness 环境并执行上面的命令。远程目录可用相对主目录的路径或绝对路径，远程 Python 需安装 NumPy 和 SciPy。同机部署时去掉 `--host` 并设置本地场景目录。每轮重启物理服务并选择新的输出目录。

模型在每次决策时接收头部与双腕的实时拼图、本体反馈和标定深度计算出的距离。模型选择目标、确认桌面、决定动作并从候选值中选参数。桌角用于探索，放置要求看到半径至少 60 毫米的空闲区域。工具没有固定动作前序。可达性、可见柜沿、升降余量、夹指载荷和支撑净空决定当前可用动作。它从头部深度图提取腕部高度附近的蓝色横梁，选点时在靠近机器人的一侧为相机和底盘跟踪误差预留 62 毫米。若仍检测到夹持，系统会拒绝 FINISH 并重新采集。STOP 始终可用。模型可能选错、提前结束或抓取失败。策略不读取评分，也不会在失败时切换到预先录制的轨迹。

测试假设机器人正对开门柜，使用左夹爪，金属圆件顶面直径 68 毫米、高 34 毫米，桌面水平且为暖木色。工件质量 500 克，仿真摩擦系数 0.25。模型从可达的斜向抓姿及围绕几何估计量离散采样的距离中选择。底盘支持前后和左右平移，未开放转向。MuJoCo 仅用于机器人逆解和可见障碍点检查。Isaac Sim 提供图像，计算自由工件、浮动底盘、双臂和滑动夹指的动力学。Mani-Sim 负责双臂控制器虚拟机及轮组、升降柱的反馈控制。夹指机构和力映射是仿真近似。遮挡、测量噪声与严重滑移仍可能导致失败。

`frames/` 保存每次曝光的 RGB-D、标定和本体反馈，`pictures/` 保存发给模型的图像，`turns.json` 保存提问、候选和原始回复，`events.json` 保存实际命令与反馈。按步号核对物理进程独立保存的 `trace.jsonl`。只有完成取出、松爪并稳定放置至少 0.5 秒才满足 `score.success`。模型返回 FINISH 本身不能证明成功。标定和采集数据应妥善保存在本地。

### 搬放实测

原厂 V2.8.7 控制器驱动双臂，Mani-Sim 控制轮组、升降柱和夹指。

[第四轮决策记录](native-cabinet-run.json)包含 23 次推理和 12 次动作决策。模型选择俯仰 50°、偏航 −55°，用左夹爪取出 **500 克**工件。两次左移后，模型从新视角重新选点，选择向右修正 153 毫米。系统拦截了仍夹持时的 `FINISH` 请求，模型再次观察后选择松爪。[独立物理评测](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/native-cabinet.json)确认工件在桌面连续稳定了 **1.108 秒**。

前三轮调试未完成任务。四轮使用同一随机桌位，柜门预先打开，头部固定，底盘只做平移。这个结果只覆盖该仿真布局。

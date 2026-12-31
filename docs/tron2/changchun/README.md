# 长春职大 · 柜内成品取放验证

[现场依据、设计决策与备选方案](decisions.md) · [复核数据](trials.json) · [控制入口](../../../harness/src/rua_harness/benches/tron2/changchun.py)

[移动 Python 控制实验](mobile-python.md) · [底盘退车复核与官方导航接口](chassis.md)

## 冷启动取件、扫码与退场

第六轮从新场景连续运行至模型调用 `finish()`，放置偏差 1.997 mm，底盘后退 174.31 mm。调轮期间最大前移 7.71 mm，超过旧的 5 mm 限制。本次仿真允许前移 15 mm。详见[控制接口和复现步骤](mobile-python.md)、[本轮数据](cold-start.json)及[扫码图](cold-start.png)。

## 原生 PhysX 闭环（早期技能版本）

[从初始场景连续完成的复测](physx-live.json)使用 200 mm 净空、1 kg 圆件、第二料位。全程 39.682 仿真秒，未重启或二次居中。Fast-RUA 选择料位和九个技能动作（含结束）。最后十个样本及曝光时刻的最大平面误差为 **4.13 mm**，撤手后稳定落座，扫码图测得 **4.14 mm**，解码为 **TEST-CC-001**。末段底盘仅后退约 19 mm，指尖在画面边缘，已脱离工件。当前结论只适用于此场景，未验证退到安全距离或多场景成功率。

[客户端](../../../harness/src/rua_harness/benches/tron2/changchun_live.py)通过 Mani-Sim 接入 Isaac Sim 5.1。轮组、立柱、双臂、滑动夹指和自由工件在 PhysX 中同步推进。原厂 Arm 虚拟机负责手臂控制。MuJoCo 只用于运动学和路径预检。RTX 进程按请求复制同一物理步的姿态到独立场景，生成头部 D455 与双腕 D405 的 RGB-D。相机采用标称参数。

Fast-RUA 先从头部图选择料位，后续读取三路 RGB 拼图和历史，在带前置条件的技能中选择。程序用深度和标称半径定位，执行固定斜向进柜、纠偏与结束后的撤手。扫码工位中心已标定。独立扫码相机采集顶面测试标签，OpenCV 从像素解码。没有访问产线、读写库存或驱动真实设备。

### 同场调试记录

在 200 mm 净空、第二料位、1 kg 圆件场景中，模型选中料位，左臂斜入、双指接触，立柱抬升，底盘后退再横移。最大抬升约 36 mm。低速底盘微调未收敛，改用扫码相机反馈后手臂遇到逆解限制，改为左右轮组与左臂联合修正，第一次修正预算用尽。三次重启客户端均保留同一 PhysX 进程、工件、夹持和动作历史。客户端使用 --resume 加上一次记录目录，调试过程中有代码修改。不能将此记录算作最终版本从冷启动一次自主完成。

[首次放置](physx-first.json)在松爪前接近工位中心，松爪后出现滑移。撤手后稳定偏差 7.445 mm，扫码原图解码为 TEST-CC-001，图像估计偏差 7.447 mm。读码通过，精放未通过。标准为末十个样本和曝光时刻偏差均小于 5 mm，满足稳定落座、无夹持和扫码匹配条件。

首次放置后，可在同一物理进程上单独启动 --recenter 复测。模型根据机载图像和测量偏差选择是否执行居中。控制器将估计的偏差方向用作夹指闭合方向，先检查悬停逆解，再下降、合指、张开和撤手。该技能仅覆盖已读出预期测试码、偏差不超过 12 mm 的本场圆件。

[同场追加纠偏](physx-correction.json)中，模型选择 RECENTER。夹爪与挡块的碰撞预检拦截了低位合爪，抬高重试时曾因缺少导入退出，修正后仍有单侧接触，追加推正。最终平面误差 5.481 mm，扫码图估算 5.561 mm，TEST-CC-001 可读，精放仍未达到标准。物理步 73630 已退车、无夹持且稳定超过 5 s，独立曝光与记录用于复核。30 分钟虚拟机在随后等待时退出，客户端未正常结束。

### 启动与复核

按下文「独立 PhysX 场景」准备资源。把同目录下的 changchun_live_server.py、changchun_launch.sh、changchun_qr.py 和 isaac_rpc.py 也复制到 Isaac 资源目录。安装支持 QRCodeEncoder 的 OpenCV。使用空闲 GPU，启动前检查 ISAAC_PYTHON 和 TRON2_RUNTIME。

```bash
# Isaac 主机，在资源目录运行
HIL_VM_TIMEOUT=3600 PHYSICS_GPU=0 VISION_GPU=1 bash changchun_launch.sh start
# 模型主机，沿用文末的环境变量
export TRON2_ISAAC_HOST=isaac-host TRON2_ISAAC_DIR=tron2-full/cc-live
python -m "${module}_live" --dam-xml "$DAM_XML" --api-base http://127.0.0.1:18248/v1 --out results/cc-live
run=$(ls -dt results/cc-live/live-* | head -1)
scp "$TRON2_ISAAC_HOST:$TRON2_ISAAC_DIR/live.usdc" "$run/"
step=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["step_id"]//40)' "$run/scan.json")
ssh "$TRON2_ISAAC_HOST" "head -n $step $TRON2_ISAAC_DIR/trace.jsonl" > "$run/trace.jsonl"
python -m "${module}_live_audit" "$run"
python -m "${module}_live_replay" "$run" --out "$run/run.usdc"
# Isaac 主机，在资源目录关闭本轮服务
bash changchun_launch.sh stop
```

用下文 RTX 脚本渲染 run.usdc，选择 --stride 1 以仿真原速播放。保存的 pictures 是策略输入，frames 是实际曝光。回放采用 25 Hz 连杆采样，不能排除采样间短暂失触。请同时检查末帧解码和末段落座，单次 success 不能作为跨场景成功率。

## 早期 MuJoCo 精定位与 Isaac Sim 回放

在下方窄柜配置中，移动双臂以左手从第二料位取出 1 kg 圆件。扫码光轴在世界坐标系的标定位置为 (150, 780) mm。Fast-RUA 选料位和动作，程序根据可见前缘、标称半径、底盘位姿和夹持点反馈进行横向纠偏。工件真值只参与复核。

[逐轮结果](precision.json)中，原轨迹 n6 的落点误差为 19.10 mm。p1 在腕限位处停止，未松爪。p2 微调后失夹。最终参数连续三轮 p3、p4、p5 的误差分别为 3.10、3.48、2.95 mm，均值 3.18 mm。三轮均落座、松爪、撤手，光轴射线命中。验收使用最后 10 个采样和最终状态的平面欧氏距离，全部须小于 5 mm，并通过放置和接触复核。扫码头视场为示意，没有条码解码或实机验证。三轮使用同一布置，不能估算跨料位成功率。

### 复现精定位及 RTX 回放

沿用文末环境，仿真端需可导入 Mani-Sim 的 examples 和 usd-core。运行下面的命令生成新记录和自包含动画。两个导出模块使用不同目录。

```bash
module=rua_harness.benches.tron2.changchun
python -m "$module" --dam-xml "$DAM_XML" --task scan --upper-pitch-mm 240 --lower-pitch-mm 200 --out results/precision
run=$(ls -dt results/precision/scan-* | head -1)
python -m "${module}_audit" "$run" --dam-xml "$DAM_XML" --require-5mm
python -m "${module}_isaac" "$run" --dam-xml "$DAM_XML" --out results/rtx
```

将 scene.usdc 和 [渲染脚本](../../../harness/src/rua_harness/benches/tron2/changchun_isaac_render.py) 放到 Isaac Sim 5.1 机器同一目录。以下命令使用该环境的 Python 和 imageio-ffmpeg。相机可选 wide、detail、station、scanner、head、left_wrist、right_wrist。导出帧率 25 Hz，步长 3 对应三倍速。RTX 重新渲染 Mani-Sim 轨迹，未驱动控制器。

```bash
python changchun_isaac_render.py scene.usdc --gpu 0 --view wide --stride 3 --out wide.mp4
```

### 独立 PhysX 场景

运行 `python -m "${module}_physx" --dam-xml "$DAM_XML" --out results/physx` 生成 cabinet.usdc、start.json。按 [物理加载脚本](../../../harness/src/rua_harness/benches/tron2/changchun_physx.py) 顶部说明，准备与 Mani-Sim 相匹配的 robot.usdc、dam.xml、isaac_full.py、QEMU 和原厂运行时。在该目录用 Isaac Python 运行 `python changchun_physx.py --gpu 0 --steps 500`。输出 changchun.usdc 和 [保姿记录](physx-hold.json)。物理场景含独立自由刚体和滑动指爪。加载后接入原厂控制器保姿 0.5 s，末帧最大臂关节误差 0.000322 rad。单独打开 USD 不会启动原厂控制器。该保姿测试不含搬运。完整闭环使用上方双进程入口。

## 当前柜体

![原柜体、默认层距与窄柜候选](spacing-tight.jpg)

下方层距从 240 mm 缩至 200 mm。工作面保持离地 730 mm。上方默认保留 300 mm。窄柜测试配置使用 `--upper-pitch-mm 240 --lower-pitch-mm 200`，工作面至横梁净高 200 mm。尺寸为仿真假设。

## 窄柜闭环验证

上方 240 mm、下方 200 mm，工作面到上层横梁净高 200 mm。复现时在下方扫码工位命令追加 `--upper-pitch-mm 240 --lower-pitch-mm 200`。上方层距小于 300 mm 时启用收臂起姿和窄柜参数，仅验证过上述尺寸及左臂第二料位圆件。

[六轮调试记录](narrow.json)中，第六轮完成 1 kg 圆件取出、横移、放置、松爪及撤手。工件最高升起 32.8 mm，最终平面偏差 19.1 mm，扫码头中心射线命中。1,322 帧复核未检出机器人碰工装或工件碰传感器等指定障碍。采样可能漏掉帧间接触。未验证实际读码、包装或重复成功率。

前两轮出现失夹，第三轮原厂控制器通信超时，第四轮撤出时掉件。第五轮取出后在横移时滑落。第六轮降低夹持点、调整夹力和后退距离。Fast-RUA 根据图像选择料位和菜单动作。底盘目标、抓姿、抬升量和撤出分段由程序给定，圆心估计使用标称直径。

## 上一轮（300 / 240 mm）

![同一视角下层距调整前后对照](spacing.jpg)

工作面保持离地 730 mm。向上相邻两层表面间距从 420 缩到 300 mm，向下从 280 缩到 240 mm。工作面至上层前沿底部净高 260 mm。尺寸来自视频估计，可在下方命令追加 `--upper-pitch-mm 300 --lower-pitch-mm 240` 修改。旧记录仍按采集时的层距回放。

新柜体下，初始视角被遮挡，调整视点后原进柜路径又未通过相机碰撞预检。改用分段浅角进柜后，Fast-RUA 在一次扫码工位试验中选中第二个料位，夹起 1 kg 圆件，撤出时掉件，未送达。程序在横移前检测到失夹并停止。[838 帧轨迹复核](compact-audit.json)未发现机器人与工装接触，采样无法排除帧间接触。包装工位未在新层距下复测。

## 首轮验证（旧层距 420 / 280 mm）

移动 TRON2 从已开门柜体下方第二层取件，送到光学头下或包装开口托内，再松爪、抬起并退出。每次从新场景开始。两个工装使用同一侧桌位置，未串联。头部 RGB-D 识别料位及顶面，Fast-RUA 根据头部、左腕画面和动作历史从受限菜单选动作。工位由命令行选择。模型沿用通用旁桌提示，未学习扫描或包装动作。程序控制靠站、固定抓姿、移动距离和松爪后的让位。仿真采用标称相机、原厂控制器与自由工件，未通过焊接或写入工件位姿搬运。

| 圆件复测 | 平面偏差 | 末帧检查 | 不能据此确认 |
|---|---:|---|---|
| 镜头下定位 | 10.96 mm | 落座、撤手、光轴中心射线命中工件 | 全码面可见、读码、打标、入库 |
| 包装入托 | 10.71 mm | 落座、撤手、位于托框内 | 包材匹配、合盖、封箱 |

以上为各一次通过复核的仿真样本。质量按约定单的目测值设为 1 kg。控制器超时、抓取失败和其他料型另见记录。样本不构成成功率或真机验收。三种料型几何均为估算。实际打包步骤未定。

## 首轮调试过程（旧层距）

- 最初直接斜插碰到上缘。近垂直进柜时腕部与上层前沿冲突。分段进柜后两种工装都完成了圆件搬放。最初两个未撤手的探索样本只记录放置，未计为最终复核通过。
- 加入让位后有一轮原厂控制流超时。重新启动后圆件通过两种工位复核。未改动控制器超时设置。
- 锥台和方板初测均在闭爪检查时被阻止。为同一自由刚体的上部台阶定义指垫接触面后，锥台抬升约 9.9 毫米、方板组合件约 28.4 毫米，锥台在后退前失夹、留在环座，方板在退出阶段掉落至地面。抬升量来自各自记录的最高点，不等于有效抓取高度。
- 锥台低位直壁复测抬升约 28.4 毫米，也在退出阶段掉落至地面。两次掉件均在下一次侧移前被检测到，未能阻止坠落。两种异形件均不应据此转入实机。下一步先按实测截面验证承托式指尖，并增加撤出途中持续滑移检测。
- 软件没有从相机自动识别料型。工件朝向固定，未测试翻面或六角凹面朝上时的抓取。

## 复现

先按[原厂闭环和模型服务](../setup.zh-CN.md)设置环境、DAM 资源和模型。使用 Python 3.12、Mani-Sim 7534412、Fast-RUA-4B-SFT Q8_0 及 F16 视觉投影。下列命令在仓库根目录运行。模型端口可用 `--api-base` 覆盖。

```bash
export PYTHONPATH="$PWD/harness/src:$SIM"
export TRON2_RUNTIME="$SIM/runtime"
module=rua_harness.benches.tron2.changchun
python -m "$module" --dam-xml "$DAM_XML" --task scan --out results/cc-scan
python -m "$module" --dam-xml "$DAM_XML" --task pack --out results/cc-pack
# 将 run 换成终端打印的单次试验目录
run=$(ls -dt results/cc-scan/scan-* | head -1)
python -m rua_harness.benches.tron2.changchun_audit "$run" --dam-xml "$DAM_XML"
python -m rua_harness.benches.tron2.changchun_replay "$run" --dam-xml "$DAM_XML" \
  --font "/System/Library/Fonts/Hiragino Sans GB.ttc" --out results/cc-scan.mp4
```

仅当选用锥台件时可加 `--lower-band` 试夹直壁。可选参数为 `--mass-kg` 和 `--profile disc|cone|plate`。回放依赖 FFmpeg 与可用中文字体。帧率为 12.5 fps，按原仿真时间播放。近景跟随物体实际位置，仅用于回放。每次日志包括 `transcript.json`、`trace.json`、`final.json` 和 `result.json`。异常轮先查日志中的具体错误。

`success` 只评价放置和撤手。独立检查器重建各采样帧，检查坐标一致性、机器人与固定工装穿透、末段支撑和镜头视线。使用 `placement_audited` 判断是否通过离线复核。25 Hz 采样不能排除帧间的短时碰撞。设备确认和完整打包始终不计通过。代码不连接真实设备。

## English

The [live PhysX retest](physx-live.json) completed in one uninterrupted run. A mobile TRON2 carried a 1 kg disc from a 200 mm opening to a surveyed scanner station. The maximum final offset was 4.13 mm. OpenCV decoded TEST-CC-001 from the native scanner image. Fast-RUA selected the slot and constrained skills using the head and both wrist views. Mani-Sim controlled the robot. Registration used the scanner image and a release bias calibrated during earlier attempts. The chassis backed away only 19 mm at the end. The fingers cleared the disc, with tips still visible. This single trial does not establish repeatability.

### Earlier MuJoCo trials

Two independent mobile TRON2 trials use the Mani-Sim torque controller and a constrained Fast-RUA menu. The simulated disc was placed under the optical head and in an open packing insert. The checks cover hand withdrawal, physical support, sampled fixture contacts and a central optical ray where applicable. No scanner, laser, inventory system or sealing equipment was operated. These are estimated geometries and one successful placement per fixture. See the [setup guide](../setup.md) and the commands above.

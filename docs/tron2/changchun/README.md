# 长春职大 · 柜内成品取放验证

[现场依据、设计决策与备选方案](decisions.md) · [复核数据](trials.json) · [控制入口](../../../harness/src/rua_harness/benches/tron2/changchun.py)

## 扫码精定位与 Isaac Sim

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

运行 `python -m "${module}_physx" --dam-xml "$DAM_XML" --out results/physx` 生成 cabinet.usdc、start.json。按 [物理加载脚本](../../../harness/src/rua_harness/benches/tron2/changchun_physx.py) 顶部说明，准备与 Mani-Sim 相匹配的 robot.usdc、dam.xml、isaac_full.py、QEMU 和原厂运行时。在该目录用 Isaac Python 运行 `python changchun_physx.py --gpu 0 --steps 500`。输出 changchun.usdc 和 [保姿记录](physx-hold.json)。物理场景含独立自由刚体和滑动指爪。加载后接入原厂控制器保姿 0.5 s，末帧最大臂关节误差 0.000322 rad。单独打开 USD 不会启动原厂控制器。取件至扫码的精度来自 MuJoCo 闭环，尚未在 PhysX 独立完成整段搬运。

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

Two independent mobile TRON2 trials use the Mani-Sim torque controller and a constrained Fast-RUA menu. The simulated disc was placed under the optical head and in an open packing insert. The checks cover hand withdrawal, physical support, sampled fixture contacts and a central optical ray where applicable. No scanner, laser, inventory system or sealing equipment was operated. These are estimated geometries and one successful placement per fixture. See the [setup guide](../setup.md) and the commands above.

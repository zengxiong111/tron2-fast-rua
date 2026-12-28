# Single-instruction cabinet transfer with visual grounding

[中文](#中文) · [Requests](single-task-visual.json) · [Point comparisons](grounding-comparison.json) · [PhysX results](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task-visual.json)

> Take the metal workpiece out of the cabinet and place it on the wooden table.

## Who controls what

[Fast-RUA-4B-SFT](../../harness/src/rua_harness/benches/tron2/native_grounded.py) receives the sentence above followed by the original, synchronized D455 and left and right D405 JPEGs. One request returns the object, a normalized head pixel, destination and free-text actions. The decoder fixes the fields and numeric syntax. No action names, order, distances, pose options, image markings, contact labels or system message are supplied. The parser checks every action before motion.

The [RGB-D detector](../../harness/src/rua_harness/benches/tron2/native_visual.py) fits an elevated, solid round surface using depth and calibration. The model's own ray must agree with the fitted top. An ambiguous surface or miss stops execution. The [feedback controller](../../harness/src/rua_harness/benches/tron2/native_skills.py) selects a feasible left-arm grasp, estimates rack clearance, finds a free patch of wood and computes base, lift and finger commands from subsequent exposures. It assumes a horizontal, stepped 68 × 34 mm part, uses discrete oblique IK candidates internally and receives no table coordinates. A placement naming the table can drive there. A bare release cannot. The VLM does not issue each motor command or see these later frames.

Mani-Sim runs the V2.8.7 arm controller and wheel, lift and finger feedback. Isaac Sim 5.1 simulates an open cabinet, a fixed head, simplified sliding fingers and a free 500 g part with friction 0.25. The simulator alone checks extraction and placement.

## Why the earlier clicks missed

In the [earlier direct run](single-task-d405.json), the nearest visible part pixels were 438 and 314 pixels away from the two left-wrist clicks. The head view showed a 27 × 30 pixel part. The left wrist clipped its upper outline and the right wrist missed it entirely. The old decoder mixed view choice, normalized pixels and motor parameters. Moving the sentence first while keeping that decoder still produced 13 gripper actions and a rejected click in 14 decisions.

For a controlled replay, we fixed the new output schema, three images, seed and greedy decoding. With the sentence last, the two head points missed. With it first, both hit, about 12 mm from the top centre before depth refinement. This comparison isolates order on two views of one layout. Several other settings changed between direct and high-level control.

At the default visual budget, the model hit 3 of 5 seat positions. With `--image-min-tokens 1024` it hit 5 of 5 on the same JPEGs. The whole request grew from 935 to 3,143 tokens. Both settings produced a point in the empty scene, which the depth check rejected. These are static RTX observations at one robot pose, with one image triple per condition. Only one layout was tested end to end.

## Live results

The [log](single-task-visual.json) retains all six runs. After the direct control, `grounded` reached the table but mistook a carried rim point for a static obstacle. The fix recognizes measured points within the stepped payload only for the two loaded fingers during descent. Other links, the table and the path below the part remain checked. The `transfer` and `retry` runs stopped at the click check. With higher visual resolution, `fine` grasped the part but interpreted a named placement as a local release and refused it.

In `destination` the model requested pickup from the cabinet and placement on the wooden table. The head ray landed 2.97 mm from the top centre. The RGB-D estimate was 0.58 mm from the centre in the offline audit. The controller drove to the table as part of that placement. Peak lift reached 35.3 mm. The longest continuous left-hand contact observed in the log was 15.97 s. The part settled on the table for 1.145 s by the last scored sample. Each revision changed a condition, so these trials do not yield a success-rate estimate.

## Reproduce

Use the [same model and DAM setup](setup.md#model-driven-pick-and-place) and [live camera bridge](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md). Add `--image-min-tokens 1024` to the llama.cpp server for the higher-resolution runs. The sensor images remain 640 × 480. Use a fresh output directory and fresh physics process for each trial.

```bash
export TRON2_BRIDGE_PYTHON=/path/to/remote/python
python -m rua_harness.benches.tron2.native_grounded \
  --host isaac-host --folder tron2-full/live --dam-xml "$DAM_XML" \
  --out results/grounded --seed 42 --steps 20
python -m rua_harness.benches.tron2.native_grounded_audit results/grounded
```

To check the old two clicks without a robot connection, run the following against the original archived frame directory with the default token settings. Use the resulting `points.json` as `--points` for [the offline ray audit](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac_visual_audit.py).

```bash
python -m rua_harness.benches.tron2.native_grounded_probe results/d405/sample \
  --frames 0 12 --out results/paired
```

## 中文

[模型请求与执行记录](single-task-visual.json) · [选点对照](grounding-comparison.json) · [独立物理结果](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/artifacts/dam-isaac/single-task-visual.json)

模型只收到页首英文任务句和同一时刻的头部、左腕、右腕三张原始图像。一次调用返回目标名称、头图归一化选点、目的地和自行生成的动作文本。解码器约束字段和格式，不指定动作词、顺序、位移和抓姿。解析器在执行前核验整份计划。

**分工**　模型选点必须落在 RGB-D 拟合的工件顶面，选偏、目标缺失或有歧义都会停止。执行器依据后续三路观测和本体反馈计算左臂斜抓、底盘运动、升降与开合，内部采用离散逆解候选。桌面由视觉检测，未预置坐标。明确指定放到木桌上的指令可以触发搬运，单独的松爪指令只能在原地执行。后续画面用于闭环控制，模型没有逐步输出电机指令。

**原因**　原来两次左腕选点离最近可见工件像素分别为 438 和 314 像素。头图的工件只占 27 × 30 像素，左腕上缘裁切，右腕完全看不到。旧接口同时让模型选相机、像素和电机参数。只将任务句前移、保留旧接口时，14 次决策仍有 13 次只调夹爪，另一次选点被拦截。

**对照**　固定新输出格式、三张原图、随机种子和贪心解码。任务句放在图片后时，两帧都选偏。放到图片前时，两帧均命中，直接反投影距顶面中心约 12 毫米。该对照只说明这两帧对输入顺序敏感，不能单独解释所有旧接口失败。

**工位复测**　固定机器人位姿，在 Isaac RTX 中依次将工件放到五个工位，另做一组空柜。对完全相同的 JPEG，默认视觉预算命中 3/5，提高到每图至少 1024 个视觉 token 后命中 5/5。整次请求从 935 增至 3,143 个 token。两种配置下，空柜仍会得到模型选点，均被深度检查拒绝。每个工位只有一组三路静态图像，全流程只验证一个布置。

**整机记录**　[六轮日志](single-task-visual.json)保留了逐动作对照和五轮高层控制。`grounded` 已到桌面上方，下放时把夹持中的工件边缘误判为静止障碍。修复后，仅在双指受力且腕测工件与夹持估计一致时，对下放中的两根夹指识别阶梯圆柱内的随动点。其他连杆、桌面和工件下方路径继续检查。`transfer` 与 `retry` 都因选偏停止。提高视觉分辨率后的 `fine` 夹住了工件，执行器把带目的地的放置理解为原地放置，因下方没有木桌而拒绝执行。

`destination` 中模型自主输出从柜内拿起工件和放到木桌上两项操作。独立离线评分显示，头图选点反投影距顶心 2.97 毫米，RGB-D 拟合后误差为 0.58 毫米。执行器在放置时规划搬运。最大抬升 35.3 毫米，记录到的左手最长连续夹持时间为 15.97 秒，末次评分时已在桌面稳定 1.145 秒。各轮调试条件不同，不能据此计算任务成功率。

**复现**　按[模型与移动双臂配置](setup.zh-CN.md#模型自主搬放)和 [Mani-Sim 实时相机指南](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.zh-CN.md)启动环境。高分辨率实验在 llama.cpp 服务端添加 `--image-min-tokens 1024`，三路原图仍为 640 × 480。执行上面的 `native_grounded` 和 `native_grounded_audit` 命令。每轮用新物理进程和新目录。`native_grounded_probe` 可对旧画面重跑两种图文顺序，不连接机器人。

该实验假设柜门已打开、头部固定，使用左臂和滑动夹指近似。工件水平放置，阶梯圆柱外径 68 毫米、高 34 毫米、质量 500 克、摩擦系数 0.25。Mani-Sim 负责 V2.8.7 双臂控制器及轮组、升降柱、夹指反馈控制。Isaac Sim 5.1 独立判定工件是否夹出、释放并放稳。

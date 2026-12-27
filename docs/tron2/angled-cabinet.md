# Cabinet to side table

[中文](#中文)

Use `--angled` for the [side-table policy](../../harness/src/rua_harness/benches/tron2/angled_cabinet.py). The DAM robot reaches into the open cabinet with its left hand, carries a free 500 g puck out and sets it down on the adjacent table. The shelf and table are both 0.730 m high. The puck is 68 mm across and 34 mm tall. The simulated friction coefficient is 0.25.

Follow the [Isaac client setup](isaac-cabinet.md) for the model, cameras, DAM and RPC. Before starting the server, export the table scene from the matching Mani-Sim checkout using a Python environment with USD bindings. Use the resulting `side-table/cabinet.usdc` as the server's `cabinet.usdc`. The client checks that the scene contains the side table.

```bash
python - <<'PY'
from pathlib import Path
from examples.cabinet_usd import export
from tron2_sim.cabinet import Cabinet

export(Path("side-table"), Cabinet(mass=0.5, friction=0.25, side_table=True))
PY
```

Once the server reports `READY`, run in the Fast-RUA checkout.

```bash
python -m rua_harness.benches.tron2.isaac_cabinet --angled \
  --dam-xml "$DAM_XML" --api-base http://127.0.0.1:18187/v1 \
  --model Fast-RUA-4B-SFT --out results/angled_cabinet
```

Fast-RUA selects the fixture from head RGB and chooses each action. The Harness uses depth to locate the visible top surface. It checks prerequisites before executing each choice. A premature release or finish leaves the robot in place and prompts another choice.

| Action | Motion and feedback |
| --- | --- |
| `DOCK`, `DESCEND`, `CLOSE` | Approach, lower the torso and reach with the open hand. The default approach uses pitch 50°, yaw −55°, roll 0° and offsets of (−5.162, 7.372, 2) mm in the current base frame. |
| `LIFT`, `WITHDRAW` | Check bilateral contact, raise the column 34 mm and reverse the chassis at 0.09 m/s for 3.52 s while holding this height. This leaves room to pass the open door stile. |
| `TRANSFER` | Drive laterally at 0.16 m/s. Use stopped base feedback to correct travel towards +0.640 m from the starting Y coordinate, within 20 mm. Check contact between segments. |
| `LOWER`, `RELEASE`, `FINISH` | Check the grasp point is inside the table edges by 40 mm. Command the column to 9 mm above the docking height to allow for deflection under load. Open the fingers and finish. |

Review `transcript.json` for choices, rejections and individual drive segments. The server records `extracted` after sustained grip and clearance. Success also requires the released part to settle on the table for 0.5 s. Inspect `settled_s` and `success` in `result.json`. The offline test below exercises the action checks and feedback corrections using synthetic data.

```bash
python -m pytest -q harness/tests/test_tron2_angled_cabinet.py
```

## 中文

使用 `--angled` 运行[斜向取件并放到旁桌](../../harness/src/rua_harness/benches/tron2/angled_cabinet.py)。柜门预先打开，货架与桌面同高 0.730 m。工件为自由刚体，质量 500 g、上部直径 68 mm、高 34 mm，仿真摩擦系数为 0.25。

按 [Isaac 客户端说明](isaac-cabinet.md#中文)配置模型、相机、DAM 与通信。先在配套的 Mani-Sim 仓库根目录，用支持 USD 的 Python 环境执行本文第一段命令。用生成的 `side-table/cabinet.usdc` 作为服务端的 `cabinet.usdc`。启动全新场景并等待 `READY`，再在 Fast-RUA 仓库根目录执行第二段命令。客户端会检查场景是否包含旁桌。

模型看头部 RGB 选孔位，Harness 用深度拟合可见顶面。每步由模型选动作，执行前检查条件。提前松爪或结束会被拒绝，模型需重新选择。

1. 模型选择靠近、下探、夹紧。默认俯仰 50°、偏航 −55°、滚转 0°。按当前基座坐标系给顶面点加上 (−5.162, 7.372, 2) mm 的偏移。
2. 双指接触后升柱 34 mm，保持柱高，以 0.09 m/s 倒退 3.52 秒，为绕过敞开的柜门立柱留出空间。再以 0.16 m/s 向侧方行驶，目标为基座 Y 坐标相对起点增加 0.640 m。每段停稳后根据反馈修正，允许误差 20 mm，分段间复查夹持。
3. 放置前检查抓取点距桌边至少 40 mm。考虑负载下垂，升降柱降到比靠柜时高 9 mm 的位置。模型选择松爪，最后选择结束。

`transcript.json` 保存模型决策、拒绝原因和分段底盘指令。服务端确认持续夹持并退出柜口后记录 `extracted`。松爪后工件还需在桌面稳定停留 0.5 秒。检查 `result.json` 中的 `settled_s` 与 `success`。本文第三段命令用合成反馈离线测试动作检查和横移修正。

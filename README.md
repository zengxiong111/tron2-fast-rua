# TRON2 Fast-RUA

**English** · [简体中文](README.zh-CN.md) · [Quick preview](#oem-gripper-preview) · [QR scan](#changchun-narrow-cabinet-and-qr-scan) · [Cabinet task](#cabinet-to-table-in-isaac-sim) · [Upstream Fast-RUA](docs/upstream.md)

Use [Fast-RUA](https://github.com/roboterax/Fast-RUA) with head and wrist cameras to control the TRON 2 arms, grippers, mobile base and lift in **MuJoCo** or **Isaac Sim**.

The [Harness](harness/src/rua_harness/benches/tron2) translates model outputs into actions and checks reachability and collisions. [tron2-mani-sim](https://github.com/zengxiong111/tron2-mani-sim) runs the controllers and physics loop. The [deployment repository](https://github.com/bcTiann/Fast-RUA-TRON2) supplies the reference interfaces and asset installer. All commands below run in simulation.

## OEM gripper preview

Use Python 3.12 on macOS or Linux. These commands put three fresh checkouts side by side. Skip the Git steps if you already have matching versions.

```bash
git clone https://github.com/zengxiong111/tron2-fast-rua.git
git clone https://github.com/zengxiong111/tron2-mani-sim.git
git clone https://github.com/bcTiann/Fast-RUA-TRON2.git
git -C Fast-RUA-TRON2 checkout 67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0
cd tron2-fast-rua

python3.12 -m venv .venvs/tron2
source .venvs/tron2/bin/activate
python -m pip install -r harness/requirements-tron2.txt
export SIM="$PWD/../tron2-mani-sim"
export REAL="$PWD/../Fast-RUA-TRON2"
export PYTHONPATH="$PWD/harness/src:$SIM"
python "$REAL/harness/scripts/tron2/fetch_mujoco_assets.py"
export TRON2_OEM_ROOT="$REAL/harness/src/rua_harness/assets/tron2/DACH_TRON2A"

python -m rua_harness.benches.tron2 --smoke --camera-bundle nominal --out results/tron2-oem
```

The preview uses nominal camera parameters and requires no weights, controller VM or Isaac Sim. Both hands move above fixed blocks and return home. Check the printed `result.json` path for `smoke_passed: true` and inspect the three views in `frames/`. This checks kinematics. Use a dynamic task to test grasping.

For the original D405 housings and brackets, set `TRON2_DACH_MESHES` as shown in [DAM assets](docs/tron2/setup.md#dam-mobile-manipulator). To use measured calibration, replace `nominal` with the path to your calibration bundle.

## Dynamic tasks

Prepare the V2.8.7 controller using the [pickup guide](docs/tron2/setup.md#controller-driven-pickup). Append the options below to `python -m rua_harness.benches.tron2`.

| Task | Options | Requirements |
| --- | --- | --- |
| Lift a free cube | `--pickup` | Scripted policy, no model |
| Pick, move and release a cube | `--pick-place` | Scripted policy, no model |
| Fast-RUA tabletop transfer | `--agent` | [Model server](docs/tron2/setup.md#model-driven-pick-and-place) |
| Approach the table and transfer a cube | `--agent --dam-xml "$DAM_XML"` | Model server and [DAM assets](docs/tron2/setup.md#dam-mobile-manipulator) |

## Changchun narrow cabinet and QR scan

Mobile TRON2 picked, transferred, placed and scanned a disc, then backed away in native Isaac Sim PhysX. Trial six ran from a cold start for **45.479 simulated seconds** without resuming. Fast-RUA generated restricted Python calls from head and wrist images. It corrected three rejected calls out of 20 and received confirmation for `robot.finish()`.

The 1 kg disc cleared a 200 mm opening. Final offset was **1.997 mm**, the reader decoded `TEST-CC-001`, and the base reversed 174.31 mm. Peak steering torque commanded by Mani-Sim was 9.001 Nm against a 10 Nm limit. Steering briefly moved the chassis forward 7.71 mm, exceeding the previous 5 mm allowance. This clear simulated bay allowed 15 mm. The single layout used detailed instructions, a preset approach angle and a calibrated station.

[Setup](docs/tron2/changchun/mobile-python.md) · [Run data](docs/tron2/changchun/cold-start.json) · [Scanner image](docs/tron2/changchun/cold-start.png) · [Trial history](docs/tron2/changchun/README.md)

## Cabinet to table in Isaac Sim

[Configure Fast-RUA-4B-SFT and the mobile robot](docs/tron2/setup.md). Start full-body physics and the RTX cameras using the [Mani-Sim live RGB-D guide](https://github.com/zengxiong111/tron2-mani-sim/blob/main/validation/isaac-native.md). Use the same calibration on both hosts.

| Policy | Model input | 500 g workpiece result |
| --- | --- | --- |
| [Visual grounding](docs/tron2/visual-grounding.md) | One sentence and three images. Fast-RUA selects the point and plan. The controller executes it. | [Completed transfer](docs/tron2/single-task-visual.json). Settled for 1.145 s. |
| [Direct motor commands](docs/tron2/single-task.md) | One sentence and unmarked head and wrist images | [D405 rerun](docs/tron2/single-task-d405.json) ended without a grasp. Peak lift was 0 mm. |
| [Geometric guidance](docs/tron2/native-cabinet.md) | Images, robot state, feasible grasp poses and travel options | [Trial 4](docs/tron2/native-cabinet-run.json) completed the transfer. The part settled for 1.108 s. |

The single-instruction trials used this exact task text.

> Take the metal workpiece out of the cabinet and place it on the wooden table.

All live trials used one table position, an open cabinet and a fixed head. The first three guided trials did not complete the task.

## Further reading

- **Interfaces** · [Camera calibration](docs/tron2/setup.md#head-and-wrist-cameras) · [Harness notes](docs/tron2/harness.zh-CN.md) · [Deployment comparison](docs/tron2/alignment.zh-CN.md)
- **Other trials** · [MuJoCo extraction](docs/tron2/setup.md#cabinet-extraction) · [Angled grasp](docs/tron2/angled-cabinet.md) · [Two-turn RoboDojo pickup](docs/tron2/setup.md#two-turn-pickup)
- **Upstream** · [Checkpoints](docs/upstream.md#model-checkpoints) · [Training and evaluation](docs/upstream.md#quick-start) · [Citation](CITATION.bib)

[Documentation index](docs/README.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE)

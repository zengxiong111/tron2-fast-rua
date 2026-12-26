# TRON2 仿真与真机的接口对照

[原厂四连杆夹爪 Harness](harness.zh-CN.md)已独立接入双臂 Python 会话。下面的 80 mm 平行夹爪与外置相机属于已归档的 RoboDojo 剪刀实验。

这里比较同一组关节角下的传感器读数和工具几何。真机参考版本为 [Fast-RUA-TRON2 67b8b5f](https://github.com/bcTiann/Fast-RUA-TRON2/tree/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0)。以下检查均在本地运行，不连接机器人，不启动 Kit、控制器或推理服务。

## 选择配套版本

| 仓库 | 本次核对的基线 | 职责 |
| --- | --- | --- |
| [tron2-fast-rua](https://github.com/zengxiong111/tron2-fast-rua/tree/tron2) | `tron2`，基于 `0559662` | 校验观测，执行模型决策和回合复核 |
| [tron2-robodojo](https://github.com/zengxiong111/tron2-robodojo/tree/24f4e03c77e023612d348aba00ab46acd09f44d7) | `tron2`，`24f4e03` | 场景、固定相机、夹爪安装、轨迹检查、官方奖励 |
| [tron2-mani-sim](https://github.com/zengxiong111/tron2-mani-sim/tree/codex/embedded-control-runtime) | `codex/embedded-control-runtime`，基于 `57dcb11` | DACH 模型、V2.8.7 运控、仿真接口与投影 |

核对时仿真默认分支 `main@26ad999` 缺少 Isaac Lab 适配、夹爪和路径检查。两个分支都声明 0.2.0。用下面的[预检](../../src/fast_rua/envs/tron2/preflight.py)检查实际导入的文件和接口。仅运行历史无视觉基线时加 `--no-vision`，支持旧的 `run_pickup` 签名。预检不检查固件、权重或 Kit 环境。

在本仓库根目录运行。示例沿用原本的本地目录名 `tron2-sim`。若克隆为 `tron2-mani-sim`，修改第一行即可。

```bash
export SIM="$PWD/../tron2-sim"
export TRON2_RUNTIME="$SIM/runtime"
export PYTHONPATH="$PWD/src:$PWD/../tron2-robodojo:$SIM${PYTHONPATH:+:$PYTHONPATH}"
python -m fast_rua.envs.tron2.preflight
python -m fast_rua.envs.tron2.alignment
python -m unittest discover -s tests/tron2 -v
```

[离线回放](../../src/fast_rua/envs/tron2/alignment.py)额外需要本次配套仿真代码中的 `tron2_sim.deployment` 和 `RGBDFrame.in_base`、NumPy、Pillow、MuJoCo，以及已准备的 `$TRON2_RUNTIME/build/model/xml/robot.xml` 和网格。仅检出原始 `57dcb11` 可以通过预检，无法运行新增的回放。默认读取[两轮实测存档](../../validation/tron2/turns/guarded/)。复核新的两轮回合时加 `--archive <推理端目录> --dojo <仿真端目录>/dojo/result.json`，两端必须来自同一回合。

## 为什么同一组关节角对应不同抓取点

[真机工具定义](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/self_collision.py#L18)给出的 SDK TCP 在手腕坐标系为 (−33.8, 0, −212.5) mm。真机再沿工具局部 −Z 轴移动 [30 或 42 mm](https://github.com/bcTiann/Fast-RUA-TRON2/blob/67b8b5ffa7c4a6dbe4f1d0c485ed43976e578ef0/harness/src/rua_harness/real/tron2/__init__.py)。[仿真夹具](https://github.com/zengxiong111/tron2-robodojo/blob/24f4e03c77e023612d348aba00ab46acd09f44d7/tron2_robodojo/robodojo_scissors.py#L28)使用平行滑块。回放用实际挂载后的 MJCF 和首帧关节角计算各点，并交叉检查控制器 FK 与相机记录的指间中点。

| 首帧左手参考点 | 在 `base_Link` 下的 XYZ，单位 mm |
| --- | --- |
| 仿真两指中点 | (161.69, 523.91, −416.00) |
| 仿真 `grip_tcp` | (161.69, 523.91, −424.00) |
| 仿真控制器上报的 SDK TCP | (161.41, 525.99, −510.30) |
| 按真机 `--prompt tron2` 推算的抓取点 | (161.41, 525.99, −540.30) |
| 按真机默认 `v1` 推算的抓取点 | (161.41, 525.99, −552.30) |

相对仿真 `grip_tcp`，两种真机配置在**手腕局部坐标系**中的差分别为 (−2.1, 0, −116.3) 和 (−2.1, 0, −128.3) mm。真机夹指沿局部 Y 轴闭合，仿真夹指沿局部 X 轴闭合。不能给世界坐标统一加一个 Z 偏移，也不能把预设抬升路径直接发往真机。需要迁移轨迹时，应先用对应夹爪模型、标定、桌面和碰撞检查重新规划。

## 哪些量可以对照

- **关节与时间**　控制器数组依次是左臂七轴、右臂七轴、头部俯仰和偏航，角度单位 rad。使用 `NAMES` 按名读取，不能按 Isaac 场景枚举顺序切片。位姿用 m 和 WXYZ。仿真每 40 个 1 ms 物理步回调一次，模型回合数另记。
- **视觉**　RoboDojo 的 960×640 外置相机保留 `external` 身份。其内参以像素边缘为原点，转入 `RGBDFrame` 时将主点各减 0.5。单轮和两轮的定位检查均用实际像素及光轴深度复算世界点。首帧剪刀表面点投影到基座为 (162.54, 525.44, −436.64) mm。仿真三路相机名称映射不代表已完成真机标定。
- **夹爪**　`opening` 的 0 为闭合、1 为全开。仿真间距按 80 mm 减去两指行程，第二帧为 22.66 mm，归一化开度约 0.283。真机 MoveJ 用 84 mm 标称行程，LimX 使用分段估算。模型侧 `holding` 仅在请求全开时为 `False`，其余为未知。仿真触觉、`possible_grasp` 和任务奖励单独保留。真机 `speed` 和 `force` 各为 0 到 100 的整数，默认各 50，不能直接当成仿真速度和牛顿数。
- **决策与执行**　继续使用受限的两轮 JSON 动作及原有漂移、轨迹和奖励检查。真机使用独立的 Python 会话和运动后端。回放仅比较观测与几何，无法验证实物抓取、软指形变或真机轨迹。

# 移动底盘与导航接口

依据[逐际动力移动底盘说明](https://www.limxdynamics.com/zh/documents/913377538636648448?product=all)第 1、5、6 节。适用于本分支的 DAM_TRON2A 模型和长春职大窄柜试验。

## 退车复核

[成功轮底盘记录](chassis-feedback.json)以抬臂停车时的 chassis_pose 为起点，将末段位移投影到起始车身坐标系。指令积分 172.8 mm，实际倒退 18.92 mm。右前转向轴相对纵向还有 44.57° 误差。按左前、右前、左后、右后顺序统计，右前轴在运动 48 帧、制动 20 帧的采样力矩均达到 10 N·m 模型限值。25 Hz 采样不能确定每个物理步的接触状态。取放与读码通过，退车未达标。

在原生 PhysX 客户端加 `--check-retreat` 可选用仿真退车检查。保留首段 48 个周期，停车后若位移不足且转向正常，按剩余距离最多追加两段，每段至多 24 个周期。转向饱和或未对齐时停止追加。试验阈值为退车 150–200 mm、横偏不超过 30 mm、航向变化不超过 0.1 rad、各舵角距纵轴不超过 10°、轮速不超过 0.1 rad/s。阈值来自仿真任务，未做安全距离认证。默认只记录退车结果，启用后总结果同时要求 handoff_ok 与 retreat.retreat_ok。未实现真实避障。

复核已有记录时，使用客户端 result.json 和同期服务器 trace.jsonl、commands.jsonl 所在目录。客户端的 trace.json 不能替代服务器记录。

```bash
python -m rua_harness.benches.tron2.chassis_feedback "$run/result.json" --recording "$recording"
```

## 官方导航适配器

[limx_nav.py](../../../harness/src/rua_harness/benches/tron2/limx_nav.py) 接受调用方提供的 httpx.Client 和令牌。覆盖地图切换、点位查询、初始位姿、点位导航及暂停、恢复、停止。调用方负责认证和 WebSocket 订阅。parse_pose、parse_work_status、parse_chassis、parse_motion 解析实时消息。GridTransform 需要地图栅格零点对应的米制坐标、分辨率和 Y 方向。区分顺时针角度与逆时针弧度。

导航请求受理后需过滤旧任务消息。第 6.4 节示例中的 204 与状态表冲突，matches_arrival 仅接受 221 且地图和点位 SN 匹配。状态快照不能替代硬件急停。接口仅用模拟响应验证，未接入机器人执行通道。官方指南未明确开放横向速度控制，禁止将单个导航点等同于 40 ms 的仿真横移指令。

## 模型范围

轴距 388 mm、轮距 338 mm。原厂 XML 底盘子树约 16.404 kg，升降支架另计 31.316 kg。官方整备重量 50–55 kg 的部件范围待确认。Mani-Sim 的 examples.audit_dam 可检查质量、质心和惯量。可选质量仅用于敏感性分析，未标定悬挂、电机、驻车制动或轮胎摩擦。

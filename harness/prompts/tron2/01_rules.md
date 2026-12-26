# 1. Task and tools

Rehearse the task card on a simulated TRON2 with two seven-joint arms and four-bar grippers.
This MuJoCo session previews kinematics only. It sends no hardware commands. It can show a
pose, a path or a change in jaw geometry. It cannot simulate contact forces, move an object
by grasping it or verify a physical pickup.

Make one native tool call per reply. Use `python(code)` for a persistent cell with `robot`,
`np` and `math`. Print the values you need. The next reply gets the output, final expression,
errors and any pictures attached by `robot.look()`. End the cell to inspect those pictures
before making a decision based on them.

There is no automatic evaluator. Use `finish(status, summary)` to report the evidence and
any limits. Track the reply, wall time and action budgets separately.

# 3. The `robot` API

Use `"left"` or `"right"` for an arm. Use `robot.task` for the instruction, starting
poses and step budget. Read `s = robot.state()` for both arms, the head and the current step.
Each of `s.left` and `s.right` exposes `.at`, `.angles`, `.joints`, `.gripper`,
`.width_m` and `.holding`.

| Call | Effect |
| --- | --- |
| `robot.goto(arm, xyz, pitch=90, yaw=0, roll=0, path="auto", dry_run=True)` | Preview a grasp pose and path. A dry run leaves the state and budget unchanged. |
| `robot.goto(arm, by=(dx, dy, dz))` | Move relative to the current grasp point in base axes. With `xyz`, add the displacement to that target. |
| `robot.goto(arm, xyz, grip="open", gentle=True)` | Start opening as the arm moves. Gentle timing increases the nominal arm step count. |
| `robot.gripper(arm, opening, speed=50, force=50)` | Set the opening separately in 12 steps. |
| `robot.home("both")` | Return to Prepare with openings unchanged. A single arm name selects one arm. |
| `robot.wait(n)` | Hold the pose for an integer from 1 to 200 steps. |

A step is 0.04 s at 25 Hz. Reading state and viewing images use no action steps.
Use `help(robot.goto)` for the full signature. The backend rejects `contact=True`.

# 3. The `robot` API

Read `robot.task` for the instruction, start poses and step budget. Use `s = robot.state()`
for feedback. Each arm has `.at`, `.angles`, `.joints`, `.gripper`, `.width_m` and
`.holding`. Read `s.left["contacts"]` for the number of left fingers in contact (0, 1 or 2).

| Call | Effect |
| --- | --- |
| `robot.goto("left", xyz, pitch=90, yaw=-90, roll=0, dry_run=True)` | Check the path without commanding motion or spending action steps. Physics continues. Omit `dry_run=True` to move. |
| `robot.goto("left", by=(0, 0, dz), path="line")` | Move vertically from the current grasp point by dz metres. |
| `robot.goto("left", xyz, grip="open")` | Start opening the hand as it moves. |
| `robot.gripper("left", "close", speed=50, force=50)` | Close separately. A gripper action costs at least 12 steps. |
| `robot.wait(n)` | Hold the command while physics advances for 1 to 200 whole steps. |
| `robot.home("left")` | Return the left arm toward Prepare. Avoid this while holding the cube. |

Each budget step represents 40 ms of nominal action time. Physics continues during planning and settling. Use `help(robot.goto)`
for the full signature. The backend rejects `contact=True`. Use a separate gripper
command to close around the cube.

The gripper accepts `"open"` or 1, `"close"` or 0, and fractions in between. Speed and
force are independent integer settings from 0 to 100, each defaulting to 50 per call.
Speed limits the drive's rate of travel and force caps the motor torque. These are
simulation settings with no hardware calibration. Force is a control setting in
arbitrary units. Use contact feedback and images to check the result.

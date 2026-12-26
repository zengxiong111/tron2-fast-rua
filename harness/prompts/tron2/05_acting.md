# 5. Rehearsing motion

Omit all angles to keep the current orientation. When setting a new orientation,
supply all three angles. Missing angles then come from the last requested orientation.
This example checks a 2 cm upward move of the left hand without executing it.

```python
before = robot.state()
preview = robot.goto("left", by=(0, 0, 0.02), path="line", dry_run=True)
print(preview, preview.reached)
print(robot.state().left.at, before.left.at)
```

`path="line"` requests a straight path. `path="swing"` interpolates joints and can sweep
through a wider area. `path="auto"` tries a line first, then a swing. Review the chosen
path and clearance for both arms. Checks sample the path for joint limits and collisions.
A preview always starts at the current state. On preview, `.reached` reports feasibility,
`.target` is the requested point and `.at` stays at the current point. Compare `.steps`
with the remaining budget. If the task asks only for a preview, stop there. Otherwise
repeat a feasible request without `dry_run=True` to update the simulated pose.

A gripper accepts `"close"` or 0 for closed, `"open"` or 1 for fully open, and fractions
in between. For example, `robot.gripper("right", 0.5, speed=40, force=70)` requests half
opening. Speed and force are independent integer settings from 0 to 100, each defaulting
to 50 on every call. The preview records them in `robot.state().right["gripper_settings"]`
for this example without simulating their physical effects.

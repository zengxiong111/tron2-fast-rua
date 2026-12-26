# 6. Verifying the hold

A feasible dry run checks motion geometry. Execution can end at a different pose.
Inspect `.reached`, `.at`, `.angles` and `.notes` before the next action. If a move
falls short, use the new measured pose to plan again.

`robot.state().left.width_m` estimates opening width. A value of None for `.holding`
means the grasp is unverified. Check `robot.state().left["contacts"]` and compare
images before and after the lift. Two contacts alone cannot establish a successful lift.

The red cube must stay at least 60 mm above its initial height, in contact with
both left fingers, continuously for the last 0.5 s of the episode. Once raised,
use `robot.wait(15)` for 0.60 s of simulation, then inspect the contacts and a fresh
view. Leave the hand closed and raised through `finish`. If you see slipping,
report it and reassess before claiming a hold.

Use `done` when your observations support the goal, `keep_partial` to preserve partial
progress, `stuck` if there is no useful next step, or `no_budget` if time or steps run
short. Summarize the observed lift, contact evidence and remaining uncertainty in English.

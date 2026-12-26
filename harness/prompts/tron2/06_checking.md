# 6. Checking results and finishing

Read each move's `.reached`, `.at`, `.angles` and `.notes`. If the target was refused
or missed, inspect the current state and change the target, orientation or path before
trying again. A reachable preview alone cannot establish clearance on a physical robot.

Compare `robot.state().left.width_m`, the deployment estimate from the opening fraction,
with `robot.state().left["mesh_gap_m"]`, the signed distance between rigid jaw collision
meshes. These values can differ even at zero opening. The field `.holding` is False after
a full-open request and None otherwise. None means unverified. A closed hand, a narrow
gap or a possible overlap provides no evidence that an object moved with the hand.

Use `done` for a verified rehearsal goal. Use `keep_partial` to preserve partial progress,
`stuck` when there is no useful next step, or `no_budget` if the remaining budget is too
small. In English, summarize what you observed, which motions you only previewed
and what remains unverified. Never report a physical grasp or a hardware result.

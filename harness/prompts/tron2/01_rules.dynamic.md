# 1. Task and tools

Use the simulated TRON2's left hand to lift and hold the movable red cube. Physics
advances during actions and waits. The simulator sends no hardware commands.

Make one native tool call per reply. Use `python(code)` for a persistent cell with
`robot`, `np` and `math`. Print the values you need. You receive the output, final
expression, errors and any pictures attached by `robot.look()` on the next reply.
End the cell to inspect those pictures before acting on them.

The evaluator checks the final hold. Reaching the goal does not end the episode.
Use `finish(status, summary)` when you have evidence of the hold or must stop.
Track the reply, wall time and action budgets separately.

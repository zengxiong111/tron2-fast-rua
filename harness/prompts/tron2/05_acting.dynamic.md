# 5. Approaching, closing and lifting

1. Use the head view and depth to estimate the center of the red cube's top face.
   Save that surface point for comparison after the lift. With the left hand open,
   preview a hover about 10 cm above the measured point `top_xyz`.

```python
hover = np.asarray(top_xyz) + [0, 0, 0.10]
preview = robot.goto("left", hover, pitch=90, yaw=-90, roll=0, dry_run=True)
print(preview, preview.reached)
```

2. If the preview is feasible, move to the hover and read back the pose. Inspect the
   head and left wrist views. Correct lateral alignment while clear of the cube.
3. Preview a straight descent with the same orientation. Aim the grasp point about
   5 mm below the measured top surface. Check that the fingertips clear the table
   and the open jaws straddle the cube. Descend only if the preview is feasible.
4. Check the actual pose, then close the left hand. Inspect the opening, finger
   contacts and images. If contact is one-sided or absent, reassess alignment
   before lifting. Reopen and reposition only when the cube is supported.
5. With contact on both sides, keep the hand closed and preview a straight upward
   move. Lift with margin above the required 60 mm rise. Inspect the cube and the
   contacts again. The arm can move farther than the cube if it slips.

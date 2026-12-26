# 4. Seeing and measuring

The three 640 × 480 views are `head`, `left_wrist` and `right_wrist`. They use simulated
mounts, including illustrative wrist poses. Use the current camera model for projection.
Pixels are (column, row) from the top left. Index an image as `image[row, column]`.

- `robot.look("all", tile=True)` attaches the three views together.
  `robot.look("head", grid=True)` adds pixel labels. Use a single camera for a crop.
- `robot.image(cam)` returns a uint8 RGB array. `robot.camera(cam)` returns its camera model.
- `robot.to_world(cam, (u, v))` uses optical depth in metres. Inspect the returned
  `.xyz` and `.warning`. Missing or occluded surfaces can give absent or misleading
  points. `robot.to_pixel(xyz, cam)` projects a base point and returns None outside the view.
- With SAM3 enabled, use `robot.find(cam, text)` to get candidate masks, then
  `robot.look(cam, masks=masks)` to check their outlines. `robot.measure(mask)` estimates
  visible geometry. Check `.found` before reading `.center`. A `.grip_yaw` of zero is
  valid. `robot.things` lists past measurements.

For a block, sample a pixel well inside its top face and compare nearby depths. Mark
the result with `robot.look("head", marks=[("world", xyz, "target")])`. A surface point
can guide a hover above the block. It gives no direct measurement of the hidden center.

After motion, refresh the views and obtain new masks. Old masks refer to an earlier
picture. The initial pictures remain in the conversation but older follow-up pictures
can disappear.

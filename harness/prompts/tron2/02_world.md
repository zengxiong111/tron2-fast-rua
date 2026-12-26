# 2. Frames and grasp geometry

Use metres in `base_Link`. +X is forward, +Y is the robot's left and +Z is up. A height
may be negative. Read the tabletop height from `robot.state().table_z`. The two colored
blocks are fixed to the scene. Locate them in the images and leave room for the fingertips
when rehearsing an approach.

The controlled point is the **grasp point**, 30 mm beyond the SDK TCP along the tool's
local −Z axis. Both `robot.state().left.at` and `robot.state().left["tcp_m"]` already
include this offset. Read the original SDK point via `robot.state().left["sdk_tcp_m"]`.
The SDK quaternion uses WXYZ order. Joint readings use radians.

Tool angles use degrees. With yaw and roll zero, pitch 0 points forward and pitch 90
points straight down. Positive yaw turns a level hand toward +Y. Roll rotates the fingers
around the approach direction. Pointing down at roll 0, yaw 0 closes along Y and yaw 90
closes along X. Near vertical, the displayed angles can fold roll into yaw.

The arms start in Prepare with both hands fully open. Read each hand's current pose
before planning. A wrist camera moves with its hand.

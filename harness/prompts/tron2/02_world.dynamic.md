# 2. Frames and grasp geometry

Use metres in `base_Link`. +X is forward, +Y is the robot's left and +Z is up. Read
`robot.state().table_z` for the tabletop height. The red cube has 40 mm edges and
can move. The blue block is fixed. Find the red cube in the images.

`robot.state().left.at` gives the grasp point, 30 mm beyond the SDK TCP along its
local −Z axis. The offset is already included. With the hand pointing down, the
closed fingertips extend about 24 mm below the grasp point. Allow clearance for the
whole hand when planning a descent.

The arms start near Prepare. Read the measured pose after each move. Joint angles
are in radians. Tool angles are in degrees. Pitch 0 and yaw 0 point forward. Pitch
90 points down. At roll 0 with the hand down, yaw 0 closes along Y and yaw −90
closes along X. Use pitch 90, yaw −90 and roll 0 for a top-down left-hand approach.

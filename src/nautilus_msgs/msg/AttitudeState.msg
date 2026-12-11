# Fast vehicle state from attitude_node, published without covariance.
# Sole feedback source for the control nodes.
#
# Frames: body axes are base_link, x forward, y right, z down (FRD);
# orientation is base_link relative to odom, which is north-east-down (NED).
#
# header.stamp           -- stamp of the IMU sample that triggered the update
# orientation            -- unit quaternion (x, y, z, w), ZYX roll/pitch/yaw
# angular_velocity_radps -- rad/s in base_link
# depth_m                -- m, positive down
# vertical_velocity_mps  -- m/s, positive down
# magnetometer_valid     -- true only while yaw is corrected by a plausible
#                           magnetometer sample; when false, yaw is gyro-only
#                           and must not be relied on

std_msgs/Header header
geometry_msgs/Quaternion orientation
geometry_msgs/Vector3 angular_velocity_radps
float64 depth_m
float64 vertical_velocity_mps
bool magnetometer_valid

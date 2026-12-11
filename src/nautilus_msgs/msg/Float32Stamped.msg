# Stamped float scalar. Used for /water/density (kg/m^3): an integer would
# quantise density in 1 kg/m^3 steps (~0.1 %), the same order as the
# glider's net-buoyancy margin.
#
# header.stamp -- sample time (not publish time)

std_msgs/Header header
float32 data

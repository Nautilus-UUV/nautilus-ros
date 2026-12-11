# Stamped float scalar. Used for:
#   /water/density      kg/m^3. An integer would quantise density in
#                       1 kg/m^3 steps (~0.1 %), the same order as the
#                       glider's net-buoyancy margin.
#   /external/salinity  practical salinity, PSU (~g/kg)
#
# header.stamp -- sample time (not publish time)

std_msgs/Header header
float32 data

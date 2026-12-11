# Converted depth from salinity_node: the single pressure -> metres
# conversion point of the stack. Consumed by the estimators only.
#
# header.stamp   -- pressure sample time (not publish time)
# depth_m        -- m, positive down, 0 = surface registered at dive init
# variance       -- m^2 (0 = unknown). Until a surface reference has been
#                   registered from /init/dive the depth is published with a
#                   large variance so consumers can see it is not referenced.
# density_source -- which density the conversion used (constants below)

uint8 DENSITY_DEFAULT=0
uint8 DENSITY_PROFILE=1
uint8 DENSITY_MEASURED=2

std_msgs/Header header
float64 depth_m
float64 variance
uint8 density_source

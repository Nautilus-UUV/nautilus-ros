cmake_minimum_required(VERSION 3.8)
project(nautilus_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MissionCommand.msg"
  "msg/BcuPumpCommand.msg"
  "msg/BcuPumpUntilPressureCommand.msg"
  "msg/DiveInit.msg"
  "msg/AnomalyLabel.msg"
  "msg/Depth.msg"
  "msg/AttitudeState.msg"
  "msg/Float32Stamped.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_package()

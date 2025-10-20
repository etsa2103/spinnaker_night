cmake_minimum_required(VERSION 3.0.2)
project(spinnaker_night)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  std_srvs
  cv_bridge
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/spinnaker_night_node.py
  scripts/hd.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

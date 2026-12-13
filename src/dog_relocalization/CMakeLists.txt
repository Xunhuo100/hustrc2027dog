cmake_minimum_required(VERSION 3.12)
project(dog_relocalization)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

include_directories(include)
include_directories(${PCL_INCLUDE_DIRS})
include_directories(${EIGEN3_INCLUDE_DIR})

add_executable(relocalization_server_node
  src/relocalization_server_node.cpp
  include/Scancontext/Scancontext.cpp
)

target_link_libraries(relocalization_server_node
  ${PCL_LIBRARIES}
  Threads::Threads
)

ament_target_dependencies(relocalization_server_node
  rclcpp
  sensor_msgs
  geometry_msgs
  std_srvs
  pcl_ros
  pcl_conversions
)

install(TARGETS relocalization_server_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include
  DESTINATION include
)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()

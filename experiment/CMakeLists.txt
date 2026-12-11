cmake_minimum_required(VERSION 2.8.3)
project(robot_sim)

set( CMAKE_CXX_STANDARD 14)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}  -std=c++0x")

find_package(catkin REQUIRED COMPONENTS
  dynamic_reconfigure
  cv_bridge
  image_transport
  roscpp
  serial
  std_msgs
  sensor_msgs
  actionlib
  actionlib_msgs
  control_msgs 
  move_base_msgs
  trajectory_msgs
  cmake_modules
  moveit_core
  moveit_msgs
  moveit_visual_tools
  moveit_ros_planning_interface
  tf2_geometry_msgs
  tf
  geometry_msgs
  pcl_conversions
  pcl_ros
)

find_package(CURL REQUIRED)
##
find_package(Eigen3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONCPP REQUIRED jsoncpp)
##

catkin_package(
  INCLUDE_DIRS
  CATKIN_DEPENDS
  dynamic_reconfigure
    roscpp
    serial
    std_msgs
    sensor_msgs
    geometry_msgs
    nav_msgs actionlib
    move_base_msgs
    control_msgs
    trajectory_msgs
    interactive_markers
    moveit_core
    moveit_visual_tools
    moveit_ros_perception
    moveit_ros_planning_interface
    pluginlib
    actionlib_msgs
)

set(OpenCV_DIR /opt/ros/kinetic/share/OpenCV-3.3.1-dev)
find_package( OpenCV REQUIRED )

find_package(PCL 1.2 REQUIRED)
include_directories(
  ${PCL_INCLUDE_DIRS}
  ${catkin_INCLUDE_DIRS}
  ${CURL_INCLUDE_DIRS}
)
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})


include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  "/usr/include/eigen3"
  ${PCL_INCLUDE_DIRS}
)

link_directories(
  ${catkin_LIB_DIRS} 
)

## compound_eye_compositor
add_executable(compound_eye_compositor ${PROJECT_SOURCE_DIR}/src/compound_eye_compositor.cpp)
add_dependencies(compound_eye_compositor ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(compound_eye_compositor ${catkin_LIBRARIES} ${OpenCV_LIBRARIES})

## compound_eye_controller
add_executable(compound_eye_controller ${PROJECT_SOURCE_DIR}/src/compound_eye_controller.cpp)
add_dependencies(compound_eye_controller ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_include_directories(compound_eye_controller PRIVATE ${EIGEN3_INCLUDE_DIRS} ${JSONCPP_INCLUDE_DIRS})
target_link_libraries(compound_eye_controller ${catkin_LIBRARIES} ${OpenCV_LIBRARIES} ${JSONCPP_LIBRARIES})

## Test of the sign in the IBVS as defined in the compound_eye_controller
add_executable(ibvs_sign_test ${PROJECT_SOURCE_DIR}/src/ibvs_sign_test.cpp)
target_link_libraries(ibvs_sign_test ${catkin_LIBRARIES} ${OpenCV_LIBRARIES} ${JSONCPP_LIBRARIES})
add_dependencies(ibvs_sign_test ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})



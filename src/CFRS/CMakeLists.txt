cmake_minimum_required(VERSION 3.8)
project(cfrs)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(phasespace_msgs QUIET)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

# add the executable
if(phasespace_msgs_FOUND)
  add_executable(mission_node src/cfrs/mission.cpp)
  target_include_directories(mission_node PUBLIC
    $<BUILD_INTERFACE:${EIGEN3_INCLUDE_DIRS}>
  )
  ament_target_dependencies(mission_node
    rclcpp
    geometry_msgs
    nav_msgs
    visualization_msgs
    phasespace_msgs
  )
else()
  message(WARNING "phasespace_msgs not found: mission_node will not be built; c3bf_controller remains available.")
endif()

# install the executable
if(TARGET mission_node)
  install(TARGETS mission_node DESTINATION lib/${PROJECT_NAME})
endif()

install(PROGRAMS src/cfrs/ra_rm.py DESTINATION lib/${PROJECT_NAME} RENAME c3bf_controller)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()

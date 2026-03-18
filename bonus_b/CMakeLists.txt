cmake_minimum_required(VERSION 3.16)
project(pointcloud_projector CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake    REQUIRED)
find_package(rclcpp          REQUIRED)
find_package(sensor_msgs     REQUIRED)
find_package(cv_bridge       REQUIRED)
find_package(OpenCV          REQUIRED)
find_package(PCL             REQUIRED COMPONENTS common io)

add_executable(pointcloud_projector_node
    src/pointcloud_projector.cpp
)

target_include_directories(pointcloud_projector_node PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
)

target_link_libraries(pointcloud_projector_node
    ${OpenCV_LIBS}
    ${PCL_LIBRARIES}
)

ament_target_dependencies(pointcloud_projector_node
    rclcpp sensor_msgs cv_bridge)

install(TARGETS pointcloud_projector_node
    DESTINATION lib/${PROJECT_NAME})

ament_package()

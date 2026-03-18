cmake_minimum_required(VERSION 3.16)
project(stereo_publisher CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake      REQUIRED)
find_package(rclcpp            REQUIRED)
find_package(sensor_msgs       REQUIRED)
find_package(cv_bridge         REQUIRED)
find_package(image_transport   REQUIRED)
find_package(OpenCV            REQUIRED)

# Pull in the main pipeline sources
set(MAIN_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set(MAIN_INC ${CMAKE_CURRENT_SOURCE_DIR}/../include)

add_executable(stereo_publisher_node
    src/stereo_publisher.cpp
    ${MAIN_SRC}/camera_source.cpp
    ${MAIN_SRC}/frame_synchronizer.cpp
    ${MAIN_SRC}/processing_stage.cpp
    ${MAIN_SRC}/aggregator.cpp
)

target_include_directories(stereo_publisher_node PRIVATE
    ${MAIN_INC}
    ${OpenCV_INCLUDE_DIRS}
)

ament_target_dependencies(stereo_publisher_node
    rclcpp sensor_msgs cv_bridge image_transport)

target_link_libraries(stereo_publisher_node ${OpenCV_LIBS})

install(TARGETS stereo_publisher_node
    DESTINATION lib/${PROJECT_NAME})

ament_package()

cmake_minimum_required(VERSION 3.16)
project(stereo_pipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Main executable
# ---------------------------------------------------------------------------
add_executable(stereo_pipeline
    src/main.cpp
    src/camera_source.cpp
    src/frame_synchronizer.cpp
    src/processing_stage.cpp
    src/aggregator.cpp
)

target_include_directories(stereo_pipeline PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(stereo_pipeline PRIVATE
    ${OpenCV_LIBS}
    Threads::Threads
)

target_compile_options(stereo_pipeline PRIVATE -Wall -Wextra -O2)

target_compile_definitions(stereo_pipeline PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

# ---------------------------------------------------------------------------
# Tests (optional, built only if gtest is available)
# ---------------------------------------------------------------------------
find_package(GTest QUIET)
if(GTest_FOUND)
    enable_testing()
    add_executable(test_synchronizer tests/test_synchronizer.cpp
        src/frame_synchronizer.cpp)
    target_include_directories(test_synchronizer PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_synchronizer PRIVATE
        GTest::gtest_main Threads::Threads)
    add_test(NAME SynchronizerTests COMMAND test_synchronizer)
endif()

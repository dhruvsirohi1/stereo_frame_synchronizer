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
# SIMD detection
# ---------------------------------------------------------------------------
include(CheckCXXCompilerFlag)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
    check_cxx_compiler_flag("-msse2" COMPILER_SUPPORTS_SSE2)
    if(COMPILER_SUPPORTS_AVX2)
        set(SIMD_FLAGS "-mavx2")
        set(SIMD_DEFINITION "HAVE_AVX2")
        message(STATUS "SIMD: AVX2 enabled")
    elseif(COMPILER_SUPPORTS_SSE2)
        set(SIMD_FLAGS "-msse2")
        set(SIMD_DEFINITION "HAVE_SSE2")
        message(STATUS "SIMD: SSE2 enabled")
    else()
        message(STATUS "SIMD: no x86 SIMD available, using scalar")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    # NEON is mandatory on AArch64 — no extra compiler flags required
    set(SIMD_DEFINITION "HAVE_NEON")
    message(STATUS "SIMD: NEON enabled (AArch64)")
else()
    message(STATUS "SIMD: unsupported architecture, using scalar")
endif()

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

target_compile_options(stereo_pipeline PRIVATE -Wall -Wextra -O2 ${SIMD_FLAGS})

target_compile_definitions(stereo_pipeline PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    ${SIMD_DEFINITION}
)

# ---------------------------------------------------------------------------
# Performance benchmark (always built — no external dependencies)
# ---------------------------------------------------------------------------
add_executable(bench_pipeline
    tests/bench_pipeline.cpp
    src/frame_synchronizer.cpp
    src/processing_stage.cpp
)

target_include_directories(bench_pipeline PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(bench_pipeline PRIVATE Threads::Threads)

# -O3 for the benchmark to match realistic production performance
target_compile_options(bench_pipeline PRIVATE -Wall -Wextra -O3 ${SIMD_FLAGS})

target_compile_definitions(bench_pipeline PRIVATE ${SIMD_DEFINITION})

# ---------------------------------------------------------------------------
# Tests — GTest fetched automatically so Docker builds need no extra packages
# ---------------------------------------------------------------------------
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
)
# Prevent GTest from overriding our compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(test_synchronizer tests/test_synchronizer.cpp
    src/frame_synchronizer.cpp)
target_include_directories(test_synchronizer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_synchronizer PRIVATE
    GTest::gtest_main Threads::Threads)
target_compile_definitions(test_synchronizer PRIVATE ${SIMD_DEFINITION})
add_test(NAME SynchronizerTests COMMAND test_synchronizer)

add_executable(test_sorted_ring_buffer tests/test_sorted_ring_buffer.cpp)
target_include_directories(test_sorted_ring_buffer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_sorted_ring_buffer PRIVATE GTest::gtest_main)
add_test(NAME SortedRingBufferTests COMMAND test_sorted_ring_buffer)

add_executable(test_thread_safe_queue tests/test_thread_safe_queue.cpp)
target_include_directories(test_thread_safe_queue PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_thread_safe_queue PRIVATE
    GTest::gtest_main Threads::Threads)
add_test(NAME ThreadSafeQueueTests COMMAND test_thread_safe_queue)

add_executable(test_processing_stage tests/test_processing_stage.cpp
    src/processing_stage.cpp)
target_include_directories(test_processing_stage PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_processing_stage PRIVATE
    GTest::gtest_main Threads::Threads)
target_compile_options(test_processing_stage PRIVATE ${SIMD_FLAGS})
target_compile_definitions(test_processing_stage PRIVATE ${SIMD_DEFINITION})
add_test(NAME ProcessingStageTests COMMAND test_processing_stage)

add_executable(test_aggregator tests/test_aggregator.cpp
    src/aggregator.cpp)
target_include_directories(test_aggregator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_aggregator PRIVATE
    GTest::gtest_main Threads::Threads ${OpenCV_LIBS})
add_test(NAME AggregatorTests COMMAND test_aggregator)

#include "aggregator.hpp"
#include "camera_source.hpp"
#include "frame_synchronizer.hpp"
#include "processing_stage.hpp"
#include "profiler.hpp"

#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Usage:  stereo_pipeline <input_dir> <output_dir> [num_workers] [strip_count]
//
// Defaults: num_workers=4, strip_count=4
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_dir> <output_dir> [num_workers=4] [strip_count=4]\n";
        return 1;
    }

    const fs::path base = PROJECT_SOURCE_DIR;
    const std::string input_dir  = fs::path(argv[1]).is_absolute()
                                       ? argv[1]
                                       : (base / argv[1]).string();
    const std::string output_dir = fs::path(argv[2]).is_absolute()
                                       ? argv[2]
                                       : (base / argv[2]).string();
    const int num_workers  = (argc > 3) ? std::stoi(argv[3]) : 4; // ProcessingStage thread pool size
    const int strip_count  = (argc > 4) ? std::stoi(argv[4]) : 4; // row-strips per image for parallel downsampling

    std::cout << "=== Stereo Stream Simulation ===\n"
              << "  input  : " << input_dir  << "\n"
              << "  output : " << output_dir << "\n"
              << "  workers: " << num_workers << "\n"
              << "  strips : " << strip_count << "\n\n";

    // --- Wire the pipeline ---------------------------------------------------
    //
    //   CameraSource(left)  ──┐
    //                         ├──> FrameSynchronizer ──> ProcessingStage ──> Aggregator
    //   CameraSource(right) ──┘
    //
    // Each arrow represents a ThreadSafeQueue. Components run on separate threads.
    // -------------------------------------------------------------------------

    Aggregator aggregator(output_dir);

    ProcessingStage processing(
        [&aggregator](MatchedPair pair) { aggregator.push(std::move(pair)); },
        num_workers, strip_count);

    FrameSynchronizer synchronizer(
        [&processing](MatchedPair pair) { processing.push(std::move(pair)); });

    CameraSource left_camera(
        CameraSide::LEFT, input_dir,
        [&synchronizer](Frame f) { synchronizer.push_frame(std::move(f)); },
        [&synchronizer](CameraSide s) { synchronizer.signal_done(s); });

    CameraSource right_camera(
        CameraSide::RIGHT, input_dir,
        [&synchronizer](Frame f) { synchronizer.push_frame(std::move(f)); },
        [&synchronizer](CameraSide s) { synchronizer.signal_done(s); });

    // --- Start all components (order: sinks first so no frames are dropped) --
    aggregator.start();
    processing.start();
    synchronizer.start();
    left_camera.start();
    right_camera.start();

    // --- Wait for cameras to finish streaming --------------------------------
    left_camera.join();
    right_camera.join();

    // --- Propagate shutdown through the pipeline -----------------------------
    synchronizer.join();       // closes when both cameras signal done
    processing.close();
    processing.join();
    aggregator.close();
    aggregator.join();

    std::cout << "\n=== Pipeline complete ===\n";
    Profiler::instance().print_summary();
    return 0;
}

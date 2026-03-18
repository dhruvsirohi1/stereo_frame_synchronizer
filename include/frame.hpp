#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Which physical camera this frame came from.
enum class CameraSide { LEFT, RIGHT };

// A single grayscale image frame produced by one camera.
struct Frame {
    int64_t    timestamp_ms{0};            // UTC capture time in milliseconds
    CameraSide side{CameraSide::LEFT};     // originating camera
    int        width{0};                   // image width in pixels
    int        height{0};                  // image height in pixels
    std::vector<uint8_t> data;             // grayscale pixels, row-major
    std::string          filename;         // original filename (no directory path)

    // Profiling: wall-clock µs when this frame was dequeued by FrameSynchronizer.
    // Populated only when STEREO_PROFILE=1; zero otherwise.
    int64_t arrive_us{0};
};

// A synchronised left/right pair ready for processing.
struct MatchedPair {
    Frame    left;                         // left-camera frame
    Frame    right;                        // right-camera frame
    uint64_t sequence_id{0};              // monotonic index assigned by FrameSynchronizer; used for ordered output

    // Convenience accessor: pair timestamp is defined by the left frame.
    int64_t timestamp() const { return left.timestamp_ms; }

    // Profiling: wall-clock µs when this pair entered the ProcessingStage worker.
    // Populated only when STEREO_PROFILE=1; zero otherwise.
    int64_t process_start_us{0};
};

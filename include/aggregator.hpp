#pragma once

#include "frame.hpp"
#include "thread_safe_queue.hpp"

#include <limits>
#include <map>
#include <string>
#include <thread>

// Aggregator receives processed MatchedPairs (potentially out-of-order due to
// parallel processing) and writes them to disk in strict chronological order
// using the sequence_id assigned by the FrameSynchronizer.
class Aggregator {
public:
    // `output_dir` : directory where matched output PNGs will be written (created if absent).
    explicit Aggregator(const std::string& output_dir);

    // Enqueue a downsampled pair for ordered writing.
    void push(MatchedPair pair);

    // Close the input queue; causes the worker thread to drain and exit.
    void close();

    // Spawn the worker thread; returns immediately.
    void start();

    // Block until the worker thread exits.
    void join();

private:
    // Worker thread: reorders incoming pairs by sequence_id and writes them in order.
    void run();

    // Write both the left and right downsampled images of a pair to output_dir_.
    void write_pair(const MatchedPair& pair);

    // Construct the output filename for one image of a matched pair.
    // Format: matched-{ts_left}+{ts_right}_camera-{side}_width-{w}_height-{h}.png
    static std::string make_output_filename(int64_t ts_left, int64_t ts_right,
                                            CameraSide side,
                                            int width, int height);

    ThreadSafeQueue<MatchedPair>    input_queue_;      // receives pairs from ProcessingStage
    std::string                     output_dir_;        // destination directory for output files
    std::thread                     thread_;            // the worker thread

    // Reordering buffer: holds pairs that arrived before their predecessors were written.
    std::map<uint64_t, MatchedPair> pending_;
    uint64_t                        next_expected_{0}; // next sequence_id to flush

    int written_count_{0};  // total stereo pairs written to disk

    // Monotonicity guard: last left-frame timestamp successfully written.
    int64_t last_written_ts_{std::numeric_limits<int64_t>::min()};
};

#pragma once

#include "frame.hpp"
#include "thread_safe_queue.hpp"

#include <functional>
#include <thread>

// ProcessingStage runs a single worker thread.
// Pairs arrive via push(), are downsampled (width/2 x height/2, 2x2 block
// average), then forwarded via on_output().
// cv::resize is NOT used.
class ProcessingStage {
public:
    using OutputCallback = std::function<void(MatchedPair)>;

    explicit ProcessingStage(OutputCallback on_output);

    void push(MatchedPair pair);
    void close();
    void start();
    void join();

private:
    void worker_run();

    static void downsample(const uint8_t* src, uint8_t* dst,
                           int src_w, int dst_w, int dst_h);

    ThreadSafeQueue<MatchedPair> queue_;
    OutputCallback               on_output_;
    std::thread                  worker_;
};

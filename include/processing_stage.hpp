#pragma once

#include "frame.hpp"
#include "thread_safe_queue.hpp"

#include <functional>
#include <thread>
#include <vector>

// ProcessingStage: one pair processed at a time.
// N persistent strip-worker threads split each pair's left+right frames into
// horizontal slices and downsample in parallel (2x2 block average, output
// width/2 x height/2).  SIMD path selected at compile time:
//   HAVE_AVX2  → 16 output pixels / iteration  (AVX2)
//   HAVE_SSE2  →  8 output pixels / iteration  (SSE2)
//   HAVE_NEON  →  8 output pixels / iteration  (AArch64 NEON)
//   default    →  scalar
// cv::resize is NOT used.
class ProcessingStage {
public:
    using OutputCallback = std::function<void(MatchedPair)>;

    // num_workers=0 → std::thread::hardware_concurrency()
    explicit ProcessingStage(OutputCallback on_output, unsigned num_workers = 0);

    void push(MatchedPair pair);
    void close();
    void start();
    void join();

private:
    void dispatcher_run();
    void strip_worker_run();

    // Downsample rows [y_start, y_start+y_rows) of src into dst.
    // src_w: source stride; dst_w: destination stride.
    static void downsample_strip(const uint8_t* src, uint8_t* dst,
                                 int src_w, int dst_w,
                                 int y_start, int y_rows);

    ThreadSafeQueue<MatchedPair>           queue_;        // incoming pairs
    ThreadSafeQueue<std::function<void()>> strip_queue_;  // per-strip jobs
    OutputCallback                         on_output_;
    unsigned                               num_workers_;
    std::thread                            dispatcher_;
    std::vector<std::thread>               strip_pool_;
};

#pragma once

#include "frame.hpp"
#include "thread_safe_queue.hpp"

#include <functional>
#include <thread>
#include <vector>

// ProcessingStage maintains a pool of worker threads. When a MatchedPair
// arrives via push(), it is immediately decomposed into (strip_count * 2)
// fine-grained strip tasks — strip_count strips per image (left and right).
// These tasks are enqueued into a shared work queue that all workers drain,
// so the downsampling work for every pair is spread across the entire pool.
//
// Downsampling: width/2 x height/2 via 2×2 block averaging.
// cv::resize is NOT used; downsampling is implemented from scratch.
class ProcessingStage {
public:
    using OutputCallback = std::function<void(MatchedPair)>; // called once per processed pair

    // `on_output`   : callback invoked when a downsampled pair is ready
    // `num_workers` : number of threads in the pool (each handles one pair at a time)
    // `strip_count` : number of horizontal row-strips each image is divided into
    ProcessingStage(OutputCallback on_output,
                    int num_workers = 4,
                    int strip_count = 4);

    // Enqueue a matched pair for downsampling.
    void push(MatchedPair pair);

    // Close the input queue; causes worker threads to drain and exit.
    void close();

    // Spawn all worker threads; returns immediately.
    void start();

    // Block until all worker threads have exited.
    void join();

private:
    // Entry point for each worker thread: pops pairs and processes them.
    void worker_run();

    // Compute output pixels for rows [row_start, row_end) of the downsampled image.
    // Each output pixel is the average of a 2×2 block in the source image.
    static void downsample_rows(
        const uint8_t* src, uint8_t* dst,
        int src_w, int dst_w, int dst_h,
        int row_start, int row_end);

    ThreadSafeQueue<std::function<void()>> work_queue_;  // strip tasks executed by the worker pool
    OutputCallback               on_output_;    // downstream result consumer
    int                          num_workers_;  // size of the thread pool
    int                          strip_count_;  // row-strips per image for parallel downsampling
    std::vector<std::thread>     workers_;      // the worker threads
};

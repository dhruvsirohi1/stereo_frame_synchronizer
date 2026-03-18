#pragma once

#include "frame.hpp"
#include "thread_safe_queue.hpp"

#include <functional>
#include <thread>
#include <vector>

// ProcessingStage maintains a pool of worker threads. Each worker picks up a
// MatchedPair and orchestrates the parallel downsampling of both images.
//
// Downsampling: width/2 x height/2 via 2×2 block averaging.
// The pixel rows are partitioned across strip_count_ async tasks so that both
// left and right images are processed concurrently in multiple strips each.
//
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

    // Downsample `src` (src_w × src_h) to (src_w/2 × src_h/2) using 2×2 averaging.
    // The output rows are split into `num_strips` horizontal bands, each processed
    // concurrently via std::async. Returns the downsampled pixel buffer.
    static std::vector<uint8_t> parallel_downsample(
        const std::vector<uint8_t>& src,
        int src_w, int src_h,
        int num_strips);

    // Compute output pixels for rows [row_start, row_end) of the downsampled image.
    // Each output pixel is the average of a 2×2 block in the source image.
    static void downsample_rows(
        const uint8_t* src, uint8_t* dst,
        int src_w, int dst_w, int dst_h,
        int row_start, int row_end);

    ThreadSafeQueue<MatchedPair> input_queue_;  // incoming matched pairs
    OutputCallback               on_output_;    // downstream result consumer
    int                          num_workers_;  // size of the thread pool
    int                          strip_count_;  // row-strips per image for parallel downsampling
    std::vector<std::thread>     workers_;      // the worker threads
};

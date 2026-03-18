#include "processing_stage.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <future>
#include <iostream>

// ---------------------------------------------------------------------------
// Construction / lifecycle
// ---------------------------------------------------------------------------

ProcessingStage::ProcessingStage(OutputCallback on_output,
                                 int num_workers,
                                 int strip_count)
    : on_output_(std::move(on_output)),
      num_workers_(num_workers),
      strip_count_(strip_count) {}

// Spawn all num_workers_ worker threads.
void ProcessingStage::start() {
    workers_.reserve(num_workers_);
    for (int i = 0; i < num_workers_; ++i) {
        workers_.emplace_back(&ProcessingStage::worker_run, this);
    }
}

// Wait for all worker threads to drain and exit.
void ProcessingStage::join() {
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

// Enqueue a pair for downsampling; callable from any thread.
void ProcessingStage::push(MatchedPair pair) {
    input_queue_.push(std::move(pair));
}

// Signal end-of-stream; workers will exit after draining remaining pairs.
void ProcessingStage::close() {
    input_queue_.close();
}

// ---------------------------------------------------------------------------
// Custom downsampling — no cv::resize
// ---------------------------------------------------------------------------

// Process output rows [row_start, row_end) using 2×2 block averaging.
// Each output pixel = mean of the corresponding 2×2 block in src.
void ProcessingStage::downsample_rows(const uint8_t* src, uint8_t* dst,
                                      int src_w, int dst_w, int /*dst_h*/,
                                      int row_start, int row_end) {
    for (int y = row_start; y < row_end; ++y) {
        for (int x = 0; x < dst_w; ++x) {
            // Top-left, top-right, bottom-left, bottom-right of the 2×2 block
            uint32_t sum =
                static_cast<uint32_t>(src[(2 * y)     * src_w + (2 * x)    ]) +
                static_cast<uint32_t>(src[(2 * y)     * src_w + (2 * x + 1)]) +
                static_cast<uint32_t>(src[(2 * y + 1) * src_w + (2 * x)    ]) +
                static_cast<uint32_t>(src[(2 * y + 1) * src_w + (2 * x + 1)]);
            dst[y * dst_w + x] = static_cast<uint8_t>(sum / 4);
        }
    }
}

// Downsample a full image by partitioning its rows across num_strips async tasks.
std::vector<uint8_t> ProcessingStage::parallel_downsample(
    const std::vector<uint8_t>& src,
    int src_w, int src_h,
    int num_strips) {

    const int dst_w = src_w / 2;
    const int dst_h = src_h / 2;  // integer division; last odd row is discarded
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * dst_h);

    // Divide output rows into strips; ceiling division ensures all rows are covered.
    const int rows_per_strip = (dst_h + num_strips - 1) / num_strips;
    std::vector<std::future<void>> futures; // one future per strip
    futures.reserve(num_strips);

    const uint8_t* src_ptr = src.data();
    uint8_t*       dst_ptr = dst.data();

    for (int s = 0; s < num_strips; ++s) {
        int row_start = s * rows_per_strip;
        int row_end   = std::min(row_start + rows_per_strip, dst_h);
        if (row_start >= dst_h) break;

        futures.push_back(std::async(std::launch::async,
            [src_ptr, dst_ptr, src_w, dst_w, dst_h, row_start, row_end]() {
                downsample_rows(src_ptr, dst_ptr,
                                src_w, dst_w, dst_h,
                                row_start, row_end);
            }));
    }

    for (auto& f : futures) f.get();
    return dst;
}

// ---------------------------------------------------------------------------
// Worker loop
// ---------------------------------------------------------------------------

// Each worker loops until the queue is closed, processing one pair per iteration.
void ProcessingStage::worker_run() {
    MatchedPair pair;
    while (input_queue_.pop(pair)) {
        Profiler& prof = Profiler::instance();
        const size_t  queue_depth = input_queue_.size();
        const int64_t proc_start  = prof.enabled() ? Profiler::now_us() : 0;
        if (prof.enabled())
            pair.process_start_us = proc_start;

        const int src_w = pair.left.width;
        const int src_h = pair.left.height;
        const int out_w = src_w / 2; // output dimensions after 2× downsampling
        const int out_h = src_h / 2;

        // Process left and right images in parallel, each split into strip_count_ strips
        auto left_future = std::async(std::launch::async, [&]() {
            return parallel_downsample(pair.left.data, src_w, src_h, strip_count_);
        });
        auto right_future = std::async(std::launch::async, [&]() {
            return parallel_downsample(pair.right.data, src_w, src_h, strip_count_);
        });

        pair.left.data  = left_future.get();
        pair.right.data = right_future.get();

        pair.left.width   = out_w;  pair.left.height  = out_h;
        pair.right.width  = out_w;  pair.right.height = out_h;

        std::cout << "[ProcessingStage] Downsampled pair #" << pair.sequence_id
                  << "  " << src_w << "x" << src_h
                  << " -> " << out_w << "x" << out_h << "\n";

        if (prof.enabled())
            prof.record_processing(queue_depth, Profiler::now_us() - proc_start);

        on_output_(std::move(pair));
    }
}

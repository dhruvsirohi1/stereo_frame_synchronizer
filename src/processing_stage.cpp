#include "processing_stage.hpp"
#include "profiler.hpp"

ProcessingStage::ProcessingStage(OutputCallback on_output)
    : on_output_(std::move(on_output)) {}

void ProcessingStage::start() {
    worker_ = std::thread(&ProcessingStage::worker_run, this);
}

void ProcessingStage::close() { queue_.close(); }

void ProcessingStage::join() {
    if (worker_.joinable()) worker_.join();
}

void ProcessingStage::push(MatchedPair pair) {
    pair.process_start_us = Profiler::now_us();
    queue_.push(std::move(pair));
}

// ---------------------------------------------------------------------------
// Downsampling — 2×2 block average, output is width/2 x height/2
// ---------------------------------------------------------------------------

void ProcessingStage::downsample(const uint8_t* src, uint8_t* dst,
                                 int src_w, int dst_w, int dst_h) {
    for (int y = 0; y < dst_h; ++y) {
        const uint8_t* row0 = src + (2 * y)     * src_w;
        const uint8_t* row1 = src + (2 * y + 1) * src_w;
        uint8_t*       out  = dst + y * dst_w;
        for (int x = 0; x < dst_w; ++x) {
            out[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(row0[2*x    ]) +
                 static_cast<uint32_t>(row0[2*x + 1]) +
                 static_cast<uint32_t>(row1[2*x    ]) +
                 static_cast<uint32_t>(row1[2*x + 1])) >> 2);
        }
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

void ProcessingStage::worker_run() {
    MatchedPair pair;
    while (queue_.pop(pair)) {
        const int left_dst_w  = pair.left.width  / 2;
        const int left_dst_h  = pair.left.height / 2;
        const int right_dst_w = pair.right.width  / 2;
        const int right_dst_h = pair.right.height / 2;

        std::vector<uint8_t> left_out (left_dst_w  * left_dst_h);
        std::vector<uint8_t> right_out(right_dst_w * right_dst_h);

        downsample(pair.left.data.data(),  left_out.data(),
                   pair.left.width,  left_dst_w,  left_dst_h);
        downsample(pair.right.data.data(), right_out.data(),
                   pair.right.width, right_dst_w, right_dst_h);

        pair.left.data   = std::move(left_out);
        pair.left.width  = left_dst_w;
        pair.left.height = left_dst_h;
        pair.right.data   = std::move(right_out);
        pair.right.width  = right_dst_w;
        pair.right.height = right_dst_h;

        Profiler::instance().record_processing(
            pair.sequence_id, Profiler::now_us() - pair.process_start_us);

        on_output_(std::move(pair));
    }
}

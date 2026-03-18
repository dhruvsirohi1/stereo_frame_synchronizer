#include "aggregator.hpp"
#include "profiler.hpp"

#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Construction / lifecycle
// ---------------------------------------------------------------------------

// Create output directory if it does not already exist.
Aggregator::Aggregator(const std::string& output_dir)
    : output_dir_(output_dir) {
    fs::create_directories(output_dir_);
}

// Spawn the worker thread.
void Aggregator::start() {
    thread_ = std::thread(&Aggregator::run, this);
}

// Wait for the worker thread to finish writing all pairs.
void Aggregator::join() {
    if (thread_.joinable()) thread_.join();
}

// Enqueue a processed pair; callable from any thread.
void Aggregator::push(MatchedPair pair) {
    input_queue_.push(std::move(pair));
}

// Signal end-of-stream; the worker will flush the pending buffer and exit.
void Aggregator::close() {
    input_queue_.close();
}

// ---------------------------------------------------------------------------
// Output filename helper
// ---------------------------------------------------------------------------

// matched-{ts_left}+{ts_right}_camera-{side}_width-{w}_height-{h}.png
std::string Aggregator::make_output_filename(int64_t ts_left, int64_t ts_right,
                                             CameraSide side,
                                             int width, int height) {
    const std::string side_str = (side == CameraSide::LEFT) ? "left" : "right";
    std::ostringstream ss;
    ss << "matched-" << ts_left << "+" << ts_right
       << "_camera-" << side_str
       << "_width-"  << width
       << "_height-" << height
       << ".png";
    return ss.str();
}

// ---------------------------------------------------------------------------
// Write a matched pair to disk
// ---------------------------------------------------------------------------

// Write the left and right downsampled images of `pair` to output_dir_.
void Aggregator::write_pair(const MatchedPair& pair) {
    // Monotonicity guard: output must be in strict chronological order.
    const int64_t ts = pair.timestamp();
    if (ts <= last_written_ts_) {
        std::cerr << "[Aggregator] MONOTONICITY VIOLATION: pair #" << pair.sequence_id
                  << " timestamp=" << ts
                  << " is not greater than last written timestamp=" << last_written_ts_ << "\n";
        throw std::runtime_error("[Aggregator] output is not in strict chronological order");
    }
    last_written_ts_ = ts;

    // Inner lambda writes one frame; captures pair timestamps for filename construction.
    auto write_image = [&](const Frame& frame) {
        std::string fname = make_output_filename(
            pair.left.timestamp_ms, pair.right.timestamp_ms,
            frame.side, frame.width, frame.height);

        fs::path out_path = fs::path(output_dir_) / fname;

        // Wrap the pixel buffer in a cv::Mat without copying (CV_8UC1 = 8-bit grayscale).
        cv::Mat img(frame.height, frame.width, CV_8UC1,
                    const_cast<uint8_t*>(frame.data.data()));

        if (!cv::imwrite(out_path.string(), img)) {
            throw std::runtime_error("Failed to write: " + out_path.string());
        }
        std::cout << "[Aggregator] Wrote " << fname << "\n";
    };

    write_image(pair.left);
    write_image(pair.right);
    ++written_count_;

    Profiler& prof = Profiler::instance();
    if (prof.enabled()) {
        const int64_t oldest_arrive = std::min(pair.left.arrive_us, pair.right.arrive_us);
        prof.record_e2e(oldest_arrive, Profiler::now_us());
    }
}

// ---------------------------------------------------------------------------
// Worker thread — reorders out-of-sequence completions by sequence_id
// ---------------------------------------------------------------------------

// Worker thread: reorder by sequence_id and write to disk in chronological order.
void Aggregator::run() {
    MatchedPair pair;
    while (input_queue_.pop(pair)) {
        // Hold pairs that arrive out of order until their predecessors are written.
        pending_[pair.sequence_id] = std::move(pair);

        // Flush every consecutive pair starting from next_expected_ that is now available.
        while (pending_.count(next_expected_)) {
            write_pair(pending_.at(next_expected_));
            pending_.erase(next_expected_);
            ++next_expected_;
        }
    }

    // Drain any remaining buffered pairs (handles pipeline shutdown)
    for (const auto& [seq, p] : pending_) {
        write_pair(p);
    }
    pending_.clear();

    std::cout << "[Aggregator] Done — wrote " << written_count_ << " stereo pairs\n";
}

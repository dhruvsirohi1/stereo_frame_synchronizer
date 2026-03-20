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

Aggregator::Aggregator(const std::string& output_dir)
    : output_dir_(output_dir) {
    fs::create_directories(output_dir_);
}

void Aggregator::start() {
    thread_ = std::thread(&Aggregator::run, this);
}

void Aggregator::join() {
    if (thread_.joinable()) thread_.join();
}

void Aggregator::push(MatchedPair pair) {
    input_queue_.push(std::move(pair));
}

void Aggregator::close() {
    input_queue_.close();
}

// ---------------------------------------------------------------------------
// Output filename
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
// Write one matched pair to disk
// ---------------------------------------------------------------------------

void Aggregator::write_pair(const MatchedPair& pair) {
    // Monotonicity guard: output timestamps must be strictly increasing.
    const int64_t ts = pair.timestamp();
    if (ts <= last_written_ts_) {
        std::cerr << "[Aggregator] MONOTONICITY VIOLATION: ts=" << ts
                  << " not greater than last=" << last_written_ts_ << "\n";
        throw std::runtime_error("Aggregator: output not in strict chronological order");
    }
    last_written_ts_ = ts;

    auto write_image = [&](const Frame& frame) {
        const std::string fname = make_output_filename(
            pair.left.timestamp_ms, pair.right.timestamp_ms,
            frame.side, frame.width, frame.height);
        const fs::path out_path = fs::path(output_dir_) / fname;

        // Wrap pixel buffer in cv::Mat without copying (CV_8UC1 = 8-bit grayscale).
        cv::Mat img(frame.height, frame.width, CV_8UC1,
                    const_cast<uint8_t*>(frame.data.data()));

        if (!cv::imwrite(out_path.string(), img))
            throw std::runtime_error("Failed to write: " + out_path.string());

        std::cout << "[Aggregator] Wrote " << fname << "\n";
    };

    write_image(pair.left);
    write_image(pair.right);
    ++written_count_;

    const int64_t oldest_arrive = std::min(pair.left.arrive_us, pair.right.arrive_us);
    Profiler::instance().record_e2e(pair.sequence_id, oldest_arrive, Profiler::now_us());
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

// Pairs arrive potentially out of order (parallel processing). Hold them in a
// map keyed by sequence_id (0, 1, 2, ...) and flush any consecutive run that
// starts at next_expected_.
void Aggregator::run() {
    MatchedPair pair;
    while (input_queue_.pop(pair)) {
        pending_[pair.sequence_id] = std::move(pair);

        while (pending_.count(next_expected_)) {
            write_pair(pending_.at(next_expected_));
            pending_.erase(next_expected_);
            ++next_expected_;
        }
    }

    // Drain anything left after queue closes (handles clean shutdown).
    for (const auto& [seq, p] : pending_)
        write_pair(p);
    pending_.clear();

    std::cout << "[Aggregator] Done — wrote " << written_count_ << " stereo pairs\n";
}

#include "frame_synchronizer.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

// Verbose per-match/eviction logging enabled only when STEREO_VERBOSE=1.
static bool verbose_logging() {
    static bool v = (std::getenv("STEREO_VERBOSE") != nullptr &&
                     std::string(std::getenv("STEREO_VERBOSE")) == "1");
    return v;
}

// ---------------------------------------------------------------------------
// Construction / lifecycle
// ---------------------------------------------------------------------------

FrameSynchronizer::FrameSynchronizer(PairCallback on_pair)
    : on_pair_(std::move(on_pair)) {}

// Spawn the internal worker thread.
void FrameSynchronizer::start() {
    thread_ = std::thread(&FrameSynchronizer::run, this);
}

// Wait for the worker thread to finish.
void FrameSynchronizer::join() {
    if (thread_.joinable()) thread_.join();
}

// Called from CameraSource threads; thread-safe via ThreadSafeQueue.
void FrameSynchronizer::push_frame(Frame frame) {
    input_queue_.push(std::move(frame));
}

void FrameSynchronizer::signal_done(CameraSide /*side*/) {
    // fetch_add returns the old value; the second caller (old value == 1) closes the queue.
    // Using a single atomic avoids the TOCTOU race of checking two separate atomics.
    if (done_count_.fetch_add(1) == 1) {
        input_queue_.close();
    }
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

// Worker thread: route each incoming frame to the correct buffer, then attempt matching.
void FrameSynchronizer::run() {
    Frame frame;
    while (input_queue_.pop(frame)) {
        Profiler& prof = Profiler::instance();
        if (prof.enabled()) {
            frame.arrive_us = Profiler::now_us();
            prof.record_sync_frame(input_queue_.size());
        }
        {
            std::lock_guard<std::mutex> lock(buffer_mutex_);
            if (frame.side == CameraSide::LEFT)
                left_buf_.push_back(std::move(frame));
            else
                right_buf_.push_back(std::move(frame));
        }
        try_match_and_evict();
    }

    // Final pass after all sources are done
    try_match_and_evict();

    std::cout << "[FrameSynchronizer] Done — matched: " << matched_count_
              << "  discarded: " << discarded_count_ << "\n";
}

// ---------------------------------------------------------------------------
// Matching + eviction logic
// ---------------------------------------------------------------------------

// Scan both buffers for pairs, emit them, then remove stale unmatched frames.
void FrameSynchronizer::try_match_and_evict() {
    std::lock_guard<std::mutex> lock(buffer_mutex_);

    // Repeat until no new matches can be found in a single pass
    bool found_match = true;
    while (found_match) {
        found_match = false;

        for (auto lit = left_buf_.begin(); lit != left_buf_.end(); ) {
            // Find the closest right frame within tolerance; prefer smallest diff
            int64_t   best_diff = MATCH_TOLERANCE_MS + 1; // sentinel: "no valid match yet"
            auto      best_rit  = right_buf_.end();        // iterator to the best candidate

            for (auto rit = right_buf_.begin(); rit != right_buf_.end(); ++rit) {
                int64_t diff = std::abs(lit->timestamp_ms - rit->timestamp_ms);
                if (diff <= MATCH_TOLERANCE_MS && diff < best_diff) {
                    best_diff = diff;
                    best_rit  = rit;
                }
            }

            if (best_rit != right_buf_.end()) {
                MatchedPair pair;
                pair.left        = std::move(*lit);
                pair.right       = std::move(*best_rit);
                pair.sequence_id = sequence_counter_++;

                if (verbose_logging()) {
                    std::cout << "[FrameSynchronizer] Match #" << pair.sequence_id
                              << "  left=" << pair.left.timestamp_ms
                              << "  right=" << pair.right.timestamp_ms
                              << "  diff=" << best_diff << " ms\n";
                }

                Profiler& prof = Profiler::instance();
                if (prof.enabled()) {
                    const int64_t now = Profiler::now_us();
                    const int64_t oldest_arrive = std::min(pair.left.arrive_us,
                                                           pair.right.arrive_us);
                    prof.record_match(oldest_arrive, now,
                                      left_buf_.size(), right_buf_.size());
                }

                on_pair_(std::move(pair));
                ++matched_count_;

                lit = left_buf_.erase(lit);
                right_buf_.erase(best_rit);
                found_match = true;
            } else {
                ++lit;
            }
        }
    }

    // Evict frames that are too old to ever find a match.
    // A frame is stale if it lags the newest frame in the opposing buffer
    // by more than STALE_THRESHOLD_MS.
    // Lambda: remove from `buf` any frame older than STALE_THRESHOLD_MS relative
    // to the newest frame currently sitting in the opposing buffer `other`.
    auto evict_stale = [&](std::deque<Frame>& buf, const std::deque<Frame>& other) {
        if (buf.empty() || other.empty()) return;

        // Newest timestamp on the opposing side acts as the staleness reference point.
        int64_t max_other_ts = 0;
        for (const auto& f : other)
            max_other_ts = std::max(max_other_ts, f.timestamp_ms);

        auto new_end = std::remove_if(buf.begin(), buf.end(),
            [&](const Frame& f) {
                bool stale = (max_other_ts - f.timestamp_ms) > STALE_THRESHOLD_MS;
                if (stale) {
                    if (verbose_logging()) {
                        std::cerr << "[FrameSynchronizer] Discarding stale frame  ts="
                                  << f.timestamp_ms << "  side="
                                  << (f.side == CameraSide::LEFT ? "left" : "right") << "\n";
                    }
                    ++discarded_count_;
                }
                return stale;
            });
        buf.erase(new_end, buf.end());
    };

    evict_stale(left_buf_,  right_buf_);
    evict_stale(right_buf_, left_buf_);
}

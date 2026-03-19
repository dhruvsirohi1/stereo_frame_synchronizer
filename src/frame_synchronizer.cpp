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
            // insert() maintains sorted order and returns true if the buffer was full
            // and the oldest frame had to be evicted to make room.
            bool forced;
            if (frame.side == CameraSide::LEFT)
                forced = left_buf_.insert(std::move(frame));
            else
                forced = right_buf_.insert(std::move(frame));
            if (forced) ++discarded_count_;
        }
        try_match_and_evict(/*final_pass=*/false);  // match in real-time; no eviction
    }

    // Final pass: evict unmatchable frames and drain remaining pairs.
    try_match_and_evict(/*final_pass=*/true);

    std::cout << "[FrameSynchronizer] Done — matched: " << matched_count_
              << "  discarded: " << discarded_count_ << "\n";
}

// ---------------------------------------------------------------------------
// Matching + eviction logic
// ---------------------------------------------------------------------------

// Attempt to match and (optionally) evict using SortedRingBuffer operations.
//
// `final_pass=false` (called after each incoming frame):
//   Match only — no eviction.  We cannot safely evict without knowing which
//   frames are still in transit through the packet transport layer.
//
// `final_pass=true` (called once after both sources have finished):
//   Evict frames that are provably unmatchable, then match the rest.
//   A left frame is unmatchable when the right buffer's oldest frame (the
//   minimum right timestamp) already exceeds left.oldest + MATCH_TOLERANCE_MS,
//   meaning no current or future right frame can form a valid pair with it.
//
// Chronological ordering guarantee:
//   sequence_id is set to pair.left.timestamp_ms (not a counter), so the
//   Aggregator's std::map<uint64_t,MatchedPair> naturally sorts pairs by
//   timestamp and the drain-at-close loop writes them in chronological order.
void FrameSynchronizer::try_match_and_evict(bool final_pass) {
    std::lock_guard<std::mutex> lock(buffer_mutex_);

    for (;;) {
        if (left_buf_.empty() || right_buf_.empty()) break;

        // --- Evict unmatchable frames (final pass only) -------------------------
        if (final_pass) {
            bool evicted = false;
            if (right_buf_.oldest_ts() > left_buf_.oldest_ts() + MATCH_TOLERANCE_MS) {
                if (verbose_logging())
                    std::cerr << "[FrameSynchronizer] Evict unmatchable left ts="
                              << left_buf_.oldest_ts() << "\n";
                left_buf_.pop_oldest();
                ++discarded_count_;
                evicted = true;
            } else if (left_buf_.oldest_ts() > right_buf_.oldest_ts() + MATCH_TOLERANCE_MS) {
                if (verbose_logging())
                    std::cerr << "[FrameSynchronizer] Evict unmatchable right ts="
                              << right_buf_.oldest_ts() << "\n";
                right_buf_.pop_oldest();
                ++discarded_count_;
                evicted = true;
            }
            if (evicted) continue;
        }

        if (left_buf_.empty() || right_buf_.empty()) break;

        // --- Match --------------------------------------------------------------
        // Attempt to pair the oldest left frame.  The sorted right buffer allows
        // find_and_remove_nearest to exit early: once it sees a right frame with
        // ts > left_ts + MATCH_TOLERANCE_MS it knows no closer candidate exists.
        const int64_t left_ts   = left_buf_.oldest_ts();
        auto          right_opt = right_buf_.find_and_remove_nearest(left_ts, MATCH_TOLERANCE_MS);

        if (!right_opt) break;  // No right frame within tolerance; wait for more data.

        auto left_opt = left_buf_.pop_oldest(); // guaranteed non-null: buffer was non-empty

        MatchedPair pair;
        pair.left        = std::move(*left_opt);
        pair.right       = std::move(*right_opt);
        // Use the left frame's timestamp as sequence_id so the Aggregator's
        // map<uint64_t,MatchedPair> sorts pairs by timestamp, not match order.
        // This guarantees chronological output even when packets arrive out of order.
        pair.sequence_id = static_cast<uint64_t>(pair.left.timestamp_ms);

        if (verbose_logging()) {
            const int64_t diff = pair.right.timestamp_ms - pair.left.timestamp_ms;
            std::cout << "[FrameSynchronizer] Match #" << pair.sequence_id
                      << "  left="  << pair.left.timestamp_ms
                      << "  right=" << pair.right.timestamp_ms
                      << "  diff="  << diff << " ms\n";
        }

        Profiler& prof = Profiler::instance();
        if (prof.enabled()) {
            const int64_t now           = Profiler::now_us();
            const int64_t oldest_arrive = std::min(pair.left.arrive_us,
                                                   pair.right.arrive_us);
            prof.record_match(oldest_arrive, now, left_buf_.size(), right_buf_.size());
        }

        on_pair_(std::move(pair));
        ++matched_count_;
        // A successful match may expose the next left frame for matching, so loop.
    }
}

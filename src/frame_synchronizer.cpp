#include "frame_synchronizer.hpp"
#include "profiler.hpp"

#include <iostream>

FrameSynchronizer::FrameSynchronizer(PairCallback on_pair)
    : on_pair_(std::move(on_pair)) {}

void FrameSynchronizer::start() {
    thread_ = std::thread(&FrameSynchronizer::run, this);
}

void FrameSynchronizer::join() {
    if (thread_.joinable()) thread_.join();
}

void FrameSynchronizer::push_frame(Frame frame) {
    input_queue_.push(std::move(frame));
}

void FrameSynchronizer::signal_done(CameraSide /*side*/) {
    if (done_count_.fetch_add(1) == 1)
        input_queue_.close();
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

void FrameSynchronizer::run() {
    using clock = std::chrono::steady_clock;
    Frame frame;

    for (;;) {
        const auto deadline = clock::now() + std::chrono::milliseconds(BATCH_WINDOW_MS);

        // --- Accumulate phase: drain the queue until the batch window expires ---
        for (;;) {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - clock::now());
            if (remaining.count() <= 0) break;
            if (!input_queue_.try_pop(frame, remaining)) break;

            frame.arrive_us = Profiler::now_us();
            Profiler::instance().record_sync_frame(input_queue_.size());

            {
                std::lock_guard<std::mutex> lock(buffer_mutex_);

                auto& own_buf      = (frame.side == CameraSide::LEFT) ? left_buf_  : right_buf_;
                auto& opposing_buf = (frame.side == CameraSide::LEFT) ? right_buf_ : left_buf_;

                if (!opposing_buf.empty() &&
                    frame.timestamp_ms < opposing_buf.newest_ts() - STALE_THRESHOLD_MS) {
                    std::cout << "[FrameSynchronizer] Discard stale "
                              << (frame.side == CameraSide::LEFT ? "left" : "right")
                              << " ts=" << frame.timestamp_ms
                              << " (opposing newest=" << opposing_buf.newest_ts() << ")\n";
                    ++discarded_count_;
                    continue;
                }

                own_buf.insert(std::move(frame));
            }
        }

        // --- Match phase: process everything accumulated in both buffers ---
        try_match_and_evict(/*final_pass=*/false);

        // Exit once both cameras are done and all queued frames are consumed.
        if (input_queue_.is_closed() && input_queue_.size() == 0) break;
    }

    // Both cameras are done: evict any provably unmatchable frames.
    try_match_and_evict(/*final_pass=*/true);

    std::cout << "[FrameSynchronizer] Done — matched: " << matched_count_
              << "  discarded: " << discarded_count_ << "\n";
}

// ---------------------------------------------------------------------------
// Matching + eviction
// ---------------------------------------------------------------------------

void FrameSynchronizer::try_match_and_evict(bool final_pass) {
    std::lock_guard<std::mutex> lock(buffer_mutex_);

    for (;;) {
        if (left_buf_.empty() || right_buf_.empty()) break;

        // Final pass only: evict frames that are provably unmatchable.
        // A left frame is unmatchable when the smallest right timestamp already
        // exceeds left.oldest + tolerance — no present or future right frame
        // can form a valid pair with it (and vice versa for right).
        if (final_pass) {
            bool evicted = false;
            if (right_buf_.oldest_ts() > left_buf_.oldest_ts() + MATCH_TOLERANCE_MS) {
                std::cout << "[FrameSynchronizer] Evict unmatchable left ts="
                          << left_buf_.oldest_ts() << "\n";
                left_buf_.pop_oldest();
                ++discarded_count_;
                evicted = true;
            } else if (left_buf_.oldest_ts() > right_buf_.oldest_ts() + MATCH_TOLERANCE_MS) {
                std::cout << "[FrameSynchronizer] Evict unmatchable right ts="
                          << right_buf_.oldest_ts() << "\n";
                right_buf_.pop_oldest();
                ++discarded_count_;
                evicted = true;
            }
            if (evicted) continue;
        }

        if (left_buf_.empty() || right_buf_.empty()) break;

        // Try to pair the oldest left frame with the closest right frame within tolerance.
        // find_and_remove_nearest walks the sorted chain and exits early once
        // right.ts > left.ts + tolerance, so no unnecessary work is done.
        const int64_t left_ts   = left_buf_.oldest_ts();
        auto          right_opt = right_buf_.find_and_remove_nearest(left_ts, MATCH_TOLERANCE_MS);

        if (!right_opt) break;  // no right frame within tolerance; wait for more data

        auto left_opt = left_buf_.pop_oldest();  // non-null: buffer was non-empty above

        // Dimension check: left and right must have the same resolution.
        // Mismatched pairs cannot be meaningfully processed; discard both.
        if (left_opt->width  != right_opt->width ||
            left_opt->height != right_opt->height) {
            std::cout << "[FrameSynchronizer] Discard dimension mismatch:"
                      << " left=" << left_opt->width << "x" << left_opt->height
                      << " (ts=" << left_opt->timestamp_ms << ")"
                      << " right=" << right_opt->width << "x" << right_opt->height
                      << " (ts=" << right_opt->timestamp_ms << ")\n";
            discarded_count_ += 2;
            continue;
        }

        MatchedPair pair;
        pair.left        = std::move(*left_opt);
        pair.right       = std::move(*right_opt);
        pair.sequence_id = next_seq_id_++;  // monotonic; Aggregator uses this to reorder

        std::cout << "[FrameSynchronizer] Match #" << pair.sequence_id
                  << "  left="  << pair.left.timestamp_ms
                  << "  right=" << pair.right.timestamp_ms
                  << "  diff="  << (pair.right.timestamp_ms - pair.left.timestamp_ms) << " ms\n";

        {
            const int64_t oldest_arrive = std::min(pair.left.arrive_us, pair.right.arrive_us);
            Profiler::instance().record_match(pair.sequence_id, oldest_arrive,
                                             Profiler::now_us(),
                                             left_buf_.size(), right_buf_.size());
        }
        on_pair_(std::move(pair));
        ++matched_count_;
        // A successful match may expose the next oldest left frame, so loop.
    }
}

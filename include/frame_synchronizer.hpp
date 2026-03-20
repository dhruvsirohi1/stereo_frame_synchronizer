#pragma once

#include "frame.hpp"
#include "sorted_ring_buffer.hpp"
#include "thread_safe_queue.hpp"

#include <atomic>
#include <functional>
#include <mutex>
#include <thread>

// FrameSynchronizer matches left/right frame pairs whose timestamps differ by
// at most MATCH_TOLERANCE_MS milliseconds. Frames that cannot be matched within
// STALE_THRESHOLD_MS of the newest opposing frame are discarded.
//
// Buffers are SortedRingBuffer<Frame, BUFFER_CAPACITY>: fixed-capacity,
// sorted by timestamp_ms, giving O(1) eviction from the head and an early-exit
// O(n) match search — versus the previous O(n*m) double-deque scan.
//
// Thread-safety: push_frame() may be called from any thread.
// The synchronizer runs its own internal worker thread.
class FrameSynchronizer {
public:
    using PairCallback = std::function<void(MatchedPair)>;

    // Maximum allowed timestamp difference (15 ms) between a left and right frame to form a pair.
    static constexpr int64_t MATCH_TOLERANCE_MS = 15;

    // A frame is evicted if it lags the newest frame in the opposing buffer by n ms.
    static constexpr int64_t STALE_THRESHOLD_MS = 850;

    // Frames are accumulated for this many ms before a matching pass is run on the full buffer.
    static constexpr int64_t BATCH_WINDOW_MS = 50;

    // `on_pair` : callback invoked (on the synchronizer's thread) for each matched pair.
    explicit FrameSynchronizer(PairCallback on_pair);

    // Called by CameraSource threads to deliver new frames into the synchronizer.
    void push_frame(Frame frame);

    // Called when a camera source has finished streaming.
    // Once both sides have signalled, the internal queue is closed and the thread exits.
    void signal_done(CameraSide side);

    // Spawn the internal worker thread; returns immediately.
    void start();

    // Block until the worker thread exits.
    void join();

private:
    // Worker thread: routes incoming frames into per-side buffers, then attempts matching.
    void run();

    // Match frames from both buffers.  When final_pass=true, also evict
    // provably unmatchable frames (safe only when all frames have arrived).
    void try_match_and_evict(bool final_pass);

    ThreadSafeQueue<Frame> input_queue_;   // receives frames from both CameraSources
    PairCallback           on_pair_;       // downstream pair consumer

    // Per-side frame buffers; both guarded by buffer_mutex_.
    // Capacity covers STALE_THRESHOLD_MS / min-frame-interval with generous headroom.
    static constexpr size_t BUFFER_CAPACITY = 128;
    SortedRingBuffer<Frame, BUFFER_CAPACITY> left_buf_;
    SortedRingBuffer<Frame, BUFFER_CAPACITY> right_buf_;
    std::mutex                               buffer_mutex_;

    std::thread           thread_;             // the synchronizer's worker thread
    std::atomic<int>      done_count_{0};      // incremented by each CameraSource on completion; closes queue at 2
    std::atomic<uint64_t> next_seq_id_{0};     // monotonic counter assigned to each emitted MatchedPair

    // Diagnostic counters
    std::atomic<int> matched_count_{0};    // total pairs successfully matched
    std::atomic<int> discarded_count_{0};  // total frames evicted as stale
};

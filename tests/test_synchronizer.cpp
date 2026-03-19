#include "frame.hpp"
#include "frame_synchronizer.hpp"

#include <gtest/gtest.h>

#include <mutex>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static Frame make_frame(CameraSide side, int64_t ts_ms,
                        int width = 4, int height = 4) {
    Frame f;
    f.side         = side;
    f.timestamp_ms = ts_ms;
    f.width        = width;
    f.height       = height;
    f.data.resize(static_cast<size_t>(width * height), 128);
    return f;
}

// Run a synchronizer to completion and return all emitted pairs.
// Frames are pushed from the calling thread; signal_done closes both sides.
static std::vector<MatchedPair> run_sync(
    std::vector<Frame> frames,
    // optional extra signal after pushing (both sides always closed at end)
    bool /*unused*/ = false)
{
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    for (auto& f : frames)
        sync.push_frame(std::move(f));

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    return results;
}

// ---------------------------------------------------------------------------
// Original tests (preserved)
// ---------------------------------------------------------------------------

TEST(FrameSynchronizer, ExactTimestampMatch) {
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  1000),
        make_frame(CameraSide::RIGHT, 1000),
        make_frame(CameraSide::LEFT,  1033),
        make_frame(CameraSide::RIGHT, 1033),
    });

    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].left.timestamp_ms,  1000);
    EXPECT_EQ(results[0].right.timestamp_ms, 1000);
}

TEST(FrameSynchronizer, WithinToleranceMatch) {
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  2000),
        make_frame(CameraSide::RIGHT, 2014),  // diff = 14 ms — within 15 ms
    });

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].left.timestamp_ms,  2000);
    EXPECT_EQ(results[0].right.timestamp_ms, 2014);
}

TEST(FrameSynchronizer, BeyondToleranceNoMatch) {
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  3000),
        make_frame(CameraSide::RIGHT, 3016),  // diff = 16 ms — beyond 15 ms
    });

    EXPECT_EQ(results.size(), 0u);
}

TEST(FrameSynchronizer, BestMatchChosen) {
    // Left at 4000; two right candidates at 4010 (diff=10) and 4014 (diff=14).
    // The closest, 4010, should be chosen.
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  4000),
        make_frame(CameraSide::RIGHT, 4010),
        make_frame(CameraSide::RIGHT, 4014),
    });

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].right.timestamp_ms, 4010);
}

TEST(FrameSynchronizer, SequenceIdMonotonic) {
    std::vector<Frame> frames;
    for (int i = 0; i < 5; ++i) {
        frames.push_back(make_frame(CameraSide::LEFT,  5000 + i * 30));
        frames.push_back(make_frame(CameraSide::RIGHT, 5000 + i * 30 + 5));
    }
    auto results = run_sync(std::move(frames));

    ASSERT_EQ(results.size(), 5u);
    for (size_t i = 1; i < results.size(); ++i)
        EXPECT_GT(results[i].sequence_id, results[i - 1].sequence_id);
}

// ---------------------------------------------------------------------------
// New tests
// ---------------------------------------------------------------------------

// sequence_id must be a monotonic counter (0, 1, 2, …), not the timestamp.
TEST(FrameSynchronizer, SequenceIdsAreCounterNotTimestamp) {
    // Use a large, realistic UTC timestamp so we can confirm sequence_id != ts.
    const int64_t base_ts = 1755048523000LL;
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  base_ts),
        make_frame(CameraSide::RIGHT, base_ts),
        make_frame(CameraSide::LEFT,  base_ts + 30),
        make_frame(CameraSide::RIGHT, base_ts + 30),
    });

    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].sequence_id, 0u);
    EXPECT_EQ(results[1].sequence_id, 1u);
    // Confirm they are definitely not the timestamp values.
    EXPECT_NE(results[0].sequence_id,
              static_cast<uint64_t>(results[0].left.timestamp_ms));
}

// 10 pairs fed in order — all 10 matched, sequence_ids run 0–9.
TEST(FrameSynchronizer, MultipleMatchesInSequence) {
    std::vector<Frame> frames;
    for (int i = 0; i < 10; ++i) {
        frames.push_back(make_frame(CameraSide::LEFT,  6000 + i * 30));
        frames.push_back(make_frame(CameraSide::RIGHT, 6000 + i * 30 + 5));
    }
    auto results = run_sync(std::move(frames));

    ASSERT_EQ(results.size(), 10u);
    for (size_t i = 0; i < results.size(); ++i)
        EXPECT_EQ(results[i].sequence_id, static_cast<uint64_t>(i));
}

// Right frames arriving out of order should still produce correct matches
// because SortedRingBuffer keeps them sorted by timestamp.
TEST(FrameSynchronizer, OutOfOrderArrivalProducesCorrectPairs) {
    // Left frames arrive in order; right frames arrive out of order (305, 105, 205).
    // The sorted buffer must sort them so matching proceeds oldest-first.
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  100),
        make_frame(CameraSide::LEFT,  200),
        make_frame(CameraSide::LEFT,  300),
        make_frame(CameraSide::RIGHT, 305),  // arrives first but is newest
        make_frame(CameraSide::RIGHT, 105),  // arrives second but is oldest
        make_frame(CameraSide::RIGHT, 205),  // arrives third, middle
    });

    ASSERT_EQ(results.size(), 3u);
    // Pairs must be emitted oldest-left-first.
    EXPECT_EQ(results[0].left.timestamp_ms, 100);
    EXPECT_EQ(results[1].left.timestamp_ms, 200);
    EXPECT_EQ(results[2].left.timestamp_ms, 300);
    // And each right is the closest match.
    EXPECT_EQ(results[0].right.timestamp_ms, 105);
    EXPECT_EQ(results[1].right.timestamp_ms, 205);
    EXPECT_EQ(results[2].right.timestamp_ms, 305);
}

// Frames more than 200 ms older than the opposing buffer's newest are discarded.
TEST(FrameSynchronizer, StalenessDiscard) {
    // Match (1000, 1000) to establish newest timestamps.
    // Then push right at 2000 and left at 500 — left is 1500 ms behind right's
    // newest (2000), well beyond the 200 ms threshold.
    auto results = run_sync({
        make_frame(CameraSide::RIGHT, 1000),
        make_frame(CameraSide::LEFT,  1000),
        make_frame(CameraSide::RIGHT, 2000),
        make_frame(CameraSide::LEFT,   500),  // stale: 500 < 2000 - 200
    });

    // Only the (1000, 1000) pair should be emitted; the stale left is discarded.
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].left.timestamp_ms,  1000);
    EXPECT_EQ(results[0].right.timestamp_ms, 1000);
}

// Frames whose dimensions don't match are discarded even if timestamps match.
TEST(FrameSynchronizer, DimensionMismatchDiscard) {
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  7000, 4, 4),
        make_frame(CameraSide::RIGHT, 7000, 8, 8),  // same timestamp, different size
    });

    EXPECT_EQ(results.size(), 0u);
}

// Unpaired frames left in the buffers after both cameras finish are evicted
// cleanly in the final pass — no crash, no spurious pairs emitted.
TEST(FrameSynchronizer, FinalPassEvictionNoCrash) {
    // diff = 1000 ms >> 15 ms tolerance — no real-time match possible.
    // Final pass must evict both without emitting a pair.
    auto results = run_sync({
        make_frame(CameraSide::LEFT,  8000),
        make_frame(CameraSide::RIGHT, 9000),
    });

    EXPECT_EQ(results.size(), 0u);
}

// Both sides signalling done with empty buffers must not crash.
TEST(FrameSynchronizer, EmptyStreamsNoOutput) {
    auto results = run_sync({});
    EXPECT_EQ(results.size(), 0u);
}

#include "frame.hpp"
#include "frame_synchronizer.hpp"

#include <gtest/gtest.h>
#include <thread>
#include <vector>
#include <mutex>

// Helper to build a minimal Frame
static Frame make_frame(CameraSide side, int64_t ts_ms) {
    Frame f;
    f.side         = side;
    f.timestamp_ms = ts_ms;
    f.width        = 4;
    f.height       = 4;
    f.data.resize(16, 128);
    return f;
}

// ---------------------------------------------------------------------------
// Test: exact-timestamp pairs always match
// ---------------------------------------------------------------------------
TEST(FrameSynchronizer, ExactTimestampMatch) {
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    sync.push_frame(make_frame(CameraSide::LEFT,  1000));
    sync.push_frame(make_frame(CameraSide::RIGHT, 1000));
    sync.push_frame(make_frame(CameraSide::LEFT,  1033));
    sync.push_frame(make_frame(CameraSide::RIGHT, 1033));

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].left.timestamp_ms,  1000);
    EXPECT_EQ(results[0].right.timestamp_ms, 1000);
}

// ---------------------------------------------------------------------------
// Test: frames within tolerance (≤15 ms) are matched
// ---------------------------------------------------------------------------
TEST(FrameSynchronizer, WithinToleranceMatch) {
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    sync.push_frame(make_frame(CameraSide::LEFT,  2000));
    sync.push_frame(make_frame(CameraSide::RIGHT, 2014));  // diff = 14 ms — within tolerance

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].left.timestamp_ms,  2000);
    EXPECT_EQ(results[0].right.timestamp_ms, 2014);
}

// ---------------------------------------------------------------------------
// Test: frames beyond tolerance are NOT matched
// ---------------------------------------------------------------------------
TEST(FrameSynchronizer, BeyondToleranceNoMatch) {
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    sync.push_frame(make_frame(CameraSide::LEFT,  3000));
    sync.push_frame(make_frame(CameraSide::RIGHT, 3016));  // diff = 16 ms — beyond tolerance

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    EXPECT_EQ(results.size(), 0u);
}

// ---------------------------------------------------------------------------
// Test: best (closest) match is chosen when multiple candidates exist
// ---------------------------------------------------------------------------
TEST(FrameSynchronizer, BestMatchChosen) {
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    // Left at 4000; two right candidates at 4010 and 4014 — should match 4010
    sync.push_frame(make_frame(CameraSide::LEFT,  4000));
    sync.push_frame(make_frame(CameraSide::RIGHT, 4010));
    sync.push_frame(make_frame(CameraSide::RIGHT, 4014));

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].right.timestamp_ms, 4010);
}

// ---------------------------------------------------------------------------
// Test: sequence_ids are monotonically increasing (chronological order)
// ---------------------------------------------------------------------------
TEST(FrameSynchronizer, SequenceIdMonotonic) {
    std::vector<MatchedPair> results;
    std::mutex mtx;

    FrameSynchronizer sync([&](MatchedPair p) {
        std::lock_guard<std::mutex> lock(mtx);
        results.push_back(std::move(p));
    });
    sync.start();

    for (int i = 0; i < 5; ++i) {
        sync.push_frame(make_frame(CameraSide::LEFT,  5000 + i * 30));
        sync.push_frame(make_frame(CameraSide::RIGHT, 5000 + i * 30 + 5));
    }

    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    ASSERT_EQ(results.size(), 5u);
    for (size_t i = 1; i < results.size(); ++i) {
        EXPECT_GT(results[i].sequence_id, results[i - 1].sequence_id);
    }
}

#include "frame.hpp"
#include "processing_stage.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <mutex>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static Frame make_frame(CameraSide side, int64_t ts_ms,
                        int width, int height,
                        uint8_t fill = 128)
{
    Frame f;
    f.side         = side;
    f.timestamp_ms = ts_ms;
    f.width        = width;
    f.height       = height;
    f.data.assign(static_cast<size_t>(width * height), fill);
    return f;
}

static MatchedPair make_pair(uint64_t seq_id,
                             int width = 8, int height = 8,
                             uint8_t left_fill  = 128,
                             uint8_t right_fill = 128)
{
    MatchedPair p;
    p.sequence_id           = seq_id;
    p.left  = make_frame(CameraSide::LEFT,  static_cast<int64_t>(seq_id * 30),     width, height, left_fill);
    p.right = make_frame(CameraSide::RIGHT, static_cast<int64_t>(seq_id * 30 + 5), width, height, right_fill);
    return p;
}

// Run a single pair through a fresh ProcessingStage and return the result.
static MatchedPair process_one(MatchedPair pair,
                               int num_workers = 2,
                               int strip_count = 4)
{
    MatchedPair result;
    std::mutex mtx;

    ProcessingStage stage(
        [&](MatchedPair p) {
            std::lock_guard<std::mutex> lock(mtx);
            result = std::move(p);
        },
        num_workers, strip_count);

    stage.start();
    stage.push(std::move(pair));
    stage.close();
    stage.join();

    return result;
}

// ---------------------------------------------------------------------------
// Dimensions
// ---------------------------------------------------------------------------

TEST(ProcessingStage, OutputDimensionsHalved) {
    auto result = process_one(make_pair(0, 8, 8));

    EXPECT_EQ(result.left.width,   4);
    EXPECT_EQ(result.left.height,  4);
    EXPECT_EQ(result.right.width,  4);
    EXPECT_EQ(result.right.height, 4);
    EXPECT_EQ(result.left.data.size(),  static_cast<size_t>(4 * 4));
    EXPECT_EQ(result.right.data.size(), static_cast<size_t>(4 * 4));
}

TEST(ProcessingStage, DifferentDimensionsPerSide) {
    // Left 8x4 → 4x2; right 6x4 → 3x2. Both are halved independently.
    MatchedPair pair;
    pair.sequence_id = 0;
    pair.left  = make_frame(CameraSide::LEFT,  0, 8, 4);
    pair.right = make_frame(CameraSide::RIGHT, 5, 6, 4);

    auto result = process_one(std::move(pair));

    EXPECT_EQ(result.left.width,   4);
    EXPECT_EQ(result.left.height,  2);
    EXPECT_EQ(result.right.width,  3);
    EXPECT_EQ(result.right.height, 2);
}

// ---------------------------------------------------------------------------
// Pixel correctness
// ---------------------------------------------------------------------------

TEST(ProcessingStage, UniformImagePreservesValue) {
    // Averaging 4 identical pixels must produce the same value.
    auto result = process_one(make_pair(0, 8, 8, /*left_fill=*/200, /*right_fill=*/50));

    for (uint8_t px : result.left.data)  EXPECT_EQ(px, 200u);
    for (uint8_t px : result.right.data) EXPECT_EQ(px, 50u);
}

TEST(ProcessingStage, KnownBlockAverage) {
    // 2x2 source → 1x1 output.  Pixels [10, 20, 30, 40]: avg = (10+20+30+40)/4 = 25.
    MatchedPair pair;
    pair.sequence_id = 0;

    Frame f;
    f.side         = CameraSide::LEFT;
    f.timestamp_ms = 0;
    f.width        = 2;
    f.height       = 2;
    f.data         = {10, 20, 30, 40};  // row0=[10,20], row1=[30,40]
    pair.left  = f;
    f.side     = CameraSide::RIGHT;
    pair.right = f;

    auto result = process_one(std::move(pair), 1, 1);

    ASSERT_EQ(result.left.data.size(), 1u);
    EXPECT_EQ(result.left.data[0], 25u);
    ASSERT_EQ(result.right.data.size(), 1u);
    EXPECT_EQ(result.right.data[0], 25u);
}

TEST(ProcessingStage, GradientImageKnownOutput) {
    // 4x4 source → 2x2 output. Pixel formula: value = col*10 + row*40.
    //
    // Source (row-major, row 0 first):
    //   row0: [ 0, 10, 20, 30]
    //   row1: [40, 50, 60, 70]
    //   row2: [80, 90,100,110]
    //   row3: [120,130,140,150]
    //
    // Output:
    //   out(0,0) = ( 0+10+40+ 50)/4 = 100/4 = 25
    //   out(1,0) = (20+30+60+ 70)/4 = 180/4 = 45
    //   out(0,1) = (80+90+120+130)/4 = 420/4 = 105
    //   out(1,1) = (100+110+140+150)/4 = 500/4 = 125
    Frame f;
    f.side = CameraSide::LEFT;
    f.timestamp_ms = 0;
    f.width  = 4;
    f.height = 4;
    f.data   = {  0,  10,  20,  30,
                 40,  50,  60,  70,
                 80,  90, 100, 110,
                120, 130, 140, 150 };

    MatchedPair pair;
    pair.sequence_id = 0;
    pair.left  = f;
    f.side     = CameraSide::RIGHT;
    pair.right = f;

    auto result = process_one(std::move(pair), 2, 2);

    ASSERT_EQ(result.left.data.size(), 4u);
    EXPECT_EQ(result.left.data[0],  25u);   // out(0,0)
    EXPECT_EQ(result.left.data[1],  45u);   // out(1,0)
    EXPECT_EQ(result.left.data[2], 105u);   // out(0,1)
    EXPECT_EQ(result.left.data[3], 125u);   // out(1,1)
}

// ---------------------------------------------------------------------------
// Metadata preservation
// ---------------------------------------------------------------------------

TEST(ProcessingStage, SequenceIdPreserved) {
    auto result = process_one(make_pair(/*seq_id=*/42));
    EXPECT_EQ(result.sequence_id, 42u);
}

TEST(ProcessingStage, BothSidesDownsampled) {
    auto result = process_one(make_pair(0, 8, 8, 100, 200));

    // Left should contain 100s, right should contain 200s.
    for (uint8_t px : result.left.data)  EXPECT_EQ(px, 100u);
    for (uint8_t px : result.right.data) EXPECT_EQ(px, 200u);
}

// ---------------------------------------------------------------------------
// Determinism across configurations
// ---------------------------------------------------------------------------

// Helper: process a given pair and return its left output pixels.
static std::vector<uint8_t> left_output(MatchedPair pair,
                                        int num_workers, int strip_count)
{
    return process_one(std::move(pair), num_workers, strip_count).left.data;
}

TEST(ProcessingStage, StripCountDoesNotChangeResult) {
    const auto ref = left_output(make_pair(0, 16, 16), 2, 1);
    EXPECT_EQ(ref, left_output(make_pair(0, 16, 16), 2, 4));
    EXPECT_EQ(ref, left_output(make_pair(0, 16, 16), 2, 8));
    EXPECT_EQ(ref, left_output(make_pair(0, 16, 16), 2, 16));
}

TEST(ProcessingStage, NumWorkersDoesNotChangeResult) {
    const auto ref = left_output(make_pair(0, 16, 16), 1, 4);
    EXPECT_EQ(ref, left_output(make_pair(0, 16, 16), 4, 4));
    EXPECT_EQ(ref, left_output(make_pair(0, 16, 16), 8, 4));
}

// ---------------------------------------------------------------------------
// Throughput / shutdown
// ---------------------------------------------------------------------------

TEST(ProcessingStage, AllPairsForwardedToOutput) {
    constexpr int N = 10;
    std::atomic<int> count{0};

    ProcessingStage stage(
        [&](MatchedPair) { ++count; }, 4, 4);

    stage.start();
    for (int i = 0; i < N; ++i)
        stage.push(make_pair(static_cast<uint64_t>(i)));
    stage.close();
    stage.join();

    EXPECT_EQ(count.load(), N);
}

TEST(ProcessingStage, CloseAndJoinFlushesAllInFlight) {
    // Push many pairs then immediately close — all must still complete.
    constexpr int N = 20;
    std::atomic<int> count{0};

    ProcessingStage stage([&](MatchedPair) { ++count; }, 4, 4);
    stage.start();
    for (int i = 0; i < N; ++i)
        stage.push(make_pair(static_cast<uint64_t>(i), 64, 64));
    stage.close();
    stage.join();

    EXPECT_EQ(count.load(), N);
}

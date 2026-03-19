#include "aggregator.hpp"
#include "frame.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Fixture — creates and destroys a fresh temp directory per test
// ---------------------------------------------------------------------------

class AggregatorTest : public ::testing::Test {
protected:
    void SetUp() override {
        char tmpl[] = "/tmp/aggregator_test_XXXXXX";
        output_dir_ = mkdtemp(tmpl);
    }

    void TearDown() override {
        fs::remove_all(output_dir_);
    }

    // List all PNG filenames (not full paths) in output_dir_.
    std::vector<std::string> output_files() const {
        std::vector<std::string> names;
        for (const auto& e : fs::directory_iterator(output_dir_))
            if (e.path().extension() == ".png")
                names.push_back(e.path().filename().string());
        std::sort(names.begin(), names.end());
        return names;
    }

    std::string output_dir_;
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static Frame make_frame(CameraSide side, int64_t ts_ms,
                        int width = 4, int height = 4)
{
    Frame f;
    f.side         = side;
    f.timestamp_ms = ts_ms;
    f.width        = width;
    f.height       = height;
    f.data.assign(static_cast<size_t>(width * height), 128u);
    return f;
}

static MatchedPair make_pair(uint64_t seq_id,
                              int64_t left_ts, int64_t right_ts,
                              int width = 4, int height = 4)
{
    MatchedPair p;
    p.sequence_id = seq_id;
    p.left  = make_frame(CameraSide::LEFT,  left_ts,  width, height);
    p.right = make_frame(CameraSide::RIGHT, right_ts, width, height);
    return p;
}

// Push `pairs` to `agg` in the given order, then close and join.
static void run_aggregator(Aggregator& agg, std::vector<MatchedPair> pairs) {
    for (auto& p : pairs)
        agg.push(std::move(p));
    agg.close();
    agg.join();
}

// ---------------------------------------------------------------------------
// File output
// ---------------------------------------------------------------------------

TEST_F(AggregatorTest, BothImagesWrittenPerPair) {
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, { make_pair(0, 1000, 1005) });

    // One pair → exactly two PNG files (left + right).
    EXPECT_EQ(output_files().size(), 2u);
}

TEST_F(AggregatorTest, OutputFilesExistOnDisk) {
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, { make_pair(0, 1000, 1005) });

    const auto files = output_files();
    ASSERT_EQ(files.size(), 2u);
    for (const auto& name : files)
        EXPECT_TRUE(fs::exists(fs::path(output_dir_) / name));
}

TEST_F(AggregatorTest, FilenameFormatCorrect) {
    // matched-{tsL}+{tsR}_camera-{side}_width-{w}_height-{h}.png
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, { make_pair(0, 1000, 1005, 4, 4) });

    const auto files = output_files();
    ASSERT_EQ(files.size(), 2u);

    // Both filenames must start with "matched-1000+1005".
    for (const auto& name : files)
        EXPECT_EQ(name.substr(0, 18), "matched-1000+1005_");

    // One file per side.
    bool has_left  = false;
    bool has_right = false;
    for (const auto& name : files) {
        if (name.find("camera-left")  != std::string::npos) has_left  = true;
        if (name.find("camera-right") != std::string::npos) has_right = true;
    }
    EXPECT_TRUE(has_left);
    EXPECT_TRUE(has_right);

    // Dimensions in filenames must reflect the (already-halved) frame size.
    for (const auto& name : files) {
        EXPECT_NE(name.find("_width-4_height-4"), std::string::npos) << name;
    }
}

// ---------------------------------------------------------------------------
// Ordering
// ---------------------------------------------------------------------------

TEST_F(AggregatorTest, InOrderPairsWrittenImmediately) {
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, {
        make_pair(0, 1000, 1005),
        make_pair(1, 1030, 1035),
        make_pair(2, 1060, 1065),
    });

    // All three pairs written → six files total.
    EXPECT_EQ(output_files().size(), 6u);
}

TEST_F(AggregatorTest, OutOfOrderPairsReordered) {
    // seq_id 1 arrives before seq_id 0.
    // seq_id 0 must be written first (monotonicity guard requires ts=1000 < ts=1030).
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, {
        make_pair(1, 1030, 1035),  // arrives first — must be held
        make_pair(0, 1000, 1005),  // triggers flush of both 0 then 1
    });

    EXPECT_EQ(output_files().size(), 4u);

    // Both pairs written — verify both timestamps appear in filenames.
    const auto files = output_files();
    bool has_1000 = false, has_1030 = false;
    for (const auto& name : files) {
        if (name.find("1000") != std::string::npos) has_1000 = true;
        if (name.find("1030") != std::string::npos) has_1030 = true;
    }
    EXPECT_TRUE(has_1000);
    EXPECT_TRUE(has_1030);
}

TEST_F(AggregatorTest, DrainOnCloseWritesBufferedPairs) {
    // seq_id 0 and seq_id 2 are pushed; seq_id 1 is never pushed.
    // seq_id 0 is written immediately; seq_id 2 is buffered.
    // close() triggers the drain loop which must flush seq_id 2.
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, {
        make_pair(2, 1060, 1065),  // buffered (needs seq 0 and 1 first)
        make_pair(0, 1000, 1005),  // written immediately
    });

    // seq_id 0 (2 files) + seq_id 2 (2 files) = 4 files total.
    EXPECT_EQ(output_files().size(), 4u);
}

// ---------------------------------------------------------------------------
// Multiple pairs
// ---------------------------------------------------------------------------

TEST_F(AggregatorTest, NpairsProducesTwoNFiles) {
    constexpr int N = 5;
    std::vector<MatchedPair> pairs;
    for (int i = 0; i < N; ++i)
        pairs.push_back(make_pair(static_cast<uint64_t>(i),
                                  1000 + i * 30,
                                  1005 + i * 30));

    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, std::move(pairs));

    EXPECT_EQ(output_files().size(), static_cast<size_t>(2 * N));
}

TEST_F(AggregatorTest, EmptyStreamProducesNoFiles) {
    Aggregator agg(output_dir_);
    agg.start();
    run_aggregator(agg, {});

    EXPECT_EQ(output_files().size(), 0u);
}

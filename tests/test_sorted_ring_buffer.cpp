#include "sorted_ring_buffer.hpp"

#include <gtest/gtest.h>

// ---------------------------------------------------------------------------
// Minimal element type — only needs timestamp_ms
// ---------------------------------------------------------------------------

struct Ts {
    int64_t timestamp_ms{0};
    int     value{0};  // payload to verify the right element is returned
};

static Ts make_ts(int64_t ms, int val = 0) {
    return Ts{ms, val};
}

// Shorthand so tests read cleanly
using Buf4  = SortedRingBuffer<Ts, 4>;
using Buf8  = SortedRingBuffer<Ts, 8>;
using Buf1  = SortedRingBuffer<Ts, 1>;

// ---------------------------------------------------------------------------
// Insertion and ordering
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, InsertInOrder) {
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));
    buf.insert(make_ts(300));

    EXPECT_EQ(buf.size(),      3u);
    EXPECT_EQ(buf.oldest_ts(), 100);
    EXPECT_EQ(buf.newest_ts(), 300);
}

TEST(SortedRingBuffer, InsertOutOfOrder) {
    Buf8 buf;
    buf.insert(make_ts(300));
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));

    EXPECT_EQ(buf.size(),      3u);
    EXPECT_EQ(buf.oldest_ts(), 100);
    EXPECT_EQ(buf.newest_ts(), 300);
}

TEST(SortedRingBuffer, InsertDuplicateTimestamps) {
    Buf8 buf;
    buf.insert(make_ts(100, 1));
    buf.insert(make_ts(100, 2));
    buf.insert(make_ts(100, 3));

    EXPECT_EQ(buf.size(), 3u);
    EXPECT_EQ(buf.oldest_ts(), 100);
    EXPECT_EQ(buf.newest_ts(), 100);
}

// ---------------------------------------------------------------------------
// pop_oldest
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, PopOldestReturnsMinTimestamp) {
    Buf8 buf;
    buf.insert(make_ts(300));
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));

    auto r = buf.pop_oldest();
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->timestamp_ms, 100);
    EXPECT_EQ(buf.size(), 2u);
    EXPECT_EQ(buf.oldest_ts(), 200);
}

TEST(SortedRingBuffer, PopOldestEmptyReturnsNullopt) {
    Buf8 buf;
    EXPECT_FALSE(buf.pop_oldest().has_value());
}

TEST(SortedRingBuffer, PopOldestDrainsToEmpty) {
    Buf4 buf;
    buf.insert(make_ts(10));
    buf.insert(make_ts(20));

    EXPECT_TRUE(buf.pop_oldest().has_value());
    EXPECT_TRUE(buf.pop_oldest().has_value());
    EXPECT_FALSE(buf.pop_oldest().has_value());
    EXPECT_TRUE(buf.empty());
}

// ---------------------------------------------------------------------------
// find_and_remove_nearest
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, FindNearestExactMatch) {
    Buf8 buf;
    buf.insert(make_ts(100, 42));

    auto r = buf.find_and_remove_nearest(100, 15);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->timestamp_ms, 100);
    EXPECT_EQ(r->value, 42);
    EXPECT_TRUE(buf.empty());
}

TEST(SortedRingBuffer, FindNearestChoosesClosest) {
    Buf8 buf;
    buf.insert(make_ts(100, 1));  // diff = 5 from target 105
    buf.insert(make_ts(112, 2));  // diff = 7 from target 105 — farther

    auto r = buf.find_and_remove_nearest(105, 15);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->timestamp_ms, 100);  // closest
    EXPECT_EQ(buf.size(), 1u);         // 112 remains
}

TEST(SortedRingBuffer, FindNearestAtExactToleranceBoundary) {
    Buf8 buf;
    buf.insert(make_ts(115));  // diff = 15 from target 100 — exactly at boundary

    auto r = buf.find_and_remove_nearest(100, 15);
    ASSERT_TRUE(r.has_value());  // inclusive boundary: diff <= tolerance
    EXPECT_EQ(r->timestamp_ms, 115);
}

TEST(SortedRingBuffer, FindNearestJustBeyondToleranceReturnsNullopt) {
    Buf8 buf;
    buf.insert(make_ts(116));  // diff = 16 — one past the boundary

    auto r = buf.find_and_remove_nearest(100, 15);
    EXPECT_FALSE(r.has_value());
    EXPECT_EQ(buf.size(), 1u);  // element not consumed
}

TEST(SortedRingBuffer, FindNearestEmptyReturnsNullopt) {
    Buf8 buf;
    EXPECT_FALSE(buf.find_and_remove_nearest(100, 15).has_value());
}

TEST(SortedRingBuffer, FindNearestOnlyConsumesMatchedElement) {
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));
    buf.insert(make_ts(300));

    // Match ts=100; ts=200 and ts=300 should remain
    auto r = buf.find_and_remove_nearest(100, 15);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->timestamp_ms, 100);
    EXPECT_EQ(buf.size(), 2u);
    EXPECT_EQ(buf.oldest_ts(), 200);
}

TEST(SortedRingBuffer, FindNearestDoesNotReturnElementBeyondTolerance) {
    // Elements at 200, 300, 400 are all far from target=10 with tolerance=15.
    // None should match, even though 200 is the numerically closest.
    Buf8 buf;
    buf.insert(make_ts(200));
    buf.insert(make_ts(300));
    buf.insert(make_ts(400));

    EXPECT_FALSE(buf.find_and_remove_nearest(10, 15).has_value());
    EXPECT_EQ(buf.size(), 3u);
}

// ---------------------------------------------------------------------------
// evict_before
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, EvictBeforeRemovesOldElements) {
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));
    buf.insert(make_ts(300));

    const size_t n = buf.evict_before(250);
    EXPECT_EQ(n, 2u);               // 100 and 200 evicted
    EXPECT_EQ(buf.size(), 1u);
    EXPECT_EQ(buf.oldest_ts(), 300);
}

TEST(SortedRingBuffer, EvictBeforeExactBoundaryExclusive) {
    // evict_before(200) should evict ts < 200, so ts=100 is evicted, ts=200 stays
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));

    const size_t n = buf.evict_before(200);
    EXPECT_EQ(n, 1u);
    EXPECT_EQ(buf.size(), 1u);
    EXPECT_EQ(buf.oldest_ts(), 200);
}

TEST(SortedRingBuffer, EvictBeforeAllEmptiesBuffer) {
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));
    buf.insert(make_ts(300));

    const size_t n = buf.evict_before(1000);
    EXPECT_EQ(n, 3u);
    EXPECT_TRUE(buf.empty());
}

TEST(SortedRingBuffer, EvictBeforeNoneRemovesNothing) {
    Buf8 buf;
    buf.insert(make_ts(100));
    buf.insert(make_ts(200));

    const size_t n = buf.evict_before(50);
    EXPECT_EQ(n, 0u);
    EXPECT_EQ(buf.size(), 2u);
}

// ---------------------------------------------------------------------------
// Capacity and forced eviction
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, FullBufferReportsFull) {
    Buf4 buf;
    buf.insert(make_ts(1));
    buf.insert(make_ts(2));
    buf.insert(make_ts(3));
    buf.insert(make_ts(4));

    EXPECT_TRUE(buf.full());
    EXPECT_EQ(buf.size(), 4u);
}

TEST(SortedRingBuffer, InsertIntoFullBufferEvictsOldest) {
    Buf1 buf;
    buf.insert(make_ts(100));
    EXPECT_TRUE(buf.full());

    const bool evicted = buf.insert(make_ts(200));
    EXPECT_TRUE(evicted);            // forced eviction happened
    EXPECT_EQ(buf.size(), 1u);       // still at capacity
    EXPECT_EQ(buf.oldest_ts(), 200); // 100 was evicted, 200 remains
}

TEST(SortedRingBuffer, FullBufferKeepsNewerElements) {
    // Fill with 1,2,3,4; insert 5. Oldest (1) should be evicted; 2,3,4,5 remain.
    Buf4 buf;
    buf.insert(make_ts(1));
    buf.insert(make_ts(2));
    buf.insert(make_ts(3));
    buf.insert(make_ts(4));
    buf.insert(make_ts(5));

    EXPECT_EQ(buf.size(), 4u);
    EXPECT_EQ(buf.oldest_ts(), 2);
    EXPECT_EQ(buf.newest_ts(), 5);
}

// ---------------------------------------------------------------------------
// Size / empty / full state transitions
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, InitiallyEmpty) {
    Buf8 buf;
    EXPECT_TRUE(buf.empty());
    EXPECT_FALSE(buf.full());
    EXPECT_EQ(buf.size(), 0u);
}

TEST(SortedRingBuffer, SizeTracksInsertAndRemove) {
    Buf8 buf;
    EXPECT_EQ(buf.size(), 0u);

    buf.insert(make_ts(10));
    EXPECT_EQ(buf.size(), 1u);

    buf.insert(make_ts(20));
    EXPECT_EQ(buf.size(), 2u);

    buf.pop_oldest();
    EXPECT_EQ(buf.size(), 1u);

    buf.find_and_remove_nearest(20, 0);
    EXPECT_EQ(buf.size(), 0u);
    EXPECT_TRUE(buf.empty());
}

// ---------------------------------------------------------------------------
// Oldest / newest sentinels on empty buffer
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, OldestTsOnEmptyIsMinInt) {
    Buf8 buf;
    EXPECT_EQ(buf.oldest_ts(), std::numeric_limits<int64_t>::min());
}

TEST(SortedRingBuffer, NewestTsOnEmptyIsMinInt) {
    Buf8 buf;
    EXPECT_EQ(buf.newest_ts(), std::numeric_limits<int64_t>::min());
}

// ---------------------------------------------------------------------------
// Sandbox — edit freely for rapid manual iteration
// ---------------------------------------------------------------------------

TEST(SortedRingBuffer, Sandbox) {
    SortedRingBuffer<Ts, 6> buf;

    buf.insert(make_ts(100, 1));
    buf.insert(make_ts(50,  2));
    buf.insert(make_ts(103, 3));
    buf.insert(make_ts(80,  4));
    buf.insert(make_ts(99,  4));
    buf.print_buffer("after inserts");

    auto r = buf.find_and_remove_nearest(105, 15);
    std::cout << "find_nearest(105, tol=15) → "
              << (r ? std::to_string(r->timestamp_ms) : "nullopt") << "\n";
    buf.print_buffer("after find_nearest");

    buf.pop_oldest();
    buf.print_buffer("after pop_oldest");
}

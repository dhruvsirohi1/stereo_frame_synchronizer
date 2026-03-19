#include "thread_safe_queue.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

// ---------------------------------------------------------------------------
// Single-threaded basic behaviour
// ---------------------------------------------------------------------------

TEST(ThreadSafeQueue, PushPopRoundtrip) {
    ThreadSafeQueue<int> q;
    q.push(42);

    int val = 0;
    ASSERT_TRUE(q.pop(val));
    EXPECT_EQ(val, 42);
}

TEST(ThreadSafeQueue, PreservesInsertionOrder) {
    ThreadSafeQueue<int> q;
    for (int i = 0; i < 5; ++i) q.push(i);
    q.close();

    for (int i = 0; i < 5; ++i) {
        int val = -1;
        ASSERT_TRUE(q.pop(val));
        EXPECT_EQ(val, i);
    }
}

TEST(ThreadSafeQueue, SizeReflectsPushAndPop) {
    ThreadSafeQueue<int> q;
    EXPECT_EQ(q.size(), 0u);

    q.push(1);
    q.push(2);
    EXPECT_EQ(q.size(), 2u);

    int v;
    q.pop(v);
    EXPECT_EQ(q.size(), 1u);
}

// ---------------------------------------------------------------------------
// Close behaviour
// ---------------------------------------------------------------------------

TEST(ThreadSafeQueue, CloseOnEmptyQueueUnblocksConsumer) {
    ThreadSafeQueue<int> q;

    // Consumer blocks waiting for an item; close() must unblock it.
    std::thread consumer([&] {
        int v;
        EXPECT_FALSE(q.pop(v));  // returns false: closed and empty
    });

    std::this_thread::sleep_for(10ms);
    q.close();
    consumer.join();
}

TEST(ThreadSafeQueue, DrainRemainingItemsAfterClose) {
    ThreadSafeQueue<int> q;
    q.push(10);
    q.push(20);
    q.push(30);
    q.close();

    // All three items pushed before close should still be poppable.
    int v;
    EXPECT_TRUE(q.pop(v)); EXPECT_EQ(v, 10);
    EXPECT_TRUE(q.pop(v)); EXPECT_EQ(v, 20);
    EXPECT_TRUE(q.pop(v)); EXPECT_EQ(v, 30);

    // Queue is now closed and empty — next pop returns false.
    EXPECT_FALSE(q.pop(v));
}

TEST(ThreadSafeQueue, PushAfterCloseIsNoop) {
    ThreadSafeQueue<int> q;
    q.close();
    q.push(99);

    EXPECT_EQ(q.size(), 0u);
}

TEST(ThreadSafeQueue, IsClosedReflectsState) {
    ThreadSafeQueue<int> q;
    EXPECT_FALSE(q.is_closed());
    q.close();
    EXPECT_TRUE(q.is_closed());
}

// ---------------------------------------------------------------------------
// try_pop
// ---------------------------------------------------------------------------

TEST(ThreadSafeQueue, TryPopHitsTimeoutOnEmptyQueue) {
    ThreadSafeQueue<int> q;
    int v = 0;
    const bool got = q.try_pop(v, 20ms);
    EXPECT_FALSE(got);
}

TEST(ThreadSafeQueue, TryPopSucceedsWhenItemArrivesBeforeTimeout) {
    ThreadSafeQueue<int> q;

    // Push from another thread after a short delay — well within the 200 ms window.
    std::thread producer([&] {
        std::this_thread::sleep_for(20ms);
        q.push(7);
    });

    int v = 0;
    const bool got = q.try_pop(v, 200ms);
    EXPECT_TRUE(got);
    EXPECT_EQ(v, 7);
    producer.join();
}

TEST(ThreadSafeQueue, TryPopReturnsFalseOnClosedEmptyQueue) {
    ThreadSafeQueue<int> q;
    q.close();
    int v = 0;
    EXPECT_FALSE(q.try_pop(v, 50ms));
}

// ---------------------------------------------------------------------------
// Producer / consumer concurrency
// ---------------------------------------------------------------------------

TEST(ThreadSafeQueue, SingleProducerSingleConsumerAllItemsDelivered) {
    ThreadSafeQueue<int> q;
    constexpr int N = 1000;
    std::atomic<int> received{0};

    std::thread consumer([&] {
        int v;
        while (q.pop(v)) ++received;
    });

    for (int i = 0; i < N; ++i) q.push(i);
    q.close();
    consumer.join();

    EXPECT_EQ(received.load(), N);
}

TEST(ThreadSafeQueue, MultipleProducersMultipleConsumersAllItemsDelivered) {
    ThreadSafeQueue<int> q;
    constexpr int producers   = 4;
    constexpr int items_each  = 250;
    constexpr int total       = producers * items_each;
    std::atomic<int> received{0};

    // Start consumers first.
    constexpr int consumers = 4;
    std::vector<std::thread> consumer_threads;
    for (int i = 0; i < consumers; ++i) {
        consumer_threads.emplace_back([&] {
            int v;
            while (q.pop(v)) ++received;
        });
    }

    // Launch producers.
    std::vector<std::thread> producer_threads;
    for (int i = 0; i < producers; ++i) {
        producer_threads.emplace_back([&, i] {
            for (int j = 0; j < items_each; ++j)
                q.push(i * items_each + j);
        });
    }

    for (auto& t : producer_threads) t.join();
    q.close();
    for (auto& t : consumer_threads) t.join();

    EXPECT_EQ(received.load(), total);
}

TEST(ThreadSafeQueue, PopBlocksUntilProducerPushes) {
    ThreadSafeQueue<int> q;
    int received = -1;
    std::atomic<bool> popped{false};

    std::thread consumer([&] {
        q.pop(received);
        popped = true;
    });

    // Consumer should be blocked — give it time to reach the wait.
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(popped.load());

    q.push(55);
    consumer.join();

    EXPECT_TRUE(popped.load());
    EXPECT_EQ(received, 55);
}

TEST(ThreadSafeQueue, CloseUnblocksMultipleWaitingConsumers) {
    ThreadSafeQueue<int> q;
    constexpr int N = 8;
    std::atomic<int> unblocked{0};

    std::vector<std::thread> threads;
    for (int i = 0; i < N; ++i) {
        threads.emplace_back([&] {
            int v;
            q.pop(v);   // will return false when closed
            ++unblocked;
        });
    }

    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(unblocked.load(), 0);  // all should still be blocked

    q.close();
    for (auto& t : threads) t.join();

    EXPECT_EQ(unblocked.load(), N);  // all unblocked
}

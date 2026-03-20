#pragma once

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>

// ---------------------------------------------------------------------------
// SortedRingBuffer<T, Capacity>
//
// Fixed-capacity buffer that keeps elements sorted by T::timestamp_ms.
// Internally uses two intrusive linked structures over a flat slot array:
//
//   sorted chain  — doubly-linked, ordered by ascending timestamp_ms.
//                   Enables O(1) head/tail access, O(n) insertion (fast in
//                   practice because frames arrive nearly in order), and
//                   O(k) prefix eviction.
//
//   free list     — singly-linked.  Gives O(1) alloc and free with no heap.
//
// Design constraints:
//   - NO heap allocation at runtime; std::array<Slot, Capacity> is the only
//     storage and is allocated once with the object.
//   - NO STL ordered containers (std::list, std::map, etc.).  All links are
//     int32_t slot indices — not raw pointers — keeping the structure
//     trivially relocatable and free of dangling-pointer risk.
//   - NOT thread-safe.  The caller (FrameSynchronizer) holds a mutex.
//
// Requires: T has a member `int64_t timestamp_ms`.
// ---------------------------------------------------------------------------

template<typename T, size_t Capacity>
class SortedRingBuffer {
    static_assert(Capacity > 0,
        "SortedRingBuffer: Capacity must be greater than 0");
    static_assert(Capacity < 1024,
        "SortedRingBuffer: Capacity must be less than 1024 "
        "(raise the limit deliberately if you need a larger buffer)");

public:

    SortedRingBuffer() {
        // Wire up the initial free list: 0 → 1 → … → Capacity-1 → -1
        for (size_t i = 0; i + 1 < Capacity; ++i)
            slots_[i].free_next = static_cast<int32_t>(i + 1);
        slots_[Capacity - 1].free_next = -1;
    }

    size_t size()  const { return size_; }
    bool   empty() const { return size_ == 0; }
    bool   full()  const { return size_ == Capacity; }

    // Timestamp of the oldest (head) element; INT64_MIN when empty.
    int64_t oldest_ts() const {
        return (sorted_head_ >= 0) ? slots_[sorted_head_].data.timestamp_ms
                                   : std::numeric_limits<int64_t>::min();
    }

    // Timestamp of the newest (tail) element; INT64_MIN when empty.
    int64_t newest_ts() const {
        return (sorted_tail_ >= 0) ? slots_[sorted_tail_].data.timestamp_ms
                                   : std::numeric_limits<int64_t>::min();
    }

    // Insert `item` maintaining sorted order by timestamp_ms.
    // If the buffer is full the oldest frame is evicted first.
    // Returns true if an eviction was forced.
    bool insert(T&& item) {
        bool evicted = false;
        if (full()) {
            evict_slot(sorted_head_);  // drop the oldest frame
            evicted = true;
        }
        const int32_t idx = alloc_slot();
        slots_[idx].data = std::move(item);
        insert_into_sorted_chain(idx);
        return evicted;
    }

    // Print the buffer contents in sorted order (oldest → newest).
    void print_buffer(const char* label = "") const {
        std::cout << "[SortedRingBuffer] " << label
                  << " size=" << size_ << "/" << Capacity
                  << "  [";
        for (int32_t cur = sorted_head_; cur >= 0; cur = slots_[cur].sorted_next) {
            std::cout << slots_[cur].data.timestamp_ms;
            if (slots_[cur].sorted_next >= 0) std::cout << ", ";
        }
        std::cout << "]\n";
    }

    // Find and remove the element with timestamp_ms closest to `target_ts`
    // and within `tolerance` (inclusive).  Returns the element if found.
    //
    // Walks the sorted chain from the head; exits early once
    // ts > target_ts + tolerance because no closer candidate can follow.
    std::optional<T> find_and_remove_nearest(int64_t target_ts,
                                             int64_t tolerance) {
        int32_t best      = -1;
        int64_t best_diff = tolerance + 1;  // sentinel: "no valid candidate"
        for (int32_t cur = sorted_head_; cur >= 0;
             cur = slots_[cur].sorted_next) {
            const int64_t ts = slots_[cur].data.timestamp_ms;
            // Explicit absolute-difference bounds: skip frames too far behind,
            // break once the sorted chain goes too far ahead.
            if (ts < target_ts - tolerance) continue;
            if (ts > target_ts + tolerance) break;
            const int64_t diff = (ts >= target_ts) ? (ts - target_ts)
                                                    : (target_ts - ts);
            if (diff < best_diff) {
                best_diff = diff;
                best      = cur;
            }
        }

        if (best < 0) return std::nullopt;
        T result = std::move(slots_[best].data);
        evict_slot(best);
        return result;
    }

    // Remove and return the oldest element.  Returns nullopt when empty.
    std::optional<T> pop_oldest() {
        if (empty()) return std::nullopt;
        T result = std::move(slots_[sorted_head_].data);
        evict_slot(sorted_head_);
        return result;
    }

    // Evict all elements with timestamp_ms < cutoff_ts (from the head).
    // Returns the count evicted.
    size_t evict_before(int64_t cutoff_ts) {
        size_t count = 0;
        while (sorted_head_ >= 0 &&
               slots_[sorted_head_].data.timestamp_ms < cutoff_ts) {
            evict_slot(sorted_head_);
            ++count;
        }
        return count;
    }

private:
    struct Slot {
        T       data;
        int32_t sorted_next{-1};  // next slot in sorted chain  (-1 = end)
        int32_t sorted_prev{-1};  // prev slot in sorted chain  (-1 = end)
        int32_t free_next{-1};    // next slot in free list     (-1 = end)
        bool    occupied{false};
    };

    std::array<Slot, Capacity> slots_{};
    int32_t sorted_head_{-1};  // index of oldest (min timestamp_ms) slot
    int32_t sorted_tail_{-1};  // index of newest (max timestamp_ms) slot
    int32_t free_head_{0};     // index of first free slot
    size_t  size_{0};

    // Pop one slot from the free list and mark it occupied.
    int32_t alloc_slot() {
        // Precondition: !full() — callers must ensure this.
        const int32_t idx     = free_head_;
        free_head_            = slots_[idx].free_next;
        slots_[idx].free_next = -1;
        slots_[idx].occupied  = true;
        ++size_;
        return idx;
    }

    // Unlink `idx` from the sorted chain and return it to the free list.
    void evict_slot(int32_t idx) {
        unlink_sorted(idx);
        slots_[idx].occupied  = false;
        slots_[idx].free_next = free_head_;
        free_head_            = idx;
        --size_;
    }

    // Remove `idx` from the doubly-linked sorted chain.
    void unlink_sorted(int32_t idx) {
        const int32_t prev = slots_[idx].sorted_prev;
        const int32_t next = slots_[idx].sorted_next;
        if (prev >= 0) slots_[prev].sorted_next = next; else sorted_head_ = next;
        if (next >= 0) slots_[next].sorted_prev = prev; else sorted_tail_ = prev;
        slots_[idx].sorted_prev = -1;
        slots_[idx].sorted_next = -1;
    }

    // Find the correct sorted position for slot `idx` (data already set)
    // and link it in.  Walks backward from the tail for efficiency because
    // frames typically arrive close to monotonic order.
    void insert_into_sorted_chain(int32_t idx) {
        const int64_t ts = slots_[idx].data.timestamp_ms;
        int32_t after = sorted_tail_;
        while (after >= 0 && slots_[after].data.timestamp_ms > ts)
            after = slots_[after].sorted_prev;
        link_after(after, idx);
    }

    // Insert slot `idx` immediately after slot `after` in the sorted chain.
    // `after == -1` means prepend at the head.
    void link_after(int32_t after, int32_t idx) {
        if (after < 0) {
            slots_[idx].sorted_prev = -1;
            slots_[idx].sorted_next = sorted_head_;
            if (sorted_head_ >= 0) slots_[sorted_head_].sorted_prev = idx;
            else                   sorted_tail_ = idx;
            sorted_head_ = idx;
        } else {
            const int32_t next        = slots_[after].sorted_next;
            slots_[idx].sorted_prev   = after;
            slots_[idx].sorted_next   = next;
            slots_[after].sorted_next = idx;
            if (next >= 0) slots_[next].sorted_prev = idx;
            else           sorted_tail_ = idx;
        }
    }
};

#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>

// A thread-safe, blocking FIFO queue.
// Threads block on pop() until an item is available or the queue is closed.
// Once closed, pop() drains remaining items then returns false.
template <typename T>
class ThreadSafeQueue {
public:
    // Enqueue an item. No-op if the queue has already been closed.
    void push(T item) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_) return;
            queue_.push(std::move(item));
        }
        cv_.notify_one();  // wake exactly one waiting consumer
    }

    // Block until an item is available, then move it into `item`.
    // Returns false only when the queue is closed AND empty (signals end-of-stream).
    bool pop(T& item) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return !queue_.empty() || closed_; });
        if (queue_.empty()) return false;
        item = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    // Non-blocking pop with a timeout. Returns true if an item was retrieved.
    bool try_pop(T& item, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        bool notified = cv_.wait_for(lock, timeout,
                                     [this] { return !queue_.empty() || closed_; });
        if (!notified || queue_.empty()) return false;
        item = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    // Mark the queue as closed; unblocks all threads waiting in pop().
    // Items already in the queue can still be drained after closing.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    // Returns true if close() has been called.
    bool is_closed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }

    // Returns the number of items currently in the queue.
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

private:
    std::queue<T>           queue_;         // underlying FIFO storage
    mutable std::mutex      mutex_;         // guards queue_ and closed_
    std::condition_variable cv_;            // wakes consumers on push/close
    bool                    closed_{false}; // set to true by close(); prevents further pushes
};

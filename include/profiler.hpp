#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>

// ---------------------------------------------------------------------------
// Profiler — lightweight pipeline KPI tracker
//
// Enabled at runtime via:
//   STEREO_PROFILE=1               enable profiling
//   STEREO_PROFILE_INTERVAL=N      print rolling stats every N matched pairs (default: 50)
//
// KPIs tracked:
//   [FrameSynchronizer]
//     - Input queue depth at each frame arrival (avg / max)
//     - Match latency: wall time from oldest frame's arrival to pair emission (avg / max)
//     - Buffer occupancy: left and right deque sizes at match time (avg)
//
//   [ProcessingStage]
//     - Input queue depth at each pair dequeue (avg / max)
//     - Processing latency: downsampling wall time per pair (avg / max)
//
//   [End-to-End]
//     - Latency from frame arrival at synchronizer to disk write completion (avg / max)
//     - Overall throughput: matched pairs per second since pipeline start
// ---------------------------------------------------------------------------

class Profiler {
public:
    static Profiler& instance() {
        static Profiler p;
        return p;
    }

    bool    enabled()  const { return enabled_; }
    int64_t interval() const { return interval_; }

    // Monotonic microsecond timestamp — use for all measurements.
    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // -----------------------------------------------------------------------
    // Called from FrameSynchronizer::run() on each frame dequeue
    // -----------------------------------------------------------------------
    void record_sync_frame(size_t queue_depth) {
        if (!enabled_) return;
        sync_queue_sum_.fetch_add(queue_depth, std::memory_order_relaxed);
        atomic_max(sync_queue_max_, static_cast<uint64_t>(queue_depth));
        sync_frame_count_.fetch_add(1, std::memory_order_relaxed);
    }

    // Called from try_match_and_evict() each time a pair is emitted.
    // oldest_arrive_us : min(left.arrive_us, right.arrive_us)
    // match_us         : Profiler::now_us() at emission
    // left_buf / right_buf : buffer sizes at time of match
    void record_match(int64_t oldest_arrive_us, int64_t match_us,
                      size_t left_buf, size_t right_buf) {
        if (!enabled_) return;

        const int64_t lat = match_us - oldest_arrive_us;
        match_lat_sum_us_.fetch_add(lat,   std::memory_order_relaxed);
        atomic_max(match_lat_max_us_, static_cast<uint64_t>(lat > 0 ? lat : 0));
        left_buf_sum_.fetch_add(left_buf,  std::memory_order_relaxed);
        right_buf_sum_.fetch_add(right_buf, std::memory_order_relaxed);

        const uint64_t n = match_count_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % static_cast<uint64_t>(interval_) == 0)
            print_rolling(n);
    }

    // -----------------------------------------------------------------------
    // Called from ProcessingStage::worker_run()
    // -----------------------------------------------------------------------
    void record_processing(size_t queue_depth, int64_t duration_us) {
        if (!enabled_) return;
        proc_queue_sum_.fetch_add(queue_depth,  std::memory_order_relaxed);
        atomic_max(proc_queue_max_, static_cast<uint64_t>(queue_depth));
        proc_lat_sum_us_.fetch_add(duration_us, std::memory_order_relaxed);
        atomic_max(proc_lat_max_us_, static_cast<uint64_t>(duration_us > 0 ? duration_us : 0));
        proc_count_.fetch_add(1, std::memory_order_relaxed);
    }

    // -----------------------------------------------------------------------
    // Called from Aggregator::write_pair() after a pair is written to disk
    // -----------------------------------------------------------------------
    void record_e2e(int64_t oldest_arrive_us, int64_t write_us) {
        if (!enabled_) return;
        const int64_t lat = write_us - oldest_arrive_us;
        e2e_lat_sum_us_.fetch_add(lat, std::memory_order_relaxed);
        atomic_max(e2e_lat_max_us_, static_cast<uint64_t>(lat > 0 ? lat : 0));
        e2e_count_.fetch_add(1, std::memory_order_relaxed);
    }

    // -----------------------------------------------------------------------
    // Print final summary — call from main() after all threads have joined
    // -----------------------------------------------------------------------
    void print_summary() const {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lock(print_mutex_);

        const uint64_t mc  = match_count_.load();
        const uint64_t pc  = proc_count_.load();
        const uint64_t ec  = e2e_count_.load();
        const uint64_t sfc = sync_frame_count_.load();

        const int64_t elapsed_us = now_us() - pipeline_start_us_;
        const double  elapsed_s  = elapsed_us / 1e6;
        const double  throughput = elapsed_s > 0.0 ? mc / elapsed_s : 0.0;

        std::cout << "\n╔══════════════════════════════════════════════════════╗\n"
                  << "║               PROFILING SUMMARY                      ║\n"
                  << "╠══════════════════════════════════════════════════════╣\n";

        // FrameSynchronizer
        std::cout << "║ FrameSynchronizer                                    ║\n";
        if (sfc > 0) {
            std::cout << "║   Input queue depth (avg/max): "
                      << fmt(sync_queue_sum_.load() / sfc) << " / "
                      << fmt(sync_queue_max_.load()) << "\n";
        }
        if (mc > 0) {
            std::cout << "║   Match latency µs  (avg/max): "
                      << fmt(match_lat_sum_us_.load() / static_cast<int64_t>(mc)) << " / "
                      << fmt(match_lat_max_us_.load()) << "\n"
                      << "║   Left  buf occupancy  (avg) : "
                      << fmt(left_buf_sum_.load()  / mc) << "\n"
                      << "║   Right buf occupancy  (avg) : "
                      << fmt(right_buf_sum_.load() / mc) << "\n";
        }

        // ProcessingStage
        std::cout << "╠══════════════════════════════════════════════════════╣\n"
                  << "║ ProcessingStage                                      ║\n";
        if (pc > 0) {
            std::cout << "║   Input queue depth (avg/max): "
                      << fmt(proc_queue_sum_.load() / pc) << " / "
                      << fmt(proc_queue_max_.load()) << "\n"
                      << "║   Processing latency µs (avg/max): "
                      << fmt(proc_lat_sum_us_.load() / static_cast<int64_t>(pc)) << " / "
                      << fmt(proc_lat_max_us_.load()) << "\n";
        }

        // End-to-end
        std::cout << "╠══════════════════════════════════════════════════════╣\n"
                  << "║ End-to-End                                           ║\n";
        if (ec > 0) {
            std::cout << "║   E2E latency µs (avg/max): "
                      << fmt(e2e_lat_sum_us_.load() / static_cast<int64_t>(ec)) << " / "
                      << fmt(e2e_lat_max_us_.load()) << "\n";
        }
        std::cout << "║   Total pairs matched : " << mc << "\n"
                  << "║   Throughput          : " << throughput << " pairs/s\n"
                  << "╚══════════════════════════════════════════════════════╝\n";
    }

private:
    Profiler() {
        const char* env = std::getenv("STEREO_PROFILE");
        enabled_ = (env && std::string(env) == "1");

        const char* inv = std::getenv("STEREO_PROFILE_INTERVAL");
        if (inv) interval_ = static_cast<int64_t>(std::stoi(inv));

        pipeline_start_us_ = now_us();

        if (enabled_) {
            std::cout << "[Profiler] Enabled — rolling stats every "
                      << interval_ << " pairs  (STEREO_PROFILE_INTERVAL to change)\n";
        }
    }

    // Print rolling averages every `interval_` matches.
    void print_rolling(uint64_t n) const {
        std::lock_guard<std::mutex> lock(print_mutex_);

        const int64_t elapsed_us = now_us() - pipeline_start_us_;
        const double  throughput = elapsed_us > 0
                                       ? (n * 1e6) / elapsed_us
                                       : 0.0;

        std::cout << "[Profiler @ " << n << " pairs]"
                  << "  sync_q=" << (sync_frame_count_ > 0
                        ? sync_queue_sum_.load() / sync_frame_count_.load() : 0)
                  << "(avg) match_lat="
                  << (n > 0 ? match_lat_sum_us_.load() / static_cast<int64_t>(n) : 0)
                  << "µs(avg)/"
                  << match_lat_max_us_.load() << "µs(max)"
                  << "  proc_lat="
                  << (proc_count_ > 0
                        ? proc_lat_sum_us_.load() / static_cast<int64_t>(proc_count_.load()) : 0)
                  << "µs(avg)/"
                  << proc_lat_max_us_.load() << "µs(max)"
                  << "  throughput=" << throughput << " pairs/s\n";
    }

    template <typename T>
    static void atomic_max(std::atomic<T>& current, T candidate) {
        T old = current.load(std::memory_order_relaxed);
        while (candidate > old &&
               !current.compare_exchange_weak(old, candidate, std::memory_order_relaxed));
    }

    // Overloads so int64_t and uint64_t both print cleanly via fmt()
    static int64_t  fmt(int64_t  v) { return v; }
    static uint64_t fmt(uint64_t v) { return v; }

    bool    enabled_  = false;
    int64_t interval_ = 50;
    int64_t pipeline_start_us_;

    // FrameSynchronizer counters
    std::atomic<uint64_t> sync_frame_count_{0};
    std::atomic<uint64_t> sync_queue_sum_{0};
    std::atomic<uint64_t> sync_queue_max_{0};
    std::atomic<uint64_t> match_count_{0};
    std::atomic<int64_t>  match_lat_sum_us_{0};
    std::atomic<uint64_t> match_lat_max_us_{0};
    std::atomic<uint64_t> left_buf_sum_{0};
    std::atomic<uint64_t> right_buf_sum_{0};

    // ProcessingStage counters
    std::atomic<uint64_t> proc_count_{0};
    std::atomic<uint64_t> proc_queue_sum_{0};
    std::atomic<uint64_t> proc_queue_max_{0};
    std::atomic<int64_t>  proc_lat_sum_us_{0};
    std::atomic<uint64_t> proc_lat_max_us_{0};

    // End-to-end counters
    std::atomic<uint64_t> e2e_count_{0};
    std::atomic<int64_t>  e2e_lat_sum_us_{0};
    std::atomic<uint64_t> e2e_lat_max_us_{0};

    mutable std::mutex print_mutex_;
};

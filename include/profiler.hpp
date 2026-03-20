#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <vector>

// ---------------------------------------------------------------------------
// Profiler — per-pair pipeline latency tracker
//
// Always enabled. Keyed by sequence_id so match / processing / e2e rows
// align in the final table even when parallel processing reorders completion.
//
// KPIs collected per matched pair:
//   match_us   — FrameSynchronizer: wall µs from oldest frame arrival to pair emission
//   proc_us    — ProcessingStage:   wall µs from pair entry to all strips done
//   e2e_us     — End-to-End:        wall µs from oldest frame arrival to disk write
//
// Queue depth (avg/max) tracked as running stats for both sync and proc stages.
//
// Call from main() after all threads have joined:
//   Profiler::instance().print_summary();
// ---------------------------------------------------------------------------

class Profiler {
public:
    static Profiler& instance() {
        static Profiler p;
        return p;
    }

    // Monotonic microsecond clock.
    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // -----------------------------------------------------------------------
    // FrameSynchronizer — call once per dequeued frame
    // -----------------------------------------------------------------------
    void record_sync_frame(size_t queue_depth) {
        sync_queue_sum_.fetch_add(queue_depth, std::memory_order_relaxed);
        atomic_max(sync_queue_max_, static_cast<uint64_t>(queue_depth));
        sync_frame_count_.fetch_add(1, std::memory_order_relaxed);
    }

    // FrameSynchronizer — call when a matched pair is emitted.
    // oldest_arrive_us : min(left.arrive_us, right.arrive_us)
    // match_us         : Profiler::now_us() at emission
    void record_match(uint64_t seq_id,
                      int64_t oldest_arrive_us, int64_t match_us,
                      size_t left_buf, size_t right_buf) {
        const int64_t lat = match_us - oldest_arrive_us;
        std::lock_guard<std::mutex> lock(data_mutex_);
        stats_[seq_id].match_us = lat > 0 ? lat : 0;
        left_buf_sum_.fetch_add(left_buf, std::memory_order_relaxed);
        right_buf_sum_.fetch_add(right_buf, std::memory_order_relaxed);
    }

    // -----------------------------------------------------------------------
    // ProcessingStage — call when all strips for a pair complete.
    // duration_us : Profiler::now_us() - pair.process_start_us
    // -----------------------------------------------------------------------
    void record_processing(uint64_t seq_id, int64_t duration_us) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        stats_[seq_id].proc_us = duration_us > 0 ? duration_us : 0;
    }

    // -----------------------------------------------------------------------
    // Aggregator — call after pair is written to disk.
    // oldest_arrive_us : min(pair.left.arrive_us, pair.right.arrive_us)
    // write_us         : Profiler::now_us() after imwrite
    // -----------------------------------------------------------------------
    void record_e2e(uint64_t seq_id, int64_t oldest_arrive_us, int64_t write_us) {
        const int64_t lat = write_us - oldest_arrive_us;
        std::lock_guard<std::mutex> lock(data_mutex_);
        stats_[seq_id].e2e_us = lat > 0 ? lat : 0;
    }

    // -----------------------------------------------------------------------
    // Print summary — call from main() after all threads have joined.
    // -----------------------------------------------------------------------
    void print_summary() const {
        std::lock_guard<std::mutex> lock(data_mutex_);

        const int64_t elapsed_us = now_us() - pipeline_start_us_;
        const double  elapsed_s  = elapsed_us / 1e6;
        const size_t  n          = stats_.size();
        const double  throughput = (elapsed_s > 0.0 && n > 0) ? n / elapsed_s : 0.0;

        std::vector<int64_t> match_v, proc_v, e2e_v;
        match_v.reserve(n); proc_v.reserve(n); e2e_v.reserve(n);
        for (const auto& kv : stats_) {
            if (kv.second.match_us >= 0) match_v.push_back(kv.second.match_us);
            if (kv.second.proc_us  >= 0) proc_v .push_back(kv.second.proc_us);
            if (kv.second.e2e_us   >= 0) e2e_v  .push_back(kv.second.e2e_us);
        }
        const uint64_t sfc = sync_frame_count_.load();

        // Column widths (inner — chars between │ borders).
        // Stats table:  label=22, value=10 × 5 columns (min/avg/p50/p95/max)
        // Pair table:   seq=5, value=11 × 3 columns (match/proc/e2e)
        static constexpr int LW = 22, VW = 10, NV = 5;
        static constexpr int SW = 5,  PW = 11, NP = 3;

        // Horizontal line helper: prints left ┌/├/└, W dashes per segment,
        // mid ┬/┼/┴ between segments, right ┐/┤/┘, newline.
        auto hline = [](const char* L, const char* M, const char* R,
                        int first_w, int col_w, int ncols) {
            std::cout << L;
            for (int i = 0; i < first_w; ++i) std::cout << "─";
            for (int c = 0; c < ncols; ++c) {
                std::cout << M;
                for (int i = 0; i < col_w; ++i) std::cout << "─";
            }
            std::cout << R << "\n";
        };

        // Label cell: 1-space indent + left-aligned text, total W chars.
        auto lcell = [](int W, const char* text) {
            std::cout << " " << std::left << std::setw(W - 1) << text;
        };
        // Value cell: right-aligned number/text + 1 trailing space, total W chars.
        auto vcell = [](int W, auto val) {
            std::cout << std::right << std::setw(W - 1) << val << " ";
        };

        // Compute stats for a latency vector (sorts a copy).
        auto stats_of = [](std::vector<int64_t> v)
            -> std::tuple<int64_t,int64_t,int64_t,int64_t,int64_t> {
            std::sort(v.begin(), v.end());
            const size_t  m   = v.size();
            const int64_t avg = std::accumulate(v.begin(), v.end(), int64_t{0})
                                / static_cast<int64_t>(m);
            return { v.front(), avg, v[m/2], v[m * 95 / 100], v.back() };
        };

        // ── Header ──────────────────────────────────────────────────────────
        std::cout << "\n=== PROFILING SUMMARY ===\n";

        if (sfc > 0) {
            std::cout << "\n  sync queue: avg=" << sync_queue_sum_.load() / sfc
                      << "  max=" << sync_queue_max_.load();
            if (!match_v.empty())
                std::cout << "    buf occ: left avg=" << left_buf_sum_.load()  / match_v.size()
                          << "  right avg=" << right_buf_sum_.load() / match_v.size();
            std::cout << "\n";
        }

        // ── Stats table ─────────────────────────────────────────────────────
        std::cout << "\n";
        hline("┌", "┬", "┐", LW, VW, NV);
        std::cout << "│"; lcell(LW, "Stage");
        std::cout << "│"; vcell(VW, "min");
        std::cout << "│"; vcell(VW, "avg");
        std::cout << "│"; vcell(VW, "p50");
        std::cout << "│"; vcell(VW, "p95");
        std::cout << "│"; vcell(VW, "max");
        std::cout << "│\n";
        hline("├", "┼", "┤", LW, VW, NV);

        auto stat_row = [&](const char* label, std::vector<int64_t>& v) {
            if (v.empty()) return;
            auto [mn, avg, p50, p95, mx] = stats_of(v);
            std::cout << "│"; lcell(LW, label);
            std::cout << "│"; vcell(VW, mn);
            std::cout << "│"; vcell(VW, avg);
            std::cout << "│"; vcell(VW, p50);
            std::cout << "│"; vcell(VW, p95);
            std::cout << "│"; vcell(VW, mx);
            std::cout << "│\n";
        };
        stat_row("FrameSync match us",  match_v);
        stat_row("Processing us",       proc_v);
        stat_row("E2E latency us",      e2e_v);
        hline("└", "┴", "┘", LW, VW, NV);

        // ── Footer line ──────────────────────────────────────────────────────
        std::cout << "\n  matched: " << n
                  << "   wall time: " << std::fixed << std::setprecision(3) << elapsed_s << " s"
                  << "   throughput: " << std::fixed << std::setprecision(2) << throughput << " pairs/s\n";

        // ── Per-pair table ───────────────────────────────────────────────────
        if (stats_.empty()) return;
        std::cout << "\n";
        hline("┌", "┬", "┐", SW, PW, NP);
        std::cout << "│"; vcell(SW, "seq");
        std::cout << "│"; vcell(PW, "match us");
        std::cout << "│"; vcell(PW, "proc us");
        std::cout << "│"; vcell(PW, "e2e us");
        std::cout << "│\n";
        hline("├", "┼", "┤", SW, PW, NP);
        for (const auto& kv : stats_) {
            const PairStats& s = kv.second;
            std::cout << "│"; vcell(SW, kv.first);
            std::cout << "│"; vcell(PW, s.match_us);
            std::cout << "│"; vcell(PW, s.proc_us);
            std::cout << "│"; vcell(PW, s.e2e_us);
            std::cout << "│\n";
        }
        hline("└", "┴", "┘", SW, PW, NP);
        std::cout << "\n";
    }

private:
    struct PairStats {
        int64_t match_us{-1};
        int64_t proc_us{-1};
        int64_t e2e_us{-1};
    };

    Profiler() : pipeline_start_us_(now_us()) {}

    template <typename T>
    static void atomic_max(std::atomic<T>& cur, T cand) {
        T old = cur.load(std::memory_order_relaxed);
        while (cand > old && !cur.compare_exchange_weak(old, cand, std::memory_order_relaxed));
    }

    int64_t pipeline_start_us_;

    // Queue depth — running stats (atomic, no need to store per-frame)
    std::atomic<uint64_t> sync_frame_count_{0};
    std::atomic<uint64_t> sync_queue_sum_{0};
    std::atomic<uint64_t> sync_queue_max_{0};
    std::atomic<uint64_t> left_buf_sum_{0};
    std::atomic<uint64_t> right_buf_sum_{0};

    // Per-pair stats, keyed by sequence_id (map keeps sequence order).
    mutable std::mutex           data_mutex_;
    std::map<uint64_t, PairStats> stats_;
};

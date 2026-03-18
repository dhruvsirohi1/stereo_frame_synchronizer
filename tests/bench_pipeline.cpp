// bench_pipeline.cpp
//
// Standalone performance benchmark for FrameSynchronizer and ProcessingStage.
// Designed around the assumptions of a production live stereo camera pipeline:
//   - Continuous high-throughput frame ingestion (30–120 fps per camera)
//   - Varying degrees of inter-camera clock skew and jitter
//   - Multiple concurrent processing workers
//   - Results must be statistically meaningful: 2000+ samples per scenario
//     by default, giving solid p99 confidence (≥20 tail samples).
//
// Usage:
//   bench_pipeline [num_pairs]
//   num_pairs : pairs per scenario (default 2000; raise to 10000+ for p99.9)
//
// Does NOT require OpenCV or a real camera feed — all frame data is synthetic.
//
// Output: per-scenario tables showing throughput, mean, p50/p95/p99/max latency.
// ---------------------------------------------------------------------------

#include "frame.hpp"
#include "frame_synchronizer.hpp"
#include "processing_stage.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               Clock::now().time_since_epoch())
        .count();
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

struct Stats {
    size_t  n{0};
    double  throughput{0};   // pairs/s
    double  mean_us{0};
    double  stddev_us{0};
    double  p50_us{0};
    double  p95_us{0};
    double  p99_us{0};
    double  p999_us{0};
    double  max_us{0};
};

// Compute stats from a vector of µs latencies measured over `elapsed_s` seconds.
// The vector is sorted in place.
static Stats compute_stats(std::vector<int64_t>& v, double elapsed_s) {
    Stats s;
    s.n = v.size();
    if (s.n == 0) return s;

    std::sort(v.begin(), v.end());

    double sum = 0;
    for (auto x : v) sum += static_cast<double>(x);
    s.mean_us = sum / static_cast<double>(s.n);

    double sq = 0;
    for (auto x : v) {
        double d = static_cast<double>(x) - s.mean_us;
        sq += d * d;
    }
    s.stddev_us = std::sqrt(sq / static_cast<double>(s.n));

    auto pct = [&](double p) -> double {
        size_t idx = static_cast<size_t>(p * static_cast<double>(s.n - 1));
        return static_cast<double>(v[idx]);
    };

    s.p50_us  = pct(0.50);
    s.p95_us  = pct(0.95);
    s.p99_us  = pct(0.99);
    s.p999_us = pct(0.999);
    s.max_us  = static_cast<double>(v.back());
    s.throughput = elapsed_s > 0.0 ? static_cast<double>(s.n) / elapsed_s : 0.0;
    return s;
}

static void print_stats(const Stats& s) {
    std::cout << std::fixed << std::setprecision(1);
    std::cout
        << "    n          : " << s.n << " pairs\n"
        << "    throughput : " << std::setw(9) << s.throughput  << " pairs/s\n"
        << "    mean       : " << std::setw(9) << s.mean_us     << " µs\n"
        << "    stddev     : " << std::setw(9) << s.stddev_us   << " µs\n"
        << "    p50        : " << std::setw(9) << s.p50_us      << " µs\n"
        << "    p95        : " << std::setw(9) << s.p95_us      << " µs\n"
        << "    p99        : " << std::setw(9) << s.p99_us      << " µs\n"
        << "    p99.9      : " << std::setw(9) << s.p999_us     << " µs\n"
        << "    max        : " << std::setw(9) << s.max_us      << " µs\n";
}

static void print_separator(char c = '-', int width = 60) {
    std::cout << std::string(width, c) << "\n";
}

// ---------------------------------------------------------------------------
// Frame factories
// ---------------------------------------------------------------------------

// A zero-filled frame is sufficient for the synchronizer (timestamps matter,
// not pixel values).  pixel_bytes > 0 fills a real pixel buffer for processing.
static Frame make_frame(CameraSide side, int64_t ts_ms,
                        int width = 0, int height = 0) {
    Frame f;
    f.side         = side;
    f.timestamp_ms = ts_ms;
    f.width        = width;
    f.height       = height;
    if (width > 0 && height > 0)
        f.data.assign(static_cast<size_t>(width * height), 128);
    return f;
}

// Build a MatchedPair with real pixel data at the requested resolution.
static MatchedPair make_pair(uint64_t seq, int64_t ts_ms,
                             int width, int height) {
    MatchedPair p;
    p.sequence_id        = seq;
    p.left               = make_frame(CameraSide::LEFT,  ts_ms, width, height);
    p.right              = make_frame(CameraSide::RIGHT, ts_ms, width, height);
    // Repurpose arrive_us as the push timestamp so the callback can compute
    // end-to-end latency without touching any global state.
    p.left.arrive_us     = now_us();
    p.right.arrive_us    = p.left.arrive_us;
    return p;
}

// ---------------------------------------------------------------------------
// FrameSynchronizer benchmark
// ---------------------------------------------------------------------------
//
// Latency definition: wall time from when the LATER of the two frames was
// pushed via push_frame() to when the on_pair callback fires.
// Measured by recording arrive_us on each frame before pushing, then
// computing max(left.arrive_us, right.arrive_us) inside the callback.
//
// NOTE: profiler must be disabled (STEREO_PROFILE != "1") so the synchronizer
// worker does not overwrite arrive_us.

struct SyncScenario {
    std::string name;
    int64_t     base_interval_ms;  // nominal inter-frame gap (e.g. 33 = 30 fps)
    int64_t     left_jitter_ms;    // max random offset applied to left timestamps
    int64_t     right_jitter_ms;   // max random offset applied to right timestamps
    bool        shuffle;           // deliver frames in random order (unsorted)
    bool        one_sided_lag;     // right camera consistently late by half tolerance
    int64_t     burst_gap_every;   // inject a 200 ms gap every N pairs (0 = never)
};

static Stats bench_synchronizer(const SyncScenario& sc, int num_pairs,
                                 int warmup_pairs = 200) {
    const int total = warmup_pairs + num_pairs;

    // Build timestamp sequences
    std::mt19937_64 rng(42);
    auto uniform = [&](int64_t lo, int64_t hi) -> int64_t {
        if (lo >= hi) return lo;
        return lo + static_cast<int64_t>(
                        rng() % static_cast<uint64_t>(hi - lo + 1));
    };

    struct PushInfo { int64_t left_ts; int64_t right_ts; };
    std::vector<PushInfo> schedule(total);
    for (int i = 0; i < total; ++i) {
        int64_t base = static_cast<int64_t>(i) * sc.base_interval_ms;
        if (sc.burst_gap_every > 0 && i > 0 && i % sc.burst_gap_every == 0)
            base += 200;  // 200 ms burst gap
        schedule[i].left_ts  = base + uniform(-sc.left_jitter_ms,
                                               sc.left_jitter_ms);
        schedule[i].right_ts = base + uniform(-sc.right_jitter_ms,
                                               sc.right_jitter_ms);
        if (sc.one_sided_lag)
            schedule[i].right_ts += FrameSynchronizer::MATCH_TOLERANCE_MS / 2;
    }

    // Shuffle delivery order if requested (simulates unsorted camera source).
    // Full-stream shuffle is unrealistic — in production, out-of-order delivery
    // is bounded by a small window (filesystem iteration order on a few frames).
    // We apply a local shuffle within windows of 10 frames so timestamps stay
    // within ~330 ms of each other and the synchronizer can still form pairs.
    std::vector<int> order(total);
    std::iota(order.begin(), order.end(), 0);
    if (sc.shuffle) {
        constexpr int WINDOW = 10;
        for (int start = 0; start < total; start += WINDOW) {
            int end = std::min(start + WINDOW, total);
            std::shuffle(order.begin() + start, order.begin() + end, rng);
        }
    }

    // Shared result storage — callback fires on synchronizer thread
    std::vector<int64_t> raw_latencies;
    raw_latencies.reserve(static_cast<size_t>(num_pairs));
    std::mutex           lat_mutex;
    std::atomic<int>     completed{0};
    std::atomic<int>     warmup_done{0};

    auto on_pair = [&](MatchedPair pair) {
        const int64_t now     = now_us();
        const int64_t push_ts = std::max(pair.left.arrive_us,
                                          pair.right.arrive_us);
        const bool past_warmup =
            warmup_done.load(std::memory_order_relaxed) != 0;
        if (past_warmup) {
            std::lock_guard<std::mutex> lock(lat_mutex);
            raw_latencies.push_back(now - push_ts);
        }
        completed.fetch_add(1, std::memory_order_relaxed);
    };

    auto on_done = [](CameraSide) {};  // unused — we signal via input_queue_.close()

    FrameSynchronizer sync(on_pair);
    sync.start();

    // Push warm-up frames (results discarded)
    for (int i = 0; i < warmup_pairs; ++i) {
        Frame lf = make_frame(CameraSide::LEFT,  schedule[order[i]].left_ts);
        Frame rf = make_frame(CameraSide::RIGHT, schedule[order[i]].right_ts);
        lf.arrive_us = now_us();
        sync.push_frame(std::move(lf));
        rf.arrive_us = now_us();
        sync.push_frame(std::move(rf));
    }
    // Wait for warm-up to drain; time-bounded so heavy-eviction scenarios (e.g.
    // shuffled delivery) do not deadlock when most frames are evicted rather than matched.
    {
        const auto deadline = Clock::now() + std::chrono::seconds(3);
        while (completed.load() < warmup_pairs && Clock::now() < deadline)
            std::this_thread::yield();
    }
    warmup_done.store(1);

    // Push measurement frames
    const int64_t t0 = now_us();
    for (int i = warmup_pairs; i < total; ++i) {
        Frame lf = make_frame(CameraSide::LEFT,  schedule[order[i]].left_ts);
        Frame rf = make_frame(CameraSide::RIGHT, schedule[order[i]].right_ts);
        lf.arrive_us = now_us();
        sync.push_frame(std::move(lf));
        rf.arrive_us = now_us();
        sync.push_frame(std::move(rf));
    }

    // Signal end-of-stream and wait
    sync.signal_done(CameraSide::LEFT);
    sync.signal_done(CameraSide::RIGHT);
    sync.join();

    const double elapsed_s = static_cast<double>(now_us() - t0) / 1e6;
    return compute_stats(raw_latencies, elapsed_s);
}

// ---------------------------------------------------------------------------
// ProcessingStage benchmark
// ---------------------------------------------------------------------------
//
// Latency: from push() returning to on_output callback firing (per pair).
// Pixel data is real (filled with 0x80) so SIMD paths exercise real load/store
// paths.  arrive_us on the left frame carries the push timestamp.

struct ProcScenario {
    std::string name;
    int         num_workers;
    int         strip_count;
    int         width;
    int         height;
};

static Stats bench_processing(const ProcScenario& sc, int num_pairs,
                               int warmup_pairs = 200) {
    const int total = warmup_pairs + num_pairs;

    std::vector<int64_t> raw_latencies;
    raw_latencies.reserve(static_cast<size_t>(num_pairs));
    std::mutex           lat_mutex;
    std::atomic<int>     completed{0};
    std::atomic<int>     warmup_done{0};

    auto on_output = [&](MatchedPair pair) {
        const int64_t now = now_us();
        const bool past_warmup =
            warmup_done.load(std::memory_order_relaxed) != 0;
        if (past_warmup) {
            // arrive_us on left frame was stamped just before push()
            std::lock_guard<std::mutex> lock(lat_mutex);
            raw_latencies.push_back(now - pair.left.arrive_us);
        }
        completed.fetch_add(1, std::memory_order_relaxed);
    };

    ProcessingStage stage(on_output, sc.num_workers, sc.strip_count);
    stage.start();

    // Warm-up
    for (int i = 0; i < warmup_pairs; ++i) {
        MatchedPair p = make_pair(static_cast<uint64_t>(i),
                                   static_cast<int64_t>(i) * 33,
                                   sc.width, sc.height);
        stage.push(std::move(p));
    }
    while (completed.load() < warmup_pairs)
        std::this_thread::yield();
    warmup_done.store(1);

    // Measurement
    const int64_t t0 = now_us();
    for (int i = warmup_pairs; i < total; ++i) {
        MatchedPair p = make_pair(static_cast<uint64_t>(i),
                                   static_cast<int64_t>(i) * 33,
                                   sc.width, sc.height);
        p.left.arrive_us  = now_us();
        p.right.arrive_us = p.left.arrive_us;
        stage.push(std::move(p));
    }

    stage.close();
    stage.join();

    const double elapsed_s = static_cast<double>(now_us() - t0) / 1e6;
    return compute_stats(raw_latencies, elapsed_s);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    const int num_pairs  = (argc > 1) ? std::stoi(argv[1]) : 2000;
    const int warmup     = std::max(200, num_pairs / 10);

    std::cout << "\n";
    print_separator('=', 60);
    std::cout << "  STEREO PIPELINE PERFORMANCE BENCHMARK\n";
    std::cout << "  pairs per scenario : " << num_pairs
              << "  |  warm-up : " << warmup << "\n";
    std::cout << "  p99.9 reliable above ~1000 samples; raise num_pairs\n";
    print_separator('=', 60);
    std::cout << "\n";

    // -----------------------------------------------------------------------
    // FrameSynchronizer scenarios
    // -----------------------------------------------------------------------
    // name | base_interval_ms | left_jitter | right_jitter | shuffle
    //      | one_sided_lag | burst_gap_every
    const std::vector<SyncScenario> sync_scenarios = {
        // Perfect 30 fps, zero jitter — establishes baseline
        {"30 fps | zero jitter | in-order",       33, 0,  0,  false, false, 0},

        // Realistic camera: small timing variation on both sides
        {"30 fps | ±5 ms jitter | in-order",      33, 5,  5,  false, false, 0},

        // Near-tolerance jitter: diff can reach 2×12 = 24 ms > MATCH_TOLERANCE_MS
        // This will exercise eviction logic
        {"30 fps | ±12 ms jitter | in-order",     33, 12, 12, false, false, 0},

        // Right camera consistently lagging by half the match tolerance
        {"30 fps | right lags 7 ms | in-order",   33, 2,  2,  false, true,  0},

        // Bursty network: 200 ms gap injected every 50 pairs
        {"30 fps | burst gap /50 | in-order",     33, 3,  3,  false, false, 50},

        // Unsorted delivery — current production scenario (sort commented out)
        {"30 fps | ±5 ms jitter | shuffled",      33, 5,  5,  true,  false, 0},

        // 60 fps stress test with moderate jitter
        {"60 fps | ±3 ms jitter | in-order",      17, 3,  3,  false, false, 0},

        // 120 fps high-throughput ingestion
        {"120 fps | ±2 ms jitter | in-order",      8, 2,  2,  false, false, 0},
    };

    print_separator('=', 60);
    std::cout << "  FRAME SYNCHRONIZER\n";
    std::cout << "  MATCH_TOLERANCE_MS = "
              << FrameSynchronizer::MATCH_TOLERANCE_MS << " ms  |  "
              << "STALE_THRESHOLD_MS = "
              << FrameSynchronizer::STALE_THRESHOLD_MS << " ms\n";
    print_separator('=', 60);

    for (const auto& sc : sync_scenarios) {
        std::cout << "\n[" << sc.name << "]\n";
        Stats s = bench_synchronizer(sc, num_pairs, warmup);
        print_stats(s);
    }

    // -----------------------------------------------------------------------
    // ProcessingStage scenarios
    // -----------------------------------------------------------------------
    // Tested at three resolutions representative of production stereo cameras:
    //   942×489  — test dataset (actual pipeline input)
    //   1280×720 — typical embedded stereo camera
    //   1920×1080 — high-resolution stereo rig
    const std::vector<ProcScenario> proc_scenarios = {
        // --- 942×489 (test data resolution) ---
        {"942×489  | workers=1  strips=1  (baseline)",  1, 1, 942,  489},
        {"942×489  | workers=4  strips=4  (default)",   4, 4, 942,  489},
        {"942×489  | workers=8  strips=4",              8, 4, 942,  489},
        {"942×489  | workers=4  strips=8",              4, 8, 942,  489},
        {"942×489  | workers=4  strips=1  (no intra)",  4, 1, 942,  489},

        // --- 1280×720 ---
        {"1280×720 | workers=1  strips=1  (baseline)",  1, 1, 1280, 720},
        {"1280×720 | workers=4  strips=4  (default)",   4, 4, 1280, 720},
        {"1280×720 | workers=8  strips=8",              8, 8, 1280, 720},

        // --- 1920×1080 ---
        {"1920×1080| workers=1  strips=1  (baseline)",  1, 1, 1920, 1080},
        {"1920×1080| workers=4  strips=4  (default)",   4, 4, 1920, 1080},
        {"1920×1080| workers=8  strips=8",              8, 8, 1920, 1080},
        {"1920×1080| workers=8  strips=16",             8, 16,1920, 1080},
    };

    std::cout << "\n";
    print_separator('=', 60);
    std::cout << "  PROCESSING STAGE  (2×2 downsample)\n";
    print_separator('=', 60);

    for (const auto& sc : proc_scenarios) {
        std::cout << "\n[" << sc.name << "]\n";
        Stats s = bench_processing(sc, num_pairs, warmup);
        print_stats(s);
    }

    std::cout << "\n";
    print_separator('=', 60);
    std::cout << "  BENCHMARK COMPLETE\n";
    print_separator('=', 60);
    std::cout << "\n";
    return 0;
}

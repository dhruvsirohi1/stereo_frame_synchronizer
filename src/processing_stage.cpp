#include "processing_stage.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>

static bool verbose_logging() {
    static bool v = (std::getenv("STEREO_VERBOSE") != nullptr &&
                     std::string(std::getenv("STEREO_VERBOSE")) == "1");
    return v;
}

// ---------------------------------------------------------------------------
// SIMD headers — included only when the corresponding feature is compiled in
// ---------------------------------------------------------------------------
#if defined(HAVE_AVX2)
#  include <immintrin.h>   // AVX2 (implies SSE2)
#elif defined(HAVE_SSE2)
#  include <emmintrin.h>   // SSE2
#elif defined(HAVE_NEON)
#  include <arm_neon.h>    // ARM NEON
#endif

// ---------------------------------------------------------------------------
// SIMD dispatch helpers
// ---------------------------------------------------------------------------

// Returns true if SIMD is compiled in AND the STEREO_SIMD env var is not "0".
// Evaluated once on first call; result is cached in a static local.
static bool use_simd() {
    static const bool enabled = []() {
        const char* env = std::getenv("STEREO_SIMD");
        if (env && std::string(env) == "0") return false;
#if defined(HAVE_AVX2) || defined(HAVE_SSE2) || defined(HAVE_NEON)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

static const char* simd_path_name() {
#if defined(HAVE_AVX2)
    return use_simd() ? "AVX2" : "scalar (SIMD disabled via STEREO_SIMD=0)";
#elif defined(HAVE_SSE2)
    return use_simd() ? "SSE2" : "scalar (SIMD disabled via STEREO_SIMD=0)";
#elif defined(HAVE_NEON)
    return use_simd() ? "NEON" : "scalar (SIMD disabled via STEREO_SIMD=0)";
#else
    return "scalar (no SIMD compiled in)";
#endif
}

// ---------------------------------------------------------------------------
// Scalar implementation
// ---------------------------------------------------------------------------

static void downsample_rows_scalar(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int /*dst_h*/,
    int row_start, int row_end)
{
    for (int y = row_start; y < row_end; ++y) {
        const uint8_t* row0 = src + (2 * y)     * src_w;
        const uint8_t* row1 = src + (2 * y + 1) * src_w;
        uint8_t*       out  = dst + y * dst_w;
        for (int x = 0; x < dst_w; ++x) {
            uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                           static_cast<uint32_t>(row0[2*x + 1]) +
                           static_cast<uint32_t>(row1[2*x    ]) +
                           static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}

// ---------------------------------------------------------------------------
// SSE2 implementation — 8 output pixels per iteration
// ---------------------------------------------------------------------------
#if defined(HAVE_SSE2) || defined(HAVE_AVX2)
static void downsample_rows_sse2(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int /*dst_h*/,
    int row_start, int row_end)
{
    const __m128i mask = _mm_set1_epi16(0x00FF);

    for (int y = row_start; y < row_end; ++y) {
        const uint8_t* row0 = src + (2 * y)     * src_w;
        const uint8_t* row1 = src + (2 * y + 1) * src_w;
        uint8_t*       out  = dst + y * dst_w;

        int x = 0;
        for (; x + 8 <= dst_w; x += 8) {
            // Load 16 input bytes from each row (covers 8 output pixels)
            __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + 2*x));
            __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + 2*x));

            // Split interleaved even/odd bytes into uint16 lanes
            __m128i r0e = _mm_and_si128(r0, mask);       // [p0, p2, p4, ...] as u16
            __m128i r0o = _mm_srli_epi16(r0, 8);         // [p1, p3, p5, ...] as u16
            __m128i r1e = _mm_and_si128(r1, mask);
            __m128i r1o = _mm_srli_epi16(r1, 8);

            // Sum all four contributing pixels per output pixel
            __m128i total = _mm_add_epi16(_mm_add_epi16(r0e, r0o),
                                          _mm_add_epi16(r1e, r1o));

            // Divide by 4 and pack 8×u16 → 8×u8
            __m128i avg    = _mm_srli_epi16(total, 2);
            __m128i result = _mm_packus_epi16(avg, avg);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), result);
        }
        // Scalar tail for remaining columns
        for (; x < dst_w; ++x) {
            uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                           static_cast<uint32_t>(row0[2*x + 1]) +
                           static_cast<uint32_t>(row1[2*x    ]) +
                           static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // HAVE_SSE2 || HAVE_AVX2

// ---------------------------------------------------------------------------
// AVX2 implementation — 16 output pixels per iteration
// ---------------------------------------------------------------------------
#if defined(HAVE_AVX2)
static void downsample_rows_avx2(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int /*dst_h*/,
    int row_start, int row_end)
{
    const __m256i mask = _mm256_set1_epi16(0x00FF);

    for (int y = row_start; y < row_end; ++y) {
        const uint8_t* row0 = src + (2 * y)     * src_w;
        const uint8_t* row1 = src + (2 * y + 1) * src_w;
        uint8_t*       out  = dst + y * dst_w;

        int x = 0;
        for (; x + 16 <= dst_w; x += 16) {
            // Load 32 input bytes from each row (covers 16 output pixels)
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row0 + 2*x));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row1 + 2*x));

            __m256i r0e = _mm256_and_si256(r0, mask);
            __m256i r0o = _mm256_srli_epi16(r0, 8);
            __m256i r1e = _mm256_and_si256(r1, mask);
            __m256i r1o = _mm256_srli_epi16(r1, 8);

            __m256i total = _mm256_add_epi16(_mm256_add_epi16(r0e, r0o),
                                             _mm256_add_epi16(r1e, r1o));
            __m256i avg   = _mm256_srli_epi16(total, 2);

            // Pack 16×u16 → 16×u8.
            // _mm256_packus_epi16 operates per 128-bit lane, producing duplicated
            // halves: [A,A,B,B]. _mm256_permute4x64_epi64 with 0x88 rearranges the
            // 64-bit chunks to [A,B,A,B]; the lower 128 bits give [A,B] = all 16 bytes.
            __m256i packed   = _mm256_packus_epi16(avg, avg);
            __m256i permuted = _mm256_permute4x64_epi64(packed, 0x88);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x),
                             _mm256_castsi256_si128(permuted));
        }
        // Handle remaining columns with SSE2, then scalar
        for (; x + 8 <= dst_w; x += 8) {
            __m128i mask128 = _mm_set1_epi16(0x00FF);
            __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + 2*x));
            __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + 2*x));
            __m128i tot = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(s0, mask128),
                                                       _mm_srli_epi16(s0, 8)),
                                        _mm_add_epi16(_mm_and_si128(s1, mask128),
                                                       _mm_srli_epi16(s1, 8)));
            __m128i res = _mm_packus_epi16(_mm_srli_epi16(tot, 2),
                                           _mm_srli_epi16(tot, 2));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), res);
        }
        for (; x < dst_w; ++x) {
            uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                           static_cast<uint32_t>(row0[2*x + 1]) +
                           static_cast<uint32_t>(row1[2*x    ]) +
                           static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // HAVE_AVX2

// ---------------------------------------------------------------------------
// NEON implementation — 8 output pixels per iteration
// ---------------------------------------------------------------------------
#if defined(HAVE_NEON)
static void downsample_rows_neon(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int /*dst_h*/,
    int row_start, int row_end)
{
    for (int y = row_start; y < row_end; ++y) {
        const uint8_t* row0 = src + (2 * y)     * src_w;
        const uint8_t* row1 = src + (2 * y + 1) * src_w;
        uint8_t*       out  = dst + y * dst_w;

        int x = 0;
        for (; x + 8 <= dst_w; x += 8) {
            // Load 16 bytes from each row
            uint8x16_t r0 = vld1q_u8(row0 + 2*x);
            uint8x16_t r1 = vld1q_u8(row1 + 2*x);

            // Pairwise horizontal add: 16×u8 → 8×u16 (sums adjacent pairs)
            uint16x8_t r0sum = vpaddlq_u8(r0);
            uint16x8_t r1sum = vpaddlq_u8(r1);

            // Add both row contributions and shift right by 2 (÷4)
            uint8x8_t avg = vshrn_n_u16(vaddq_u16(r0sum, r1sum), 2);
            vst1_u8(out + x, avg);
        }
        // Scalar tail
        for (; x < dst_w; ++x) {
            uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                           static_cast<uint32_t>(row0[2*x + 1]) +
                           static_cast<uint32_t>(row1[2*x    ]) +
                           static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // HAVE_NEON

// ---------------------------------------------------------------------------
// Per-pair shared state (lives until the last strip task completes)
// ---------------------------------------------------------------------------

namespace {

struct PairState {
    MatchedPair          pair;
    std::vector<uint8_t> left_out;
    std::vector<uint8_t> right_out;
    std::atomic<int>     strips_remaining{0};
    int left_dst_w{0},   left_dst_h{0};
    int right_dst_w{0},  right_dst_h{0};
    std::function<void(MatchedPair)> on_output;
};

} // namespace

// ---------------------------------------------------------------------------
// Construction / lifecycle
// ---------------------------------------------------------------------------

ProcessingStage::ProcessingStage(OutputCallback on_output,
                                 int num_workers,
                                 int strip_count)
    : on_output_(std::move(on_output)),
      num_workers_(num_workers),
      strip_count_(strip_count) {}

void ProcessingStage::start() {
    workers_.reserve(num_workers_);
    for (int i = 0; i < num_workers_; ++i)
        workers_.emplace_back(&ProcessingStage::worker_run, this);
}

void ProcessingStage::join() {
    for (auto& t : workers_)
        if (t.joinable()) t.join();
}

void ProcessingStage::close() {
    work_queue_.close();
}

// ---------------------------------------------------------------------------
// Downsampling dispatch
// ---------------------------------------------------------------------------

void ProcessingStage::downsample_rows(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int dst_h,
    int row_start, int row_end)
{
    if (use_simd()) {
#if defined(HAVE_AVX2)
        downsample_rows_avx2(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#elif defined(HAVE_SSE2)
        downsample_rows_sse2(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#elif defined(HAVE_NEON)
        downsample_rows_neon(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#else
        downsample_rows_scalar(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#endif
    } else {
        downsample_rows_scalar(src, dst, src_w, dst_w, dst_h, row_start, row_end);
    }
}

// ---------------------------------------------------------------------------
// push(): decompose a pair into strip tasks and enqueue them for the pool
// ---------------------------------------------------------------------------

void ProcessingStage::push(MatchedPair pair) {
    const int left_src_w  = pair.left.width;
    const int left_src_h  = pair.left.height;
    const int left_dst_w  = left_src_w / 2;
    const int left_dst_h  = left_src_h / 2;

    // Fix #5: use each image's own dimensions, not the left image's for both.
    const int right_src_w = pair.right.width;
    const int right_src_h = pair.right.height;
    const int right_dst_w = right_src_w / 2;
    const int right_dst_h = right_src_h / 2;

    // Clamp strip count so we never create empty strips.
    const int left_strips  = std::min(strip_count_, std::max(1, left_dst_h));
    const int right_strips = std::min(strip_count_, std::max(1, right_dst_h));

    auto state = std::make_shared<PairState>();
    state->pair = std::move(pair);
    state->left_out.resize(static_cast<size_t>(left_dst_w)  * left_dst_h);
    state->right_out.resize(static_cast<size_t>(right_dst_w) * right_dst_h);
    state->strips_remaining = left_strips + right_strips;
    state->left_dst_w  = left_dst_w;
    state->left_dst_h  = left_dst_h;
    state->right_dst_w = right_dst_w;
    state->right_dst_h = right_dst_h;
    state->on_output   = on_output_;

    if (Profiler::instance().enabled())
        state->pair.process_start_us = Profiler::now_us();

    // Enqueue strip tasks for one image into the shared work queue.
    // Workers (fix #4) drain this queue directly — no extra threads spawned.
    auto enqueue_strips = [this, &state](
            const uint8_t* src, uint8_t* dst,
            int src_w, int dst_w, int dst_h, int num_strips) {
        const int rows_per_strip = (dst_h + num_strips - 1) / num_strips;
        for (int s = 0; s < num_strips; ++s) {
            const int row_start = s * rows_per_strip;
            const int row_end   = std::min(row_start + rows_per_strip, dst_h);
            work_queue_.push([state, src, dst, src_w, dst_w, dst_h,
                              row_start, row_end]() {
                downsample_rows(src, dst, src_w, dst_w, dst_h, row_start, row_end);
                // The last strip to finish finalises the pair and forwards it.
                if (--state->strips_remaining == 0) {
                    state->pair.left.data    = std::move(state->left_out);
                    state->pair.right.data   = std::move(state->right_out);
                    state->pair.left.width   = state->left_dst_w;
                    state->pair.left.height  = state->left_dst_h;
                    state->pair.right.width  = state->right_dst_w;
                    state->pair.right.height = state->right_dst_h;
                    if (verbose_logging()) {
                        std::cout << "[ProcessingStage] Downsampled pair #"
                                  << state->pair.sequence_id << "\n";
                    }
                    if (Profiler::instance().enabled()) {
                        Profiler::instance().record_processing(
                            0, Profiler::now_us() - state->pair.process_start_us);
                    }
                    state->on_output(std::move(state->pair));
                }
            });
        }
    };

    // Capture raw pointers before enqueueing — state keeps the vectors alive.
    const uint8_t* left_src  = state->pair.left.data.data();
    uint8_t*       left_dst  = state->left_out.data();
    const uint8_t* right_src = state->pair.right.data.data();
    uint8_t*       right_dst = state->right_out.data();

    enqueue_strips(left_src,  left_dst,  left_src_w,  left_dst_w,  left_dst_h,  left_strips);
    enqueue_strips(right_src, right_dst, right_src_w, right_dst_w, right_dst_h, right_strips);
}

// ---------------------------------------------------------------------------
// Worker loop — pops and executes strip tasks from the shared queue
// ---------------------------------------------------------------------------

void ProcessingStage::worker_run() {
    static std::once_flag log_flag;
    std::call_once(log_flag, []() {
        std::cout << "[ProcessingStage] Downsampling path: " << simd_path_name()
                  << "  (set STEREO_SIMD=0 to force scalar)\n";
    });

    std::function<void()> task;
    while (work_queue_.pop(task)) {
        task();
    }
}

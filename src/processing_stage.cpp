#include "processing_stage.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <cstdlib>
#include <future>
#include <iostream>
#include <mutex>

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

void ProcessingStage::push(MatchedPair pair) {
    input_queue_.push(std::move(pair));
}

void ProcessingStage::close() {
    input_queue_.close();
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
// Parallel downsample
// ---------------------------------------------------------------------------

std::vector<uint8_t> ProcessingStage::parallel_downsample(
    const std::vector<uint8_t>& src,
    int src_w, int src_h,
    int num_strips)
{
    const int dst_w = src_w / 2;
    const int dst_h = src_h / 2;
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * dst_h);

    const int rows_per_strip = (dst_h + num_strips - 1) / num_strips;
    std::vector<std::future<void>> futures;
    futures.reserve(num_strips);

    const uint8_t* src_ptr = src.data();
    uint8_t*       dst_ptr = dst.data();

    for (int s = 0; s < num_strips; ++s) {
        int row_start = s * rows_per_strip;
        int row_end   = std::min(row_start + rows_per_strip, dst_h);
        if (row_start >= dst_h) break;

        futures.push_back(std::async(std::launch::async,
            [src_ptr, dst_ptr, src_w, dst_w, dst_h, row_start, row_end]() {
                downsample_rows(src_ptr, dst_ptr,
                                src_w, dst_w, dst_h,
                                row_start, row_end);
            }));
    }

    for (auto& f : futures) f.get();
    return dst;
}

// ---------------------------------------------------------------------------
// Worker loop
// ---------------------------------------------------------------------------

void ProcessingStage::worker_run() {
    // Log the active downsampling path once across all worker threads.
    static std::once_flag log_flag;
    std::call_once(log_flag, []() {
        std::cout << "[ProcessingStage] Downsampling path: " << simd_path_name()
                  << "  (set STEREO_SIMD=0 to force scalar)\n";
    });

    MatchedPair pair;
    while (input_queue_.pop(pair)) {
        Profiler& prof        = Profiler::instance();
        const size_t  qdepth  = input_queue_.size();
        const int64_t t_start = prof.enabled() ? Profiler::now_us() : 0;
        if (prof.enabled()) pair.process_start_us = t_start;

        const int src_w = pair.left.width;
        const int src_h = pair.left.height;
        const int out_w = src_w / 2;
        const int out_h = src_h / 2;

        auto left_future = std::async(std::launch::async, [&]() {
            return parallel_downsample(pair.left.data,  src_w, src_h, strip_count_);
        });
        auto right_future = std::async(std::launch::async, [&]() {
            return parallel_downsample(pair.right.data, src_w, src_h, strip_count_);
        });

        pair.left.data  = left_future.get();
        pair.right.data = right_future.get();

        pair.left.width   = out_w;  pair.left.height  = out_h;
        pair.right.width  = out_w;  pair.right.height = out_h;

        if (verbose_logging()) {
            std::cout << "[ProcessingStage] Downsampled pair #" << pair.sequence_id
                      << "  " << src_w << "x" << src_h
                      << " -> " << out_w << "x" << out_h << "\n";
        }

        if (prof.enabled())
            prof.record_processing(qdepth, Profiler::now_us() - t_start);

        on_output_(std::move(pair));
    }
}

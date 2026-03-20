#include "processing_stage.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <atomic>
#include <memory>

// ---------------------------------------------------------------------------
// SIMD headers — only the relevant one is included
// ---------------------------------------------------------------------------
#if defined(HAVE_AVX2)
#  include <immintrin.h>
#elif defined(HAVE_SSE2)
#  include <emmintrin.h>
#elif defined(HAVE_NEON)
#  include <arm_neon.h>
#endif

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
// Downsampling implementations
//
// Each output pixel is the average of the 2x2 source block at (2x, 2y).
// Only the function that matches the compiled SIMD level is defined; this
// avoids -Wunused-function warnings on every other platform.
// ---------------------------------------------------------------------------

// --- Scalar (no SIMD) -------------------------------------------------------
#if !defined(HAVE_AVX2) && !defined(HAVE_SSE2) && !defined(HAVE_NEON)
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
            const uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                                 static_cast<uint32_t>(row0[2*x + 1]) +
                                 static_cast<uint32_t>(row1[2*x    ]) +
                                 static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // scalar

// --- SSE2 (8 output pixels / iteration) — compiled only without AVX2 -------
#if defined(HAVE_SSE2) && !defined(HAVE_AVX2)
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
            __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + 2*x));
            __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + 2*x));
            // Split interleaved even/odd bytes into uint16 lanes, sum, divide by 4.
            __m128i total = _mm_add_epi16(
                _mm_add_epi16(_mm_and_si128(r0, mask), _mm_srli_epi16(r0, 8)),
                _mm_add_epi16(_mm_and_si128(r1, mask), _mm_srli_epi16(r1, 8)));
            __m128i result = _mm_packus_epi16(_mm_srli_epi16(total, 2),
                                              _mm_srli_epi16(total, 2));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), result);
        }
        for (; x < dst_w; ++x) {
            const uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                                 static_cast<uint32_t>(row0[2*x + 1]) +
                                 static_cast<uint32_t>(row1[2*x    ]) +
                                 static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // SSE2

// --- AVX2 (16 output pixels / iteration) ------------------------------------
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
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row0 + 2*x));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row1 + 2*x));
            __m256i total = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_and_si256(r0, mask), _mm256_srli_epi16(r0, 8)),
                _mm256_add_epi16(_mm256_and_si256(r1, mask), _mm256_srli_epi16(r1, 8)));
            __m256i avg = _mm256_srli_epi16(total, 2);
            // packus operates per 128-bit lane giving [A,A,B,B];
            // permute4x64(0x88) rearranges to [A,B,...] so the low 128 bits hold all 16 bytes.
            __m256i packed   = _mm256_packus_epi16(avg, avg);
            __m256i permuted = _mm256_permute4x64_epi64(packed, 0x88);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x),
                             _mm256_castsi256_si128(permuted));
        }
        // SSE2 tail (8 pixels)
        for (; x + 8 <= dst_w; x += 8) {
            __m128i mask128 = _mm_set1_epi16(0x00FF);
            __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + 2*x));
            __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + 2*x));
            __m128i tot = _mm_add_epi16(
                _mm_add_epi16(_mm_and_si128(s0, mask128), _mm_srli_epi16(s0, 8)),
                _mm_add_epi16(_mm_and_si128(s1, mask128), _mm_srli_epi16(s1, 8)));
            __m128i res = _mm_packus_epi16(_mm_srli_epi16(tot, 2), _mm_srli_epi16(tot, 2));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), res);
        }
        // Scalar tail
        for (; x < dst_w; ++x) {
            const uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                                 static_cast<uint32_t>(row0[2*x + 1]) +
                                 static_cast<uint32_t>(row1[2*x    ]) +
                                 static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // AVX2

// --- NEON (8 output pixels / iteration) -------------------------------------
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
            uint8x16_t r0 = vld1q_u8(row0 + 2*x);
            uint8x16_t r1 = vld1q_u8(row1 + 2*x);
            // Pairwise horizontal add: 16xu8 -> 8xu16, then add rows and shift right by 2.
            uint16x8_t sum = vaddq_u16(vpaddlq_u8(r0), vpaddlq_u8(r1));
            vst1_u8(out + x, vshrn_n_u16(sum, 2));
        }
        for (; x < dst_w; ++x) {
            const uint32_t sum = static_cast<uint32_t>(row0[2*x    ]) +
                                 static_cast<uint32_t>(row0[2*x + 1]) +
                                 static_cast<uint32_t>(row1[2*x    ]) +
                                 static_cast<uint32_t>(row1[2*x + 1]);
            out[x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}
#endif  // NEON

// ---------------------------------------------------------------------------
// Dispatch — routes to the best available implementation at compile time
// ---------------------------------------------------------------------------

// static
void ProcessingStage::downsample_rows(
    const uint8_t* src, uint8_t* dst,
    int src_w, int dst_w, int dst_h,
    int row_start, int row_end)
{
#if defined(HAVE_AVX2)
    downsample_rows_avx2(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#elif defined(HAVE_SSE2)
    downsample_rows_sse2(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#elif defined(HAVE_NEON)
    downsample_rows_neon(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#else
    downsample_rows_scalar(src, dst, src_w, dst_w, dst_h, row_start, row_end);
#endif
}

// ---------------------------------------------------------------------------
// Per-pair shared state
// ---------------------------------------------------------------------------

namespace {

struct PairState {
    MatchedPair          pair;
    std::vector<uint8_t> left_out;
    std::vector<uint8_t> right_out;
    std::atomic<int>     strips_remaining{0};
    int left_dst_w{0},  left_dst_h{0};
    int right_dst_w{0}, right_dst_h{0};
    std::function<void(MatchedPair)> on_output;
};

} // namespace

// ---------------------------------------------------------------------------
// push(): decompose a pair into strip tasks and enqueue them
// ---------------------------------------------------------------------------

void ProcessingStage::push(MatchedPair pair) {
    const int left_dst_w  = pair.left.width  / 2;
    const int left_dst_h  = pair.left.height / 2;
    const int right_dst_w = pair.right.width  / 2;
    const int right_dst_h = pair.right.height / 2;

    // Clamp strip count so no strip covers zero rows.
    const int left_strips  = std::min(strip_count_, std::max(1, left_dst_h));
    const int right_strips = std::min(strip_count_, std::max(1, right_dst_h));

    auto state = std::make_shared<PairState>();
    state->pair      = std::move(pair);
    state->pair.process_start_us = Profiler::now_us();
    state->left_out.resize(static_cast<size_t>(left_dst_w)  * left_dst_h);
    state->right_out.resize(static_cast<size_t>(right_dst_w) * right_dst_h);
    state->strips_remaining = left_strips + right_strips;
    state->left_dst_w  = left_dst_w;
    state->left_dst_h  = left_dst_h;
    state->right_dst_w = right_dst_w;
    state->right_dst_h = right_dst_h;
    state->on_output   = on_output_;

    // Capture raw pointers before enqueueing tasks — state keeps vectors alive.
    const uint8_t* left_src  = state->pair.left.data.data();
    uint8_t*       left_dst  = state->left_out.data();
    const uint8_t* right_src = state->pair.right.data.data();
    uint8_t*       right_dst = state->right_out.data();
    const int left_src_w  = state->pair.left.width;
    const int right_src_w = state->pair.right.width;

    auto enqueue_strips = [this, &state](
            const uint8_t* src, uint8_t* dst,
            int src_w, int dst_w, int dst_h, int num_strips) {
        const int rows_per_strip = (dst_h + num_strips - 1) / num_strips;
        for (int s = 0; s < num_strips; ++s) {
            const int row_start = s * rows_per_strip;
            const int row_end   = std::min(row_start + rows_per_strip, dst_h);
            work_queue_.push([state, src, dst, src_w, dst_w, dst_h, row_start, row_end]() {
                downsample_rows(src, dst, src_w, dst_w, dst_h, row_start, row_end);
                // The last strip to finish replaces the frame data and forwards the pair.
                if (--state->strips_remaining == 0) {
                    Profiler::instance().record_processing(
                        state->pair.sequence_id,
                        Profiler::now_us() - state->pair.process_start_us);
                    state->pair.left.data    = std::move(state->left_out);
                    state->pair.right.data   = std::move(state->right_out);
                    state->pair.left.width   = state->left_dst_w;
                    state->pair.left.height  = state->left_dst_h;
                    state->pair.right.width  = state->right_dst_w;
                    state->pair.right.height = state->right_dst_h;
                    state->on_output(std::move(state->pair));
                }
            });
        }
    };

    enqueue_strips(left_src,  left_dst,  left_src_w,  left_dst_w,  left_dst_h,  left_strips);
    enqueue_strips(right_src, right_dst, right_src_w, right_dst_w, right_dst_h, right_strips);
}

// ---------------------------------------------------------------------------
// Worker loop
// ---------------------------------------------------------------------------

void ProcessingStage::worker_run() {
    std::function<void()> task;
    while (work_queue_.pop(task)) task();
}

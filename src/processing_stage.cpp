#include "processing_stage.hpp"
#include "profiler.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>

// ---------------------------------------------------------------------------
// SIMD headers — included only when the relevant flag is defined by CMake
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

ProcessingStage::ProcessingStage(OutputCallback on_output, unsigned num_workers)
    : on_output_(std::move(on_output))
    , num_workers_(num_workers == 0
                       ? std::max(1u, std::thread::hardware_concurrency())
                       : num_workers) {}

void ProcessingStage::start() {
    strip_pool_.reserve(num_workers_);
    for (unsigned i = 0; i < num_workers_; ++i)
        strip_pool_.emplace_back(&ProcessingStage::strip_worker_run, this);
    dispatcher_ = std::thread(&ProcessingStage::dispatcher_run, this);
}

void ProcessingStage::close() { queue_.close(); }

void ProcessingStage::join() {
    if (dispatcher_.joinable()) dispatcher_.join();
    strip_queue_.close();
    for (auto& t : strip_pool_)
        if (t.joinable()) t.join();
}

void ProcessingStage::push(MatchedPair pair) {
    pair.process_start_us = Profiler::now_us();
    queue_.push(std::move(pair));
}

// ---------------------------------------------------------------------------
// Strip worker — pulls jobs from strip_queue_ and executes them
// ---------------------------------------------------------------------------

void ProcessingStage::strip_worker_run() {
    std::function<void()> job;
    while (strip_queue_.pop(job)) job();
}

// ---------------------------------------------------------------------------
// Dispatcher — one pair at a time, N strips in parallel
// ---------------------------------------------------------------------------

void ProcessingStage::dispatcher_run() {
    MatchedPair pair;
    while (queue_.pop(pair)) {
        const int ldw = pair.left.width  / 2;
        const int ldh = pair.left.height / 2;
        const int rdw = pair.right.width  / 2;
        const int rdh = pair.right.height / 2;

        std::vector<uint8_t> lout(ldw * ldh);
        std::vector<uint8_t> rout(rdw * rdh);

        // Capture pointers/values by copy so lambdas don't race on pair.
        const uint8_t* lsrc = pair.left.data.data();
        const uint8_t* rsrc = pair.right.data.data();
        uint8_t*       ldst = lout.data();
        uint8_t*       rdst = rout.data();
        const int      lw   = pair.left.width;
        const int      rw   = pair.right.width;

        // Wait mechanism: atomic counter decremented by each strip worker.
        std::atomic<unsigned> remaining{num_workers_};
        std::mutex            done_mu;
        std::condition_variable done_cv;

        for (unsigned i = 0; i < num_workers_; ++i) {
            // Divide destination rows evenly across workers.
            const int ly0 = (static_cast<int>(i)     * ldh) / static_cast<int>(num_workers_);
            const int ly1 = (static_cast<int>(i + 1) * ldh) / static_cast<int>(num_workers_);
            const int ry0 = (static_cast<int>(i)     * rdh) / static_cast<int>(num_workers_);
            const int ry1 = (static_cast<int>(i + 1) * rdh) / static_cast<int>(num_workers_);

            strip_queue_.push([=, &remaining, &done_mu, &done_cv]() {
                downsample_strip(lsrc, ldst, lw, ldw, ly0, ly1 - ly0);
                downsample_strip(rsrc, rdst, rw, rdw, ry0, ry1 - ry0);
                if (remaining.fetch_sub(1u) == 1u) {
                    std::lock_guard<std::mutex> lk(done_mu);
                    done_cv.notify_one();
                }
            });
        }

        {
            std::unique_lock<std::mutex> lk(done_mu);
            done_cv.wait(lk, [&]{ return remaining.load() == 0u; });
        }

        pair.left.data   = std::move(lout);
        pair.left.width  = ldw;
        pair.left.height = ldh;
        pair.right.data  = std::move(rout);
        pair.right.width  = rdw;
        pair.right.height = rdh;

        Profiler::instance().record_processing(
            pair.sequence_id, Profiler::now_us() - pair.process_start_us);

        on_output_(std::move(pair));
    }
}

// ---------------------------------------------------------------------------
// downsample_strip — SIMD dispatch
// ---------------------------------------------------------------------------

#if defined(HAVE_AVX2)

// AVX2: 16 output pixels per iteration.
// _mm256_maddubs_epi16(v, ones) sums adjacent uint8 pairs → int16.
void ProcessingStage::downsample_strip(const uint8_t* src, uint8_t* dst,
                                       int src_w, int dst_w,
                                       int y_start, int y_rows) {
    const __m256i ones = _mm256_set1_epi8(1);
    for (int y = y_start; y < y_start + y_rows; ++y) {
        const uint8_t* r0  = src + (2 * y)     * src_w;
        const uint8_t* r1  = src + (2 * y + 1) * src_w;
        uint8_t*       out = dst + y * dst_w;
        int x = 0;
        for (; x + 16 <= dst_w; x += 16) {
            __m256i v0  = _mm256_loadu_si256((const __m256i*)(r0 + 2 * x));
            __m256i v1  = _mm256_loadu_si256((const __m256i*)(r1 + 2 * x));
            // Pairwise horizontal add → int16 sums of adjacent bytes
            __m256i s0  = _mm256_maddubs_epi16(v0, ones);
            __m256i s1  = _mm256_maddubs_epi16(v1, ones);
            __m256i sum = _mm256_add_epi16(s0, s1);
            __m256i avg = _mm256_srli_epi16(sum, 2);
            // Pack int16 → uint8; permute to bring valid bytes to low 128 bits
            __m256i pk  = _mm256_packus_epi16(avg, _mm256_setzero_si256());
            pk          = _mm256_permute4x64_epi64(pk, 0x88);  // lanes [0,2,0,2]
            _mm_storeu_si128((__m128i*)(out + x), _mm256_castsi256_si128(pk));
        }
        for (; x < dst_w; ++x)
            out[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(r0[2*x    ]) +
                 static_cast<uint32_t>(r0[2*x + 1]) +
                 static_cast<uint32_t>(r1[2*x    ]) +
                 static_cast<uint32_t>(r1[2*x + 1])) >> 2);
    }
}

#elif defined(HAVE_SSE2)

// SSE2: 8 output pixels per iteration.
void ProcessingStage::downsample_strip(const uint8_t* src, uint8_t* dst,
                                       int src_w, int dst_w,
                                       int y_start, int y_rows) {
    const __m128i mask = _mm_set1_epi16(0x00FF);
    for (int y = y_start; y < y_start + y_rows; ++y) {
        const uint8_t* r0  = src + (2 * y)     * src_w;
        const uint8_t* r1  = src + (2 * y + 1) * src_w;
        uint8_t*       out = dst + y * dst_w;
        int x = 0;
        for (; x + 8 <= dst_w; x += 8) {
            __m128i v0    = _mm_loadu_si128((const __m128i*)(r0 + 2 * x));
            __m128i v1    = _mm_loadu_si128((const __m128i*)(r1 + 2 * x));
            // Extract even bytes (low byte of each int16) and odd bytes (high byte)
            __m128i e0    = _mm_and_si128(v0, mask);
            __m128i o0    = _mm_srli_epi16(v0, 8);
            __m128i e1    = _mm_and_si128(v1, mask);
            __m128i o1    = _mm_srli_epi16(v1, 8);
            __m128i sum   = _mm_add_epi16(_mm_add_epi16(e0, o0),
                                          _mm_add_epi16(e1, o1));
            __m128i avg   = _mm_srli_epi16(sum, 2);
            __m128i pk    = _mm_packus_epi16(avg, _mm_setzero_si128());
            _mm_storel_epi64((__m128i*)(out + x), pk);
        }
        for (; x < dst_w; ++x)
            out[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(r0[2*x    ]) +
                 static_cast<uint32_t>(r0[2*x + 1]) +
                 static_cast<uint32_t>(r1[2*x    ]) +
                 static_cast<uint32_t>(r1[2*x + 1])) >> 2);
    }
}

#elif defined(HAVE_NEON)

// NEON: 8 output pixels per iteration.
// vpaddlq_u8: pairwise widening add → uint16x8, one instruction per row.
void ProcessingStage::downsample_strip(const uint8_t* src, uint8_t* dst,
                                       int src_w, int dst_w,
                                       int y_start, int y_rows) {
    for (int y = y_start; y < y_start + y_rows; ++y) {
        const uint8_t* r0  = src + (2 * y)     * src_w;
        const uint8_t* r1  = src + (2 * y + 1) * src_w;
        uint8_t*       out = dst + y * dst_w;
        int x = 0;
        for (; x + 8 <= dst_w; x += 8) {
            uint8x16_t v0  = vld1q_u8(r0 + 2 * x);
            uint8x16_t v1  = vld1q_u8(r1 + 2 * x);
            uint16x8_t s0  = vpaddlq_u8(v0);   // pairwise long add: [a0+a1, a2+a3, ...]
            uint16x8_t s1  = vpaddlq_u8(v1);
            uint16x8_t sum = vaddq_u16(s0, s1);
            uint8x8_t  res = vshrn_n_u16(sum, 2);
            vst1_u8(out + x, res);
        }
        for (; x < dst_w; ++x)
            out[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(r0[2*x    ]) +
                 static_cast<uint32_t>(r0[2*x + 1]) +
                 static_cast<uint32_t>(r1[2*x    ]) +
                 static_cast<uint32_t>(r1[2*x + 1])) >> 2);
    }
}

#else

// Scalar fallback
void ProcessingStage::downsample_strip(const uint8_t* src, uint8_t* dst,
                                       int src_w, int dst_w,
                                       int y_start, int y_rows) {
    for (int y = y_start; y < y_start + y_rows; ++y) {
        const uint8_t* r0  = src + (2 * y)     * src_w;
        const uint8_t* r1  = src + (2 * y + 1) * src_w;
        uint8_t*       out = dst + y * dst_w;
        for (int x = 0; x < dst_w; ++x)
            out[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(r0[2*x    ]) +
                 static_cast<uint32_t>(r0[2*x + 1]) +
                 static_cast<uint32_t>(r1[2*x    ]) +
                 static_cast<uint32_t>(r1[2*x + 1])) >> 2);
    }
}

#endif

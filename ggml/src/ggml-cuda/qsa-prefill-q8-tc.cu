// Clean-room Ampere (sm_86) INT8 Tensor-Core (m16n8k32.s8) prefill & DP4A decode
// QSA sparse attention indexer for Q8_0 and Q4_0 block-32 keys (d=128, 4 blocks/key),
// with optional orthogonal 128-point Walsh-Hadamard transform (WHT-128).
//
// Kill switches: GGML_CUDA_QSA_Q8_TC=0 (disables both Q8_0 and Q4_0), GGML_CUDA_QSA_Q4_TC=0 (Q4_0 only).
// GGML_CUDA_QSA_PREFILL_FAST=0 sends Q8_0 prefill back to qsa_prefill_q8_tc_kernel (same scores, slower).
// Ablation knob: GGML_CUDA_QSA_Q8_TC_SINGLE=1 uses 1-pass int8 Q instead of split-INT8 Q (default 0).

#include "qsa-prefill-q8-tc.cuh"
#include "nano-qsa-imma.cuh"
#include "topk-block-max.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static bool q8tc_env_is_off(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && *end == '\0' && v == 0;
}

static bool q8tc_single_pass_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q8_TC_SINGLE");
        return e != nullptr && e[0] != '\0' && !q8tc_env_is_off(e);
    }();
    return on;
}

// Read at each launch, for A/B tests.
[[maybe_unused]] static bool qsa_prefill_fast_enabled() {
    return !q8tc_env_is_off(std::getenv("GGML_CUDA_QSA_PREFILL_FAST"));
}

static std::atomic<uint64_t> g_qsa_prefill_fast_launches{0};

} // namespace

uint64_t ggml_cuda_qsa_prefill_fast_launches() {
    return g_qsa_prefill_fast_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_qsa_q8_tc_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q8_TC");
        return !q8tc_env_is_off(e);
    }();
    return on;
}

bool ggml_cuda_qsa_q4_tc_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q4_TC");
        return ggml_cuda_qsa_q8_tc_enabled() && !q8tc_env_is_off(e);
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_qsa_q8_tc_supports_rot(int, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_prefill_q8_tc_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context &, ggml_tensor *, ggml_type, const char *, size_t, size_t, const int32_t *, bool) {
    return false;
}

bool ggml_cuda_qsa_wht128_rotate_supported(int, const ggml_tensor *) {
    return false;
}

#else // NVIDIA CUDA

namespace {

constexpr float Q8TC_INV_SQRT128 = 0.08838834764831844f; // 1 / sqrt(128)
constexpr float Q8TC_INV_254     = 1.0f / 254.0f;

[[maybe_unused]] static __device__ __forceinline__ float q8tc_mask_val(const half * m_row, const int64_t i_kv, const bool mrange) {
    if (mrange) {
        const int32_t * r = (const int32_t *) m_row;
        return (i_kv >= (int64_t) r[0] && i_kv < (int64_t) r[1]) ? 0.0f : -INFINITY;
    }
    return __half2float(m_row[i_kv]);
}

static __device__ __forceinline__ float q8tc_add_mask(const float score, const float mask) {
    return mask == -INFINITY ? mask : score + mask;
}

static __device__ __forceinline__ uint32_t q8tc_pack_s8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t) (uint8_t) b0) |
           (((uint32_t) (uint8_t) b1) << 8) |
           (((uint32_t) (uint8_t) b2) << 16) |
           (((uint32_t) (uint8_t) b3) << 24);
}

static __device__ __forceinline__ int q8tc_dp4a(const int a, const int b, const int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t a0 = (int8_t) (a & 0xff);
    const int8_t a1 = (int8_t) ((a >> 8) & 0xff);
    const int8_t a2 = (int8_t) ((a >> 16) & 0xff);
    const int8_t a3 = (int8_t) ((a >> 24) & 0xff);
    const int8_t b0 = (int8_t) (b & 0xff);
    const int8_t b1 = (int8_t) ((b >> 8) & 0xff);
    const int8_t b2 = (int8_t) ((b >> 16) & 0xff);
    const int8_t b3 = (int8_t) ((b >> 24) & 0xff);
    return c + (int) a0 * (int) b0 + (int) a1 * (int) b1 + (int) a2 * (int) b2 + (int) a3 * (int) b3;
#endif
}

[[maybe_unused]] static __device__ __forceinline__ void q8tc_mma_s8_zero(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// In-register 128-point orthonormal Sylvester Walsh-Hadamard transform across 32 lanes (4 floats/lane).
static __device__ __forceinline__ void q8tc_wht128_warp(float4 & v, const int lane) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v.x = a0 + a2;
    v.y = a1 + a3;
    v.z = a0 - a2;
    v.w = a1 - a3;

#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const bool  hi = (lane & off) != 0;
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, off);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, off);
        const float oz = __shfl_xor_sync(0xffffffffu, v.z, off);
        const float ow = __shfl_xor_sync(0xffffffffu, v.w, off);
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
        v.z = hi ? (oz - v.z) : (v.z + oz);
        v.w = hi ? (ow - v.w) : (v.w + ow);
    }

    v.x *= Q8TC_INV_SQRT128;
    v.y *= Q8TC_INV_SQRT128;
    v.z *= Q8TC_INV_SQRT128;
    v.w *= Q8TC_INV_SQRT128;
}

// Quantize a 128-element query row held across 32 warp lanes (4 floats/lane) into 4 block-32 split-INT8 blocks.
// Returns true if any element is non-finite or idq overflows (e.g. subnormal amax).
template <bool SINGLE_PASS>
static __device__ __forceinline__ bool q8tc_quant_q_row_warp(
        const float4 v,
        const int    lane,
        uint32_t &   qhi_word,
        uint32_t &   qlo_word,
        float    &   dq_block) {
    // Explicit finiteness check BEFORE fmaxf because fmaxf(NaN, finite) returns finite.
    bool nf = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 4) != 0);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 2) != 0);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 1) != 0);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float dq  = amax * (1.0f / 127.0f);
    const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    if (nf || !isfinite(amax) || !isfinite(idq)) {
        dq_block = 0.0f;
        qhi_word = 0u;
        qlo_word = 0u;
        return true;
    }

    dq_block = dq;

    auto qelem = [&](const float val, int8_t & hi, int8_t & lo) {
        const float qf = val * idq;
        int ih = __float2int_rn(qf);
        ih = ih > 127 ? 127 : (ih < -127 ? -127 : ih);
        hi = (int8_t) ih;
        if constexpr (!SINGLE_PASS) {
            const float rem = qf - (float) ih;
            int il = __float2int_rn(rem * 254.0f);
            il = il > 127 ? 127 : (il < -127 ? -127 : il);
            lo = (int8_t) il;
        } else {
            lo = 0;
        }
    };

    int8_t h0, h1, h2, h3, l0, l1, l2, l3;
    qelem(v.x, h0, l0);
    qelem(v.y, h1, l1);
    qelem(v.z, h2, l2);
    qelem(v.w, h3, l3);
    qhi_word = q8tc_pack_s8x4(h0, h1, h2, h3);
    qlo_word = q8tc_pack_s8x4(l0, l1, l2, l3);
    return false;
}

// Split raw u32 load and warp-shuffle unpack so callers can batch multiple Q8_0 row loads in flight (MLP).
template <bool STREAMING_LDCS>
static __device__ __forceinline__ void q8tc_fetch_q8_row_raw(
        const uint32_t * __restrict__ row_u32,
        const int                     lane,
        uint32_t &                    u,
        uint32_t &                    u_tail) {
    u_tail = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (STREAMING_LDCS) {
        u = __ldcs(row_u32 + lane);
        if (lane >= 30) {
            u_tail = __ldcs(row_u32 + lane + 2);
        }
    } else {
        u = row_u32[lane];
        if (lane >= 30) {
            u_tail = row_u32[lane + 2];
        }
    }
#else
    u = row_u32[lane];
    if (lane >= 30) {
        u_tail = row_u32[lane + 2];
    }
#endif
}

static __device__ __forceinline__ bool q8tc_unpack_q8_row_warp(
        const uint32_t u,
        const uint32_t u_tail,
        const int      lane,
        uint32_t &     k_word,
        float    &     dk) {
    const uint32_t u_p1 = __shfl_down_sync(0xffffffffu, u, 1);
    const uint32_t u_s2 = __shfl_down_sync(0xffffffffu, u, 2);
    const uint32_t u_p2 = (lane < 30) ? u_s2 : u_tail;

    if (lane < 8) {
        k_word = __funnelshift_r(u, u_p1, 16);
    } else if (lane < 16) {
        k_word = u_p1;
    } else if (lane < 24) {
        k_word = __funnelshift_r(u_p1, u_p2, 16);
    } else {
        k_word = u_p2;
    }

    const int      src_lane = (lane < 8) ? 0 : (lane < 16 ? 8 : (lane < 24 ? 17 : 25));
    const uint32_t sw       = __shfl_sync(0xffffffffu, u, src_lane);
    const uint16_t dh       = (lane & 8) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xffffu);
    half h;
    memcpy(&h, &dh, sizeof(h));
    dk = __half2float(h);
    return !isfinite(dk);
}

// Q4_0 (4 blocks x 18 B = 72 B = 18 u32 words per 128-element key): lanes 0..17 load 18 u32 words;
// warp shuffle + branchless nibble sign-offset unpacks 4 signed int8s in [-8..+7] per lane and 4 fp16 scales.
template <bool STREAMING_LDCS>
static __device__ __forceinline__ void q8tc_fetch_q4_row_raw(
        const uint32_t * __restrict__ row_u32,
        const int                     lane,
        uint32_t &                    u) {
    u = 0u;
    if (lane < 18) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (STREAMING_LDCS) {
            u = __ldcs(row_u32 + lane);
        } else {
            u = row_u32[lane];
        }
#else
        u = row_u32[lane];
#endif
    }
}

static __device__ __forceinline__ bool q8tc_unpack_q4_row_warp(
        const uint32_t u,
        const int      lane,
        uint32_t &     k_word,
        float    &     dk) {
    const int b      = lane >> 3; // 0..3 (block_q4_0 index)
    const int sub    = lane & 7;  // 0..3 low nibbles (elems 0..15), 4..7 high nibbles (elems 16..31)
    const int j      = sub & 3;
    const int base_u = (b >> 1) * 9 + (b & 1) * 5;
    const int src0   = base_u + j;
    const uint32_t w0 = __shfl_sync(0xffffffffu, u, src0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, u, (b & 1) == 0 ? (src0 + 1) : src0);
    const uint32_t q4 = ((b & 1) == 0) ? __funnelshift_r(w0, w1, 16) : w0;
    const uint32_t y  = ((sub & 4) ? (q4 >> 4) : q4) & 0x0f0f0f0fu;
    k_word = (((~y) & 0x08080808u) * 0x1fu) | (y & 0x07070707u);

    const int      d_lane = (b >> 1) * 9 + (b & 1) * 4;
    const uint32_t sw     = __shfl_sync(0xffffffffu, u, d_lane);
    const uint16_t dh     = (b & 1) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xffffu);
    half h;
    memcpy(&h, &dh, sizeof(h));
    dk = __half2float(h);
    return !isfinite(dk);
}

// =================================================================================================
// Part 1: Ampere sm_86 INT8 Tensor-Core Prefill QSA Indexer (n_embd=128, n_head=4, k=Q8_0|Q4_0)
// =================================================================================================
// Tile geometry:
//   T_TILE = 16 tokens -> M_TILE = 64 query rows (token-major, head-minor: r = 4*lt + h)
//   K_SUB  = 64 keys per sub-tile, 2 sub-tiles per CTA (K_CTA = 128 keys) to halve Q quant cost
//   4 warps (128 threads), 2x2 warp tiling -> each warp owns 32x32 (2x4 m16n8k32.s8 tiles per block)
//   4 blocks of k=32 cover d=128 natively (1 m16n8k32.s8 per block for q_hi, 1 for q_lo)
//   SMEM: s_qhi[64][36] + s_qlo[64][36] + s_k[64][36] + scales = ~30.1 KB -> 3 CTAs/SM on sm_86, 0-way bank conflicts
template <ggml_type TYPE_K, bool ROTATE, bool SINGLE_PASS>
static __global__ void __launch_bounds__(128, 3) qsa_prefill_q8_tc_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        const int64_t              n_batch,
        const int64_t              n_kv,
        const size_t               nb1,
        const size_t               nb3,
        const size_t               nbq1,
        const size_t               nbq2,
        const size_t               nbq3,
        const size_t               nbk2,
        const size_t               nbk3,
        const size_t               nbw1,
        const size_t               nbw3,
        const size_t               nbm1,
        const size_t               nbm3,
        const int64_t              nem3,
        const bool                 mrange) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_HEAD   = 4;
    constexpr int N_EMBD   = 128;
    constexpr int T_TILE   = 16;
    constexpr int M_TILE   = T_TILE * N_HEAD; // 64
    constexpr int K_SUB    = 64;
    constexpr int K_PASSES = 2;               // 128 keys/CTA reusing quantized Q in SMEM
    constexpr int K_CTA    = K_SUB * K_PASSES;
    constexpr int S_LD     = 36;              // 32 u32 words + 4 padding -> 0-way bank conflicts on read & write
    constexpr int GROUP_KV = 16;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wr   = (warp & 1) * 32;
    const int wk   = (warp >> 1) * 32;

    const int     n_kv_tiles = (int) gridDim.x;
    const int     group_size = min(GROUP_KV, n_kv_tiles);
    const int64_t n_group    = (int64_t) group_size * (int64_t) gridDim.y;
    const int64_t lin        = (int64_t) blockIdx.x + (int64_t) blockIdx.y * (int64_t) gridDim.x;
    const int     group      = (int) (lin / n_group);
    const int64_t within     = lin % n_group;
    const int     g_kv       = min(group_size, n_kv_tiles - group * group_size);
    const int     kv_tile    = group * group_size + (int) (within % g_kv);
    const int     batch_tile = (int) (within / g_kv);

    const int64_t start_kv_cta = (int64_t) kv_tile * K_CTA;
    const int64_t start_batch  = (int64_t) batch_tile * T_TILE;
    const int     stream       = (int) blockIdx.z;

    __shared__ __align__(16) uint32_t s_qhi[M_TILE][S_LD];
    __shared__ __align__(16) uint32_t s_qlo[SINGLE_PASS ? 1 : M_TILE][SINGLE_PASS ? 1 : S_LD];
    __shared__ __align__(16) uint32_t s_k[K_SUB][S_LD];
    __shared__ float    s_dq[M_TILE][4];
    __shared__ float    s_dk[K_SUB][4];
    __shared__ float    s_w[T_TILE][N_HEAD];
    __shared__ int32_t  s_lo[T_TILE];
    __shared__ int32_t  s_hi[T_TILE];
    __shared__ int      s_flags;

    const int t_count = (int) min((int64_t) T_TILE, n_batch - start_batch);

    // Stage W and (if mrange) [lo, hi) for the 16 tokens in this CTA.
    if (mrange && tid < T_TILE) {
        if (tid < t_count) {
            const int32_t * mr = (const int32_t *) ((const char *) M + (start_batch + tid) * nbm1 + (stream % nem3) * nbm3);
            s_lo[tid] = mr[0];
            s_hi[tid] = mr[1];
        } else {
            s_lo[tid] = 0;
            s_hi[tid] = 0;
        }
    }
    if (tid < T_TILE * N_HEAD) {
        const int lt = tid >> 2;
        const int h  = tid & 3;
        s_w[lt][h] = lt < t_count
            ? ((const float *) ((const char *) W + (start_batch + lt) * nbw1 + stream * nbw3))[h]
            : 0.0f;
    }
    __syncthreads();

    // Fast CTA-wide dead-tile check for mrange across the full 128-key CTA span.
    if (mrange) {
        if (warp == 0) {
            const bool    active = lane < t_count;
            const int64_t lo     = active ? (int64_t) s_lo[lane] : 0;
            const int64_t hi     = active ? (int64_t) s_hi[lane] : 0;
            const bool    live_t = active && lo < hi && lo < start_kv_cta + K_CTA && hi > start_kv_cta;
            const unsigned lm    = __ballot_sync(0xffffffffu, live_t);
            if (lane == 0) {
                s_flags = (lm != 0u) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_flags == 0) {
            const float4 ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int kp = 0; kp < K_PASSES; ++kp) {
                const int64_t start_kv = start_kv_cta + kp * K_SUB;
                if (start_kv >= n_kv) {
                    break;
                }
                const int     k_sub = tid & 15;
                const int     t_sub = tid >> 4;
                const int64_t i_kv0 = start_kv + k_sub * 4;
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = t_sub + pass * 8;
                    if (lt >= t_count) {
                        continue;
                    }
                    float * dst_row = (float *) ((char *) dst + (start_batch + lt) * nb1 + stream * nb3);
                    if (i_kv0 + 4 <= n_kv && ((((uintptr_t) (dst_row + i_kv0)) & 15u) == 0u)) {
                        *(float4 *) (dst_row + i_kv0) = ninf4;
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            if (i_kv0 + j < n_kv) {
                                dst_row[i_kv0 + j] = -INFINITY;
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Load and quantize all 64 query rows (16 tokens x 4 heads) ONCE for both 64-key sub-tiles.
    // 4 warps -> 16 rows/warp; each lane loads 1 float4 (100% coalesced 128 B load).
    bool q_nonfinite = false;
#pragma unroll
    for (int it = 0; it < M_TILE / 4; ++it) {
        const int r  = warp + it * 4;
        const int lt = r >> 2;
        const int h  = r & 3;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lt < t_count) {
            const float4 * q_ptr = (const float4 *) ((const char *) Q + stream * nbq3 + (start_batch + lt) * nbq2 + h * nbq1);
            qv = q_ptr[lane];
        }
        if constexpr (ROTATE) {
            q8tc_wht128_warp(qv, lane);
        }
        uint32_t qhi_w, qlo_w;
        float    dq_b;
        q_nonfinite |= q8tc_quant_q_row_warp<SINGLE_PASS>(qv, lane, qhi_w, qlo_w, dq_b);
        s_qhi[r][lane] = qhi_w;
        if constexpr (!SINGLE_PASS) {
            s_qlo[r][lane] = qlo_w;
        }
        if ((lane & 7) == 0) {
            s_dq[r][lane >> 3] = dq_b;
        }
    }

    const bool any_q_nonfinite = __syncthreads_or(q_nonfinite);

    // Loop over the 2 sub-tiles of 64 keys.
    for (int kp = 0; kp < K_PASSES; ++kp) {
        const int64_t start_kv = start_kv_cta + kp * K_SUB;
        if (start_kv >= n_kv) {
            break;
        }

        if (kp > 0) {
            __syncthreads();
        }

        bool all_full = false;
        if (mrange) {
            if (warp == 0) {
                const bool    active = lane < t_count;
                const int64_t lo     = active ? (int64_t) s_lo[lane] : 0;
                const int64_t hi     = active ? (int64_t) s_hi[lane] : 0;
                const bool    live_t = active && lo < hi && lo < start_kv + K_SUB && hi > start_kv;
                const bool    full_t = !active || (lo <= start_kv && hi >= start_kv + K_SUB);
                const unsigned lm    = __ballot_sync(0xffffffffu, live_t);
                const unsigned fm    = __ballot_sync(0xffffffffu, full_t);
                if (lane == 0) {
                    s_flags = (lm != 0u ? 1 : 0) | (fm == 0xffffffffu ? 2 : 0);
                }
            }
            __syncthreads();
            const int flags = s_flags;
            if ((flags & 1) == 0) {
                const int     k_sub = tid & 15;
                const int     t_sub = tid >> 4;
                const int64_t i_kv0 = start_kv + k_sub * 4;
                const float4  ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = t_sub + pass * 8;
                    if (lt >= t_count) {
                        continue;
                    }
                    float * dst_row = (float *) ((char *) dst + (start_batch + lt) * nb1 + stream * nb3);
                    if (i_kv0 + 4 <= n_kv && ((((uintptr_t) (dst_row + i_kv0)) & 15u) == 0u)) {
                        *(float4 *) (dst_row + i_kv0) = ninf4;
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            if (i_kv0 + j < n_kv) {
                                dst_row[i_kv0 + j] = -INFINITY;
                            }
                        }
                    }
                }
                continue;
            }
            all_full = (flags & 2) != 0;
        }

        // Load 64 Q8_0 or Q4_0 keys into s_k[64][36] and s_dk[64][4] (4 warps -> 16 keys/warp).
        // Batch 4 key loads in flight per warp before warp-shuffle unpack to hide GDDR6X latency (4x MLP).
        bool k_nonfinite = false;
        const char * k_stream_base = K + stream * nbk3;
#pragma unroll
        for (int it0 = 0; it0 < K_SUB / 4; it0 += 4) {
            uint32_t ku[4], ku_tail[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int     kr   = warp + (it0 + u) * 4;
                const int64_t i_kv = start_kv + kr;
                if (i_kv < n_kv) {
                    const uint32_t * row_u32 = (const uint32_t *) (k_stream_base + i_kv * nbk2);
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        q8tc_fetch_q8_row_raw<false>(row_u32, lane, ku[u], ku_tail[u]);
                    } else {
                        q8tc_fetch_q4_row_raw<false>(row_u32, lane, ku[u]);
                        ku_tail[u] = 0u;
                    }
                } else {
                    ku[u] = 0u;
                    ku_tail[u] = 0u;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int     kr   = warp + (it0 + u) * 4;
                const int64_t i_kv = start_kv + kr;
                uint32_t kw = 0u;
                float    dk = 0.0f;
                if (i_kv < n_kv) {
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        k_nonfinite |= q8tc_unpack_q8_row_warp(ku[u], ku_tail[u], lane, kw, dk);
                    } else {
                        k_nonfinite |= q8tc_unpack_q4_row_warp(ku[u], lane, kw, dk);
                    }
                }
                s_k[kr][lane] = kw;
                if ((lane & 7) == 0) {
                    s_dk[kr][lane >> 3] = dk;
                }
            }
        }

        if (__syncthreads_or(any_q_nonfinite || k_nonfinite)) {
            // Exact FP32 reference fallback for non-finite Q or K scales (zero local stack array).
            float * s_qtmp = reinterpret_cast<float *>(&s_k[0][0]); // >= 16*4*128 floats? Use per-row in 1-warp loop
            for (int lt = 0; lt < t_count; ++lt) {
                const int64_t i_batch = start_batch + lt;
                const half *  m_base  = (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3);
                float *       dst_row = (float *) ((char *) dst + i_batch * nb1 + stream * nb3);
                // Stage and optionally WHT-128 rotate the 4 query heads of token lt in s_qtmp[4][128].
                if (warp < N_HEAD) {
                    const float4 * qp = (const float4 *) ((const char *) Q + stream * nbq3 + i_batch * nbq2 + warp * nbq1);
                    float4 qv = qp[lane];
                    if constexpr (ROTATE) {
                        q8tc_wht128_warp(qv, lane);
                    }
                    ((float4 *) (s_qtmp + warp * N_EMBD))[lane] = qv;
                }
                __syncthreads();
                if (tid < K_SUB) {
                    const int64_t i_kv = start_kv + tid;
                    if (i_kv < n_kv) {
                        const char * k_row = k_stream_base + i_kv * nbk2;
                        float score = 0.0f;
                        for (int h = 0; h < N_HEAD; ++h) {
                            const float * qh = s_qtmp + h * N_EMBD;
                            float dot = 0.0f;
                            if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                                const block_q8_0 * k_blks = (const block_q8_0 *) k_row;
                                for (int b = 0; b < 4; ++b) {
                                    const float dk_b = __half2float(k_blks[b].d);
                                    for (int e = 0; e < 32; ++e) {
                                        dot = fmaf(dk_b * (float) k_blks[b].qs[e], qh[b * 32 + e], dot);
                                    }
                                }
                            } else {
                                const block_q4_0 * k_blks = (const block_q4_0 *) k_row;
                                for (int b = 0; b < 4; ++b) {
                                    const float dk_b = __half2float(k_blks[b].d);
                                    for (int j = 0; j < 16; ++j) {
                                        const uint8_t qv_b = k_blks[b].qs[j];
                                        dot = fmaf(dk_b * (float) ((int) (qv_b & 0x0fu) - 8), qh[b * 32 + j], dot);
                                    }
                                    for (int j = 0; j < 16; ++j) {
                                        const uint8_t qv_b = k_blks[b].qs[j];
                                        dot = fmaf(dk_b * (float) ((int) (qv_b >> 4) - 8), qh[b * 32 + 16 + j], dot);
                                    }
                                }
                            }
                            score += fmaxf(dot, 0.0f) * s_w[lt][h];
                        }
                        dst_row[i_kv] = q8tc_add_mask(score, q8tc_mask_val(m_base, i_kv, mrange));
                    }
                }
                __syncthreads();
            }
            continue;
        }

        // Compute 64x64 dot products across 4 blocks of k=32 via m16n8k32.s8 Tensor Cores.
        float acc[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[m][n][j] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int boff = b * 8;
            uint32_t ah[2][4];
            uint32_t al[SINGLE_PASS ? 1 : 2][SINGLE_PASS ? 1 : 4];
            float    dq0[2], dq1[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = wr + 16 * m + g;
                ah[m][0] = s_qhi[r0    ][boff + c];
                ah[m][1] = s_qhi[r0 + 8][boff + c];
                ah[m][2] = s_qhi[r0    ][boff + c + 4];
                ah[m][3] = s_qhi[r0 + 8][boff + c + 4];
                if constexpr (!SINGLE_PASS) {
                    al[m][0] = s_qlo[r0    ][boff + c];
                    al[m][1] = s_qlo[r0 + 8][boff + c];
                    al[m][2] = s_qlo[r0    ][boff + c + 4];
                    al[m][3] = s_qlo[r0 + 8][boff + c + 4];
                }
                dq0[m] = s_dq[r0    ][b];
                dq1[m] = s_dq[r0 + 8][b];
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int      kr = wk + 8 * n + g;
                const uint32_t b0 = s_k[kr][boff + c];
                const uint32_t b1 = s_k[kr][boff + c + 4];
                const float    dk0 = s_dk[wk + 8 * n + 2 * c + 0][b];
                const float    dk1 = s_dk[wk + 8 * n + 2 * c + 1][b];

#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int dh[4];
                    q8tc_mma_s8_zero(dh, ah[m], b0, b1);
                    if constexpr (!SINGLE_PASS) {
                        int dl[4];
                        q8tc_mma_s8_zero(dl, al[m], b0, b1);
                        const float d0 = (float) dh[0] + Q8TC_INV_254 * (float) dl[0];
                        const float d1 = (float) dh[1] + Q8TC_INV_254 * (float) dl[1];
                        const float d2 = (float) dh[2] + Q8TC_INV_254 * (float) dl[2];
                        const float d3 = (float) dh[3] + Q8TC_INV_254 * (float) dl[3];
                        acc[m][n][0] = fmaf(d0 * dq0[m], dk0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(d1 * dq0[m], dk1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(d2 * dq1[m], dk0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(d3 * dq1[m], dk1, acc[m][n][3]);
                    } else {
                        acc[m][n][0] = fmaf((float) dh[0] * dq0[m], dk0, acc[m][n][0]);
                        acc[m][n][1] = fmaf((float) dh[1] * dq0[m], dk1, acc[m][n][1]);
                        acc[m][n][2] = fmaf((float) dh[2] * dq1[m], dk0, acc[m][n][2]);
                        acc[m][n][3] = fmaf((float) dh[3] * dq1[m], dk1, acc[m][n][3]);
                    }
                }
            }
        }

        // Epilogue: ReLU + weight + 4-head warp reduction (g & 3 == 0 owns the summed token score).
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int half_row = 0; half_row < 2; ++half_row) {
                const int     row     = wr + 16 * m + g + 8 * half_row;
                const int     lt      = row >> 2;
                const int64_t i_batch = start_batch + lt;
                const float   w       = s_w[lt][row & 3];
                const int64_t lo_t    = mrange ? (int64_t) s_lo[lt] : 0;
                const int64_t hi_t    = mrange ? (int64_t) s_hi[lt] : 0;
                const half *  m_base  = (!mrange && (g & 3) == 0 && i_batch < n_batch)
                    ? (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3)
                    : nullptr;
                float * dst_base = ((g & 3) == 0 && i_batch < n_batch)
                    ? (float *) ((char *) dst + i_batch * nb1 + stream * nb3)
                    : nullptr;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float s[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float v = fmaxf(acc[m][n][2 * half_row + j], 0.0f) * w;
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        s[j] = v;
                    }
                    if (dst_base != nullptr) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int64_t i_kv = start_kv + wk + 8 * n + 2 * c + j;
                            if (i_kv < n_kv) {
                                if (mrange) {
                                    const bool ok = all_full || (i_kv >= lo_t && i_kv < hi_t);
                                    dst_base[i_kv] = ok ? (s[j] + 0.0f) : -INFINITY;
                                } else {
                                    dst_base[i_kv] = q8tc_add_mask(s[j], __half2float(m_base[i_kv]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Part 1b: Streaming prefill indexer for contiguous Q8_0 keys without rotation (GGML_CUDA_QSA_PREFILL_FAST)
// =================================================================================================
// Same integer products and float order as qsa_prefill_q8_tc_kernel, so the scores are bit-identical. What differs:
//   - a CTA quantizes its 16 tokens once and then streams kp * 64 keys, instead of 128
//   - cp.async copies the packed key rows of the next tile while the current one is scored
//   - rows stay packed: blocks 0 and 2 start two bytes into a word, so their queries are rotated by two bytes instead
//   - queries are stored as MMA fragments, two 16 byte loads per lane for a 16-row fragment (high and low bytes)
//   - the MMA accumulates onto the bits of 1.5 * 2^23, which turns the int32 to float conversion into one subtraction
//   - the sum over 4 heads scatters the keys over the lanes, so 16 lanes write one 128 byte line
//     (this needs an even n_kv: pairs of scores are written at once)
// SMEM is 37 KB: 2 CTAs per SM.
// With BLOCK_MAX it also writes the maximum of each block of 32 scores, which lets the top-k skip most of them
// (k_topk_blk_select). NaN scores do not count, and a block of only NaN scores gets NaN.
constexpr int QSA_FAST_TOKENS = 16;
constexpr int QSA_FAST_KEYS   = 64;
constexpr int QSA_FAST_ROW    = 136; // 4 blocks: half scale, 32 key bytes
constexpr int QSA_FAST_PITCH  = 36;  // words per key row in SMEM, conflict-free reads

static __device__ __forceinline__ void qsa_fast_mma(float (&d)[4], const uint4 a, const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // |sum| <= 32 * 127 * 128 < 2^22, so magic + sum is the exact float 12582912 + sum
    const int magic = 0x4B400000;
    int r[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(magic));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        d[i] = __int_as_float(r[i]) - 12582912.0f;
    }
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// FP32 rescoring of one 16-token x 64-key tile with a non-finite query or key scale. Called by all 128 threads.
static __device__ __noinline__ void qsa_fast_nonfinite_fallback(
        const char * q_base, const size_t nbq1, const size_t nbq2,
        const char * k_base, const char * m_base, const size_t nbm1, const bool mrange,
        char * dst_base, const size_t nb1, const int t_count, const int start_kv, const int n_kv,
        const float (*s_w)[4], float * s_qtmp, float * bm_base, const int bm_stride) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    for (int lt = 0; lt < t_count; ++lt) {
        ((float4 *) (s_qtmp + warp * 128))[tid & 31] = ((const float4 *) (q_base + lt * nbq2 + warp * nbq1))[tid & 31];
        __syncthreads();
        const int i_kv = start_kv + tid;
        float block_max = __int_as_float(0x7fc00000);
        if (tid < QSA_FAST_KEYS && i_kv < n_kv) {
            const block_q8_0 * k_blks = (const block_q8_0 *) (k_base + (size_t) i_kv * QSA_FAST_ROW);
            float score = 0.0f;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0f;
                for (int b = 0; b < 4; ++b) {
                    const float dk = __half2float(k_blks[b].d);
                    for (int e = 0; e < 32; ++e) {
                        dot = fmaf(dk * (float) k_blks[b].qs[e], s_qtmp[h * 128 + b * 32 + e], dot);
                    }
                }
                score += fmaxf(dot, 0.0f) * s_w[lt][h];
            }
            block_max = q8tc_add_mask(score, q8tc_mask_val((const half *) (m_base + lt * nbm1), i_kv, mrange));
            ((float *) (dst_base + lt * nb1))[i_kv] = block_max;
        }
        if (bm_base != nullptr) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffffu, block_max, o));
            }
            if (tid < QSA_FAST_KEYS && (tid & 31) == 0 && i_kv < n_kv) {
                bm_base[lt * bm_stride + i_kv / TOPK_BLK] = block_max;
            }
        }
        __syncthreads();
    }
}

template <bool mrange, bool BLOCK_MAX>
static __global__ void __launch_bounds__(128) qsa_prefill_q8_fast_kernel(
        const char  * __restrict__ Q,
        const char  * __restrict__ K,
        const char  * __restrict__ W,
        const char  * __restrict__ M,
        char        * __restrict__ dst,
        const int                  n_batch,
        const int                  n_kv,
        const int                  kp,
        const size_t               nb1,
        const size_t               nb3,
        const size_t               nbq1,
        const size_t               nbq2,
        const size_t               nbq3,
        const size_t               nbk3,
        const size_t               nbw1,
        const size_t               nbw3,
        const size_t               nbm1,
        const size_t               nbm3,
        const int64_t              nem3,
        float       * __restrict__ block_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int c    = lane & 3;

    __shared__ __align__(16) uint32_t s_q[4][4][32][8]; // [16-row group][block][lane][4 high words, 4 low words]
    __shared__ __align__(16) uint32_t s_k[2][QSA_FAST_KEYS][QSA_FAST_PITCH];
    __shared__ __align__(8)  float    s_dq[4][4][8][2]; // [16-row group][block][row g, row g + 8]
    __shared__ __align__(8)  float    s_dk[4][QSA_FAST_KEYS];
    __shared__ float s_w[QSA_FAST_TOKENS][4];
    __shared__ int   s_range[QSA_FAST_TOKENS][2];

    // All token tiles of a key chunk are launched together: up to 5% faster at 483K keys than chunk by chunk per token tile.
    const int64_t lin     = (int64_t) blockIdx.x + (int64_t) blockIdx.y * (int64_t) gridDim.x;
    const int     tile0   = (int) (lin / gridDim.y) * kp;
    const int64_t batch0  = (lin % gridDim.y) * QSA_FAST_TOKENS;
    const int     t_count = (int) min((int64_t) QSA_FAST_TOKENS, n_batch - batch0);
    const size_t  stream  = blockIdx.z;

    const char * q_base   = Q + stream * nbq3 + batch0 * nbq2;
    const char * k_base   = K + stream * nbk3;
    const char * w_base   = W + stream * nbw3 + batch0 * nbw1;
    const char * m_base   = M + (stream % nem3) * nbm3 + batch0 * nbm1;
    char *       dst_base = dst + stream * nb3 + batch0 * nb1;

    static_assert(TOPK_BLK == 32, "a warp scores 32 keys");
    const int bm_stride = topk_blk_stride(n_kv);
    float *   bm_base   = BLOCK_MAX ? block_max + ((int64_t) stream * n_batch + batch0) * bm_stride : nullptr;

    if (tid < QSA_FAST_TOKENS * 4) {
        const int  lt    = tid >> 2;
        const bool valid = lt < t_count;
        s_w[lt][c] = valid ? ((const float *) (w_base + lt * nbw1))[c] : 0.0f;
        if (c < 2) {
            s_range[lt][c] = !valid ? 0 : mrange ? ((const int *) (m_base + lt * nbm1))[c] : c * n_kv;
        }
    }
    __syncthreads();

    // Tiles [live0, live1) hold keys that some token may see. The others only get -inf.
    int kmin = n_kv, kmax = 0;
    for (int lt = 0; lt < QSA_FAST_TOKENS; ++lt) {
        const int lo = max(s_range[lt][0], 0);
        const int hi = min(s_range[lt][1], n_kv);
        if (lo < hi) {
            kmin = min(kmin, lo);
            kmax = max(kmax, hi);
        }
    }
    const int tile1 = min(tile0 + kp, (n_kv + QSA_FAST_KEYS - 1) / QSA_FAST_KEYS);
    const int live0 = kmin < kmax ? min(max(tile0, kmin / QSA_FAST_KEYS), tile1) : tile1;
    const int live1 = max(live0, min(tile1, (kmax + QSA_FAST_KEYS - 1) / QSA_FAST_KEYS));

    for (int tile = tile0; tile < tile1; ++tile) {
        if (tile >= live0 && tile < live1) {
            continue;
        }
        const int kv = tile * QSA_FAST_KEYS + (tid & 15) * 4;
        for (int lt = tid >> 4; lt < t_count; lt += 8) {
            float * d = (float *) (dst_base + lt * nb1);
            for (int j = 0; j < 4; ++j) {
                if (kv + j < n_kv) {
                    d[kv + j] = -INFINITY;
                }
            }
        }
        if constexpr (BLOCK_MAX) {
            const int block = tile * 2 + (tid & 1);
            if (tid < t_count * 2 && block * TOPK_BLK < n_kv) {
                bm_base[(tid >> 1) * bm_stride + block] = -INFINITY;
            }
        }
    }
    if (live0 >= live1) {
        return;
    }

    const auto copy_tile = [&](const int tile) {
        if (tile < live1) {
            uint32_t *   sk     = &s_k[tile & 1][0][0];
            const char * src    = k_base + (size_t) tile * (QSA_FAST_KEYS * QSA_FAST_ROW);
            const int    n_copy = min(QSA_FAST_KEYS, n_kv - tile * QSA_FAST_KEYS) * (QSA_FAST_ROW / 8);
#pragma unroll
            for (int i0 = 0; i0 < QSA_FAST_KEYS * (QSA_FAST_ROW / 8); i0 += 128) {
                const int i = i0 + tid;
                if (i < n_copy) {
                    uint32_t * d = sk + (i / (QSA_FAST_ROW / 8)) * QSA_FAST_PITCH + (i % (QSA_FAST_ROW / 8)) * 2;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                        :: "r"((uint32_t) __cvta_generic_to_shared(d)), "l"(src + i * 8) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    copy_tile(live0);

    // Load and quantize the 64 query rows. A warp owns one 16-row group and requests all rows before it uses the first.
    bool q_nonfinite = false;
    {
        float4 qv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r  = warp * 16 + i;
            const int lt = r >> 2;
            qv[i] = lt < t_count ? ((const float4 *) (q_base + lt * nbq2 + (r & 3) * nbq1))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const int b    = lane >> 3;
        const int word = lane & 7;
        const int prev = (lane & ~7) | ((word + 7) & 7);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t hi, lo;
            float    dq;
            q_nonfinite |= q8tc_quant_q_row_warp<false>(qv[i], lane, hi, lo, dq);
            const uint32_t hi_prev = __shfl_sync(0xffffffffu, hi, prev);
            const uint32_t lo_prev = __shfl_sync(0xffffffffu, lo, prev);
            if ((b & 1) == 0) {
                hi = __funnelshift_r(hi_prev, hi, 16);
                lo = __funnelshift_r(lo_prev, lo, 16);
            }
            uint32_t * f = &s_q[warp][b][(i & 7) * 4 + (word & 3)][(word >> 2) * 2 + (i >> 3)];
            f[0] = hi;
            f[4] = lo;
            if (word == 0) {
                s_dq[warp][b][i & 7][i >> 3] = dq;
            }
        }
    }
    const bool any_q_nonfinite = __syncthreads_or(q_nonfinite) != 0;

    // A warp scores rows m0 * 16 .. + 31 against keys wk .. wk + 31 of each tile.
    const int m0 = (warp & 1) * 2;
    const int wk = (warp >> 1) * 32;
    float w[2][2];
    int   lo[2][2], hi[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = (m0 + m) * 16 + h * 8 + g;
            w [m][h] = s_w[row >> 2][row & 3];
            lo[m][h] = s_range[row >> 2][0];
            hi[m][h] = s_range[row >> 2][1];
        }
    }

    for (int tile = live0; tile < live1; ++tile) {
        const int start_kv = tile * QSA_FAST_KEYS;
        uint32_t (*sk)[QSA_FAST_PITCH] = s_k[tile & 1];

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads(); // this tile has arrived, and every warp is done with the previous one
        copy_tile(tile + 1);

        // Per key and pair of blocks: unpack two scales and join the split first word of the even block.
        bool k_nonfinite = false;
        {
            const int      key = tid >> 1;
            const int      p   = tid & 1;
            uint32_t *     kw  = sk[key] + p * 17;
            const uint32_t w0  = kw[0];
            const uint32_t w8  = kw[8];
            const uint16_t u0  = (uint16_t) (w0 & 0xffffu);
            const uint16_t u1  = (uint16_t) (w8 >> 16);
            half h0, h1;
            memcpy(&h0, &u0, sizeof(h0));
            memcpy(&h1, &u1, sizeof(h1));
            const float d0 = __half2float(h0);
            const float d1 = __half2float(h1);
            k_nonfinite = start_kv + key < n_kv && (!isfinite(d0) || !isfinite(d1));
            kw[0] = (w0 & 0xffff0000u) | (w8 & 0xffffu);
            s_dk[p * 2    ][key] = d0;
            s_dk[p * 2 + 1][key] = d1;
        }
        if (__syncthreads_or(any_q_nonfinite || k_nonfinite)) {
            qsa_fast_nonfinite_fallback(q_base, nbq1, nbq2, k_base, m_base, nbm1, mrange, dst_base, nb1,
                t_count, start_kv, n_kv, s_w, (float *) sk, bm_base, bm_stride);
            continue;
        }

        // After the sum over heads, this lane owns keys key and key + 1 of its 4 tokens.
        const int key = start_kv + wk + 8 * (g & 3) + 2 * c;
        half mask[2][2][2];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = i >> 2, h = (i >> 1) & 1, j = i & 1;
            const int lt = ((m0 + m) * 16 + h * 8 + g) >> 2;
            mask[m][h][j] = !mrange && lt < t_count && key < n_kv ? ((const half *) (m_base + lt * nbm1))[key + j] : half{};
        }

        float acc[2][4][4];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int kword = (b >> 1) * 17 + (b & 1) * 9 + c;
            uint4  ah[2], al[2];
            float2 dq[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint4 * f = (const uint4 *) s_q[m0 + m][b][lane];
                ah[m] = f[0];
                al[m] = f[1];
                dq[m] = *(const float2 *) s_dq[m0 + m][b][g];
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t b0 = sk[wk + 8 * n + g][kword];
                const uint32_t b1 = sk[wk + 8 * n + g][kword + 4];
                const float2   dk = *(const float2 *) &s_dk[b][wk + 8 * n + 2 * c];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float dh[4], dl[4];
                    qsa_fast_mma(dh, ah[m], b0, b1);
                    qsa_fast_mma(dl, al[m], b0, b1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float d = fmaf(Q8TC_INV_254, dl[j], dh[j]);
                        acc[m][n][j] = fmaf(d * (j < 2 ? dq[m].x : dq[m].y), (j & 1) ? dk.y : dk.x, acc[m][n][j]);
                    }
                }
            }
        }

        float bmax[4]; // [token], over this lane's two keys
        // ReLU, weight and sum over the 4 heads. Each step sends half of the keys to the partner lane.
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float s[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v[4], a[2];
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        v[n] = fmaxf(acc[m][n][2 * h + j], 0.0f) * w[m][h];
                    }
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const float send = (g & 1) ? v[2 * k] : v[2 * k + 1];
                        a[k] = ((g & 1) ? v[2 * k + 1] : v[2 * k]) + __shfl_xor_sync(0xffffffffu, send, 4);
                    }
                    s[j] = ((g & 2) ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, (g & 2) ? a[0] : a[1], 8);
                    if (mrange) {
                        s[j] = key + j >= lo[m][h] && key + j < hi[m][h] ? s[j] + 0.0f : -INFINITY;
                    } else {
                        s[j] = q8tc_add_mask(s[j], __half2float(mask[m][h][j]));
                    }
                }
                const int lt = ((m0 + m) * 16 + h * 8 + g) >> 2;
                if (lt < t_count && key < n_kv) {
                    *(float2 *) ((float *) (dst_base + lt * nb1) + key) = make_float2(s[0], s[1]);
                }
                bmax[2 * m + h] = key < n_kv ? fmaxf(s[0], s[1]) : __int_as_float(0x7fc00000);
            }
        }
        if constexpr (BLOCK_MAX) {
            // The 16 lanes of a token tile hold 32 keys of 4 tokens. After two steps a lane is left with one token.
            const int  p0 = (lane & 1) * 2;
            const float u0 = fmaxf(bmax[p0    ], __shfl_xor_sync(0xffffffffu, bmax[2 - p0], 1));
            const float u1 = fmaxf(bmax[p0 + 1], __shfl_xor_sync(0xffffffffu, bmax[3 - p0], 1));
            const int  p1 = (lane >> 1) & 1;
            float v = fmaxf(p1 ? u1 : u0, __shfl_xor_sync(0xffffffffu, p1 ? u0 : u1, 2));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
            const int row = m0 * 16 + (p0 + p1) * 8 + g; // 8 query rows per (m, h)
            if ((lane & 12) == 0 && (row >> 2) < t_count && start_kv + wk < n_kv) {
                bm_base[(row >> 2) * bm_stride + (start_kv + wk) / TOPK_BLK] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, kp, nb1, nb3, nbq1, nbq2, nbq3, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, block_max);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Part 2: Streaming DP4A Q8_0 / Q4_0 Decode QSA Indexer (n_embd=128, n_head=4, 1<=n_batch<=8)
// =================================================================================================
// Streams 136 B/key (Q8_0) or 72 B/key (Q4_0) keys via __ldcs (1.88x / 3.56x less VRAM bandwidth than F16's 256 B/key),
// holds split-INT8 Q in tiny SMEM (4.5 KB at MAXT=4, 8.8 KB at MAXT=8 -> high sm_86 occupancy),
// and computes exact-grade (~2e-11 NMSE) dot products via DP4A + 8-key warp reduce-scatter.
template <ggml_type TYPE_K, int MAXT, bool ROTATE>
static __device__ __noinline__ void qsa_decode_q8_nonfinite_fallback(
        const float * __restrict__   Q,
        const char  * __restrict__   k_stream_base,
        const half  * __restrict__   M,
        float       * __restrict__   dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nb3,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbq3,
        const size_t                 nbk2,
        const size_t                 nbm1,
        const size_t                 nbm3,
        const int64_t                nem3,
        const bool                   mrange,
        const int32_t * __restrict__ K_rows,
        const int                    i_stream,
        const int                    i_warp,
        const int                    lane,
        const int                    tid,
        const int64_t                start_kv_block,
        const uint32_t               live_mask,
        const float                  (*s_w)[4],
        const int                    (*s_range)[2],
        float *                      s_qtmp) {
    constexpr int N_EMBD = 128;
    constexpr int N_HEAD = 4;
    constexpr int KPB    = 64;
    for (int t = 0; t < n_batch; ++t) {
        if (!((live_mask >> t) & 1u)) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = -INFINITY;
                }
            }
            continue;
        }
        if (i_warp < N_HEAD) {
            const float4 * qp = (const float4 *) ((const char *) Q + t * nbq2 + i_warp * nbq1 + i_stream * nbq3);
            float4 qv = qp[lane];
            if constexpr (ROTATE) {
                q8tc_wht128_warp(qv, lane);
            }
            ((float4 *) (s_qtmp + i_warp * N_EMBD))[lane] = qv;
        }
        __syncthreads();
        if (tid < KPB) {
            const int64_t i_kv = start_kv_block + tid;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : i_kv;
                const char *  k_row = k_stream_base + i_row * nbk2;
                float score = 0.0f;
                for (int h = 0; h < N_HEAD; ++h) {
                    const float * qh = s_qtmp + h * N_EMBD;
                    float dot = 0.0f;
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        const block_q8_0 * k_blks = (const block_q8_0 *) k_row;
                        for (int b = 0; b < 4; ++b) {
                            const float dk_b = __half2float(k_blks[b].d);
                            for (int e = 0; e < 32; ++e) {
                                dot = fmaf(dk_b * (float) k_blks[b].qs[e], qh[b * 32 + e], dot);
                            }
                        }
                    } else {
                        const block_q4_0 * k_blks = (const block_q4_0 *) k_row;
                        for (int b = 0; b < 4; ++b) {
                            const float dk_b = __half2float(k_blks[b].d);
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t qv_b = k_blks[b].qs[j];
                                dot = fmaf(dk_b * (float) ((int) (qv_b & 0x0fu) - 8), qh[b * 32 + j], dot);
                            }
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t qv_b = k_blks[b].qs[j];
                                dot = fmaf(dk_b * (float) ((int) (qv_b >> 4) - 8), qh[b * 32 + 16 + j], dot);
                            }
                        }
                    }
                    score += fmaxf(dot, 0.0f) * s_w[t][h];
                }
                float m_val;
                if (mrange) {
                    m_val = (i_kv >= s_range[t][0] && i_kv < s_range[t][1]) ? 0.0f : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                    m_val = __half2float(m_base[i_kv]);
                }
                ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = q8tc_add_mask(score, m_val);
            }
        }
        __syncthreads();
    }
}

template <ggml_type TYPE_K, int MAXT, bool ROTATE, bool SINGLE_PASS>
static __global__ void __launch_bounds__(256, 3) qsa_decode_q8_dp4a_kernel(
        const float * __restrict__   Q,
        const char  * __restrict__   K,
        const float * __restrict__   W,
        const half  * __restrict__   M,
        float       * __restrict__   dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nb3,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbq3,
        const size_t                 nbk2,
        const size_t                 nbk3,
        const size_t                 nbw1,
        const size_t                 nbw3,
        const size_t                 nbm1,
        const size_t                 nbm3,
        const int64_t                nem3,
        const bool                   mrange,
        const bool                   skip_dead,
        const int32_t * __restrict__ K_rows) {
    constexpr int N_HEAD      = 4;
    constexpr int KPW         = 8;
    constexpr int KPB         = KPW * 8; // 64 keys/block
    constexpr int OWNER_MASK  = 3;
    constexpr int OWNER_SHIFT = 2;

    const int     i_stream       = blockIdx.z;
    const int     i_warp         = threadIdx.y;
    const int     lane           = threadIdx.x;
    const int     tid            = i_warp * 32 + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * KPB;
    const int64_t start_kv       = start_kv_block + i_warp * KPW;

    __shared__ int s_live_mask;
    __shared__ int s_range[MAXT][2];
    if (mrange && i_warp == 0) {
        bool live_t = false;
        if (lane < n_batch) {
            const int * r = (const int *) ((const char *) M + lane * nbm1 + (i_stream % nem3) * nbm3);
            const int r0 = r[0];
            const int r1 = r[1];
            s_range[lane][0] = r0;
            s_range[lane][1] = r1;
            live_t = r0 < r1 && r0 < start_kv_block + KPB && r1 > start_kv_block;
        }
        const uint32_t lm = __ballot_sync(0xffffffffu, live_t);
        if (lane == 0) {
            s_live_mask = (int) lm;
        }
    }
    if (mrange) {
        __syncthreads();
        if (skip_dead && s_live_mask == 0) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    for (int t = 0; t < n_batch; ++t) {
                        ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }
    const uint32_t live_mask = (mrange && skip_dead) ? (uint32_t) s_live_mask : ((1u << n_batch) - 1u);

    __shared__ __align__(16) uint32_t s_qhi[MAXT][N_HEAD][32];
    __shared__ __align__(16) uint32_t s_qlo[SINGLE_PASS ? 1 : MAXT][SINGLE_PASS ? 1 : N_HEAD][SINGLE_PASS ? 1 : 32];
    __shared__ float    s_dq[MAXT][N_HEAD][4];
    __shared__ float    s_w[MAXT][N_HEAD];

    if (tid < n_batch * N_HEAD) {
        const int t = tid / N_HEAD;
        const int h = tid % N_HEAD;
        s_w[t][h] = ((const float *) ((const char *) W + t * nbw1 + i_stream * nbw3))[h];
    }

    // Quantize all live (t, h) query rows across the 8 warps (at most 32 rows -> <= 4 iters/warp).
    bool nonfinite = false;
    const int n_q_rows = (int) n_batch * N_HEAD;
    for (int qr = i_warp; qr < n_q_rows; qr += 8) {
        const int t = qr / N_HEAD;
        const int h = qr % N_HEAD;
        if (!((live_mask >> t) & 1u)) {
            continue;
        }
        const float4 * q_ptr = (const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + i_stream * nbq3);
        float4 qv = q_ptr[lane];
        if constexpr (ROTATE) {
            q8tc_wht128_warp(qv, lane);
        }
        uint32_t qhi_w, qlo_w;
        float    dq_b;
        nonfinite |= q8tc_quant_q_row_warp<SINGLE_PASS>(qv, lane, qhi_w, qlo_w, dq_b);
        s_qhi[t][h][lane] = qhi_w;
        if constexpr (!SINGLE_PASS) {
            s_qlo[t][h][lane] = qlo_w;
        }
        if ((lane & 7) == 0) {
            s_dq[t][h][lane >> 3] = dq_b;
        }
    }

    // Stream KPW = 8 Q8_0 or Q4_0 keys per warp via __ldcs in two 4-key MLP batches (4 DRAM cache lines in flight per warp).
    uint32_t k_w[KPW];
    float    k_d[KPW];
    const char * k_stream_base = K + i_stream * nbk3;
#pragma unroll
    for (int k0 = 0; k0 < KPW; k0 += 4) {
        uint32_t ku[4], ku_tail[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i_kv = start_kv + k0 + u;
            if (i_kv < n_kv) {
                const int64_t    i_row   = K_rows != nullptr ? (int64_t) __ldg(K_rows + i_kv) : i_kv;
                const uint32_t * row_u32 = (const uint32_t *) (k_stream_base + i_row * nbk2);
                if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                    q8tc_fetch_q8_row_raw<true>(row_u32, lane, ku[u], ku_tail[u]);
                } else {
                    q8tc_fetch_q4_row_raw<true>(row_u32, lane, ku[u]);
                    ku_tail[u] = 0u;
                }
            } else {
                ku[u] = 0u;
                ku_tail[u] = 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i_kv = start_kv + k0 + u;
            if (i_kv < n_kv) {
                if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                    nonfinite |= q8tc_unpack_q8_row_warp(ku[u], ku_tail[u], lane, k_w[k0 + u], k_d[k0 + u]);
                } else {
                    nonfinite |= q8tc_unpack_q4_row_warp(ku[u], lane, k_w[k0 + u], k_d[k0 + u]);
                }
            } else {
                k_w[k0 + u] = 0u;
                k_d[k0 + u] = 0.0f;
            }
        }
    }

    if (__syncthreads_or(nonfinite)) {
        qsa_decode_q8_nonfinite_fallback<TYPE_K, MAXT, ROTATE>(
            Q, k_stream_base, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbm1, nbm3, nem3, mrange,
            K_rows, i_stream, i_warp, lane, tid, start_kv_block, live_mask, s_w, s_range,
            reinterpret_cast<float *>(&s_qhi[0][0][0]));
        return;
    }

    const int     blk      = lane >> 3;
    const bool    b4       = (lane & 16) != 0;
    const bool    b3       = (lane & 8) != 0;
    const bool    b2       = (lane & 4) != 0;
    const int64_t i_kv_out = start_kv + (lane >> OWNER_SHIFT);
    const bool    is_owner = ((lane & OWNER_MASK) == 0) && (i_kv_out < n_kv);

    for (int t = 0; t < n_batch; ++t) {
        if (!((live_mask >> t) & 1u)) {
            if (is_owner) {
                ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = -INFINITY;
            }
            continue;
        }
        float score = 0.0f;
        for (int h = 0; h < N_HEAD; ++h) {
            const int   qh = (int) s_qhi[t][h][lane];
            const int   ql = SINGLE_PASS ? 0 : (int) s_qlo[t][h][lane];
            const float dq = s_dq[t][h][blk];
            float v[KPW];
#pragma unroll
            for (int k = 0; k < KPW; ++k) {
                const int kw = (int) k_w[k];
                const int dh = q8tc_dp4a(qh, kw, 0);
                if constexpr (!SINGLE_PASS) {
                    const int   dl = q8tc_dp4a(ql, kw, 0);
                    const float dp = (float) dh + Q8TC_INV_254 * (float) dl;
                    v[k] = (dp * dq) * k_d[k];
                } else {
                    v[k] = ((float) dh * dq) * k_d[k];
                }
            }
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b4 ? v[j] : v[j + 4], 16);
                a[j] = (b4 ? v[j + 4] : v[j]) + recv;
            }
            float c[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b3 ? a[j] : a[j + 2], 8);
                c[j] = (b3 ? a[j + 2] : a[j]) + recv;
            }
            float d = (b2 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, b2 ? c[0] : c[1], 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d = (d > 0.0f) ? d : 0.0f;
            score += d * s_w[t][h];
        }
        if (is_owner) {
            float m_val;
            if (mrange) {
                m_val = (i_kv_out >= s_range[t][0] && i_kv_out < s_range[t][1]) ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                m_val = __half2float(m_base[i_kv_out]);
            }
            ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = q8tc_add_mask(score, m_val);
        }
    }
}

} // namespace

bool ggml_cuda_qsa_prefill_q8_tc_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr ||
        q->data == nullptr || k->data == nullptr || w->data == nullptr || m->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 && !(k->type == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled())) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];

    if (n_embd != 128 || n_head != 4 || n_batch < 8 || n_stream <= 0 || n_kv < 0 ||
            k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != n_stream) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }

    if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
            w->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) ||
            dst->nb[0] != sizeof(float)) {
        return false;
    }
    // Q requires 16-byte alignment (float4 loads); K requires 4-byte alignment (u32 loads of 136 B Q8_0 / 72 B Q4_0 rows).
    if ((((uintptr_t) q->data | q->nb[1] | q->nb[2] | q->nb[3]) & 15u) != 0u ||
        (((uintptr_t) k->data | k->nb[2] | k->nb[3]) & 3u) != 0u) {
        return false;
    }
    if (mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) != 0u)) {
        return false;
    }
    if (!mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 1u) != 0u)) {
        return false;
    }

    const int64_t n_kv_tiles    = (n_kv + 127) / 128;
    const int64_t n_batch_tiles = (n_batch + 15) / 16;
    if (n_kv_tiles <= 0 || n_kv_tiles > INT_MAX || n_batch_tiles <= 0 || n_batch_tiles > 65535 || n_stream > 65535) {
        return false;
    }

    const bool rotate      = (dst->op_params[0] & 1) != 0;
    const bool single_pass = q8tc_single_pass_enabled();

    static std::atomic<bool> logged_q8{false};
    static std::atomic<bool> logged_q4{false};
    std::atomic<bool> & logged = (k->type == GGML_TYPE_Q4_0) ? logged_q4 : logged_q8;
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QSA-Q8-TC] Ampere INT8 TC (m16n8k32.s8) prefill indexer engaged (type=%s, n_batch=%lld, n_kv=%lld, rot=%d, single=%d, mrange=%d)\n",
            ggml_type_name(k->type), (long long) n_batch, (long long) n_kv, rotate ? 1 : 0, single_pass ? 1 : 0, mrange ? 1 : 0);
    }

    if (k->type == GGML_TYPE_Q8_0 && !rotate && !single_pass && n_kv < (1 << 30) && n_batch < (1 << 30) &&
            k->nb[2] == QSA_FAST_ROW && (((uintptr_t) k->data | k->nb[3]) & 7u) == 0u && n_kv % 2 == 0 &&
            (((uintptr_t) dst->data | dst->nb[1] | dst->nb[3]) & 7u) == 0u && qsa_prefill_fast_enabled()) {
        // Longer key chunks amortize the query stage. 128 or more CTAs keep all 68 SMs of an RTX 3080 busy (2 per SM).
        const int64_t n_tiles = (n_kv + QSA_FAST_KEYS - 1) / QSA_FAST_KEYS;
        const int64_t kp      = std::clamp<int64_t>(n_tiles * n_batch_tiles * n_stream / 128, 2, 32);
        const dim3 grid_fast((unsigned) ((n_tiles + kp - 1) / kp), (unsigned) n_batch_tiles, (unsigned) n_stream);
        g_qsa_prefill_fast_launches.fetch_add(1, std::memory_order_relaxed);
        // The switch turns both sides off, so the off arm runs the same indexer as before.
        float * block_max = ggml_cuda_lid_has_block_max(dst) && ggml_cuda_topk_hist12_fast_enabled() ?
            (float *) ((char *) dst->data + ggml_nbytes(dst)) : nullptr;
        const auto launch = [&](auto mrange_tag, auto block_max_tag) {
            qsa_prefill_q8_fast_kernel<decltype(mrange_tag)::value, decltype(block_max_tag)::value><<<grid_fast, 128, 0, ctx.stream()>>>(
                (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data,
                (char *) dst->data, (int) n_batch, (int) n_kv, (int) kp, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], block_max);
        };
        const auto launch_mask = [&](auto block_max_tag) {
            if (mrange) {
                launch(std::true_type{}, block_max_tag);
            } else {
                launch(std::false_type{}, block_max_tag);
            }
        };
        if (block_max != nullptr) {
            launch_mask(std::true_type{});
        } else {
            launch_mask(std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_lid_block_max_set(block_max != nullptr ? dst : nullptr);
        return true;
    }

    const dim3 grid((unsigned) n_kv_tiles, (unsigned) n_batch_tiles, (unsigned) n_stream);
    auto launch_type = [&](auto type_tag) {
        constexpr ggml_type TK = decltype(type_tag)::value;
        if (!rotate && !single_pass) {
            qsa_prefill_q8_tc_kernel<TK, false, false><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else if (rotate && !single_pass) {
            qsa_prefill_q8_tc_kernel<TK, true, false><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else if (!rotate && single_pass) {
            qsa_prefill_q8_tc_kernel<TK, false, true><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else {
            qsa_prefill_q8_tc_kernel<TK, true, true><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        }
    };
    if (k->type == GGML_TYPE_Q8_0) {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        const ggml_type             eff_k_type,
        const char                * kp,
        const size_t                kstride,
        const size_t                kstream,
        const int32_t             * krows,
        const bool                  rows_skip_dead) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr || kp == nullptr) {
        return false;
    }
    if (eff_k_type != GGML_TYPE_Q8_0 && !(eff_k_type == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled())) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr ||
        q->data == nullptr || w->data == nullptr || m->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];

    if (n_embd != 128 || n_head != 4 || n_batch < 1 || n_batch > 8 || n_stream <= 0 || n_kv < 0) {
        return false;
    }
    if (krows == nullptr && (k->type != eff_k_type || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != n_stream)) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }

    if (q->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
            (krows == nullptr && k->nb[0] != ggml_type_size(eff_k_type)) ||
            m->nb[0] != ggml_type_size(m->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((((uintptr_t) q->data | q->nb[1] | q->nb[2] | q->nb[3]) & 15u) != 0u ||
        (((uintptr_t) kp | kstride | kstream) & 3u) != 0u) {
        return false;
    }
    if (mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) != 0u)) {
        return false;
    }
    if (!mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 1u) != 0u)) {
        return false;
    }

    const int64_t n_kv_blocks = (n_kv + 63) / 64;
    if (n_kv_blocks <= 0 || n_kv_blocks > INT_MAX || n_stream > 65535) {
        return false;
    }

    const bool rotate      = (dst->op_params[0] & 1) != 0;
    const bool single_pass = q8tc_single_pass_enabled();

    if (eff_k_type == GGML_TYPE_Q8_0 && ggml_cuda_nano_qsa_decode_imma_try(
            ctx, dst, kp, kstride, kstream, krows, rows_skip_dead, rotate, single_pass)) {
        return true;
    }

    static std::atomic<bool> logged_q8{false};
    static std::atomic<bool> logged_q4{false};
    std::atomic<bool> & logged = (eff_k_type == GGML_TYPE_Q4_0) ? logged_q4 : logged_q8;
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QSA-Q8-TC] Streaming DP4A decode indexer engaged (type=%s, n_batch=%lld, n_kv=%lld, direct_gather=%d, rot=%d, single=%d, mrange=%d)\n",
            ggml_type_name(eff_k_type), (long long) n_batch, (long long) n_kv, krows != nullptr ? 1 : 0, rotate ? 1 : 0, single_pass ? 1 : 0, mrange ? 1 : 0);
    }

    const dim3 grid((unsigned) n_kv_blocks, 1, (unsigned) n_stream);
    const dim3 block(32, 8);

    auto launch = [&](auto type_tag, auto maxt_tag) {
        constexpr ggml_type TK = decltype(type_tag)::value;
        constexpr int MAXT     = decltype(maxt_tag)::value;
        if (!rotate && !single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, false, false><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else if (rotate && !single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, true, false><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else if (!rotate && single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, false, true><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, true, true><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        }
    };

    if (eff_k_type == GGML_TYPE_Q8_0) {
        if (n_batch <= 4) {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<int, 8>{});
        }
    } else {
        if (n_batch <= 4) {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}, std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}, std::integral_constant<int, 8>{});
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_qsa_q8_tc_supports_rot(const int device, const ggml_tensor * dst) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (!q || !k || !w || !m || dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] < 1 || q->ne[3] <= 0) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }
    const auto k_type_ok = [](const ggml_type t) {
        return t == GGML_TYPE_Q8_0 || (t == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled());
    };
    const int64_t n_batch = q->ne[2];
    if (n_batch >= 8) {
        static const int exact_mode = [] {
            const char * v = std::getenv("GGML_CUDA_LID_EXACT");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        return ampere_mma_available(cc) && exact_mode != 2 && k_type_ok(k->type) &&
               ((k->nb[2] | k->nb[3]) & 3u) == 0u;
    }
    static const int lid_rows = [] {
        const char * v = std::getenv("GGML_CUDA_LID_ROWS");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    static const int lid_multi = [] {
        const char * v = std::getenv("GGML_CUDA_LID_MULTI");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (lid_rows != 1 || (lid_multi == 2 && n_batch > 1)) {
        return false;
    }
    if (k_type_ok(k->type)) {
        return ((k->nb[2] | k->nb[3]) & 3u) == 0u;
    }
    // Decode direct-gather: k is F32 RESHAPE(GET_ROWS(Q8_0 pool, cells)) and lid_gather skips GET_ROWS.
    static const bool lid_gather_on = [] {
        const char * e  = std::getenv("GGML_CUDA_LID_GATHER");
        const char * df = std::getenv("GGML_CUDA_DISABLE_FUSION");
        return (e == nullptr || std::atoi(e) != 0) && (df == nullptr || std::atoi(df) == 0);
    }();
    if (!lid_gather_on || k->type != GGML_TYPE_F32 || q->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * t = k;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0) {
            return false;
        }
        t = t->src[0];
    }
    return t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_Q8_0 &&
           (t->src[0]->nb[1] & 3u) == 0u;
}

bool ggml_cuda_qsa_wht128_rotate_supported(const int device, const ggml_tensor * dst) {
    if (dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    const int64_t n_head = dst->src[0]->ne[1];
    return GGML_CUDA_CC_IS_NVIDIA(cc) && dst->src[0]->type == GGML_TYPE_F32 && dst->src[0]->ne[0] == 128 &&
           (n_head == 4 || n_head == 16);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// [IQROWS] row kernels for IQ products with 1 to 8 columns (see mmvq-iqrows.cuh).
#include "mmvq-iqrows.cuh"

#include <atomic>

static std::atomic<int64_t> g_iqrows_multi_launches{0};
static std::atomic<int64_t> g_iqrows_v2_launches{0};

int64_t ggml_cuda_iqrows_multi_launches() {
    return g_iqrows_multi_launches.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_iqrows_v2_launches() {
    return g_iqrows_v2_launches.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "vecdotq.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

template <ggml_type type> struct iqrows_traits;
template <> struct iqrows_traits<GGML_TYPE_IQ2_XXS> { using block = block_iq2_xxs; static constexpr int grid_words = 2*256;  };
template <> struct iqrows_traits<GGML_TYPE_IQ2_XS>  { using block = block_iq2_xs;  static constexpr int grid_words = 2*512;  };
template <> struct iqrows_traits<GGML_TYPE_IQ2_S>   { using block = block_iq2_s;   static constexpr int grid_words = 2*1024; };
template <> struct iqrows_traits<GGML_TYPE_IQ3_XXS> { using block = block_iq3_xxs; static constexpr int grid_words = 256;    };
template <> struct iqrows_traits<GGML_TYPE_IQ3_S>   { using block = block_iq3_s;   static constexpr int grid_words = 512;    };

template <ggml_type type>
static __device__ __forceinline__ const uint32_t * iqrows_grid() {
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return (const uint32_t *) iq2xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        return (const uint32_t *) iq2xs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        return (const uint32_t *) iq2s_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return iq3xxs_grid;
    } else {
        return iq3s_grid;
    }
}

// Adds the dot product of 4 codebook bytes g, negated where the low 4 bits of signs are set, with 4 activation bytes.
// Codebook bytes are never zero, so (g ^ 0xFF) + 1 cannot carry into the next byte and one 32-bit add negates all four.
static __device__ __forceinline__ int iqrows_dot4(const uint32_t g, const uint32_t signs, const int u, const int sum) {
    const uint32_t one = ((signs & 0x0F) * 0x00204081u) & 0x01010101u;
    return ggml_cuda_dp4a((int) ((g ^ (one * 0xFFu)) + one), u, sum);
}

// 7 stored sign bits, the 8th makes the number of negative signs even
static __device__ __forceinline__ uint32_t iqrows_signs8(const uint32_t v) {
    const uint32_t s = v & 0x7F;
    return s | ((__popc(s) & 1) << 7);
}

// iqrows_signs8 for the 7 low bits of each byte at once. __popc runs at a quarter of the rate of shifts and logic on SM86.
static __device__ __forceinline__ uint32_t iqrows_signs8x4(const uint32_t s) {
    uint32_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p & 0x01010101u) << 7);
}

// IQ2_XXS / IQ3_XXS: 4 groups of 7 sign bits at bits 0, 7, 14 and 21. Group i goes to byte i.
static __device__ __forceinline__ uint32_t iqrows_signs_xxs(const uint32_t v) {
    uint32_t s = (v & 0x00003FFFu) | ((v << 2) & 0x3FFF0000u);
    s = (s & 0x007F007Fu) | ((s << 1) & 0x7F007F00u);
    return iqrows_signs8x4(s);
}

// IQ2_XS: the 7 sign bits are the top bits of each 16-bit half. q0 goes to bytes 0 and 2, q1 to bytes 1 and 3.
static __device__ __forceinline__ uint32_t iqrows_signs_xs(const uint32_t q0, const uint32_t q1) {
    return iqrows_signs8x4(((q0 >> 9) & 0x007F007Fu) | ((q1 >> 1) & 0x7F007F00u));
}

// Same integer as sumi of vec_dot_<type>_q8_1 for the 32 weights at iqs, with the activation u already loaded.
// signs4: compute the 4 groups of signs together (v2 kernels)
template <ggml_type type, bool signs4 = false>
static __device__ __forceinline__ int iqrows_sumi(
        const uint32_t * grid, const typename iqrows_traits<type>::block * b, const int iqs, const int (&u)[8]) {
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const uint32_t q[2]  = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
        const uint32_t qh    = b->qh[iqs/2];
        const uint32_t signs = get_int_b2(b->signs, iqs/2);

        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t idx = ((q[l/4] >> (8*(l%4))) & 0xFF) | ((qh << (8 - l)) & 0x100);
            sumi = iqrows_dot4(grid[idx], signs >> (4*l), u[l], sumi);
        }
        return sumi * (1 + 2*((b->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F));
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const uint32_t q[2]  = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
        const uint32_t aux32 = get_int_b2(b->qs, QK_K/16 + iqs/2);
        const uint32_t s4    = signs4 ? iqrows_signs_xxs(aux32) : 0;

        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint32_t idx   = q[l/4] >> (8*(l%4));
            const uint32_t signs = signs4 ? s4 >> (4*l) : iqrows_signs8(aux32 >> (7*l/2));
            sumi = iqrows_dot4(grid[idx & 0xFF],        signs,      u[l + 0], sumi);
            sumi = iqrows_dot4(grid[(idx >> 8) & 0xFF], signs >> 4, u[l + 1], sumi);
        }
        const int ls = aux32 >> 28;
        return (ls*sumi + sumi/2)/2;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint32_t q2    = get_int_b2(b->qs, iqs);
        const uint32_t aux32 = get_int_b2(b->qs, iqs + 1);
        const uint32_t s4    = signs4 ? iqrows_signs_xxs(aux32) : 0;

        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint2    g     = ((const uint2 *) grid)[(q2 >> (4*l)) & 0xFF];
            const uint32_t signs = signs4 ? s4 >> (4*l) : iqrows_signs8(aux32 >> (7*l/2));
            sumi = iqrows_dot4(g.x, signs,      u[l + 0], sumi);
            sumi = iqrows_dot4(g.y, signs >> 4, u[l + 1], sumi);
        }
        const int ls = aux32 >> 27 | 1;
        return sumi * ls / 8;
    } else {
        const int ls0 = b->scales[iqs/2] & 0x0F;
        const int ls1 = b->scales[iqs/2] >> 4;

        int sumi[2] = { 0, 0 };
        if constexpr (type == GGML_TYPE_IQ2_XS) {
            const uint32_t q[2] = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
            const uint32_t s4   = signs4 ? iqrows_signs_xs(q[0], q[1]) : 0;
#pragma unroll
            for (int l = 0; l < 8; l += 2) {
                const uint32_t q2    = (q[l/4] >> (8*(l%4))) & 0xFFFF;
                const uint2    g     = ((const uint2 *) grid)[q2 & 0x1FF];
                const uint32_t signs = signs4 ? s4 >> (8*(l/2%2*2 + l/4)) : iqrows_signs8(q2 >> 9);
                sumi[l/4] = iqrows_dot4(g.x, signs,      u[l + 0], sumi[l/4]);
                sumi[l/4] = iqrows_dot4(g.y, signs >> 4, u[l + 1], sumi[l/4]);
            }
        } else {
            static_assert(type == GGML_TYPE_IQ2_S, "unsupported type");
            const uint32_t qs    = get_int_b2(b->qs, iqs/2);
            const uint32_t qh    = b->qh[iqs/2];
            const uint32_t signs = get_int_b2(b->qs, QK_K/32 + iqs/2);
#pragma unroll
            for (int l = 0; l < 8; l += 2) {
                const uint2 g = ((const uint2 *) grid)[((qs >> (4*l)) & 0xFF) | ((qh << (8 - l)) & 0x300)];
                sumi[l/4] = iqrows_dot4(g.x, signs >> (4*l),     u[l + 0], sumi[l/4]);
                sumi[l/4] = iqrows_dot4(g.y, signs >> (4*l + 4), u[l + 1], sumi[l/4]);
            }
        }
        return (sumi[0]*ls0 + sumi[1]*ls1 + (sumi[0] + sumi[1])/2)/4;
    }
}

static constexpr int IQROWS_NWARPS = 4;

template <ggml_type type, int rows_per_warp>
__launch_bounds__(IQROWS_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_vec_iq_rows(
        const void * vx, const block_q8_1 * vy, const int32_t * ids, float * dst,
        const int blocks_per_row, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int nchannels_y, const int stride_channel_y, const int stride_channel_dst) {
    using block = typename iqrows_traits<type>::block;
    constexpr int grid_words      = iqrows_traits<type>::grid_words;
    constexpr int mmvq_warps      = 4;                   // warps per row of the MMVQ kernel, sets the summation tree
    constexpr int lanes_per_block = QK_K/32;             // a lane takes 32 weights
    constexpr int blocks_per_iter = mmvq_warps*WARP_SIZE/lanes_per_block;

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*IQROWS_NWARPS + threadIdx.y)*rows_per_warp;

    __shared__ uint32_t grid[grid_words];
    const uint32_t * grid_global = iqrows_grid<type>();
#pragma unroll
    for (int i = threadIdx.y*WARP_SIZE + lane; i < grid_words; i += IQROWS_NWARPS*WARP_SIZE) {
        grid[i] = grid_global[i];
    }
    __syncthreads();

    ggml_cuda_pdl_sync();

    const int channel   = blockIdx.y;
    const int channel_x = ids ? ids[channel] : channel;
    dst += (int64_t) channel*stride_channel_dst;

    // a skipped route writes zeros, as in MMVQ
    if (channel_x < 0) {
        if (lane < rows_per_warp && row0 + lane < nrows_x) {
            dst[row0 + lane] = 0.0f;
        }
        return;
    }
    if (row0 >= nrows_x) {
        return;
    }

    const block      * x = (const block *) vx + (int64_t) channel_x*stride_channel_x + (int64_t) row0*stride_row_x;
    const block_q8_1 * y = vy + (int64_t) (channel % nchannels_y)*stride_channel_y;
    const int iqs = 2*(lane % lanes_per_block);

    float sums[rows_per_warp][mmvq_warps] = {{ 0.0f }};
#pragma unroll
    for (int w = 0; w < mmvq_warps; ++w) {
        for (int kbx = (w*WARP_SIZE + lane)/lanes_per_block; kbx < blocks_per_row; kbx += blocks_per_iter) {
            const block_q8_1 * by = y + kbx*(QK_K/QK8_1) + iqs/2;
            int u[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                u[l] = get_int_b4(by->qs, l);
            }
            const float dy = __low2float(by->ds);
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                if (row0 + r >= nrows_x) {
                    continue;
                }
                const block * bx = x + r*stride_row_x + kbx;
                const float d = __half2float(bx->d) * dy;
                sums[r][w] += d * iqrows_sumi<type>(grid, bx, iqs, u);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        // MMVQ reads these partial sums from shared memory; __fadd_rn keeps the compiler from fusing the additions
        float sum = __fadd_rn(sums[r][0], sums[r][1]);
        sum = __fadd_rn(sum, sums[r][2]);
        sum = __fadd_rn(sum, sums[r][3]);
        sum = warp_reduce_sum<WARP_SIZE>(sum);
        if (lane == r && row0 + r < nrows_x) {
            dst[row0 + r] = sum;
        }
    }
}

// The 32 weights at iqs as 8 words of 4 signed bytes, and the scale of each half. Same decoding as iqrows_sumi.
template <ggml_type type, bool signs4 = false>
static __device__ __forceinline__ void iqrows_decode(
        const uint32_t * grid, const typename iqrows_traits<type>::block * b, const int iqs, int (&v)[8], int (&ls)[2]) {
    const auto negate = [](const uint32_t g, const uint32_t signs) {
        const uint32_t one = ((signs & 0x0F) * 0x00204081u) & 0x01010101u;
        return (int) ((g ^ (one * 0xFFu)) + one);
    };
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const uint32_t q[2]  = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
        const uint32_t qh    = b->qh[iqs/2];
        const uint32_t signs = get_int_b2(b->signs, iqs/2);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t idx = ((q[l/4] >> (8*(l%4))) & 0xFF) | ((qh << (8 - l)) & 0x100);
            v[l] = negate(grid[idx], signs >> (4*l));
        }
        ls[0] = ls[1] = 1 + 2*((b->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const uint32_t q[2]  = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
        const uint32_t aux32 = get_int_b2(b->qs, QK_K/16 + iqs/2);
        const uint32_t s4    = signs4 ? iqrows_signs_xxs(aux32) : 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint32_t idx   = q[l/4] >> (8*(l%4));
            const uint32_t signs = signs4 ? s4 >> (4*l) : iqrows_signs8(aux32 >> (7*l/2));
            v[l + 0] = negate(grid[idx & 0xFF],        signs);
            v[l + 1] = negate(grid[(idx >> 8) & 0xFF], signs >> 4);
        }
        ls[0] = ls[1] = aux32 >> 28;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint32_t q2    = get_int_b2(b->qs, iqs);
        const uint32_t aux32 = get_int_b2(b->qs, iqs + 1);
        const uint32_t s4    = signs4 ? iqrows_signs_xxs(aux32) : 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint2    g     = ((const uint2 *) grid)[(q2 >> (4*l)) & 0xFF];
            const uint32_t signs = signs4 ? s4 >> (4*l) : iqrows_signs8(aux32 >> (7*l/2));
            v[l + 0] = negate(g.x, signs);
            v[l + 1] = negate(g.y, signs >> 4);
        }
        ls[0] = ls[1] = aux32 >> 27 | 1;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint32_t q[2] = { (uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1) };
        const uint32_t s4   = signs4 ? iqrows_signs_xs(q[0], q[1]) : 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint32_t q2    = (q[l/4] >> (8*(l%4))) & 0xFFFF;
            const uint2    g     = ((const uint2 *) grid)[q2 & 0x1FF];
            const uint32_t signs = signs4 ? s4 >> (8*(l/2%2*2 + l/4)) : iqrows_signs8(q2 >> 9);
            v[l + 0] = negate(g.x, signs);
            v[l + 1] = negate(g.y, signs >> 4);
        }
        ls[0] = b->scales[iqs/2] & 0x0F;
        ls[1] = b->scales[iqs/2] >> 4;
    } else {
        static_assert(type == GGML_TYPE_IQ2_S, "unsupported type");
        const uint32_t qs    = get_int_b2(b->qs, iqs/2);
        const uint32_t qh    = b->qh[iqs/2];
        const uint32_t signs = get_int_b2(b->qs, QK_K/32 + iqs/2);
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
            const uint2 g = ((const uint2 *) grid)[((qs >> (4*l)) & 0xFF) | ((qh << (8 - l)) & 0x300)];
            v[l + 0] = negate(g.x, signs >> (4*l));
            v[l + 1] = negate(g.y, signs >> (4*l + 4));
        }
        ls[0] = b->scales[iqs/2] & 0x0F;
        ls[1] = b->scales[iqs/2] >> 4;
    }
}

// Same integer as iqrows_sumi, from the decoded weights and one column's activation.
template <ggml_type type>
static __device__ __forceinline__ int iqrows_sumi_decoded(const int (&v)[8], const int (&ls)[2], const int (&u)[8]) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        s0 = ggml_cuda_dp4a(v[l],     u[l],     s0);
        s1 = ggml_cuda_dp4a(v[l + 4], u[l + 4], s1);
    }
    if constexpr (type == GGML_TYPE_IQ3_S) {
        return (s0 + s1)*ls[0];
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return (ls[0]*(s0 + s1) + (s0 + s1)/2)/2;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return (s0 + s1)*ls[0]/8;
    } else {
        return (s0*ls[0] + s1*ls[1] + (s0 + s1)/2)/4;
    }
}

// One warp computes rows x cols products: x is the first of its rows, y and dst belong to column 0.
// mmvq_warps is the number of warps per row of the MMVQ kernel that would run instead, it sets the summation tree.
template <ggml_type type, int rows, int cols, int mmvq_warps, bool signs4 = false>
static __device__ __forceinline__ void iqrows_warp(
        const uint32_t * grid, const typename iqrows_traits<type>::block * x, const block_q8_1 * y, float * dst,
        const int blocks_per_row, const int row0, const int nrows_x, const int stride_row_x,
        const int stride_col_y, const int stride_col_dst) {
    constexpr int lanes_per_block = QK_K/32; // a lane takes 32 weights
    constexpr int blocks_per_iter = mmvq_warps*WARP_SIZE/lanes_per_block;

    const int lane = threadIdx.x;
    const int iqs  = 2*(lane % lanes_per_block);

    float sums[rows][cols];
#pragma unroll
    for (int w = 0; w < mmvq_warps; ++w) {
        float part[rows][cols] = {{ 0.0f }};
        for (int kbx = (w*WARP_SIZE + lane)/lanes_per_block; kbx < blocks_per_row; kbx += blocks_per_iter) {
            int   v[rows][8];
            int   ls[rows][2];
            float dx[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                if (row0 + r < nrows_x) {
                    const auto * bx = x + r*stride_row_x + kbx;
                    iqrows_decode<type, signs4>(grid, bx, iqs, v[r], ls[r]);
                    dx[r] = __half2float(bx->d);
                }
            }
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                const block_q8_1 * by = y + c*stride_col_y + kbx*(QK_K/QK8_1) + iqs/2;
                int u[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    u[l] = get_int_b4(by->qs, l);
                }
                const float dy = __low2float(by->ds);
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    if (row0 + r < nrows_x) {
                        const float d = dx[r] * dy;
                        part[r][c] += d * iqrows_sumi_decoded<type>(v[r], ls[r], u);
                    }
                }
            }
        }
        // MMVQ reads these partial sums from shared memory; __fadd_rn keeps the compiler from fusing the additions
#pragma unroll
        for (int r = 0; r < rows; ++r) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                sums[r][c] = w == 0 ? part[r][c] : __fadd_rn(sums[r][c], part[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows; ++r) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const float sum = warp_reduce_sum<WARP_SIZE>(sums[r][c]);
            if (lane == r && row0 + r < nrows_x) {
                dst[(int64_t) c*stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

// cols == 1: routed experts, one block row per (expert rank, token) route. cols > 1: a dense product, every column at once.
// The second launch bound caps the registers at 128 per thread, which keeps 4 blocks on an SM.
template <ggml_type type, int rows_per_warp, int cols, int mmvq_warps>
__launch_bounds__(IQROWS_NWARPS*WARP_SIZE, 4)
static __global__ void mul_mat_vec_iq_rows_multi(
        const void * vx, const block_q8_1 * vy, const int32_t * ids, float * dst,
        const int blocks_per_row, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int nchannels_y, const int stride_channel_y, const int stride_col_y,
        const int stride_channel_dst, const int stride_col_dst, const int n_ids, const int ids_stride) {
    using block = typename iqrows_traits<type>::block;
    constexpr int grid_words = iqrows_traits<type>::grid_words;

    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*IQROWS_NWARPS + threadIdx.y)*rows_per_warp;

    ggml_cuda_pdl_sync();

    const block      * x = (const block *) vx + (int64_t) row0*stride_row_x;
    const block_q8_1 * y = vy;
    if constexpr (cols == 1) {
        const int rank  = blockIdx.y % n_ids;
        const int token = blockIdx.y / n_ids;
        const int id    = ids[(int64_t) token*ids_stride + rank];
        dst += (int64_t) token*stride_col_dst + (int64_t) rank*stride_channel_dst;
        // a skipped route writes zeros, as in MMVQ
        if (id < 0) {
            if (lane < rows_per_warp && row0 + lane < nrows_x) {
                dst[row0 + lane] = 0.0f;
            }
            return;
        }
        x += (int64_t) id*stride_channel_x;
        y += (int64_t) token*stride_col_y + (int64_t) (rank % nchannels_y)*stride_channel_y;
    }

    __shared__ uint32_t grid[grid_words];
    const uint32_t * grid_global = iqrows_grid<type>();
#pragma unroll
    for (int i = threadIdx.y*WARP_SIZE + lane; i < grid_words; i += IQROWS_NWARPS*WARP_SIZE) {
        grid[i] = grid_global[i];
    }
    __syncthreads();

    if (row0 >= nrows_x) {
        return;
    }
    iqrows_warp<type, rows_per_warp, cols, mmvq_warps>(
        grid, x, y, dst, blocks_per_row, row0, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
}

// [IQROWS v2] rows of exactly 3 blocks (K = 768), 1 column. The row kernels above give a row one warp, so 8 of its 32 lanes idle.
// Here 8 lanes take a row and go through its 3 blocks, a warp computes 4 rows at once. The activation is loaded once per CUDA block.
// MMVQ sums lanes 16 apart first, then lanes 8 apart: (block 0 + block 2) + (block 1 + idle lanes), for 1, 2 and 4 warps per row alike.
template <ggml_type type>
static __device__ __forceinline__ void iqrows_warp_3blocks(
        const uint32_t * grid, const typename iqrows_traits<type>::block * x, const block_q8_1 * y, float * dst,
        const int nrows_x, const int stride_row_x, const int row_tiles) {
    constexpr int nblocks  = 3;
    constexpr int lanes    = QK_K/32; // a lane takes 32 weights
    constexpr int warp_row = WARP_SIZE/lanes;

    const int iqs = 2*(threadIdx.x % lanes);

    int   u[nblocks][8];
    float dy[nblocks];
#pragma unroll
    for (int k = 0; k < nblocks; ++k) {
        const block_q8_1 * by = y + k*(QK_K/QK8_1) + iqs/2;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            u[k][l] = get_int_b4(by->qs, l);
        }
        dy[k] = __low2float(by->ds);
    }

    for (int t = 0; t < row_tiles; ++t) {
        const int row0 = ((blockIdx.x*row_tiles + t)*IQROWS_NWARPS + threadIdx.y)*warp_row;
        if (row0 >= nrows_x) {
            break;
        }
        const int row = row0 + threadIdx.x/lanes;

        float part[nblocks] = { 0.0f };
        if (row < nrows_x) {
#pragma unroll
            for (int k = 0; k < nblocks; ++k) {
                const auto * bx = x + (int64_t) row*stride_row_x + k;
                const float d = __half2float(bx->d) * dy[k];
                part[k] += d * iqrows_sumi<type, true>(grid, bx, iqs, u[k]);
            }
        }
        // __fadd_rn keeps the compiler from fusing the additions; adding zero stands for the idle lanes, it turns -0 into 0
        float sum = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], 0.0f));
        sum = warp_reduce_sum<lanes>(sum);
        if (threadIdx.x % lanes == 0 && row < nrows_x) {
            dst[row] = sum;
        }
    }
}

// [IQROWS v2] mul_mat_vec_iq_rows_multi for 1 to 8 columns, where a CUDA block computes row_tiles groups of rows with one codebook copy.
// packed: iqrows_warp_3blocks instead of iqrows_warp.
template <ggml_type type, int rows_per_warp, int cols, int mmvq_warps, bool packed>
__launch_bounds__(IQROWS_NWARPS*WARP_SIZE, 4)
static __global__ void mul_mat_vec_iq_rows_v2(
        const void * vx, const block_q8_1 * vy, const int32_t * ids, float * dst,
        const int blocks_per_row, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int nchannels_y, const int stride_channel_y, const int stride_col_y,
        const int stride_channel_dst, const int stride_col_dst, const int n_ids, const int ids_stride, const int row_tiles) {
    using block = typename iqrows_traits<type>::block;
    constexpr int grid_words   = iqrows_traits<type>::grid_words;
    constexpr int rows_per_cta = IQROWS_NWARPS*rows_per_warp;

    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;

    ggml_cuda_pdl_sync();

    const block      * x = (const block *) vx;
    const block_q8_1 * y = vy;
    if constexpr (cols == 1) {
        const int rank  = blockIdx.y % n_ids;
        const int token = blockIdx.y / n_ids;
        const int id    = ids ? ids[(int64_t) token*ids_stride + rank] : rank;
        dst += (int64_t) token*stride_col_dst + (int64_t) rank*stride_channel_dst;
        // a skipped route writes zeros, as in MMVQ
        if (id < 0) {
            for (int i = tid; i < row_tiles*rows_per_cta; i += IQROWS_NWARPS*WARP_SIZE) {
                const int row = blockIdx.x*row_tiles*rows_per_cta + i;
                if (row < nrows_x) {
                    dst[row] = 0.0f;
                }
            }
            return;
        }
        x += (int64_t) id*stride_channel_x;
        y += (int64_t) token*stride_col_y + (int64_t) (rank % nchannels_y)*stride_channel_y;
    }

    __shared__ uint32_t grid[grid_words];
    const uint32_t * grid_global = iqrows_grid<type>();
#pragma unroll
    for (int i = tid; i < grid_words; i += IQROWS_NWARPS*WARP_SIZE) {
        grid[i] = grid_global[i];
    }
    __syncthreads();

    if constexpr (packed) {
        iqrows_warp_3blocks<type>(grid, x, y, dst, nrows_x, stride_row_x, row_tiles);
    } else {
        for (int t = 0; t < row_tiles; ++t) {
            const int row0 = ((blockIdx.x*row_tiles + t)*IQROWS_NWARPS + threadIdx.y)*rows_per_warp;
            if (row0 >= nrows_x) {
                break;
            }
            iqrows_warp<type, rows_per_warp, cols, mmvq_warps, true>(
                grid, x + (int64_t) row0*stride_row_x, y, dst, blocks_per_row, row0, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
        }
    }
}

static bool iqrows_env_on(const char * name) {
    const char * env = getenv(name);
    return env && *env ? strcmp(env, "0") != 0 : !ggml_defaults_legacy();
}

// Groups of rows per CUDA block. The grid keeps 8 blocks or more per SM where it can, so all SMs stay busy to the end.
// GGML_CUDA_IQ_ROWS_V2_TILES sets the number (for tuning and tests).
static int iqrows_row_tiles(const int64_t nblocks) {
    const char * env = getenv("GGML_CUDA_IQ_ROWS_V2_TILES");
    const int    n   = env ? atoi(env) : 0;
    return n > 0 ? std::min(n, 64) : (int) std::clamp<int64_t>(nblocks/(ggml_cuda_info().devices[ggml_cuda_get_device()].nsm*8), 1, 8);
}

// routes: (channel, column) pairs for cols == 1, otherwise 1. Returns false where v2 has nothing to gain; the caller launches v1.
template <ggml_type type, int rows_per_warp, int cols, int mmvq_warps>
static bool iqrows_v2_launch(const void * vx, const void * vy, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int stride_col_y, int stride_channel_dst, int stride_col_dst,
        int n_ids, int ids_stride, int routes, cudaStream_t stream) {
    if (!iqrows_env_on("GGML_CUDA_IQ_ROWS_V2")) {
        return false;
    }
    constexpr int  rows_per_cta = IQROWS_NWARPS*rows_per_warp;
    constexpr bool stored_signs = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S; // no sign bit to restore

    const int  blocks_per_row = ncols_x/QK_K;
    const int  row_tiles      = iqrows_row_tiles((int64_t) ((nrows_x + rows_per_cta - 1)/rows_per_cta)*routes);
    const bool packed         = rows_per_warp == 4 && cols == 1 && blocks_per_row == 3;
    if (row_tiles == 1 && stored_signs && !packed) {
        return false;
    }
    // Routed rows without idle lanes: v2 was 4 to 8% slower than v1 at K = 4096 on a 3080. GGML_CUDA_IQ_ROWS_V2=2 runs it anyway.
    if (ids && !packed) {
        const char * env = getenv("GGML_CUDA_IQ_ROWS_V2");
        if (!env || strcmp(env, "2") != 0) {
            return false;
        }
    }

    const int  rows_per_block = row_tiles*rows_per_cta;
    const dim3 blocks((nrows_x + rows_per_block - 1)/rows_per_block, routes);
    const dim3 threads(WARP_SIZE, IQROWS_NWARPS);
    const ggml_cuda_kernel_launch_params params(blocks, threads, 0, stream);
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params,
            vx, (const block_q8_1 *) vy, ids, dst, blocks_per_row, nrows_x, stride_row_x, stride_channel_x,
            nchannels_y, stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, n_ids, ids_stride, row_tiles);
    };
    if constexpr (rows_per_warp == 4 && cols == 1) {
        if (packed) {
            launch(mul_mat_vec_iq_rows_v2<type, 4, 1, 1, true>);
        } else {
            launch(mul_mat_vec_iq_rows_v2<type, 4, 1, mmvq_warps, false>);
        }
    } else {
        launch(mul_mat_vec_iq_rows_v2<type, rows_per_warp, cols, mmvq_warps, false>);
    }
    g_iqrows_v2_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <ggml_type type, int rows_per_warp>
static void iqrows_launch(const void * vx, const void * vy, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst, cudaStream_t stream) {
    if (iqrows_v2_launch<type, rows_per_warp, 1, 4>(vx, vy, ids, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x,
            nchannels_y, stride_channel_y, 0, stride_channel_dst, 0, nchannels_dst, 0, nchannels_dst, stream)) {
        return;
    }
    constexpr int rows_per_cta = IQROWS_NWARPS*rows_per_warp;
    const dim3 blocks((nrows_x + rows_per_cta - 1)/rows_per_cta, nchannels_dst);
    const dim3 threads(WARP_SIZE, IQROWS_NWARPS);
    const ggml_cuda_kernel_launch_params launch(blocks, threads, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_iq_rows<type, rows_per_warp>, launch,
        vx, (const block_q8_1 *) vy, ids, dst, ncols_x/QK_K, nrows_x, stride_row_x, stride_channel_x,
        nchannels_y, stride_channel_y, stride_channel_dst);
}

bool ggml_cuda_iqrows_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst,
        int cc, cudaStream_t stream) {
    if (!iqrows_env_on("GGML_CUDA_IQ_ROWS") || cc != 860) {
        return false;
    }

    const auto launch = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        constexpr bool iq3 = t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
        // rows per warp, measured on a 3080: more rows share the activation loads, fewer fill the card better
        const auto fn = ncols_x <= 1024 ? iqrows_launch<t, 4> : iq3 && ncols_x == 3072 ? iqrows_launch<t, 1> : iqrows_launch<t, 2>;
        fn(vx, vy_q8_1, ids, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x,
           nchannels_y, stride_channel_y, nchannels_dst, stride_channel_dst, stream);
        return true;
    };
    switch (type) {
        case GGML_TYPE_IQ2_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ3_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ3_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        default:                return false;
    }
}

bool ggml_cuda_iqrows_multi_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst, int ids_stride,
        int cc, cudaStream_t stream) {
    if (cc != 860 || ncols_dst < 2 || ncols_dst > 8 || !iqrows_env_on("GGML_CUDA_IQ_ROWS") || !iqrows_env_on("GGML_CUDA_IQ_ROW_MULTI")) {
        return false;
    }

    const auto launch = [&](auto type_tag, auto rows_tag, auto cols_tag, auto warps_tag) {
        constexpr int rows_per_warp = decltype(rows_tag)::value;
        constexpr int rows_per_cta  = IQROWS_NWARPS*rows_per_warp;
        if (iqrows_v2_launch<decltype(type_tag)::value, rows_per_warp, decltype(cols_tag)::value, decltype(warps_tag)::value>(
                vx, vy_q8_1, ids, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x, nchannels_y, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, nchannels_dst, ids_stride, ids ? nchannels_dst*ncols_dst : 1, stream)) {
            return;
        }
        const dim3 blocks((nrows_x + rows_per_cta - 1)/rows_per_cta, ids ? nchannels_dst*ncols_dst : 1);
        const dim3 threads(WARP_SIZE, IQROWS_NWARPS);
        const ggml_cuda_kernel_launch_params params(blocks, threads, 0, stream);
        ggml_cuda_kernel_launch(
            mul_mat_vec_iq_rows_multi<decltype(type_tag)::value, rows_per_warp, decltype(cols_tag)::value, decltype(warps_tag)::value>, params,
            vx, (const block_q8_1 *) vy_q8_1, ids, dst, ncols_x/QK_K, nrows_x, stride_row_x, stride_channel_x,
            nchannels_y, stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, nchannels_dst, ids_stride);
    };
    const auto launch_type = [&](auto type_tag) {
        constexpr ggml_type t = decltype(type_tag)::value;
        constexpr bool iq3 = t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
        constexpr std::integral_constant<int, 1> c1{};
        constexpr std::integral_constant<int, 2> c2{};
        constexpr std::integral_constant<int, 4> c4{};
        if (ids) {
            // MMVQ uses 1 warp per row for routed experts. Rows per warp as in ggml_cuda_iqrows_try.
            if (ncols_x <= 1024) {
                launch(type_tag, c4, c1, c1);
            } else if (iq3 && ncols_x == 3072) {
                launch(type_tag, c1, c1, c1);
            } else {
                launch(type_tag, c2, c1, c1);
            }
        } else {
            // MMVQ uses 4 warps per row for 2 to 4 columns and 2 warps for 5 to 8 columns
            switch (ncols_dst) {
                case 2: launch(type_tag, c2, std::integral_constant<int, 2>{}, c4); break;
                case 3: launch(type_tag, c2, std::integral_constant<int, 3>{}, c4); break;
                case 4: launch(type_tag, c2, std::integral_constant<int, 4>{}, c4); break;
                case 5: launch(type_tag, c2, std::integral_constant<int, 5>{}, c2); break;
                case 6: launch(type_tag, c2, std::integral_constant<int, 6>{}, c2); break;
                case 7: launch(type_tag, c2, std::integral_constant<int, 7>{}, c2); break;
                case 8: launch(type_tag, c2, std::integral_constant<int, 8>{}, c2); break;
            }
        }
        g_iqrows_multi_launches.fetch_add(1, std::memory_order_relaxed);
        return true;
    };
    switch (type) {
        case GGML_TYPE_IQ2_XXS: return launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ3_XXS: return launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ3_S:   return launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        default:                return false;
    }
}

#else

bool ggml_cuda_iqrows_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst,
        int cc, cudaStream_t stream) {
    GGML_UNUSED_VARS(type, vx, vy_q8_1, ids, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x,
        nchannels_y, stride_channel_y, nchannels_dst, stride_channel_dst, cc, stream);
    return false;
}

bool ggml_cuda_iqrows_multi_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst, int ids_stride,
        int cc, cudaStream_t stream) {
    GGML_UNUSED_VARS(type, vx, vy_q8_1, ids, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, nchannels_y, stride_channel_y, nchannels_dst, stride_channel_dst, ids_stride, cc, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

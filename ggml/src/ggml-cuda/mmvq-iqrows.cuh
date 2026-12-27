#pragma once

#include "common.cuh"

// [IQROWS] Single-column IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S x q8_1 as a row kernel for SM86.
// Four warps per CTA share one codebook copy in shared memory.
// Each warp computes 1, 2 or 4 whole rows and loads the activation once for them.
// The partial sums per lane and their order are those of the MMVQ kernel, so the output is bit-identical to MMVQ.
// On by default on SM86; GGML_CUDA_IQ_ROWS=0 or LLAMA_DEFAULTS=legacy turns it off.

// Strides are in blocks. ids != nullptr: channel c reads the weights of channel ids[c], ids[c] < 0 writes zeros.
// Returns false when the product is not covered; the caller keeps its path.
bool ggml_cuda_iqrows_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int stride_row_x, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst,
        int cc, cudaStream_t stream);

// The same types with 2 to 8 columns (speculative verify), also bit-identical to MMVQ. GGML_CUDA_IQ_ROW_MULTI=0 or
// GGML_CUDA_IQ_ROWS=0 turns it off.
// ids == nullptr: one 2D product, each weight is read and decoded once for all columns.
// ids != nullptr: route (channel c, column t) reads the weights of channel ids[t*ids_stride + c], a negative id writes zeros.
bool ggml_cuda_iqrows_multi_try(ggml_type type, const void * vx, const void * vy_q8_1, const int32_t * ids, float * dst,
        int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y, int stride_col_dst, int stride_channel_x,
        int nchannels_y, int stride_channel_y, int nchannels_dst, int stride_channel_dst, int ids_stride,
        int cc, cudaStream_t stream);

// Launches of the 2 to 8 column kernel so far, not counting CUDA graph replays (for tests).
int64_t ggml_cuda_iqrows_multi_launches();

// [IQROWS v2] On by default for both entry points above, bit-identical. GGML_CUDA_IQ_ROWS_V2=0 restores the v1 kernels and launch geometry.
// Rows of 3 blocks (K = 768) are packed 4 to a warp instead of leaving 8 of 32 lanes idle, a large product computes several groups of rows per
// codebook copy, and the sign bits of IQ2_XXS / IQ2_XS / IQ3_XXS are restored without __popc. Products with nothing to gain keep v1.
// GGML_CUDA_IQ_ROWS_V2_TILES=<n> sets the groups of rows per CUDA block. Launches so far, for 1 to 8 columns:
int64_t ggml_cuda_iqrows_v2_launches();

#pragma once

#include "common.cuh"
#include "topk-hist-direct-common.h"

// [TOPK_HIST12_FAST] Top-k from the maxima of 32-score blocks (GGML_CUDA_TOPK_HIST12_FAST, default on).
// For 8 to 32 rows of at least 131,072 scores the winners are found from one maximum per block instead of two full reads
// of the scores. The streaming prefill indexer writes the maxima behind its scores. Other scores are scanned once.
// Same result as the stock kernels. 0 restores them, and the indexer without maxima.

static constexpr int     TOPK_BLK          = 32;
static constexpr int64_t TOPK_BLK_MIN_COLS = 131072;     // shorter rows: two full reads are cheap enough
static constexpr int64_t TOPK_BLK_MAX_COLS = 1LL << 20;  // a column and its 12-bit bin fit in 32 bits, a block number in 16
static constexpr int     TOPK_BLK_MIN_ROWS = 8;          // decode batches keep the stock kernels
static constexpr int     TOPK_BLK_CAND_CAP = 16384;      // scores per row that reach the bound; with more, blocks are read twice

static TOPK_HIST_HD int topk_blk_count(const int ncols) {
    return (ncols + TOPK_BLK - 1) / TOPK_BLK;
}

// Row stride of the block maxima, in floats: rows are read as float4.
static TOPK_HIST_HD int topk_blk_stride(const int ncols) {
    return (topk_blk_count(ncols) + 3) & ~3;
}

static constexpr bool ggml_cuda_topk_blk_fits(int64_t ncols, int64_t nrows) {
    return ncols % 4 == 0 && ncols >= TOPK_BLK_MIN_COLS && ncols <= TOPK_BLK_MAX_COLS &&
           nrows >= TOPK_BLK_MIN_ROWS && nrows <= TOPK_HIST_MAX_ROWS;
}

// A LIGHTNING_INDEXER output of this shape is allocated with room for its block maxima behind the scores.
static inline bool ggml_cuda_lid_has_block_max(const ggml_tensor * t) {
    return t->op == GGML_OP_LIGHTNING_INDEXER && t->type == GGML_TYPE_F32 && t->view_src == nullptr && t->ne[2] == 1 &&
           ggml_is_contiguous(t) && ggml_cuda_topk_blk_fits(t->ne[0], t->ne[1]*t->ne[3]);
}

static inline size_t ggml_cuda_lid_block_max_size(const ggml_tensor * t) {
    return (size_t) topk_blk_stride((int) t->ne[0])*t->ne[1]*t->ne[3]*sizeof(float);
}

// Read at each launch, for A/B tests.
bool ggml_cuda_topk_hist12_fast_enabled();

// The indexer node that wrote its block maxima last in the running graph evaluation, or nullptr. Set at each launch of the
// streaming prefill indexer, reset when an evaluation starts and ends. Per thread: one thread launches a whole evaluation.
void                ggml_cuda_lid_block_max_set(const ggml_tensor * lid);
const ggml_tensor * ggml_cuda_lid_block_max_get();

// Fast top-k launches: with maxima written by the indexer, and with a scan of its own. For tests.
uint64_t ggml_cuda_topk_hist12_fast_launches(bool from_indexer);

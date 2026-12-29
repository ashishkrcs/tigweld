#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

// Weights in tiles of 4 rows and 512 values (TIGWELD_TILES): the same bits and the same size as the usual format, in the order in which a matmul with few columns needs them.
// Such a tensor has GGML_TENSOR_FLAG_TILES, only MUL_MAT can read it.
static inline bool ggml_cuda_is_tiled(const ggml_tensor * t) {
    return t != nullptr && ((t->view_src != nullptr ? t->view_src : t)->flags & GGML_TENSOR_FLAG_TILES) != 0;
}

// The columns [a, b) of these rows are contiguous if a and b are multiples of 512
static constexpr int GGML_CUDA_TILE_ROWS = 4;

// false if there are no tiles for such a matrix on the current device, else the device can use them after this
bool ggml_cuda_tiles_init(ggml_type type, int64_t ncols, int64_t nrows);

// host: rows of the usual format to tiles. The rows of src are stride bytes apart
void ggml_cuda_tiles_pack(ggml_type type, int64_t ncols, int64_t nrows, const void * src, size_t stride, void * dst);

// Brings the weights of t into tiles, returns false if there are none for it. The current device must be the one of t, and no graph can run at this time.
bool ggml_cuda_tiles_convert(ggml_tensor * t);

// ggml_cuda_mul_mat_vec_q can read the tiles as they are, else the matmul needs the usual format
bool ggml_cuda_tiles_direct(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// y: src1 as block_q8_1
void ggml_cuda_mul_mat_vec_tiles(const ggml_tensor * src0, const void * y, float * dst, int64_t ncols, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

// a kernel for many columns that reads the tiles too, for rows in multiples of 512. The weights are rounded a little, NMSE of the result 2e-4 or less
bool ggml_cuda_tiles_wide(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_tiles_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the memory that it takes for src1, and for sums
size_t ggml_cuda_tiles_wide_size(const ggml_tensor * src1);
size_t ggml_cuda_tiles_wide_parts(int device);

// device: the table of a type, nullptr if it has none
struct tile_lines;
const tile_lines * ggml_cuda_tiles_lines(ggml_type type);

// The other kernels for many columns need the usual format: writes the rows [first, first + nrows) of t to dst
void ggml_cuda_tiles_unpack(const ggml_tensor * t, int64_t first, int64_t nrows, void * dst, cudaStream_t stream);

// such a matmul does this for so many rows at a time
int64_t ggml_cuda_tiles_max_rows(const ggml_tensor * src0, const ggml_tensor * src1);

// The memory of the graph for the buffers of this matmul, or nullptr: extra points to it, and its own extra to itself
static inline const ggml_tensor * ggml_cuda_op_scratch(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->extra == nullptr) {
        return nullptr;
    }
    const ggml_tensor * t = (const ggml_tensor *) node->extra;
    return t->extra == t ? t : nullptr;
}

// graph_optimize: takes the memory for the usual format and for src1 from the pool once, so that a lack of memory is seen with the first graph
void ggml_cuda_tiles_reserve(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

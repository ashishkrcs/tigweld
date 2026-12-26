#pragma once

#include "common.cuh"

// Matmul of an IQ1, IQ2, IQ3 or Q2_0 matrix with up to 16 columns, for Turing and rows of 4096, 6656 or 19968 values.
// y: src1 as block_q8_1. Returns false if the matmul needs the general kernel.
bool ggml_cuda_mul_mat_vec_q_wide_try(
        ggml_type type, const void * x, const void * y, float * dst, int64_t ncols_x, int64_t nrows, int64_t ncols,
        size_t row_size, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

bool ggml_cuda_mul_mat_vec_q_wide_supported(ggml_type type, const void * x, int64_t ncols_x, int64_t nrows, int64_t ncols);

// The same for up to 3 columns and rows of 1536 to 4096 values, all IQ types but IQ1_S. See mmvq-lane.cuh
// list: row i of dst is row list[i] of the matrix, nullptr for all rows
bool ggml_cuda_mul_mat_vec_q_lane_try(
        ggml_type type, const void * x, const void * y, float * dst, int64_t ncols_x, int64_t nrows, int64_t ncols,
        size_t row_size, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream, const int32_t * list = nullptr);

bool ggml_cuda_mul_mat_vec_q_lane_supported(ggml_type type, const void * x, int64_t ncols_x, int64_t nrows, int64_t ncols);

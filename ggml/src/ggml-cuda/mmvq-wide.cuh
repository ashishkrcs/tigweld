#pragma once

#include "common.cuh"

struct ggml_backend_cuda_context;

// Matmul of an IQ1, IQ2, IQ3, Q2_0, Q2_K or Q3_K matrix with up to 8, 12 or 16 columns (see wide_cols_max), for Turing and rows of 4096 or more values in steps of 512.
// TIGWELD_MMVQ_WIDE=2 adds rows of 3072 values (not for Q2_K and Q3_K) and the lane kernel below.
// y: src1 as block_q8_1. Returns false if the matmul needs the general kernel.
bool ggml_cuda_mul_mat_vec_q_wide_try(
        ggml_type type, const void * x, const void * y, float * dst, int64_t ncols_x, int64_t nrows, int64_t ncols,
        size_t row_size, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

bool ggml_cuda_mul_mat_vec_q_wide_supported(ggml_type type, const void * x, int64_t ncols_x, int64_t nrows, int64_t ncols);

// The same for up to 3 columns and rows of 1536 to 4096 values, all IQ types but IQ1_S and IQ4_NL. See mmvq-lane.cuh
// list: row i of dst is row list[i] of the matrix, nullptr for all rows
bool ggml_cuda_mul_mat_vec_q_lane_try(
        ggml_type type, const void * x, const void * y, float * dst, int64_t ncols_x, int64_t nrows, int64_t ncols,
        size_t row_size, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream, const int32_t * list = nullptr);

bool ggml_cuda_mul_mat_vec_q_lane_supported(ggml_type type, const void * x, int64_t ncols_x, int64_t nrows, int64_t ncols);

// TIGWELD_MMVQ_FLOW=1: rows of 3072 values, up to 3 columns, the types of the lane kernel, where it is faster than the others. 2: also where it is not. See mmvq-flow.cuh
bool ggml_cuda_mul_mat_vec_q_flow_try(
        ggml_type type, const void * x, const void * y, float * dst, int64_t ncols_x, int64_t nrows, int64_t ncols, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

// matmuls behind each other that read the same src1 go into one launch, returns the number of nodes to skip
int ggml_cuda_try_fuse_mul_mat_flow(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

#pragma once

#include "common-context.cuh"

// the QSA cell selection of a few tokens: get_rows of the pooled keys, lightning indexer, top_k and both top_k_rows as two kernels
struct ggml_cuda_qsa_select_args {
    const ggml_tensor * keys;    // q8_0 [128, n_cells], the pooled keys in the cache
    const ggml_tensor * cells;   // i32  [n_pool], the row of each key
    const ggml_tensor * q;       // f32  [128, 4, n_tokens]
    const ggml_tensor * visible; // f16  [n_pool, n_tokens]
    const ggml_tensor * members; // i32  [4, n_pool]
    const ggml_tensor * extra;   // i32  [n_extra, n_tokens]
    ggml_tensor *       rows;    // i32  [n_res, n_tokens]
    ggml_tensor *       mask;    // f16  [n_res, n_tokens]
    float               weight;  // of each head
    int                 n_top;
    int                 n_kv;
};

bool ggml_cuda_qsa_select_supported(const ggml_cuda_qsa_select_args & args);

void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, const ggml_cuda_qsa_select_args & args);

// ggml_internal_qsa_rows: the same selection for one sequence, without lists of the keys and their cells in the graph
bool ggml_cuda_qsa_rows_supported(const ggml_tensor * op);

void ggml_cuda_op_qsa_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// ggml_internal_kv_slots: lists of cells to lists of rows in the K/V store of the sparse attention
bool ggml_cuda_kv_slots_supported(const ggml_tensor * op);

void ggml_cuda_op_kv_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// ggml_internal_kv_stage: the listed rows of K and V from host memory to a tensor with one row per cell
bool ggml_cuda_kv_stage_supported(const ggml_tensor * op);

void ggml_cuda_op_kv_stage(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the row lists and their mask with one run of the kernels, returns the number of nodes to skip
int ggml_cuda_try_fuse_qsa_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

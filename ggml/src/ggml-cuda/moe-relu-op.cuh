#pragma once

#include "common.cuh"
#include "ggml-moe-rows.h"

struct ggml_backend_cuda_context;

// the experts of a MoE layer without a gate for a few tokens, see moe-relu.cuh. Strides of the experts in bytes, the others in values
struct ggml_cuda_moe_relu_params {
    ggml_type     type_up;
    ggml_type     type_down;
    const void *  up;
    const void *  down;
    const float * x;
    const int *   ids;
    const float * w;
    float *       dst;
    size_t        stride_up;
    size_t        stride_down;
    uint32_t      stride_x;
    uint32_t      stride_ids;
    uint32_t      stride_w;
    uint32_t      stride_dst;
    int           n_slots;
    int           n_tokens;
    float         clamp;
};

bool   ggml_cuda_moe_relu_supported(ggml_type type_up, ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t n_slots, int64_t n_tokens);
size_t ggml_cuda_moe_relu_scratch(int64_t n_slots, int64_t n_tokens);
void   ggml_cuda_moe_relu_launch(const ggml_cuda_moe_relu_params & p, void * scratch, cudaStream_t stream);

// the same for the batch of a prompt, see moe-relu-pp.cu. rows: the rows of the experts that the table maps to the device, n_pos: positions of the experts,
// mem: device memory that nothing else uses, the batch is computed in parts if it has less than ggml_cuda_moe_relu_pp_mem() for all rows
bool   ggml_cuda_moe_relu_pp_supported(const ggml_cuda_moe_relu_params & p, int64_t n_embd, int64_t n_ff);
size_t ggml_cuda_moe_relu_pp_mem(int64_t n_embd, int64_t n_ff, int64_t n_rows);
// before a copy between the host and the device: the queue can wait for the uploads of another one (see ggml_moe_rows::number), and a copy behind that wait can block these uploads
void   ggml_cuda_moe_before_copy(const ggml_backend_cuda_context & ctx);
void   ggml_cuda_moe_relu_pp(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_relu_params & p, const ggml_moe_rows & rows, int64_t n_embd, int64_t n_ff,
        int64_t n_pos, void * mem, size_t mem_size);

// down matrices of experts from the form by columns of the host (see ggml_cpu_moe_relu_to_columns) to the form of the model file, see moe-relu-rows.cu
// at most GGML_CUDA_MOE_ROWS_MAX matrices of the same type and shape, returns false if there is no kernel for them, also with count = 0
#define GGML_CUDA_MOE_ROWS_MAX 8
bool ggml_cuda_moe_down_to_rows(cudaStream_t stream, ggml_type type, int64_t n_rows, int64_t n, int count, const void * const * src, void * const * dst);

#pragma once

#include "common.cuh"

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

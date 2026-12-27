#pragma once

#include "common.cuh"

// ggml_flash_attn_ext_lists: each query reads only the K/V rows of its list
bool ggml_cuda_flash_attn_ext_lists_supported(int device, const ggml_tensor * dst);

// with room for FP16 copies of the K/V rows
size_t ggml_cuda_flash_attn_ext_lists_get_alloc_size(const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_lists(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

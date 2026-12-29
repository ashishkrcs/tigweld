#pragma once

#include "common-context.cuh"

// Attention over many K/V cells for 32 Q heads and 2 K/V heads of 128 values, K and V in Q4_0. Each token sees the first cells, how many is in an I32 mask.
// TIGWELD_FATTN_LONG=n: used from n cells on, 0 is off.
bool ggml_cuda_flash_attn_ext_long_supported(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_long(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

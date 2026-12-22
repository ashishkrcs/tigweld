#pragma once

#include "common-context.cuh"

// kernel that reads each K/V row once for all Q heads of a K/V head (TIGWELD_FATTN_GQA=1)
bool ggml_cuda_flash_attn_ext_gqa_supported(const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_gqa(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

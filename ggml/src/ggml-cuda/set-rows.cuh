#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256
#define CUDA_SET_ROWS_QUANT_BLOCK_SIZE 32 // a thread writes a whole block of the type, so few rows need few threads

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

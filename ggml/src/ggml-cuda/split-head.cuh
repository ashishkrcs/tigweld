#pragma once
#include "common-context.cuh"
#include "ggml-split-head.h"

// see ggml_backend_split_head_t
bool ggml_backend_cuda_split_head(ggml_backend_t backend, const ggml_split_head * head, const ggml_tensor * logits, const ggml_tensor * x, int k, int cap, ggml_split_head_logit * out, int32_t * n_cand);

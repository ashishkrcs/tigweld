#pragma once
#include "common-context.cuh"

#include "ggml-backend-impl.h"

// TIGWELD_Q8_SHARE=1: small batches quantize the input of the matmuls once for all matmuls that read it, see [TAG_CONVERT_SCRATCH].
// Chains of small ops that make such an input run as one kernel that also writes the q8_1 rows.
bool ggml_cuda_q8_share_enabled();

// called from graph_optimize
void ggml_cuda_q8_share_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the chains, returns the number of nodes to skip
int ggml_cuda_try_fuse_q8_share(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// TIGWELD_GDN_FUSE: a recurrent layer between its two big matmuls as one kernel (gdn-block.cuh), returns the number of nodes to skip
int ggml_cuda_try_fuse_gdn_block(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// called from graph_optimize: what this kernel reads stays allocated until its result
void ggml_cuda_gdn_block_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// single ops that can write the q8_1 rows, false if the usual kernel must run
bool ggml_cuda_op_dsv4_hc_pre_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_swiglu_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

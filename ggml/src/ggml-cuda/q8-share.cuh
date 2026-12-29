#pragma once
#include "common-context.cuh"

#include "ggml-backend-impl.h"

// TIGWELD_Q8_SHARE=1: small batches quantize the input of the matmuls once for all matmuls that read it, see [TAG_CONVERT_SCRATCH].
// Chains of small ops that make such an input run as one kernel that also writes the q8_1 rows.
bool ggml_cuda_q8_share_enabled();

// the scratch for the q8_1 rows of t, null if no matmul wants them. After the start of a kernel that writes them: ggml_cuda_q8_written.
// padded: the rows have zero blocks up to a multiple of MATRIX_ROW_PADDING values
block_q8_1 * ggml_cuda_q8_scratch(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor *& scratch, bool padded = false);
void         ggml_cuda_q8_written(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor * scratch, bool padded = false);

// called from graph_optimize
void ggml_cuda_q8_share_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the chains, returns the number of nodes to skip
int ggml_cuda_try_fuse_q8_share(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// TIGWELD_GDN_FUSE: a recurrent layer between its two big matmuls as one kernel (gdn-block.cuh), returns the number of nodes to skip
int ggml_cuda_try_fuse_gdn_block(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// called from graph_optimize: what this kernel reads stays allocated until its result
void ggml_cuda_gdn_block_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
void ggml_cuda_hc_mix_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the place in pinned host memory where the host wants t, else null. The kernel that asks must write it. end: the last node of this kernel, a later node must not have the same place
void * ggml_cuda_host_memory(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int end, const ggml_tensor * t);

// in a record: the kernel that was just queued can tell the host itself that its results are there. It has one argument, at byte `at` of it is the pointer to the flag
void ggml_cuda_flag_kernel_set(ggml_backend_cuda_context & ctx, const void * args, size_t size, size_t at);

// that kernel gets the flag, false if something else was queued behind it
bool ggml_cuda_router_set_flag(ggml_backend_cuda_context & ctx, uint32_t * flag);

// TIGWELD_ASK_NEXT=<KiB>: a kernel asks for the start of what the next kernel reads (next-read.cuh). Called for each node, a matmul at node i can use it
void ggml_cuda_next_read_set(const ggml_cgraph * cgraph, int i);

// device memory for the counter of the barrier of a kernel, it stays 0 between the kernels. Null: too many contexts
// 0: hc_mix_q8, 1: moe_router, 8 to 23: gdn_block, 24: attn_front, 25 to 29: nemo_hand
uint32_t * ggml_cuda_barrier_counter(const ggml_backend_cuda_context & ctx, int index);

// TIGWELD_ATTN_FUSE: the front of an attention layer with a block index as one kernel (attn-front.cuh), returns the number of nodes to skip
int ggml_cuda_try_fuse_attn_front(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// called from graph_optimize: puts the nodes of this kernel next to each other, what it reads stays allocated until its last result
void ggml_cuda_attn_front_optimize(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// single ops that can write the q8_1 rows, false if the usual kernel must run
bool ggml_cuda_op_dsv4_hc_pre_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_swiglu_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

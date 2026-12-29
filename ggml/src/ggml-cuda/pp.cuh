#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

struct ggml_cuda_ssm_conv_state;
struct ggml_cuda_gated_delta_net_prologue;

// TIGWELD_PP: kernels for the large batches of a prompt on Turing GPUs, off by default.
// 1: all, else bits to test the parts: 2 the recurrent op, 4 the hyper-connections, 8 Q8_0 matmuls, 16 the conv in front of the recurrent op,
// 32 the gated norm behind it, 64 the selection of the sparse attention, 128 the experts, 256 the sparse attention, 512 matmuls with BF16 and F32 weights,
// 1024 matmuls with packed inputs: one scale per 256 activations instead of 32, so 1 does not include it, 2048 the attention over lists of rows
// TIGWELD_PP_MIN: smallest number of tokens
enum ggml_cuda_pp_part {
    GGML_CUDA_PP_GDN    = 2,
    GGML_CUDA_PP_HC     = 4,
    GGML_CUDA_PP_MM     = 8,
    GGML_CUDA_PP_CONV   = 16,
    GGML_CUDA_PP_NORM   = 32,
    GGML_CUDA_PP_QSA    = 64,
    GGML_CUDA_PP_MOE    = 128,
    GGML_CUDA_PP_FATTN  = 256,
    GGML_CUDA_PP_FMM    = 512,
    GGML_CUDA_PP_PACKED = 1024,
    GGML_CUDA_PP_LISTS  = 2048,
};

bool ggml_cuda_pp_enabled(ggml_cuda_pp_part part, int64_t n_tokens);
void ggml_cuda_pp_count(ggml_cuda_pp_part part); // for TIGWELD_PP_LOG

// graph_optimize: memory for the packed inputs
void ggml_cuda_pp_packed_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// node: a MUL_MAT, true if it runs with packed inputs
bool ggml_cuda_pp_packed_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// dst = src0*src1 with packed inputs (pp-packed.cu), false if another kernel must run
bool ggml_cuda_pp_mul_mat_packed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// dst = src0*src1 for Q8_0 weights, false if the usual kernel must run
bool ggml_cuda_pp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the same for BF16 and F32 weights
bool ggml_cuda_pp_mul_mat_float(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the attention of the image encoder, false if the usual kernel must run
bool ggml_cuda_pp_image_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// and for the experts: Q2_0, Q2_K and Q3_K weights
bool ggml_cuda_pp_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// attention with one list of cells per 8 tokens, for any number of tokens. It reads the Q8_0 caches, so it needs no FP16 copies of them behind dst
bool ggml_cuda_pp_flash_attn_supported(int device, const ggml_tensor * dst);
void ggml_cuda_pp_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// ggml_cuda_op_ssm_conv_state for more than 32 tokens
void ggml_cuda_pp_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

// a store of the first rows of an input of the recurrent op (rs_replay)
struct ggml_cuda_pp_gdn_store {
    float * data;
    int64_t nb1; // head stride in floats
    int64_t nb2; // token stride in floats
};

bool ggml_cuda_pp_gated_delta_net_supported(const ggml_tensor * gdn);

// the stores of k, v, the gate and beta behind the store of the state, which is skip nodes after the op. Returns the new number of nodes to skip
int ggml_cuda_pp_match_gdn_stores(const ggml_cgraph * cgraph, int gdn_idx, int skip, ggml_cuda_pp_gdn_store * st, int64_t & n_st);

// the recurrent op with its prologue. st: stores of k, v, the gate and beta for the first n_st tokens
void ggml_cuda_pp_gated_delta_net(ggml_backend_cuda_context & ctx, const ggml_tensor * gdn, float * state_out,
        const ggml_cuda_gated_delta_net_prologue & pro, const ggml_cuda_pp_gdn_store * st, int64_t n_st);

// ggml_internal_qsa_rows with one row list per 8 tokens, for any number of tokens. work: ggml_cuda_pp_qsa_rows_work(n) bytes per key,
// n (a multiple of 8) is the number of tokens that go through the kernels at once
size_t ggml_cuda_pp_qsa_rows_work(int n_slice);
void   ggml_cuda_pp_qsa_rows(ggml_backend_cuda_context & ctx, const char * q, const char * keys, const int32_t * cells, char * rows, char * mask, char * work, size_t n_work,
        float weight, int n_max, int n_tokens, int n_top, int n_res, int64_t nbq1, int64_t nbq2);

// the chains, returns the number of nodes to skip
int ggml_cuda_try_fuse_pp(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

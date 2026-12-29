#include "group-conv.cuh"
#include "fusion.cuh"
#include "ggml-impl.h"

#define GROUP_CONV_BLOCK_SIZE 128

struct group_conv_args {
    const float * x;
    const float * coeff; // of the first tap, the ones of the second tap are s_tap later
    const float * base;
    const float * residual;
    float       * dst;

    int n_embd;
    int group;    // values with the same coefficient
    int s_tap;
    int s_token;  // between the coefficients of two tokens
    int n_tokens; // of a block
};

// a thread computes a column of a block of tokens. The operations are rounded as in the kernels of the single nodes
template <bool has_residual>
static __global__ void k_group_conv2(const group_conv_args args) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;

    if (i >= args.n_embd) {
        return;
    }

    const float base0 = args.base[i];
    const float base1 = args.base[args.n_embd + i];

    float prev = 0.0f;

    for (int j = 0; j < args.n_tokens; ++j) {
        const size_t t = (size_t) blockIdx.y*args.n_tokens + j;

        const float * coeff = args.coeff + t*args.s_token + i/args.group;

        const float cur = args.x[t*args.n_embd + i];
        const float w0  = __fadd_rn(coeff[0],          base0);
        const float w1  = __fadd_rn(coeff[args.s_tap], base1);

        float y = __fadd_rn(__fmul_rn(cur, w0), __fmul_rn(prev, w1));
        if constexpr (has_residual) {
            y = __fadd_rn(y, args.residual[t*args.n_embd + i]);
        }
        args.dst[t*args.n_embd + i] = y;

        prev = cur;
    }
}

int ggml_cuda_try_fuse_group_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_REPEAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_PAD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD,
    };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);

    int idx[n_ops];
    int n = 0;
    for (int j = i; j < cgraph->n_nodes && n < n_ops; ++j) {
        if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            continue;
        }
        if (cgraph->nodes[j]->op != ops[n]) {
            break;
        }
        idx[n++] = j;
    }
    if (n < n_ops - 1) {
        return 0;
    }

    const ggml_tensor * coeffs  = cgraph->nodes[idx[0]];
    const ggml_tensor * weights = cgraph->nodes[idx[1]];
    const ggml_tensor * term0   = cgraph->nodes[idx[2]];
    const ggml_tensor * shifted = cgraph->nodes[idx[3]];
    const ggml_tensor * term1   = cgraph->nodes[idx[4]];
    const ggml_tensor * sum     = cgraph->nodes[idx[5]];

    const ggml_tensor * coeff   = coeffs->src[0];
    const ggml_tensor * base    = weights->src[1];
    const ggml_tensor * x       = term0->src[0];
    const ggml_tensor * weight0 = term0->src[1];
    const ggml_tensor * values1 = term1->src[0];
    const ggml_tensor * weight1 = term1->src[1];
    const ggml_tensor * moved   = shifted->src[0];

    const int64_t group    = coeffs->ne[0];
    const int64_t n_groups = coeffs->ne[1];
    const int64_t n_embd   = x->ne[0];
    const int64_t n_rows   = x->ne[1];
    const int64_t n_tokens = shifted->ne[1];

    const ggml_tensor * tensors[] = { coeffs, weights, term0, shifted, term1, sum, coeff, base, x, weight0, values1, weight1, moved };
    for (const ggml_tensor * t : tensors) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // coefficients of the groups + base, for two taps
    if (coeff->ne[0] != 1 || coeff->ne[1] != n_groups || coeffs->ne[2] != 2 || coeff->ne[2] != 2 || coeffs->ne[3] != n_rows || coeff->ne[3] != n_rows ||
        coeff->nb[1] != sizeof(float) || group*n_groups != n_embd || !ggml_is_contiguous(coeffs) || !ggml_is_contiguous(weights) ||
        weights->src[0] != coeffs || !ggml_is_contiguous(base) || base->ne[0] != group || base->ne[1] != n_groups || base->ne[2] != 2 || base->ne[3] != 1) {
        return 0;
    }
    // the weights of a tap are a view with the stride of a token
    const auto is_tap = [&](const ggml_tensor * t, int tap) {
        return t->view_src == weights && t->view_offs == tap*weights->nb[2] && t->ne[0] == n_embd && t->ne[1] == n_rows && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[1] == weights->nb[3];
    };
    if (!is_tap(weight0, 0) || !is_tap(weight1, 1) || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1) {
        return 0;
    }
    // the values of the second tap are the ones of the token before, zero for the first token of a block
    const int32_t * pad = shifted->op_params;
    if (pad[0] != 0 || pad[1] != 0 || pad[2] != 1 || pad[3] != 0 || pad[4] != 0 || pad[5] != 0 || pad[6] != 0 || pad[7] != 0 || pad[8] != 0 ||
        moved->data != x->data || moved->ne[0] != n_embd || moved->ne[1] != n_tokens - 1 || moved->nb[1] != x->nb[1] || moved->nb[2] != n_tokens*x->nb[1] ||
        shifted->ne[2]*n_tokens != n_rows || shifted->ne[3] != 1 || !ggml_is_contiguous(shifted) ||
        values1->data != shifted->data || !ggml_are_same_shape(values1, x) || !ggml_is_contiguous(values1)) {
        return 0;
    }
    if (sum->src[0] != term0 || sum->src[1] != term1 || !ggml_are_same_shape(sum, x) || !ggml_is_contiguous(sum)) {
        return 0;
    }

    // nothing else reads the results in between
    const auto n_uses = [&](const ggml_tensor * t) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return -1;
        }
        for (int j = i; j <= idx[5]; ++j) {
            if (cgraph->nodes[j] == t) {
                return ggml_node_get_use_count(cgraph, j);
            }
        }
        return -1;
    };
    if (n_uses(coeffs) != 1 || n_uses(weights) != 2 || n_uses(weight0) != 1 || n_uses(weight1) != 1 || n_uses(term0) != 1 || n_uses(term1) != 1 || n_uses(shifted) != 1 ||
        (values1 != shifted && n_uses(values1) != 1)) {
        return 0;
    }

    const ggml_tensor * residual = nullptr;
    int last = 5;
    if (n == n_ops && n_uses(sum) == 1) {
        const ggml_tensor * add = cgraph->nodes[idx[6]];
        const ggml_tensor * r   = add->src[1];
        if (add->src[0] == sum && r != sum && r->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && ggml_are_same_shape(r, x) && ggml_are_same_shape(add, x) &&
            ggml_is_contiguous(r) && ggml_is_contiguous(add)) {
            residual = r;
            last     = 6;
        }
    }
    ggml_tensor * dst = cgraph->nodes[idx[last]];

    // a thread reads the values of a token before it writes the result of this token, so the result can take their place
    const auto in_the_way = [&](const ggml_tensor * t, bool same_place) {
        return ggml_cuda_tensors_overlap(dst, t) && !(same_place && dst->data == t->data);
    };
    if (in_the_way(x, true) || in_the_way(coeff, false) || in_the_way(base, false) || (residual && in_the_way(residual, true))) {
        return 0;
    }

    group_conv_args args;
    args.x        = (const float *) x->data;
    args.coeff    = (const float *) coeff->data;
    args.base     = (const float *) base->data;
    args.residual = residual ? (const float *) residual->data : nullptr;
    args.dst      = (float *) dst->data;
    args.n_embd   = (int) n_embd;
    args.group    = (int) group;
    args.s_tap    = (int) (coeff->nb[2]/sizeof(float));
    args.s_token  = (int) (coeff->nb[3]/sizeof(float));
    args.n_tokens = (int) n_tokens;

    const dim3 grid((n_embd + GROUP_CONV_BLOCK_SIZE - 1)/GROUP_CONV_BLOCK_SIZE, n_rows/n_tokens);
    if (residual) {
        k_group_conv2<true> <<<grid, GROUP_CONV_BLOCK_SIZE, 0, cuda_ctx->stream()>>>(args);
    } else {
        k_group_conv2<false><<<grid, GROUP_CONV_BLOCK_SIZE, 0, cuda_ctx->stream()>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());

    return idx[last] - i;
}

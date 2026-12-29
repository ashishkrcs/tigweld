#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "ffn-ends.cuh"
#include "fusion.cuh"
#include "gdn-block.cuh"
#include "graph.cuh"
#include "hc-mix.cuh"
#include "hc-mix-host.cuh"
#include "match-utils.cuh"
#include "mmvq.cuh"
#include "moe-router.cuh"
#include "nemo-op.cuh"
#include "q8-share.cuh"
#include "q8-store.cuh"
#include "shexp-block.cuh"
#include "unary.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

// 1: all, else bits to test the parts: 2 HC_PRE, 4 SWIGLU, 8/16/32 the chains of q8_chain_kind, 64 only the sharing between matmuls
static int q8_share_mask() {
    static const int mask = [] {
        const char * env = getenv("TIGWELD_Q8_SHARE");
        const int v = env != nullptr ? atoi(env) : 0;
        return v == 1 ? 63 : v;
    }();
    return mask;
}

bool ggml_cuda_q8_share_enabled() {
    return q8_share_mask() != 0;
}

//
// kernels, the q8_1 rows have the same bits as from quantize_q8_1
//

// one value per lane, the warp makes block i/32
static __device__ __forceinline__ void q8_store(block_q8_1 * y, const int64_t i, const float v) {
    const float  amax = warp_reduce_max<QK8_1>(fabsf(v));
    const float  d    = amax / 127.0f;
    const int8_t q    = amax == 0.0f ? 0 : roundf(v / d);
    const int    sum  = warp_reduce_sum<QK8_1, true>((int) q);

    block_q8_1 & b = y[i / QK8_1];
    b.qs[i % QK8_1] = q;
    if (i % QK8_1 == 0) {
        b.ds = make_half2(d, d * sum);
    }
}

// dst = scale*sum over the streams of x*sigmoid(gate)
static __global__ void hc_pre_q8(const float * x, const float * gate, float * dst, block_q8_1 * q8, const int n_embd, const int hc, const int n_tokens, const float scale) {
    ggml_cuda_pdl_lc();
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_embd*n_tokens) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int i0 = i % n_embd;
    const int it = i / n_embd;

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const int   j = (it*hc + ih)*n_embd + i0;
        const float w = 1.0f / (1.0f + expf(-gate[j]));
        sum += x[j] * w;
    }
    const float v = scale * sum;
    dst[i] = v;
    q8_store(q8, i, v);
}

// dst = scale*x + bias, silu = SiLU of the first n_silu values of each row of dst, a block per row
static __global__ void scale_silu_q8(const float * x, float * dst, float * silu, block_q8_1 * q8, const int n, const int n_silu, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int i  = threadIdx.x;
    const int it = blockIdx.x;
    const int nb = GGML_PAD(n_silu, MATRIX_ROW_PADDING)/QK8_1; // blocks per row, with the padding
    q8 += it*nb;

    ggml_cuda_pdl_sync();

    // zero padding blocks, as quantize_q8_1 writes them
    if (const int ib = n_silu/QK8_1 + i; ib < nb) {
#pragma unroll
        for (int j = 0; j < QK8_1/4; ++j) {
            ((int *) q8[ib].qs)[j] = 0;
        }
        q8[ib].ds = make_half2(0.0f, 0.0f);
    }

    if (i >= n) {
        return;
    }

    const float v = scale * x[it*n + i] + bias;
    dst[it*n + i] = v;
    if (i < n_silu) {
        const float s = ggml_cuda_op_silu_single(v);
        silu[it*n_silu + i] = s;
        q8_store(q8, i, s);
    }
}

static __global__ void swiglu_q8(const float * x, const float * g, float * dst, block_q8_1 * q8, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();

    const float v = ggml_cuda_op_silu_single(x[i]) * g[i];
    dst[i] = v;
    q8_store(q8, i, v);
}

static constexpr int HC_POST_NORM_THREADS = 512;

// post = residual + x*gate_scale*sigmoid(gate), norm = RMS norm of each stream of post times gamma
static __global__ void hc_post_norm_q8(const float * x, const float * residual, const float * gate, const float * gamma, float * post, float * norm, block_q8_1 * q8,
        const int n_embd, const int hc, const int64_t stride_gate, const float gate_scale, const float eps) {
    ggml_cuda_pdl_lc();
    extern __shared__ float s_sum[];

    const int i   = threadIdx.x;
    const int ih  = blockIdx.x;
    const int it  = blockIdx.y;
    const int row = it*hc + ih;

    ggml_cuda_pdl_sync();

    const float  p = gate_scale * (1.0f / (1.0f + expf(-gate[ih + it*stride_gate])));
    const float4 a = ((const float4 *) (x + (int64_t) it*n_embd))[i];
    const float4 r = ((const float4 *) (residual + (int64_t) row*n_embd))[i];

    float4 v = make_float4(a.x*p + r.x, a.y*p + r.y, a.z*p + r.z, a.w*p + r.w);
    ((float4 *) (post + (int64_t) row*n_embd))[i] = v;

    const float sum   = block_reduce<block_reduce_method::SUM, HC_POST_NORM_THREADS>(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w, s_sum);
    const float scale = rsqrtf(sum / n_embd + eps);

    const float4 m = ((const float4 *) (gamma + (int64_t) ih*n_embd))[i];
    v.x = scale*v.x*m.x;
    v.y = scale*v.y*m.y;
    v.z = scale*v.z*m.z;
    v.w = scale*v.w*m.w;
    ((float4 *) (norm + (int64_t) row*n_embd))[i] = v;
    q8_store4(q8, (int64_t) row*(n_embd/4) + i, v);
}

// dst = RMS norm of each row of 128 values of x times gamma times sigmoid(z), a warp per row
static __global__ void norm_gate_q8(const float * x, const float * gamma, const float * z, float * dst, block_q8_1 * q8,
        const int n_rows, const int64_t sx1, const int64_t sx2, const int64_t sz1, const int64_t sz2, const float eps) {
    ggml_cuda_pdl_lc();
    const int i  = threadIdx.x % WARP_SIZE;
    const int ir = (blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE;
    const int it = blockIdx.y;
    if (ir >= n_rows) {
        return;
    }
    ggml_cuda_pdl_sync();

    float4 v = ((const float4 *) (x + ir*sx1 + it*sx2))[i];

    const float sum   = warp_reduce_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
    const float scale = rsqrtf(sum / (4*WARP_SIZE) + eps);

    const float4 m = ((const float4 *) gamma)[i];
    const float4 g = ((const float4 *) (z + ir*sz1 + it*sz2))[i];
    v.x = scale*v.x*m.x * (1.0f / (1.0f + expf(-g.x)));
    v.y = scale*v.y*m.y * (1.0f / (1.0f + expf(-g.y)));
    v.z = scale*v.z*m.z * (1.0f / (1.0f + expf(-g.z)));
    v.w = scale*v.w*m.w * (1.0f / (1.0f + expf(-g.w)));

    const int64_t j = (int64_t) (it*n_rows + ir)*WARP_SIZE + i;
    ((float4 *) dst)[j] = v;
    q8_store4(q8, j, v);
}

//
// chains
//

enum q8_chain_kind {
    Q8_CHAIN_POST_NORM,  // SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL
    Q8_CHAIN_SCALE_SILU, // SCALE -> SILU of the first values of each row
    Q8_CHAIN_NORM_GATE,  // RMS_NORM -> MUL, SIGMOID -> MUL
};

struct q8_chain {
    q8_chain_kind kind;
    int n;                       // nodes that compute
    int idxs[5];
    ggml_tensor * nodes[5];
    const ggml_tensor * keep[3]; // inputs that must not be overwritten before the last node
    int n_keep;
    const ggml_tensor * gamma;

    int           end() const { return idxs[n - 1]; }
    ggml_tensor * out() const { return nodes[n - 1]; } // its q8_1 rows are written
};

static bool is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static bool q8_chain_nodes(const ggml_cgraph * cgraph, int i, std::initializer_list<ggml_op> ops, std::initializer_list<int> outputs, q8_chain & c) {
    c.n = 0;
    for (const ggml_op op : ops) {
        while (c.n > 0 && i < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i])) {
            ++i;
        }
        if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != op || (cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        c.idxs [c.n] = i;
        c.nodes[c.n] = cgraph->nodes[i];
        ++c.n;
        ++i;
    }
    int outs[2];
    int n_outs = 0;
    for (const int o : outputs) {
        outs[n_outs++] = c.idxs[o];
    }
    return ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, ops.begin(), outs, n_outs);
}

// only checks that do not depend on the batch size or on the data pointers
static bool q8_chain_match(const ggml_cgraph * cgraph, int i, q8_chain & c) {
    const ggml_tensor * node = cgraph->nodes[i];

    if (is_unary(node, GGML_UNARY_OP_SIGMOID)) {
        if (!q8_chain_nodes(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL }, { 2, 4 }, c)) {
            return false;
        }
        const ggml_tensor * scale = c.nodes[1];
        const ggml_tensor * post  = c.nodes[2];
        const ggml_tensor * norm  = c.nodes[3];
        const ggml_tensor * mul   = c.nodes[4];
        const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        const ggml_tensor * x     = post->src[0];
        const ggml_tensor * res   = post->src[1];
        const ggml_tensor * gate  = node->src[0];
        if (scale->src[0] != node || post->src[2] != scale || post->src[3] != nullptr || norm->src[0] != post || (mul->src[0] != norm && mul->src[1] != norm)) {
            return false;
        }
        for (const ggml_tensor * t : { x, res, gate, gamma, post, mul }) {
            if (!is_f32(t)) {
                return false;
            }
        }
        const int64_t n_embd = post->ne[0];
        const int64_t hc     = post->ne[1];
        if (n_embd != 4*HC_POST_NORM_THREADS || ggml_get_op_params_f32(scale, 1) != 0.0f || !ggml_are_same_shape(post, res) || !ggml_are_same_shape(post, mul) ||
                x->ne[0] != n_embd || gate->ne[0] != hc || gamma->ne[0] != n_embd || gamma->ne[1] != hc || ggml_nelements(gamma) != n_embd*hc ||
                !ggml_is_contiguous(x) || !ggml_is_contiguous(res) || !ggml_is_contiguous(gamma) || !ggml_is_contiguous(post) || !ggml_is_contiguous(mul)) {
            return false;
        }
        c.kind   = Q8_CHAIN_POST_NORM;
        c.gamma  = gamma;
        c.keep[0] = x;
        c.keep[1] = res;
        c.keep[2] = gate;
        c.n_keep  = 3;
        return true;
    }

    if (node->op == GGML_OP_SCALE) {
        if (!q8_chain_nodes(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { 0, 1 }, c)) {
            return false;
        }
        const ggml_tensor * silu = c.nodes[1];
        const ggml_tensor * view = silu->src[0];
        const ggml_tensor * x    = node->src[0];
        if (!is_unary(silu, GGML_UNARY_OP_SILU) || view->op != GGML_OP_VIEW || view->view_src != node || view->view_offs != 0 || view->nb[1] != node->nb[1] ||
                !is_f32(node) || !is_f32(x) || !is_f32(silu) || !is_f32(view) || !ggml_is_contiguous(node) || !ggml_is_contiguous(x) || !ggml_is_contiguous(silu) ||
                !ggml_is_matrix(node) || !ggml_is_matrix(silu) || view->ne[1] != node->ne[1] || silu->ne[0] % QK8_1 != 0 || node->ne[0] > 1024) {
            return false;
        }
        c.kind    = Q8_CHAIN_SCALE_SILU;
        c.gamma   = nullptr;
        c.keep[0] = x;
        c.n_keep  = 1;
        return true;
    }

    if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 4*WARP_SIZE) {
        if (!q8_chain_nodes(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { 3 }, c)) {
            return false;
        }
        const ggml_tensor * mul   = c.nodes[1];
        const ggml_tensor * sigm  = c.nodes[2];
        const ggml_tensor * out   = c.nodes[3];
        const ggml_tensor * gamma = mul->src[0] == node ? mul->src[1] : mul->src[0];
        const ggml_tensor * x     = node->src[0];
        const ggml_tensor * z     = sigm->src[0];
        if ((mul->src[0] != node && mul->src[1] != node) || !is_unary(sigm, GGML_UNARY_OP_SIGMOID) ||
                !((out->src[0] == mul && out->src[1] == sigm) || (out->src[0] == sigm && out->src[1] == mul))) {
            return false;
        }
        for (const ggml_tensor * t : { x, z, gamma, out }) {
            if (!is_f32(t) || t->ne[3] != 1) {
                return false;
            }
        }
        if (ggml_nelements(gamma) != node->ne[0] || !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, out) || !ggml_is_contiguous(out)) {
            return false;
        }
        c.kind    = Q8_CHAIN_NORM_GATE;
        c.gamma   = gamma;
        c.keep[0] = x;
        c.keep[1] = z;
        c.n_keep  = 2;
        return true;
    }

    return false;
}

static bool q8_can_write(const ggml_tensor * node) {
    if (!is_f32(node) || !ggml_is_contiguous(node) || node->ne[0] % MATRIX_ROW_PADDING != 0 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (node->op == GGML_OP_DSV4_HC_PRE) {
        return ggml_get_op_params_i32(node, 1) != 0 && is_f32(node->src[0]) && is_f32(node->src[1]) && ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]);
    }
    if (node->op == GGML_OP_GLU) {
        return ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->src[1] != nullptr && is_f32(node->src[0]) && is_f32(node->src[1]) &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]);
    }
    return false;
}

// the scratch for the q8_1 rows of t
static block_q8_1 * q8_scratch(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor *& scratch, const bool padded = false) {
    scratch = ctx.convert_link(t);
    const int64_t n = padded ? GGML_PAD(t->ne[0], MATRIX_ROW_PADDING)*ggml_nrows(t) : ggml_nelements(t);
    if (scratch == nullptr || n % MATRIX_ROW_PADDING != 0 || n/QK8_1*sizeof(block_q8_1) > ggml_nbytes(scratch)) {
        return nullptr;
    }
    return (block_q8_1 *) scratch->data;
}

// the rows without padding have the same layout for each row length
static void q8_written(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor * scratch, const bool padded = false) {
    const int64_t ne0 = padded ? t->ne[0] : MATRIX_ROW_PADDING;
    ctx.convert_scratch_set(scratch, ggml_nelements(t)/ne0, GGML_TYPE_Q8_1, ne0);
}

block_q8_1 * ggml_cuda_q8_scratch(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor *& scratch, const bool padded) {
    return q8_scratch(ctx, t, scratch, padded);
}

void ggml_cuda_q8_written(ggml_backend_cuda_context & ctx, const ggml_tensor * t, ggml_tensor * scratch, const bool padded) {
    q8_written(ctx, t, scratch, padded);
}

bool ggml_cuda_op_dsv4_hc_pre_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * scratch;
    block_q8_1  * q8 = q8_scratch(ctx, dst, scratch);
    if (q8 == nullptr || !q8_can_write(dst) || (q8_share_mask() & 2) == 0) {
        return false;
    }
    const ggml_tensor * x = dst->src[0];
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(ggml_nelements(dst)/256), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(hc_pre_q8, params, (const float *) x->data, (const float *) dst->src[1]->data, (float *) dst->data, q8,
        (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], ggml_get_op_params_f32(dst, 0));
    q8_written(ctx, dst, scratch);
    return true;
}

bool ggml_cuda_op_swiglu_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * scratch;
    block_q8_1  * q8 = q8_scratch(ctx, dst, scratch);
    if (q8 == nullptr || !q8_can_write(dst) || (q8_share_mask() & 4) == 0) {
        return false;
    }
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(ggml_nelements(dst)/256), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(swiglu_q8, params, (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (float *) dst->data, q8, (int) ggml_nelements(dst));
    q8_written(ctx, dst, scratch);
    return true;
}

//
// the whole hyper-connection step as one kernel, see hc-mix.cuh
//

// TIGWELD_HC_FUSE=1
static bool hc_mix_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_HC_FUSE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static constexpr int HC_MIX_MAX_CTX = 16;

// device memory of the kernels with barriers for each backend context: counters in a cache line of their own and a scratch
static __device__ uint32_t hc_mix_arrived[HC_MIX_MAX_CTX][32]; // 0 hc-mix, 1 and 2 router, 3 shared expert, 8 to 23 gdn_block, 24 attn_front, 25 to 29 nemo_hand
static __device__ float    moe_router_logits[HC_MIX_MAX_CTX][MOE_ROUTER_TOKENS*MOE_ROUTER_EXPERTS];
static __device__ float    shexp_tmp[HC_MIX_MAX_CTX][SHEXP_TMP];

// -1: too many contexts
static int hc_mix_slot(const ggml_backend_cuda_context & ctx) {
    static std::mutex mutex;
    static std::unordered_map<const ggml_backend_cuda_context *, int> slots;
    std::lock_guard<std::mutex> lock(mutex);
    const int slot = slots.emplace(&ctx, (int) slots.size()).first->second;
    return slot < HC_MIX_MAX_CTX ? slot : -1;
}

template <typename T, int n>
static T * hc_mix_memory(T (& symbol)[HC_MIX_MAX_CTX][n], const int slot) {
    T (* data)[n] = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress((void **) &data, symbol));
    return data[slot];
}

uint32_t * ggml_cuda_barrier_counter(const ggml_backend_cuda_context & ctx, const int index) {
    const int slot = hc_mix_slot(ctx);
    return slot < 0 ? nullptr : hc_mix_memory(hc_mix_arrived, slot) + index;
}

struct hc_mix_nodes {
    int end;
    ggml_tensor * post;
    ggml_tensor * norm;
    ggml_tensor * lo;
    ggml_tensor * mixed;
    const ggml_tensor * x;
    const ggml_tensor * residual;
    const ggml_tensor * inject;
    const ggml_tensor * gamma;
    const ggml_tensor * down;
    const ggml_tensor * up;
    float inject_scale;
    float eps;
};

static bool hc_mix_match(const ggml_cgraph * cgraph, const int i, hc_mix_nodes & m) {
    static constexpr ggml_op ops[] = {
        GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE,
    };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);
    constexpr int n_max = 20;

    // the first 5 are the chain of hc_post_norm_q8, with its checks
    q8_chain c;
    if (!is_unary(cgraph->nodes[i], GGML_UNARY_OP_SIGMOID) || !q8_chain_match(cgraph, i, c) || c.kind != Q8_CHAIN_POST_NORM) {
        return false;
    }

    int           idxs[n_max];
    ggml_op       idx_ops[n_max];
    ggml_tensor * nd[n_ops];
    int           at[n_ops];
    int n = 0;
    int k = 0;
    for (int j = i; k < n_ops; ++j) {
        if (j >= cgraph->n_nodes || n == n_max) {
            return false;
        }
        ggml_tensor * node = cgraph->nodes[j];
        idxs   [n] = j;
        idx_ops[n] = node->op;
        ++n;
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op != ops[k]) {
            return false;
        }
        nd[k] = node;
        at[k] = j;
        ++k;
    }

    const ggml_tensor * mul  = nd[4];
    const ggml_tensor * down = nd[5];
    const ggml_tensor * lo   = nd[6];
    const ggml_tensor * silu = nd[7];
    const ggml_tensor * up   = nd[8];
    const ggml_tensor * pre  = nd[9];
    if (c.out() != mul || c.nodes[2] != nd[2] || !is_unary(silu, GGML_UNARY_OP_SILU) || lo->src[0] != down || up->src[1] != silu || pre->src[1] == nullptr ||
            !is_view_of(down->src[1], mul) || !is_view_of(pre->src[0], mul) || !is_view_of(pre->src[1], up)) {
        return false;
    }
    for (const ggml_tensor * t : { down, lo, silu, up, pre }) {
        if (!is_f32(t) || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t nt = nd[2]->ne[2];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * view   = silu->src[0];
    if (nd[2]->ne[0] != HC_MIX_EMBD || nd[2]->ne[1] != HC_MIX_STREAMS || nd[2]->ne[3] != 1 ||
            view->view_src != lo || view->view_offs != 0 || view->nb[1] != lo->nb[1] || view->ne[0] != HC_MIX_LO || view->ne[1] != nt || silu->ne[1] != nt ||
            w_down->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w_down) || !ggml_is_contiguous(w_down) || w_down->ne[0] != HC_MIX_WIDE || w_down->ne[1] != HC_MIX_DOWN ||
            w_up  ->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w_up)   || !ggml_is_contiguous(w_up)   || w_up  ->ne[0] != HC_MIX_LO   || w_up  ->ne[1] != HC_MIX_WIDE ||
            down->src[1]->ne[0] != HC_MIX_WIDE || pre->src[0]->ne[0] != HC_MIX_EMBD || pre->src[0]->ne[1] != HC_MIX_STREAMS ||
            pre->ne[0] != HC_MIX_EMBD || pre->ne[1] != nt || ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }

    const int outs[] = { at[2], at[6], at[9] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, idx_ops, outs, 3)) {
        return false;
    }

    m.end      = at[9];
    m.post     = nd[2];
    m.norm     = nd[4];
    m.lo       = nd[6];
    m.mixed    = nd[9];
    m.x        = c.keep[0];
    m.residual = c.keep[1];
    m.inject   = c.keep[2];
    m.gamma    = c.gamma;
    m.down     = w_down;
    m.up       = w_up;
    m.inject_scale = ggml_get_op_params_f32(nd[1], 0);
    m.eps          = ggml_get_op_params_f32(nd[3], 0);
    return true;
}

// the arguments of the kernels
static bool hc_mix_prepare(ggml_backend_cuda_context & ctx, const hc_mix_nodes & m, hc_mix_args & a, ggml_tensor *& scratch_norm, ggml_tensor *& scratch_mixed) {
    const int64_t nt  = m.post->ne[2];
    if (nt > HC_MIX_TOKENS || !ggml_cuda_can_launch_together(ctx.device, HC_MIX_BLOCKS) || m.inject->ne[1] != nt || ggml_nelements(m.inject) != HC_MIX_STREAMS*nt || m.x->ne[1] != nt) {
        return false;
    }
    for (const ggml_tensor * t : { m.down, m.up }) {
        if ((uintptr_t) t->data % sizeof(int) != 0) {
            return false;
        }
    }

    block_q8_1  * q8_norm  = q8_scratch(ctx, m.norm,  scratch_norm);
    block_q8_1  * q8_mixed = q8_scratch(ctx, m.mixed, scratch_mixed);
    const int     slot     = hc_mix_slot(ctx);
    if (q8_norm == nullptr || (uintptr_t) q8_norm % 16 != 0 || slot < 0) {
        return false;
    }

    // a stage must not write what other blocks still read in it
    for (const ggml_tensor * t : { m.x, m.residual, m.inject }) {
        if (ggml_cuda_tensors_overlap(m.post, t) || ggml_cuda_tensors_overlap(m.norm, t) || ggml_cuda_tensors_overlap(scratch_norm, t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : { m.norm, scratch_norm }) {
        if (ggml_cuda_tensors_overlap(m.post, t) || ggml_cuda_tensors_overlap(m.lo, t)) {
            return false;
        }
    }
    if (ggml_cuda_tensors_overlap(m.norm, scratch_norm) || ggml_cuda_tensors_overlap(m.mixed, m.lo) || (q8_mixed != nullptr && ggml_cuda_tensors_overlap(scratch_mixed, m.lo))) {
        return false;
    }

    a = {};
    a.x             = (const float *) m.x->data;
    a.residual      = (const float *) m.residual->data;
    a.inject        = (const float *) m.inject->data;
    a.gamma         = (const float *) m.gamma->data;
    a.down          = (const char *) m.down->data;
    a.up            = (const char *) m.up->data;
    a.post          = (float *) m.post->data;
    a.norm          = (float *) m.norm->data;
    a.norm_q8       = (char *) q8_norm;
    a.lo            = (float *) m.lo->data;
    a.mixed         = (float *) m.mixed->data;
    a.mixed_q8      = q8_mixed;
    a.arrived       = hc_mix_memory(hc_mix_arrived, slot);
    a.stride_inject = m.inject->nb[1]/sizeof(float);
    a.n_embd        = HC_MIX_EMBD;
    a.inject_scale  = m.inject_scale;
    a.eps           = m.eps;
    a.lo_scale      = ggml_get_op_params_f32(m.lo, 0);
    a.lo_bias       = ggml_get_op_params_f32(m.lo, 1);
    a.mix_scale     = ggml_get_op_params_f32(m.mixed, 0);
    return true;
}

//
// requests for the data of the next kernel, see next-read.cuh
//

// TIGWELD_ASK_NEXT=<KiB>
static int next_read_bytes() {
    static const int kib = [] {
        const char * env = getenv("TIGWELD_ASK_NEXT");
        return env != nullptr ? atoi(env) : 0;
    }();
    return 1024*std::max(0, std::min(kib, 4096));
}

// the start of the first matrix or recurrent state that the nodes from i on read
static ggml_cuda_next_read next_read_from(const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_next_read next;
    const int n_max = next_read_bytes();
    for (int j = i; n_max > 0 && j < std::min(cgraph->n_nodes, i + 64); ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        const ggml_tensor * t = node->op == GGML_OP_MUL_MAT ? node->src[0] : node->op == GGML_OP_GATED_DELTA_NET ? node->src[5] : nullptr;
        if (t != nullptr) {
            if (t->data != nullptr && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
                next.data = (const char *) t->data;
                next.size = (int) std::min(ggml_nbytes(t), (size_t) n_max);
            }
            break;
        }
    }
    return next;
}

ggml_cuda_next_read & ggml_cuda_next_read_now() {
    static thread_local ggml_cuda_next_read next;
    return next;
}

void ggml_cuda_next_read_set(const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_next_read_now() = cgraph->nodes[i]->op == GGML_OP_MUL_MAT ? next_read_from(cgraph, i + 1) : ggml_cuda_next_read();
}

static int hc_mix_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    hc_mix_nodes  m;
    hc_mix_args   a;
    ggml_tensor * scratch_norm;
    ggml_tensor * scratch_mixed;
    if (!hc_mix_enabled() || !hc_mix_match(cgraph, i, m) || !hc_mix_prepare(ctx, m, a, scratch_norm, scratch_mixed)) {
        return 0;
    }
    a.next    = next_read_from(cgraph, m.end + 1);
    a.next_at = 1;

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nsm), dim3(HC_MIX_THREADS), 0, ctx.stream());
    switch (m.post->ne[2]) {
        case 1: ggml_cuda_kernel_launch_together(hc_mix_q8<1, 0, true, true>, params, a); break;
        case 2: ggml_cuda_kernel_launch_together(hc_mix_q8<2, 0, true, true>, params, a); break;
        case 3: ggml_cuda_kernel_launch_together(hc_mix_q8<3, 0, true, true>, params, a); break;
        case 4: ggml_cuda_kernel_launch_together(hc_mix_q8<4, 0, true, true>, params, a); break;
        case 5: ggml_cuda_kernel_launch_together(hc_mix_q8<5, 0, true, true>, params, a); break;
        case 6: ggml_cuda_kernel_launch_together(hc_mix_q8<6, 0, true, true>, params, a); break;
        case 7: ggml_cuda_kernel_launch_together(hc_mix_q8<7, 0, true, true>, params, a); break;
        case 8: ggml_cuda_kernel_launch_together(hc_mix_q8<8, 0, true, true>, params, a); break;
    }
    if (a.mixed_q8 != nullptr) {
        q8_written(ctx, m.mixed, scratch_mixed);
    }
    return m.end - i;
}

// TIGWELD_HC_HOST=1
static bool hc_mix_host_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_HC_HOST");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled && hc_mix_enabled();
}

struct hc_mix_host_nodes {
    const ggml_tensor * part;
    const ggml_tensor * rows;
    const ggml_tensor * side;
    hc_mix_nodes        step;
};

// x = (part + rows) + side, then the step
static bool hc_mix_host_match(const ggml_cgraph * cgraph, const int i, hc_mix_host_nodes & m) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sum = cgraph->nodes[i];
    const ggml_tensor * x   = cgraph->nodes[i + 1];
    if (sum->op != GGML_OP_ADD || x->op != GGML_OP_ADD || x->src[0] != sum || !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        return false;
    }
    m.part = sum->src[0];
    m.rows = sum->src[1];
    m.side = x->src[1];
    for (const ggml_tensor * t : { m.part, m.rows, m.side, sum, x }) {
        if (!is_f32(t) || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, x)) {
            return false;
        }
    }
    int j = i + 2;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    return j < cgraph->n_nodes && hc_mix_match(cgraph, j, m.step) && m.step.x == x;
}

void ggml_cuda_hc_mix_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!hc_mix_host_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        hc_mix_host_nodes m;
        if (!hc_mix_host_match(cgraph, i, m) || m.part->ne[1] >= 32) {
            continue; // only the small graphs of a generation step, the plan of the large ones stays as it is
        }
        for (const ggml_tensor * t : { m.part, m.side, m.step.residual, m.step.inject }) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), m.step.mixed);
        }
        i = m.step.end;
    }
}

// The copy of the rows still waits in the list, so the kernel can read them in host memory.
// If nothing else is in the list, the kernel waits for the CPU too, see ggml_backend_cuda_record_wait
static int hc_mix_host_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    auto & copies = ctx.copies;
    hc_mix_host_nodes mh;
    if (!hc_mix_host_enabled() || copies.n == 0 || !ctx.stream_context().recording || !hc_mix_host_match(cgraph, i, mh)) {
        return 0;
    }
    const hc_mix_nodes & m = mh.step;
    const ggml_tensor * part = mh.part;
    const ggml_tensor * side = mh.side;
    int k_rows = -1;
    for (int k = 0; k < copies.n; ++k) {
        if (copies.dst[k] == mh.rows->data && copies.size[k] == ggml_nelements(mh.rows)) {
            k_rows = k;
        }
    }
    if (k_rows < 0) {
        return 0;
    }

    hc_mix_args   a;
    ggml_tensor * scratch_norm;
    ggml_tensor * scratch_mixed;
    if (!hc_mix_prepare(ctx, m, a, scratch_norm, scratch_mixed) || (uintptr_t) copies.src[k_rows] % sizeof(float4) != 0) {
        return 0;
    }
    // the first stage writes while blocks still read the parts of x, the second one while blocks still read the residual, the last one reads the memory of norm
    for (const ggml_tensor * t : { part, side }) {
        if (ggml_cuda_tensors_overlap(m.norm, t) || ggml_cuda_tensors_overlap(scratch_norm, t) || (uintptr_t) t->data % sizeof(float4) != 0) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(m.lo, m.residual) || ggml_cuda_tensors_overlap(m.lo, m.inject) || ggml_cuda_tensors_overlap(m.mixed, m.norm) ||
            (a.mixed_q8 != nullptr && ggml_cuda_tensors_overlap(scratch_mixed, m.norm))) {
        return 0;
    }

    a.next    = next_read_from(cgraph, m.end + 1);
    a.next_at = 1;

    hc_mix_host_args h = {};
    h.part = (const float *) part->data;
    h.host = (const float *) copies.src[k_rows];
    h.side = (const float *) side->data;
    copies.n--;
    for (int k = k_rows; k < copies.n; ++k) {
        copies.dst [k] = copies.dst [k + 1];
        copies.src [k] = copies.src [k + 1];
        copies.size[k] = copies.size[k + 1];
    }
    if (copies.n == 1 && copies.size[0] == 0) {
        h.flag   = copies.src[0];
        h.late   = copies.dst[0];
        copies.n = 0;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nsm), dim3(HC_MIX_THREADS), 0, ctx.stream());
    switch (m.post->ne[2]) {
        case 1: ggml_cuda_kernel_launch_together(hc_mix_host_q8<1, true, 1, true>, params, a, h); break;
        case 2: ggml_cuda_kernel_launch_together(hc_mix_host_q8<2, true, 1, true>, params, a, h); break;
        case 3: ggml_cuda_kernel_launch_together(hc_mix_host_q8<3, true, 1, true>, params, a, h); break;
        case 4: ggml_cuda_kernel_launch_together(hc_mix_host_q8<4, true, 1, true>, params, a, h); break;
        case 5: ggml_cuda_kernel_launch_together(hc_mix_host_q8<5, true, 1, true>, params, a, h); break;
        case 6: ggml_cuda_kernel_launch_together(hc_mix_host_q8<6, true, 1, true>, params, a, h); break;
        case 7: ggml_cuda_kernel_launch_together(hc_mix_host_q8<7, true, 1, true>, params, a, h); break;
        case 8: ggml_cuda_kernel_launch_together(hc_mix_host_q8<8, true, 1, true>, params, a, h); break;
    }
    if (a.mixed_q8 != nullptr) {
        q8_written(ctx, m.mixed, scratch_mixed);
    }
    return m.end - i;
}

//
// the router of the experts as one kernel, see moe-router.cuh
//

// TIGWELD_ROUTER_FUSE=1
static bool moe_router_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_ROUTER_FUSE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

struct moe_router_nodes {
    int end = 0;
    const ggml_tensor * x;
    const ggml_tensor * router;
    const ggml_tensor * next = nullptr; // matmul with a second matrix
    const ggml_tensor * cont = nullptr; // copy of the ids without gaps
    const ggml_tensor * ids;
    const ggml_tensor * weights;
    float clamp_val;
};

static bool moe_router_match(const ggml_cgraph * cgraph, const int i, moe_router_nodes & m) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);
    constexpr int n_max = 24;

    const ggml_tensor * logits = cgraph->nodes[i];
    if (logits->op != GGML_OP_MUL_MAT || !is_f32(logits) || logits->ne[0] != MOE_ROUTER_EXPERTS || !ggml_is_matrix(logits) || !ggml_is_contiguous(logits)) {
        return false;
    }
    const int64_t nt = logits->ne[1];
    m.router = logits->src[0];
    m.x      = logits->src[1];
    if ((m.router->type != GGML_TYPE_F32 && m.router->type != GGML_TYPE_BF16) || !ggml_is_matrix(m.router) || !ggml_is_contiguous(m.router) || m.router->ne[0] != MOE_ROUTER_EMBD ||
            !is_f32(m.x) || !ggml_is_contiguous(m.x)) {
        return false;
    }

    int           idxs[n_max];
    ggml_op       idx_ops[n_max];
    int           outs[8];
    const ggml_tensor * nd[n_ops];
    const ggml_tensor * ids = nullptr;
    int n      = 0;
    int n_outs = 0;
    int k      = 0;
    for (int j = i; j < cgraph->n_nodes && n < n_max && n_outs < 5; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        bool out = false;
        if (ggml_cuda_is_view_or_noop(node)) {
            // the views of the results can have readers outside
            const ggml_tensor * base = node->view_src;
            out = (k > 2 && base == nd[2]) || (k > 6 && base == nd[6]);
            if (k == 3 && ids == nullptr && node->op == GGML_OP_VIEW && base == nd[2]) {
                ids = node;
            }
            if (k == n_ops && !out) {
                break;
            }
        } else if (k < n_ops) {
            if (node->op != ops[k]) {
                return false;
            }
            nd[k] = node;
            out   = k == 6;
            ++k;
        } else if (m.next == nullptr && node->op == GGML_OP_MUL_MAT && node->src[1] == m.x && node->src[0]->type == GGML_TYPE_Q8_0) {
            m.next = node;
            out    = true;
        } else if (m.cont == nullptr && node->op == GGML_OP_CONT && node->src[0] == ids) {
            m.cont = node;
            out    = true;
        } else {
            break;
        }
        idxs   [n] = j;
        idx_ops[n] = node->op;
        ++n;
        if (out) {
            outs[n_outs++] = j;
        }
        m.end = j;
    }
    if (k < n_ops || ids == nullptr) {
        return false;
    }
    for (int j = 0; j < n_outs; ++j) {
        // the kernel writes only the first ids of each row
        const ggml_tensor * node = cgraph->nodes[outs[j]];
        if (node->view_src == nd[2] && (node->view_offs != 0 || node->ne[0] > ids->ne[0])) {
            return false;
        }
    }

    const ggml_tensor * probs = nd[1];
    const ggml_tensor * sort  = nd[2];
    const ggml_tensor * rows  = nd[3];
    const ggml_tensor * sum   = nd[4];
    const ggml_tensor * clamp = nd[5];
    const ggml_tensor * div   = nd[6];
    const int64_t n_used = ids->ne[0];
    if (probs->src[0] != logits || probs->src[1] != nullptr || probs->src[2] != nullptr || ggml_get_op_params_f32(probs, 0) != 1.0f || ggml_get_op_params_f32(probs, 1) != 0.0f ||
            sort->src[0] != probs || ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC || ids->view_offs != 0 || ids->ne[1] != nt || ids->nb[1] != sort->nb[1] || n_used > WARP_SIZE ||
            !is_view_of(rows->src[0], probs) || rows->src[0]->ne[0] != 1 || rows->src[0]->ne[1] != MOE_ROUTER_EXPERTS || rows->src[1] != ids ||
            !is_view_of(sum->src[0], rows) || sum->src[0]->ne[0] != n_used || clamp->src[0] != sum || ggml_get_op_params_f32(clamp, 1) != INFINITY ||
            !is_view_of(div->src[0], rows) || div->src[1] != clamp || !is_f32(div) || !ggml_is_contiguous(div) || ggml_nelements(div) != n_used*nt) {
        return false;
    }
    if (m.next != nullptr) {
        const ggml_tensor * w = m.next->src[0];
        if (!is_f32(m.next) || !ggml_is_contiguous(m.next) || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || w->ne[0] != MOE_ROUTER_EMBD || w->ne[1] != MOE_ROUTER_EXPERTS || (uintptr_t) w->data % sizeof(int) != 0) {
            return false;
        }
    }
    if (m.cont != nullptr && (m.cont->type != GGML_TYPE_I32 || !ggml_is_contiguous(m.cont))) {
        return false;
    }
    m.ids       = ids;
    m.weights   = div;
    m.clamp_val = ggml_get_op_params_f32(clamp, 0);
    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, idx_ops, outs, n_outs);
}

// the last kernel of a stream that is recorded, if it can also set the flag that tells the host about its results
static struct flag_kernel {
    cudaGraphNode_t   node = nullptr;
    size_t            at   = 0;
    std::vector<char> args;
} flag_kernels[HC_MIX_MAX_CTX];

// the only node that the next one of the stream has to wait for
static cudaGraphNode_t recorded_node(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t * nodes = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, nullptr, &n));
#else
    CUDA_CHECK(cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &nodes, &n));
#endif
    return status == cudaStreamCaptureStatusActive && n == 1 ? nodes[0] : nullptr;
}

void ggml_cuda_flag_kernel_set(ggml_backend_cuda_context & ctx, const void * args, const size_t size, const size_t at) {
    const int slot = hc_mix_slot(ctx);
    if (slot >= 0) {
        flag_kernels[slot] = { recorded_node(ctx.stream()), at, { (const char *) args, (const char *) args + size } };
    }
}

bool ggml_cuda_router_set_flag(ggml_backend_cuda_context & ctx, uint32_t * flag) {
    const int slot = hc_mix_slot(ctx);
    if (slot < 0 || flag_kernels[slot].node == nullptr) {
        return false;
    }
    flag_kernel last = flag_kernels[slot];
    flag_kernels[slot].node = nullptr;
    // something behind it, like a copy of a result that the kernel has not written to the host
    if (flag == nullptr || recorded_node(ctx.stream()) != last.node) {
        return false;
    }
    cudaKernelNodeParams params;
    CUDA_CHECK(cudaGraphKernelNodeGetParams(last.node, &params));
    memcpy(last.args.data() + last.at, &flag, sizeof(flag));
    void * args[] = { last.args.data() };
    params.kernelParams = args;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(last.node, &params));
    return true;
}

void * ggml_cuda_host_memory(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int end, const ggml_tensor * t) {
    if (t == nullptr) {
        return nullptr;
    }
    for (int j = end + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(node) && ggml_cuda_tensors_overlap(node, t)) {
            return nullptr;
        }
    }
    ggml_cuda_stream_context & host = ctx.stream_context();
    for (const ggml_cuda_host_result & w : host.wanted) {
        if (w.src == t->data && w.size == ggml_nbytes(t) && std::find(host.got.begin(), host.got.end(), w) == host.got.end()) {
            cudaPointerAttributes attr;
            if ((uintptr_t) w.dst % sizeof(float2) == 0 && cudaPointerGetAttributes(&attr, w.dst) == cudaSuccess && attr.type == cudaMemoryTypeHost && attr.devicePointer == w.dst) {
                host.got.push_back(w);
                return w.dst;
            }
        }
    }
    return nullptr;
}

static int moe_router_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    moe_router_nodes m;
    if (!moe_router_enabled() || !moe_router_match(cgraph, i, m)) {
        return 0;
    }
    const int64_t nt   = m.x->ne[1];
    const int     nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    const int     slot = hc_mix_slot(ctx);
    if (nt > MOE_ROUTER_TOKENS || ggml_nelements(m.x) != MOE_ROUTER_EMBD*nt || !ggml_cuda_can_launch_together(ctx.device, MOE_ROUTER_BLOCKS) || slot < 0) {
        return 0;
    }

    ggml_tensor * scratch = nullptr;
    if (m.next != nullptr) {
        const block_q8_1 * q8 = q8_scratch(ctx, m.x, scratch);
        if (q8 == nullptr || ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != GGML_TYPE_Q8_1 ||
                (int64_t) ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS)*ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NE0) != ggml_nelements(m.x)) {
            return 0;
        }
    }
    if (m.next != nullptr && ggml_cuda_tensors_overlap(m.next, m.ids)) {
        return 0;
    }
    for (const ggml_tensor * t : { m.ids, m.weights, m.next, m.cont }) {
        if (t != nullptr && (ggml_cuda_tensors_overlap(t, m.x) || (scratch != nullptr && t != m.cont && ggml_cuda_tensors_overlap(t, scratch)))) {
            return 0;
        }
    }

    moe_router_args a = {};
    a.x         = (const float *) m.x->data;
    a.router    = m.router->data;
    a.x_q8      = scratch ? (const block_q8_1 *) scratch->data : nullptr;
    a.next      = m.next ? (const char *) m.next->src[0]->data : nullptr;
    a.logits    = hc_mix_memory(moe_router_logits, slot);
    a.weights   = (float *) m.weights->data;
    a.ids       = (int32_t *) m.ids->data;
    a.ids_cont  = m.cont ? (int32_t *) m.cont->data : nullptr;
    a.next_out  = m.next ? (float *) m.next->data : nullptr;
    a.arrived   = hc_mix_memory(hc_mix_arrived, slot) + 1; // the first one is for hc_mix_q8
    a.n_used    = (int) m.ids->ne[0];
    a.clamp_val = m.clamp_val;

    // the results that the host wants, a result can have two readers
    const auto get_host = [&](const ggml_tensor * t) {
        return ggml_cuda_host_memory(ctx, cgraph, m.end, t);
    };
    // the ids of one token have no gaps
    const ggml_tensor * ids = m.cont != nullptr ? m.cont : nt == 1 ? m.ids : nullptr;
    a.host_x       = (float *) get_host(m.x);
    a.host_weights = (float *) get_host(m.weights);
    a.host_ids[0]  = (int32_t *) get_host(ids);
    a.host_ids[1]  = (int32_t *) get_host(ids);
    a.host_next    = (float *) get_host(m.next);

    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nsm), dim3(MOE_ROUTER_THREADS), 0, ctx.stream());
    const auto launch = [&](auto type) {
        using T = decltype(type);
        switch (nt) {
            case 1: ggml_cuda_kernel_launch_together(moe_router<T, 1>, params, a); break;
            case 2: ggml_cuda_kernel_launch_together(moe_router<T, 2>, params, a); break;
            case 3: ggml_cuda_kernel_launch_together(moe_router<T, 3>, params, a); break;
            case 4: ggml_cuda_kernel_launch_together(moe_router<T, 4>, params, a); break;
            case 5: ggml_cuda_kernel_launch_together(moe_router<T, 5>, params, a); break;
            case 6: ggml_cuda_kernel_launch_together(moe_router<T, 6>, params, a); break;
            case 7: ggml_cuda_kernel_launch_together(moe_router<T, 7>, params, a); break;
            case 8: ggml_cuda_kernel_launch_together(moe_router<T, 8>, params, a); break;
        }
    };
    if (m.router->type == GGML_TYPE_F32) {
        launch(float{});
    } else {
        launch(nv_bfloat16{});
    }
    if (ctx.stream_context().recording && a.host_ids[0] != nullptr) {
        ggml_cuda_flag_kernel_set(ctx, &a, sizeof(a), offsetof(moe_router_args, host_done));
    }
    return m.end - i;
}

//
// the shared expert as one kernel, see shexp-block.cuh
//

// TIGWELD_SHEXP_FUSE=1
static int shexp_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_SHEXP_FUSE");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

struct shexp_nodes {
    int end = 0;
    const ggml_tensor * x;
    const ggml_tensor * gate;
    const ggml_tensor * up;
    const ggml_tensor * down;
    const ggml_tensor * gate_inp;
    const ggml_tensor * out;
};

static bool shexp_match(const ggml_cgraph * cgraph, const int i, shexp_nodes & m) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);
    constexpr int n_max = 12;

    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_MUL_MAT || first->ne[0] != SHEXP_FF || first->src[0]->ne[0] != SHEXP_EMBD || first->src[0]->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const ggml_tensor * nd[n_ops];
    int     idxs   [n_max];
    ggml_op idx_ops[n_max];
    int     n = 0;
    int     k = 0;
    for (int j = i; j < cgraph->n_nodes && n < n_max && k < n_ops; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(node)) {
            if (node->op != ops[k] || !is_f32(node) || !ggml_is_contiguous(node) || !ggml_is_matrix(node)) {
                return false;
            }
            nd[k++] = node;
        }
        idxs   [n] = j;
        idx_ops[n] = node->op;
        ++n;
        m.end = j;
    }
    if (k < n_ops) {
        return false;
    }

    const ggml_tensor * glu     = nd[2];
    const ggml_tensor * down    = nd[3];
    const ggml_tensor * logit   = nd[4];
    const ggml_tensor * sigmoid = nd[5];
    const ggml_tensor * out     = nd[6];
    const ggml_tensor * gate    = glu->src[0];
    const ggml_tensor * up      = glu->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || !((gate == nd[0] && up == nd[1]) || (gate == nd[1] && up == nd[0])) ||
            down->src[1] != glu || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || sigmoid->src[0] != logit || out->src[0] != down || out->src[1] != sigmoid) {
        return false;
    }
    m.x        = gate->src[1];
    m.gate     = gate->src[0];
    m.up       = up->src[0];
    m.down     = down->src[0];
    m.gate_inp = logit->src[0];
    m.out      = out;
    if (up->src[1] != m.x || logit->src[1] != m.x || !is_f32(m.x) || !ggml_is_matrix(m.x) || !ggml_is_contiguous(m.x) || m.x->ne[0] != SHEXP_EMBD) {
        return false;
    }
    const auto is_weight = [](const ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1) {
        return t->type == type && t->ne[0] == ne0 && t->ne[1] == ne1 && ggml_is_matrix(t) && ggml_is_contiguous(t) && (uintptr_t) t->data % 16 == 0;
    };
    if (!is_weight(m.gate, GGML_TYPE_Q8_0, SHEXP_EMBD, SHEXP_FF) || !is_weight(m.up, GGML_TYPE_Q8_0, SHEXP_EMBD, SHEXP_FF) || !is_weight(m.down, GGML_TYPE_Q8_0, SHEXP_FF, SHEXP_EMBD) ||
            !is_weight(m.gate_inp, GGML_TYPE_F32, SHEXP_EMBD, 1)) {
        return false;
    }
    for (const ggml_tensor * t : { gate, up, down, logit }) {
        if (ggml_get_src_scale(t, 0) != nullptr) {
            return false;
        }
    }
    const int out_idx = m.end;
    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, idx_ops, &out_idx, 1);
}

static int shexp_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    shexp_nodes m;
    if (shexp_mode() == 0 || !shexp_match(cgraph, i, m)) {
        return 0;
    }
    const int64_t nt   = m.x->ne[1];
    const int     slot = hc_mix_slot(ctx);
    // the matmuls of a single row use a kernel with another rounding
    if (nt < 2 || nt > SHEXP_TOKENS || !ggml_cuda_can_launch_together(ctx.device, SHEXP_MAIN + SHEXP_HELP) || slot < 0 || (uintptr_t) m.x->data % sizeof(float4) != 0 || ggml_cuda_tensors_overlap(m.out, m.x)) {
        return 0;
    }
    ggml_tensor * scratch;
    block_q8_1  * q8 = q8_scratch(ctx, m.x, scratch);
    if (q8 != nullptr && (ggml_cuda_tensors_overlap(scratch, m.x) || ggml_cuda_tensors_overlap(scratch, m.out))) {
        return 0;
    }

    shexp_args a = {};
    a.x        = (const float *) m.x->data;
    a.gate     = (const char *) m.gate->data;
    a.up       = (const char *) m.up->data;
    a.down     = (const char *) m.down->data;
    a.gate_inp = (const float *) m.gate_inp->data;
    a.tmp      = hc_mix_memory(shexp_tmp, slot);
    a.dst      = (float *) m.out->data;
    a.x_q8     = q8;
    a.arrived  = hc_mix_memory(hc_mix_arrived, slot) + 3;

    // if the table with the slots of the experts still waits in the list of the copies, the kernel does the copy and the lookup behind it
    int end = m.end;
    int j   = m.end + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    const ggml_tensor * rows = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (rows != nullptr && rows->op == GGML_OP_GET_ROWS && rows->type == GGML_TYPE_I32 && rows->src[0]->type == GGML_TYPE_I32 && rows->src[1]->type == GGML_TYPE_I32 && rows->src[0]->ne[0] == 1) {
        auto & copies = ctx.copies;
        const ggml_tensor * map = rows->src[0];
        const ggml_tensor * ids = rows->src[1];
        bool ok = ggml_is_vector(ids) && ggml_is_contiguous(ids) && ggml_is_contiguous(map) && ggml_is_contiguous(rows) && ggml_is_matrix(map) &&
            ggml_nelements(map) <= SHEXP_THREADS && ggml_nelements(ids) <= SHEXP_THREADS && ggml_nelements(rows) == ggml_nelements(ids);
        for (const ggml_tensor * t : { m.x, m.out, ids, rows, (const ggml_tensor *) (q8 != nullptr ? scratch : nullptr) }) {
            ok = ok && (t == nullptr || !ggml_cuda_tensors_overlap(map, t));
        }
        for (const ggml_tensor * t : { m.x, m.out, ids, (const ggml_tensor *) (q8 != nullptr ? scratch : nullptr) }) {
            ok = ok && (t == nullptr || !ggml_cuda_tensors_overlap(rows, t));
        }
        ok = ok && !ggml_cuda_tensors_overlap(m.out, ids) && (q8 == nullptr || !ggml_cuda_tensors_overlap(scratch, ids));
        for (int k = 0; ok && k < copies.n; ++k) {
            if (copies.dst[k] == map->data && copies.size[k] == ggml_nelements(map)) {
                a.map_host = (const int32_t *) copies.src[k];
                a.map      = (int32_t *) map->data;
                a.ids      = (const int32_t *) ids->data;
                a.slots    = (int32_t *) rows->data;
                a.n_map    = (int) ggml_nelements(map);
                a.n_ids    = (int) ggml_nelements(ids);
                copies.n--;
                for (int c = k; c < copies.n; ++c) {
                    copies.dst [c] = copies.dst [c + 1];
                    copies.src [c] = copies.src [c + 1];
                    copies.size[c] = copies.size[c + 1];
                }
                end = j;
                break;
            }
        }
    }

    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(SHEXP_MAIN + SHEXP_HELP), dim3(SHEXP_THREADS), 0, ctx.stream());
    switch (nt) {
        case 2: ggml_cuda_kernel_launch_together(shexp_block<2>, params, a); break;
        case 3: ggml_cuda_kernel_launch_together(shexp_block<3>, params, a); break;
        case 4: ggml_cuda_kernel_launch_together(shexp_block<4>, params, a); break;
        case 5: ggml_cuda_kernel_launch_together(shexp_block<5>, params, a); break;
        case 6: ggml_cuda_kernel_launch_together(shexp_block<6>, params, a); break;
        case 7: ggml_cuda_kernel_launch_together(shexp_block<7>, params, a); break;
        case 8: ggml_cuda_kernel_launch_together(shexp_block<8>, params, a); break;
    }
    if (q8 != nullptr) {
        q8_written(ctx, m.x, scratch);
    }
    return end - i;
}

//
// a recurrent layer between its two big matmuls as one kernel, see gdn-block.cuh
//

// TIGWELD_GDN_FUSE: 1 with 16 warps per block, 2 with 8 warps, +4 print what does not match and the number of kernels
static int gdn_block_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_GDN_FUSE");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

struct gdn_block_nodes {
    int end;
    const ggml_tensor * cur;
    const ggml_tensor * beta_alpha;
    const ggml_tensor * x;
    const ggml_tensor * z;
    const ggml_tensor * conv;
    const ggml_tensor * dt;
    const ggml_tensor * a;
    const ggml_tensor * gamma;
    const ggml_tensor * state;
    const ggml_tensor * state_dst;
    const ggml_tensor * hist;
    const ggml_tensor * hist_dst;
    ggml_tensor *       out;
    float eps;
    float qk_scale;
    float out_eps;

    // replay, else null
    const ggml_tensor * cols;
    const ggml_tensor * cell;
    const ggml_tensor * n_rep;
    const ggml_tensor * pend[3];
    const ggml_tensor * pend_dst[4];
    int  n_pend;
    bool keep;
};

// no checks of the data pointers
static bool gdn_block_match(const ggml_cgraph * cgraph, const int i, gdn_block_nodes & m) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_GET_ROWS,                                          //  0: pending k, v, gates and betas
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,  //  3: conv of [window | x], store of the window
        GGML_OP_MUL_MAT,                                                                               //  9: beta and alpha
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE,                              // 10: q and k
        GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY,                                        // 14: gate and beta
        GGML_OP_GATED_DELTA_NET, GGML_OP_CPY,                                                          // 18: store of the state
        GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY,                                            // 20: stores of k, v, gate and beta
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL,                                     // 24: gated norm
    };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);
    constexpr int n_max = 128;

    constexpr int64_t E = GDN_BLOCK_EMBD;
    constexpr int64_t D = GDN_BLOCK_DIM;
    constexpr int64_t V = GDN_BLOCK_V;
    constexpr int64_t K = GDN_BLOCK_K;
    constexpr int64_t C = GDN_BLOCK_CHANNELS;
    constexpr int64_t N = GDN_BLOCK_WINDOW;

    const bool replay = cgraph->nodes[i]->op == GGML_OP_GET_ROWS;
    if ((!replay && cgraph->nodes[i]->op != GGML_OP_CONCAT) || ggml_is_empty(cgraph->nodes[i])) {
        return false;
    }
    int step = 0;
    const auto no = [&](const int line) {
        if (step > 9 && (gdn_block_mode() & 4) != 0) {
            GGML_LOG_INFO("gdn_block: %s: step %d, no match in line %d\n", cgraph->nodes[i]->name, step, line);
        }
        return false;
    };

    int                 idxs[n_max];
    ggml_op             idx_ops[n_max];
    int                 outs[n_max];
    int                 at[n_ops] = {};
    const ggml_tensor * nd[n_ops] = {};
    int n      = 0;
    int n_outs = 0;
    const auto member = [&](const ggml_tensor * t) {
        t = t->view_src != nullptr ? t->view_src : t;
        for (int k = 0; k < n; ++k) {
            if (cgraph->nodes[idxs[k]] == t) {
                return true;
            }
        }
        return false;
    };
    for (int j = i; step < n_ops; ++j) {
        while (!replay && (step < 4 || step == 6 || (step >= 20 && step < 24))) {
            ++step;
        }
        if (j >= cgraph->n_nodes || n == n_max) {
            return no(__LINE__);
        }
        const ggml_tensor * node  = cgraph->nodes[j];
        const bool          store = node->op == GGML_OP_CPY;
        if (ggml_cuda_is_view_or_noop(node)) {
            // the views of the results and the stores without rows
            if (!member(store ? node->src[0] : node)) {
                continue;
            }
        } else {
            if (node->op != ops[step]) {
                return no(__LINE__);
            }
            nd[step] = node;
            at[step] = j;
            ++step;
        }
        idxs   [n] = j;
        idx_ops[n] = node->op;
        ++n;
        if (store || step == n_ops) {
            outs[n_outs++] = j;
        }
        m.end = j;
    }

    // beta and alpha
    const ggml_tensor * ba = nd[9];
    const int64_t       nt = ba->ne[1];
    m.beta_alpha = ba->src[0];
    m.cur        = ba->src[1];
    if (!is_f32(ba) || !ggml_is_contiguous(ba) || ba->ne[0] != 2*V || ggml_nelements(ba) != 2*V*nt ||
            m.beta_alpha->type != GGML_TYPE_BF16 || !ggml_is_contiguous(m.beta_alpha) || m.beta_alpha->ne[0] != E || ggml_nelements(m.beta_alpha) != 2*V*E ||
            !is_f32(m.cur) || !ggml_is_contiguous(m.cur) || m.cur->ne[0] != E || ggml_nelements(m.cur) != E*nt) {
        return no(__LINE__);
    }

    // conv
    const ggml_tensor * cat  = nd[4];
    const ggml_tensor * tail = nd[5]->src[0];
    const ggml_tensor * conv = nd[7];
    const ggml_tensor * silu = nd[8];
    m.hist_dst = nd[5]->src[1];
    m.conv     = conv->src[1];
    if (replay) {
        const ggml_tensor * win = nd[3];
        const ggml_tensor * tr  = nd[6]->src[0];
        m.hist = win->src[0];
        m.cols = win->src[1];
        m.x    = cat->src[1];
        const int64_t n_dst = tail->ne[1];
        m.keep = n_dst != N;
        if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat || conv->src[0] != nd[6] ||
                !ggml_is_contiguous(cat) || !ggml_is_contiguous(nd[6]) || (m.keep && n_dst != N + nt) || !is_part_of(tail, cat, (N + nt - n_dst)*C, { C, n_dst, 1, 1 }, { C }) ||
                !is_f32(m.hist) || m.hist->ne[0] != C || m.hist->ne[2] != 1 || m.hist->ne[3] != 1 || !is_i32(m.cols, N) ||
                !is_f32(m.hist_dst) || !ggml_are_same_shape(m.hist_dst, tail) || m.hist_dst->nb[1] != m.hist->nb[1]) {
            return no(__LINE__);
        }
    } else {
        const ggml_tensor * tr = cat->src[1];
        m.hist = cat->src[0];
        m.cols = nullptr;
        m.keep = false;
        if (ggml_get_op_params_i32(cat, 0) != 0 || tr->op != GGML_OP_TRANSPOSE || conv->src[0] != cat || !ggml_is_contiguous(cat) || !is_part_of(tail, cat, nt, { N, C, 1, 1 }, { N + nt }) ||
                !is_f32(m.hist) || m.hist->ne[0] != N || ggml_nelements(m.hist) != N*C || !ggml_is_contiguous(m.hist) ||
                !is_f32(m.hist_dst) || m.hist_dst->ne[0] != N*C || ggml_nelements(m.hist_dst) != N*C) {
            return no(__LINE__);
        }
        m.x = tr->src[0];
    }
    if (!is_f32(m.x) || m.x->ne[0] != C || ggml_nelements(m.x) != C*nt || !is_f32(m.conv) || !ggml_is_contiguous(m.conv) || m.conv->ne[0] != N + 1 || ggml_nelements(m.conv) != (N + 1)*C ||
            !is_unary(silu, GGML_UNARY_OP_SILU) || silu->src[0] != conv || !is_f32(silu) || !ggml_is_contiguous(silu) || silu->ne[0] != C || ggml_nelements(silu) != C*nt) {
        return no(__LINE__);
    }

    // q, k, gate and beta
    const ggml_tensor * gdn = nd[18];
    const ggml_tensor * q   = nd[11];
    const ggml_tensor * k   = nd[13];
    const ggml_tensor * mul = nd[16];
    m.dt       = nd[14]->src[1];
    m.a        = mul->src[1];
    m.eps      = ggml_get_op_params_f32(nd[10], 0);
    m.qk_scale = ggml_get_op_params_f32(q, 0);
    if (q->src[0] != nd[10] || k->src[0] != nd[12] || !is_part_of(nd[10]->src[0], silu, 0, { D, K, nt, 1 }, { D, C }) || !is_part_of(nd[12]->src[0], silu, K*D, { D, K, nt, 1 }, { D, C }) ||
            ggml_get_op_params_f32(nd[12], 0) != m.eps || ggml_get_op_params_f32(k, 0) != m.qk_scale || ggml_get_op_params_f32(q, 1) != 0.0f || ggml_get_op_params_f32(k, 1) != 0.0f) {
        return no(__LINE__);
    }
    if (!is_part_of(nd[14]->src[0], ba, V, { V, nt, 1, 1 }, { 2*V }) || !is_unary(nd[15], GGML_UNARY_OP_SOFTPLUS) || nd[15]->src[0] != nd[14] || mul->src[0] != nd[15] ||
            !is_f32(m.dt) || !ggml_is_contiguous(m.dt) || m.dt->ne[0] != V || ggml_nelements(m.dt) != V || !is_f32(m.a) || !ggml_is_contiguous(m.a) || m.a->ne[0] != V || ggml_nelements(m.a) != V ||
            !is_unary(nd[17], GGML_UNARY_OP_SIGMOID) || !is_part_of(nd[17]->src[0], ba, 0, { 1, V, nt, 1 }, { 1, 2*V })) {
        return no(__LINE__);
    }

    // delta net and its stores
    m.state     = gdn->src[5];
    m.state_dst = nd[19]->src[1];
    if (!is_f32(gdn) || !is_part_of(gdn->src[0], q, 0, { D, K, nt, 1 }, { D, K*D }) || !is_part_of(gdn->src[1], k, 0, { D, K, nt, 1 }, { D, K*D }) ||
            !is_part_of(gdn->src[2], silu, 2*K*D, { D, V, nt, 1 }, { D, C }) || !is_part_of(gdn->src[3], mul, 0, { 1, V, nt, 1 }, { 1, V }) || !is_part_of(gdn->src[4], nd[17], 0, { 1, V, nt, 1 }, { 1, V }) ||
            !is_f32(m.state) || !ggml_is_contiguous(m.state) || m.state->ne[0] != D || m.state->ne[1] != D || ggml_nelements(m.state) != D*D*V || ggml_get_op_params_i32(gdn, 0) > 1 ||
            (gdn->src[6] != nullptr) != replay || (!is_part_of(nd[19]->src[0], gdn, V*D*nt, { D*D*V, 1, 1, 1 }, {}) && !is_part_of(nd[19]->src[0], gdn, V*D*nt, { D, D, V, 1 }, { D, D*D })) ||
            !is_f32(m.state_dst) || !ggml_is_contiguous(m.state_dst) || ggml_nelements(m.state_dst) != D*D*V) {
        return no(__LINE__);
    }
    m.cell   = nullptr;
    m.n_rep  = nullptr;
    m.n_pend = 0;
    if (replay) {
        m.n_rep  = gdn->src[9];
        m.cell   = nd[0]->src[1];
        m.n_pend = ggml_get_op_params_i32(gdn, 1);
        const int64_t P = m.n_pend;
        if (P < 1 || (ggml_get_op_params_i32(gdn, 2) != 0) != m.keep || !is_i32(m.n_rep, 1) || !is_i32(m.cell, 1) ||
                !is_part_of(gdn->src[6], nd[0], 0, { D, K, P, 1 }, { D, K*D }) || !is_part_of(gdn->src[7], nd[1], 0, { D, V, P, 1 }, { D, V*D }) || !is_part_of(gdn->src[8], nd[2], 0, { 1, V, 2*P, 1 }, { 1, V })) {
            return no(__LINE__);
        }
        const int64_t n_row[3] = { K*D*P, V*D*P, 2*V*P };
        for (int j = 0; j < 3; ++j) {
            m.pend[j] = nd[j]->src[0];
            if (nd[j]->src[1] != m.cell || !is_f32(m.pend[j]) || !ggml_is_matrix(m.pend[j]) || !ggml_is_contiguous(m.pend[j]) || m.pend[j]->ne[0] != n_row[j]) {
                return no(__LINE__);
            }
        }
        for (int j = 0; j < 4; ++j) {
            const ggml_tensor * in  = gdn->src[1 + j];
            const ggml_tensor * dst = nd[20 + j]->src[1];
            if (!is_part_of(nd[20 + j]->src[0], in, 0, { in->ne[0], in->ne[1], nt, 1 }, { in->ne[0], (int64_t) (in->nb[2]/sizeof(float)) }) ||
                    !is_part_of(dst, dst, 0, { in->ne[0], in->ne[1], nt, 1 }, { in->ne[0], in->ne[0]*in->ne[1] })) {
                return no(__LINE__);
            }
            m.pend_dst[j] = dst;
        }
    }

    // gated norm
    q8_chain c;
    if (!q8_chain_match(cgraph, at[24], c) || c.kind != Q8_CHAIN_NORM_GATE || c.end() != at[27]) {
        return no(__LINE__);
    }
    m.out     = c.out();
    m.gamma   = c.gamma;
    m.z       = c.keep[1];
    m.out_eps = ggml_get_op_params_f32(c.nodes[0], 0);
    if (!is_part_of(c.keep[0], gdn, 0, { D, V, nt, 1 }, { D, V*D }) || m.z->nb[1] != D*sizeof(float)) {
        return no(__LINE__);
    }

    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, idx_ops, outs, n_outs) || no(__LINE__);
}

int ggml_cuda_try_fuse_gdn_block(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int mode = gdn_block_mode();
    gdn_block_nodes m;
    if ((mode & 3) == 0 || cuda_ctx->convert_links.empty() || !gdn_block_match(cgraph, i, m)) {
        return 0;
    }
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    const auto no = [&](const int line) {
        if ((mode & 4) != 0) {
            GGML_LOG_INFO("gdn_block: %s: not possible, line %d\n", m.out->name, line);
        }
        return 0;
    };

    const int64_t nt   = m.cur->ne[1];
    const bool    rep  = m.cols != nullptr;
    const int     slot = hc_mix_slot(ctx);
    if (nt > GDN_BLOCK_TOKENS || m.n_pend > GDN_BLOCK_PEND || !ggml_cuda_can_launch_together(ctx.device, GDN_BLOCK_V) || slot < 0) {
        return no(__LINE__);
    }
    for (const int64_t v : { (int64_t) (uintptr_t) m.conv->data, (int64_t) (uintptr_t) m.z->data, (int64_t) m.z->nb[2], (int64_t) (uintptr_t) m.gamma->data, (int64_t) (uintptr_t) m.out->data }) {
        if (v % sizeof(float4) != 0) {
            return no(__LINE__);
        }
    }
    // a block reads its part of the state, the window and the pending rows before it writes them
    if (m.hist->data != m.hist_dst->data || (m.state->data != m.state_dst->data && ggml_cuda_tensors_overlap(m.state, m.state_dst))) {
        return no(__LINE__);
    }

    ggml_tensor * scratch;
    block_q8_1  * q8 = q8_scratch(ctx, m.out, scratch);
    if (q8 == nullptr || ggml_cuda_tensors_overlap(m.out, scratch)) {
        return no(__LINE__);
    }
    // other blocks can still read these when a block writes its result
    for (const ggml_tensor * t : { m.cur, m.x, m.z, m.cols, m.cell, m.n_rep }) {
        if (t != nullptr && (ggml_cuda_tensors_overlap(m.out, t) || ggml_cuda_tensors_overlap(scratch, t))) {
            return no(__LINE__);
        }
    }

    gdn_block_args a = {};
    a.cur        = (const float *) m.cur->data;
    a.beta_alpha = m.beta_alpha->data;
    a.x          = (const float *) m.x->data;
    a.z          = (const float *) m.z->data;
    a.conv       = (const float *) m.conv->data;
    a.dt         = (const float *) m.dt->data;
    a.a          = (const float *) m.a->data;
    a.gamma      = (const float *) m.gamma->data;
    a.out        = (float *) m.out->data;
    a.out_q8     = q8;
    a.state      = (const float *) m.state->data;
    a.state_out  = (float *) m.state_dst->data;
    a.hist       = (const float *) m.hist->data;
    a.hist_out   = (float *) m.hist_dst->data;
    a.hist_c     = rep ? 1 : GDN_BLOCK_WINDOW;
    a.hist_j     = rep ? m.hist->nb[1]/sizeof(float) : 1;
    a.arrived    = hc_mix_memory(hc_mix_arrived, slot) + 8; // the first ones are for hc_mix_q8 and moe_router
    if (rep) {
        a.cols  = (const int32_t *) m.cols->data;
        a.cell  = (const int32_t *) m.cell->data;
        a.n_rep = (const int32_t *) m.n_rep->data;
        for (int j = 0; j < 3; ++j) {
            a.pend[j] = (const float *) m.pend[j]->data;
        }
        for (int j = 0; j < 4; ++j) {
            a.pend_out[j] = (float *) m.pend_dst[j]->data;
        }
    }
    a.n_pend     = m.n_pend;
    a.keep       = m.keep;
    a.stride_x   = m.x->nb[1]/sizeof(float);
    a.stride_z   = m.z->nb[2]/sizeof(float);
    a.eps        = m.eps;
    a.qk_scale   = m.qk_scale;
    a.attn_scale = 1.0f / sqrtf((float) GDN_BLOCK_DIM);
    a.out_eps    = m.out_eps;
    a.next       = next_read_from(cgraph, m.end + 1);

    const auto launch = [&](auto n_tokens, auto n_warps) {
        constexpr int n  = decltype(n_tokens)::value;
        constexpr int nw = decltype(n_warps)::value;
        const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(GDN_BLOCK_V), dim3(nw*WARP_SIZE), 0, ctx.stream());
        if (!rep) {
            ggml_cuda_kernel_launch_together(gdn_block<nv_bfloat16, n, 0, nw>, params, a);
        } else if (m.n_pend <= 4) {
            ggml_cuda_kernel_launch_together(gdn_block<nv_bfloat16, n, 4, nw>, params, a);
        } else {
            ggml_cuda_kernel_launch_together(gdn_block<nv_bfloat16, n, 8, nw>, params, a);
        }
    };
    const auto launch_nt = [&](auto n_warps) {
        switch (nt) {
            case 1: launch(std::integral_constant<int, 1>{}, n_warps); break;
            case 2: launch(std::integral_constant<int, 2>{}, n_warps); break;
            case 3: launch(std::integral_constant<int, 3>{}, n_warps); break;
            case 4: launch(std::integral_constant<int, 4>{}, n_warps); break;
            case 5: launch(std::integral_constant<int, 5>{}, n_warps); break;
            case 6: launch(std::integral_constant<int, 6>{}, n_warps); break;
            case 7: launch(std::integral_constant<int, 7>{}, n_warps); break;
            case 8: launch(std::integral_constant<int, 8>{}, n_warps); break;
        }
    };
    if (mode & 2) {
        launch_nt(std::integral_constant<int, 8>{});
    } else {
        launch_nt(std::integral_constant<int, 16>{});
    }
    q8_written(ctx, m.out, scratch);

    if ((mode & 4) != 0) {
        static std::atomic<int> n_kernels{0};
        const int n = ++n_kernels;
        if ((n & (n - 1)) == 0) {
            GGML_LOG_INFO("gdn_block: %d kernels, the last one for %d tokens, replay %d\n", n, (int) nt, (int) rep);
        }
    }
    return m.end - i;
}

void ggml_cuda_gdn_block_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if ((gdn_block_mode() & 3) == 0) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        gdn_block_nodes m;
        if (!gdn_block_match(cgraph, i, m) || m.cur->ne[1] >= 32) {
            continue; // only the small graphs of a generation step, the plan of the large ones stays as it is
        }
        for (const ggml_tensor * t : { m.cur, m.x, m.z, m.cols, m.cell, m.n_rep }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), m.out);
            }
        }
        i = m.end;
    }
}

int ggml_cuda_try_fuse_q8_share(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->convert_links.empty()) {
        return 0;
    }
    if (const int n = hc_mix_host_try(*cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n = hc_mix_try(*cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n = moe_router_try(*cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n = shexp_try(*cuda_ctx, cgraph, i)) {
        return n;
    }
    q8_chain c;
    if (!q8_chain_match(cgraph, i, c) || (q8_share_mask() & (8 << c.kind)) == 0) {
        return 0;
    }
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    ggml_tensor * out = c.out();
    ggml_tensor * scratch;
    const bool    padded = c.kind == Q8_CHAIN_SCALE_SILU;
    block_q8_1  * q8 = q8_scratch(ctx, out, scratch, padded);
    if (q8 == nullptr) {
        return 0;
    }
    for (int k = 0; k < c.n_keep; ++k) {
        if (ggml_cuda_tensors_overlap(out, c.keep[k])) {
            return 0;
        }
        for (const int64_t v : { (int64_t) (uintptr_t) c.keep[k]->data, (int64_t) c.keep[k]->nb[1], (int64_t) c.keep[k]->nb[2] }) {
            if (c.kind == Q8_CHAIN_NORM_GATE && v % sizeof(float4) != 0) {
                return 0;
            }
        }
    }

    switch (c.kind) {
        case Q8_CHAIN_POST_NORM:
            {
                const ggml_tensor * gate = c.keep[2];
                ggml_tensor *       post = c.nodes[2];
                const int64_t hc = post->ne[1];
                const int64_t nt = post->ne[2];
                if (gate->ne[1] != nt || ggml_nelements(gate) != hc*nt || c.keep[0]->ne[1] != nt || ggml_cuda_tensors_overlap(post, out)) {
                    return 0;
                }
                for (int k = 0; k < c.n_keep; ++k) {
                    if (ggml_cuda_tensors_overlap(post, c.keep[k])) {
                        return 0;
                    }
                }
                const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(hc, nt), dim3(HC_POST_NORM_THREADS),
                    HC_POST_NORM_THREADS/WARP_SIZE*sizeof(float), ctx.stream());
                ggml_cuda_kernel_launch(hc_post_norm_q8, params, (const float *) c.keep[0]->data, (const float *) c.keep[1]->data, (const float *) gate->data, (const float *) c.gamma->data,
                    (float *) post->data, (float *) out->data, q8, (int) post->ne[0], (int) hc, (int64_t) (gate->nb[1]/sizeof(float)),
                    ggml_get_op_params_f32(c.nodes[1], 0), ggml_get_op_params_f32(c.nodes[3], 0));
            } break;
        case Q8_CHAIN_SCALE_SILU:
            {
                ggml_tensor *       scale = c.nodes[0];
                const ggml_tensor * x     = c.keep[0];
                if ((x->data != scale->data && ggml_cuda_tensors_overlap(x, scale)) || ggml_cuda_tensors_overlap(scale, out)) {
                    return 0;
                }
                const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(scale->ne[1]), dim3(GGML_PAD(scale->ne[0], WARP_SIZE)), 0, ctx.stream());
                ggml_cuda_kernel_launch(scale_silu_q8, params, (const float *) x->data, (float *) scale->data, (float *) out->data, q8,
                    (int) scale->ne[0], (int) out->ne[0], ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));
            } break;
        case Q8_CHAIN_NORM_GATE:
            {
                const ggml_tensor * x = c.keep[0];
                const ggml_tensor * z = c.keep[1];
                constexpr int warps = 4;
                const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3((x->ne[1] + warps - 1)/warps, x->ne[2]), dim3(warps*WARP_SIZE), 0, ctx.stream());
                ggml_cuda_kernel_launch(norm_gate_q8, params, (const float *) x->data, (const float *) c.gamma->data, (const float *) z->data, (float *) out->data, q8, (int) x->ne[1],
                    (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)), (int64_t) (z->nb[1]/sizeof(float)), (int64_t) (z->nb[2]/sizeof(float)),
                    ggml_get_op_params_f32(c.nodes[0], 0));
            } break;
    }
    q8_written(ctx, out, scratch, padded);
    return c.end() - i;
}

// the last node of the kernel that reads src1 at node j, a fused kernel can write the dst of later nodes
static int q8_reader_end(const ggml_cgraph * cgraph, int j) {
    const ggml_tensor * chain[9] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;
    for (int k = j + 1; k < std::min(cgraph->n_nodes, j + 9); ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            const ggml_tensor * src = node->src[s];
            depends = src != nullptr && std::any_of(chain, chain + n_chain, [&](const ggml_tensor * t) { return src == t || src->view_src == t; });
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }
    return end;
}

void ggml_cuda_q8_share_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    struct reader_group {
        const ggml_tensor * t;
        std::vector<int> readers;
        int64_t ne0 = 0;
    };
    std::vector<reader_group> groups;
    std::unordered_map<const ggml_tensor *, int> index;   // tensor -> node
    std::unordered_map<const ggml_tensor *, int> writers; // tensor -> first node of the kernel that writes its q8_1 rows
    std::unordered_map<const ggml_tensor *, q8_chain> chains;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        index[node] = i;

        const ggml_tensor * outs[2];
        for (int k = ggml_cuda_nemo_outputs(cgraph, i, outs) - 1; k >= 0; --k) {
            writers.emplace(outs[k], i);
        }

        q8_chain c;
        if (const ggml_tensor * out = ggml_cuda_ffn_ends_writes_q8(cgraph, i)) {
            writers.emplace(out, i);
        } else if (q8_chain_match(cgraph, i, c)) {
            writers.emplace(c.out(), i);
            chains.emplace(c.out(), c);
        } else if (q8_can_write(node)) {
            writers.emplace(node, i);
        } else if (node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                (cgraph->nodes[i + 1]->src[0] == node || cgraph->nodes[i + 1]->src[1] == node)) {
            writers.emplace(cgraph->nodes[i + 1], i);
        }

        if (node->op == GGML_OP_MUL) {
            node->extra = nullptr;
        }
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        // a link left from an earlier split of the same graph
        node->extra = nullptr;

        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[0] % QK8_1 != 0 || src1->ne[0] > 4*4096) {
            continue;
        }
        const ggml_tensor * t = (src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0 ? src1->view_src : src1;
        if (t->type != src1->type || ggml_nelements(t) != ggml_nelements(src1)) {
            continue;
        }
        auto it = std::find_if(groups.begin(), groups.end(), [&](const reader_group & g) { return g.t == t; });
        if (it == groups.end()) {
            groups.push_back({ t, {}, 0 });
            it = groups.end() - 1;
        }
        it->readers.push_back(i);
        it->ne0 = std::max(it->ne0, src1->ne[0]);
    }

    for (const reader_group & g : groups) {
        const auto w = writers.find(g.t);
        if (w == writers.end() && g.readers.size() < 2) {
            continue;
        }
        const auto idx = index.find(g.t);
        const int start = w != writers.end() ? w->second : idx != index.end() ? idx->second : 0;
        int last = start;
        for (const int j : g.readers) {
            last = std::max(last, q8_reader_end(cgraph, j));
        }
        // an op in place changes the tensor, the rows are then old
        const ggml_tensor * root = g.t->view_src != nullptr ? g.t->view_src : g.t;
        bool changed = false;
        for (int k = idx != index.end() ? idx->second + 1 : 0; k < g.readers.back() && !changed; ++k) {
            const ggml_tensor * node = cgraph->nodes[k];
            changed = node->view_src == root && !ggml_op_is_empty(node->op);
        }
        if (changed) {
            continue;
        }

        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const size_t nbytes = (size_t) MMVQ_MAX_BATCH_SIZE*GGML_PAD(g.ne0, MATRIX_ROW_PADDING)/QK8_1*sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[start], cgraph->nodes[last]);
        scratch->extra = const_cast<ggml_tensor *>(g.t);
        for (const int j : g.readers) {
            cgraph->nodes[j]->extra = scratch;
        }

        const auto c = chains.find(g.t);
        if (c != chains.end()) {
            for (int k = 0; k < c->second.n_keep; ++k) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(c->second.keep[k]), c->second.out());
            }
        }
    }
}

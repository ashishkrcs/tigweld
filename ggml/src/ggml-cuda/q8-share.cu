#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "mmvq.cuh"
#include "q8-share.cuh"
#include "unary.cuh"

#include <algorithm>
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

// 4 values per lane, 8 lanes make block i/8
static __device__ __forceinline__ void q8_store4(block_q8_1 * y, const int64_t i, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);

    const float d = amax / 127.0f;
    char4 q;
    q.x = amax == 0.0f ? 0 : roundf(v.x / d);
    q.y = amax == 0.0f ? 0 : roundf(v.y / d);
    q.z = amax == 0.0f ? 0 : roundf(v.z / d);
    q.w = amax == 0.0f ? 0 : roundf(v.w / d);
    const int sum = warp_reduce_sum<8>((int) q.x + q.y + q.z + q.w);

    block_q8_1 & b = y[i / 8];
    ((char4 *) b.qs)[i % 8] = q;
    if (i % 8 == 0) {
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

static bool is_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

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

int ggml_cuda_try_fuse_q8_share(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->convert_links.empty()) {
        return 0;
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

        q8_chain c;
        if (q8_chain_match(cgraph, i, c)) {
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

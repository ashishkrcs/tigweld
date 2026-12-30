#include "pp.cuh"

#include "fusion.cuh"
#include "gated_delta_net.cuh"
#include "ssm-conv.cuh"
#include "pp-conv.cuh"
#include "pp-fattn.cuh"
#include "pp-fmm.cuh"
#include "pp-gdn.cuh"
#include "pp-gemm.cuh"
#include "pp-hc.cuh"
#include "pp-mm.cuh"
#include "pp-moe.cuh"
#include "pp-qsa.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

// TIGWELD_PP_LOG=1: print at the end how often each part ran
struct pp_counts {
    int64_t n[12] = {};

    void add(const ggml_cuda_pp_part part) {
        int bit = 0;
        while (((unsigned) part >> bit & 1) == 0) {
            ++bit;
        }
        ++n[bit];
    }

    ~pp_counts() {
        const char * env = getenv("TIGWELD_PP_LOG");
        if (env != nullptr && atoi(env) != 0) {
            fprintf(stderr, "pp: gdn %lld, hc %lld, mm %lld, conv %lld, norm %lld, qsa %lld, moe %lld and %lld whole ffn, attention %lld, float mm %lld, packed mm %lld, list attention %lld\n", (long long) n[1], (long long) n[2], (long long) n[3],
                (long long) n[4], (long long) n[5], (long long) n[6], (long long) n[7], (long long) n[0], (long long) n[8], (long long) n[9], (long long) n[10], (long long) n[11]);
        }
    }
};
static pp_counts g_pp_counts;

static int pp_parts() {
    static const int parts = [] {
        const char * env = getenv("TIGWELD_PP");
        const int v = env != nullptr ? atoi(env) : 0;
        return v == 1 ? 1022 + 2048 : v;
    }();
    return parts;
}

bool ggml_cuda_pp_enabled(const ggml_cuda_pp_part part, const int64_t n_tokens) {
    static const int n_min = [] {
        const char * env = getenv("TIGWELD_PP_MIN");
        return std::max(env != nullptr ? atoi(env) : 64, 33);
    }();
    return (pp_parts() & part) != 0 && n_tokens >= n_min && ggml_cuda_info().devices[ggml_cuda_get_device()].cc >= GGML_CUDA_CC_TURING;
}

void ggml_cuda_pp_count(const ggml_cuda_pp_part part) {
    g_pp_counts.add(part);
}

//
// matmuls
//

template <int wr, int wc, int split_k, bool packed>
static void pp_mm_launch_t(const uint8_t * x, const uint8_t * y, float * dst, const pp_mm_dims & d, cudaStream_t stream) {
    constexpr int nrg = 8;
    constexpr int ncg = 8;
    const dim3   grid((d.cols + ncg*8*wc - 1)/(ncg*8*wc), d.rows/(nrg*8*wr));
    const dim3   block(32, wr*wc*split_k);
    const size_t smem = (split_k - 1)*wr*wc*ncg*32*sizeof(float2);
    pp_mm_q8_kernel<nrg, ncg, wr, wc, split_k, 1, 2, packed><<<grid, block, smem, stream>>>(x, y, dst, d.rs, d.k/64, pp_y_stride(d.cols), d.cols, d.ds);
}

// y: the quantized activations in the layout of pp_quantize_kernel
static void pp_mm_launch(ggml_backend_cuda_context & ctx, const uint8_t * x, const uint8_t * y, float * dst, const pp_mm_dims & d) {
    cudaStream_t stream = ctx.stream();
    // few tiles do not fill the GPU, the warps then share the tiles along K
    const int64_t n_tiles = (d.cols + 63)/64*(d.rows/64);
    if (d.cols > 192 && n_tiles >= 64) {
        // the copy of the weights takes less time than the kernel wins with them
        ggml_cuda_pool_alloc<uint8_t> xp(ctx.pool(), pp_pk_size(d.k, d.rows));
        pp_mm_pack_launch(x, xp.get(), d.rs, d.k, d.rows, stream);
        pp_mm_launch_t<1, 2, 2, true>(xp.get(), y, dst, d, stream);
    } else if (n_tiles >= 128 || d.k < 1024) {
        pp_mm_launch_t<2, 2, 2, false>(x, y, dst, d, stream);
    } else {
        pp_mm_launch_t<1, 1, 8, false>(x, y, dst, d, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool pp_is_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

static bool pp_is_q8_matrix(const ggml_tensor * t) {
    return t->type == GGML_TYPE_Q8_0 && ggml_is_matrix(t) && ggml_is_contiguous(t) && (uintptr_t) t->data % 4 == 0 && t->ne[0] % 128 == 0;
}

static bool pp_mul_mat_dims(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, pp_mm_dims & d) {
    d.k    = src0->ne[0];
    d.rows = src0->ne[1];
    d.cols = src1->ne[1];
    d.rs   = src0->nb[1];
    d.ds   = dst->nb[1]/sizeof(float);
    return ggml_cuda_pp_enabled(GGML_CUDA_PP_MM, d.cols) && pp_is_q8_matrix(src0) && d.rows % 128 == 0 && pp_is_f32(src1) && pp_is_f32(dst) &&
            ggml_is_matrix(src1) && ggml_is_matrix(dst) && ggml_cuda_is_aligned(src1, 16);
}

bool ggml_cuda_pp_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_pp_mul_mat_packed(ctx, src0, src1, dst)) {
        g_pp_counts.add(GGML_CUDA_PP_PACKED);
        return true;
    }
    pp_mm_dims d;
    if (!pp_mul_mat_dims(src0, src1, dst, d)) {
        return false;
    }
    ggml_cuda_pool_alloc<uint8_t> y(ctx.pool(), pp_y_size(d.k, d.cols));
    pp_quantize_launch((const float *) src1->data, src1->nb[1]/sizeof(float), y.get(), d.k, d.cols, ctx.stream());
    pp_mm_launch(ctx, (const uint8_t *) src0->data, y.get(), (float *) dst->data, d);
    g_pp_counts.add(GGML_CUDA_PP_MM);
    return true;
}

// a weight of the image encoder, or its copy on the device: the scheduler puts the backend before the name
static bool pp_is_image_weight(const ggml_tensor * t) {
    return strncmp(t->name, "v.", 2) == 0 || strncmp(t->name, "mm.", 3) == 0 || strstr(t->name, "#v.") != nullptr || strstr(t->name, "#mm.") != nullptr;
}

// TIGWELD_PP_IMAGE=1: the matmuls and the attention of the image encoder with FP16 MMA and FP32 sums
static bool pp_image_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_PP_IMAGE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled && ggml_cuda_pp_enabled(GGML_CUDA_PP_FMM, INT64_MAX);
}

// dst = src0*src1, with the bias and the GELU behind it if they are there
static bool pp_mul_mat_image(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * bias, const bool gelu, ggml_tensor * dst) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t k    = src0->ne[0];
    const int64_t rows = src0->ne[1];
    const int64_t cols = ggml_nrows(src1);
    if (!pp_image_enabled() || k*rows*cols < 100000000 || !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || !pp_is_f32(src1) || !pp_is_f32(dst) ||
            (!ggml_is_matrix(src1) && (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst))) || ggml_prec_get_acc(mm) == GGML_PREC_F32 ||
            (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32)) {
        return false;
    }
    ggml_cuda_pool_alloc<uint8_t> w(ctx.pool(), pp_gm_size(k, rows));
    ggml_cuda_pool_alloc<uint8_t> x(ctx.pool(), pp_gm_size(k, cols));
    switch (src0->type) {
        case GGML_TYPE_BF16: pp_gm_pack_launch((const __nv_bfloat16 *) src0->data, w.get(), k, k, rows, PP_FMM_SCALE, ctx.stream()); break;
        case GGML_TYPE_F16:  pp_gm_pack_launch((const __half        *) src0->data, w.get(), k, k, rows, PP_FMM_SCALE, ctx.stream()); break;
        default:             pp_gm_pack_launch((const float         *) src0->data, w.get(), k, k, rows, PP_FMM_SCALE, ctx.stream()); break;
    }
    pp_gm_pack_launch((const float *) src1->data, x.get(), src1->nb[1]/sizeof(float), k, cols, 1.0f, ctx.stream());
    pp_gm_launch(w.get(), x.get(), bias ? (const float *) bias->data : nullptr, gelu, (float *) dst->data, dst->nb[1]/sizeof(float), k, rows, cols, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_FMM);
    return true;
}

// attention without a mask, head size 72
bool ggml_cuda_pp_image_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int D = 72;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (!pp_image_enabled() || dst->src[3] != nullptr || dst->src[4] != nullptr || dst->src[5] != nullptr || q->ne[0] != D || k->ne[0] != D || v->ne[0] != D ||
            q->ne[1] != k->ne[1] || q->ne[2] != k->ne[2] || k->ne[2] != v->ne[2] || q->ne[3] != 1 || q->ne[1] < 32 || !pp_is_f32(q) || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            k->nb[0] != sizeof(__half) || v->nb[0] != sizeof(__half) || k->nb[1] % 4 != 0 || k->nb[2] % 4 != 0 || !pp_is_f32(dst) || !ggml_is_contiguous(dst)) {
        return false;
    }
    pp_ia_args a = {};
    a.q       = (const char *) q->data;
    a.k       = (const char *) k->data;
    a.v       = (const char *) v->data;
    a.dst     = (float *) dst->data;
    a.nbq1    = q->nb[1];
    a.nbq2    = q->nb[2];
    a.nbk1    = k->nb[1];
    a.nbk2    = k->nb[2];
    a.nbv1    = v->nb[1];
    a.nbv2    = v->nb[2];
    a.scale   = ggml_get_op_params_f32(dst, 0);
    a.n       = q->ne[1];
    a.n_heads = q->ne[2];

    ggml_cuda_pool_alloc<uint8_t> kp(ctx.pool(), pp_ia_size(D, a.n, a.n_heads));
    ggml_cuda_pool_alloc<uint8_t> vp(ctx.pool(), pp_ia_size(D, a.n, a.n_heads));
    a.kp = (uint4 *) kp.get();
    a.vp = (uint4 *) vp.get();
    pp_ia_launch<D>(a, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_pp_mul_mat_float(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (pp_is_image_weight(src0)) {
        return pp_mul_mat_image(ctx, dst, nullptr, false, dst);
    }
    pp_fmm_dims d;
    d.k    = src0->ne[0];
    d.rows = src0->ne[1];
    d.cols = src1->ne[1];
    d.rs   = src0->nb[1];
    d.xs   = src1->nb[1]/sizeof(float);
    d.ds   = dst->nb[1]/sizeof(float);
    // the activations are rounded to FP16, that is only measured for weights
    if (src0->op != GGML_OP_NONE) {
        return false;
    }
    // a small matmul does not fill the GPU. For a large matrix a few columns are enough, the usual path makes an F32 copy of BF16 weights for more than 8
    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_FMM, INT64_MAX) || (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F32) || d.cols <= 8 || d.k*d.rows*d.cols < 100000000 ||
            !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || !ggml_cuda_is_aligned(src0, 16) || d.k % 32 != 0 || d.k < 256 || d.rows % 64 != 0 ||
            !pp_is_f32(src1) || !ggml_is_matrix(src1) || !ggml_cuda_is_aligned(src1, 16) || !pp_is_f32(dst) || !ggml_is_matrix(dst) || ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }
    if (src0->type == GGML_TYPE_BF16) {
        pp_fmm_launch<true >((const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data, d, ctx.stream());
    } else {
        pp_fmm_launch<false>((const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data, d, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_FMM);
    return true;
}

//
// attention
//

// also runs before the memory is allocated: it must not look at the data pointers
bool ggml_cuda_pp_flash_attn_supported(const int device, const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    if ((pp_parts() & GGML_CUDA_PP_FATTN) == 0 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_TURING || mask == nullptr || rows == nullptr ||
            dst->src[4] != nullptr || ggml_flash_attn_ext_has_bias(dst) || ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }
    const auto cache = [&](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_NVFP4) && t->type == dst->src[1]->type && t->ne[0] == PP_FA_D && t->ne[2]*PP_FA_HEADS == q->ne[2] && t->ne[3] == 1 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0;
    };
    return cache(dst->src[1]) && cache(dst->src[2]) && pp_is_f32(q) && q->ne[0] == PP_FA_D && q->ne[1] == PP_FA_GROUP && q->nb[3] == PP_FA_GROUP*q->nb[1] &&
        pp_is_f32(dst) && ggml_is_contiguous(dst) && mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) && mask->ne[1] == PP_FA_GROUP && mask->ne[2] == 1 && mask->ne[3] == q->ne[3] &&
        rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows) && rows->ne[0] % PP_FA_CELLS == 0 && rows->ne[1] == q->ne[3];
}

void ggml_cuda_pp_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    GGML_ASSERT((uintptr_t) k->data % 4 == 0 && (uintptr_t) v->data % 4 == 0 && (uintptr_t) q->data % 8 == 0 && (uintptr_t) rows->data % 16 == 0);

    pp_fattn_args a = {};
    a.q        = (const uint8_t *) q->data;
    a.k        = (const uint8_t *) k->data;
    a.v        = (const uint8_t *) v->data;
    a.mask     = (const uint8_t *) mask->data;
    a.rows     = (const uint8_t *) rows->data;
    a.dst      = (uint8_t *) dst->data;
    a.qs1      = q->nb[1];
    a.qs2      = q->nb[2];
    a.ks1      = k->nb[1];
    a.ks2      = k->nb[2];
    a.vs1      = v->nb[1];
    a.vs2      = v->nb[2];
    a.ms1      = mask->nb[1];
    a.rs1      = rows->nb[1];
    a.ds1      = dst->nb[1];
    a.ds2      = dst->nb[2];
    a.scale    = ggml_get_op_params_f32(dst, 0);
    a.n_tokens = q->ne[1]*q->ne[3];

    ggml_cuda_pool_alloc<int> n_rows(ctx.pool(), q->ne[3]);
    if (k->type == GGML_TYPE_NVFP4) {
        CUDA_SET_SHARED_MEMORY_LIMIT(pp_fattn_kernel<true>, PP_FA_SHARED);
        pp_fattn_launch<true>(a, n_rows.get(), rows->ne[0], k->ne[2], ctx.stream());
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT(pp_fattn_kernel<false>, PP_FA_SHARED);
        pp_fattn_launch<false>(a, n_rows.get(), rows->ne[0], k->ne[2], ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_FATTN);
}

//
// experts
//

constexpr int PP_MOE_NCG  = 8; // groups of 8 columns per warp
constexpr int PP_MOE_TILE = PP_MOE_NCG*8;

// the shared memory of the sort (two counters per expert, less than 48 KB in total) and its 16 bit sums
constexpr int64_t PP_MOE_MAX_EXPERTS = 5000;
constexpr int64_t PP_MOE_MAX_SLOTS   = 256*1024;

// TIGWELD_PP_POOL=1: also with the experts of a cache, which has more positions than that
static bool pp_moe_pool() {
    static const bool res = [] {
        const char * env = getenv("TIGWELD_PP_POOL");
        return env != nullptr && atoi(env) != 0;
    }();
    return res;
}

static bool pp_moe_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int64_t n_used = ids->ne[0];
    return (w->type == GGML_TYPE_Q2_0 || w->type == GGML_TYPE_Q2_K || w->type == GGML_TYPE_Q3_K) && w->ne[0] % 512 == 0 && w->ne[1] % 128 == 0 && w->ne[3] == 1 &&
        w->nb[1] == ggml_row_size(w->type, w->ne[0]) && w->nb[1] % 4 == 0 && w->nb[2] % 4 == 0 && (uintptr_t) w->data % 4 == 0 &&
        (w->ne[2] <= PP_MOE_MAX_EXPERTS || (pp_moe_pool() && w->ne[2] < INT32_MAX/2)) && ggml_nelements(ids) <= PP_MOE_MAX_SLOTS &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->ne[1] == x->ne[2] && (n_used == 1 || n_used == 2 || n_used == 4 || n_used == 8) &&
        pp_is_f32(x) && x->ne[3] == 1 && (x->ne[1] == 1 || (x->ne[1] == n_used && x->nb[2] == x->ne[1]*x->nb[1])) && ggml_cuda_is_aligned(x, 16) &&
        pp_is_f32(dst) && ggml_is_contiguous(dst) && dst->ne[1] == n_used && ggml_get_src_scale(dst, 0) == nullptr;
}

// the slots (token, k) sorted by expert
struct pp_moe_order {
    ggml_cuda_pool_alloc<int32_t>     cols;
    ggml_cuda_pool_alloc<int32_t>     places;
    ggml_cuda_pool_alloc<pp_moe_tile> tiles;
    ggml_cuda_pool_alloc<int>         counts;
    int64_t n_slots    = 0;
    int64_t n_distinct = 0;
    int     n_tiles    = 0;

    pp_moe_order(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, const int64_t n_experts) : n_slots(ggml_nelements(ids)), n_distinct(std::min(n_experts, n_slots)) {
        // the experts of a cache are more than those of a layer, a slot map tells how many a layer has
        const ggml_tensor * get = ids->view_src ? ids->view_src : ids;
        if (get->op == GGML_OP_GET_ROWS && get->src[0]->ne[0] == 1) {
            n_distinct = std::min(n_distinct, ggml_nelements(get->src[0]));
        }
        n_tiles = pp_moe_n_tiles(n_slots, n_distinct, PP_MOE_TILE);
        cols  .alloc(ctx.pool(), pp_moe_n_places(n_slots, n_distinct));
        places.alloc(ctx.pool(), n_slots);
        tiles .alloc(ctx.pool(), n_tiles);
        if (n_experts > PP_MOE_MAX_EXPERTS) {
            counts.alloc(ctx.pool(), 2*(n_experts + 1));
        }
        pp_moe_sort_launch((const int32_t *) ids->data, ids->nb[1]/sizeof(int32_t), cols.get(), places.get(), tiles.get(), ids->ne[0], n_slots, n_experts, PP_MOE_TILE, n_tiles, ctx.stream(), counts.ptr);
    }
};

// the quantized activations. x: [K, 1 or n_used, n_tokens], up: when it is not null the activations are silu(x)*up
struct pp_moe_acts {
    ggml_cuda_pool_alloc<uint8_t> y;
    ggml_cuda_pool_alloc<float>   s;
    int dup = 0;

    pp_moe_acts(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * up, pp_moe_order & order, const bool swap) {
        const int64_t nk     = x->ne[0];
        const int64_t n_cols = x->ne[1]*x->ne[2];
        while ((n_cols << dup) < order.n_slots) {
            ++dup;
        }
        y.alloc(ctx.pool(), pp_moe_y_size(nk, n_cols));
        s.alloc(ctx.pool(), pp_moe_s_size(nk, order.n_slots, order.n_distinct));
        pp_moe_quantize_launch((const float *) x->data, up ? (const float *) up->data : nullptr, (x->ne[1] == 1 ? x->nb[2] : x->nb[1])/sizeof(float), order.places.get(),
            y.get(), s.get(), nk, n_cols, dup, swap, ctx.stream());
    }
};

// the order of the bytes in the activations
static bool pp_moe_swap(const ggml_tensor * w) {
    return w->type == GGML_TYPE_Q2_K && pp_dec_q2_k<4>::SWAP;
}

template <typename dec_t, int nw, int nb>
static void pp_moe_launch_t(const pp_moe_args & a, const int n_tiles, cudaStream_t stream) {
    const dim3 grid(a.n_rows/(dec_t::NRG*8*nw), n_tiles);
    pp_moe_kernel<dec_t, PP_MOE_NCG, nw, nb, 1, 1><<<grid, dim3(32, nw), 0, stream>>>(a);
}

static void pp_moe_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, pp_moe_order & order, pp_moe_acts & acts, float * dst) {
    pp_moe_args a = {};
    a.x      = (const uint8_t *) w->data;
    a.y      = acts.y.get();
    a.s      = acts.s.get();
    a.cols   = order.cols.get();
    a.tiles  = order.tiles.get();
    a.dst    = dst;
    a.xs     = w->nb[2];
    a.rs     = w->nb[1];
    a.nk     = w->ne[0];
    a.n_rows = w->ne[1];
    a.dup    = acts.dup;
    switch (w->type) {
        case GGML_TYPE_Q2_0: pp_moe_launch_t<pp_dec_q2_0<4>, 4, 3>(a, order.n_tiles, ctx.stream()); break;
        case GGML_TYPE_Q2_K: pp_moe_launch_t<pp_dec_q2_k<4>, 4, 3>(a, order.n_tiles, ctx.stream()); break;
        case GGML_TYPE_Q3_K: pp_moe_launch_t<pp_dec_q3_k<4>, 4, 3>(a, order.n_tiles, ctx.stream()); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_pp_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_MOE, ids->ne[1]) || !pp_moe_supported(src0, src1, ids, dst)) {
        return false;
    }
    pp_moe_order order(ctx, ids, src0->ne[2]);
    pp_moe_acts  acts (ctx, src1, nullptr, order, pp_moe_swap(src0));
    pp_moe_mul(ctx, src0, order, acts, (float *) dst->data);
    g_pp_counts.add(GGML_CUDA_PP_MOE);
    return true;
}

//
// recurrent op and the conv in front of it
//

void ggml_cuda_pp_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    constexpr int L = 32;

    pp_conv_args a = {};
    a.state    = args.state;
    a.cols     = args.cols;
    a.x        = args.x;
    a.w        = (const float *) conv_w->data;
    a.dst      = (float *) silu_dst->data;
    a.sc       = args.state_sc;
    a.sj       = args.state_sj;
    a.sx       = args.x_st;
    a.sd       = silu_dst->nb[1]/sizeof(float);
    a.n_rows   = silu_dst->ne[0]/128;
    a.n_tokens = silu_dst->ne[1];

    GGML_ASSERT(conv_w->ne[0] == 4 && silu_dst->ne[0] % 128 == 0 && silu_dst->ne[2] == 1 && args.n_dst <= a.n_tokens);

    pp_conv_kernel<L><<<dim3((a.n_tokens + L - 1)/L, (a.n_rows + 7)/8), dim3(32, 8), 0, ctx.stream()>>>(a);
    pp_conv_store_kernel<<<(silu_dst->ne[0] + 255)/256, 256, 0, ctx.stream()>>>(
        args.x, args.store, args.x_st, args.store_sc, args.store_sj, silu_dst->ne[0], args.n_dst, a.n_tokens);
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_CONV);
}

bool ggml_cuda_pp_gated_delta_net_supported(const ggml_tensor * gdn) {
    const ggml_tensor * q = gdn->src[0];
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * s = gdn->src[5];
    return ggml_cuda_pp_enabled(GGML_CUDA_PP_GDN, v->ne[2]) && pp_is_f32(q) && pp_is_f32(v) && pp_is_f32(s) && v->ne[0] == 128 && v->ne[3] == 1 &&
        q->ne[0] == 128 && q->ne[3] == 1 && v->ne[1] % q->ne[1] == 0 && v->ne[1] <= 32*q->ne[1] && gdn->src[3]->ne[0] == 1 &&
        ggml_cuda_is_aligned(v, 16) && ggml_is_contiguous(s) && (uintptr_t) s->data % 16 == 0 &&
        ggml_get_op_params_i32(gdn, 0) <= 1 && (gdn->src[6] == nullptr || ggml_get_op_params_i32(gdn, 2) == 0);
}

int ggml_cuda_pp_match_gdn_stores(const ggml_cgraph * cgraph, const int gdn_idx, const int skip, ggml_cuda_pp_gdn_store * st, int64_t & n_st) {
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    n_st = 0;
    int n = 0;
    int j = gdn_idx + skip + 1;
    for (; n < 4 && j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != GGML_OP_CPY || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return skip;
        }
        // the first tokens of the input n + 1
        const ggml_tensor * in = gdn->src[1 + n];
        const ggml_tensor * s  = t->src[0];
        const ggml_tensor * d  = t->src[1];
        if (s->op != GGML_OP_VIEW || s->data != in->data || s->ne[0] != in->ne[0] || s->ne[1] != in->ne[1] || s->ne[2] > in->ne[2] || s->ne[3] != 1 ||
                !ggml_are_same_stride(s, in) || !pp_is_f32(d) || !ggml_are_same_shape(s, d) || (n > 0 && s->ne[2] != n_st) ||
                (n < 2 && !ggml_cuda_is_aligned(d, 16))) {
            return skip;
        }
        n_st = s->ne[2];
        st[n].data = (float *) d->data;
        st[n].nb1  = d->nb[1]/sizeof(float);
        st[n].nb2  = d->nb[2]/sizeof(float);
        ++n;
    }
    if (n < 4) {
        n_st = 0;
        return skip;
    }
    return j - 1 - gdn_idx;
}

void ggml_cuda_pp_gated_delta_net(ggml_backend_cuda_context & ctx, const ggml_tensor * gdn, float * state_out,
        const ggml_cuda_gated_delta_net_prologue & pro, const ggml_cuda_pp_gdn_store * st, const int64_t n_st) {
    const ggml_tensor * q = gdn->src[0];
    const ggml_tensor * v = gdn->src[2];

    const int64_t n_heads  = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const bool    pend     = gdn->src[6] != nullptr;
    const int64_t n_pend   = pend ? ggml_get_op_params_i32(gdn, 1) : 0;

    ggml_cuda_pool_alloc<float4> pre(ctx.pool(), (n_pend + n_tokens)*n_heads);

    pp_gdn_pre_args p = {};
    p.q         = pro.q;
    p.k         = pro.k;
    p.alpha     = pro.alpha;
    p.beta      = pro.beta;
    p.dt        = pro.dt;
    p.a         = pro.a;
    p.pre       = pre.get();
    p.sq1       = pro.sq1;
    p.sq2       = pro.sq2;
    p.sb1       = pro.sb1;
    p.sb2       = pro.sb2;
    p.eps       = pro.eps;
    p.qk_scale  = pro.qk_scale;
    p.out_scale = 1.0f/sqrtf(128.0f);
    p.n_heads   = n_heads;
    p.n_kheads  = q->ne[1];
    p.n_pend    = n_pend;
    p.n_st      = n_st;
    p.v         = (const float *) v->data;
    p.sv1       = v->nb[1]/sizeof(float);
    p.sv2       = v->nb[2]/sizeof(float);
    for (int i = 0; i < 4 && n_st > 0; ++i) {
        p.st[i]  = st[i].data;
        p.st1[i] = st[i].nb1;
        p.st2[i] = st[i].nb2;
    }

    pp_gdn_args a = {};
    a.q        = pro.q;
    a.k        = pro.k;
    a.v        = p.v;
    a.pre      = p.pre;
    a.s_in     = (const float *) gdn->src[5]->data;
    a.s_out    = state_out;
    a.dst      = (float *) gdn->data;
    a.sq1      = pro.sq1;
    a.sq2      = pro.sq2;
    a.sv1      = p.sv1;
    a.sv2      = p.sv2;
    a.n_heads  = n_heads;
    a.n_kheads = p.n_kheads;
    a.n_tokens = n_tokens;
    a.n_pend   = n_pend;

    if (pend) {
        const ggml_tensor * pk  = gdn->src[6];
        const ggml_tensor * pv  = gdn->src[7];
        const ggml_tensor * pgb = gdn->src[8];
        a.n_rep = p.n_rep = (const int32_t *) gdn->src[9]->data;
        a.pk    = (const float *) pk->data;
        a.pv    = (const float *) pv->data;
        a.spk1  = pk->nb[1]/sizeof(float);
        a.spk2  = pk->nb[2]/sizeof(float);
        a.spv1  = pv->nb[1]/sizeof(float);
        a.spv2  = pv->nb[2]/sizeof(float);
        p.pgb   = (const float *) pgb->data;
        p.spg1  = pgb->nb[1]/sizeof(float);
        p.spg2  = pgb->nb[2]/sizeof(float);
    }

    pp_gdn_pre_kernel<<<n_pend + n_tokens, dim3(32, p.n_kheads), 0, ctx.stream()>>>(p);
    if (pend) {
        pp_gdn_kernel<1, true ><<<n_heads, dim3(32, 4), 0, ctx.stream()>>>(a);
    } else {
        pp_gdn_kernel<1, false><<<n_heads, dim3(32, 4), 0, ctx.stream()>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_GDN);
}

//
// chains
//

struct pp_chain {
    static constexpr int MAX_OPS   = 10;
    static constexpr int MAX_NODES = 24;

    int           n_ops = 0;
    ggml_tensor * op[MAX_OPS];    // the nodes that compute
    int           at[MAX_OPS];    // their place in the graph
    int           n     = 0;
    int           idxs[MAX_NODES]; // with the views of these nodes
    ggml_op       ops [MAX_NODES];
};

// the ops in this order, with nothing but views between them
static bool pp_chain_find(const ggml_cgraph * cgraph, const int i, std::initializer_list<ggml_op> ops, pp_chain & c) {
    for (int j = i; j < cgraph->n_nodes && c.n < pp_chain::MAX_NODES; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            if (std::find(c.op, c.op + c.n_ops, t->view_src) == c.op + c.n_ops) {
                continue; // a view of another tensor
            }
        } else {
            if (t->op != ops.begin()[c.n_ops]) {
                return false;
            }
            c.op[c.n_ops]   = t;
            c.at[c.n_ops++] = j;
        }
        c.idxs[c.n]  = j;
        c.ops[c.n++] = t->op;
        if (c.n_ops == (int) ops.size()) {
            return true;
        }
    }
    return false;
}

// a view of an output can be read behind the chain. It is no part of the group then, all rows of an output are written
static void pp_chain_drop_views(const ggml_cgraph * cgraph, pp_chain & c, const ggml_tensor * out, const ggml_tensor * keep) {
    for (int j = 0; j < c.n; ++j) {
        const ggml_tensor * t = cgraph->nodes[c.idxs[j]];
        if (t->view_src == out && t != keep) {
            std::copy(c.idxs + j + 1, c.idxs + c.n, c.idxs + j);
            std::copy(c.ops  + j + 1, c.ops  + c.n, c.ops  + j);
            --c.n;
            --j;
        }
    }
}

static bool pp_is_unary(const ggml_tensor * t, const ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static bool pp_is_scale(const ggml_tensor * t, const ggml_tensor * src) {
    return t->src[0] == src && ggml_get_op_params_f32(t, 1) == 0.0f;
}

// the values of t, directly or through a reshape
static bool pp_reads(const ggml_tensor * src, const ggml_tensor * t) {
    return src == t || (src->view_src == t && src->view_offs == 0 && ggml_nelements(src) == ggml_nelements(t) && ggml_is_contiguous(src));
}

// the hyper-connection module of qwen4exp, with the combine step in front of it when there is one:
// SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL -> MUL_MAT(down, inject) -> SCALE -> SILU -> MUL_MAT(up) -> DSV4_HC_PRE
static int pp_try_fuse_hc(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const bool combine = cgraph->nodes[i]->op == GGML_OP_UNARY;

    pp_chain c;
    if (combine ? !pp_chain_find(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE,
                                              GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE }, c)
                : !pp_chain_find(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE }, c)) {
        return 0;
    }

    const int           o     = combine ? 3 : 0;
    const ggml_tensor * norm  = c.op[o + 0];
    const ggml_tensor * mul   = c.op[o + 1];
    const ggml_tensor * down  = c.op[o + 2];
    ggml_tensor *       lo    = c.op[o + 3];
    const ggml_tensor * silu  = c.op[o + 4];
    const ggml_tensor * up    = c.op[o + 5];
    ggml_tensor *       mixed = c.op[o + 6];

    const ggml_tensor * r     = norm->src[0];
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * wd    = down->src[0];
    const ggml_tensor * wu    = up->src[0];
    const ggml_tensor * view  = silu->src[0];

    constexpr int64_t n_lo = 256;
    const int64_t     T    = r->ne[2];

    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_HC, T)) {
        return 0;
    }
    // the links
    if ((mul->src[0] != norm && mul->src[1] != norm) || !pp_reads(down->src[1], mul) || !pp_is_scale(lo, down) || !pp_is_unary(silu, GGML_UNARY_OP_SILU) ||
            view->op != GGML_OP_VIEW || view->view_src != lo || view->view_offs != 0 || !pp_reads(up->src[1], silu) ||
            !pp_reads(mixed->src[0], mul) || !pp_reads(mixed->src[1], up) || ggml_get_op_params_i32(mixed, 1) == 0) {
        return 0;
    }
    // the shapes
    for (const ggml_tensor * t : { r, gamma, (const ggml_tensor *) lo, view, (const ggml_tensor *) mixed }) {
        if (!pp_is_f32(t) || !ggml_cuda_is_aligned(t, 16)) {
            return 0;
        }
    }
    if (r->ne[0] != PP_HC_N || r->ne[1] != PP_HC || r->ne[3] != 1 || !ggml_is_contiguous(r) || !ggml_is_contiguous(gamma) ||
            gamma->ne[0] != PP_HC_N || ggml_nelements(gamma) != PP_HC*PP_HC_N || !pp_is_q8_matrix(wd) || wd->ne[0] != PP_HC*PP_HC_N || wd->ne[1] != n_lo + PP_HC ||
            !pp_is_q8_matrix(wu) || wu->ne[0] != n_lo || wu->ne[1] != PP_HC*PP_HC_N || lo->ne[0] != n_lo + PP_HC || lo->ne[1] != T || !ggml_is_matrix(lo) ||
            view->ne[0] != n_lo || view->ne[1] != T || view->nb[1] != lo->nb[1] || mixed->ne[0] != PP_HC_N || mixed->ne[1] != T || !ggml_is_matrix(mixed)) {
        return 0;
    }

    const ggml_tensor * b    = nullptr;
    const ggml_tensor * res  = nullptr;
    const ggml_tensor * w    = nullptr;
    ggml_tensor *       post = nullptr;
    if (combine) {
        w    = c.op[0]->src[0];
        post = c.op[2];
        b    = post->src[0];
        res  = post->src[1];
        if (r != post || !pp_is_unary(c.op[0], GGML_UNARY_OP_SIGMOID) || !pp_is_scale(c.op[1], c.op[0]) || ggml_get_op_params_f32(c.op[1], 0) != 2.0f ||
                post->src[2] != c.op[1] || post->src[3] != nullptr) {
            return 0;
        }
        for (const ggml_tensor * t : { b, res }) {
            if (!pp_is_f32(t) || !ggml_cuda_is_aligned(t, 16)) {
                return 0;
            }
        }
        if (!pp_is_f32(w) || w->ne[0] != PP_HC || w->ne[1] != T || !ggml_is_matrix(w) || b->ne[0] != PP_HC_N || b->ne[1] != T || !ggml_is_matrix(b) ||
                !ggml_are_same_shape(res, post) || !ggml_is_contiguous(res)) {
            return 0;
        }
        // a value of the old residual is read right before the new one is written, so both can be the same tensor
        if (ggml_cuda_tensors_overlap(post, b) || (res->data != post->data && ggml_cuda_tensors_overlap(post, res))) {
            return 0;
        }
    }
    // the residual is read again at the end, after the low rank rows are written
    if (ggml_cuda_tensors_overlap(lo, r) || ggml_cuda_tensors_overlap(mixed, r) || ggml_cuda_tensors_overlap(mixed, lo)) {
        return 0;
    }

    int outs[3] = { c.at[o + 3], c.at[o + 6], combine ? c.at[2] : -1 };
    // the view of the inject rows is read by the next module
    pp_chain_drop_views(cgraph, c, lo, view);
    if (!ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, c.ops, outs, combine ? 3 : 2)) {
        return 0;
    }

    cudaStream_t  stream = ctx.stream();
    const int64_t ys     = pp_y_stride(T);
    const size_t  n_y    = pp_y_size(PP_HC*PP_HC_N, T);

    ggml_cuda_pool_alloc<uint8_t> y  (ctx.pool(), n_y + pp_y_size(n_lo, T));
    ggml_cuda_pool_alloc<float>   tmp(ctx.pool(), (PP_HC + PP_HC*PP_HC + PP_HC)*T);

    pp_hc_in_args in = {};
    in.r        = (const float *) r->data;
    in.gamma    = (const float *) gamma->data;
    in.xi       = (const uint8_t *) wd->data + n_lo*wd->nb[1];
    in.y        = y.get();
    in.nf       = tmp.get();
    in.part     = tmp.get() + PP_HC*T;
    in.sr       = PP_HC*PP_HC_N;
    in.rsi      = wd->nb[1];
    in.ys       = ys;
    in.eps      = ggml_get_op_params_f32(norm, 0);
    in.n_tokens = T;

    const dim3 grid_in((T + 7)/8, PP_HC);
    if (combine) {
        in.r  = (const float *) res->data;
        in.b  = (const float *) b->data;
        in.w  = (const float *) w->data;
        in.rn = (float *) post->data;
        in.sb = b->nb[1]/sizeof(float);
        in.sw = w->nb[1]/sizeof(float);
        if (ggml_cuda_tensors_overlap(post, w)) {
            // the graph frees these rows before it allocates the new residual
            float * wc = tmp.get() + (PP_HC + PP_HC*PP_HC)*T;
            CUDA_CHECK(cudaMemcpy2DAsync(wc, PP_HC*sizeof(float), w->data, w->nb[1], PP_HC*sizeof(float), T, cudaMemcpyDeviceToDevice, stream));
            in.w  = wc;
            in.sw = PP_HC;
        }
        pp_hc_in_kernel<true ><<<grid_in, dim3(32, 8), 0, stream>>>(in);
    } else {
        pp_hc_in_kernel<false><<<grid_in, dim3(32, 8), 0, stream>>>(in);
    }

    pp_mm_dims d;
    d.k    = PP_HC*PP_HC_N;
    d.rows = n_lo;
    d.cols = T;
    d.rs   = wd->nb[1];
    d.ds   = lo->nb[1]/sizeof(float);
    pp_mm_launch(ctx, (const uint8_t *) wd->data, y.get(), (float *) lo->data, d);

    uint8_t * y_lo = y.get() + n_y;
    pp_hc_lo_kernel<<<(T + 7)/8, dim3(32, 16), 0, stream>>>((float *) lo->data, in.part, y_lo, d.ds, ys, ggml_get_op_params_f32(lo, 0), T);

    pp_hc_out_args out = {};
    out.x        = (const uint8_t *) wu->data;
    out.y        = y_lo;
    out.rn       = (const float *) r->data;
    out.gamma    = in.gamma;
    out.nf       = in.nf;
    out.dst      = (float *) mixed->data;
    out.rs       = wu->nb[1];
    out.ys       = ys;
    out.sr       = PP_HC*PP_HC_N;
    out.sd       = mixed->nb[1]/sizeof(float);
    out.scale    = ggml_get_op_params_f32(mixed, 0);
    out.n_tokens = T;
    pp_hc_out_kernel<4, 2, 4><<<dim3((T + 127)/128, PP_HC_N/32), dim3(32, 8), 0, stream>>>(out);
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_HC);

    return c.at[c.n_ops - 1] - i;
}

// the gated norm behind the recurrent op and its matmul: RMS_NORM -> MUL(gamma), SIGMOID(z) -> MUL -> MUL_MAT
static int pp_try_fuse_gated_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    pp_chain c;
    if (!pp_chain_find(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT }, c)) {
        return 0;
    }
    const ggml_tensor * norm  = c.op[0];
    const ggml_tensor * mul   = c.op[1];
    const ggml_tensor * sigm  = c.op[2];
    const ggml_tensor * gated = c.op[3];
    ggml_tensor *       dst   = c.op[4];

    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * z     = sigm->src[0];
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * wo    = dst->src[0];
    const int64_t       T     = x->ne[2];

    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_NORM, T) || (mul->src[0] != norm && mul->src[1] != norm) || !pp_is_unary(sigm, GGML_UNARY_OP_SIGMOID) ||
            !((gated->src[0] == mul && gated->src[1] == sigm) || (gated->src[0] == sigm && gated->src[1] == mul)) || !pp_reads(dst->src[1], gated)) {
        return 0;
    }
    for (const ggml_tensor * t : { x, z, gamma }) {
        if (!pp_is_f32(t) || !ggml_cuda_is_aligned(t, 16)) {
            return 0;
        }
    }
    if (x->ne[0] != 128 || x->ne[3] != 1 || !ggml_are_same_shape(x, z) || x->nb[1] != 128*sizeof(float) || z->nb[1] != 128*sizeof(float) || ggml_nelements(gamma) != 128 ||
            !pp_is_q8_matrix(wo) || wo->ne[0] != 128*x->ne[1] || wo->ne[1] % 128 != 0 || !pp_is_f32(dst) || !ggml_is_matrix(dst) || dst->ne[1] != T) {
        return 0;
    }
    const int out = c.at[4];
    if (!ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, c.ops, &out, 1)) {
        return 0;
    }

    pp_mm_dims d;
    d.k    = wo->ne[0];
    d.rows = wo->ne[1];
    d.cols = T;
    d.rs   = wo->nb[1];
    d.ds   = dst->nb[1]/sizeof(float);

    ggml_cuda_pool_alloc<uint8_t> y(ctx.pool(), pp_y_size(d.k, T));

    pp_gated_norm_args a = {};
    a.o        = (const float *) x->data;
    a.z        = (const float *) z->data;
    a.gamma    = (const float *) gamma->data;
    a.y        = y.get();
    a.so       = x->nb[2]/sizeof(float);
    a.sz       = z->nb[2]/sizeof(float);
    a.ys       = pp_y_stride(T);
    a.eps      = ggml_get_op_params_f32(norm, 0);
    a.n_heads  = x->ne[1];
    a.n_tokens = T;
    pp_gated_norm_kernel<<<dim3((T + 7)/8, a.n_heads), dim3(32, 8), 0, ctx.stream()>>>(a);

    pp_mm_launch(ctx, (const uint8_t *) wo->data, y.get(), (float *) dst->data, d);
    g_pp_counts.add(GGML_CUDA_PP_NORM);
    return out - i;
}

// a matmul of the image encoder with its bias and activation: MUL_MAT -> ADD -> GELU
static int pp_try_fuse_image_mm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    for (const bool gelu : { true, false }) {
        pp_chain c;
        if (!(gelu ? pp_chain_find(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY }, c) : pp_chain_find(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD }, c))) {
            continue;
        }
        const ggml_tensor * mm   = c.op[0];
        const ggml_tensor * bias = c.op[1]->src[1];
        ggml_tensor *       dst  = c.op[c.n_ops - 1];
        const int           out  = c.at[c.n_ops - 1];
        if (c.op[1]->src[0] != mm || !pp_is_f32(bias) || ggml_nelements(bias) != mm->ne[0] || bias->ne[0] != mm->ne[0] || !ggml_are_same_shape(mm, dst) ||
                (gelu && (!pp_is_unary(dst, GGML_UNARY_OP_GELU) || dst->src[0] != c.op[1])) || !ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, c.ops, &out, 1)) {
            continue;
        }
        if (pp_mul_mat_image(ctx, mm, bias, gelu, dst)) {
            return out - i;
        }
    }
    return 0;
}

// the selection of the sparse attention (qwen4exp QSA) with one row list per 8 tokens:
// GET_ROWS(pooled keys) -> FILL(head weights) -> LIGHTNING_INDEXER -> TOP_K -> the row lists and their mask
static int pp_try_fuse_qsa(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    pp_chain c;
    if (!pp_chain_find(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_CUSTOM, GGML_OP_CUSTOM }, c)) {
        return 0;
    }
    const ggml_tensor * gather  = c.op[0];
    const ggml_tensor * weights = c.op[1];
    const ggml_tensor * score   = c.op[2];
    const ggml_tensor * top_k   = c.op[3];
    ggml_tensor *       rows    = c.op[4]->type == GGML_TYPE_I32 ? c.op[4] : c.op[5]; // the mask can come before the list
    ggml_tensor *       mask    = c.op[4]->type == GGML_TYPE_I32 ? c.op[5] : c.op[4];

    const ggml_tensor * keys    = gather->src[0];
    const ggml_tensor * cells   = gather->src[1];
    const ggml_tensor * q       = score->src[0];
    const ggml_tensor * visible = score->src[3];
    const ggml_tensor * members = rows->src[2];
    const ggml_tensor * extra   = rows->src[3];

    const int64_t n_pool   = score->ne[0];
    const int64_t T        = score->ne[1];
    const int64_t n_groups = (T + PP_QSA_GROUP - 1)/PP_QSA_GROUP;
    const int64_t n_top    = top_k->ne[0];
    const int64_t n_res    = rows->ne[0];
    const int32_t n_kv     = ggml_get_op_params_i32(rows, GGML_INTERNAL_OP_PARAMS + 0);
    const float   weight   = ggml_get_op_params_f32(weights, 0);
    const bool    range    = visible->type == GGML_TYPE_I32; // the first visible key and the number of visible keys

    // the links
    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_QSA, T) || !pp_reads(score->src[1], gather) || score->src[2] != weights || top_k->src[0] != score) {
        return 0;
    }
    for (const ggml_tensor * t : { rows, mask }) {
        const char * id = ggml_internal_op_id(t);
        if (id == nullptr || strcmp(id, "ggml_internal_top_k_rows") != 0 || t->src[0] != top_k || t->src[1] != score || t->src[2] != members || t->src[3] != extra ||
                members == nullptr || extra == nullptr || ggml_get_op_params_i32(t, GGML_INTERNAL_OP_PARAMS + 0) != n_kv ||
                ggml_get_op_params_i32(t, GGML_INTERNAL_OP_PARAMS + 1) != PP_QSA_GROUP) {
            return 0;
        }
    }
    // the shapes
    if (!ggml_is_matrix(score) || !pp_is_f32(score) || !ggml_cuda_is_aligned(score, 16) || n_pool % 4 != 0 || n_pool > INT_MAX/8 || n_top > n_pool || !(weight >= 0.0f) ||
            keys->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(keys) || keys->ne[0] != 128 || keys->nb[1] % 2 != 0 || (uintptr_t) keys->data % 2 != 0 ||
            cells->type != GGML_TYPE_I32 || !ggml_is_vector(cells) || !ggml_is_contiguous(cells) || cells->ne[0] != n_pool ||
            !pp_is_f32(q) || !ggml_cuda_is_aligned(q, 8) || q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] != T || q->ne[3] != 1 ||
            (visible->type != GGML_TYPE_F16 && !range) || visible->nb[0] != ggml_type_size(visible->type) || visible->ne[0] != (range ? 2 : n_pool) || visible->ne[1] != T ||
            (range && !ggml_cuda_is_aligned(visible, sizeof(int2))) ||
            members->type != GGML_TYPE_I32 || members->ne[0] != 4 || members->ne[1] != n_pool || !ggml_is_contiguous(members) || (uintptr_t) members->data % 16 != 0 ||
            extra->type != GGML_TYPE_I32 || extra->nb[0] != sizeof(int32_t) || extra->ne[0] < 1 || extra->ne[1] != T || !ggml_is_matrix(extra) ||
            rows->type != GGML_TYPE_I32 || rows->nb[0] != sizeof(int32_t) || rows->ne[1] != n_groups || !ggml_is_matrix(rows) || !ggml_cuda_is_aligned(rows, 16) ||
            mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) || mask->ne[0] != n_res || mask->ne[1] != n_groups*PP_QSA_GROUP || !ggml_is_matrix(mask) || !ggml_cuda_is_aligned(mask, 16) ||
            n_res < std::min(n_pool, PP_QSA_GROUP*n_top)*4 + PP_QSA_GROUP*extra->ne[0]) {
        return 0;
    }
    for (const ggml_tensor * t : { score, members, extra }) {
        if (ggml_cuda_tensors_overlap(rows, t) || ggml_cuda_tensors_overlap(mask, t) || (t != score && ggml_cuda_tensors_overlap(score, t))) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(score, q) || ggml_cuda_tensors_overlap(score, visible)) {
        return 0;
    }
    const int outs[2] = { c.at[4], c.at[5] };
    pp_chain_drop_views(cgraph, c, rows, nullptr);
    pp_chain_drop_views(cgraph, c, mask, nullptr);
    if (!ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, c.ops, outs, 2)) {
        return 0;
    }

    {
        ggml_cuda_pool_alloc<uint8_t> kf(ctx.pool(), pp_qsa_keys_size(n_pool));
        pp_qsa_score_launch((const char *) q->data, (const char *) keys->data, (const int32_t *) cells->data, (const char *) visible->data, range, (char *) score->data, kf.get(), weight,
            n_pool, T, q->nb[1], q->nb[2], keys->nb[1], visible->nb[1], score->nb[1], ctx.stream());
    }
    {
        ggml_cuda_pool_alloc<uint32_t> marks(ctx.pool(), pp_qsa_marks_size(n_pool, T)/sizeof(uint32_t));
        pp_qsa_select_launch((const char *) score->data, (const int4 *) members->data, (const char *) extra->data, (char *) rows->data, (char *) mask->data, marks.get(),
            n_pool, T, n_top, extra->ne[0], n_res, n_kv, score->nb[1], extra->nb[1], rows->nb[1], mask->nb[1], ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_QSA);

    return c.at[5] - i;
}

size_t ggml_cuda_pp_qsa_rows_work(const int n_slice) {
    return pp_qsa_rows_work(n_slice);
}

void ggml_cuda_pp_qsa_rows(ggml_backend_cuda_context & ctx, const char * q, const char * keys, const int32_t * cells, char * rows, char * mask, char * work, const size_t n_work,
        const float weight, const int n_max, const int n_tokens, const int n_top, const int n_res, const int64_t nbq1, const int64_t nbq2) {
    const int n_all   = GGML_PAD(n_tokens, PP_QSA_GROUP);
    int       n_slice = n_all;
    while (n_slice > PP_QSA_GROUP && n_max*pp_qsa_rows_work(n_slice) > n_work) {
        n_slice -= PP_QSA_GROUP;
    }
    GGML_ASSERT(n_max*pp_qsa_rows_work(n_slice) <= n_work);

    pp_qsa_rows_launch(q, keys, cells, rows, mask, (uint8_t *) work, weight, n_max, n_tokens, n_slice, n_top, n_res, nbq1, nbq2, ggml_row_size(GGML_TYPE_Q8_0, 128), n_res*sizeof(int32_t), n_res*sizeof(uint16_t), ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    g_pp_counts.add(GGML_CUDA_PP_QSA);
}

// all matmuls of a MoE FFN: MUL_MAT_ID(up), MUL_MAT_ID(gate) -> GLU -> MUL_MAT_ID(down). They share the order of the columns, the GLU goes directly to int8
static int pp_try_fuse_moe(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    pp_chain c;
    if (!ggml_cuda_pp_enabled(GGML_CUDA_PP_MOE, cgraph->nodes[i]->ne[2]) ||
            !pp_chain_find(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, c)) {
        return 0;
    }
    const ggml_tensor * glu  = c.op[2];
    ggml_tensor *       down = c.op[3];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    if (!((gate == c.op[0] && up == c.op[1]) || (gate == c.op[1] && up == c.op[0])) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            !pp_reads(down->src[1], glu)) {
        return 0;
    }
    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    if (up->src[1] != x || up->src[2] != ids || down->src[2] != ids || !pp_moe_supported(gate->src[0], x, ids, gate) || !pp_moe_supported(up->src[0], x, ids, up) ||
            !pp_moe_supported(down->src[0], down->src[1], ids, down) || down->src[1]->ne[1] != ids->ne[0] || !ggml_is_contiguous(down->src[1]) ||
            gate->src[0]->ne[2] != down->src[0]->ne[2] || up->src[0]->ne[2] != down->src[0]->ne[2] || !ggml_cuda_is_aligned(gate, 16) || !ggml_cuda_is_aligned(up, 16)) {
        return 0;
    }
    const int out = c.at[3];
    if (!ggml_can_fuse_subgraph_ext(cgraph, c.idxs, c.n, c.ops, &out, 1)) {
        return 0;
    }

    ctx.weight_wait(gate->src[0]);
    ctx.weight_wait(up->src[0]);
    pp_moe_order order(ctx, ids, down->src[0]->ne[2]);
    {
        pp_moe_acts acts(ctx, x, nullptr, order, pp_moe_swap(gate->src[0]));
        pp_moe_mul(ctx, gate->src[0], order, acts, (float *) gate->data);
        if (pp_moe_swap(gate->src[0]) == pp_moe_swap(up->src[0])) {
            pp_moe_mul(ctx, up->src[0], order, acts, (float *) up->data);
        }
    }
    if (pp_moe_swap(gate->src[0]) != pp_moe_swap(up->src[0])) {
        pp_moe_acts acts(ctx, x, nullptr, order, pp_moe_swap(up->src[0]));
        pp_moe_mul(ctx, up->src[0], order, acts, (float *) up->data);
    }
    ctx.weight_wait(down->src[0]);
    // the result can lie over the gate and up rows, they are read before it is written
    pp_moe_acts acts(ctx, gate, up, order, pp_moe_swap(down->src[0]));
    pp_moe_mul(ctx, down->src[0], order, acts, (float *) down->data);
    ++g_pp_counts.n[0];
    return out - i;
}

// matmuls in a row that read the same activations: they are quantized once
static int pp_try_fuse_mm_group(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * first = cgraph->nodes[i];
    pp_mm_dims d;
    if (!pp_mul_mat_dims(first->src[0], first->src[1], first, d) || ggml_cuda_pp_packed_supported(ctx, first)) {
        return 0;
    }
    std::vector<ggml_tensor *> group = { first };
    int last = i;
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != GGML_OP_MUL_MAT || t->src[1] != first->src[1] || t->src[0]->op != GGML_OP_NONE || !pp_mul_mat_dims(t->src[0], t->src[1], t, d) ||
                std::any_of(group.begin(), group.end(), [&](const ggml_tensor * o) { return ggml_cuda_tensors_overlap(o, t); })) {
            break;
        }
        group.push_back(t);
        last = j;
    }
    if (group.size() < 2) {
        return 0;
    }
    const ggml_tensor * x = first->src[1];
    ggml_cuda_pool_alloc<uint8_t> y(ctx.pool(), pp_y_size(x->ne[0], x->ne[1]));
    pp_quantize_launch((const float *) x->data, x->nb[1]/sizeof(float), y.get(), x->ne[0], x->ne[1], ctx.stream());
    for (ggml_tensor * t : group) {
        pp_mul_mat_dims(t->src[0], x, t, d);
        pp_mm_launch(ctx, (const uint8_t *) t->src[0]->data, y.get(), (float *) t->data, d);
        g_pp_counts.add(GGML_CUDA_PP_MM);
    }
    return last - i;
}

int ggml_cuda_try_fuse_pp(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_MUL_MAT && pp_image_enabled() && pp_is_image_weight(node->src[0])) {
        return pp_try_fuse_image_mm(*cuda_ctx, cgraph, i);
    }
    if (node->op == GGML_OP_MUL_MAT) {
        return pp_try_fuse_mm_group(*cuda_ctx, cgraph, i);
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        return pp_try_fuse_moe(*cuda_ctx, cgraph, i);
    }
    if (node->op == GGML_OP_GET_ROWS && node->ne[0] == 128) {
        return pp_try_fuse_qsa(*cuda_ctx, cgraph, i);
    }
    if (pp_is_unary(node, GGML_UNARY_OP_SIGMOID)) {
        return pp_try_fuse_hc(*cuda_ctx, cgraph, i);
    }
    if (node->op == GGML_OP_RMS_NORM) {
        if (const int n = pp_try_fuse_hc(*cuda_ctx, cgraph, i)) {
            return n;
        }
        return pp_try_fuse_gated_norm(*cuda_ctx, cgraph, i);
    }
    return 0;
}

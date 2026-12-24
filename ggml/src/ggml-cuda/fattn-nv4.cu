#include "common-context.cuh"
#include "fattn-gqa.cuh"
#include "fattn-nv4.cuh"

bool ggml_cuda_flash_attn_ext_nv4_supported(const int device, const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    if (ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_TURING || mask == nullptr || rows == nullptr || dst->src[4] != nullptr ||
            ggml_flash_attn_ext_has_bias(dst) || ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }
    const auto cache = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_NVFP4 && t->ne[0] == FA4_D && t->ne[2]*FA4_HEADS == q->ne[2] && t->ne[3] == 1 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[1] <= UINT32_MAX;
    };
    return cache(dst->src[1]) && cache(dst->src[2]) &&
        q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && q->ne[0] == FA4_D && q->ne[1] == 1 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) && mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == q->ne[3] &&
        rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows) && rows->ne[0] == mask->ne[0] && rows->ne[0] % FA4_CELLS == 0 && rows->ne[0] <= FA4_MAX_RES && rows->ne[1] == q->ne[3];
}

void ggml_cuda_flash_attn_ext_nv4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    GGML_ASSERT((uintptr_t) k->data % 16 == 0 && (uintptr_t) v->data % 16 == 0 && (uintptr_t) q->data % 16 == 0 && (uintptr_t) rows->data % 16 == 0);

    const int n_tokens = q->ne[3];
    const int n_pairs  = n_tokens*k->ne[2];
    const int n_parts  = fa4_n_parts(n_pairs, ggml_cuda_info().devices[ctx.device].nsm);

    ggml_cuda_pool_alloc<char> parts(ctx.pool(), fa4_parts_size(n_pairs, n_parts));
    ggml_cuda_pool_alloc<char> meta (ctx.pool(), fa4_meta_size (n_pairs, n_parts));

    fa4_args a  = {};
    a.q         = (const uint8_t *) q->data;
    a.k         = (const uint8_t *) k->data;
    a.v         = (const uint8_t *) v->data;
    a.mask      = (const uint8_t *) mask->data;
    a.rows      = (const uint8_t *) rows->data;
    a.parts     = (float4 *) parts.get();
    a.meta      = (float2 *) meta.get();
    a.dst       = (float *) dst->data;
    a.qs1       = q->nb[2];
    a.qs2       = q->nb[3];
    a.ks1       = k->nb[1];
    a.ks2       = k->nb[2];
    a.vs1       = v->nb[1];
    a.vs2       = v->nb[2];
    a.ms1       = mask->nb[3];
    a.rs1       = rows->nb[1];
    a.scale     = ggml_get_op_params_f32(dst, 0);
    a.n_res     = rows->ne[0];
    a.n_head_kv = k->ne[2];
    fa4_launch(a, n_tokens, n_parts, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

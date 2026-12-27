#include "common-arch.cuh"
#include "common-context.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-lists.cuh"
#include "q8-halves.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, true, KV_indirection, use_swizzle, block_q8_0, half2> :
    flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection, block_q8_0, half2, 8, q8_0_to_halves<half, 8>, use_swizzle> {};

static constexpr int FATTN_LISTS_D = 256;

bool ggml_cuda_flash_attn_ext_lists_supported(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * lists = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // only this device has a build of the kernel that was checked
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || cp_async_available(cc) || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    const size_t align = K->type == GGML_TYPE_F16 ? 16 : 8;
    return Q->ne[0] == FATTN_LISTS_D && V->ne[0] == FATTN_LISTS_D && Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
        Q->ne[2] % (8*K->ne[2]) == 0 && Q->type == GGML_TYPE_F32 && Q->nb[0] == sizeof(float) && dst->type == GGML_TYPE_F32 &&
        K->type == V->type && (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_Q8_0) &&
        K->nb[0] == ggml_element_size(K) && K->nb[1] % align == 0 && K->nb[2] % align == 0 &&
        V->nb[0] == ggml_element_size(V) && V->nb[1] % align == 0 && V->nb[2] % align == 0 && ggml_is_contiguous(lists);
}

// The queries of a large batch read each K/V row many times: it is faster to convert all the rows once.
// TIGWELD_LISTS_F16_MIB=<n>: memory for the copies, more rows than fit are converted in the kernel of the attention
static size_t fattn_lists_max_copy() {
    static const size_t res = (getenv("TIGWELD_LISTS_F16_MIB") ? std::max(0, atoi(getenv("TIGWELD_LISTS_F16_MIB"))) : 160)*1024ull*1024ull;
    return res;
}

static size_t fattn_lists_copy_size(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && K->ne[2] == 1 && V->ne[2] == 1 ? 2*K->ne[1]*FATTN_LISTS_D*sizeof(half) : 0;
}

size_t ggml_cuda_flash_attn_ext_lists_get_alloc_size(const ggml_tensor * dst) {
    const size_t size = ggml_nbytes(dst);
    const size_t copy = std::min(fattn_lists_copy_size(dst), fattn_lists_max_copy());
    return copy > 0 ? GGML_PAD(size, 128) + copy : size;
}

static constexpr int FATTN_LISTS_COPY_ROWS = 64; // of a block

template <int D>
__global__ void fattn_lists_q8_0_to_halves(const char * GGML_CUDA_RESTRICT x, half * GGML_CUDA_RESTRICT y, const int64_t stride, const int64_t n_rows) {
    constexpr int ne = 8;
    const int64_t last = min(n_rows, (int64_t) (blockIdx.x + 1)*FATTN_LISTS_COPY_ROWS);
    const int     i0   = threadIdx.x*ne;
    for (int64_t row = (int64_t) blockIdx.x*FATTN_LISTS_COPY_ROWS + threadIdx.y; row < last; row += blockDim.y) {
        __align__(16) half tmp[ne];
        q8_0_to_halves<half, ne>(x + row*stride, tmp, i0);
        ggml_cuda_memcpy_1<sizeof(tmp)>(y + row*D + i0, tmp);
    }
}

// a block has a token and ncols of its heads
template <int ncols, ggml_type type_K, ggml_type type_V>
static void fattn_lists_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * K_data, const size_t nbk1, const void * V_data, const size_t nbv1) {
    constexpr int D = FATTN_LISTS_D;
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<type_K>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<type_V>());

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * lists = dst->src[3];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;

    // same as in ggml_cuda_flash_attn_ext_mma_f16_case_impl
    const int  nthreads  = ggml_cuda_fattn_mma_get_nthreads (D, D, ncols, cc);
    const int  nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, ncols, cc);
    const bool swz       = ggml_cuda_fattn_mma_get_swizzled (D, D, ncols, cc);
    const int  nwarps    = nthreads/WARP_SIZE;
    const int  stride_K  = ggml_cuda_fattn_mma_get_nbatch_K2(D, D, ncols, cc) + (swz ? 0 : 4);
    const int  stride_V  = ggml_cuda_fattn_mma_get_nbatch_V2(D, D, ncols, cc) + (swz ? 0 : 4);
    const size_t size_KV      = nbatch_fa*std::max(stride_K, stride_V)*sizeof(half2);
    const size_t size_Q       = ncols*(D/2 + 4)*sizeof(half2);
    const size_t size_mask    = (nbatch_fa/2 + 4)*sizeof(half2);
    const size_t size_combine = nwarps*std::min(ncols, get_cols_per_warp(cc))*(ggml_cuda_fattn_mma_get_nbatch_combine(D, D, ncols, cc) + 4)*sizeof(half2);
    const size_t size_shared  = std::max(size_combine, ggml_cuda_fattn_mma_get_Q_in_reg(D, D, ncols, cc) ? std::max(size_Q, size_KV + size_mask) : size_Q + size_KV + size_mask);

    const auto kernel = flash_attn_ext_f16<D, D, 1, ncols, false, false, false, true, type_K, type_V>;
    static bool limit_raised[GGML_CUDA_MAX_DEVICES] = { false };
    if (!limit_raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, size_shared));
        limit_raised[ctx.device] = true;
    }

    // the kernel wants a mask for the rows of a list: all are visible
    ggml_cuda_pool_alloc<half> visible(ctx.pool(), K->ne[1]);
    CUDA_CHECK(cudaMemsetAsync(visible.get(), 0, K->ne[1]*sizeof(half), ctx.stream()));

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int32_t  n_kv_max    = ggml_get_op_params_i32(dst, 4);
    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) Q->ne[2]));
    GGML_ASSERT(lists->ne[0] == (n_kv_max + 1)*Q->ne[1]);
    GGML_ASSERT((uintptr_t) K_data % 16 == 0 && (uintptr_t) V_data % 16 == 0);

    // the lists of a few tokens are split, so that all SMs have work
    const int64_t n_tiles = Q->ne[1]*(Q->ne[2]/ncols);
    const int     iter_k  = (n_kv_max + nbatch_fa - 1)/nbatch_fa;
    const int     nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    int n_split = 1; // blocks per tile
    if (2*n_tiles <= nsm) {
        const int most = (iter_k + (int) (nsm/n_tiles) - 1)/(int) (nsm/n_tiles); // steps of a block
        n_split = (iter_k + most - 1)/most;
    }
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (n_split > 1) {
        meta.alloc(n_tiles*n_split*ncols*(2 + D/2));
    }

    const dim3 grid(n_tiles*n_split, 1, 1);
    ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(grid, dim3(WARP_SIZE, nwarps, 1), size_shared, ctx.stream()),
        (const float2 *) Q->data, (const char *) K_data, (const char *) V_data, (const half *) visible.get(), (const float *) nullptr,
        (const int *) lists->data, (const int *) nullptr, (float *) dst->data, meta.get(),
        scale, 0.0f, 1.0f, 1.0f, n_head_log2, 0.0f,
        (int32_t) Q->ne[0], init_fastdiv_values(Q->ne[1]), (int32_t) Q->ne[2], (int32_t) 1,
        (int32_t) (Q->nb[1]/sizeof(float2)), (int32_t) (Q->nb[2]/sizeof(float2)), (int32_t) (Q->nb[3]/sizeof(float2)),
        (int32_t) K->ne[0], n_kv_max, (int32_t) K->ne[2], (int32_t) 1,
        (int32_t) (nbk1/sizeof(T_K)), (int32_t) (K->nb[2]/sizeof(T_K)), (int64_t) 0,
        (int32_t) (nbv1/sizeof(T_V)), (int32_t) (V->nb[2]/sizeof(T_V)), (int64_t) 0,
        (int32_t) 1, (int32_t) 1, (int32_t) 1, (int32_t) 0, (int64_t) 0, (int64_t) 0,
        fattn_bias_indexed{ nullptr, nullptr, 0, 0, 0, make_uint3(0, 0, 0) });

    if (n_split > 1) {
        const int gqa_ratio = Q->ne[2]/K->ne[2];
        ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<D, 1, ncols>, ggml_cuda_kernel_launch_params(dim3(n_tiles, 1, ncols), dim3(D, 1, 1), 0, ctx.stream()),
            (float *) dst->data, meta.get(), (int) Q->ne[1], (int) Q->ne[2], (int) K->ne[2], (int) (n_tiles*n_split), gqa_ratio, n_split,
            init_fastdiv_values(Q->ne[1]*(gqa_ratio/ncols)*K->ne[2]), init_fastdiv_values(Q->ne[1]*(gqa_ratio/ncols)), init_fastdiv_values(Q->ne[1]));
    }
}

template <ggml_type type_K, ggml_type type_V>
static void fattn_lists_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * K, const size_t nbk1, const void * V, const size_t nbv1) {
    if (dst->src[0]->ne[2] % (16*dst->src[1]->ne[2]) == 0) {
        fattn_lists_launch<16, type_K, type_V>(ctx, dst, K, nbk1, V, nbv1);
    } else {
        fattn_lists_launch<8, type_K, type_V>(ctx, dst, K, nbk1, V, nbv1);
    }
}

void ggml_cuda_flash_attn_ext_lists(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int D = FATTN_LISTS_D;
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->type) {
        case GGML_TYPE_F16:
            fattn_lists_launch<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst, K->data, K->nb[1], V->data, V->nb[1]);
            break;
        case GGML_TYPE_Q8_0: {
            const size_t size = fattn_lists_copy_size(dst);
            // the rows of a short batch are not read often enough
            if (size == 0 || size > fattn_lists_max_copy() || dst->src[0]->ne[1] < 64) {
                fattn_lists_launch<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst, K->data, K->nb[1], V->data, V->nb[1]);
                break;
            }
            const int64_t n_rows = K->ne[1];
            half * K_f16 = (half *) GGML_PAD((uintptr_t) dst->data + ggml_nbytes(dst), 128);
            half * V_f16 = K_f16 + n_rows*D;
            const dim3 grid((n_rows + FATTN_LISTS_COPY_ROWS - 1)/FATTN_LISTS_COPY_ROWS, 1, 1);
            const dim3 block(D/8, 8, 1);
            fattn_lists_q8_0_to_halves<D><<<grid, block, 0, ctx.stream()>>>((const char *) K->data, K_f16, (int64_t) K->nb[1], n_rows);
            CUDA_CHECK(cudaGetLastError());
            fattn_lists_q8_0_to_halves<D><<<grid, block, 0, ctx.stream()>>>((const char *) V->data, V_f16, (int64_t) V->nb[1], n_rows);
            CUDA_CHECK(cudaGetLastError());
            fattn_lists_launch<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst, K_f16, D*sizeof(half), V_f16, D*sizeof(half));
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#include "common-arch.cuh"
#include "common-context.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-lists.cuh"
#include "fattn-lists-pp.cuh"
#include "pp.cuh"
#include "q8-halves.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, true, KV_indirection, use_swizzle, block_q8_0, half2> :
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

    // only the Turing version of the kernel was tested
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
    // the rows of a short batch are not read often enough
    const bool copy = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && K->ne[2] == 1 && V->ne[2] == 1 && dst->src[0]->ne[1] >= 64;
    return copy ? 2*K->ne[1]*FATTN_LISTS_D*sizeof(half) : 0;
}

static constexpr int64_t FATTN_LISTS_PP_TOKENS = 1024; // of a launch
static constexpr int64_t FATTN_LISTS_PP_LEAST  = 512;  // with less memory than for so many tokens only the rows in the lists get a copy

// the kernels of fattn-lists-pp.cuh, 0 if they are off
static size_t fattn_lists_pp_size(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool pp = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && K->ne[2] == 1 && V->ne[2] == 1 && Q->ne[2] == LISTS_PP_HEADS &&
        ggml_cuda_pp_enabled(GGML_CUDA_PP_LISTS, Q->ne[1]);
    return pp ? 2*K->ne[1]*LISTS_PP_ROW_SIZE + std::min(Q->ne[1], FATTN_LISTS_PP_TOKENS)*lists_pp_weights::size(ggml_get_op_params_i32(dst, 4)) : 0;
}

size_t ggml_cuda_flash_attn_ext_lists_get_alloc_size(const ggml_tensor * dst) {
    const size_t size = ggml_nbytes(dst);
    const size_t copy = std::min(std::max(fattn_lists_copy_size(dst), fattn_lists_pp_size(dst)), fattn_lists_max_copy());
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

// More rows than fit: only the rows in the lists of the batch are converted, and these lists get the places of the copies.
// 1. fattn_lists_mark: a flag for each row that is in a list
// 2. fattn_lists_count, fattn_lists_place: the last row gets the first place, because most lists have the last rows
// 3. fattn_lists_convert: the rows of K and V in the order of their places
// 4. fattn_lists_move: the lists of the places. The tokens that need a row without a place read the Q8_0 rows

static constexpr int FATTN_LISTS_THREADS = 256;
static constexpr int FATTN_LISTS_FLAGS   = 64; // of a thread

static __global__ void fattn_lists_mark(const int32_t * lists, const int32_t * counts, uint8_t * used, const int32_t n_top) {
    const int32_t * list = lists + (int64_t) blockIdx.x*n_top;
    const int32_t   n    = counts[blockIdx.x];
    for (int32_t i = threadIdx.x; i < n; i += blockDim.x) {
        used[list[i]] = 1;
    }
}

// the flags of a thread, its first row is a multiple of FATTN_LISTS_FLAGS
static __device__ __forceinline__ int fattn_lists_n_used(const uint8_t * used, const int row0) {
    int n = 0;
    for (int i = 0; i < FATTN_LISTS_FLAGS/8; ++i) {
        n += __popcll(((const unsigned long long *) (used + row0))[i]);
    }
    return n;
}

// n_blocks blocks have all the flags, the first one has the last rows
static __device__ __forceinline__ int fattn_lists_first_row(const int n_blocks) {
    return ((n_blocks - blockIdx.x)*FATTN_LISTS_THREADS - 1 - threadIdx.x)*FATTN_LISTS_FLAGS;
}

static __global__ void fattn_lists_count(const uint8_t * used, int32_t * sums, const int32_t n_blocks) {
    __shared__ int warp_sums[FATTN_LISTS_THREADS/WARP_SIZE];
    int n = fattn_lists_n_used(used, fattn_lists_first_row(n_blocks));
    for (int o = WARP_SIZE/2; o > 0; o /= 2) {
        n += __shfl_xor_sync(0xffffffff, n, o);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        warp_sums[threadIdx.x/WARP_SIZE] = n;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < FATTN_LISTS_THREADS/WARP_SIZE; ++w) {
            n += warp_sums[w];
        }
        sums[blockIdx.x] = n;
    }
}

static __global__ void fattn_lists_place(const uint8_t * used, const int32_t * sums, int32_t * place, int32_t * rows, const int32_t n_blocks, const int32_t n_place) {
    __shared__ int warp_sums[FATTN_LISTS_THREADS/WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x/WARP_SIZE;
    const int row0 = fattn_lists_first_row(n_blocks);

    const int n   = fattn_lists_n_used(used, row0);
    int       sum = n;
    for (int o = 1; o < WARP_SIZE; o *= 2) {
        const int x = __shfl_up_sync(0xffffffff, sum, o);
        sum += lane >= o ? x : 0;
    }
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    int at = sum - n;
    for (int w = 0; w < warp; ++w) {
        at += warp_sums[w];
    }
    for (int b = 0; b < (int) blockIdx.x; ++b) {
        at += sums[b];
    }
    for (int i = FATTN_LISTS_FLAGS - 1; i >= 0; --i) {
        if (used[row0 + i]) {
            if (at < n_place) {
                rows[at] = row0 + i;
            }
            place[row0 + i] = at < n_place ? at : -1;
            at++;
        }
    }
}

template <int D>
static __global__ void fattn_lists_convert(const char * GGML_CUDA_RESTRICT K, const char * GGML_CUDA_RESTRICT V, half * GGML_CUDA_RESTRICT K_new, half * GGML_CUDA_RESTRICT V_new,
        const int32_t * GGML_CUDA_RESTRICT rows, const int32_t * GGML_CUDA_RESTRICT sums, const int64_t stride_K, const int64_t stride_V, const int32_t n_blocks, const int32_t n_place) {
    constexpr int ne = 8;
    int n = 0;
    for (int b = 0; b < n_blocks; ++b) {
        n += sums[b];
    }
    const int last = min(min(n, n_place), (int) (blockIdx.x + 1)*FATTN_LISTS_COPY_ROWS);
    const int i0   = threadIdx.x*ne;
    for (int p = blockIdx.x*FATTN_LISTS_COPY_ROWS + threadIdx.y; p < last; p += blockDim.y) {
        __align__(16) half tmp[ne];
        q8_0_to_halves<half, ne>(K + rows[p]*stride_K, tmp, i0);
        ggml_cuda_memcpy_1<sizeof(tmp)>(K_new + (int64_t) p*D + i0, tmp);
        q8_0_to_halves<half, ne>(V + rows[p]*stride_V, tmp, i0);
        ggml_cuda_memcpy_1<sizeof(tmp)>(V_new + (int64_t) p*D + i0, tmp);
    }
}

// skip[token]: it has a row without a place, skip[n_tokens + token]: it has none
static __global__ void fattn_lists_move(const int32_t * lists, const int32_t * counts, const int32_t * place, int32_t * lists_new, int32_t * counts_new, int32_t * skip, const int32_t n_top, const int32_t n_tokens) {
    const int32_t * list     = lists     + (int64_t) blockIdx.x*n_top;
    int32_t       * list_new = lists_new + (int64_t) blockIdx.x*n_top;
    const int32_t   n        = counts[blockIdx.x];
    int             miss     = 0;
    for (int32_t i = threadIdx.x; i < n_top; i += blockDim.x) {
        const int32_t p = i < n ? place[list[i]] : -1;
        list_new[i] = p;
        miss |= i < n && p < 0;
    }
    miss = __syncthreads_or(miss);
    if (threadIdx.x == 0) {
        counts_new[blockIdx.x]      = n;
        skip[blockIdx.x]            = miss != 0;
        skip[n_tokens + blockIdx.x] = miss == 0;
    }
}

// a block has a token and ncols of its heads. skip: the tokens with a value other than 0 are left out
template <int ncols, ggml_type type_K, ggml_type type_V>
static void fattn_lists_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * K_data, const size_t nbk1, const void * V_data, const size_t nbv1, const int32_t * lists_data, const int32_t * skip) {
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
    if (2*n_tiles <= nsm && skip == nullptr) {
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
        (const int *) lists_data, (const int *) skip, (float *) dst->data, meta.get(),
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
static void fattn_lists_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * K, const size_t nbk1, const void * V, const size_t nbv1, const int32_t * lists = nullptr, const int32_t * skip = nullptr) {
    lists = lists ? lists : (const int32_t *) dst->src[3]->data;
    if (dst->src[0]->ne[2] % (16*dst->src[1]->ne[2]) == 0) {
        fattn_lists_launch<16, type_K, type_V>(ctx, dst, K, nbk1, V, nbv1, lists, skip);
    } else {
        fattn_lists_launch<8, type_K, type_V>(ctx, dst, K, nbk1, V, nbv1, lists, skip);
    }
}

// TIGWELD_LISTS_ROWS=<n>: a batch of at least n tokens gets a copy of only the rows in its lists if all the rows do not fit, 0: never
static int64_t fattn_lists_min_tokens() {
    static const int64_t n = getenv("TIGWELD_LISTS_ROWS") ? atoll(getenv("TIGWELD_LISTS_ROWS")) : 256;
    return n;
}

// the rows in the lists of a batch
struct fattn_lists_places {
    int64_t   n_place = 0;
    int32_t   n_sums  = 0;
    int32_t * sums    = nullptr; // number of rows
    int32_t * rows    = nullptr; // [place]
    int32_t * lists   = nullptr; // [token][n_top]: the places
    int32_t * counts  = nullptr;
    int32_t * skip    = nullptr; // [token]: it has a row without a place, [n_tokens + token]: it has none

    // size: memory for the copies of the rows and the tables. False if it is not enough
    bool make(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, char * mem, const size_t size, const size_t size_row) {
        const int64_t n_tokens = dst->src[0]->ne[1];
        const int64_t n_rows   = dst->src[1]->ne[1];
        const int64_t n_top    = ggml_get_op_params_i32(dst, 4);
        if (fattn_lists_min_tokens() <= 0 || n_tokens < fattn_lists_min_tokens()) {
            return false;
        }

        const int64_t n_flags = FATTN_LISTS_THREADS*FATTN_LISTS_FLAGS;
        n_sums = (n_rows + n_flags - 1)/n_flags;
        const size_t fixed = n_sums*(n_flags*(1 + sizeof(int32_t)) + sizeof(int32_t)) + n_tokens*(n_top + 3)*sizeof(int32_t) + 1024;
        n_place = size > fixed ? (int64_t) ((size - fixed)/(size_row + sizeof(int32_t)))/FATTN_LISTS_COPY_ROWS*FATTN_LISTS_COPY_ROWS : 0;
        if (n_place < 8*n_top) {
            return false;
        }

        uint8_t * used  = (uint8_t *) mem + n_place*size_row;
        int32_t * place = (int32_t *) (used + n_sums*n_flags);
        sums   = place + n_sums*n_flags;
        rows   = sums + n_sums;
        lists  = rows + n_place;
        counts = lists + n_tokens*n_top;
        skip   = counts + n_tokens;
        GGML_ASSERT((char *) (skip + 2*n_tokens) <= mem + size);

        const int32_t * lists_d  = (const int32_t *) dst->src[3]->data;
        const int32_t * counts_d = lists_d + n_tokens*n_top;

        CUDA_CHECK(cudaMemsetAsync(used, 0, n_sums*n_flags, ctx.stream()));
        fattn_lists_mark<<<n_tokens, FATTN_LISTS_THREADS, 0, ctx.stream()>>>(lists_d, counts_d, used, n_top);
        CUDA_CHECK(cudaGetLastError());
        fattn_lists_count<<<n_sums, FATTN_LISTS_THREADS, 0, ctx.stream()>>>(used, sums, n_sums);
        CUDA_CHECK(cudaGetLastError());
        fattn_lists_place<<<n_sums, FATTN_LISTS_THREADS, 0, ctx.stream()>>>(used, sums, place, rows, n_sums, n_place);
        CUDA_CHECK(cudaGetLastError());
        fattn_lists_move<<<n_tokens, FATTN_LISTS_THREADS, 0, ctx.stream()>>>(lists_d, counts_d, place, lists, counts, skip, n_top, n_tokens);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
};

static char * fattn_lists_memory(const ggml_tensor * dst) {
    return (char *) GGML_PAD((uintptr_t) dst->data + ggml_nbytes(dst), 128);
}

// the tokens with a row without a place
static void fattn_lists_launch_rest(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const fattn_lists_places & places) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    fattn_lists_launch<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst, K->data, K->nb[1], V->data, V->nb[1], (const int32_t *) dst->src[3]->data, places.skip + dst->src[0]->ne[1]);
}

// true if the attention is done
static bool fattn_lists_some_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int D = FATTN_LISTS_D;
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    char * mem = fattn_lists_memory(dst);
    fattn_lists_places places;
    if (!places.make(ctx, dst, mem, fattn_lists_max_copy(), 2*D*sizeof(half))) {
        return false;
    }
    half * K_new = (half *) mem;
    half * V_new = K_new + places.n_place*D;
    fattn_lists_convert<D><<<places.n_place/FATTN_LISTS_COPY_ROWS, dim3(D/8, 8, 1), 0, ctx.stream()>>>(
        (const char *) K->data, (const char *) V->data, K_new, V_new, places.rows, places.sums, K->nb[1], V->nb[1], places.n_sums, places.n_place);
    CUDA_CHECK(cudaGetLastError());

    fattn_lists_launch<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst, K_new, D*sizeof(half), V_new, D*sizeof(half), places.lists, places.skip);
    fattn_lists_launch_rest(ctx, dst, places);
    return true;
}

// the kernels of fattn-lists-pp.cuh, true if the attention is done
static bool fattn_lists_pp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int64_t n_tokens  = Q->ne[1];
    const int64_t n_rows    = K->ne[1];
    const int64_t n_top     = ggml_get_op_params_i32(dst, 4);
    const size_t  size      = std::min(fattn_lists_pp_size(dst), fattn_lists_max_copy());
    const size_t  size_all  = 2*n_rows*LISTS_PP_ROW_SIZE;
    const size_t  size_w    = lists_pp_weights::size(n_top);
    const size_t  least     = std::min(n_tokens, FATTN_LISTS_PP_LEAST)*size_w;
    if (size == 0 || size < least) {
        return false;
    }

    // the weights are behind the rows
    char * mem = fattn_lists_memory(dst);
    fattn_lists_places places;
    size_t size_rest = 0; // for the weights
    char * weights   = nullptr;
    const bool all   = size_all + least <= size;
    if (all) {
        places.n_place = n_rows;
        weights        = mem + size_all;
        size_rest      = size - size_all;
    } else {
        if (!places.make(ctx, dst, mem + least, size - least, 2*LISTS_PP_ROW_SIZE)) {
            return false;
        }
        weights   = mem;
        mem      += least;
        size_rest = least;
    }
    const int64_t n_place = places.n_place;

    lists_pp_params par = {};
    uint8_t * Kq = (uint8_t *) mem;
    uint8_t * Vq = Kq + n_place*LISTS_PP_D;
    half    * Ks = (half *) (Vq + n_place*LISTS_PP_D);
    half    * Vs = Ks + n_place*LISTS_PP_SCALES;
    const dim3 grid((n_place + LISTS_PP_PACK_ROWS - 1)/LISTS_PP_PACK_ROWS, 1, 1);
    const dim3 block(16, 16, 1);
    lists_pp_pack<false><<<grid, block, 0, ctx.stream()>>>((const char *) K->data, Kq, Ks, K->nb[1], n_place, places.rows, places.sums, places.n_sums);
    CUDA_CHECK(cudaGetLastError());
    lists_pp_pack<true> <<<grid, block, 0, ctx.stream()>>>((const char *) V->data, Vq, Vs, V->nb[1], n_place, places.rows, places.sums, places.n_sums);
    CUDA_CHECK(cudaGetLastError());

    memcpy(&par.scale, (const float *) dst->op_params + 0, sizeof(float));
    par.Q        = (const float *) Q->data;
    par.stride_t = Q->nb[1]/sizeof(float);
    par.stride_h = Q->nb[2]/sizeof(float);
    par.Kq       = Kq;
    par.Ks       = Ks;
    par.Vq       = Vq;
    par.Vs       = Vs;
    par.lists    = all ? (const int32_t *) dst->src[3]->data : places.lists;
    par.counts   = par.lists + n_tokens*n_top;
    par.skip     = places.skip;
    par.n_top    = n_top;
    par.dst      = (float *) dst->data;

    const int64_t n_most   = std::min((int64_t) (size_rest/size_w), n_tokens);
    const int64_t n_launch = (n_tokens + n_most - 1)/n_most;
    const int64_t n_each   = (n_tokens + n_launch - 1)/n_launch; // tokens
    par.p     = (uint4  *) weights;
    par.p_max = (float2 *) (weights + n_each*lists_pp_weights::size_p(n_top));
    par.p_end = (float4 *) (weights + n_each*(lists_pp_weights::size_p(n_top) + lists_pp_weights::size_max(n_top)));
    for (int64_t i = 0; i < n_tokens; i += n_each) {
        const int64_t n = std::min(n_each, n_tokens - i);
        par.token0 = i;
        lists_pp_scores<<<n, WARP_SIZE, 0, ctx.stream()>>>(par);
        CUDA_CHECK(cudaGetLastError());
        lists_pp_values<<<n, WARP_SIZE, 0, ctx.stream()>>>(par);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!all) {
        fattn_lists_launch_rest(ctx, dst, places);
    }
    ggml_cuda_pp_count(GGML_CUDA_PP_LISTS);
    return true;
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
            if (fattn_lists_pp(ctx, dst)) {
                break;
            }
            const size_t size = fattn_lists_copy_size(dst);
            if (size > fattn_lists_max_copy() && fattn_lists_some_rows(ctx, dst)) {
                break;
            }
            if (size == 0 || size > fattn_lists_max_copy()) {
                fattn_lists_launch<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst, K->data, K->nb[1], V->data, V->nb[1]);
                break;
            }
            const int64_t n_rows = K->ne[1];
            half * K_f16 = (half *) fattn_lists_memory(dst);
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

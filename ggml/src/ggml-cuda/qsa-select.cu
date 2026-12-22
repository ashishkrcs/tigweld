#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "qsa-select.cuh"

#define QSA_SCORE_NWARPS   4
#define QSA_SCORE_NKEYS    8    // keys per warp and step
#define QSA_SELECT_NWARPS  16
#define QSA_SELECT_NBINS   1024
#define QSA_SELECT_NCHUNKS 4    // chunks of 4 scores per thread and step of the list
#define QSA_NHEAD          4
#define QSA_NEMBD          128
#define QSA_NMEMBERS       4

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// sum over 2*n lanes: value j of a lane belongs to result (lane ^ j), so each step adds the upper half of the partner lane
template <int n>
static __device__ __forceinline__ void qsa_sum_lanes(float * s) {
#pragma unroll
    for (int j = 0; j < n; ++j) {
        s[j] += ggml_cuda_shfl_xor(s[j + n], n, WARP_SIZE);
    }
    if constexpr (n > 1) {
        qsa_sum_lanes<n/2>(s);
    }
}

// score of each key for NT tokens: sum of the rectified dot products of the heads
// a warp works on one key at a time, each thread has 4 values of the key and of all queries
template <int NT>
__launch_bounds__(QSA_SCORE_NWARPS*WARP_SIZE, 1)
static __global__ void qsa_score(
        const char * Q, const char * K, const int32_t * cells, const char * visible, char * dst,
        const float weight, const int n_pool, const int n_tokens,
        const size_t nbq1, const size_t nbq2, const size_t nbk1, const size_t nbv1, const size_t nb1) {
    constexpr int NQ = NT*QSA_NHEAD;

    const int lane  = threadIdx.x;
    const int i_tok = blockIdx.y*NT;

    // in the order of qsa_sum_lanes
    float4 q[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int iq = j ^ (lane%NQ);
        const int t  = i_tok + iq/QSA_NHEAD;
        q[j] = t < n_tokens ? ((const float4 *) (Q + t*nbq2 + (iq%QSA_NHEAD)*nbq1))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int ofs_d = 34*(lane/8);
    const int ofs_v = ofs_d + 2 + 4*(lane%8);

    // the scores of a key are in 4 lanes per token and copy, each of them writes another key
    const int key   = lane%QSA_NHEAD + QSA_NHEAD*(lane/NQ);
    const int token = i_tok + (lane%NQ)/QSA_NHEAD;

    const int iwarp  = blockIdx.x*QSA_SCORE_NWARPS + threadIdx.y;
    const int nwarps = gridDim.x*QSA_SCORE_NWARPS;

    for (int p0 = iwarp*QSA_SCORE_NKEYS; p0 < n_pool; p0 += nwarps*QSA_SCORE_NKEYS) {
        uint32_t kv[QSA_SCORE_NKEYS];
        half     kd[QSA_SCORE_NKEYS];
#pragma unroll
        for (int i = 0; i < QSA_SCORE_NKEYS; ++i) {
            const char * row = K + cells[min(p0 + i, n_pool - 1)]*nbk1;
            kv[i] = ((const uint16_t *) (row + ofs_v))[0] | (uint32_t(((const uint16_t *) (row + ofs_v))[1]) << 16);
            kd[i] = *(const half *) (row + ofs_d);
        }

        float score = 0.0f;
#pragma unroll
        for (int i = 0; i < QSA_SCORE_NKEYS; ++i) {
            const float d  = __half2float(kd[i]);
            const float k0 = d*float(int8_t(kv[i]));
            const float k1 = d*float(int8_t(kv[i] >>  8));
            const float k2 = d*float(int8_t(kv[i] >> 16));
            const float k3 = d*float(int8_t(kv[i] >> 24));

            float s[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                s[j] = q[j].x*k0 + q[j].y*k1 + q[j].z*k2 + q[j].w*k3;
            }

            // lane % NQ gets the dot product of query lane % NQ
            qsa_sum_lanes<NQ/2>(s);
            float sum = s[0];
#pragma unroll
            for (int offset = NQ; offset < WARP_SIZE; offset <<= 1) {
                sum += ggml_cuda_shfl_xor(sum, offset, WARP_SIZE);
            }

            sum = fmaxf(sum, 0.0f)*weight;
#pragma unroll
            for (int offset = 1; offset < QSA_NHEAD; offset <<= 1) {
                sum += ggml_cuda_shfl_xor(sum, offset, WARP_SIZE);
            }
            if (key == i) {
                score = sum;
            }
        }

        const int p = p0 + key;
        if (key < QSA_SCORE_NKEYS && p < n_pool && token < n_tokens) {
            ((float *) (dst + token*nb1))[p] = score + __half2float(((const half *) (visible + token*nbv1))[p]);
        }
    }
}

// for QSA_SELECT_NCHUNKS counts (up to 4 per thread): sums over the threads before this one in the block and over the block
static __device__ __forceinline__ void qsa_count_before(const uint32_t counts, uint2 * warp_counts, int * before, int * total) {
    static_assert(QSA_SELECT_NCHUNKS == 4, "bad number of chunks");
    // one byte per chunk, a warp has at most 128
    uint32_t sum = counts;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFF, sum, offset);
        sum += threadIdx.x >= offset ? prev : 0;
    }
    if (threadIdx.x == WARP_SIZE - 1) {
        warp_counts[threadIdx.y] = make_uint2(sum & 0x00FF00FF, (sum >> 8) & 0x00FF00FF);
    }
    __syncthreads();
    // two bytes per chunk, chunks 0 and 2 in x, chunks 1 and 3 in y
    const int w = threadIdx.x % QSA_SELECT_NWARPS;
    uint2 all = warp_counts[w];
    uint2 bef = w < threadIdx.y ? all : make_uint2(0, 0);
#pragma unroll
    for (int offset = 1; offset < QSA_SELECT_NWARPS; offset <<= 1) {
        all.x += ggml_cuda_shfl_xor(all.x, offset, WARP_SIZE);
        all.y += ggml_cuda_shfl_xor(all.y, offset, WARP_SIZE);
        bef.x += ggml_cuda_shfl_xor(bef.x, offset, WARP_SIZE);
        bef.y += ggml_cuda_shfl_xor(bef.y, offset, WARP_SIZE);
    }
    __syncthreads();
    sum -= counts;
    before[0] = (bef.x & 0xFFFF) + ( sum        & 0xFF);
    before[1] = (bef.y & 0xFFFF) + ((sum >>  8) & 0xFF);
    before[2] = (bef.x >> 16)    + ((sum >> 16) & 0xFF);
    before[3] = (bef.y >> 16)    + ( sum >> 24);
    total [0] = all.x & 0xFFFF;
    total [1] = all.y & 0xFFFF;
    total [2] = all.x >> 16;
    total [3] = all.y >> 16;
}

// in the warp: the last lane from which on the counts sum up to at least need, need becomes the rest for this lane
static __device__ __forceinline__ int qsa_find_lane(const int count, int & need, int & found) {
    int sum = count;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const int next = __shfl_down_sync(0xFFFFFFFF, sum, offset);
        sum += threadIdx.x + offset < WARP_SIZE ? next : 0;
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFF, sum >= need);
    const int lane = 31 - __clz(ballot);
    need  = __shfl_sync(0xFFFFFFFF, need - (sum - count), lane);
    found = __shfl_sync(0xFFFFFFFF, count, lane);
    return lane;
}

// -inf past the end
static __device__ __forceinline__ void qsa_load_scores(float * s, const float * score, const int p0, const int n_pool) {
    if (p0 + 4 <= n_pool) {
        *(float4 *) s = *(const float4 *) (score + p0);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = p0 + i < n_pool ? score[p0 + i] : -INFINITY;
        }
    }
}

// one block per token: find the n_top best scores, then list the members of these keys in key order
__launch_bounds__(QSA_SELECT_NWARPS*WARP_SIZE, 1)
static __global__ void qsa_select(
        const char * score_ptr, const int4 * members, const char * extra_ptr, char * rows_ptr, char * mask_ptr,
        const int n_pool, const int n_top, const int n_extra, const int n_res, const int n_kv,
        const size_t nbs1, const size_t nbe1, const size_t nbr1, const size_t nbm1) {
    constexpr int nthreads = QSA_SELECT_NWARPS*WARP_SIZE;

    const float   * GGML_CUDA_RESTRICT score = (const float   *) (score_ptr + blockIdx.x*nbs1);
    const int32_t * GGML_CUDA_RESTRICT extra = (const int32_t *) (extra_ptr + blockIdx.x*nbe1);
    int32_t       * GGML_CUDA_RESTRICT rows  = (int32_t       *) (rows_ptr  + blockIdx.x*nbr1);
    half          * GGML_CUDA_RESTRICT mask  = (half          *) (mask_ptr  + blockIdx.x*nbm1);

    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;

    __shared__ int hist[QSA_SELECT_NBINS];
    __shared__ __align__(16) int warp_count[QSA_SELECT_NWARPS];
    __shared__ uint2 warp_counts[QSA_SELECT_NWARPS];
    __shared__ float warp_max[QSA_SELECT_NWARPS];
    __shared__ int found[3];

    float smax = 0.0f;
    int   live = 0;
    for (int p0 = 4*tid; p0 < n_pool; p0 += 4*nthreads) {
        __align__(16) float s[4];
        qsa_load_scores(s, score, p0, n_pool);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smax = fmaxf(smax, s[i]);
            live += s[i] >= 0.0f;
        }
    }
    smax = warp_reduce_max(smax);
    live = warp_reduce_sum(live);
    if (threadIdx.x == 0) {
        warp_max[threadIdx.y]   = smax;
        warp_count[threadIdx.y] = live;
    }
    __syncthreads();
    live = 0;
#pragma unroll
    for (int w = 0; w < QSA_SELECT_NWARPS; ++w) {
        smax  = fmaxf(smax, warp_max[w]);
        live += warp_count[w];
    }
    __syncthreads();

    // a key is taken if (score*mult - lo)*scale >= bin, all steps are exact
    // the power of 2 puts the largest score into the upper half of the bins, each pass looks at one bin of the pass before
    float mult    = 1.0f;
    float lo      = 0.0f;
    float scale   = 1.0f;
    int   bin     = 0;
    int   need    = n_top;
    bool  partial = false; // more equal scores than places
    if (live > n_top) {
        const int ex = (__float_as_int(smax) >> 23) - 127;
        mult = smax > 0.0f ? __int_as_float(min(max(127 + 9 - ex, 1), 254) << 23) : 1.0f;

        for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
            for (int i = 0; i < QSA_SELECT_NBINS; i += nthreads) {
                hist[i + tid] = 0;
            }
            __syncthreads();
            for (int p0 = 4*tid; p0 < n_pool; p0 += 4*nthreads) {
                __align__(16) float s[4];
                qsa_load_scores(s, score, p0, n_pool);
                // a hidden key has t = -inf
                float t[4];
                bool  in[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    t [i] = (s[i]*mult - lo)*scale;
                    in[i] = t[i] >= 0.0f && t[i] < float(QSA_SELECT_NBINS);
                }
                if (in[0] || in[1] || in[2] || in[3]) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (in[i]) {
                            atomicAdd(hist + int(t[i]), 1);
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.y == 0) {
                int count = 0;
#pragma unroll
                for (int i = 0; i < QSA_SELECT_NBINS/WARP_SIZE; ++i) {
                    count += hist[threadIdx.x*(QSA_SELECT_NBINS/WARP_SIZE) + i];
                }
                int n = 0;
                const int group = qsa_find_lane(count, need, n);
                const int lane  = qsa_find_lane(hist[group*WARP_SIZE + threadIdx.x], need, n);
                if (threadIdx.x == 0) {
                    found[0] = group*WARP_SIZE + lane;
                    found[1] = need;
                    found[2] = n;
                }
            }
            __syncthreads();
            bin     = found[0];
            need    = found[1];
            partial = found[1] < found[2];
            __syncthreads();
            if (!partial || pass == 2) {
                break;
            }
            lo    += float(bin)/scale;
            scale *= float(QSA_SELECT_NBINS);
        }
    }

    const half ninf = __float2half(-INFINITY);
    const half zero = __float2half(0.0f);

    int n_sel = 0;
    int n_tie = 0;
    constexpr int nstep = QSA_SELECT_NCHUNKS*4*nthreads;
    for (int p0 = 0; p0 < n_pool; p0 += nstep) {
        uint32_t take = 0; // one bit per score
        uint32_t tie  = 0;
#pragma unroll
        for (int c = 0; c < QSA_SELECT_NCHUNKS; ++c) {
            const int p = p0 + (c*nthreads + tid)*4;
            if (p < n_pool) {
                __align__(16) float s[4];
                qsa_load_scores(s, score, p, n_pool);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float t = (s[i]*mult - lo)*scale;
                    take |= t >= float(bin)     ? 1u << (8*c + i) : 0;
                    tie  |= t <  float(bin + 1) ? 1u << (8*c + i) : 0;
                }
            }
        }
        // the number of set bits per byte
        const auto count_bits = [](uint32_t x) {
            x = x - ((x >> 1) & 0x55555555);
            return (x & 0x33333333) + ((x >> 2) & 0x33333333);
        };

        int before[QSA_SELECT_NCHUNKS];
        int total [QSA_SELECT_NCHUNKS];
        if (partial) {
            tie &= take;
            qsa_count_before(count_bits(tie), warp_counts, before, total);
#pragma unroll
            for (int c = 0; c < QSA_SELECT_NCHUNKS; ++c) {
                int n = n_tie + before[c];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t bit = 1u << (8*c + i);
                    if (tie & bit) {
                        take &= n < need ? ~0u : ~bit;
                        n++;
                    }
                }
                n_tie += total[c];
            }
        }
        qsa_count_before(count_bits(take), warp_counts, before, total);

#pragma unroll 1
        for (int c = 0; c < QSA_SELECT_NCHUNKS; ++c) {
            int slot = n_sel + before[c];
            n_sel += total[c];

            for (uint32_t bits = (take >> (8*c)) & 0xF; bits != 0; bits &= bits - 1) {
                int4 m = members[p0 + (c*nthreads + tid)*4 + __ffs(bits) - 1];
                m.x = uint32_t(m.x) < uint32_t(n_kv) ? m.x : -1;
                m.y = uint32_t(m.y) < uint32_t(n_kv) ? m.y : -1;
                m.z = uint32_t(m.z) < uint32_t(n_kv) ? m.z : -1;
                m.w = uint32_t(m.w) < uint32_t(n_kv) ? m.w : -1;
                ((int4 *) rows)[slot] = m;
                // f16: 0 or -inf
                ((uint2 *) mask)[slot] = make_uint2(
                    (m.x >= 0 ? 0 : 0x0000FC00) | (m.y >= 0 ? 0 : 0xFC000000),
                    (m.z >= 0 ? 0 : 0x0000FC00) | (m.w >= 0 ? 0 : 0xFC000000));
                slot++;
            }
        }
    }

    // the extra cells have a fixed place after the places of the keys, the rest is padding
    const int e_extra = n_top*QSA_NMEMBERS;
    for (int e = n_sel*QSA_NMEMBERS + tid; e < n_res; e += nthreads) {
        int32_t c = e >= e_extra && e < e_extra + n_extra ? extra[e - e_extra] : -1;
        c = c >= 0 && c < n_kv ? c : -1;
        rows[e] = c;
        mask[e] = c >= 0 ? zero : ninf;
    }
}

bool ggml_cuda_qsa_select_supported(const ggml_cuda_qsa_select_args & args) {
    static const bool enabled = getenv("TIGWELD_QSA_SELECT") && atoi(getenv("TIGWELD_QSA_SELECT")) > 0;
    if (!enabled) {
        return false;
    }
    const int64_t n_pool   = args.cells->ne[0];
    const int64_t n_tokens = args.q->ne[2];

    const auto aligned = [](const ggml_tensor * t, const size_t n) {
        return (uintptr_t) t->data % n == 0 && t->nb[1] % n == 0 && t->nb[2] % n == 0;
    };

    // more tokens share the keys better in the tile kernel of the indexer
    return n_tokens <= 8 && n_pool <= INT_MAX/2 && args.weight > 0.0f &&
        args.keys->type == GGML_TYPE_Q8_0 && args.keys->ne[0] == QSA_NEMBD && args.keys->ne[2] == 1 && args.keys->ne[3] == 1 &&
        args.keys->nb[1] % 2 == 0 && (uintptr_t) args.keys->data % 2 == 0 &&
        args.cells->type == GGML_TYPE_I32 && ggml_is_vector(args.cells) && ggml_is_contiguous(args.cells) &&
        args.q->type == GGML_TYPE_F32 && args.q->ne[0] == QSA_NEMBD && args.q->ne[1] == QSA_NHEAD && args.q->ne[3] == 1 && args.q->nb[0] == sizeof(float) && aligned(args.q, 16) &&
        args.visible->type == GGML_TYPE_F16 && args.visible->ne[0] == n_pool && args.visible->ne[1] == n_tokens && args.visible->ne[2] == 1 && args.visible->nb[0] == sizeof(half) &&
        args.members->type == GGML_TYPE_I32 && args.members->ne[0] == QSA_NMEMBERS && args.members->ne[1] == n_pool && ggml_is_contiguous(args.members) && (uintptr_t) args.members->data % 16 == 0 &&
        args.extra->type == GGML_TYPE_I32 && args.extra->ne[1] == n_tokens && args.extra->ne[2] == 1 && args.extra->nb[0] == sizeof(int32_t) &&
        args.rows->type == GGML_TYPE_I32 && args.rows->ne[1] == n_tokens && args.rows->nb[0] == sizeof(int32_t) && aligned(args.rows, 16) &&
        args.mask->type == GGML_TYPE_F16 && args.mask->ne[1] == n_tokens && args.mask->nb[0] == sizeof(half) && aligned(args.mask, 8) &&
        args.rows->ne[0] == args.mask->ne[0] && args.n_top <= n_pool &&
        args.rows->ne[0] >= args.n_top*QSA_NMEMBERS + args.extra->ne[0];
}

void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, const ggml_cuda_qsa_select_args & args) {
    cudaStream_t stream = ctx.stream();

    const int n_pool   = args.cells->ne[0];
    const int n_tokens = args.q->ne[2];
    const int NT       = n_tokens == 1 ? 1 : 4;
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;

    // the score tensor of the graph can be in the memory of an input that the graph does not need after get_rows
    const size_t score_stride = GGML_PAD(n_pool, 4);
    ggml_cuda_pool_alloc<float> score(ctx.pool(), score_stride*n_tokens);
    {
        static const int blocks_per_sm = getenv("TIGWELD_QSA_BLOCKS") ? atoi(getenv("TIGWELD_QSA_BLOCKS")) : 4;
        const auto kernel = NT == 1 ? qsa_score<1> : qsa_score<4>;
        constexpr int keys_per_block = QSA_SCORE_NWARPS*QSA_SCORE_NKEYS;
        const int blocks_tok = (n_tokens + NT - 1)/NT;
        const int blocks_key = std::min((n_pool + keys_per_block - 1)/keys_per_block, std::max(1, blocks_per_sm*nsm/blocks_tok));
        ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(blocks_key, blocks_tok, 1), dim3(WARP_SIZE, QSA_SCORE_NWARPS, 1), 0, stream),
            (const char *) args.q->data, (const char *) args.keys->data, (const int32_t *) args.cells->data, (const char *) args.visible->data, (char *) score.get(),
            args.weight, n_pool, n_tokens, args.q->nb[1], args.q->nb[2], args.keys->nb[1], args.visible->nb[1], score_stride*sizeof(float));
    }

    ggml_cuda_kernel_launch(qsa_select, ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(WARP_SIZE, QSA_SELECT_NWARPS, 1), 0, stream),
        (const char *) score.get(), (const int4 *) args.members->data, (const char *) args.extra->data, (char *) args.rows->data, (char *) args.mask->data,
        n_pool, args.n_top, (int) args.extra->ne[0], (int) args.rows->ne[0], args.n_kv,
        score_stride*sizeof(float), args.extra->nb[1], args.rows->nb[1], args.mask->nb[1]);
}

#else

bool ggml_cuda_qsa_select_supported(const ggml_cuda_qsa_select_args & args) {
    GGML_UNUSED(args);
    return false;
}

void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, const ggml_cuda_qsa_select_args & args) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(args);
    GGML_ABORT("not supported");
}

#endif

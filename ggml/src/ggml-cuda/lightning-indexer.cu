#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "q8-halves.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
// LENS: M is the number of visible keys of each token (I32), the scores of the others are not written
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K, bool LENS = false>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    if constexpr (LENS) {
        int n_max = 0;
        for (int i = start_batch; i < min((int64_t) start_batch + TOKENS_PER_BLOCK, n_batch); ++i) {
            n_max = max(n_max, ((const int32_t *) M)[i]);
        }
        if (start_kv >= n_max) {
            return;
        }
    }

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

    if constexpr (LENS) {
        const int n_visible = min((int64_t) ((const int32_t *) M)[i_batch], n_kv);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_visible) {
                dst_base[i_kv] = score[j];
            }
        }
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

// scores for the lists on the tensor cores: 4 heads with 128 values, the queries are rounded to halves and stay in registers
// a block has LIGHTNING_INDEXER_MMA_TOKENS tokens and LIGHTNING_INDEXER_MMA_KEYS keys. Only the scores of visible keys are written
// row r of a query tile: token r%8/2, head r%2 + r/8*2. So a thread has two heads of a token, and the thread 4 lanes away has the other two
#define LIGHTNING_INDEXER_MMA_TOKENS 32
#define LIGHTNING_INDEXER_MMA_KEYS   1024

template <ggml_type TYPE_K>
__launch_bounds__(4*WARP_SIZE, 3)
static __global__ void lightning_indexer_kernel_lens_mma(
        const float * Q, const char * K, const float * W, const int32_t * lens, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1) {
#ifdef TURING_MMA_AVAILABLE
    constexpr int NTHREADS = 4*WARP_SIZE;
    constexpr int N_EMBD   = 128;
    constexpr int NROWS    = 64;               // rows in shared memory: keys, or queries of 16 tokens
    constexpr int STRIDE   = N_EMBD/2 + 4;     // the padding keeps the rows of a tile in other banks
    constexpr int NTILES   = N_EMBD/16;
    using tile_a = ggml_cuda_mma::tile<16, 8, half2>;
    using tile_b = ggml_cuda_mma::tile< 8, 8, half2>;
    using tile_c = ggml_cuda_mma::tile<16, 8, float>;

    const int     lane    = threadIdx.x;
    const int     warp    = threadIdx.y;
    const int     tid     = warp*WARP_SIZE + lane;
    const int64_t token0  = (int64_t) blockIdx.y*LIGHTNING_INDEXER_MMA_TOKENS;
    const int64_t key0    = (int64_t) blockIdx.x*LIGHTNING_INDEXER_MMA_KEYS;

    static_assert(LIGHTNING_INDEXER_MMA_TOKENS == WARP_SIZE, "a lane per token");
    int n_max = token0 + lane < n_batch ? lens[token0 + lane] : 0;
#pragma unroll
    for (int i = WARP_SIZE/2; i > 0; i /= 2) {
        n_max = max(n_max, __shfl_xor_sync(0xffffffff, n_max, i));
    }
    const int64_t key1 = min(min((int64_t) n_max, n_kv), key0 + LIGHTNING_INDEXER_MMA_KEYS);
    if (key0 >= key1) {
        return;
    }

    __shared__ __align__(16) half2 rows[NROWS*STRIDE];

    tile_a q[2][NTILES];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = tid; i < NROWS*(N_EMBD/4); i += NTHREADS) {
            const int     r = i/(N_EMBD/4);
            const int     c = i%(N_EMBD/4);
            const int64_t t = min(token0 + 16*p + r/16*4 + r%8/2, n_batch - 1);
            const int     h = r%2 + r%16/8*2;
            const float4  v = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + c*sizeof(float4));
            rows[r*STRIDE + 2*c + 0] = __floats2half2_rn(v.x, v.y);
            rows[r*STRIDE + 2*c + 1] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
        if (warp/2 == p) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int d = 0; d < NTILES; ++d) {
                    ggml_cuda_mma::load_ldmatrix(q[j][d], rows + (warp%2*2 + j)*16*STRIDE + 8*d, STRIDE);
                }
            }
        }
        __syncthreads();
    }

    const int b = lane/4%2; // heads b and b + 2
    int64_t token[2];
    int     n_visible[2];
    float2  w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        token[j]     = token0 + 8*warp + 4*j + lane/8;
        n_visible[j] = 0;
        w[j]         = make_float2(0.0f, 0.0f);
        if (token[j] < n_batch) {
            const float * wt = (const float *) ((const char *) W + token[j]*nbw1);
            w[j]         = make_float2(wt[b], wt[b + 2]);
            n_visible[j] = min((int64_t) lens[token[j]], n_kv);
        }
    }

    for (int64_t key = key0; key < key1; key += NROWS) {
#pragma unroll
        for (int i = tid; i < NROWS*(N_EMBD/8); i += NTHREADS) {
            const int    r   = i/(N_EMBD/8);
            const int    c   = i%(N_EMBD/8);
            const char * row = K + min(key + r, n_kv - 1)*nbk2;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                *(float4 *) (rows + r*STRIDE + 4*c) = ((const float4 *) row)[c];
            } else {
                static_assert(TYPE_K == GGML_TYPE_Q8_0, "bad type");
                __align__(16) half2 v[4];
                q8_0_to_halves<half, 8>(row, v, 8*c);
                *(float4 *) (rows + r*STRIDE + 4*c) = *(const float4 *) v;
            }
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < NROWS/16; ++g) {
            tile_c s[2][2]; // [tokens][keys]
#pragma unroll
            for (int d = 0; d < NTILES; ++d) {
                tile_a k;
                ggml_cuda_mma::load_ldmatrix(k, rows + 16*g*STRIDE + 8*d, STRIDE);
                tile_b k8[2];
                k8[0].x[0] = k.x[0];
                k8[0].x[1] = k.x[2];
                k8[1].x[0] = k.x[1];
                k8[1].x[1] = k.x[3];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    ggml_cuda_mma::mma(s[j][0], q[j][d], k8[0]);
                    ggml_cuda_mma::mma(s[j][1], q[j][d], k8[1]);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 sum[2];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float * x = s[j][c].x;
                    sum[c].x = fmaxf(x[0], 0.0f)*w[j].x + fmaxf(x[2], 0.0f)*w[j].y;
                    sum[c].y = fmaxf(x[1], 0.0f)*w[j].x + fmaxf(x[3], 0.0f)*w[j].y;
                }
                // the lanes with b = 1 write the second 8 keys
                float2       mine  = b == 0 ? sum[0] : sum[1];
                const float2 other = b == 0 ? sum[1] : sum[0];
                mine.x += __shfl_xor_sync(0xffffffff, other.x, 4);
                mine.y += __shfl_xor_sync(0xffffffff, other.y, 4);

                const int64_t i   = key + 16*g + 8*b + 2*(lane%4);
                float       * out = dst + token[j]*n_kv + i;
                if (i + 1 < n_visible[j]) {
                    *(float2 *) out = mine;
                } else if (i < n_visible[j]) {
                    *out = mine.x;
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, K, W, lens, dst, n_batch, n_kv, nbq1, nbq2, nbk2, nbw1);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// for a few tokens: a block has LIGHTNING_INDEXER_FEW_TOKENS tokens and LIGHTNING_INDEXER_FEW_KEYS keys, each of its warps has all the queries and a quarter of the keys
#define LIGHTNING_INDEXER_FEW_TOKENS 4
#define LIGHTNING_INDEXER_FEW_KEYS   512

template <ggml_type TYPE_K>
__launch_bounds__(4*WARP_SIZE, 3)
static __global__ void lightning_indexer_kernel_few_mma(
        const float * Q, const char * K, const float * W, const int32_t * lens, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1) {
#ifdef TURING_MMA_AVAILABLE
    constexpr int NTHREADS = 4*WARP_SIZE;
    constexpr int N_EMBD   = 128;
    constexpr int NROWS    = 64;
    constexpr int STRIDE   = N_EMBD/2 + 4;
    constexpr int NTILES   = N_EMBD/16;
    using tile_a = ggml_cuda_mma::tile<16, 8, half2>;
    using tile_b = ggml_cuda_mma::tile< 8, 8, half2>;
    using tile_c = ggml_cuda_mma::tile<16, 8, float>;

    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     tid    = warp*WARP_SIZE + lane;
    const int64_t token0 = (int64_t) blockIdx.y*LIGHTNING_INDEXER_FEW_TOKENS;
    const int64_t key0   = (int64_t) blockIdx.x*LIGHTNING_INDEXER_FEW_KEYS;

    int n_max = 0;
#pragma unroll
    for (int t = 0; t < LIGHTNING_INDEXER_FEW_TOKENS; ++t) {
        n_max = max(n_max, token0 + t < n_batch ? lens[token0 + t] : 0);
    }
    const int64_t key1 = min(min((int64_t) n_max, n_kv), key0 + LIGHTNING_INDEXER_FEW_KEYS);
    if (key0 >= key1) {
        return;
    }

    __shared__ __align__(16) half2 rows[NROWS*STRIDE];

    // the rows of the query tile are in the same order as above
    tile_a q[NTILES];
#pragma unroll
    for (int i = tid; i < 16*(N_EMBD/4); i += NTHREADS) {
        const int     r = i/(N_EMBD/4);
        const int     c = i%(N_EMBD/4);
        const int64_t t = min(token0 + r%8/2, n_batch - 1);
        const int     h = r%2 + r/8*2;
        const float4  v = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + c*sizeof(float4));
        rows[r*STRIDE + 2*c + 0] = __floats2half2_rn(v.x, v.y);
        rows[r*STRIDE + 2*c + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
#pragma unroll
    for (int d = 0; d < NTILES; ++d) {
        ggml_cuda_mma::load_ldmatrix(q[d], rows + 8*d, STRIDE);
    }
    __syncthreads();

    const int     b     = lane/4%2; // heads b and b + 2
    const int64_t token = token0 + lane/8;
    int    n_visible = 0;
    float2 w         = make_float2(0.0f, 0.0f);
    if (token < n_batch) {
        const float * wt = (const float *) ((const char *) W + token*nbw1);
        w         = make_float2(wt[b], wt[b + 2]);
        n_visible = min((int64_t) lens[token], n_kv);
    }

    for (int64_t key = key0; key < key1; key += NROWS) {
#pragma unroll
        for (int i = tid; i < NROWS*(N_EMBD/8); i += NTHREADS) {
            const int    r   = i/(N_EMBD/8);
            const int    c   = i%(N_EMBD/8);
            const char * row = K + min(key + r, n_kv - 1)*nbk2;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                *(float4 *) (rows + r*STRIDE + 4*c) = ((const float4 *) row)[c];
            } else {
                static_assert(TYPE_K == GGML_TYPE_Q8_0, "bad type");
                __align__(16) half2 v[4];
                q8_0_to_halves<half, 8>(row, v, 8*c);
                *(float4 *) (rows + r*STRIDE + 4*c) = *(const float4 *) v;
            }
        }
        __syncthreads();

        tile_c s[2];
#pragma unroll
        for (int d = 0; d < NTILES; ++d) {
            tile_a k;
            ggml_cuda_mma::load_ldmatrix(k, rows + 16*warp*STRIDE + 8*d, STRIDE);
            tile_b k8[2];
            k8[0].x[0] = k.x[0];
            k8[0].x[1] = k.x[2];
            k8[1].x[0] = k.x[1];
            k8[1].x[1] = k.x[3];
            ggml_cuda_mma::mma(s[0], q[d], k8[0]);
            ggml_cuda_mma::mma(s[1], q[d], k8[1]);
        }
        float2 sum[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const float * x = s[c].x;
            sum[c].x = fmaxf(x[0], 0.0f)*w.x + fmaxf(x[2], 0.0f)*w.y;
            sum[c].y = fmaxf(x[1], 0.0f)*w.x + fmaxf(x[3], 0.0f)*w.y;
        }
        float2       mine  = b == 0 ? sum[0] : sum[1];
        const float2 other = b == 0 ? sum[1] : sum[0];
        mine.x += __shfl_xor_sync(0xffffffff, other.x, 4);
        mine.y += __shfl_xor_sync(0xffffffff, other.y, 4);

        const int64_t i   = key + 16*warp + 8*b + 2*(lane%4);
        float       * out = dst + token*n_kv + i;
        if (i + 1 < n_visible) {
            *(float2 *) out = mine;
        } else if (i < n_visible) {
            *out = mine.x;
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, K, W, lens, dst, n_batch, n_kv, nbq1, nbq2, nbk2, nbw1);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// same order as in top-k.cu
static __device__ __forceinline__ uint32_t lightning_indexer_order(const float score) {
    const uint32_t bits = __float_as_uint(score);
    return bits ^ ((uint32_t) ((int32_t) bits >> 31) | 0x80000000u);
}

static __device__ __forceinline__ int lightning_indexer_block_sum(int x, int * warp_sums, const int nwarps) {
    x = warp_reduce_sum(x);
    if (threadIdx.x%WARP_SIZE == 0) {
        warp_sums[threadIdx.x/WARP_SIZE] = x;
    }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        sum += warp_sums[w];
    }
    __syncthreads();
    return sum;
}

// one block per token: the keys with the n_top_k best scores in increasing order, the first keys win between equal scores, like in top-k.cu
// a sample gives a limit that some more keys than n_top_k reach, one read of the scores collects these keys, and the list is made of them
// if the limit does not fit, a radix search over all scores finds the last of the best ones
// NSAMPLE: loads of 4 scores per thread for the sample
template <int NTHREADS, int NSAMPLE>
__launch_bounds__(NTHREADS)
static __global__ void lightning_indexer_lists_kernel(
        const float * scores, const int32_t * lens, int32_t * lists, int32_t * counts, const int64_t n_kv, const int32_t n_top_k) {
    constexpr int NWARPS = NTHREADS / WARP_SIZE;
    constexpr int NLOAD  = 8;                  // loads of 4 scores per thread and pass
    constexpr int NCOLS  = 4*NLOAD*NTHREADS;   // scores per pass
    static_assert(NTHREADS == 256, "a thread per bin");

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row  = blockIdx.x;

    const float4 * src  = (const float4 *) (scores + row*n_kv);
    int32_t      * list = lists + (int64_t) row*n_top_k;
    const int32_t  n    = min((int64_t) lens[row], n_kv);

    if (n <= n_top_k) {
        for (int i = tid; i < n_top_k; i += NTHREADS) {
            list[i] = i < n ? i : -1;
        }
        if (tid == 0) {
            counts[row] = n;
        }
        return;
    }

    __shared__ int bins[NTHREADS];
    __shared__ int warp_sums[NWARPS];
    __shared__ int found[2];
    __shared__ __align__(8) uint8_t flags[NLOAD*NTHREADS];

    constexpr int NKEEP = 20; // collected keys per thread
    __shared__ int32_t  keep_key  [NKEEP*NTHREADS];
    __shared__ uint32_t keep_order[NKEEP*NTHREADS];

    if (n_top_k <= NKEEP*NTHREADS/2) {
        uint32_t at_least = 0;
        if (n > NKEEP*NTHREADS) {
            uint32_t o[4*NSAMPLE];
#pragma unroll
            for (int l = 0; l < NSAMPLE; ++l) {
                const float4 v = src[(int64_t) (l*NTHREADS + tid)*(n/4)/(NSAMPLE*NTHREADS)];
                o[4*l + 0] = lightning_indexer_order(v.x);
                o[4*l + 1] = lightning_indexer_order(v.y);
                o[4*l + 2] = lightning_indexer_order(v.z);
                o[4*l + 3] = lightning_indexer_order(v.w);
            }
            // between n_top_k and the 2.5 times as many keys that fit, with the same distance to both in standard deviations
            const int want = (int) (1.58f*n_top_k*(4*NSAMPLE*NTHREADS)/n) + 1;
            for (int bit = 31; bit >= 8; --bit) {
                const uint32_t trial = at_least | 1u << bit;
                int c = 0;
#pragma unroll
                for (int l = 0; l < 4*NSAMPLE; ++l) {
                    c += o[l] >= trial;
                }
                at_least = lightning_indexer_block_sum(c, warp_sums, NWARPS) >= want ? trial : at_least;
            }
        }

        int n_keep = 0;
        for (int i0 = 0; i0 < n && n_keep <= NKEEP*NTHREADS; i0 += NCOLS) {
            float4 v[NLOAD];
#pragma unroll
            for (int l = 0; l < NLOAD; ++l) {
                const int i = i0 + 4*(l*NTHREADS + tid);
                v[l] = i < n ? src[i/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int l = 0; l < NLOAD; ++l) {
                const int   i    = i0 + 4*(l*NTHREADS + tid);
                const float x[4] = {v[l].x, v[l].y, v[l].z, v[l].w};
                uint32_t bits = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bits |= (uint32_t) (i + c < n && lightning_indexer_order(x[c]) >= at_least) << c;
                }
                flags[l*NTHREADS + tid] = bits;
            }
            __syncthreads();

            // from here on a thread has 4*NLOAD neighbours
            uint64_t f = *(const uint64_t *) (flags + tid*NLOAD);
            const int cnt  = __popcll(f);
            const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(cnt);
            if (lane == WARP_SIZE - 1) {
                warp_sums[warp] = incl;
            }
            __syncthreads();
            int at = n_keep + incl - cnt;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const int c = warp_sums[w];
                at     += w < warp ? c : 0;
                n_keep += c;
            }
            while (f != 0) {
                const int bit = __ffsll((unsigned long long) f) - 1;
                f &= f - 1;
                if (at < NKEEP*NTHREADS) {
                    const int i = i0 + 4*(tid*NLOAD + bit/8) + bit%8;
                    keep_key  [at] = i;
                    keep_order[at] = lightning_indexer_order(((const float *) src)[i]);
                }
                at++;
            }
            __syncthreads();
        }

        if (n_keep >= n_top_k && n_keep <= NKEEP*NTHREADS) {
            uint32_t o[NKEEP]; // 0: no key
#pragma unroll
            for (int j = 0; j < NKEEP; ++j) {
                const int i = tid*NKEEP + j;
                o[j] = i < n_keep ? max(keep_order[i], 1u) : 0;
            }
            uint32_t last = 0; // the order of the last of the best scores
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t trial = last | 1u << bit;
                int c = 0;
#pragma unroll
                for (int j = 0; j < NKEEP; ++j) {
                    c += o[j] >= trial;
                }
                last = lightning_indexer_block_sum(c, warp_sums, NWARPS) >= n_top_k ? trial : last;
            }
            int cnt = 0; // above, equal
#pragma unroll
            for (int j = 0; j < NKEEP; ++j) {
                cnt += (int) (o[j] > last) + ((int) (o[j] == last) << 16);
            }
            const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(cnt);
            if (lane == WARP_SIZE - 1) {
                warp_sums[warp] = incl;
            }
            __syncthreads();
            int before = incl - cnt;
            int total  = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const int c = warp_sums[w];
                before += w < warp ? c : 0;
                total  += c;
            }
            const int rank = n_top_k - (total & 0xffff); // how many of the keys with an equal score
            int a = before & 0xffff;
            int e = before >> 16;
#pragma unroll
            for (int j = 0; j < NKEEP; ++j) {
                if (o[j] > last) {
                    list[a + min(e, rank)] = keep_key[tid*NKEEP + j];
                    a++;
                } else if (o[j] == last) {
                    if (e < rank) {
                        list[a + e] = keep_key[tid*NKEEP + j];
                    }
                    e++;
                }
            }
            if (tid == 0) {
                counts[row] = n_top_k;
            }
            return;
        }
        __syncthreads();
    }

    uint32_t limit = 0;       // the order of the last of the best scores
    int      rank  = n_top_k; // how many of the scores with the prefix that is known belong to them
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t known = shift == 24 ? 0 : 0xffffffffu << (shift + 8);

        bins[tid] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < n; i0 += NCOLS) {
            float4 v[NLOAD];
#pragma unroll
            for (int l = 0; l < NLOAD; ++l) {
                const int i = i0 + 4*(l*NTHREADS + tid);
                v[l] = i < n ? src[i/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int l = 0; l < NLOAD; ++l) {
                const int   i    = i0 + 4*(l*NTHREADS + tid);
                const float x[4] = {v[l].x, v[l].y, v[l].z, v[l].w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t o = lightning_indexer_order(x[c]);
                    if (i + c < n && (o & known) == limit) {
                        atomicAdd(&bins[(o >> shift) & 0xff], 1);
                    }
                }
            }
        }
        __syncthreads();

        // thread tid adds the bins above bin 255 - tid
        const int n_bin = bins[NTHREADS - 1 - tid];
        const int incl  = warp_prefix_inclusive_sum<int, WARP_SIZE>(n_bin);
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        int above = incl - n_bin;
        for (int w = 0; w < warp; ++w) {
            above += warp_sums[w];
        }
        if (above < rank && rank <= above + n_bin) {
            found[0] = NTHREADS - 1 - tid;
            found[1] = rank - above;
        }
        __syncthreads();
        limit |= (uint32_t) found[0] << shift;
        rank   = found[1];
    }

    int n_above = 0;
    int n_equal = 0;
    for (int i0 = 0; i0 < n; i0 += NCOLS) {
        float4 v[NLOAD];
#pragma unroll
        for (int l = 0; l < NLOAD; ++l) {
            const int i = i0 + 4*(l*NTHREADS + tid);
            v[l] = i < n ? src[i/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int l = 0; l < NLOAD; ++l) {
            const int   i    = i0 + 4*(l*NTHREADS + tid);
            const float x[4] = {v[l].x, v[l].y, v[l].z, v[l].w};
            uint32_t bits = 0; // two per score: above the limit, equal to it
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t o = lightning_indexer_order(x[c]);
                bits |= (i + c < n ? (uint32_t) (o > limit) | (uint32_t) (o == limit) << 1 : 0u) << 2*c;
            }
            flags[l*NTHREADS + tid] = bits;
        }
        __syncthreads();

        // from here on a thread has 4*NLOAD neighbours
        uint64_t f = *(const uint64_t *) (flags + tid*NLOAD);
        const int cnt  = __popcll(f & 0x5555555555555555ull) | __popcll(f & 0xaaaaaaaaaaaaaaaaull) << 16;
        const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(cnt);
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        int before = incl - cnt;
        int total  = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const int c = warp_sums[w];
            before += w < warp ? c : 0;
            total  += c;
        }
        int a = n_above + (before & 0xffff);
        int e = n_equal + (before >> 16);
        while (f != 0) {
            const int b = __ffsll((unsigned long long) f) - 1;
            const int i = i0 + 4*NLOAD*tid + b/2;
            f &= f - 1;
            if (b & 1) {
                if (e < rank) {
                    list[a + e] = i;
                }
                e++;
            } else {
                list[a + min(e, rank)] = i;
                a++;
            }
        }
        n_above += total & 0xffff;
        n_equal += total >> 16;
        __syncthreads();
    }
    if (tid == 0) {
        counts[row] = n_top_k;
    }
}

// the scores of as many tokens as fit are in memory at the same time, of a tile of the kernel at least
static size_t lightning_indexer_scores_size(const ggml_tensor * dst) {
    static const size_t size_max = (getenv("TIGWELD_INDEXER_MIB") ? std::max(1, atoi(getenv("TIGWELD_INDEXER_MIB"))) : 64)*1024ull*1024ull;

    const size_t row = dst->src[1]->ne[2]*sizeof(float);

    return std::max(LIGHTNING_INDEXER_TILE_TOKENS*row, std::min(size_max, GGML_PAD(dst->src[0]->ne[2], LIGHTNING_INDEXER_TILE_TOKENS)*row));
}

size_t ggml_cuda_lightning_indexer_get_alloc_size(const ggml_tensor * dst) {
    const size_t size = ggml_nbytes(dst);
    return dst->type == GGML_TYPE_I32 ? GGML_PAD(size, 128) + lightning_indexer_scores_size(dst) : size;
}

template <ggml_type TYPE_K>
static void ggml_cuda_lightning_indexer_lists(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int WARPS_PER_BLOCK  = 8;
    constexpr int K_VECS_PER_BLOCK = 64;
    constexpr int NTHREADS         = 256;

    // TIGWELD_INDEXER_MMA=0: scores with F32 queries
    static const bool use_mma = getenv("TIGWELD_INDEXER_MMA") == nullptr || atoi(getenv("TIGWELD_INDEXER_MMA")) != 0;

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int32_t n_top_k = ggml_get_op_params_i32(dst, 0);
    const int64_t n_batch = q->ne[2];
    const int64_t n_kv    = k->ne[2];
    const size_t  row     = n_kv*sizeof(float);

    // the loads of the tensor core kernel are aligned
    const int  cc  = ggml_cuda_info().devices[ctx.device].cc;
    const bool mma = use_mma && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && n_kv % 2 == 0 &&
        (uintptr_t) k->data % 16 == 0 && k->nb[2] % (TYPE_K == GGML_TYPE_F16 ? 16 : 8) == 0;

    const int64_t n_fit   = lightning_indexer_scores_size(dst)/row;
    const int64_t n_tile  = mma && n_fit >= LIGHTNING_INDEXER_MMA_TOKENS ? LIGHTNING_INDEXER_MMA_TOKENS : LIGHTNING_INDEXER_TILE_TOKENS;
    const int64_t n_slice = n_fit/n_tile*n_tile;

    const int32_t * lens   = (const int32_t *) m->data;
    int32_t       * lists  = (int32_t *) dst->data;
    int32_t       * counts = lists + n_batch*n_top_k;
    float         * scores = (float *) GGML_PAD((uintptr_t) dst->data + ggml_nbytes(dst), 128);

    for (int64_t i0 = 0; i0 < n_batch; i0 += n_slice) {
        const int64_t n = std::min(n_slice, n_batch - i0);

        const float * q_d = (const float *) ((const char *) q->data + i0*q->nb[2]);
        const float * w_d = (const float *) ((const char *) w->data + i0*w->nb[1]);

        if (mma && n <= 2*LIGHTNING_INDEXER_FEW_TOKENS) {
            const dim3 grid((n_kv + LIGHTNING_INDEXER_FEW_KEYS - 1)/LIGHTNING_INDEXER_FEW_KEYS, (n + LIGHTNING_INDEXER_FEW_TOKENS - 1)/LIGHTNING_INDEXER_FEW_TOKENS, 1);
            lightning_indexer_kernel_few_mma<TYPE_K><<<grid, dim3(WARP_SIZE, 4), 0, ctx.stream()>>>(
                q_d, (const char *) k->data, w_d, lens + i0, scores, n, n_kv, q->nb[1], q->nb[2], k->nb[2], w->nb[1]);
        } else if (mma) {
            const dim3 grid((n_kv + LIGHTNING_INDEXER_MMA_KEYS - 1)/LIGHTNING_INDEXER_MMA_KEYS, (n + LIGHTNING_INDEXER_MMA_TOKENS - 1)/LIGHTNING_INDEXER_MMA_TOKENS, 1);
            lightning_indexer_kernel_lens_mma<TYPE_K><<<grid, dim3(WARP_SIZE, 4), 0, ctx.stream()>>>(
                q_d, (const char *) k->data, w_d, lens + i0, scores, n, n_kv, q->nb[1], q->nb[2], k->nb[2], w->nb[1]);
        } else {
            const dim3 grid((n_kv + K_VECS_PER_BLOCK - 1)/K_VECS_PER_BLOCK, (n + LIGHTNING_INDEXER_TILE_TOKENS - 1)/LIGHTNING_INDEXER_TILE_TOKENS, 1);
            lightning_indexer_kernel_tile<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, TYPE_K, true>
                <<<grid, dim3(WARP_SIZE, WARPS_PER_BLOCK), 0, ctx.stream()>>>(
                    q_d, (const char *) k->data, w_d, (const half *) (lens + i0), scores,
                    1, n, n_kv,
                    row, 0, 0,
                    q->nb[1], q->nb[2], q->nb[3],
                    k->nb[1], k->nb[2], k->nb[3],
                    w->nb[1], w->nb[2], w->nb[3],
                    0, 0, 0, 1);
        }
        CUDA_CHECK(cudaGetLastError());

        // more keys need a larger sample
        const auto kernel = n_kv > 200000 ? lightning_indexer_lists_kernel<NTHREADS, 16> : lightning_indexer_lists_kernel<NTHREADS, 8>;
        kernel<<<n, NTHREADS, 0, ctx.stream()>>>(scores, lens + i0, lists + i0*n_top_k, counts + i0, n_kv, n_top_k);
        CUDA_CHECK(cudaGetLastError());
    }
}

// the mask for the intervals {first visible key, number of visible keys}
static __global__ void lightning_indexer_range_kernel(const char * range, const size_t nbr1, const size_t nbr3, half * mask, const int64_t n_kv, const int64_t n_batch) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n_kv) {
        const int2 r = *(const int2 *) (range + blockIdx.y*nbr1 + blockIdx.z*nbr3);
        mask[(blockIdx.z*n_batch + blockIdx.y)*n_kv + i] = __float2half(i >= r.x && i < (int64_t) r.x + r.y ? 0.0f : -INFINITY);
    }
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    if (dst->type == GGML_TYPE_I32) {
        switch (k->type) {
            case GGML_TYPE_F16:  ggml_cuda_lightning_indexer_lists<GGML_TYPE_F16> (ctx, dst); break;
            case GGML_TYPE_Q8_0: ggml_cuda_lightning_indexer_lists<GGML_TYPE_Q8_0>(ctx, dst); break;
            default: GGML_ABORT("fatal error");
        }
        return;
    }

    if (m->type == GGML_TYPE_I32) {
        // the kernels take a mask
        ggml_cuda_pool_alloc<half> full(ctx.pool(), k->ne[2]*m->ne[1]*m->ne[3]);
        lightning_indexer_range_kernel<<<dim3((k->ne[2] + 255)/256, m->ne[1], m->ne[3]), 256, 0, ctx.stream()>>>(
            (const char *) m->data, m->nb[1], m->nb[3], full.get(), k->ne[2], m->ne[1]);
        CUDA_CHECK(cudaGetLastError());

        ggml_tensor mask = *m;
        mask.type  = GGML_TYPE_F16;
        mask.ne[0] = k->ne[2];
        mask.nb[0] = sizeof(half);
        mask.nb[1] = mask.nb[0]*mask.ne[0];
        mask.nb[2] = mask.nb[1]*mask.ne[1];
        mask.nb[3] = mask.nb[2];
        mask.data  = full.get();

        ggml_tensor res = *dst;
        res.src[3] = &mask;
        ggml_cuda_lightning_indexer(ctx, &res);
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    if (dst->type == GGML_TYPE_I32 && (neq1 != 4 || nek2 % 4 != 0 || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0))) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

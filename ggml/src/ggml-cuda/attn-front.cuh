#pragma once

// One kernel for the front of an attention layer that selects its cells with a block index, for batches of 1 to 8 tokens:
//   index query, K, V, index key = matmuls of the input of the layer with BF16 matrices,
//   Q and K = Hadamard transform(rope(RMS norm * gamma)), V = Hadamard transform(V), K and V go to the Q8_0 cache,
//   index query = rope(RMS norm * gamma), index key: goes to the Q8_0 cache of the index,
//   pooled keys = rope(RMS norm(mean of 4 index keys) * gamma), go to the second half of the rows of the index.
// As 4 matmuls and 20 small kernels, half of the time goes to starts and ends. Here each block does its part of the matmuls,
// then each warp makes a row of a result as soon as the input of this row is complete.
// The operations and their order are the same as in the separate kernels, so the results have the same bits.

#include "common.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "hc-mix.cuh"
#include "mmvf-few.cuh"

#include <cstdint>

// The rows of a matrix times the columns of y. A block has sets of nwarps warps, set i does the rows row0 + k*step.
// nwarps: warps that share a row, nc: pairs of values of a row per thread, nr: rows that a thread requests at a time
// addr(row): the first value of a row, store(row, j, v): takes the product with column j < n_cols <= nt
// s_part: [sets][nwarps][nk*nt2], nk: max. number of rows of a set
template <typename T, int nt, int nwarps, int nc, int nr, typename Addr, typename Store>
static __device__ __forceinline__ void mmvf_few_rows(const float * y, const int stride_col_y, const int n_cols, const int nrows, float * s_part, const Addr & addr, const Store & store) {
    constexpr int nt2   = mmvq_few_pow2(nt);
    constexpr int nv    = nr*nt2;
    constexpr int ng    = WARP_SIZE*nwarps; // threads that share a row
    constexpr int nsets = MMVF_FEW_THREADS/ng;
    static_assert(nv <= WARP_SIZE && nwarps <= 8);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int it   = tid % ng;
    const int row0 = blockIdx.x*nsets + tid/ng;
    const int step = gridDim.x*nsets;
    const int nk   = (nrows + step - 1)/step;

    float * part = s_part + (tid/ng)*nwarps*nk*nt2;

    mmvf_few_pair<T> w[nr][nc];
    const auto load = [&](const int i, const int k) {
        const int row = row0 + k*step;
        if (row < nrows) {
            const auto * p = addr(row);
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[i][c].load(p, c*ng + it);
            }
        } else {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[i][c] = {}; // the sums are not used
            }
        }
    };
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        load(i, i);
    }

    float2 y2[nt][nc];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            y2[j][c] = j < n_cols ? ((const float2 *) (y + j*stride_col_y))[c*ng + it] : make_float2(0.0f, 0.0f);
        }
    }

    for (int k = 0; k < nk; k += nr) {
        float v[nv];
#pragma unroll
        for (int i = 0; i < nr; ++i) {
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                float s = 0.0f;
                if (j < nt) {
#pragma unroll
                    for (int c = 0; c < nc; ++c) {
                        const float2 p = w[i][c].get();
                        ggml_cuda_mad(s, p.x, y2[j][c].x);
                        ggml_cuda_mad(s, p.y, y2[j][c].y);
                    }
                }
                v[i*nt2 + j] = s;
            }
            // the next rows are on their way while the sums are added
            if (k + nr < nk) {
                load(i, k + nr + i);
            }
        }
        mmvf_few_reduce<nv>(v, lane);
        const int i = k*nt2 + mmvf_few_sum_of(nv, lane);
        if (lane % (WARP_SIZE/nv) == 0 && i < nk*nt2) {
            part[(it/WARP_SIZE)*nk*nt2 + i] = v[0];
        }
    }

    __syncthreads();
    for (int i = it; i < nk*nt2; i += ng) {
        const int j   = i % nt2;
        const int row = row0 + (i/nt2)*step;
        if (j < n_cols && row < nrows) {
            float p[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                p[n] = n < nwarps ? part[n*nk*nt2 + i] : 0.0f;
            }
            store(row, j, mmvf_few_total(p));
        }
    }
}

static constexpr int ATTN_FRONT_EMBD   = 2048;
static constexpr int ATTN_FRONT_HEAD   = 256; // values of a head of Q, K and V
static constexpr int ATTN_FRONT_Q      = 16;  // heads of Q
static constexpr int ATTN_FRONT_KV     = 2;   // heads of K and V
static constexpr int ATTN_FRONT_IDX    = 128; // values of an index key
static constexpr int ATTN_FRONT_IDX_Q  = 4;   // heads of the index query
static constexpr int ATTN_FRONT_POOL   = 4;   // index keys of a pooled key
static constexpr int ATTN_FRONT_ROT    = 64;  // values of a row that the rope turns
static constexpr int ATTN_FRONT_WIDE   = ATTN_FRONT_HEAD*ATTN_FRONT_KV;             // rows of the matrices of K, V and the index query
static constexpr int ATTN_FRONT_ROWS   = 3*ATTN_FRONT_WIDE + ATTN_FRONT_IDX;        // rows of all 4 matrices
static constexpr int ATTN_FRONT_UNITS  = ATTN_FRONT_Q + 2*ATTN_FRONT_KV + ATTN_FRONT_IDX_Q + 1; // rows of the results per token
static constexpr int ATTN_FRONT_TOKENS = 8;   // max. batch
static constexpr int ATTN_FRONT_WARPS  = 4;   // of a block without the matmuls

static_assert(ATTN_FRONT_IDX*ATTN_FRONT_IDX_Q == ATTN_FRONT_WIDE);

struct attn_front_args {
    int             nt;         // tokens
    int             n_new;      // pooled keys
    const float   * cur;        // [embd, nt]
    const char    * w[4];       // BF16 matrices [embd, rows] of index query, K, V and index key
    float         * mm[4];      // their products [rows, nt]
    const float   * q;          // heads of Q with stride_q, tokens with stride_qt
    float         * q_out;      // [head, Q, nt]
    float         * iq_out;     // [idx, IDX_Q, nt]
    const float   * gamma_q;    // [head]
    const float   * gamma_k;
    const float   * gamma_iq;   // [idx]
    const float   * gamma_ik;
    char          * cache_i;    // Q8_0 rows [2*idx]: index key, pooled key
    char          * cache_k;    // Q8_0 rows [head*KV]
    char          * cache_v;
    const int64_t * cells_i;    // [nt] rows of the caches for the tokens
    const int64_t * cells_k;
    const int64_t * cells_v;
    const int32_t * pool_cells; // [POOL, n_new] rows of the index keys
    const int64_t * pool_dst;   // [n_new] rows for the pooled keys
    const int32_t * pos;        // [nt, 4]
    const int32_t * pool_pos;   // [n_new, 4]
    uint32_t      * arrived;    // counter of the barrier, 0 at first
    int64_t         stride_q;   // values
    int64_t         stride_qt;
    int64_t         stride_i;   // bytes
    int64_t         stride_k;
    int64_t         stride_v;
    uint64_t        rope_part;  // 2 bits per angle: which of its 4 positions a token uses
    float           theta_scale;
    float           freq_scale;
    float           attn_factor;
    float           eps_q;
    float           eps_k;
    float           eps_iq;
    float           eps_ik;
    float           pool_scale;
    float           had_k;      // scale of the Hadamard transforms
    float           had_v;
    int             n_head;     // ATTN_FRONT_HEAD and ATTN_FRONT_IDX, as divisors that the compiler does not know
    int             n_idx;
};

// volatile keeps the place of the load, the compiler would move it to the first use
static __device__ __forceinline__ float attn_front_ld(const float * p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// the sum of the squares of a row, x[i] is value 32*i + lane, in the order of rms_norm_mul_rope with a thread per 64 values or (single) per value
template <int n>
static __device__ __forceinline__ float attn_front_squares(const float (&x)[n], const bool single, const int lane) {
    if constexpr (n == 8) {
        if (single) {
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = x[i]*x[i];
            }
            mmvf_few_reduce<8>(v, lane);
            float s = v[0];
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 8);
            s += __shfl_xor_sync(0xffffffff, s, 16);
            return s;
        }
    }
    float v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float s = x[k]*x[k];
#pragma unroll
        for (int i = k + 2; i < n; i += 2) {
            s = fmaf(x[i], x[i], s);
        }
        v[k] = s;
    }
    mmvf_few_reduce<2>(v, lane);
    return v[0] + __shfl_xor_sync(0xffffffff, v[0], 16);
}

// cosine and sine for the values i and i + ROT/2 of a row, pos: the positions of token t of nt
static __device__ __forceinline__ float2 attn_front_angle(const attn_front_args & a, const int32_t * pos, const int nt, const int t, const int i) {
    const int   part       = (a.rope_part >> 2*i) & 3;
    const float theta_base = pos[part*nt + t]*powf(a.theta_scale, (float) i);
    const float theta      = a.freq_scale*theta_base;
    return make_float2(cosf(theta)*a.attn_factor, sinf(theta)*a.attn_factor);
}

static __device__ __forceinline__ float attn_front_turn0(const float x0, const float x1, const float2 r) {
    return x0*r.x - x1*r.y;
}

static __device__ __forceinline__ float attn_front_turn1(const float x0, const float x1, const float2 r) {
    return x0*r.y + x1*r.x;
}

// 32 values as a Q8_0 block, as quantize_f32_q8_0_block
static __device__ __forceinline__ void attn_front_store_q8(char * block, const float v, const int lane) {
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / ((1 << 7) - 1);
    const float id   = d ? 1.0f/d : 0.0f;

    block_q8_0 * y = (block_q8_0 *) block;
    y->qs[lane] = roundf(v*id);
    if (lane == 0) {
        y->d = __float2half(d);
    }
}

// a head of Q, K or V
static __device__ __forceinline__ void attn_front_head(const attn_front_args & a, const int h, const int t, const int lane) {
    const bool is_q = h < ATTN_FRONT_Q;
    const bool is_v = h >= ATTN_FRONT_Q + ATTN_FRONT_KV;
    const int  ih   = is_q ? h : is_v ? h - ATTN_FRONT_Q - ATTN_FRONT_KV : h - ATTN_FRONT_Q;

    const float * src   = is_q ? a.q + t*a.stride_qt + ih*a.stride_q : a.mm[is_v ? 2 : 1] + t*ATTN_FRONT_WIDE + ih*ATTN_FRONT_HEAD;
    const float * gamma = is_q ? a.gamma_q : a.gamma_k;
    float x[8];
    float m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = attn_front_ld(src   + i*WARP_SIZE + lane);
        m[i] = attn_front_ld(gamma + i*WARP_SIZE + lane);
    }

    if (!is_v) {
        const float scale = rsqrtf(attn_front_squares(x, a.nt == 1, lane)/a.n_head + (is_q ? a.eps_q : a.eps_k));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = scale*x[i]*m[i];
        }
        const float2 r  = attn_front_angle(a, a.pos, a.nt, t, lane);
        const float  x0 = x[0];
        const float  x1 = x[1];
        x[0] = attn_front_turn0(x0, x1, r);
        x[1] = attn_front_turn1(x0, x1, r);
    }

    // as fwht_cuda, V has rows of 64 values
    const float had = is_v ? a.had_v : a.had_k;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = x[i]*had;
    }
#pragma unroll
    for (int b = 1; b < WARP_SIZE; b *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val  = x[i];
            const float val2 = __shfl_xor_sync(0xffffffff, val, b);
            x[i] = (lane & b) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
        if (step == 1 || !is_v) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & step) == 0) {
                    const float u = x[i];
                    const float v = x[i + step];
                    x[i]        = u + v;
                    x[i + step] = u - v;
                }
            }
        }
    }

    if (is_q) {
        float * dst = a.q_out + (t*ATTN_FRONT_Q + ih)*ATTN_FRONT_HEAD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i*WARP_SIZE + lane] = x[i];
        }
    } else {
        char * dst = (is_v ? a.cache_v + a.cells_v[t]*a.stride_v : a.cache_k + a.cells_k[t]*a.stride_k) + ih*(ATTN_FRONT_HEAD/QK8_0)*sizeof(block_q8_0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            attn_front_store_q8(dst + i*sizeof(block_q8_0), x[i], lane);
        }
    }
}

// a head of the index query
static __device__ __forceinline__ void attn_front_index_query(const attn_front_args & a, const int h, const int t, const int lane) {
    const int row = t*ATTN_FRONT_IDX_Q + h;
    float x[4];
    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = attn_front_ld(a.mm[0] + row*ATTN_FRONT_IDX + i*WARP_SIZE + lane);
        m[i] = attn_front_ld(a.gamma_iq + i*WARP_SIZE + lane);
    }
    const float scale = rsqrtf(attn_front_squares(x, false, lane)/a.n_idx + a.eps_iq);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = scale*x[i]*m[i];
    }
    const float2 r  = attn_front_angle(a, a.pos, a.nt, t, lane);
    const float  x0 = x[0];
    const float  x1 = x[1];
    x[0] = attn_front_turn0(x0, x1, r);
    x[1] = attn_front_turn1(x0, x1, r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a.iq_out[row*ATTN_FRONT_IDX + i*WARP_SIZE + lane] = x[i];
    }
}

static constexpr int ATTN_FRONT_KEY_BYTES = ATTN_FRONT_IDX/QK8_0*sizeof(block_q8_0);

// the index key of a token, the other half of its row gets zeros
static __device__ __forceinline__ void attn_front_index_key(const attn_front_args & a, const int t, const int lane) {
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = attn_front_ld(a.mm[3] + t*ATTN_FRONT_IDX + i*WARP_SIZE + lane);
    }
    const int64_t cell = a.cells_i[t];
    char * dst = a.cache_i + cell*a.stride_i;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        attn_front_store_q8(dst + i*sizeof(block_q8_0), x[i], lane);
    }
    // or a pooled key of this batch, another warp writes it
    bool pooled = false;
    for (int j = 0; j < a.n_new; ++j) {
        pooled |= a.pool_dst[j] == cell;
    }
    if (!pooled) {
        for (int i = lane; i < ATTN_FRONT_KEY_BYTES/4; i += WARP_SIZE) {
            ((uint32_t *) (dst + ATTN_FRONT_KEY_BYTES))[i] = 0;
        }
    }
}

// a pooled key, a lane has 4 values side by side
static __device__ __forceinline__ void attn_front_pooled_key(const attn_front_args & a, const int j, const int lane) {
    const int ib = lane / 8;
    const int iq = lane % 8 * 2;

    float s[4];
    for (int k = 0; k < ATTN_FRONT_POOL; ++k) {
        const int cell = a.pool_cells[j*ATTN_FRONT_POOL + k];
        int t = -1;
        for (int i = 0; i < a.nt; ++i) {
            t = a.cells_i[i] == cell ? i : t;
        }
        int   q[4];
        float d;
        if (t >= 0) {
            // a key of this batch: what attn_front_index_key writes
            const float4 x  = ((const float4 *) (a.mm[3] + t*ATTN_FRONT_IDX))[lane];
            const float  df = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)))) / ((1 << 7) - 1);
            const float  id = df ? 1.0f/df : 0.0f;
            q[0] = roundf(x.x*id);
            q[1] = roundf(x.y*id);
            q[2] = roundf(x.z*id);
            q[3] = roundf(x.w*id);
            d = __half2float(__float2half(df));
        } else {
            const block_q8_0 & b  = ((const block_q8_0 *) (a.cache_i + cell*a.stride_i))[ib];
            const char2      * qs = (const char2 *) b.qs + iq; // a block starts at an even address
            q[0] = (signed char) qs[0].x;
            q[1] = (signed char) qs[0].y;
            q[2] = (signed char) qs[1].x;
            q[3] = (signed char) qs[1].y;
            d = __half2float(b.d);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = (float) q[i]*d;
            s[i] = k == 0 ? v : s[i] + v;
        }
    }

    const float4 m   = ((const float4 *) a.gamma_ik)[lane];
    const float  g[4] = { m.x, m.y, m.z, m.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = a.pool_scale*s[i];
    }
    float sum = 0.0f;
    sum += s[0]*s[0] + s[1]*s[1] + s[2]*s[2] + s[3]*s[3];
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(sum/a.n_idx + a.eps_ik);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = scale*s[i];
        s[i] *= g[i];
        // values 0 to 31 are turned with values 32 to 63
        const float other = __shfl_xor_sync(0xffffffff, s[i], 8);
        if (lane < ATTN_FRONT_ROT/4) {
            const float2 r = attn_front_angle(a, a.pool_pos, a.n_new, j, lane % 8 * 4 + i);
            s[i] = lane < 8 ? attn_front_turn0(s[i], other, r) : attn_front_turn1(other, s[i], r);
        }
        amax = fmaxf(amax, fabsf(s[i]));
    }

    const float d  = warp_reduce_max<8>(amax) / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;
    block_q8_0 & b  = ((block_q8_0 *) (a.cache_i + a.pool_dst[j]*a.stride_i + ATTN_FRONT_KEY_BYTES))[ib];
    char2      * qs = (char2 *) b.qs + iq;
    qs[0] = make_char2((int) roundf(s[0]*id), (int) roundf(s[1]*id));
    qs[1] = make_char2((int) roundf(s[2]*id), (int) roundf(s[3]*id));
    if (lane % 8 == 0) {
        b.d = __float2half(d);
    }
}

// nt: max. number of tokens, 0: separate kernels did the matmuls before
template <int nt>
__launch_bounds__(nt > 0 ? MMVF_FEW_THREADS : ATTN_FRONT_WARPS*WARP_SIZE, 1)
static __global__ void attn_front(const attn_front_args a) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    if constexpr (nt > 0) {
        extern __shared__ float s_part[];
        // rows that a thread requests at a time: as many as the reduction of the sums allows
        constexpr int nr = nt > 4 ? 2 : 8;
        mmvf_few_rows<nv_bfloat16, nt, 8, ATTN_FRONT_EMBD/(2*8*WARP_SIZE), nr>(a.cur, ATTN_FRONT_EMBD, nt > 4 ? a.nt : nt, ATTN_FRONT_ROWS, s_part,
            [&](const int row) { return a.w[row / ATTN_FRONT_WIDE] + (size_t) (row % ATTN_FRONT_WIDE)*(ATTN_FRONT_EMBD*sizeof(nv_bfloat16)); },
            [&](const int row, const int j, const float v) {
                const int i = row / ATTN_FRONT_WIDE;
                a.mm[i][j*(i == 3 ? ATTN_FRONT_IDX : ATTN_FRONT_WIDE) + row % ATTN_FRONT_WIDE] = v;
            });
        __syncthreads();
        if (threadIdx.x == 0) {
            hc_mix_arrive(a.arrived, blockIdx.x, gridDim.x);
        }
    }

    // the heads of Q come first, they do not need the matmuls
    bool wait = nt > 0;
    for (int u = warp*gridDim.x + blockIdx.x; u < a.nt*ATTN_FRONT_UNITS + a.n_new; u += blockDim.x/WARP_SIZE*gridDim.x) {
        const int h = u / a.nt;
        const int t = u % a.nt;
        if (wait && h >= ATTN_FRONT_Q) {
            hc_mix_wait(a.arrived, 1);
            wait = false;
        }
        constexpr int h_iq = ATTN_FRONT_Q + 2*ATTN_FRONT_KV;
        if (h < h_iq) {
            attn_front_head(a, h, t, lane);
        } else if (h < h_iq + ATTN_FRONT_IDX_Q) {
            attn_front_index_query(a, h - h_iq, t, lane);
        } else if (h < ATTN_FRONT_UNITS) {
            attn_front_index_key(a, t, lane);
        } else {
            attn_front_pooled_key(a, u - a.nt*ATTN_FRONT_UNITS, lane);
        }
    }

    if constexpr (nt > 0) {
        // a second arrival of all blocks sets the counter back to 0, the first one has to be complete before
        __syncthreads();
        if (threadIdx.x == 0) {
            hc_mix_wait(a.arrived, 1);
            hc_mix_arrive(a.arrived, blockIdx.x, gridDim.x);
        }
    }
}

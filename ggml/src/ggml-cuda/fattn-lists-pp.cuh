#pragma once

#include "common.cuh"

#include <cfloat>

// Attention of many tokens over lists of rows: 16 Q heads, one K/V head of 256 values in Q8_0, each token has its own rows.
// 1. lists_pp_pack:   the rows of K and V in the order in which the registers of a warp need them
// 2. lists_pp_scores: a warp has a token and writes the weights of its rows, as halves relative to the largest score so far
// 3. lists_pp_values: a warp has a token and adds its rows of V
// No shared memory and no barriers: the loads for the next rows run while the matrix units work on the rows before.

static constexpr int LISTS_PP_D      = 256;
static constexpr int LISTS_PP_HEADS  = 16;
static constexpr int LISTS_PP_SCALES = LISTS_PP_D/32;
static constexpr int LISTS_PP_STEP   = 8;                 // rows of a matrix instruction
static constexpr int LISTS_PP_GROUP  = 4*LISTS_PP_STEP;   // rows with the same largest score

static constexpr float LISTS_PP_LOG2E = 1.4426950408889634f;
static constexpr float LISTS_PP_EXP   = 10.0f;            // the largest weight is 2^10, so that small ones keep their bits as halves

// for each token
struct lists_pp_weights {
    static __host__ __device__ constexpr int n_groups(const int n_top) {
        return (n_top + LISTS_PP_GROUP - 1)/LISTS_PP_GROUP;
    }
    static __host__ __device__ constexpr size_t size_p(const int n_top) {     // weights: [group][2][lane]
        return (size_t) n_groups(n_top)*2*WARP_SIZE*sizeof(uint4);
    }
    static __host__ __device__ constexpr size_t size_max(const int n_top) {   // largest score so far: [group][8], heads i and i + 8
        return (size_t) n_groups(n_top)*8*sizeof(float2);
    }
    static __host__ __device__ constexpr size_t size_end() {                  // [8]: largest score and 1/sum of the heads i and i + 8
        return 8*sizeof(float4);
    }
    static constexpr size_t size(const int n_top) {
        return size_p(n_top) + size_max(n_top) + size_end();
    }
};

// ptxas does not move an instruction over it
static __device__ __forceinline__ void lists_pp_wall() {
    asm volatile("pmevent 0;");
}

static __device__ __forceinline__ void lists_pp_mma(float * d, const uint32_t a0, const uint32_t a1, const uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b));
}

// without .ftz: small weights are subnormal halves
static __device__ __forceinline__ uint32_t lists_pp_mul(const uint32_t a, const uint32_t b) {
    uint32_t r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static __device__ __forceinline__ uint32_t lists_pp_halves(const float x, const float y) {
    const half2 r = make_half2(__float2half(x), __float2half(y));
    return *(const uint32_t *) &r;
}

// two bytes x + 128 -> two halves x: 0x6400 is 1024 as a half, its lowest bits count in ones
static __device__ __forceinline__ uint32_t lists_pp_values_of(const uint32_t bytes, const uint32_t select) {
    const uint32_t x = __byte_perm(bytes, 0x64646464, select);
    uint32_t r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(0xe480e480)); // -1152
    return r;
}

static constexpr int    LISTS_PP_PACK_ROWS = 64; // of a block
static constexpr size_t LISTS_PP_ROW_SIZE  = LISTS_PP_D + LISTS_PP_SCALES*sizeof(half);

// K: the lanes 4*i to 4*i + 3 have the row i of a step, V: the lanes i, i + 4, ... have the rows 2*i and 2*i + 1
// rows: the rows to take, sums: how many they are, null for all
template <bool is_V>
static __global__ void lists_pp_pack(const char * GGML_CUDA_RESTRICT x, uint8_t * GGML_CUDA_RESTRICT q, half * GGML_CUDA_RESTRICT s, const int64_t stride, const int n_rows,
        const int32_t * GGML_CUDA_RESTRICT rows, const int32_t * GGML_CUDA_RESTRICT sums, const int n_sums) {
    int n = rows == nullptr ? n_rows : 0;
    for (int i = 0; i < n_sums; ++i) {
        n += sums[i];
    }
    const int last = min(min(n, n_rows), (int) (blockIdx.x + 1)*LISTS_PP_PACK_ROWS);
    const int part = threadIdx.x; // of 16
    for (int row = blockIdx.x*LISTS_PP_PACK_ROWS + threadIdx.y; row < last; row += blockDim.y) {
        const char * src = x + (rows == nullptr ? row : rows[row])*stride;
        uint32_t w[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int at = is_V ? part/8*128 + 8*i + part % 8 : part/4*64 + i/2*8 + part % 4*2 + i % 2;
            const uint8_t v = src[at/32*sizeof(block_q8_0) + sizeof(ggml_half) + at % 32] + 128;
            w[i/4] |= (uint32_t) v << (8*(i % 4));
        }
        *(uint4 *) (q + (int64_t) row*LISTS_PP_D + 16*part) = make_uint4(w[0], w[1], w[2], w[3]);
        if (part < LISTS_PP_SCALES) {
            s[(int64_t) row*LISTS_PP_SCALES + part] = *(const half *) (src + part*sizeof(block_q8_0));
        }
    }
}

struct lists_pp_params {
    const float   * Q;        // [head][token][256]
    int64_t         stride_t; // in floats
    int64_t         stride_h;
    float           scale;
    const uint8_t * Kq;
    const half    * Ks;
    const uint8_t * Vq;
    const half    * Vs;
    const int32_t * lists;    // [token][n_top]
    const int32_t * counts;
    const int32_t * skip;     // the tokens with a value other than 0 are left out
    int             n_top;
    int             token0;   // token of the first block
    uint4         * p;
    float2        * p_max;
    float4        * p_end;
    float         * dst;      // [token][head][256]
};

static __global__ void lists_pp_scores(const lists_pp_params par) {
    if (par.skip != nullptr && par.skip[par.token0 + blockIdx.x]) {
        return;
    }
    const int lane = threadIdx.x;
    const int row  = lane >> 2;
    const int pair = lane & 3;
    const int t    = par.token0 + blockIdx.x;

    const int32_t * GGML_CUDA_RESTRICT list = par.lists + (int64_t) t*par.n_top;
    const int n        = par.counts[t];
    const int last     = max(n, 1) - 1;
    const int n_groups = lists_pp_weights::n_groups(n);
    const int n_mem    = lists_pp_weights::n_groups(par.n_top);
    uint4  * GGML_CUDA_RESTRICT p     = par.p     + (int64_t) blockIdx.x*n_mem*2*WARP_SIZE + lane;
    float2 * GGML_CUDA_RESTRICT p_max = par.p_max + (int64_t) blockIdx.x*n_mem*8 + row;

    uint32_t q[LISTS_PP_D/8][2];
#pragma unroll
    for (int k = 0; k < LISTS_PP_D/8; ++k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 v = *(const float2 *) (par.Q + (row + 8*h)*par.stride_h + t*par.stride_t + 8*k + 2*pair);
            q[k][h] = lists_pp_halves(v.x*par.scale, v.y*par.scale);
        }
    }

    uint4 k_q[2][4]; // values of a row
    uint4 k_s[2];    // and its scales
    int   at[2];
    const auto load_at = [&](const int i) {
        at[i % 2] = list[min(i*LISTS_PP_STEP + row, last)];
    };
    const auto load_row = [&](const int i, const int b) {
        const int64_t  r   = at[b];
        const uint4  * src = (const uint4 *) (par.Kq + r*LISTS_PP_D) + pair;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            k_q[b][l] = src[4*l];
        }
        k_s[b] = *(const uint4 *) (par.Ks + r*LISTS_PP_SCALES);
    };
    at[0] = list[min(row, last)];
    at[1] = list[min(LISTS_PP_STEP + row, last)];
    load_row(0, 0);
    lists_pp_wall();

    float top[2] = { -FLT_MAX/2, -FLT_MAX/2 };
    float sum[2] = { 0.0f, 0.0f };

    for (int g = 0; g < n_groups; ++g) {
        float c[4][4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int step = 4*g + l;
            // the next rows
            load_row(step + 1, (l + 1) % 2);
            at[l % 2] = list[min((step + 2)*LISTS_PP_STEP + row, last)];
            lists_pp_wall();

            c[l][0] = c[l][1] = c[l][2] = c[l][3] = 0.0f;
            const uint32_t * w = (const uint32_t *) k_q[l % 2];
            const uint32_t * s = (const uint32_t *) &k_s[l % 2];
#pragma unroll
            for (int k = 0; k < LISTS_PP_D/8; ++k) {
                const uint32_t s2 = __byte_perm(s[k/8], 0, k/4 % 2 ? 0x3232 : 0x1010);
                const uint32_t b  = lists_pp_mul(lists_pp_values_of(w[k/2], k % 2 ? 0x4342 : 0x4140), s2);
                lists_pp_mma(c[l], q[k][0], q[k][1], b);
            }
            lists_pp_wall();
        }

        // rows behind the end of the list get no weight
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const bool valid = g*LISTS_PP_GROUP + l*LISTS_PP_STEP + 2*pair + i < n;
                c[l][i + 0] = valid ? c[l][i + 0] : -FLT_MAX;
                c[l][i + 2] = valid ? c[l][i + 2] : -FLT_MAX;
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float m = top[h];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                m = fmaxf(m, fmaxf(c[l][2*h], c[l][2*h + 1]));
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            sum[h] *= exp2f((top[h] - m)*LISTS_PP_LOG2E);
            top[h]  = m;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    c[l][2*h + i] = exp2f((c[l][2*h + i] - m)*LISTS_PP_LOG2E + LISTS_PP_EXP);
                    sum[h] += c[l][2*h + i];
                }
            }
        }
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            p[(int64_t) (2*g + l)*WARP_SIZE] = make_uint4(
                lists_pp_halves(c[2*l + 0][0], c[2*l + 0][1]), lists_pp_halves(c[2*l + 0][2], c[2*l + 0][3]),
                lists_pp_halves(c[2*l + 1][0], c[2*l + 1][1]), lists_pp_halves(c[2*l + 1][2], c[2*l + 1][3]));
        }
        if (pair == 0) {
            p_max[g*8] = make_float2(top[0], top[1]);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 1);
        sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 2);
    }
    if (pair == 0) {
        par.p_end[(int64_t) blockIdx.x*8 + row] = make_float4(top[0], top[1], sum[0] > 0.0f ? 1.0f/sum[0] : 0.0f, sum[1] > 0.0f ? 1.0f/sum[1] : 0.0f);
    }
}

static __global__ void lists_pp_values(const lists_pp_params par) {
    if (par.skip != nullptr && par.skip[par.token0 + blockIdx.x]) {
        return;
    }
    const int lane = threadIdx.x;
    const int col  = lane >> 2;
    const int pair = lane & 3;
    const int t    = par.token0 + blockIdx.x;

    const int32_t * GGML_CUDA_RESTRICT list = par.lists + (int64_t) t*par.n_top;
    const int n        = par.counts[t];
    const int last     = max(n, 1) - 1;
    const int n_groups = lists_pp_weights::n_groups(n);
    const int n_mem    = lists_pp_weights::n_groups(par.n_top);
    const uint4  * GGML_CUDA_RESTRICT p     = par.p     + (int64_t) blockIdx.x*n_mem*2*WARP_SIZE + lane;
    const float2 * GGML_CUDA_RESTRICT p_max = par.p_max + (int64_t) blockIdx.x*n_mem*8 + col;
    const float4 end = par.p_end[(int64_t) blockIdx.x*8 + col];

    float o[LISTS_PP_D/8][4];
#pragma unroll
    for (int j = 0; j < LISTS_PP_D/8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }

    uint4 v_q[2][2][2]; // [buffer][row of the pair][half of the row]
    uint4 v_s[2][2];
    int   at[2][2];
    const auto load_rows = [&](const int b) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t  r   = at[b][i];
            const uint4  * src = (const uint4 *) (par.Vq + r*LISTS_PP_D) + col;
            v_q[b][i][0] = src[0];
            v_q[b][i][1] = src[8];
            v_s[b][i]    = *(const uint4 *) (par.Vs + r*LISTS_PP_SCALES);
        }
    };
    const auto load_at = [&](const int step, const int b) {
        at[b][0] = list[min(step*LISTS_PP_STEP + 2*pair + 0, last)];
        at[b][1] = list[min(step*LISTS_PP_STEP + 2*pair + 1, last)];
    };
    load_at(0, 0);
    load_at(1, 1);
    load_rows(0);
    uint4  w_next[2] = { p[0], p[WARP_SIZE] };
    float2 m_next    = p_max[0];
    lists_pp_wall();

    for (int g = 0; g < n_groups; ++g) {
        const uint4  w[2] = { w_next[0], w_next[1] };
        const float2 m    = m_next;
        const float  f0   = exp2f((m.x - end.x)*LISTS_PP_LOG2E);
        const float  f1   = exp2f((m.y - end.y)*LISTS_PP_LOG2E);
        const uint32_t f[2] = { lists_pp_halves(f0, f0), lists_pp_halves(f1, f1) };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int step = 4*g + l;
            load_rows((l + 1) % 2);
            load_at(step + 2, l % 2);
            if (l == 2) {
                const int next = min(g + 1, n_groups - 1);
                w_next[0] = p[(int64_t) (2*next + 0)*WARP_SIZE];
                w_next[1] = p[(int64_t) (2*next + 1)*WARP_SIZE];
                m_next    = p_max[next*8];
            }
            lists_pp_wall();

            const uint32_t * wl = (const uint32_t *) &w[l/2] + 2*(l % 2);
            const uint32_t p0 = lists_pp_mul(wl[0], f[0]);
            const uint32_t p1 = lists_pp_mul(wl[1], f[1]);
            const uint32_t * s0 = (const uint32_t *) &v_s[l % 2][0];
            const uint32_t * s1 = (const uint32_t *) &v_s[l % 2][1];
            const uint32_t * x0 = (const uint32_t *) v_q[l % 2][0];
            const uint32_t * x1 = (const uint32_t *) v_q[l % 2][1];
#pragma unroll
            for (int b = 0; b < LISTS_PP_SCALES; ++b) {
                const uint32_t s  = __byte_perm(s0[b/2], s1[b/2], b % 2 ? 0x7632 : 0x5410);
                const uint32_t a0 = lists_pp_mul(p0, s);
                const uint32_t a1 = lists_pp_mul(p1, s);
                const uint32_t y0 = __byte_perm(x0[b], x1[b], 0x5140);
                const uint32_t y1 = __byte_perm(x0[b], x1[b], 0x7362);
                lists_pp_mma(o[4*b + 0], a0, a1, lists_pp_values_of(y0, 0x4140));
                lists_pp_mma(o[4*b + 1], a0, a1, lists_pp_values_of(y0, 0x4342));
                lists_pp_mma(o[4*b + 2], a0, a1, lists_pp_values_of(y1, 0x4140));
                lists_pp_mma(o[4*b + 3], a0, a1, lists_pp_values_of(y1, 0x4342));
            }
            lists_pp_wall();
        }
    }

    float * GGML_CUDA_RESTRICT dst = par.dst + (int64_t) t*LISTS_PP_HEADS*LISTS_PP_D + 2*pair;
#pragma unroll
    for (int j = 0; j < LISTS_PP_D/8; ++j) {
        *(float2 *) (dst + (col + 0)*LISTS_PP_D + 8*j) = make_float2(o[j][0]*end.z, o[j][1]*end.z);
        *(float2 *) (dst + (col + 8)*LISTS_PP_D + 8*j) = make_float2(o[j][2]*end.w, o[j][3]*end.w);
    }
}

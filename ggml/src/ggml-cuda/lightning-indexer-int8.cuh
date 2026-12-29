// the scores of a few tokens with integer matmuls, for keys in Q8_0
// the bytes of the keys stay as they are. A query value is 128*hi + lo with two signed bytes: 15 bits, an FP16 number has 11
#pragma once

#include "common.cuh"

#include <cstdint>

#define LIGHTNING_INDEXER_INT8_TOKENS 4
#define LIGHTNING_INDEXER_INT8_ROWS   64 // keys of a pass

// 4 matrices of 8 rows with 16 bytes each. The lanes 8*i to 8*i + 7 have the addresses of the rows of matrix i
static __device__ __forceinline__ void lightning_indexer_int8_load(uint32_t * x, const void * p) {
#ifdef TURING_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
        : "l"(p));
#else
    GGML_UNUSED_VARS(x, p);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// c[8][8] += a[8][16] * b[8][16]^T
static __device__ __forceinline__ void lightning_indexer_int8_mma(int (&c)[2], const uint32_t a, const uint32_t b) {
#ifdef TURING_MMA_AVAILABLE
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a), "r"(b));
#else
    GGML_UNUSED_VARS(c, a, b);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// like lightning_indexer_kernel_few_mma. A block has n_keys keys, a multiple of LIGHTNING_INDEXER_INT8_ROWS
template <int NWARPS, int NBLOCKS>
__launch_bounds__(NWARPS*WARP_SIZE, NBLOCKS)
static __global__ void lightning_indexer_kernel_few_int8(
        const float * Q, const char * K, const float * W, const int32_t * lens, float * dst, int32_t * left, const int32_t n_blocks,
        const int64_t n_batch, const int64_t n_kv, const int32_t n_keys,
        const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1) {
#ifdef TURING_MMA_AVAILABLE
    constexpr int   NTHREADS = NWARPS*WARP_SIZE;
    constexpr int   NROWS    = LIGHTNING_INDEXER_INT8_ROWS;
    constexpr int   NTOKENS  = LIGHTNING_INDEXER_INT8_TOKENS;
    constexpr int   N_EMBD   = 128;
    constexpr int   STRIDE   = N_EMBD + 16;         // bytes, no bank conflicts between the rows
    constexpr int   NPART    = 4*NROWS/NTHREADS;    // blocks of 32 values of a thread per pass
    constexpr int   NQUERY   = 4*NTOKENS*N_EMBD/NTHREADS;
    constexpr float QMAX     = 127.0f*128.0f;
    static_assert(NROWS % (16*NWARPS) == 0 && NPART >= 1 && NQUERY % 4 == 0, "bad sizes");

    const int     lane   = threadIdx.x;
    const int     warp   = threadIdx.y;
    const int     tid    = warp*WARP_SIZE + lane;
    const int64_t token0 = (int64_t) blockIdx.y*NTOKENS;
    const int64_t key0   = (int64_t) blockIdx.x*n_keys;

    if (left != nullptr && key0 == 0 && tid < NTOKENS && token0 + tid < n_batch) {
        left[token0 + tid] = n_blocks; // for lightning_indexer_few_lists_kernel
    }

    int n_max = 0;
#pragma unroll
    for (int t = 0; t < NTOKENS; ++t) {
        n_max = max(n_max, token0 + t < n_batch ? lens[token0 + t] : 0);
    }
    const int64_t key1 = min(min((int64_t) n_max, n_kv), key0 + n_keys);
    if (key0 >= key1) {
        return;
    }

    // the words of the blocks of this thread. Those of the next pass are on their way while the scores of this one are computed
    uint32_t words[NPART][9];
    const auto load = [&](const int64_t key) {
#pragma unroll
        for (int j = 0; j < NPART; ++j) {
            const int        i = tid + j*NTHREADS;
            const uint32_t * p = (const uint32_t *) (K + min(key + i/4, n_kv - 1)*nbk2 + ((34*(i%4)) & ~3));
#pragma unroll
            for (int l = 0; l < 9; ++l) {
                words[j][l] = p[l];
            }
        }
    };
    load(key0);

    __shared__ __align__(16) uint8_t rows[NROWS*STRIDE];
    __shared__ __align__(16) float   scales[NROWS*4];
    __shared__ float peaks[4*NTOKENS];

    // the rows of the query are in the same order as in lightning_indexer_kernel_few_mma, a row has the threads of a part of a warp
    {
        constexpr int NEACH = NTHREADS/(4*NTOKENS);
        const int     r     = tid/NEACH;
        const int     c0    = tid%NEACH*NQUERY;
        const int64_t t     = min(token0 + r%8/2, n_batch - 1);
        const int     h     = r%2 + r/8*2;
        const char  * row   = (const char *) Q + t*nbq2 + h*nbq1;
        float v[NQUERY];
        float peak = 0.0f;
#pragma unroll
        for (int i = 0; i < NQUERY; i += 4) {
            const float4 x = *(const float4 *) (row + (c0 + i)*sizeof(float));
            v[i + 0] = x.x;
            v[i + 1] = x.y;
            v[i + 2] = x.z;
            v[i + 3] = x.w;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
#pragma unroll
        for (int i = NEACH/2; i > 0; i /= 2) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
        }
        if (c0 == 0) {
            peaks[r] = peak;
        }
        const float inv = peak > 0.0f ? QMAX/peak : 0.0f;
#pragma unroll
        for (int i = 0; i < NQUERY; i += 4) {
            uint32_t hi = 0;
            uint32_t lo = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int x = __float2int_rn(v[i + j]*inv);
                const int y = (x + 64) >> 7;
                hi |= ((uint32_t)  y          & 0xffu) << 8*j;
                lo |= ((uint32_t) (x - 128*y) & 0xffu) << 8*j;
            }
            *(uint32_t *) (rows +  r               *STRIDE + c0 + i) = hi;
            *(uint32_t *) (rows + (r + 4*NTOKENS)*STRIDE + c0 + i) = lo;
        }
    }
    __syncthreads();

    uint32_t q[2][2][N_EMBD/16]; // hi and lo, the rows 0 to 7 and 8 to 15
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int d = 0; d < N_EMBD/16; d += 4) {
            lightning_indexer_int8_load(q[i/2][i%2] + d, rows + (8*i + lane%8)*STRIDE + 16*(d + lane/8));
        }
    }

    // a lane has the query rows lane/4 and lane/4 + 8, and the keys 2*(lane%4) and 2*(lane%4) + 1 of 8
    const int     b     = lane/4%2; // heads b and b + 2
    const int64_t token = token0 + lane/8;
    int    n_visible = 0;
    float2 w         = make_float2(0.0f, 0.0f);
    if (token < n_batch) {
        const float * wt = (const float *) ((const char *) W + token*nbw1);
        w         = make_float2(wt[b]*peaks[lane/4]*(1.0f/QMAX), wt[b + 2]*peaks[lane/4 + 8]*(1.0f/QMAX));
        n_visible = min((int64_t) lens[token], n_kv);
    }
    __syncthreads();

    for (int64_t key = key0; key < key1; key += NROWS) {
        // the 34 bytes of a block begin in the first or in the second half of a word
#pragma unroll
        for (int j = 0; j < NPART; ++j) {
            const int  i    = tid + j*NTHREADS;
            const bool half2nd = i % 2 != 0;
            const int  shift   = half2nd ? 32 : 16;
            uint4 y[2];
            y[0].x = __funnelshift_rc(words[j][0], words[j][1], shift);
            y[0].y = __funnelshift_rc(words[j][1], words[j][2], shift);
            y[0].z = __funnelshift_rc(words[j][2], words[j][3], shift);
            y[0].w = __funnelshift_rc(words[j][3], words[j][4], shift);
            y[1].x = __funnelshift_rc(words[j][4], words[j][5], shift);
            y[1].y = __funnelshift_rc(words[j][5], words[j][6], shift);
            y[1].z = __funnelshift_rc(words[j][6], words[j][7], shift);
            y[1].w = __funnelshift_rc(words[j][7], words[j][8], shift);
            uint4 * out = (uint4 *) (rows + i/4*STRIDE + 32*(i%4));
            out[0] = y[0];
            out[1] = y[1];
            half d;
            *(uint16_t *) &d = (uint16_t) (words[j][0] >> (shift - 16));
            scales[i] = __half2float(d);
        }
        if (key + NROWS < key1) {
            load(key + NROWS);
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < NROWS/NWARPS; g += 16) {
            const int first = NROWS/NWARPS*warp + g;
            float2 sum[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint32_t k[N_EMBD/16];
#pragma unroll
                for (int d = 0; d < N_EMBD/16; d += 4) {
                    lightning_indexer_int8_load(k + d, rows + (first + 8*c + lane%8)*STRIDE + 16*(d + lane/8));
                }
                const float4 s0    = *(const float4 *) (scales + 4*(first + 8*c + 2*(lane%4)));
                const float4 s1    = *(const float4 *) (scales + 4*(first + 8*c + 2*(lane%4) + 1));
                const float  sx[4] = { s0.x, s0.y, s0.z, s0.w };
                const float  sy[4] = { s1.x, s1.y, s1.z, s1.w };
                float2 x[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    x[h] = make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int hi[2] = { 0, 0 };
                        int lo[2] = { 0, 0 };
                        lightning_indexer_int8_mma(hi, q[0][h][2*s + 0], k[2*s + 0]);
                        lightning_indexer_int8_mma(hi, q[0][h][2*s + 1], k[2*s + 1]);
                        lightning_indexer_int8_mma(lo, q[1][h][2*s + 0], k[2*s + 0]);
                        lightning_indexer_int8_mma(lo, q[1][h][2*s + 1], k[2*s + 1]);
                        x[h].x += sx[s]*(float) (128*hi[0] + lo[0]);
                        x[h].y += sy[s]*(float) (128*hi[1] + lo[1]);
                    }
                }
                sum[c].x = fmaxf(x[0].x, 0.0f)*w.x + fmaxf(x[1].x, 0.0f)*w.y;
                sum[c].y = fmaxf(x[0].y, 0.0f)*w.x + fmaxf(x[1].y, 0.0f)*w.y;
            }
            float2       mine  = b == 0 ? sum[0] : sum[1];
            const float2 other = b == 0 ? sum[1] : sum[0];
            mine.x += __shfl_xor_sync(0xffffffff, other.x, 4);
            mine.y += __shfl_xor_sync(0xffffffff, other.y, 4);

            const int64_t i   = key + first + 8*b + 2*(lane%4);
            float       * out = dst + token*n_kv + i;
            if (i + 1 < n_visible) {
                *(float2 *) out = mine;
            } else if (i < n_visible) {
                *out = mine.x;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, K, W, lens, dst, left, n_blocks, n_batch, n_kv, n_keys, nbq1, nbq2, nbk2, nbw1);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

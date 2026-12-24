#pragma once

// Attention of the sparse layers of qwen4exp for up to 8 tokens with a list of cells each, K and V in NVFP4, with the m16n8k8 FP16 MMA (Turing).
// A block has one token, one K/V head with its 8 Q heads, and a part of the token's list. It works in rounds of 64 cells: each warp multiplies the keys of 16 cells
// with the queries, then each warp adds up 64 of the 256 values of all these cells. The words of a phase are on the way while the phase before it runs.

#include "pp-fattn.cuh"

#ifndef FA4_STAMP
#define FA4_STAMP(i)
#endif

constexpr int FA4_D     = 256; // values per head
constexpr int FA4_HEADS = 8;   // Q heads per K/V head
constexpr int FA4_WARPS = 4;
constexpr int FA4_CELLS = 16;  // cells of a step: the keys of a warp
constexpr int FA4_BLOCK = 36;  // bytes of 64 values: 4 scales, 32 codes
constexpr int FA4_SUMS  = 4;   // float4 per lane: the sums of 64 values for 8 heads
constexpr int FA4_SCAN  = 5;   // int4 per thread of the list
constexpr int FA4_MAX_RES = FA4_SCAN*4*32*FA4_WARPS;

struct fa4_args {
    const uint8_t * q;     // F32   [256, n_heads, n_tokens]
    const uint8_t * k;     // NVFP4 [256, n_kv, n_head_kv]
    const uint8_t * v;     // NVFP4 [256, n_kv, n_head_kv]
    const uint8_t * mask;  // F16   [n_res, n_tokens], null: all listed cells are visible
    const uint8_t * rows;  // I32   [n_res, n_tokens], -1: none
    float4        * parts; // the sums of each block  [32 lanes, FA4_SUMS, FA4_WARPS, n_parts, n_head_kv*n_tokens]
    float2        * meta;  // reference and sum of the weights [8, n_parts, n_head_kv*n_tokens]
    float         * dst;   // F32   [256, 8*n_head_kv, n_tokens]
    int64_t qs1, qs2, ks1, ks2, vs1, vs2, ms1, rs1; // strides in bytes
    float   scale;
    int     n_res;
    int     n_head_kv;
};

// The 36 bytes of block b of a head begin b words behind a multiple of 16 bytes: b words, the scales, 8 words with codes.
// K: lane column lc has block lc, all of it, in 12 words. 5 places have codes in each of the 4 lanes, the other 3 are chosen. Result: the word within the block, 0 to 7
static __device__ __forceinline__ int fa4_word_k(const int i, const int lc) {
    return (i < 5 ? 4 + i : i == 5 ? (lc >= 1 ? 9 : 1) : i == 6 ? (lc >= 2 ? 10 : 2) : (lc >= 3 ? 11 : 3)) - lc - 1;
}

// group g of 16 values of a block: the bytes {scale of x, 0, scale of y, 0}
static __device__ __forceinline__ uint32_t fa4_scale_sel(const int g) {
    return 0xC480 + 0x1111*g;
}

static __device__ __forceinline__ uint4 fa4_ld4(const uint8_t * p) {
    return *(const uint4 *) p;
}

static __device__ __forceinline__ int fa4_part_begin(const int n, const int part, const int n_parts) {
    return n*part/n_parts;
}

static __global__ void __launch_bounds__(32*FA4_WARPS, 2) fa4_kernel(const fa4_args a) {
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp*32 + lane;
    const int lr    = lane >> 2;
    const int lc    = lane & 3;
    const int pair  = blockIdx.y;
    const int token = pair/a.n_head_kv;
    const int hkv   = pair - token*a.n_head_kv;

    __shared__ uint4 sh_q[8][32];                    // queries, FP16: 32 words for each lane, all warps read the same
    __shared__ uint4 sh_p[2][32][2];                 // weights, FP16: 8 words for each lane, a word has 2 cells of one head
    __shared__ float sh_m[FA4_WARPS][FA4_HEADS];
    __shared__ int   sh_n[FA4_WARPS];

    const int     * rows   = (const int *) (a.rows + token*a.rs1);
    const half    * mask   = a.mask ? (const half *) (a.mask + token*a.ms1) : nullptr;
    const uint8_t * k_lane = a.k + hkv*a.ks2 + 32*lc;
    const uint8_t * v_warp = a.v + hkv*a.vs2 + FA4_BLOCK*warp;
    const uint8_t * v_lane = v_warp + 4 + 4*lr;
    const uint32_t  ks1    = (uint32_t) a.ks1;
    const uint32_t  vs1    = (uint32_t) a.vs1;
    FA4_STAMP(0);

    // the list and the queries are read together, each instruction from few cache lines
    int4 list[FA4_SCAN];
    {
#pragma unroll
        for (int i = 0; i < FA4_SCAN; ++i) {
            const int n = i*32*FA4_WARPS + tid;
            list[i] = ((const int4 *) rows)[n*4 < a.n_res ? n : tid];
        }
        // 4 values of 4 heads per thread, in FP16 to the places where the MMAs of the keys want them
        const uint8_t * qp = a.q + token*a.qs2 + (hkv*FA4_HEADS + (tid >> 6))*a.qs1 + 16*(tid & 63);
        float4 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = *(const float4 *) (qp + 2*i*a.qs1);
        }
        const float up    = PP_FA_NV4_UP*a.scale;
        const int   col   = (tid >> 4) & 3;
        const int   word  = ((tid >> 2) & 3)*2 + (tid & 1) + col + 1;
        const int   place = word >= 4 && word <= 8 ? word - 4 : 4 + (word & 3);
        uint2     * to    = (uint2 *) sh_q[place] + ((tid >> 6)*4 + col)*2 + ((tid >> 1) & 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            to[i*16] = make_uint2(pp_half2(up*x[i].x, up*x[i].z), pp_half2(up*x[i].y, up*x[i].w));
        }
    }

    // steps up to the last one with a cell
    {
        int n = 0;
#pragma unroll
        for (int i = 0; i < FA4_SCAN; ++i) {
            const bool     in   = (i*32*FA4_WARPS + tid)*4 < a.n_res;
            const uint32_t some = __ballot_sync(0xFFFFFFFFu, in && (list[i].x & list[i].y & list[i].z & list[i].w) >= 0);
            n = some ? (i*FA4_WARPS + warp)*8 + (31 - __clz(some))/4 + 1 : n;
        }
        if (lane == 0) {
            sh_n[warp] = n;
        }
    }
    FA4_STAMP(1);
    __syncthreads();
    int n_steps = 0;
#pragma unroll
    for (int w = 0; w < FA4_WARPS; ++w) {
        n_steps = max(n_steps, sh_n[w]);
    }
    const int begin = fa4_part_begin(n_steps, blockIdx.x, gridDim.x);
    const int end   = fa4_part_begin(n_steps, blockIdx.x + 1, gridDim.x);
    FA4_STAMP(2);

    // K: cells lr and lr + 8 of the step of this warp. V: cells 2*lc and 2*lc + 1 of each 8 cells of the round
    int      rk[2];
    int2     rv[8];
    uint4    kw[2][3];
    uint32_t vw[8][2];
    uint32_t vs[8][2];
    const auto load_rk = [&](const int step) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            rk[e] = step < end ? rows[step*FA4_CELLS + lr + 8*e] : -1;
        }
    };
    const auto load_k = [&](const int e) {
        const uint8_t * p = k_lane + (uint64_t) (uint32_t) max(rk[e], 0)*ks1;
        kw[e][0] = fa4_ld4(p);
        kw[e][1] = fa4_ld4(p + 16);
        kw[e][2] = fa4_ld4(p + 32);
    };
    const auto load_rv = [&](const int step, const int e) {
        rv[e] = step + (e >> 1) < end ? ((const int2 *) (rows + step*FA4_CELLS))[4*e + lc] : make_int2(0, 0);
    };
    const auto load_v = [&](const int e) {
        const uint32_t r0 = max(rv[e].x, 0);
        const uint32_t r1 = max(rv[e].y, 0);
        vs[e][0] = pp_fa_ld(v_warp + (uint64_t) r0*vs1);
        vs[e][1] = pp_fa_ld(v_warp + (uint64_t) r1*vs1);
        vw[e][0] = pp_fa_ld(v_lane + (uint64_t) r0*vs1);
        vw[e][1] = pp_fa_ld(v_lane + (uint64_t) r1*vs1);
    };
    if (begin < end) {
        load_rk(begin + warp);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            load_rv(begin, e);
        }
        load_k(0);
        load_k(1);
    }

    // queries: head lr, the values of block lc in the order of the words of K. A pair of values per MMA
    uint4 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = sh_q[i][lane];
    }

    float o[FA4_SUMS][4];                          // sums of the values, not divided yet
    float m[2] = { -0.5f*FLT_MAX, -0.5f*FLT_MAX }; // the scores are taken relative to m, it stays below the largest score + PP_FA_OVER
    float r[2] = { 0.0f, 0.0f };                   // sums of the weights over the cells of this lane
#pragma unroll
    for (int t = 0; t < FA4_SUMS; ++t) {
        o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
    }
    FA4_STAMP(3);

    int buf = 0;
    for (int step = begin; step < end; step += FA4_WARPS, buf ^= 1) {
        // scores: rows are cells, columns are heads. The values of the round are loaded meanwhile
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        {
            uint32_t w[2][8];
            uint32_t d[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                w[e][0] = kw[e][1].x;
                w[e][1] = kw[e][1].y;
                w[e][2] = kw[e][1].z;
                w[e][3] = kw[e][1].w;
                w[e][4] = kw[e][2].x;
                w[e][5] = lc >= 1 ? kw[e][2].y : kw[e][0].y;
                w[e][6] = lc >= 2 ? kw[e][2].z : kw[e][0].z;
                w[e][7] = lc >= 3 ? kw[e][2].w : kw[e][0].w;
                d[e]    = lc & 2 ? (lc & 1 ? kw[e][0].w : kw[e][0].z) : (lc & 1 ? kw[e][0].y : kw[e][0].x);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ds = pp_fa_scales_nv4(pp_fa_prmt(d[0], d[1], fa4_scale_sel(fa4_word_k(i, lc) >> 1)));
                const uint32_t d0 = pp_fa_prmt(ds, ds, 0x1010);
                const uint32_t d1 = pp_fa_prmt(ds, ds, 0x3232);
                pp_mma_f16(s, pp_fa_decode_nv4(w[0][i], 0, d0), pp_fa_decode_nv4(w[1][i], 0, d1), q[i].x);
                pp_mma_f16(s, pp_fa_decode_nv4(w[0][i], 2, d0), pp_fa_decode_nv4(w[1][i], 2, d1), q[i].y);
                load_v(i);
                pp_mma_f16(s, pp_fa_decode_nv4(w[0][i], 1, d0), pp_fa_decode_nv4(w[1][i], 1, d1), q[i].z);
                pp_mma_f16(s, pp_fa_decode_nv4(w[0][i], 3, d0), pp_fa_decode_nv4(w[1][i], 3, d1), q[i].w);
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float seen = rk[e] < 0 ? -INFINITY : mask ? __half2float(mask[(step + warp)*FA4_CELLS + lr + 8*e]) : 0.0f;
            s[2*e + 0] += seen;
            s[2*e + 1] += seen;
        }
        FA4_STAMP(4);
        load_rk(step + FA4_WARPS + warp);

        // here all warps are done with the weights of the round before the last one
        const float over = fmaxf(fmaxf(s[0], s[2]) - m[0], fmaxf(s[1], s[3]) - m[1]);
        if (__syncthreads_or(over > PP_FA_OVER)) {
            // the first round, later only if a score is far above all scores before it
            float n[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                n[j] = fmaxf(m[j], fmaxf(s[j], s[j + 2]));
#pragma unroll
                for (int k = 4; k < 32; k <<= 1) {
                    n[j] = fmaxf(n[j], __shfl_xor_sync(0xFFFFFFFFu, n[j], k));
                }
                if (lr == 0) {
                    sh_m[warp][2*lc + j] = n[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int w = 0; w < FA4_WARPS; ++w) {
                    n[j] = fmaxf(n[j], sh_m[w][2*lc + j]);
                }
                const float f = expf(m[j] - n[j]);
                m[j]  = n[j];
                r[j] *= f;
#pragma unroll
                for (int t = 0; t < FA4_SUMS; ++t) {
                    o[t][j]     *= f;
                    o[t][j + 2] *= f;
                }
            }
            __syncthreads();
        }

        // weights: this lane has 2 heads of a cell, the lane that needs them wants 2 cells of a head
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float p0 = expf(s[2*e + 0] - m[0]);
            const float p1 = expf(s[2*e + 1] - m[1]);
            r[0] += p0;
            r[1] += p1;
            const uint32_t u = pp_half2(p0, p1);
            const uint32_t v = __shfl_xor_sync(0xFFFFFFFFu, u, 4);
            const int      h = 2*lc + (lr & 1);
            ((uint32_t *) sh_p[buf][h*4 + (lr >> 1)])[2*warp + e] = lr & 1 ? pp_fa_prmt(v, u, 0x7632) : pp_fa_prmt(u, v, 0x5410);
        }
        __syncthreads();
        FA4_STAMP(5);

        // values: rows are the values of a cell, columns are heads
        {
            const uint4    b0   = sh_p[buf][lane][0];
            const uint4    b1   = sh_p[buf][lane][1];
            const uint32_t b[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
            const uint32_t sel  = fa4_scale_sel(lr >> 1);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                // the next keys and the rows of the next values
                if (e == 0 || e == 1) {
                    load_k(e);
                }
                const uint32_t d = pp_fa_scales_nv4(pp_fa_prmt(vs[e][0], vs[e][1], sel));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t w = pp_fa_prmt(vw[e][0], vw[e][1], i ? 0x7632 : 0x5410);
                    pp_mma_f16(o[2*i + 0], pp_fa_decode_nv4(w, 0, d), pp_fa_decode_nv4(w, 1, d), b[e]);
                    pp_mma_f16(o[2*i + 1], pp_fa_decode_nv4(w, 2, d), pp_fa_decode_nv4(w, 3, d), b[e]);
                }
                load_rv(step + FA4_WARPS, e);
            }
        }
        FA4_STAMP(6);
    }

    // the sums of the block
    float4 * out = a.parts + ((int64_t) (pair*gridDim.x + blockIdx.x)*FA4_WARPS + warp)*FA4_SUMS*32 + lane;
#pragma unroll
    for (int t = 0; t < FA4_SUMS; ++t) {
        out[t*32] = make_float4(o[t][0], o[t][1], o[t][2], o[t][3]);
    }
    FA4_STAMP(7);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int k = 4; k < 32; k <<= 1) {
            r[j] += __shfl_xor_sync(0xFFFFFFFFu, r[j], k);
        }
        if (lr == 0) {
            sh_m[warp][2*lc + j] = r[j];
        }
    }
    __syncthreads();
    FA4_STAMP(8);
    if (warp == 0 && lr == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float sum = sh_m[0][2*lc + j] + sh_m[1][2*lc + j] + sh_m[2][2*lc + j] + sh_m[3][2*lc + j];
            a.meta[(pair*gridDim.x + blockIdx.x)*FA4_HEADS + 2*lc + j] = make_float2(m[j], sum);
        }
    }
    FA4_STAMP(9);
}

// adds the parts of the lists. A block has the values of one warp of the first kernel, for a token and K/V head
constexpr int FA4_BATCH = 18; // parts that are read together

static __global__ void __launch_bounds__(FA4_SUMS*32, 1) fa4_combine_kernel(const fa4_args a, const int n_parts) {
    const int lane  = threadIdx.x & 31;
    const int t     = threadIdx.x >> 5;
    const int warp  = blockIdx.x;
    const int lr    = lane >> 2;
    const int lc    = lane & 3;
    const int pair  = blockIdx.y;
    const int token = pair/a.n_head_kv;
    const int hkv   = pair - token*a.n_head_kv;

    const float2 * meta = a.meta  + (int64_t) pair*n_parts*FA4_HEADS + 2*lc;
    const float4 * in   = a.parts + ((int64_t) pair*n_parts*FA4_WARPS + warp)*FA4_SUMS*32 + t*32 + lane;

    float  m[2] = { -0.5f*FLT_MAX, -0.5f*FLT_MAX };
    float  r[2] = { 0.0f, 0.0f };
    float4 sum  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int p0 = 0; p0 < n_parts; p0 += FA4_BATCH) {
        float4 x[FA4_BATCH]; // reference and sum of the weights of the 2 heads
        float4 y[FA4_BATCH];
#pragma unroll
        for (int i = 0; i < FA4_BATCH; ++i) {
            const int p = min(p0 + i, n_parts - 1);
            x[i] = *(const float4 *) (meta + p*FA4_HEADS);
            y[i] = in[(int64_t) p*FA4_WARPS*FA4_SUMS*32];
        }
        const float m0 = m[0];
        const float m1 = m[1];
#pragma unroll
        for (int i = 0; i < FA4_BATCH; ++i) {
            m[0] = fmaxf(m[0], x[i].x);
            m[1] = fmaxf(m[1], x[i].z);
        }
        const float f0 = expf(m0 - m[0]);
        const float f1 = expf(m1 - m[1]);
        r[0] *= f0;
        r[1] *= f1;
        sum = make_float4(sum.x*f0, sum.y*f1, sum.z*f0, sum.w*f1);
#pragma unroll
        for (int i = 0; i < FA4_BATCH; ++i) {
            const float g0 = p0 + i < n_parts ? expf(x[i].x - m[0]) : 0.0f;
            const float g1 = p0 + i < n_parts ? expf(x[i].z - m[1]) : 0.0f;
            r[0]  += x[i].y*g0;
            r[1]  += x[i].w*g1;
            sum.x += y[i].x*g0;
            sum.y += y[i].y*g1;
            sum.z += y[i].z*g0;
            sum.w += y[i].w*g1;
        }
    }

    const int   v0 = 64*warp + 16*(lr >> 1) + 4*(lr & 1) + t;
    const float n0 = r[0] > 0.0f ? PP_FA_NV4_UP/r[0] : 0.0f;
    const float n1 = r[1] > 0.0f ? PP_FA_NV4_UP/r[1] : 0.0f;
    float * d = a.dst + ((int64_t) (token*a.n_head_kv + hkv)*FA4_HEADS + 2*lc)*FA4_D + v0;
    d[0]         = sum.x*n0;
    d[FA4_D]     = sum.y*n1;
    d[8]         = sum.z*n0;
    d[8 + FA4_D] = sum.w*n1;
}

// parts of a list, so that all SMs have work: 2 blocks per SM
static inline int fa4_n_parts(const int n_pairs, const int nsm) {
    const int n = 2*nsm/n_pairs;
    return n > 0 ? n : 1;
}

static inline size_t fa4_parts_size(const int n_pairs, const int n_parts) { return (size_t) n_pairs*n_parts*FA4_WARPS*FA4_SUMS*32*sizeof(float4); }
static inline size_t fa4_meta_size (const int n_pairs, const int n_parts) { return (size_t) n_pairs*n_parts*FA4_HEADS*sizeof(float2); }

static inline void fa4_launch(const fa4_args & a, const int n_tokens, const int n_parts, cudaStream_t stream) {
    const int n_pairs = n_tokens*a.n_head_kv;
    fa4_kernel<<<dim3(n_parts, n_pairs), dim3(32, FA4_WARPS), 0, stream>>>(a);
    fa4_combine_kernel<<<dim3(FA4_WARPS, n_pairs), dim3(FA4_SUMS*32), 0, stream>>>(a, n_parts);
}

#pragma once

// Attention of the sparse layers of qwen4exp for the large batches of a prompt, with the m16n8k8 FP16 MMA (Turing).
// A block has 64 queries: 8 tokens, they share one list of cells, and 8 Q heads, they share one K/V head. It reads the listed Q8_0 or NVFP4 rows directly from the caches.
// 8 warps go through the list in rounds of 128 cells: each warp multiplies 16 keys with all queries, then each warp adds up 32 of the 256 values for all queries.
// Each load is issued one step ahead of its use, so the latency of the VRAM hides behind the MMAs of the step before.

#include "pp-qsa.cuh"

#include <cfloat>
#include <cstdint>

constexpr int   PP_FA_D     = 256; // values per head
constexpr int   PP_FA_GROUP = 8;   // tokens per list
constexpr int   PP_FA_HEADS = 8;   // Q heads per K/V head
constexpr int   PP_FA_WARPS = 8;
constexpr int   PP_FA_CELLS = 128; // cells per round
constexpr float PP_FA_OVER  = 10.0f;

// shared memory: queries, weights, sums, rows. More than 48 KB, so the limit of the kernel must be raised before the first launch
constexpr int    PP_FA_Q_SH   = 32*2*32;
constexpr int    PP_FA_P_SH   = 16*2*32;
constexpr int    PP_FA_X_SH   = PP_FA_WARPS*16;
constexpr size_t PP_FA_SHARED = (PP_FA_Q_SH + PP_FA_P_SH + PP_FA_X_SH)*16 + 2*PP_FA_CELLS*4;

struct pp_fattn_args {
    const uint8_t * q;    // F32  [256, n_tokens, 8*n_head_kv]
    const uint8_t * k;    // Q8_0 or NVFP4 [256, n_kv, n_head_kv]
    const uint8_t * v;    // Q8_0 or NVFP4 [256, n_kv, n_head_kv]
    const uint8_t * mask; // F16  [n_res, n_groups*8]
    const uint8_t * rows; // I32  [n_res, n_groups]
    const int     * n_rows;
    uint8_t       * dst;  // F32  [256, 8*n_head_kv, n_tokens]
    int64_t qs1, qs2, ks1, ks2, vs1, vs2, ms1, rs1, ds1, ds2; // strides in bytes
    float   scale;
    int     n_tokens;
};

static __device__ __forceinline__ uint32_t pp_fa_ld(const uint8_t * p) {
    return *(const uint32_t *) p;
}

static __device__ __forceinline__ half2 pp_fa_half2(const uint32_t bits) {
    return *(const half2 *) &bits;
}

// the int8 values x in the bytes 0 and 2 of w times the scales in d, rounded once like half(float(x)*d)
// 1152 + x has the bits 0x6480 + x in FP16, so no int -> float instruction is needed
static __device__ __forceinline__ uint32_t pp_fa_decode(const uint32_t w, const uint32_t d) {
    const half2 h = __hmul2(__hsub2(pp_fa_half2((w & 0x00FF00FFu) ^ 0x64806480u), pp_fa_half2(0x64806480u)), pp_fa_half2(d));
    return *(const uint32_t *) &h;
}

// NVFP4: a block of 64 values has 4 scales of 1 byte (E4M3 without a sign), then 4 groups of 16 codes (E2M1), byte j of a group has the values j and j + 8.
// The products are exact in FP16. They are 1/PP_FA_NV4_UP of the values, so that every scale has a place in FP16.
constexpr float PP_FA_NV4_UP = 128.0f;

// __hmul2 flushes subnormal numbers with -use_fast_math
static __device__ __forceinline__ uint32_t pp_fa_mul2(const uint32_t a, const uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// a nibble of the selector: 0 to 3 a byte of x, 4 to 7 a byte of y, 8 more: 0 if the byte is less than 0x80
static __device__ __forceinline__ uint32_t pp_fa_prmt(const uint32_t x, const uint32_t y, const uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(sel));
    return r;
}

// scales in the bytes 0 and 2 of b, the other bytes are 0. In the place of the FP16 exponent they are 2^-8 of their value, also the subnormal ones
static __device__ __forceinline__ uint32_t pp_fa_scales_nv4(const uint32_t b) {
    return pp_fa_mul2(b << 7, 0x78007800u);
}

// the values of the nibbles n and n + 4 of w. The bits of a code are 2^-14 of its value in FP16, also for the codes without an exponent
static __device__ __forceinline__ uint32_t pp_fa_decode_nv4(const uint32_t w, const int n, const uint32_t d) {
    const uint32_t m = n == 3 ? w >> 3 : w << (9 - 4*n);
    return pp_fa_mul2((m & 0x0E000E00u) | ((w << (12 - 4*n)) & 0x80008000u), d);
}

// used length of each list: the place behind the last entry that is not -1. One block per list
static __global__ void pp_fattn_len_kernel(const uint8_t * __restrict__ rows_all, int * __restrict__ n_rows, const int64_t rs1, const int n_res) {
    __shared__ int warp_len[PP_FA_WARPS];
    const int tid  = threadIdx.y*32 + threadIdx.x;
    const int step = 32*PP_FA_WARPS;
    const int n4   = n_res/4;

    const int4 * rows = (const int4 *) (rows_all + (int64_t) blockIdx.x*rs1);
    int len = 0;
    for (int i = (n4 - 1 - tid)/step*step + tid; i >= 0 && i < n4 && len == 0; i -= step) {
        const int4 r = rows[i];
        len = r.w >= 0 ? 4 : r.z >= 0 ? 3 : r.y >= 0 ? 2 : r.x >= 0 ? 1 : 0;
        len = len > 0 ? i*4 + len : 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        len = max(len, __shfl_xor_sync(0xFFFFFFFFu, len, o));
    }
    if (threadIdx.x == 0) {
        warp_len[threadIdx.y] = len;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int w = 1; w < PP_FA_WARPS; ++w) {
            len = max(len, warp_len[w]);
        }
        n_rows[blockIdx.x] = len;
    }
}

// Order of the 256 values in the MMA steps: a lane takes 8 values of each Q8_0 block, as 2 words in 4 steps. The words are the ones in memory, a block has 34 bytes,
// so the words of the even blocks begin with value 2.

// NVFP4: a lane takes one group of 16 values of each block, as 2 words in 8 steps.

// Q8_0: the words of two blocks for this lane: d0 b0[0..1] | b0[2..] | b0[30..31] d1 | b1[..]
// NVFP4: the scales and the group of this lane
template <bool nv4>
static __device__ __forceinline__ void pp_fa_load_keys(uint32_t (&w)[6], const uint8_t * row, const int pair, const int lc) {
    if constexpr (nv4) {
        const uint8_t * p = row + pair*36;
        w[0] = pp_fa_ld(p);
        w[1] = pp_fa_ld(p + 4 + lc*8);
        w[2] = pp_fa_ld(p + 8 + lc*8);
        return;
    }
    const uint8_t * p = row + pair*68;
    w[0] = pp_fa_ld(p);
    w[1] = pp_fa_ld(p +  4 + lc*8);
    w[2] = pp_fa_ld(p +  8 + lc*8);
    w[3] = pp_fa_ld(p + 32);
    w[4] = pp_fa_ld(p + 36 + lc*8);
    w[5] = pp_fa_ld(p + 40 + lc*8);
}

// 64 numbers of a warp for the queries: each lane has x[head][token - 2*lc] of its column, equal in all rows
static __device__ __forceinline__ void pp_fa_put(float4 * sh, const float (&x)[PP_FA_HEADS][2]) {
    const int lr = threadIdx.x >> 2;
    const int lc = threadIdx.x & 3;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (lr == u) {
            sh[threadIdx.y*16 + u*4 + lc] = make_float4(x[2*u][0], x[2*u][1], x[2*u + 1][0], x[2*u + 1][1]);
        }
    }
}

template <typename F>
static __device__ __forceinline__ void pp_fa_get(const float4 * sh, float (&x)[PP_FA_HEADS][2], const F & op) {
    const int lc = threadIdx.x & 3;
#pragma unroll
    for (int w = 0; w < PP_FA_WARPS; ++w) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 v = sh[w*16 + u*4 + lc];
            x[2*u    ][0] = w == 0 ? v.x : op(x[2*u    ][0], v.x);
            x[2*u    ][1] = w == 0 ? v.y : op(x[2*u    ][1], v.y);
            x[2*u + 1][0] = w == 0 ? v.z : op(x[2*u + 1][0], v.z);
            x[2*u + 1][1] = w == 0 ? v.w : op(x[2*u + 1][1], v.w);
        }
    }
}

template <typename F>
static __device__ __forceinline__ void pp_fa_reduce_warp(float (&x)[PP_FA_HEADS][2], const F & op) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
#pragma unroll
        for (int t = 0; t < PP_FA_HEADS; ++t) {
            x[t][0] = op(x[t][0], __shfl_xor_sync(0xFFFFFFFFu, x[t][0], o));
            x[t][1] = op(x[t][1], __shfl_xor_sync(0xFFFFFFFFu, x[t][1], o));
        }
    }
}

template <bool nv4>
static __global__ void __launch_bounds__(32*PP_FA_WARPS, 1) pp_fattn_kernel(const pp_fattn_args a) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*32 + lane;
    const int lr   = lane >> 2;
    const int lc   = lane & 3;
    const int tok0 = blockIdx.x*PP_FA_GROUP;
    const int hkv  = blockIdx.y;

    extern __shared__ uint4 pp_fa_sh[];
    uint4  * q_sh = pp_fa_sh;                      // queries, FP16: [32 steps][2][lane], a word per head
    uint4  * p_sh = q_sh + PP_FA_Q_SH;             // weights, FP16: [16 steps][2][lane], a word per head
    float4 * x_sh = (float4 *) (p_sh + PP_FA_P_SH);
    int    * r_sh = (int *) (x_sh + PP_FA_X_SH);   // rows of this round and of the next one

    const int       n_list = a.n_rows[blockIdx.x];
    const int     * rows   = (const int *) (a.rows + (int64_t) blockIdx.x*a.rs1);
    const uint8_t * k_head = a.k + hkv*a.ks2;
    const uint8_t * v_head = a.v + hkv*a.vs2 + (nv4 ? 36*(warp >> 1) : (34*warp) & ~3); // the values of this warp
    const int       v_sub  = 2*(warp & 1) + (lr >> 2); // NVFP4: the lane has 4 values of this group
    const int       v_word = nv4 ? 4 + 8*v_sub + (lr & 2)*2 : 4 + lr*4;
    const float     q_up   = nv4 ? PP_FA_NV4_UP*a.scale : a.scale;

#pragma unroll 4
    for (int i = tid; i < 64*PP_FA_GROUP*PP_FA_HEADS; i += 32*PP_FA_WARPS) {
        const int n     = i & 63; // word of 4 values
        const int block = n >> 3;
        const int token = (i >> 6) & 7;
        const int head  = i >> 9;
        const int n0    = (n & 7)*4 + (nv4 || (block & 1) ? 0 : 2);
        float2 x = make_float2(0.0f, 0.0f);
        float2 y = make_float2(0.0f, 0.0f);
        if (tok0 + token < a.n_tokens) {
            const float2 * q = (const float2 *) (a.q + (int64_t) (tok0 + token)*a.qs1 + (int64_t) (hkv*PP_FA_HEADS + head)*a.qs2) + block*16;
            x = q[n0/2];
            y = q[((n0 + 2) & 31)/2];
        }
        const int step = nv4 ? (n >> 4)*8 + (n & 1)*4 + ((n >> 1) & 1) : block*4 + (n & 1)*2;
        const int col  = nv4 ? (n >> 2) & 3 : (n >> 1) & 3;
        uint32_t * d = (uint32_t *) (q_sh + (step*2 + (head >> 2))*32 + token*4 + col) + (head & 3);
        d[0]                    = pp_half2(q_up*x.x, q_up*y.x);
        d[(nv4 ? 2 : 1)*2*32*4] = pp_half2(q_up*x.y, q_up*y.y);
    }
    if (tid < PP_FA_CELLS) {
        r_sh[tid] = tid < n_list ? rows[tid] : -1;
    }
    __syncthreads();

    float o[2][PP_FA_HEADS][4]; // sums of the values, not divided yet
    float m[PP_FA_HEADS][2];    // the scores are taken relative to m, it stays below the largest score + PP_FA_OVER
    float r[PP_FA_HEADS][2];    // sums of the weights over the cells of this lane
#pragma unroll
    for (int t = 0; t < PP_FA_HEADS; ++t) {
        o[0][t][0] = o[0][t][1] = o[0][t][2] = o[0][t][3] = 0.0f;
        o[1][t][0] = o[1][t][1] = o[1][t][2] = o[1][t][3] = 0.0f;
        m[t][0] = m[t][1] = -0.5f*FLT_MAX;
        r[t][0] = r[t][1] = 0.0f;
    }

    // cells of this lane: this one and the one 8 places behind it
    const int ck = warp*16 + lr;

    const uint8_t * kp[2];
    uint32_t kw[2][6];    // the next words of the keys
    uint32_t vw[4][2][2]; // the next words of the values, for 4 steps
    const auto start_keys = [&](const int * rc) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            kp[e] = k_head + (int64_t) max(rc[ck + e*8], 0)*a.ks1;
            pp_fa_load_keys<nv4>(kw[e], kp[e], 0, lc);
        }
    };
    const auto load_values = [&](const int * rc, const int s4) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint8_t * p = v_head + (int64_t) max(rc[((s4*4 + s) >> 1)*16 + (s & 1)*4 + lc + e*8], 0)*a.vs1;
                vw[s][e][0] = pp_fa_ld(p);
                vw[s][e][1] = pp_fa_ld(p + v_word);
            }
        }
    };
    start_keys(r_sh);

    for (int base = 0, round = 0; base < n_list; base += PP_FA_CELLS, ++round) {
        const int * rc = r_sh + (round & 1 ? PP_FA_CELLS : 0);
        int       * rn = r_sh + (round & 1 ? 0 : PP_FA_CELLS);

        int next = -1;
        if (tid < PP_FA_CELLS && base + PP_FA_CELLS + tid < n_list) {
            next = rows[base + PP_FA_CELLS + tid];
        }

        // scores: rows are cells, columns are tokens
        float c[PP_FA_HEADS][4];
#pragma unroll
        for (int t = 0; t < PP_FA_HEADS; ++t) {
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
        }
        float visible[2][2] = { { -INFINITY, -INFINITY }, { -INFINITY, -INFINITY } };
        if (base + warp*16 < n_list) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    visible[e][j] = __half2float(((const half *) (a.mask + (int64_t) (tok0 + lc*2 + j)*a.ms1))[base + ck + e*8]);
                }
            }
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint32_t w[4][2]; // 2 words of the even block, 2 words of the odd block
                uint32_t d[2][2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if constexpr (nv4) {
                        w[0][e] = kw[e][1];
                        w[1][e] = kw[e][2];
                        d[0][e] = pp_fa_scales_nv4(((kw[e][0] >> (8*lc)) & 0xFFu)*0x00010001u);
                        continue;
                    }
                    w[0][e] = kw[e][1];
                    w[1][e] = lc == 3 ? (kw[e][2] & 0xFFFFu) | (kw[e][0] & 0xFFFF0000u) : kw[e][2];
                    w[2][e] = kw[e][4];
                    w[3][e] = kw[e][5];
                    d[0][e] = (kw[e][0] & 0xFFFFu) | (kw[e][0] << 16);
                    d[1][e] = (kw[e][3] >> 16) | (kw[e][3] & 0xFFFF0000u);
                }
                if (pair < 3) {
                    pp_fa_load_keys<nv4>(kw[0], kp[0], pair + 1, lc);
                    pp_fa_load_keys<nv4>(kw[1], kp[1], pair + 1, lc);
                } else {
                    load_values(rc, 0);
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const uint32_t a0 = nv4 ? pp_fa_decode_nv4(w[s >> 2][0], s & 3, d[0][0]) : pp_fa_decode(w[s >> 1][0] >> (8*(s & 1)), d[s >> 2][0]);
                    const uint32_t a1 = nv4 ? pp_fa_decode_nv4(w[s >> 2][1], s & 3, d[0][1]) : pp_fa_decode(w[s >> 1][1] >> (8*(s & 1)), d[s >> 2][1]);
                    const uint4 b0 = q_sh[((pair*8 + s)*2 + 0)*32 + lane];
                    const uint4 b1 = q_sh[((pair*8 + s)*2 + 1)*32 + lane];
                    pp_mma_f16(c[0], a0, a1, b0.x);
                    pp_mma_f16(c[1], a0, a1, b0.y);
                    pp_mma_f16(c[2], a0, a1, b0.z);
                    pp_mma_f16(c[3], a0, a1, b0.w);
                    pp_mma_f16(c[4], a0, a1, b1.x);
                    pp_mma_f16(c[5], a0, a1, b1.y);
                    pp_mma_f16(c[6], a0, a1, b1.z);
                    pp_mma_f16(c[7], a0, a1, b1.w);
                }
            }
        } else {
            load_values(rc, 0);
        }

        float over = -FLT_MAX;
#pragma unroll
        for (int t = 0; t < PP_FA_HEADS; ++t) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                c[t][j]     += visible[0][j];
                c[t][j + 2] += visible[1][j];
                over = fmaxf(over, fmaxf(c[t][j], c[t][j + 2]) - m[t][j]);
            }
        }
        // here all warps are done with the weights of the round before
        if (__syncthreads_or(over > PP_FA_OVER)) {
            // the first round, later only if a score is far above all scores before it
            float x[PP_FA_HEADS][2];
#pragma unroll
            for (int t = 0; t < PP_FA_HEADS; ++t) {
                x[t][0] = fmaxf(c[t][0], c[t][2]);
                x[t][1] = fmaxf(c[t][1], c[t][3]);
            }
            const auto larger = [](const float u, const float w) { return fmaxf(u, w); };
            pp_fa_reduce_warp(x, larger);
            pp_fa_put(x_sh, x);
            __syncthreads();
            pp_fa_get(x_sh, x, larger);
#pragma unroll
            for (int t = 0; t < PP_FA_HEADS; ++t) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float mn = fmaxf(m[t][j], x[t][j]);
                    const float f  = expf(m[t][j] - mn);
                    m[t][j]  = mn;
                    r[t][j] *= f;
                    o[0][t][j] *= f;
                    o[1][t][j] *= f;
                    o[0][t][j + 2] *= f;
                    o[1][t][j + 2] *= f;
                }
            }
        }

        {
            uint32_t p[PP_FA_HEADS][2];
#pragma unroll
            for (int t = 0; t < PP_FA_HEADS; ++t) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float p0 = expf(c[t][j]     - m[t][j]);
                    const float p1 = expf(c[t][j + 2] - m[t][j]);
                    r[t][j] += p0 + p1;
                    p[t][j]  = pp_half2(p0, p1);
                }
            }
            // odd steps swap the halves of 8 lanes, so that the rows of the warp go to different banks
            const int step = warp*2 + (lr >> 2);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 * d = p_sh + step*2*32 + (((lc*2 + j)*4 + (lr & 3)) ^ ((step & 1)*4));
                d[0]  = make_uint4(p[0][j], p[1][j], p[2][j], p[3][j]);
                d[32] = make_uint4(p[4][j], p[5][j], p[6][j], p[7][j]);
            }
        }
        if (tid < PP_FA_CELLS) {
            rn[tid] = next;
        }
        __syncthreads();

        // values: rows are the values of a cell, columns are tokens
        const bool even = (warp & 1) == 0;
        for (int s4 = 0; s4 < 4 && base + s4*32 < n_list; ++s4) {
            uint32_t w[4][2];
            uint32_t d[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if constexpr (nv4) {
                    w[s][0] = pp_fa_prmt(vw[s][0][1], vw[s][1][1], lr & 1 ? 0x7632 : 0x5410);
                    d[s]    = pp_fa_scales_nv4(pp_fa_prmt(vw[s][0][0], vw[s][1][0], 0xC480 + 0x1111*v_sub));
                    continue;
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    w[s][e] = even && lr == 7 ? (vw[s][e][1] & 0xFFFFu) | (vw[s][e][0] & 0xFFFF0000u) : vw[s][e][1];
                }
                d[s] = even ? (vw[s][0][0] & 0xFFFFu) | (vw[s][1][0] << 16) : (vw[s][0][0] >> 16) | (vw[s][1][0] & 0xFFFF0000u);
            }
            if (s4 < 3) {
                load_values(rc, s4 + 1);
            } else if (base + PP_FA_CELLS < n_list) {
                start_keys(rn);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t a00 = nv4 ? pp_fa_decode_nv4(w[s][0], 0, d[s]) : pp_fa_decode(__byte_perm(w[s][0], w[s][1], 0x4400), d[s]);
                const uint32_t a01 = nv4 ? pp_fa_decode_nv4(w[s][0], 1, d[s]) : pp_fa_decode(__byte_perm(w[s][0], w[s][1], 0x5511), d[s]);
                const uint32_t a10 = nv4 ? pp_fa_decode_nv4(w[s][0], 2, d[s]) : pp_fa_decode(__byte_perm(w[s][0], w[s][1], 0x6622), d[s]);
                const uint32_t a11 = nv4 ? pp_fa_decode_nv4(w[s][0], 3, d[s]) : pp_fa_decode(__byte_perm(w[s][0], w[s][1], 0x7733), d[s]);
                const uint4 b0 = p_sh[((s4*4 + s)*2 + 0)*32 + (lane ^ ((s & 1)*4))];
                const uint4 b1 = p_sh[((s4*4 + s)*2 + 1)*32 + (lane ^ ((s & 1)*4))];
                const uint32_t b[PP_FA_HEADS] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
                for (int t = 0; t < PP_FA_HEADS; ++t) {
                    pp_mma_f16(o[0][t], a00, a01, b[t]);
                    pp_mma_f16(o[1][t], a10, a11, b[t]);
                }
            }
        }
    }

    const auto add = [](const float u, const float w) { return u + w; };
    pp_fa_reduce_warp(r, add);
    pp_fa_put(x_sh, r);
    __syncthreads();
    pp_fa_get(x_sh, r, add);

    const int n0 = lr*4 + (warp & 1 ? 0 : 2);
    const int x0 = warp*32 + n0;
    const int x1 = warp*32 + ((n0 + 2) & 31);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int token = tok0 + lc*2 + j;
        if (token < a.n_tokens) {
#pragma unroll
            for (int t = 0; t < PP_FA_HEADS; ++t) {
                const float f = r[t][j] > 0.0f ? (nv4 ? PP_FA_NV4_UP : 1.0f)/r[t][j] : 0.0f;
                float * d = (float *) (a.dst + (int64_t) token*a.ds2 + (int64_t) (hkv*PP_FA_HEADS + t)*a.ds1);
                if constexpr (nv4) {
                    d += (warp >> 1)*64 + v_sub*16 + (lr & 3)*2;
                    *(float2 *) (d + 0) = make_float2(o[0][t][j]*f,     o[1][t][j]*f);
                    *(float2 *) (d + 8) = make_float2(o[0][t][j + 2]*f, o[1][t][j + 2]*f);
                    continue;
                }
                *(float2 *) (d + x0) = make_float2(o[0][t][j]*f, o[0][t][j + 2]*f);
                *(float2 *) (d + x1) = make_float2(o[1][t][j]*f, o[1][t][j + 2]*f);
            }
        }
    }
}

// n_rows: n_groups ints of device memory
template <bool nv4 = false>
static inline void pp_fattn_launch(pp_fattn_args a, int * n_rows, const int n_res, const int n_head_kv, cudaStream_t stream) {
    const int n_groups = (a.n_tokens + PP_FA_GROUP - 1)/PP_FA_GROUP;
    pp_fattn_len_kernel<<<dim3(n_groups), dim3(32, PP_FA_WARPS), 0, stream>>>(a.rows, n_rows, a.rs1, n_res);
    a.n_rows = n_rows;
    pp_fattn_kernel<nv4><<<dim3(n_groups, n_head_kv), dim3(32, PP_FA_WARPS), PP_FA_SHARED, stream>>>(a);
}

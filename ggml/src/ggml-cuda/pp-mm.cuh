#pragma once

// Q8_0 matmuls for the large batches of a prompt, for GPUs with the m8n8k16 int8 MMA (Turing).
// A warp owns a tile of 64 rows x 64 columns and all of K, it reads both sides through the L1 cache.
// There is no shared memory and no barrier, the warps of a block only share the cache lines.

#include <cstdint>

// start value of the int8 sums: read as a float the sum is 1.5*2^23 + sum, exact for |sum| < 2^22, so no int -> float conversion is needed
constexpr int   PP_SUM_BIAS_I = 0x4B400000;
constexpr float PP_SUM_BIAS_F = 12582912.0f;

// layout of the quantized activations, for groups of 8 columns and 32 values of K:
//   int8 words in the order of the MMA lanes [2][32], then the scales of the 8 columns
// the values of even K blocks are rotated by 2, this is how the words of the weights lie in memory (block_q8_0 has 34 bytes)
constexpr int PP_Y_BYTES = 2*32*4 + 8*4;

static __device__ __forceinline__ void pp_mma_s8(int & d0, int & d1, const int a, const int b, const int c0, const int c1) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

static __device__ __forceinline__ uint32_t pp_ld32(const uint8_t * p) {
    return *(const uint32_t *) p;
}

static __device__ __forceinline__ float pp_half(const uint32_t bits) {
    return __half2float(__ushort_as_half((unsigned short) bits));
}

// brings a cache line of a later step into L1. mode 1: prefetch instruction, mode 2: a load, the xor one step later keeps it alive
template <int mode>
struct pp_touch {
    uint32_t last = 0;
    __device__ __forceinline__ void operator()(const uint8_t * p, uint32_t & acc) {
        if constexpr (mode == 1) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
        } else if constexpr (mode == 2) {
            acc ^= last;
            last = *(const uint32_t *) p;
        }
    }
};

// packed weights: for each group of 8 rows [k/64][32 lanes] int4 with the words in the order of the MMA lanes, then [k/64][8] the FP16 scales of the two blocks
// a load of the usual rows touches 8 cache lines, often the same word of each, here the 32 lanes read 4 whole lines
constexpr int PP_PK_STEP = 512 + 32;

static __device__ __forceinline__ void pp_mm_words(int (&a)[4], const uint8_t * p, const uint32_t w0, const int lk) {
    const uint32_t w = pp_ld32(p + 20 + lk*4);
    a[0] = pp_ld32(p +  4 + lk*4);
    a[1] = lk == 3 ? ((w & 0xFFFFu) | (w0 & 0xFFFF0000u)) : w;
    a[2] = pp_ld32(p + 36 + lk*4);
    a[3] = pp_ld32(p + 52 + lk*4);
}

__global__ void pp_mm_pack_kernel(const uint8_t * __restrict__ x, uint8_t * __restrict__ xp, const int64_t rs, const int nk64) {
    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const uint8_t * xr = x + ((int64_t) blockIdx.x*8 + li)*rs;
    uint8_t * o = xp + (int64_t) blockIdx.x*nk64*PP_PK_STEP;
    for (int k = threadIdx.y; k < nk64; k += blockDim.y) {
        const uint8_t * p = xr + k*68;
        const uint32_t w0 = pp_ld32(p);
        const uint32_t w8 = pp_ld32(p + 32);
        int a[4];
        pp_mm_words(a, p, w0, lane & 3);
        ((int4 *) (o + k*512))[lane] = make_int4(a[0], a[1], a[2], a[3]);
        if ((lane & 3) == 0) {
            ((uint32_t *) (o + nk64*512 + k*32))[li] = (w0 & 0xFFFFu) | (w8 & 0xFFFF0000u);
        }
    }
}

// one step of 64 values of K for the tile of a warp: nrg groups of 8 rows and ncg groups of 8 columns
// s[r][c][0..1]: row li of the group r, columns lk*2 and lk*2 + 1 of the group c. xr: row li of the first group, off(r): byte offset of the group r
// packed: xr are the words of this lane, xs the scales of the row
template <int nrg, int ncg, bool packed = false, typename F>
static __device__ __forceinline__ void pp_mm_step(
        float (&s)[nrg][ncg][2], const uint8_t * xr, const uint8_t * yb, const int64_t ys, const int lane, const F & off, const uint8_t * xs = nullptr) {
    const int lk = lane & 3;
    const int m0 = PP_SUM_BIAS_I;
    const int m1 = PP_SUM_BIAS_I;

    int   a[nrg][4];
    float da[nrg][2];
    float nm[nrg][2];

    // two blocks of 34 bytes are 17 words: d0 b0[0..1] | b0[2..29] | b0[30..31] d1 | b1[0..31]
#pragma unroll
    for (int r = 0; r < nrg; ++r) {
        const uint8_t * p = xr + off(r);
        uint32_t w0, w8;
        if constexpr (packed) {
            const int4 v = *(const int4 *) p;
            a[r][0] = v.x;
            a[r][1] = v.y;
            a[r][2] = v.z;
            a[r][3] = v.w;
            w0 = w8 = pp_ld32(xs + off(r));
        } else {
            w0 = pp_ld32(p);
            w8 = pp_ld32(p + 32);
            pp_mm_words(a[r], p, w0, lk);
        }
        da[r][0] = pp_half(w0 & 0xFFFFu);
        da[r][1] = pp_half(w8 >> 16);
        nm[r][0] = __fmul_rn(da[r][0], -PP_SUM_BIAS_F);
        nm[r][1] = __fmul_rn(da[r][1], -PP_SUM_BIAS_F);
    }

#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint8_t * q = yb + c*PP_Y_BYTES + (j ? ys : 0);
            const int   b0 = pp_ld32(q + lane*4);
            const int   b1 = pp_ld32(q + lane*4 + 128);
            const float2 d = *(const float2 *) (q + 256 + lk*8);
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                int h0, h1, e0, e1;
                pp_mma_s8(h0, h1, a[r][2*j + 0], b0, m0, m1);
                pp_mma_s8(e0, e1, a[r][2*j + 1], b1, h0, h1);
                // same rounding as sum += float(c)*da*db, the bias of the product is exact because da has 11 bits
                const float f0 = __fmaf_rn(__int_as_float(e0), da[r][j], nm[r][j]);
                const float f1 = __fmaf_rn(__int_as_float(e1), da[r][j], nm[r][j]);
                s[r][c][0] = __fmaf_rn(f0, d.x, s[r][c][0]);
                s[r][c][1] = __fmaf_rn(f1, d.y, s[r][c][1]);
            }
        }
    }
}

template <int nrg, int ncg>
static __device__ __forceinline__ void pp_mm_zero(float (&s)[nrg][ncg][2]) {
#pragma unroll
    for (int r = 0; r < nrg; ++r) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            s[r][c][0] = 0.0f;
            s[r][c][1] = 0.0f;
        }
    }
}

// nrg, ncg: groups of 8 rows and 8 columns per warp. wr x wc warps per block, split_k: parts of K, summed in shared memory at the end
// dist: how many steps of 64 values the touch runs ahead
// packed: x are the weights of pp_mm_pack_kernel, rs is not used
template <int nrg, int ncg, int wr, int wc, int split_k, int tmode, int dist, bool packed = false>
__global__ void __launch_bounds__(32*wr*wc*split_k, 1) pp_mm_q8_kernel(
        const uint8_t * __restrict__ x, const uint8_t * __restrict__ y, float * __restrict__ dst,
        const int64_t rs, const int nk64, const int64_t ys, const int ncols, const int64_t ds) {
    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const int lk   = lane & 3;

    const int wtile = threadIdx.y % (wr*wc);
    const int part  = threadIdx.y / (wr*wc);

    const int row0 = (blockIdx.y*wr + wtile % wr)*nrg*8;
    const int col0 = (blockIdx.x*wc + wtile / wr)*ncg*8;

    float s[nrg][ncg][2];
    pp_mm_zero(s);

    const int k_begin = nk64*part/split_k;
    const int k_end   = nk64*(part + 1)/split_k;

    const int64_t rs8 = packed ? (int64_t) nk64*PP_PK_STEP : 8*rs;
    const uint8_t * xg = x + (int64_t) (row0/8)*rs8;
    const uint8_t * xr = packed ? xg + (int64_t) k_begin*512 + lane*16 : xg + li*rs + (int64_t) k_begin*68;  // row of this lane
    const uint8_t * xs = xg + (int64_t) nk64*512 + (int64_t) k_begin*32 + li*4;
    const uint8_t * yb = y + (int64_t) (col0/8)*PP_Y_BYTES + (int64_t) k_begin*2*ys;

    pp_touch<tmode> t_x, t_y0, t_y1, t_y2;
    uint32_t acc = 0;

    if (col0 < ncols) {
        for (int k = k_begin; k < k_end; ++k) {
            if constexpr (tmode > 0) {
                // the warps of a block share the rows and the columns, each one touches its part of them
                const int kn = k + dist < k_end ? dist : 0;
                if constexpr (packed) {
                    // rows: 4 cache lines per group and step
                    constexpr int n = (nrg*4 + wc - 1)/wc;
                    const int l = (wtile/wr)*n + lane;
                    if (lane < n) {
                        t_x(xg + (int64_t) (l/4 % nrg)*rs8 + (int64_t) (k + kn)*512 + (l & 3)*128, acc);
                    }
                } else {
                    // rows: 68 bytes per step
                    const int nr = nrg*8/wc < 16 ? 16 : nrg*8/wc;
                    t_x(x + (int64_t) (row0 + ((wtile/wr)*nr + (lane & 15)) % (nrg*8))*rs + (int64_t) (k + kn)*68 + (lane >> 4)*32, acc);
                }
                // columns: ncg units of 288 bytes for each of the two K blocks
                const uint8_t * ty = yb + (int64_t) kn*2*ys + (wtile % wr ? ys : 0) + lane*32;
                t_y0(ty, acc);
                t_y1(ty + (ncg >= 8 ? 1024 : 0), acc);
                t_y2(ty + (ncg*PP_Y_BYTES - 1024), acc);
            }

            pp_mm_step<nrg, ncg, packed>(s, xr, yb, ys, lane, [&](const int r) { return r*rs8; }, xs);
            xr += packed ? 512 : 68;
            xs += 32;
            yb += 2*ys;
        }
    }

    if constexpr (split_k > 1) {
        // the parts hand their sums to part 0, one group of rows at a time to stay below 64 KB
        extern __shared__ float2 pp_mm_sh[];
        const int nt = wr*wc;
#pragma unroll
        for (int r = 0; r <= nrg; ++r) {
            const bool sums = r < nrg;
            if (part > 0) {
                if (sums) {
#pragma unroll
                    for (int c = 0; c < ncg; ++c) {
                        pp_mm_sh[(((part - 1)*nt + wtile)*ncg + c)*32 + lane] = make_float2(s[r % nrg][c][0], s[r % nrg][c][1]);
                    }
                } else {
                    pp_mm_sh[((part - 1)*nt + wtile)*32 + lane].x = __uint_as_float(acc);
                }
            }
            __syncthreads();
            if (part == 0) {
#pragma unroll
                for (int o = 0; o < split_k - 1; ++o) {
                    if (sums) {
#pragma unroll
                        for (int c = 0; c < ncg; ++c) {
                            const float2 v = pp_mm_sh[((o*nt + wtile)*ncg + c)*32 + lane];
                            s[r % nrg][c][0] += v.x;
                            s[r % nrg][c][1] += v.y;
                        }
                    } else {
                        acc ^= __float_as_uint(pp_mm_sh[(o*nt + wtile)*32 + lane].x);
                    }
                }
            }
            __syncthreads();
        }
        if (part > 0) {
            return;
        }
    }

    float * d = dst + row0 + li + (int64_t) (col0 + lk*2)*ds;
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        if (col0 + c*8 + lk*2 < ncols) {
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                d[c*8*ds + r*8] = s[r][c][0];
            }
        }
        if (col0 + c*8 + lk*2 + 1 < ncols) {
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                d[(c*8 + 1)*ds + r*8] = s[r][c][1];
            }
        }
    }

    // keeps the touch loads alive. When it is true it stores a value that is already there
    if (tmode == 2 && acc == 0x9E3779B9u && col0 + lk*2 < ncols) {
        d[0] = s[0][0][0];
    }
}

// activations -> int8, same values and scales as quantize_mmq_q8_1 but in the layout above. One warp per column and 128 values
// x: [ne0] per column with the stride s1
__global__ void pp_quantize_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ y, const int64_t s1, const int nk128, const int ncols, const int64_t ys) {
    const int lane = threadIdx.x;
    const int k    = blockIdx.x*blockDim.y + threadIdx.y;
    const int col  = blockIdx.y;
    if (k >= nk128) {
        return;
    }

    const float4 v = *(const float4 *) (x + (int64_t) col*s1 + k*128 + lane*4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float d_inv = 127.0f / amax;
    const int q0 = (int8_t) roundf(v.x*d_inv);
    const int q1 = (int8_t) roundf(v.y*d_inv);
    const int q2 = (int8_t) roundf(v.z*d_inv);
    const int q3 = (int8_t) roundf(v.w*d_inv);
    const float d = 1.0f / d_inv;

    const int kb = lane >> 3;  // block of 32 values
    const int l8 = lane & 7;

    uint32_t w = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const uint32_t wn = __shfl_sync(0xFFFFFFFFu, w, (lane & ~7) | ((lane + 1) & 7));
    if ((kb & 1) == 0) {
        w = (w >> 16) | (wn << 16);
    }

    uint8_t * p = y + (int64_t) (k*4 + kb)*ys + (int64_t) (col >> 3)*PP_Y_BYTES;
    *(uint32_t *) (p + (l8 >> 2)*128 + ((col & 7)*4 + (l8 & 3))*4) = w;
    if (l8 == 0) {
        *(float *) (p + 256 + (col & 7)*4) = d;
    }
}

struct pp_mm_dims {
    int64_t k;      // columns of the weights, multiple of 128
    int64_t rows;   // multiple of 128
    int64_t cols;
    int64_t rs;     // row stride of the weights in bytes
    int64_t ds;     // column stride of the result in floats
};

static inline int64_t pp_y_stride(const int64_t cols) {
    return (cols + 255)/256*32*PP_Y_BYTES;
}

static inline size_t pp_y_size(const int64_t k, const int64_t cols) {
    return (size_t) (k/32)*pp_y_stride(cols);
}

static inline size_t pp_pk_size(const int64_t k, const int64_t rows) {
    return (size_t) (rows/8)*(k/64)*PP_PK_STEP;
}

static inline void pp_mm_pack_launch(const uint8_t * x, uint8_t * xp, const int64_t rs, const int64_t k, const int64_t rows, cudaStream_t stream) {
    pp_mm_pack_kernel<<<rows/8, dim3(32, 8), 0, stream>>>(x, xp, rs, k/64);
}

static inline void pp_quantize_launch(const float * x, const int64_t s1, uint8_t * y, const int64_t k, const int64_t cols, cudaStream_t stream) {
    const int nk128 = k/128;
    const int nw    = nk128 < 8 ? nk128 : 8;
    pp_quantize_kernel<<<dim3((nk128 + nw - 1)/nw, cols), dim3(32, nw), 0, stream>>>(x, y, s1, nk128, cols, pp_y_stride(cols));
}

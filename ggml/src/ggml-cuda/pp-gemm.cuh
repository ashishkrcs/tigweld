#pragma once

// Matmuls of the image encoder with float weights: m16n8k8 FP16 MMA (Turing) with FP32 sums.
// Both sides are first written as FP16 in the order of the MMA lanes, with zeros behind the end, so any size works.
// BF16 weights keep all their bits, the activations are rounded to 11 bits.

#include "ggml.h"
#include "pp-fmm.cuh"
#include "unary.cuh"

#include <cuda_bf16.h>

// packed: for each group of 8 vectors [k/32][32 lanes] uint4. Lane%4 = l has the values k*32 + l*8 ... + 7 of vector lane/4, two for each of 4 MMA steps
constexpr int PP_GM_STEP = 512;

constexpr int PP_GM_PAD  = 64; // vectors, multiple of the tiles of the kernel

static size_t pp_gm_size(const int64_t k, const int64_t n) {
    return (size_t) ((k + 31)/32)*PP_GM_STEP*(GGML_PAD(n, PP_GM_PAD)/8);
}

template <typename T> static __device__ __forceinline__ float pp_gm_float(const T v);
template <> __device__ __forceinline__ float pp_gm_float<float>       (const float v)        { return v; }
template <> __device__ __forceinline__ float pp_gm_float<__half>      (const __half v)       { return __half2float(v); }
template <> __device__ __forceinline__ float pp_gm_float<__nv_bfloat16>(const __nv_bfloat16 v) { return __bfloat162float(v); }

// one block per group of 8 vectors
template <typename T>
__global__ void pp_gm_pack_kernel(const T * __restrict__ x, uint4 * __restrict__ y, const int64_t stride, const int k, const int n, const float scale) {
    const int lane = threadIdx.x;
    const int vec  = blockIdx.x*8 + (lane >> 2);
    const int nk32 = (k + 31)/32;
    uint4 * o = y + (int64_t) blockIdx.x*nk32*32 + lane;
    const T * p = x + (int64_t) min(vec, n - 1)*stride + (lane & 3)*8;
    for (int s = threadIdx.y; s < nk32; s += blockDim.y) {
        const int k0 = s*32 + (lane & 3)*8;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool in = vec < n && k0 + i < k;
            v[i] = in ? fminf(fmaxf(pp_gm_float(p[s*32 + i])*scale, -PP_FMM_MAX), PP_FMM_MAX) : 0.0f;
        }
        o[s*32] = make_uint4(pp_half2(v[0], v[1]), pp_half2(v[2], v[3]), pp_half2(v[4], v[5]), pp_half2(v[6], v[7]));
    }
}

template <typename T>
static void pp_gm_pack_launch(const T * x, uint8_t * y, const int64_t stride, const int64_t k, const int64_t n, const float scale, cudaStream_t stream) {
    pp_gm_pack_kernel<T><<<GGML_PAD(n, PP_GM_PAD)/8, dim3(32, 8), 0, stream>>>(x, (uint4 *) y, stride, k, n, scale);
}

// a warp owns a tile of nrg*16 rows x ncg*8 columns, a block has wr x wc of them that share the cache lines
// the blocks that run at the same time are below each other, so they share the columns in the L2 cache
// post: 1 adds a bias for each row, 2 then takes the GELU
template <int post, int nrg, int ncg, int wr, int wc>
__global__ void __launch_bounds__(32*wr*wc, 1) pp_gm_kernel(
        const uint4 * __restrict__ w, const uint4 * __restrict__ x, const float * __restrict__ bias, float * __restrict__ dst,
        const int64_t ds, const int nk32, const int rows, const int cols, const int nbr) {
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x % nbr*wr + threadIdx.y % wr)*nrg*16;
    const int col0 = (blockIdx.x / nbr*wc + threadIdx.y / wr)*ncg*8;
    if (row0 >= rows || col0 >= cols) {
        return;
    }

    float s[nrg][ncg][4];
#pragma unroll
    for (int r = 0; r < nrg; ++r) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            s[r][c][0] = s[r][c][1] = s[r][c][2] = s[r][c][3] = 0.0f;
        }
    }

    const int64_t gs = (int64_t) nk32*32; // of a group
    const uint4 * wp = w + row0/8*gs + lane;
    const uint4 * xp = x + col0/8*gs + lane;

    for (int k = 0; k < nk32; ++k) {
        uint4 a[nrg][2];
        uint4 b[ncg];
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            a[r][0] = wp[(r*2 + 0)*gs];
            a[r][1] = wp[(r*2 + 1)*gs];
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            b[c] = xp[c*gs];
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                pp_mma_f16(s[r][c], a[r][0].x, a[r][1].x, b[c].x);
                pp_mma_f16(s[r][c], a[r][0].y, a[r][1].y, b[c].y);
                pp_mma_f16(s[r][c], a[r][0].z, a[r][1].z, b[c].z);
                pp_mma_f16(s[r][c], a[r][0].w, a[r][1].w, b[c].w);
            }
        }
        wp += 32;
        xp += 32;
    }

    const int li = lane >> 2;
    const int lk = lane & 3;
    float add[nrg][2];
    if constexpr (post > 0) {
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            add[r][0] = bias[min(row0 + r*16 + li + 0, rows - 1)];
            add[r][1] = bias[min(row0 + r*16 + li + 8, rows - 1)];
        }
    }
    const auto result = [&](const int r, const int h, const float v) {
        float y = v*(1.0f/PP_FMM_SCALE);
        if constexpr (post > 0) {
            y += add[r][h];
        }
        if constexpr (post > 1) {
            y = ggml_cuda_op_gelu_single(y);
        }
        return y;
    };
    float * d = dst + row0 + li + (int64_t) (col0 + lk*2)*ds;
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (col0 + c*8 + lk*2 + e < cols) {
#pragma unroll
                for (int r = 0; r < nrg; ++r) {
                    if (row0 + r*16 + li + 0 < rows) {
                        d[(c*8 + e)*ds + r*16 + 0] = result(r, 0, s[r][c][e + 0]);
                    }
                    if (row0 + r*16 + li + 8 < rows) {
                        d[(c*8 + e)*ds + r*16 + 8] = result(r, 1, s[r][c][e + 2]);
                    }
                }
            }
        }
    }
}

template <int nrg = 4, int ncg = 4, int wr = 2, int wc = 4>
static void pp_gm_launch(const uint8_t * w, const uint8_t * x, const float * bias, const bool gelu, float * dst, const int64_t ds, const int64_t k, const int64_t rows, const int64_t cols, cudaStream_t stream) {
    static_assert(PP_GM_PAD % (nrg*16) == 0 && PP_GM_PAD % (ncg*8) == 0, "a tile must not read behind the packed vectors");
    const int nbr = (rows + nrg*16*wr - 1)/(nrg*16*wr);
    const int nbc = (cols + ncg*8 *wc - 1)/(ncg*8 *wc);
    const auto kernel = bias == nullptr ? pp_gm_kernel<0, nrg, ncg, wr, wc> : gelu ? pp_gm_kernel<2, nrg, ncg, wr, wc> : pp_gm_kernel<1, nrg, ncg, wr, wc>;
    kernel<<<nbr*nbc, dim3(32, wr*wc), 0, stream>>>((const uint4 *) w, (const uint4 *) x, bias, dst, ds, (k + 31)/32, rows, cols, nbr);
}

//
// attention of the image encoder: all patches see each other, no mask
//

// K and V as FP16 in the order of the MMA lanes: for each head and 32 cells [D/8 groups of 8 values][32 lanes] uint4, one word for each 8 cells
// K: lane/4 is the cell and lane%4 the pair of values, V: lane/4 is the value and lane%4 the pair of cells
struct pp_ia_args {
    const char * q;
    const char * k;
    const char * v;
    float *      dst;  // [D, heads, n]
    int64_t      nbq1, nbq2, nbk1, nbk2, nbv1, nbv2;
    uint4 *      kp;
    uint4 *      vp;
    float        scale;
    int          n;     // patches
    int          n_heads;
};

template <int D>
__global__ void pp_ia_pack_kernel(const pp_ia_args a) {
    constexpr int G = D/8;
    const int lane = threadIdx.x;
    const int g    = threadIdx.y;
    const int cell = blockIdx.x*32;
    const int head = blockIdx.y;
    const int64_t o = ((int64_t) head*gridDim.x + blockIdx.x)*G*32 + g*32 + lane;
    const auto row = [&](const char * p, const int c, const int64_t nb1, const int64_t nb2) { return (const __half *) (p + min(c, a.n - 1)*nb1 + head*nb2) + g*8; };
    uint32_t kw[4], vw[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const __half * k  = row(a.k, cell + t*8 + (lane >> 2),        a.nbk1, a.nbk2) + (lane & 3)*2;
        const __half * v0 = row(a.v, cell + t*8 + (lane & 3)*2 + 0,   a.nbv1, a.nbv2) + (lane >> 2);
        const __half * v1 = row(a.v, cell + t*8 + (lane & 3)*2 + 1,   a.nbv1, a.nbv2) + (lane >> 2);
        kw[t] = *(const uint32_t *) k;
        const half2 v = make_half2(*v0, *v1);
        vw[t] = *(const uint32_t *) &v;
    }
    a.kp[o] = make_uint4(kw[0], kw[1], kw[2], kw[3]);
    a.vp[o] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
}

// a warp owns nqg*16 queries of a head. The scores of 16 queries x 8 cells lie in the lanes as the next matmul reads them, so they never leave the registers
template <int D, int nqg, int nw>
__global__ void __launch_bounds__(32*nw, 1) pp_ia_kernel(const pp_ia_args a) {
    constexpr int G = D/8;
    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const int lk   = lane & 3;
    const int q0   = (blockIdx.x*nw + threadIdx.y)*nqg*16;
    const int head = blockIdx.y;
    if (q0 >= a.n) {
        return;
    }

    uint32_t q[nqg][G][2];
    float    o[nqg][G][4];
    float    m[nqg][2];   // largest score so far
    float    sum[nqg][2];
#pragma unroll
    for (int r = 0; r < nqg; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float * p = (const float *) (a.q + min(q0 + r*16 + h*8 + li, a.n - 1)*a.nbq1 + head*a.nbq2) + lk*2;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                q[r][g][h] = pp_half2(p[g*8]*a.scale, p[g*8 + 1]*a.scale);
                o[r][g][h*2] = o[r][g][h*2 + 1] = 0.0f;
            }
            m[r][h]   = -1e30f;
            sum[r][h] = 0.0f;
        }
    }

    const int nb = (a.n + 31)/32;
    const uint4 * kp = a.kp + (int64_t) head*nb*G*32 + lane;
    const uint4 * vp = a.vp + (int64_t) head*nb*G*32 + lane;

    for (int b = 0; b < nb; ++b) {
        float s[nqg][4][4];
#pragma unroll
        for (int r = 0; r < nqg; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                s[r][t][0] = s[r][t][1] = s[r][t][2] = s[r][t][3] = 0.0f;
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint4 k = kp[g*32];
#pragma unroll
            for (int r = 0; r < nqg; ++r) {
                pp_mma_f16(s[r][0], q[r][g][0], q[r][g][1], k.x);
                pp_mma_f16(s[r][1], q[r][g][0], q[r][g][1], k.y);
                pp_mma_f16(s[r][2], q[r][g][0], q[r][g][1], k.z);
                pp_mma_f16(s[r][3], q[r][g][0], q[r][g][1], k.w);
            }
        }
        if (b == nb - 1) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (b*32 + t*8 + lk*2 + e >= a.n) {
#pragma unroll
                        for (int r = 0; r < nqg; ++r) {
                            s[r][t][e] = s[r][t][2 + e] = -1e30f;
                        }
                    }
                }
            }
        }

        float mn[nqg][2];
        bool  more = false;
#pragma unroll
        for (int r = 0; r < nqg; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float x = m[r][h];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    x = fmaxf(x, fmaxf(s[r][t][h*2], s[r][t][h*2 + 1]));
                }
                mn[r][h] = x;
                more |= x > m[r][h];
            }
        }
        if (__any_sync(0xFFFFFFFFu, more)) {
            // the four lanes of a query agree on the largest score, the sums change to it
#pragma unroll
            for (int r = 0; r < nqg; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float x = mn[r][h];
                    x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 1));
                    x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 2));
                    const float f = expf(m[r][h] - x);
                    m[r][h]    = x;
                    sum[r][h] *= f;
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        o[r][g][h*2 + 0] *= f;
                        o[r][g][h*2 + 1] *= f;
                    }
                }
            }
        }

        uint32_t p[nqg][4][2];
#pragma unroll
        for (int r = 0; r < nqg; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float p0 = expf(s[r][t][h*2 + 0] - m[r][h]);
                    const float p1 = expf(s[r][t][h*2 + 1] - m[r][h]);
                    sum[r][h] += p0 + p1;
                    p[r][t][h] = pp_half2(p0, p1);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint4 v = vp[g*32];
#pragma unroll
            for (int r = 0; r < nqg; ++r) {
                pp_mma_f16(o[r][g], p[r][0][0], p[r][0][1], v.x);
                pp_mma_f16(o[r][g], p[r][1][0], p[r][1][1], v.y);
                pp_mma_f16(o[r][g], p[r][2][0], p[r][2][1], v.z);
                pp_mma_f16(o[r][g], p[r][3][0], p[r][3][1], v.w);
            }
        }
        kp += G*32;
        vp += G*32;
    }

#pragma unroll
    for (int r = 0; r < nqg; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float x = sum[r][h];
            x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
            x += __shfl_xor_sync(0xFFFFFFFFu, x, 2);
            const int qi = q0 + r*16 + h*8 + li;
            if (qi < a.n) {
                const float f = 1.0f/x;
                float * d = a.dst + ((int64_t) qi*a.n_heads + head)*D + lk*2;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    d[g*8 + 0] = o[r][g][h*2 + 0]*f;
                    d[g*8 + 1] = o[r][g][h*2 + 1]*f;
                }
            }
        }
    }
}

static size_t pp_ia_size(const int64_t d, const int64_t n, const int64_t n_heads) {
    return (size_t) n_heads*((n + 31)/32)*(d/8)*32*sizeof(uint4);
}

template <int D, int nqg = 2, int nw = 4>
static void pp_ia_launch(const pp_ia_args & a, cudaStream_t stream) {
    pp_ia_pack_kernel<D><<<dim3((a.n + 31)/32, a.n_heads), dim3(32, D/8), 0, stream>>>(a);
    pp_ia_kernel<D, nqg, nw><<<dim3((a.n + nw*nqg*16 - 1)/(nw*nqg*16), a.n_heads), dim3(32, nw), 0, stream>>>(a);
}

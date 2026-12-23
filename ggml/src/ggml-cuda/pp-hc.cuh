#pragma once

// The hyper-connection module of Qwen4 for the large batches of a prompt:
//
//   r'     = r + b*2*sigmoid(w)                    4 streams of 2048 values per token
//   x      = rms_norm(r')*gamma                    per stream
//   lo, w' = down_inject x / 4                     256 rows and 4 rows of 8192 values
//   gate   = up silu(lo)
//   mixed  = sum over the streams of x*sigmoid(gate) / 4
//
// pp_hc_in reads the residual once: r', the int8 values of x and the 4 rows of w'. x itself is never stored, only r' and one factor per stream.
// pp_hc_lo quantizes silu(lo), pp_hc_out runs the up matmul with the 4 streams of a column in one thread and writes mixed.

#include "pp-mm.cuh"

constexpr int PP_HC   = 4;
constexpr int PP_HC_N = 2048;

struct pp_hc_in_args {
    const float *   b;      // [2048] at token*sb
    const float *   r;      // [2048, 4] at token*sr
    const float *   w;      // [4] at token*sw, before the sigmoid
    float *         rn;     // [2048, 4, n_tokens], only written with combine
    const float *   gamma;  // [2048, 4]
    const uint8_t * xi;     // the 4 inject rows of the weights, Q8_0
    uint8_t *       y;      // int8 values of x, K = 8192
    float *         nf;     // [4, n_tokens]: factor of the norm
    float *         part;   // [4 rows, 4 streams, n_tokens]: the part of each stream in w'
    int64_t         sb, sr, sw, rsi, ys;
    float           eps;
    int             n_tokens;
};

static __device__ __forceinline__ int pp_dp4a(const int a, const int b, const int c) {
    int d;
    asm("dp4a.s32.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ float pp_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    }
    return x;
}

// 4 values per lane -> int8 word and scale. 8 lanes share a scale. The word is rotated for even K blocks (see PP_Y_BYTES)
static __device__ __forceinline__ uint32_t pp_quantize(const float4 v, const int lane, float & d) {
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
    d = 1.0f / d_inv;

    const uint32_t w  = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const uint32_t wn = __shfl_sync(0xFFFFFFFFu, w, (lane & ~7) | ((lane + 1) & 7));
    return (lane & 8) ? w : ((w >> 16) | (wn << 16));
}

// offset of the word of a lane in the units of its K block, for a column (see PP_Y_BYTES)
static __device__ __forceinline__ int64_t pp_y_word(const int lane, const int col, const int64_t ys) {
    return (lane >> 3)*ys + (int64_t) (col >> 3)*PP_Y_BYTES + ((lane & 4) >> 2)*128 + ((col & 7)*4 + (lane & 3))*4;
}

static __device__ __forceinline__ int64_t pp_y_scale(const int lane, const int col, const int64_t ys) {
    return (lane >> 3)*ys + (int64_t) (col >> 3)*PP_Y_BYTES + 256 + (col & 7)*4;
}

// one warp per token and stream
template <bool combine>
__global__ void pp_hc_in_kernel(const pp_hc_in_args a) {
    const int lane = threadIdx.x;
    const int t    = blockIdx.x*blockDim.y + threadIdx.y;
    const int st   = blockIdx.y;
    if (t >= a.n_tokens) {
        return;
    }

    float p = 0.0f;
    if constexpr (combine) {
        p = 2.0f*(1.0f/(1.0f + expf(-a.w[t*a.sw + st])));
    }

    const float4 * r4 = (const float4 *) (a.r + t*a.sr + st*PP_HC_N) + lane;
    const float4 * b4 = (const float4 *) (a.b + t*a.sb) + lane;
    const float4 * g4 = (const float4 *) (a.gamma + st*PP_HC_N) + lane;
    float4 *       n4 = (float4 *) (a.rn + ((int64_t) t*PP_HC + st)*PP_HC_N) + lane;

    uint8_t * yw = a.y + (int64_t) st*(PP_HC_N/32)*a.ys + pp_y_word (lane, t, a.ys);
    uint8_t * yd = a.y + (int64_t) st*(PP_HC_N/32)*a.ys + pp_y_scale(lane, t, a.ys);

    // the K block of the lane in the inject rows: the even blocks start at a multiple of 4 bytes, the odd ones 2 bytes later
    const int       kb  = lane >> 3;
    const uint8_t * xi  = a.xi + (st*(PP_HC_N/32) + kb)*34 - (kb & 1)*2;
    const int       l8  = lane & 7;

    constexpr int nc = PP_HC_N/128;
    float ds[nc];
    float in[PP_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sum = 0.0f;

#pragma unroll
    for (int c = 0; c < nc; ++c) {
        float4 v = r4[c*32];
        if constexpr (combine) {
            const float4 b = b4[c*32];
            v.x += b.x*p;
            v.y += b.y*p;
            v.z += b.z*p;
            v.w += b.w*p;
            n4[c*32] = v;
        }
        sum += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;

        const float4 g = g4[c*32];
        const uint32_t w = pp_quantize(make_float4(v.x*g.x, v.y*g.y, v.z*g.z, v.w*g.w), lane, ds[c]);
        *(uint32_t *) (yw + c*4*a.ys) = w;

#pragma unroll
        for (int j = 0; j < PP_HC; ++j) {
            const uint8_t * q  = xi + j*a.rsi + c*4*34;
            const uint32_t  w0 = pp_ld32(q);
            uint32_t        wj = pp_ld32(q + 4 + l8*4);
            if (l8 == 7 && (kb & 1) == 0) {
                wj = (wj & 0xFFFFu) | (w0 & 0xFFFF0000u);
            }
            const float da = pp_half((kb & 1) ? w0 >> 16 : w0 & 0xFFFFu);
            const float f  = __fmaf_rn(__int_as_float(pp_dp4a(wj, w, PP_SUM_BIAS_I)), da, __fmul_rn(da, -PP_SUM_BIAS_F));
            in[j] = __fmaf_rn(f, ds[c], in[j]);
        }
    }

    const float nf = rsqrtf(pp_warp_sum(sum)/PP_HC_N + a.eps);
    if (l8 == 0) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            *(float *) (yd + c*4*a.ys) = ds[c]*nf;
        }
    }
#pragma unroll
    for (int j = 0; j < PP_HC; ++j) {
        in[j] = pp_warp_sum(in[j])*nf;
    }
    if (lane == 0) {
        a.nf[t*PP_HC + st] = nf;
        *(float4 *) (a.part + (t*PP_HC + st)*4) = make_float4(in[0], in[1], in[2], in[3]);
    }
}

// lo: [256 + 4] at token*slo, scales the rows of the matmul in place and adds the 4 rows of w' from their parts. silu(lo) goes to y (K = 256)
__global__ void pp_hc_lo_kernel(
        float * __restrict__ lo, const float * __restrict__ part, uint8_t * __restrict__ y,
        const int64_t slo, const int64_t ys, const float scale, const int n_tokens) {
    const int lane = threadIdx.x;
    const int t    = blockIdx.x*(blockDim.y/2) + threadIdx.y/2;
    const int k    = threadIdx.y & 1;
    if (t >= n_tokens) {
        return;
    }
    float4 * row = (float4 *) (lo + t*slo + k*128) + lane;
    float4 v = *row;
    v.x *= scale;
    v.y *= scale;
    v.z *= scale;
    v.w *= scale;
    *row = v;
    v.x = v.x/(1.0f + expf(-v.x));
    v.y = v.y/(1.0f + expf(-v.y));
    v.z = v.z/(1.0f + expf(-v.z));
    v.w = v.w/(1.0f + expf(-v.w));

    float d;
    const uint32_t w = pp_quantize(v, lane, d);
    *(uint32_t *) (y + k*4*ys + pp_y_word(lane, t, ys)) = w;
    if ((lane & 7) == 0) {
        *(float *) (y + k*4*ys + pp_y_scale(lane, t, ys)) = d;
    }
    if (k == 0 && lane < PP_HC) {
        const float * p = part + t*16 + lane;
        lo[t*slo + 256 + lane] = (p[0] + p[4] + p[8] + p[12])*scale;
    }
}

struct pp_hc_out_args {
    const uint8_t * x;      // up: Q8_0 [256, 8192]
    const uint8_t * y;      // K = 256
    const float *   rn;     // [2048, 4] at token*sr
    const float *   gamma;  // [2048, 4]
    const float *   nf;     // [4, n_tokens]
    float *         dst;    // [2048] at token*sd
    int64_t         rs, ys, sr, sd;
    float           scale;
    int             n_tokens;
};

// a warp owns 16 columns of the streams (64 rows of up) and ncg*8 tokens
template <int ncg, int wr, int wc>
__global__ void __launch_bounds__(32*wr*wc, 1) pp_hc_out_kernel(const pp_hc_out_args a) {
    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const int lk   = lane & 3;
    const int i0   = (blockIdx.y*wr + threadIdx.y % wr)*16;
    const int col0 = (blockIdx.x*wc + threadIdx.y / wr)*ncg*8;
    if (col0 >= a.n_tokens) {
        return;
    }

    float s[2*PP_HC][ncg][2];
    pp_mm_zero(s);

    const uint8_t * xr = a.x + (int64_t) (i0 + li)*a.rs;
    const uint8_t * yb = a.y + (int64_t) (col0/8)*PP_Y_BYTES;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        pp_mm_step(s, xr + k*68, yb + k*2*a.ys, a.ys, lane, [&](const int r) { return ((r >> 1)*PP_HC_N + (r & 1)*8)*a.rs; });
    }

    float gm[2*PP_HC];
#pragma unroll
    for (int r = 0; r < 2*PP_HC; ++r) {
        gm[r] = a.gamma[(r >> 1)*PP_HC_N + i0 + (r & 1)*8 + li];
    }

#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int t = col0 + c*8 + lk*2 + e;
            if (t < a.n_tokens) {
                const float4  n4 = ((const float4 *) a.nf)[t];
                const float   nf[4] = { n4.x, n4.y, n4.z, n4.w };
                const float * rt = a.rn + t*a.sr + i0 + li;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float sum = 0.0f;
#pragma unroll
                    for (int st = 0; st < PP_HC; ++st) {
                        const float xv = rt[st*PP_HC_N + g*8]*nf[st]*gm[st*2 + g];
                        sum += xv*(1.0f/(1.0f + expf(-s[st*2 + g][c][e])));
                    }
                    a.dst[t*a.sd + i0 + g*8 + li] = a.scale*sum;
                }
            }
        }
    }
}

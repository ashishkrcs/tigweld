#pragma once

// The depthwise conv of 4 taps in front of the recurrent op and the gated norm behind it, for the large batches of a prompt.
// The conv reads the rows of the matmul in place: no concat with the history and no transpose.

#include "pp-hc.cuh"

struct pp_conv_args {
    const float *   state;    // history: element (channel, column) at channel*sc + column*sj
    const int32_t * cols;     // the 3 columns of the window, null: 0, 1, 2
    const float *   x;        // [channels] at token*sx
    const float *   w;        // [4, channels]
    float *         dst;      // [channels] at token*sd, silu(conv)
    float *         sq;       // [n_sq, n_tokens]: sum of the squares of the first n_sq rows of 128 channels of dst, or null
    int64_t         sc, sj, sx, sd;
    int             n_sq;
    int             n_rows;   // channels/128
    int             n_tokens;
};

static __device__ __forceinline__ float pp_silu(const float x) {
    return x/(1.0f + expf(-x));
}

// a warp owns 128 channels (one head of q, k or v) and L tokens
template <int L>
__global__ void pp_conv_kernel(const pp_conv_args a) {
    const int lane = threadIdx.x;
    const int row  = blockIdx.y*blockDim.y + threadIdx.y;
    const int t0   = blockIdx.x*L;
    const int t1   = t0 + L < a.n_tokens ? t0 + L : a.n_tokens;
    if (row >= a.n_rows) {
        return;
    }
    const int c0 = row*128 + lane*4;

    const float4 w0 = ((const float4 *) a.w)[c0 + 0];
    const float4 w1 = ((const float4 *) a.w)[c0 + 1];
    const float4 w2 = ((const float4 *) a.w)[c0 + 2];
    const float4 w3 = ((const float4 *) a.w)[c0 + 3];

    const float * x = a.x + c0;
    float4 h[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int t = t0 - 3 + j;
        if (t >= 0) {
            h[j] = *(const float4 *) (x + t*a.sx);
        } else {
            const int col = t + 3;
            const float * s = a.state + c0*a.sc + (a.cols ? a.cols[col] : col)*a.sj;
            h[j] = make_float4(s[0], s[a.sc], s[2*a.sc], s[3*a.sc]);
        }
    }

    for (int t = t0; t < t1; ++t) {
        const float4 v = *(const float4 *) (x + t*a.sx);
        float4 o;
        o.x = pp_silu(h[0].x*w0.x + h[1].x*w0.y + h[2].x*w0.z + v.x*w0.w);
        o.y = pp_silu(h[0].y*w1.x + h[1].y*w1.y + h[2].y*w1.z + v.y*w1.w);
        o.z = pp_silu(h[0].z*w2.x + h[1].z*w2.y + h[2].z*w2.z + v.z*w2.w);
        o.w = pp_silu(h[0].w*w3.x + h[1].w*w3.y + h[2].w*w3.z + v.w*w3.w);
        *(float4 *) (a.dst + t*a.sd + c0) = o;
        h[0] = h[1];
        h[1] = h[2];
        h[2] = v;
        if (row < a.n_sq) {
            const float sum = pp_warp_sum(o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w);
            if (lane == 0) {
                a.sq[(int64_t) t*a.n_sq + row] = sum;
            }
        }
    }
}

// the last n_dst columns of [window | x] become the new history, after the conv because the store can be the state it reads. n_dst <= n_tokens
__global__ void pp_conv_store_kernel(
        const float * __restrict__ x, float * __restrict__ store, const int64_t sx, const int64_t tc, const int64_t tj,
        const int channels, const int n_dst, const int n_tokens) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < channels) {
        for (int j = 0; j < n_dst; ++j) {
            store[c*tc + j*tj] = x[(int64_t) (n_tokens - n_dst + j)*sx + c];
        }
    }
}

// rms_norm(o)*gamma*sigmoid(z) per head of 128 values -> int8 values for the matmul behind it, K = 128*n_heads
struct pp_gated_norm_args {
    const float * o;      // [128, n_heads] at token*so
    const float * z;      // [128, n_heads] at token*sz
    const float * gamma;  // [128]
    uint8_t *     y;
    int64_t       so, sz, ys;
    float         eps;
    int           n_heads;
    int           n_tokens;
};

__global__ void pp_gated_norm_kernel(const pp_gated_norm_args a) {
    const int lane = threadIdx.x;
    const int t    = blockIdx.x*blockDim.y + threadIdx.y;
    const int h    = blockIdx.y;
    if (t >= a.n_tokens) {
        return;
    }
    const float4 o = ((const float4 *) (a.o + t*a.so + h*128))[lane];
    const float4 z = ((const float4 *) (a.z + t*a.sz + h*128))[lane];
    const float4 g = ((const float4 *) a.gamma)[lane];

    const float f = rsqrtf(pp_warp_sum(o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w)/128 + a.eps);

    float4 v;
    v.x = f*o.x*g.x*(1.0f/(1.0f + expf(-z.x)));
    v.y = f*o.y*g.y*(1.0f/(1.0f + expf(-z.y)));
    v.z = f*o.z*g.z*(1.0f/(1.0f + expf(-z.z)));
    v.w = f*o.w*g.w*(1.0f/(1.0f + expf(-z.w)));

    float d;
    const uint32_t w = pp_quantize(v, lane, d);
    *(uint32_t *) (a.y + (int64_t) h*4*a.ys + pp_y_word(lane, t, a.ys)) = w;
    if ((lane & 7) == 0) {
        *(float *) (a.y + (int64_t) h*4*a.ys + pp_y_scale(lane, t, a.ys)) = d;
    }
}

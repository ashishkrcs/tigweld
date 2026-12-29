#pragma once

#include "common.cuh"
#include "common-reduce.cuh"
#include "q8-store.cuh"
#include "wait-host.cuh"

#include <cstdint>

// The small ops on both sides of an FFN that the device and the CPU compute together, as one kernel for each side:
//   s   = x + rows                      rows: the part of the CPU as BF16, only after the FFN
//   dst = RMS_NORM(s) * w1 + y          the norm can take a unit vector out of s, see ggml_rms_norm_dir
//   out = RMS_NORM(dst) * w2            as float, as q8_1 rows for the matmuls and as q8_K rows for the CPU
// The rows can be read from host memory and the q8_K rows can be written to it, without a copy.

struct ffn_ends_args {
    const float * x;
    const uint2 * rows;
    const uint32_t * flag;     // of the host, not 0 when the rows are complete. Can be null, then they are
    uint32_t    * late;
    const float * dir;
    const float * w1;
    const float * y;
    const float * w2;
    float       * dst;
    float       * out;         // can be null, like the next three
    block_q8_1  * out_q8;
    uint32_t    * out_q8_K[2]; // block_q8_K, one of them can be host memory
    int           n;           // values per row
    float         dir_scale;
    float         eps1;
    float         eps2;
};

// a warp has 4 groups of 128 values of a row, a lane has 4 values of each of them
static constexpr int FFN_ENDS_WARP      = 512;
static constexpr int FFN_ENDS_MAX_WARPS = 32;
static constexpr int FFN_ENDS_MAX_ROWS  = 8;
static constexpr int FFN_ENDS_Q8_K      = sizeof(block_q8_K)/sizeof(uint32_t);
static_assert(sizeof(block_q8_K) == sizeof(float) + QK_K + QK_K/16*sizeof(int16_t), "wrong q8_K block size");

static __device__ __forceinline__ float ffn_ends_dot(const float4 a, const float4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}

// block_q8_K from 256 values, 8 per lane, by the formula of quantize_row_q8_K
static __device__ __forceinline__ void q8_K_store(uint32_t * y, const float4 v0, const float4 v1) {
    const int   lane = threadIdx.x % WARP_SIZE;
    const float hi   = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)), fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    const float lo   = fminf(fminf(fminf(v0.x, v0.y), fminf(v0.z, v0.w)), fminf(fminf(v1.x, v1.y), fminf(v1.z, v1.w)));
    const float amax = warp_reduce_max(fmaxf(hi, -lo));
    // the largest size becomes -127
    const float m      = ggml_cuda_any(hi == amax) ? amax : -amax;
    const float iscale = amax > 0.0f ? -127.0f/m : 0.0f;

    const auto store = [&](const float4 v, const int j) {
        const int q0 = __float2int_rn(iscale*v.x);
        const int q1 = __float2int_rn(iscale*v.y);
        const int q2 = __float2int_rn(iscale*v.z);
        const int q3 = __float2int_rn(iscale*v.w);
        y[1 + j*WARP_SIZE + lane] = (uint32_t) (q0 & 0xFF) | (uint32_t) (q1 & 0xFF) << 8 | (uint32_t) (q2 & 0xFF) << 16 | (uint32_t) q3 << 24;
        // 4 lanes have the 16 values of a sum
        const int sum = warp_reduce_sum<4>(q0 + q1 + q2 + q3);
        if (lane % 4 == 0) {
            ((int16_t *) (y + 1 + QK_K/4))[j*8 + lane/4] = (int16_t) sum;
        }
    };
    store(v0, 0);
    store(v1, 1);
    if (lane == 0) {
        *(float *) y = amax > 0.0f ? -m/127.0f : 0.0f;
    }
}

// n words from shared memory, each store of a warp fills one line of 128 bytes: short writes are slow over PCIe
static __device__ __forceinline__ void ffn_ends_store_lines(uint32_t * dst, const uint32_t * s, const int n) {
    const int skip = ((uintptr_t) dst / sizeof(uint32_t)) % 32;
    for (int i = (int) threadIdx.x - skip; i < n; i += blockDim.x) {
        if (i >= 0) {
            dst[i] = s[i];
        }
    }
}

// a block per row
// The memory of dst and out can be the one of x or y: a lane reads its values of a row before it writes them, and no other lane reads them
template <bool has_rows, bool has_dir, bool has_q8_K>
static __global__ void ffn_ends(const ffn_ends_args a) {
    extern __shared__ float2 s_mem[]; // sums, sums, then a row of q8_K blocks

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = blockIdx.x;
    const int i0   = warp*(FFN_ENDS_WARP/4) + lane;
    const int n4   = a.n/4;

    float4 s [4];
    float4 y [4];
    float4 w1[4];
    float4 w2[4];
    float4 v [4];
    uint2  r [4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = i0 + k*WARP_SIZE;
        s [k] = ((const float4 *) a.x)[row*n4 + i];
        y [k] = ((const float4 *) a.y)[row*n4 + i];
        w1[k] = ((const float4 *) a.w1)[i];
        w2[k] = ((const float4 *) a.w2)[i];
        if constexpr (has_dir) {
            v[k] = ((const float4 *) a.dir)[i];
        }
    }
    if constexpr (has_rows) {
        if (a.flag != nullptr) {
            if (threadIdx.x == 0) {
                ggml_cuda_wait_host(a.flag, a.late);
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            r[k] = a.rows[row*n4 + i0 + k*WARP_SIZE];
        }
    }

    float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if constexpr (has_rows) {
            s[k].x += __uint_as_float(r[k].x << 16);
            s[k].y += __uint_as_float(r[k].x & 0xFFFF0000u);
            s[k].z += __uint_as_float(r[k].y << 16);
            s[k].w += __uint_as_float(r[k].y & 0xFFFF0000u);
        }
        sum.x += ffn_ends_dot(s[k], s[k]);
        if constexpr (has_dir) {
            sum.y += ffn_ends_dot(s[k], v[k]);
        }
    }
    float f = 0.0f;
    if constexpr (has_dir) {
        sum   = block_reduce<block_reduce_method::SUM>(sum, s_mem);
        f     = a.dir_scale*sum.y;
        sum.x = fmaxf(sum.x - (2.0f - a.dir_scale)*a.dir_scale*sum.y*sum.y, 0.0f);
    } else {
        sum.x = block_reduce<block_reduce_method::SUM>(sum.x, (float *) s_mem);
    }
    const float scale1 = rsqrtf(sum.x/a.n + a.eps1);

    float sum2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if constexpr (has_dir) {
            s[k].x -= f*v[k].x;
            s[k].y -= f*v[k].y;
            s[k].z -= f*v[k].z;
            s[k].w -= f*v[k].w;
        }
        s[k].x = scale1*s[k].x*w1[k].x + y[k].x;
        s[k].y = scale1*s[k].y*w1[k].y + y[k].y;
        s[k].z = scale1*s[k].z*w1[k].z + y[k].z;
        s[k].w = scale1*s[k].w*w1[k].w + y[k].w;
        sum2 += ffn_ends_dot(s[k], s[k]);
        ((float4 *) a.dst)[row*n4 + i0 + k*WARP_SIZE] = s[k];
    }
    sum2 = block_reduce<block_reduce_method::SUM>(sum2, (float *) (s_mem + FFN_ENDS_MAX_WARPS)); // its own memory: other warps can still read the first sums
    const float scale2 = rsqrtf(sum2/a.n + a.eps2);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        s[k].x *= scale2*w2[k].x;
        s[k].y *= scale2*w2[k].y;
        s[k].z *= scale2*w2[k].z;
        s[k].w *= scale2*w2[k].w;
    }
    if (a.out != nullptr) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ((float4 *) a.out)[row*n4 + i0 + k*WARP_SIZE] = s[k];
        }
    }
    if (a.out_q8 != nullptr) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q8_store4(a.out_q8 + row*(a.n/QK8_1), i0 + k*WARP_SIZE, s[k]);
        }
    }
    if constexpr (has_q8_K) {
        uint32_t * s_row = (uint32_t *) (s_mem + 2*FFN_ENDS_MAX_WARPS);
        q8_K_store(s_row + (2*warp + 0)*FFN_ENDS_Q8_K, s[0], s[1]);
        q8_K_store(s_row + (2*warp + 1)*FFN_ENDS_Q8_K, s[2], s[3]);
        __syncthreads();
        const int n_words = a.n/QK_K*FFN_ENDS_Q8_K;
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            if (a.out_q8_K[d] != nullptr) {
                ffn_ends_store_lines(a.out_q8_K[d] + row*n_words, s_row, n_words);
            }
        }
    }
}

// F32 rows as q8_K rows, a warp per q8_K block
static __global__ void quantize_q8_K(const float * x, uint32_t * y, const int n_blocks) {
    for (int b = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE; b < n_blocks; b += gridDim.x*(blockDim.x/WARP_SIZE)) {
        const float4 * v = (const float4 *) (x + b*QK_K) + threadIdx.x % WARP_SIZE;
        q8_K_store(y + b*FFN_ENDS_Q8_K, v[0], v[WARP_SIZE]);
    }
}

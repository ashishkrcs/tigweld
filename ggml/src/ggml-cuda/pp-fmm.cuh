#pragma once

// Matmuls with BF16 or F32 weights for the large batches of a prompt, with the m16n8k8 FP16 MMA (Turing) and FP32 sums.
// Both sides go to FP16 in the kernel: BF16 weights keep all their bits, the activations are rounded to 11 bits.
// A warp owns a tile of nrg*16 rows x ncg*8 columns, the warps of a block share the cache lines, with split_k > 1 also their sums.

#include "pp-mm.cuh"
#include "pp-qsa.cuh"

constexpr float PP_FMM_SCALE = 16.0f;    // for the weights: an MMA can read FP16 subnormals as zero, this keeps small weights away from them
constexpr float PP_FMM_MAX   = 65504.0f; // larger activations are clamped

// the values k*8 ... k*8 + 7 of a row for lane%4 = k, two for each of 4 MMA steps
// the order of K is not the order of the MMA lanes, but it is the same for the weights and the activations
template <bool bf16>
static __device__ __forceinline__ void pp_fmm_weights(uint32_t (&a)[4], const uint8_t * p) {
    if constexpr (bf16) {
        const uint4 u = *(const uint4 *) p;
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            a[s] = pp_half2(__uint_as_float(w[s] << 16)*PP_FMM_SCALE, __uint_as_float(w[s] & 0xFFFF0000u)*PP_FMM_SCALE);
        }
    } else {
        const float4 u = ((const float4 *) p)[0];
        const float4 v = ((const float4 *) p)[1];
        a[0] = pp_half2(u.x*PP_FMM_SCALE, u.y*PP_FMM_SCALE);
        a[1] = pp_half2(u.z*PP_FMM_SCALE, u.w*PP_FMM_SCALE);
        a[2] = pp_half2(v.x*PP_FMM_SCALE, v.y*PP_FMM_SCALE);
        a[3] = pp_half2(v.z*PP_FMM_SCALE, v.w*PP_FMM_SCALE);
    }
}

static __device__ __forceinline__ uint32_t pp_fmm_half2(const float x, const float y) {
    return pp_half2(fminf(fmaxf(x, -PP_FMM_MAX), PP_FMM_MAX), fminf(fmaxf(y, -PP_FMM_MAX), PP_FMM_MAX));
}

// wr x wc warps per block, split_k: parts of K, summed in shared memory at the end. tmode, dist: see pp_mm_q8_kernel, in steps of 32 values
// w: weights with the row stride rs in bytes, x: activations with the column stride xs in floats, nk32: K/32
template <bool bf16, int nrg, int ncg, int wr, int wc, int split_k, int tmode, int dist>
__global__ void __launch_bounds__(32*wr*wc*split_k, 1) pp_fmm_kernel(
        const uint8_t * __restrict__ w, const float * __restrict__ x, float * __restrict__ dst,
        const int64_t rs, const int xs, const int64_t ds, const int nk32, const int ncols) {
    constexpr int WB = bf16 ? 64 : 128; // bytes of a row per step

    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const int lk   = lane & 3;

    const int wtile = threadIdx.y % (wr*wc);
    const int part  = threadIdx.y / (wr*wc);

    const int row0 = (blockIdx.y*wr + wtile % wr)*nrg*16;
    const int col0 = (blockIdx.x*wc + wtile / wr)*ncg*8;

    float s[nrg][ncg][4];
#pragma unroll
    for (int r = 0; r < nrg; ++r) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            s[r][c][0] = s[r][c][1] = s[r][c][2] = s[r][c][3] = 0.0f;
        }
    }

    const int k_begin = nk32*part/split_k;
    const int k_end   = nk32*(part + 1)/split_k;

    // the first column of this lane, a column behind the last one reads a column that exists
    const int       c_max = ncols - 1 - (col0 + li);
    const uint8_t * wp    = w + (int64_t) (row0 + li)*rs + (int64_t) k_begin*WB + lk*(WB/4);
    const float   * xp    = x + (int64_t) min(col0 + li, ncols - 1)*xs + k_begin*32 + lk*8;

    constexpr int n_tx = ncg*8*4/32/wr > 1 ? ncg*8*4/32/wr : 1;         // touches per warp for the columns, 128 bytes per step each
    constexpr int n_tw = nrg*16*(WB/32)/32/wc > 1 ? nrg*16*(WB/32)/32/wc : 1; // and for the rows
    pp_touch<tmode> t_x[n_tx];
    pp_touch<tmode> t_w[n_tw];
    uint32_t acc = 0;

    if (col0 < ncols) {
        for (int k = k_begin; k < k_end; ++k) {
            if constexpr (tmode > 0) {
                // the warps that share columns or rows touch each its part of them, one sector of 32 bytes per lane
                const int kn = k + dist < k_end ? k + dist : k;
#pragma unroll
                for (int t = 0; t < n_tx; ++t) {
                    const int sec = ((wtile % wr)*n_tx + t)*32 + lane;
                    t_x[t]((const uint8_t *) (x + (int64_t) min(col0 + (sec >> 2), ncols - 1)*xs + kn*32) + (sec & 3)*32, acc);
                }
#pragma unroll
                for (int t = 0; t < n_tw; ++t) {
                    const int sec = ((wtile / wr)*n_tw + t)*32 + lane;
                    t_w[t](w + (int64_t) (row0 + sec/(WB/32))*rs + (int64_t) kn*WB + (sec % (WB/32))*32, acc);
                }
            }

            uint32_t a[nrg][2][4];
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                pp_fmm_weights<bf16>(a[r][0], wp + (r*16 + 0)*rs);
                pp_fmm_weights<bf16>(a[r][1], wp + (r*16 + 8)*rs);
            }
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const float4 * q = (const float4 *) (xp + (c*8 <= c_max ? c*8*xs : 0));
                const float4   u = q[0];
                const float4   v = q[1];
                const uint32_t b[4] = { pp_fmm_half2(u.x, u.y), pp_fmm_half2(u.z, u.w), pp_fmm_half2(v.x, v.y), pp_fmm_half2(v.z, v.w) };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int r = 0; r < nrg; ++r) {
                        pp_mma_f16(s[r][c], a[r][0][i], a[r][1][i], b[i]);
                    }
                }
            }
            wp += WB;
            xp += 32;
        }
    }

    if constexpr (split_k > 1) {
        // the parts hand their sums to part 0, 8 rows of a group at a time
        extern __shared__ float2 pp_fmm_sh[];
        const int nt = wr*wc;
#pragma unroll
        for (int r = 0; r < nrg*2 + (tmode == 2); ++r) {
            const bool sums = r < nrg*2;
            const int  g    = (r >> 1) % nrg;
            const int  h    = (r & 1)*2;
            if (part > 0) {
                if (sums) {
#pragma unroll
                    for (int c = 0; c < ncg; ++c) {
                        pp_fmm_sh[(((part - 1)*nt + wtile)*ncg + c)*32 + lane] = make_float2(s[g][c][h], s[g][c][h + 1]);
                    }
                } else {
                    pp_fmm_sh[((part - 1)*nt + wtile)*32 + lane].x = __uint_as_float(acc);
                }
            }
            __syncthreads();
            if (part == 0) {
#pragma unroll
                for (int o = 0; o < split_k - 1; ++o) {
                    if (sums) {
#pragma unroll
                        for (int c = 0; c < ncg; ++c) {
                            const float2 v = pp_fmm_sh[((o*nt + wtile)*ncg + c)*32 + lane];
                            s[g][c][h + 0] += v.x;
                            s[g][c][h + 1] += v.y;
                        }
                    } else {
                        acc ^= __float_as_uint(pp_fmm_sh[(o*nt + wtile)*32 + lane].x);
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
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (col0 + c*8 + lk*2 + e < ncols) {
#pragma unroll
                for (int r = 0; r < nrg; ++r) {
                    d[(c*8 + e)*ds + r*16 + 0] = s[r][c][e + 0]*(1.0f/PP_FMM_SCALE);
                    d[(c*8 + e)*ds + r*16 + 8] = s[r][c][e + 2]*(1.0f/PP_FMM_SCALE);
                }
            }
        }
    }

    // keeps the touch loads alive. When it is true it stores a value that is already there
    if (tmode == 2 && acc == 0x9E3779B9u && col0 + lk*2 < ncols) {
        d[0] = s[0][0][0]*(1.0f/PP_FMM_SCALE);
    }
}

struct pp_fmm_dims {
    int64_t k;      // columns of the weights, multiple of 32
    int64_t rows;   // multiple of 64
    int64_t cols;
    int64_t rs;     // row stride of the weights in bytes
    int64_t xs;     // column stride of the activations in floats
    int64_t ds;     // column stride of the result in floats
};

template <bool bf16, int wr, int wc, int split_k>
static void pp_fmm_launch_t(const uint8_t * w, const float * x, float * dst, const pp_fmm_dims & d, cudaStream_t stream) {
    const dim3   grid((d.cols + 64*wc - 1)/(64*wc), d.rows/(64*wr));
    const size_t smem = (split_k - 1)*wr*wc*8*32*sizeof(float2);
    pp_fmm_kernel<bf16, 4, 8, wr, wc, split_k, 1, 2><<<grid, dim3(32, wr*wc*split_k), smem, stream>>>(w, x, dst, d.rs, d.xs, d.ds, d.k/32, d.cols);
}

template <bool bf16>
static void pp_fmm_launch(const uint8_t * w, const float * x, float * dst, const pp_fmm_dims & d, cudaStream_t stream) {
    const int64_t n_tiles = (d.cols + 63)/64*(d.rows/64);
    if (n_tiles >= 1024 && d.rows % 128 == 0) {
        pp_fmm_launch_t<bf16, 2, 4, 1>(w, x, dst, d, stream);
    } else if (n_tiles >= 128 && d.rows % 256 == 0) {
        pp_fmm_launch_t<bf16, 4, 1, 2>(w, x, dst, d, stream);
    } else {
        pp_fmm_launch_t<bf16, 1, 1, 8>(w, x, dst, d, stream);
    }
}

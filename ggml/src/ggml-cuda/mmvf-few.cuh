#pragma once

// Matmul of a BF16 or F32 matrix with 1 to 8 columns.
// mul_mat_vec_f has a block per row, and each block reads all the columns of src1 again. An RTX 2070 holds about 140 of these blocks, so 512 rows need 4 rounds
// that wait for the memory one after the other. Here one block per SM keeps its part of src1 in registers and requests 8 rows at a time.
// The order of the additions is that of mul_mat_vec_f, so the results have the same bits.

#include "common.cuh"
#include "common-math.cuh"
#include "mmvq-few.cuh"

#include <cstdint>

static constexpr int MMVF_FEW_THREADS = 512;

// 2 values of the matrix
template <typename T> struct mmvf_few_pair;

template <> struct mmvf_few_pair<float> {
    float2 v;
    __device__ __forceinline__ void load(const void * p, const size_t i) {
        // volatile keeps the place of the load, the compiler would move it to the first use
        asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"((const float2 *) p + i));
    }
    __device__ __forceinline__ float2 get() const { return v; }
};

template <> struct mmvf_few_pair<nv_bfloat16> {
    uint32_t v;
    __device__ __forceinline__ void load(const void * p, const size_t i) {
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"((const uint32_t *) p + i));
    }
    __device__ __forceinline__ float2 get() const { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u)); }
};

// n sums over a warp with the tree of warp_reduce_sum, bit 16 first
template <int n, int bit = 16>
static __device__ __forceinline__ void mmvf_few_reduce(float * v, const int lane) {
    if constexpr (bit > 0) {
        if constexpr (n == 1) {
            v[0] += __shfl_xor_sync(0xffffffff, v[0], bit);
            mmvf_few_reduce<1, bit/2>(v, lane);
        } else {
            const bool hi = lane & bit;
#pragma unroll
            for (int i = 0; i < n/2; ++i) {
                const float keep = hi ? v[2*i + 1] : v[2*i];
                const float send = hi ? v[2*i] : v[2*i + 1];
                v[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
            }
            mmvf_few_reduce<n/2, bit/2>(v, lane);
        }
    }
}

// the sum that a lane has after mmvf_few_reduce<n, bit>
static __device__ __forceinline__ int mmvf_few_sum_of(const int n, const int lane, int bit = 16) {
    int k = 0;
    for (int b = 1; b < n; b *= 2, bit /= 2) {
        k += lane & bit ? b : 0;
    }
    return k;
}

// the sum of the sums of 8 warps in the order of the second reduction of mul_mat_vec_f, which adds zeros first
static __device__ __forceinline__ float mmvf_few_total(const float (&p)[8]) {
    return (((p[0] + 0.0f) + (p[4] + 0.0f)) + ((p[2] + 0.0f) + (p[6] + 0.0f))) + (((p[1] + 0.0f) + (p[5] + 0.0f)) + ((p[3] + 0.0f) + (p[7] + 0.0f)));
}

// The rows of a matrix times the columns of y. A block has sets of nwarps warps, set i does the rows row0 + k*step.
// nwarps: warps that share a row, nc: pairs of values of a row per thread, nr: rows that a thread requests at a time
// addr(row): the first value of a row, store(row, j, v): takes the product with column j < n_cols <= nt
// s_part: [sets][nwarps][nk*nt2], nk: max. number of rows of a set
template <typename T, int nt, int nwarps, int nc, int nr, typename Addr, typename Store>
static __device__ __forceinline__ void mmvf_few_rows(const float * y, const int stride_col_y, const int n_cols, const int nrows, float * s_part, const Addr & addr, const Store & store) {
    constexpr int nt2   = mmvq_few_pow2(nt);
    constexpr int nv    = nr*nt2;
    constexpr int ng    = WARP_SIZE*nwarps; // threads that share a row
    constexpr int nsets = MMVF_FEW_THREADS/ng;
    static_assert(nv <= WARP_SIZE && nwarps <= 8);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int it   = tid % ng;
    const int row0 = blockIdx.x*nsets + tid/ng;
    const int step = gridDim.x*nsets;
    const int nk   = (nrows + step - 1)/step;

    float * part = s_part + (tid/ng)*nwarps*nk*nt2;

    mmvf_few_pair<T> w[nr][nc];
    const auto load = [&](const int i, const int k) {
        const int row = row0 + k*step;
        if (row < nrows) {
            const auto * p = addr(row);
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[i][c].load(p, c*ng + it);
            }
        } else {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[i][c] = {}; // the sums are not used
            }
        }
    };
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        load(i, i);
    }

    float2 y2[nt][nc];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            y2[j][c] = j < n_cols ? ((const float2 *) (y + j*stride_col_y))[c*ng + it] : make_float2(0.0f, 0.0f);
        }
    }

    for (int k = 0; k < nk; k += nr) {
        float v[nv];
#pragma unroll
        for (int i = 0; i < nr; ++i) {
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                float s = 0.0f;
                if (j < nt) {
#pragma unroll
                    for (int c = 0; c < nc; ++c) {
                        const float2 p = w[i][c].get();
                        ggml_cuda_mad(s, p.x, y2[j][c].x);
                        ggml_cuda_mad(s, p.y, y2[j][c].y);
                    }
                }
                v[i*nt2 + j] = s;
            }
            // the next rows are on their way while the sums are added
            if (k + nr < nk) {
                load(i, k + nr + i);
            }
        }
        mmvf_few_reduce<nv>(v, lane);
        const int i = k*nt2 + mmvf_few_sum_of(nv, lane);
        if (lane % (WARP_SIZE/nv) == 0 && i < nk*nt2) {
            part[(it/WARP_SIZE)*nk*nt2 + i] = v[0];
        }
    }

    __syncthreads();
    for (int i = it; i < nk*nt2; i += ng) {
        const int j   = i % nt2;
        const int row = row0 + (i/nt2)*step;
        if (j < n_cols && row < nrows) {
            float p[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                p[n] = n < nwarps ? part[n*nk*nt2 + i] : 0.0f;
            }
            store(row, j, mmvf_few_total(p));
        }
    }
}

template <typename T, int nt, int nwarps, int nc, int nr>
__launch_bounds__(MMVF_FEW_THREADS, 1)
static __global__ void mul_mat_vec_f_few(const T * x, const float * y, float * dst, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    extern __shared__ float s_part[];
    mmvf_few_rows<T, nt, nwarps, nc, nr>(y, stride_col_y, nt, nrows, s_part,
        [&](const int row) { return x + (size_t) row*stride_row; },
        [&](const int row, const int j, const float v) { dst[j*stride_col_dst + row] = v; });
}

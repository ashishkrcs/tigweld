#pragma once

// Matmul of a Q8_0 or Q6_K matrix with a few columns, for GPUs where the load units are the limit (Turing has 16 per SM).
// mul_mat_vec_q splits a block of 32 values between threads and reads src1 again for every 1 or 2 rows, that is about 22 loads for 16 bytes of weights.
// Here each thread owns 32 values of the row, keeps its part of all the columns of src1 in registers and goes down the rows.

#include "common.cuh"
#include "common-math.cuh"
#include "next-read.cuh"

#include <cstdint>

// exact for |s| < 2^22, the conversion instruction has a quarter of the throughput of these two
static __device__ __forceinline__ float mmvq_few_i2f(const int s) {
    return __int_as_float(s + 0x4B400000) - 12582912.0f;
}

static __device__ __forceinline__ float mmvq_few_h2f(const uint32_t h) {
    return __half2float(__ushort_as_half((unsigned short) h));
}

// n ints at p, or at p + 2 bytes if half is set; p is aligned to 4 bytes
template <int n>
static __device__ __forceinline__ void mmvq_few_load(const uint32_t * p, const bool half, uint32_t * v) {
    uint32_t w = p[0];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const uint32_t next = p[i + 1];
        v[i] = __funnelshift_rc(w, next, half ? 16 : 0);
        w = next;
    }
}

static constexpr __host__ __device__ int mmvq_few_pow2(const int n) {
    return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
}

template <ggml_type type> struct mmvq_few_type;

template <> struct mmvq_few_type<GGML_TYPE_Q8_0> {
    static constexpr int ny = 1; // blocks of src1 per thread

    // position of the values of thread ib in a row
    static __device__ __forceinline__ int y_block(const int ib, const int)      { return ib; }
    static __device__ __forceinline__ int y_int  (const int,    const int i)    { return i; }
    static constexpr float y_scale = 1.0f;

    // reads 8 ints of values and the scale of each block of src1
    static __device__ __forceinline__ void load(const char * row, const int ib, int (&v)[8], float (&s)[ny]) {
        const bool   odd = ib & 1;
        const char * b   = row + ib*sizeof(block_q8_0);
        // the values of an even block start in the middle of an int
        const uint32_t * p = (const uint32_t *) (b + (odd ? 2 : 0));
        uint32_t w = p[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // the last int of an odd block would be the first one of the next block
            const uint32_t next = i < 7 || !odd ? p[i + 1] : 0;
            v[i] = (int) __funnelshift_rc(w, next, odd ? 0 : 16);
            w = next;
        }
        s[0] = mmvq_few_h2f(*(const uint16_t *) b);
    }
};

template <> struct mmvq_few_type<GGML_TYPE_Q6_K> {
    static constexpr int ny = 2;

    // 8 threads per block of 256: half of the block (4), low or high 32 values of ql (2), first or last 16 of them (1)
    static __device__ __forceinline__ int y_block(const int ib, const int k) { return (ib >> 3)*8 + ((ib >> 2) & 1)*4 + ((ib >> 1) & 1) + 2*k; }
    static __device__ __forceinline__ int y_int  (const int ib, const int i) { return (ib & 1)*4 + (i & 3); }
    static constexpr float y_scale = 0.25f; // the values below are times 4

    static __device__ __forceinline__ void load(const char * row, const int ib, int (&v)[8], float (&s)[ny]) {
        const int  ibl = ib >> 3;
        const int  h   = (ib >> 2) & 1;
        const int  g   = (ib >> 1) & 1;
        const int  p   = ib & 1;
        const bool odd = ibl & 1; // the size of a block is a multiple of 2 only
        const char * b = row + ibl*sizeof(block_q6_K);

        uint32_t ql[4];
        uint32_t qh[4];
        mmvq_few_load<4>((const uint32_t *) (b + offsetof(block_q6_K, ql) + h*64 + g*32 + p*16 - (odd ? 2 : 0)), odd, ql);
        mmvq_few_load<4>((const uint32_t *) (b + offsetof(block_q6_K, qh) + h*32        + p*16 - (odd ? 2 : 0)), odd, qh);

        // 6 bits as (q - 32)*4 in each byte: the 2 high bits on top, the highest one inverted
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]     = (int) ((((ql[i] << 2) & 0x3C3C3C3C) | ((qh[i] << (6 - 2*g)) & 0xC0C0C0C0)) ^ 0x80808080);
            v[i + 4] = (int) ((((ql[i] >> 2) & 0x3C3C3C3C) | ((qh[i] << (2 - 2*g)) & 0xC0C0C0C0)) ^ 0x80808080);
        }

        const int8_t * sc = (const int8_t *) (b + offsetof(block_q6_K, scales)) + h*8 + 2*g + p;
        const float    d  = mmvq_few_h2f(*(const uint16_t *) (b + offsetof(block_q6_K, d)));
        s[0] = d*mmvq_few_i2f(sc[0]);
        s[1] = d*mmvq_few_i2f(sc[4]);
    }
};

// v[n] of each lane -> the sum of v[k] over groups of n lanes, in the lanes l with l % n == k
// a shuffle moves two values at a time, it has a quarter of the throughput of an addition
template <int n, int bit = 1>
static __device__ __forceinline__ float mmvq_few_reduce(const float * v, const int lane) {
    if constexpr (n == 1) {
        return v[0];
    } else {
        const bool hi = lane & bit;
        float h[n/2];
#pragma unroll
        for (int i = 0; i < n/2; ++i) {
            const float keep = hi ? v[2*i + 1] : v[2*i];
            const float send = hi ? v[2*i] : v[2*i + 1];
            h[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
        }
        return mmvq_few_reduce<n/2, 2*bit>(h, lane);
    }
}

// lanes: threads of a warp that share a row, nwarps: warps that share a row, nsets: groups of warps with rows of their own
// nr: rows that each thread reads at a time
// listed: row i of the result is row list[i] of the matrix
template <ggml_type type, int ncols, int lanes, int nwarps, int nsets, int nr, bool listed>
__launch_bounds__(32*nwarps*nsets, 1)
static __global__ void mul_mat_vec_q_few(
        const char * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int32_t * __restrict__ list,
        const int nrows, const int rows_per_set, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const ggml_cuda_next_read next, const int next_blocks) {
    typedef mmvq_few_type<type> T;
    constexpr int groups = 32/lanes;  // rows side by side in a warp
    constexpr int rpi    = nr*groups; // rows per iteration
    constexpr int nv     = nr*mmvq_few_pow2(ncols);
    constexpr int max_rows = nwarps > 1 ? 32 : 1;
    static_assert(nv <= lanes);

    const int lane = threadIdx.x;
    const int set  = threadIdx.y/nwarps;
    const int warp = threadIdx.y%nwarps;
    const int g    = lane/lanes;
    const int ib   = lanes*warp + lane%lanes;

    int   u [ncols][8];
    float du[ncols][T::ny];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const block_q8_1 * yj = y + j*stride_col_y;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[j][i] = ((const int *) yj[T::y_block(ib, i*T::ny/8)].qs)[T::y_int(ib, i)];
        }
#pragma unroll
        for (int k = 0; k < T::ny; ++k) {
            du[j][k] = T::y_scale*mmvq_few_h2f(*(const uint16_t *) &yj[T::y_block(ib, k)].ds);
        }
    }

    // partial sums of the warps
    __shared__ float part[nsets][nwarps][max_rows*ncols];

    const int row0 = (blockIdx.x*nsets + set)*rows_per_set;
    const int row1 = min(row0 + rows_per_set, nrows);

    for (int r = row0; r < row1; r += rpi) {
        float v[nv];
#pragma unroll
        for (int k = 0; k < nr; ++k) {
            const int row = min(r + g*nr + k, nrows - 1);
            int   q[8];
            float s[T::ny];
            const int row_x = listed ? list[row] : row;
            T::load(x + (size_t) max(row_x, 0)*stride_row, ib, q, s);
            if (listed && row_x < 0) {
                // no matrix is selected
#pragma unroll
                for (int b = 0; b < T::ny; ++b) {
                    s[b] = 0.0f;
                }
            }
#pragma unroll
            for (int j = 0; j < mmvq_few_pow2(ncols); ++j) {
                float sum = 0.0f;
                if (j < ncols) {
#pragma unroll
                    for (int b = 0; b < T::ny; ++b) {
                        int si = 0;
#pragma unroll
                        for (int i = b*8/T::ny; i < (b + 1)*8/T::ny; ++i) {
                            si = ggml_cuda_dp4a(q[i], u[j][i], si);
                        }
                        sum += mmvq_few_i2f(si)*(s[b]*du[j][b]);
                    }
                }
                v[k*mmvq_few_pow2(ncols) + j] = sum;
            }
        }
        float s = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
        for (int b = nv; b < lanes; b *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, b);
        }

        const int l = lane%lanes;
        if (l < nv) {
            const int row = r + g*nr + l/mmvq_few_pow2(ncols);
            const int j   = l%mmvq_few_pow2(ncols);
            if (j < ncols && row < row1) {
                if constexpr (nwarps > 1) {
                    part[set][warp][(row - row0)*ncols + j] = s;
                } else {
                    dst[j*stride_col_dst + row] = s;
                }
            }
        }
    }

    // the last blocks have no other blocks behind them
    const int ib_next = (int) blockIdx.x - (int) (gridDim.x - next_blocks);
    if (ib_next >= 0) {
        constexpr int n_threads = 32*nwarps*nsets;
        ggml_cuda_ask_next(next, ib_next*n_threads + 32*threadIdx.y + lane, next_blocks*n_threads);
    }

    if constexpr (nwarps > 1) {
        __syncthreads();
        const int n = (row1 - row0)*ncols;
        for (int i = 32*warp + lane; i < n; i += 32*nwarps) {
            float s = part[set][0][i];
#pragma unroll
            for (int w = 1; w < nwarps; ++w) {
                s += part[set][w][i];
            }
            dst[(i%ncols)*stride_col_dst + row0 + i/ncols] = s;
        }
    }
}

#pragma once

// Matmul of a Q8_0 matrix with a few columns, as mul_mat_vec_q_few, with one or two big blocks per SM and the rows dealt out in turn.
// mul_mat_vec_q_few gives each block a part of the matrix. Its registers allow 5 of its blocks per SM, so a matrix of 2048 rows takes one and a half rounds of blocks,
// and the memory sees a stream of reads for each block. Here all the blocks run at the same time and read rows that are neighbors, so the reads go through the matrix as one front.
// The next rows are requested as soon as the registers of the last ones are free.
// The order of the additions is that of mul_mat_vec_q_few, so the results have the same bits.

#include "hc-mix.cuh"

// lanes: threads of a warp that share a row, nwarps: warps that share a row, nr: rows that a thread requests at a time
// turn: the rows of a group of threads are dealt out in turn, else they are neighbors
template <int nt, int lanes, int nwarps, int nr, int threads, bool turn = true>
__launch_bounds__(threads, 1)
static __global__ void mul_mat_vec_q8_front(
        const char * x, const block_q8_1 * y, float * dst, const int nrows, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    constexpr int nt2   = mmvq_few_pow2(nt);
    constexpr int nv    = nr*nt2;
    constexpr int ng    = lanes*nwarps; // threads that share a row
    constexpr int nsets = threads/ng;
    static_assert(nv <= lanes && (lanes == WARP_SIZE || nwarps == 1));

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int it   = tid % ng;
    const int set  = blockIdx.x*nsets + tid/ng;
    const int step = gridDim.x*nsets;
    const int nk   = (nrows + step - 1)/step; // max. number of rows of a set
    const auto row = [&](const int k) { return turn ? set + k*step : set*nk + k; };

    extern __shared__ float s_part[]; // [nsets][nwarps][nk*nt2], not used if nwarps == 1
    float * part = s_part + (tid/ng)*nwarps*nk*nt2;

    hc_mix_block w[nr];
    const auto load = [&](const int i, const int k) {
        if (row(k) < nrows) {
            w[i].load(x + (size_t) row(k)*stride_row, it);
        } else {
            w[i] = {}; // the sums are not used
        }
    };
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        load(i, i);
    }

    int   u [nt][8];
    float du[nt];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
        const block_q8_1 & b = y[j*stride_col_y + it];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[j][i] = ((const int *) b.qs)[i];
        }
        du[j] = mmvq_few_h2f(*(const uint16_t *) &b.ds);
    }

    for (int k = 0; k < nk; k += nr) {
        float v[nv];
#pragma unroll
        for (int i = 0; i < nr; ++i) {
            int q[8];
            const float s = w[i].values(it, q);
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                float sum = 0.0f;
                if (j < nt) {
                    int si = 0;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        si = ggml_cuda_dp4a(q[n], u[j][n], si);
                    }
                    sum += mmvq_few_i2f(si)*(s*du[j]);
                }
                v[i*nt2 + j] = sum;
            }
            if (k + nr < nk) {
                load(i, k + nr + i);
            }
        }
        float s = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
        for (int b = nv; b < lanes; b *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, b);
        }
        const int l = lane % lanes;
        if (l < nv && k + l/nt2 < nk) {
            if constexpr (nwarps > 1) {
                part[(it/WARP_SIZE)*nk*nt2 + k*nt2 + l] = s;
            } else if (l % nt2 < nt && row(k + l/nt2) < nrows) {
                dst[(l % nt2)*stride_col_dst + row(k + l/nt2)] = s;
            }
        }
    }

    if constexpr (nwarps > 1) {
        __syncthreads();
        for (int i = it; i < nk*nt2; i += ng) {
            const int j = i % nt2;
            if (j < nt && row(i/nt2) < nrows) {
                float s = part[i];
#pragma unroll
                for (int n = 1; n < nwarps; ++n) {
                    s += part[n*nk*nt2 + i];
                }
                dst[j*stride_col_dst + row(i/nt2)] = s;
            }
        }
    }
}

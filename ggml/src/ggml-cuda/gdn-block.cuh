#pragma once

// One kernel for all of a recurrent layer between its input matmul and its output matmul, for small batches of one sequence:
//   q, k, v = silu(conv of [window | x]), q and k with RMS norm and scale, beta and gate from a matmul with the input of the layer,
//   the gated delta net with the replay of the pending tokens, out = its RMS norm * gamma * sigmoid(z), and the q8_1 rows of out
// As 7 kernels (3 copies of pending rows, ssm_conv_state_f32, mul_mat_vec_f, gated_delta_net_cuda, norm_gate_q8) half of the time goes to starts, ends and repeated reads of q and k.
// Here a block has the state of a V head in registers, so a thread reads the rows of q and k once for all its columns.
// The operations and their order are the same as in the separate kernels, so the results have the same bits.

#include "common.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mmvf-few.cuh"
#include "next-read.cuh"
#include "q8-store.cuh"
#include "unary.cuh"

#include <cstdint>

static constexpr int GDN_BLOCK_EMBD     = 2048;
static constexpr int GDN_BLOCK_DIM      = 128; // of a head
static constexpr int GDN_BLOCK_V        = 32;  // V heads, each has a block
static constexpr int GDN_BLOCK_K        = 16;  // K heads and Q heads, each belongs to V heads i and i + 16
static constexpr int GDN_BLOCK_CHANNELS = (2*GDN_BLOCK_K + GDN_BLOCK_V)*GDN_BLOCK_DIM;
static constexpr int GDN_BLOCK_WINDOW   = 3;   // columns of the conv before the first token
static constexpr int GDN_BLOCK_TOKENS   = 8;   // max. batch
static constexpr int GDN_BLOCK_PEND     = 8;   // max. number of pending tokens

struct gdn_block_args {
    const float   * cur;         // [embd, nt]
    const void    * beta_alpha;  // [embd, 2*V], F32 or BF16
    const float   * x;           // [channels, nt] with stride_x: q, k, v
    const float   * z;           // [V*dim, nt] with stride_z
    const float   * conv;        // [window + 1, channels]
    const float   * dt;          // [V]
    const float   * a;           // [V]
    const float   * gamma;       // [dim]
    float         * out;         // [V*dim, nt]
    block_q8_1    * out_q8;      // q8_1 rows of out
    const float   * state;       // [dim, dim, V]
    float         * state_out;
    const float   * hist;        // column j of channel c is at c*hist_c + j*hist_j
    float         * hist_out;
    int64_t         hist_c;
    int64_t         hist_j;
    uint32_t      * arrived;     // [K] counters, 0 at first

    // replay
    const int32_t * cols;        // [window] columns of hist
    const int32_t * cell;        // the cell with the pending tokens
    const int32_t * n_rep;       // their number
    const float   * pend[3];     // k [dim, K, n_pend, cells], v [dim, V, n_pend, cells], gates and then betas [V, 2*n_pend, cells]
    float         * pend_out[4]; // for k, v, gate and beta of the new tokens
    int             n_pend;
    bool            keep;        // write the state after the replay and all of [window | x], else the final state and the last columns

    int             stride_x;
    int             stride_z;
    float           eps;
    float           qk_scale;
    float           attn_scale;
    float           out_eps;
    ggml_cuda_next_read next;
};

// volatile keeps the place of the loads, the compiler would move them to the first use
static __device__ __forceinline__ float gdn_block_ld(const float * p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int gdn_block_ld(const int32_t * p) {
    int v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ float4 gdn_block_ld(const float4 * p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// V heads i and i + 16 read the same pending rows of k and columns of the conv, head i writes them when the other one has read them
static __device__ __forceinline__ void gdn_block_arrive(uint32_t * counter) {
    asm volatile("red.add.release.gpu.u32 [%0], 1;" :: "l"(counter) : "memory");
}

static __device__ __forceinline__ void gdn_block_wait(uint32_t * counter) {
    uint32_t v;
    do {
        asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
    } while (v == 0);
    *(volatile uint32_t *) counter = 0; // for the next kernel
}

// one token for the nc columns of a thread as in gated_delta_net_cuda, k4 and q4 are the rows of this lane
template <bool attn, int nc>
static __device__ __forceinline__ void gdn_block_step(float (&s)[nc][16], const float4 * k4, const float4 * q4, const float (&v)[nc], const float g, const float beta, float (&out)[nc]) {
    float k[16];
    float q[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 x = k4[i];
        k[4*i + 0] = x.x;
        k[4*i + 1] = x.y;
        k[4*i + 2] = x.z;
        k[4*i + 3] = x.w;
        if constexpr (attn) {
            const float4 y = q4[i];
            q[4*i + 0] = y.x;
            q[4*i + 1] = y.y;
            q[4*i + 2] = y.z;
            q[4*i + 3] = y.w;
        }
    }

    float kv[nc];
#pragma unroll
    for (int c = 0; c < nc; ++c) {
        kv[c] = 0.0f;
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            kv[c] += s[c][r] * k[r];
        }
    }

    float delta[nc];
#pragma unroll
    for (int c = 0; c < nc; ++c) {
        kv[c]    = warp_reduce_sum<8>(kv[c]);
        delta[c] = (v[c] - g * kv[c]) * beta;
        out[c]   = 0.0f;
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            s[c][r] = g * s[c][r] + k[r] * delta[c];
            if constexpr (attn) {
                out[c] += s[c][r] * q[r];
            }
        }
    }
    if constexpr (attn) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            out[c] = warp_reduce_sum<8, true>(out[c]);
        }
    }
}

// T: type of beta_alpha, np: max. number of pending tokens, 0: no replay, nw: warps per block, fewer warps have more columns per thread
template <typename T, int nt, int np, int nw>
__launch_bounds__(nw*WARP_SIZE, 1)
static __global__ void gdn_block(const gdn_block_args a) {
    constexpr int n_threads = nw*WARP_SIZE;
    constexpr int dim = GDN_BLOCK_DIM;
    constexpr int nt2 = mmvq_few_pow2(nt);
    constexpr int nr  = 16;           // rows of a column of the state per lane, 8 lanes have the rows of a column
    constexpr int nc  = dim/(4*nw);   // columns per thread
    constexpr int ni  = (3*dim + n_threads - 1)/n_threads; // channels of the conv per thread
    constexpr int ne  = 2*np*dim/n_threads;                // pending values of k and v per thread
    // 256 threads share a row of beta_alpha. Two such sets share the 2 rows, or with many tokens the tokens: a thread then keeps fewer values
    constexpr bool by_token = nt > 4 && n_threads > 256;
    constexpr int  nk  = by_token ? 2 : 512/n_threads;     // rows of beta_alpha per thread
    constexpr int  ns  = by_token ? 4 : nt;                // tokens per thread
    constexpr int  ns2 = mmvq_few_pow2(ns);
    constexpr int n_window = GDN_BLOCK_WINDOW;

    const int  h     = blockIdx.x;
    const int  hk    = h % GDN_BLOCK_K;
    const bool first = h < GDN_BLOCK_K; // writes what V heads h and h + 16 share
    const int  tid   = threadIdx.x;
    const int  lane  = tid % WARP_SIZE;
    const int  warp  = tid / WARP_SIZE;
    const int  lc    = lane % 8;
    const auto col   = [&](const int c) { return 4*(c*nw + warp) + lane/8; };

    // the rows of a lane side by side: row i is value i/8 of part i%8
    __shared__ float4 s_k[np + nt][8][nr/4];
    __shared__ float4 s_q[nt][8][nr/4];
    __shared__ float4 s_raw[2][nt][dim/4]; // q and k before the norm
    __shared__ float4 s_attn[nt][dim/4];
    __shared__ float  s_v[np + nt][dim];
    __shared__ float  s_g[np + nt];
    __shared__ float  s_beta[np + nt];
    __shared__ float  s_part[2][8][nt2];

    // what the other addresses need comes first
    int cols[n_window];
    int cell  = 0;
    int n_rep = 0;
#pragma unroll
    for (int j = 0; j < n_window; ++j) {
        cols[j] = np > 0 ? gdn_block_ld(a.cols + j) : j;
    }
    if constexpr (np > 0) {
        cell  = gdn_block_ld(a.cell);
        n_rep = gdn_block_ld(a.n_rep);
    }

    // conv: value i is of q, k or v
    const auto channel = [&](const int i) { return i < 2*dim ? (i/dim*GDN_BLOCK_K + hk)*dim + i%dim : (2*GDN_BLOCK_K + h)*dim + i - 2*dim; };
    float4 cw[ni];
    float  cx[ni][nt];
#pragma unroll
    for (int i = 0; i < ni; ++i) {
        const int c = tid + i*n_threads;
        if (c < 3*dim) {
            cw[i] = gdn_block_ld((const float4 *) a.conv + channel(c));
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                cx[i][t] = gdn_block_ld(a.x + t*a.stride_x + channel(c));
            }
        }
    }

    // beta and alpha
    const int it   = tid % 256;
    const int row0 = by_token ? 0 : tid / 256;
    const int t0   = by_token ? tid / 256 * ns : 0;
    mmvf_few_pair<T>     bw[nk][4];
    mmvf_few_pair<float> by[ns][4] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            bw[k][c].load(a.beta_alpha, (size_t) ((row0 + k)*GDN_BLOCK_V + h)*(GDN_BLOCK_EMBD/2) + 256*c + it);
        }
#pragma unroll
        for (int t = 0; t < ns; ++t) {
            if (!by_token || t0 + t < nt) {
                by[t][c].load(a.cur, (size_t) (t0 + t)*(GDN_BLOCK_EMBD/2) + 256*c + it);
            }
        }
    }

    float4 z     = {};
    float4 gamma = {};
    if (warp < nt) {
        z     = gdn_block_ld((const float4 *) (a.z + warp*a.stride_z + h*dim) + lane);
        gamma = gdn_block_ld((const float4 *) a.gamma + lane);
    }
    const bool has_gate = warp == nw - 1 && lane < nt;
    float dt = 0.0f;
    float ga = 0.0f;
    if (has_gate) {
        dt = gdn_block_ld(a.dt + h);
        ga = gdn_block_ld(a.a  + h);
    }

    float s[nc][nr];
    const auto load_state = [&](const int c) {
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            s[c][r] = gdn_block_ld(a.state + (h*dim + col(c))*dim + r*8 + lc);
        }
    };
    // the indices arrive while the first half is requested
#pragma unroll
    for (int c = 0; c < nc/2; ++c) {
        load_state(c);
    }

    float win[ni][n_window];
#pragma unroll
    for (int i = 0; i < ni; ++i) {
        const int c = tid + i*n_threads;
        if (c < 3*dim) {
#pragma unroll
            for (int j = 0; j < n_window; ++j) {
                win[i][j] = gdn_block_ld(a.hist + channel(c)*a.hist_c + cols[j]*a.hist_j);
            }
        }
    }
    float pend[ne + 1];
    if constexpr (np > 0) {
#pragma unroll
        for (int i = 0; i < ne; ++i) {
            const int e = tid + i*n_threads; // k, then v
            const int t = e/dim % np;
            const int n = e < np*dim ? GDN_BLOCK_K*dim : GDN_BLOCK_V*dim;
            if (t < n_rep) {
                pend[i] = gdn_block_ld(a.pend[e < np*dim ? 0 : 1] + (int64_t) (cell*a.n_pend + t)*n + (e < np*dim ? hk : h)*dim + e%dim);
            }
        }
        if (tid < 2*np && tid % np < n_rep) {
            pend[ne] = gdn_block_ld(a.pend[2] + ((2*cell + tid/np)*a.n_pend + tid%np)*GDN_BLOCK_V + h);
        }
    }

#pragma unroll
    for (int c = nc/2; c < nc; ++c) {
        load_state(c);
    }

    {
        constexpr int nv = nk*ns2;
        float v[nv];
#pragma unroll
        for (int k = 0; k < nk; ++k) {
#pragma unroll
            for (int t = 0; t < ns2; ++t) {
                float sum = 0.0f;
                if (t < ns) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 w = bw[k][c].get();
                        const float2 y = by[t][c].get();
                        ggml_cuda_mad(sum, w.x, y.x);
                        ggml_cuda_mad(sum, w.y, y.y);
                    }
                }
                v[k*ns2 + t] = sum;
            }
        }
        mmvf_few_reduce<nv>(v, lane);
        if (lane % (WARP_SIZE/nv) == 0) {
            const int i = mmvf_few_sum_of(nv, lane);
            s_part[row0 + i/ns2][warp % 8][t0 + i%ns2] = v[0];
        }
    }

    // column j of [window | x]
    const auto column = [&](const int i, const int j) { return j < n_window ? win[i][j] : cx[i][j - n_window]; };
#pragma unroll
    for (int i = 0; i < ni; ++i) {
        const int c = tid + i*n_threads;
        if (c < 3*dim) {
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                float sum = 0.0f;
                sum += column(i, t + 0) * cw[i].x;
                sum += column(i, t + 1) * cw[i].y;
                sum += column(i, t + 2) * cw[i].z;
                sum += column(i, t + 3) * cw[i].w;
                sum += 0.0f;
                (c < 2*dim ? (float *) s_raw[c/dim][t] : s_v[np + t])[c % dim] = ggml_cuda_op_silu_single(sum);
            }
        }
    }
    if constexpr (np > 0) {
#pragma unroll
        for (int i = 0; i < ne; ++i) {
            const int e = tid + i*n_threads;
            const int t = e/dim % np;
            const int j = e%dim;
            if (t < n_rep) {
                if (e < np*dim) {
                    ((float *) s_k[t][j % 8])[j / 8] = pend[i];
                } else {
                    s_v[t][j] = pend[i];
                }
            }
        }
        if (tid < 2*np && tid % np < n_rep) {
            (tid < np ? s_g : s_beta)[tid % np] = tid < np ? expf(pend[ne]) : pend[ne];
        }
    }
    __syncthreads();
    if (!first && tid == 0) {
        gdn_block_arrive(a.arrived + hk);
    }
    ggml_cuda_ask_next(a.next, n_threads*h + tid, n_threads*GDN_BLOCK_V);

    // the norms of q and k, each step rounds as the op it stands for
#pragma unroll 1
    for (int i = warp; i < 2*nt; i += nw) {
        const int    t = i / 2;
        const float4 x = s_raw[i % 2][t][lane];
        float sum = 0.0f;
        sum += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
        sum = warp_reduce_sum<32>(sum);
        const float scale = rsqrtf(sum / dim + a.eps);
        const float v[4] = { x.x, x.y, x.z, x.w };
        float4 (* dst)[nr/4] = i % 2 == 0 ? s_q[t] : s_k[np + t];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float y = scale * v[m];
            y *= a.qk_scale;
            ((float *) dst[m + (lane % 2)*4])[lane / 2] = y;
        }
    }

    float g_log = 0.0f;
    float beta  = 0.0f;
    if (has_gate) {
        float v[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float p[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                p[w] = s_part[i][w][lane];
            }
            v[i] = mmvf_few_total(p);
        }
        beta = 1.0f / (1.0f + expf(-v[0]));
        const float alpha = v[1] + dt;
        g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * ga;
        s_beta[np + lane] = beta;
        s_g   [np + lane] = expf(g_log);
    }

    const auto store_state = [&]() {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
#pragma unroll
            for (int r = 0; r < nr; ++r) {
                a.state_out[(h*dim + col(c))*dim + r*8 + lc] = s[c][r];
            }
        }
    };

    float v  [nc];
    float out[nc];
    if constexpr (np > 0) {
#pragma unroll 1
        for (int t = 0; t < n_rep; ++t) {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                v[c] = s_v[t][col(c)];
            }
            gdn_block_step<false>(s, s_k[t][lc], nullptr, v, s_g[t], s_beta[t], out);
        }
        if (a.keep) {
            store_state();
        }
    }

    if (first && tid == 0) {
        gdn_block_wait(a.arrived + hk);
    }
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            v[c] = s_v[np + t][col(c)];
        }
        gdn_block_step<true>(s, s_k[np + t][lc], s_q[t][lc], v, s_g[np + t], s_beta[np + t], out);
        if (lc == 0) {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                ((float *) s_attn[t])[col(c)] = out[c] * a.attn_scale;
            }
        }
    }
    if (np == 0 || !a.keep) {
        store_state();
    }
    __syncthreads();

    // as norm_gate_q8
    if (warp < nt) {
        float4 y = s_attn[warp][lane];
        const float sum   = warp_reduce_sum(y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w);
        const float scale = rsqrtf(sum / dim + a.out_eps);
        y.x = scale*y.x*gamma.x * (1.0f / (1.0f + expf(-z.x)));
        y.y = scale*y.y*gamma.y * (1.0f / (1.0f + expf(-z.y)));
        y.z = scale*y.z*gamma.z * (1.0f / (1.0f + expf(-z.z)));
        y.w = scale*y.w*gamma.w * (1.0f / (1.0f + expf(-z.w)));

        const int64_t j = (warp*GDN_BLOCK_V + h)*WARP_SIZE + lane;
        ((float4 *) a.out)[j] = y;
        q8_store4(a.out_q8, j, y);
    }

    // nobody reads the shared rows and the old columns any more
#pragma unroll
    for (int i = 0; i < ni; ++i) {
        const int c = tid + i*n_threads;
        if (c < 3*dim && (first || c >= 2*dim)) {
#pragma unroll
            for (int j = 0; j < n_window + nt; ++j) {
                if (a.keep || j < n_window) {
                    a.hist_out[channel(c)*a.hist_c + j*a.hist_j] = a.keep ? column(i, j) : column(i, j < n_window ? j + nt : j);
                }
            }
        }
    }
    if constexpr (np > 0) {
#pragma unroll 1
        for (int e = tid; e < 2*nt*dim; e += n_threads) {
            const int t = e/dim % nt;
            const int j = e%dim;
            if (e >= nt*dim) {
                a.pend_out[1][(t*GDN_BLOCK_V + h)*dim + j] = s_v[np + t][j];
            } else if (first) {
                a.pend_out[0][(t*GDN_BLOCK_K + hk)*dim + j] = ((const float *) s_k[np + t][j % 8])[j / 8];
            }
        }
        if (has_gate) {
            a.pend_out[2][lane*GDN_BLOCK_V + h] = g_log;
            a.pend_out[3][lane*GDN_BLOCK_V + h] = beta;
        }
    }
}

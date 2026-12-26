#pragma once

// Kernels for the small ops between the matmuls of a NemoChonk block, for a few tokens of one sequence. See nemo-match.h for the nodes that each of them replaces.
// As single ops most of their time is for starts and ends. Sums are not added in the order of the single ops, so the last bits can differ.
// Launched with 32 threads in x, the warps of a block are in y.

#include "common.cuh"
#include "nemo-match.h"
#include "q8-store.cuh"

#include <cstdint>

// volatile keeps the place of the loads, the compiler would move them to the first use
static __device__ __forceinline__ float nemo_ld(const float * p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int nemo_ld(const int32_t * p) {
    int v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ float4 nemo_ld(const float4 * p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 nemo_ld(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ float nemo_bits(const uint32_t v) {
    return __int_as_float((int) v);
}

// sum over groups of n lanes
template <int n>
static __device__ __forceinline__ float nemo_sum(float v) {
#pragma unroll
    for (int bit = n/2; bit > 0; bit /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, bit);
    }
    return v;
}

// n sums over a warp, lane l gets the sum nemo_sum_of(n, l)
template <int n, int bit = 16>
static __device__ __forceinline__ void nemo_sums(float * v, const int lane) {
    if constexpr (bit > 0) {
        if constexpr (n == 1) {
            v[0] += __shfl_xor_sync(0xffffffff, v[0], bit);
            nemo_sums<1, bit/2>(v, lane);
        } else {
            const bool hi = lane & bit;
#pragma unroll
            for (int i = 0; i < n/2; ++i) {
                const float keep = hi ? v[2*i + 1] : v[2*i];
                const float send = hi ? v[2*i] : v[2*i + 1];
                v[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
            }
            nemo_sums<n/2, bit/2>(v, lane);
        }
    }
}

static __device__ __forceinline__ int nemo_sum_of(const int n, const int lane) {
    int k   = 0;
    int bit = 16;
    for (int b = 1; b < n; b *= 2, bit /= 2) {
        k += lane & bit ? b : 0;
    }
    return k;
}

static __device__ __forceinline__ float nemo_dot(const float4 a, const float4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}

static __device__ __forceinline__ float nemo_silu(const float x) {
    return x / (1.0f + expf(-x));
}

//
// The recurrent layer between its matmuls: q, k, v = silu(conv of [window | x]), the norms of q and k, gate and betas, three steps of the delta net
// for each token, the last one is read with q, then out = norm(attn*silu(z))*gamma. A block has a head, its state is in registers.
//

static constexpr int NEMO_GDP_THREADS = 512;

struct nemo_gdp_args {
    const float * cur;       // [embd, nt]
    const char  * alpha;     // BF16 [embd, heads]
    const char  * beta;      // BF16 [embd, heads*steps]
    const float * x[3];      // results of the matmuls: q [dim*heads, nt], k [dim*heads*steps, nt], v [value*heads*steps, nt]
    const float * z;         // [value*heads, nt]
    const float * conv;      // [window + 1, channels]
    const float * dt;        // [heads]
    const float * a;         // [heads]
    const float * gamma;     // [value*heads]
    float       * out;       // [value*heads, nt]
    block_q8_1  * out_q8;    // may be null
    float       * state;     // [dim, dim, heads], only the first columns of a head are in use, the others are 0
    float       * hist;      // value j of channel c is at c*hist_c + j*hist_j

    // replay of the pending steps
    const int32_t * cols;    // [window] places of the window in hist
    const int32_t * cell;    // the cell with the pending steps
    const int32_t * n_rep;   // their number
    const float * pend[3];   // k [dim, heads, n_pend, cells], v [dim, heads, n_pend, cells], gates and then betas [heads, 2*n_pend, cells]
    float       * pend_out[4]; // for k, v, gate and beta of the new steps
    int           n_pend;
    bool          keep;      // write the state after the replay and all of [window | x], else the final state and the last columns

    int           hist_c;
    int           hist_j;
    int           stride_x[3];
    int           stride_z;
    float         eps;
    float         qk_scale;
    float         attn_scale;
    float         out_eps;
};

// one step for the column of 8 lanes, row: the 128 values of k, rows 4*(8*m + lane % 8) and the next 3 belong to a lane
static __device__ __forceinline__ void nemo_gdp_step(float4 (&s)[4], const float4 * row, const int lc, const float v, const float g, const float beta) {
    float4 k[4];
    float  kv = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        k[m] = row[8*m + lc];
        kv  += nemo_dot(s[m], k[m]);
    }
    kv = nemo_sum<8>(kv);
    const float delta = (v - g*kv)*beta;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        s[m].x = g*s[m].x + k[m].x*delta;
        s[m].y = g*s[m].y + k[m].y*delta;
        s[m].z = g*s[m].z + k[m].z*delta;
        s[m].w = g*s[m].w + k[m].w*delta;
    }
}

// np: most pending steps, 0: no replay
template <int nt, int np>
__launch_bounds__(NEMO_GDP_THREADS, 1)
static __global__ void nemo_gdp(const nemo_gdp_args a) {
    constexpr int E   = NEMO_EMBD;
    constexpr int H   = NEMO_HEADS;
    constexpr int D   = NEMO_DIM;
    constexpr int V   = NEMO_VALUE;
    constexpr int R   = NEMO_STEPS;
    constexpr int W   = NEMO_WINDOW;
    constexpr int nt2 = nt == 3 ? 4 : nt;
    constexpr int nv  = (1 + R)*nt2; // sums for alpha and beta
    static_assert(nt <= 4 && (1 + R)*nt*32 <= NEMO_GDP_THREADS && nv <= 32);

    const int h    = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*32 + lane;
    const int lc   = lane % 8;
    const int col  = 4*warp + lane/8; // of the state

    __shared__ float4 s_qk[nt][1 + R][D/4]; // q, then k of each step
    __shared__ float  s_v[nt*R][V];
    __shared__ float  s_part[12][nv];
    __shared__ float  s_g[nt];
    __shared__ float  s_beta[nt][R];
    __shared__ float4 s_attn[nt][V/4];
    __shared__ float4 s_pk[np + 1][D/4];
    __shared__ float  s_pv[np + 1][V];
    __shared__ float  s_pg[np + 1];
    __shared__ float  s_pb[np + 1];

    // what other addresses need comes first
    int cols[W];
    int cell  = 0;
    int n_rep = 0;
#pragma unroll
    for (int j = 0; j < W; ++j) {
        cols[j] = np > 0 ? nemo_ld(a.cols + j) : j;
    }
    if constexpr (np > 0) {
        cell  = nemo_ld(a.cell);
        n_rep = nemo_ld(a.n_rep);
    }

    // the values of a head in the conv: q and k, one for each thread, and v, one for each of the first V*R threads
    const bool has_v = tid < V*R;
    const int  c0    = (warp/4*H + h)*D + tid%D;
    const int  c1    = H*D*(1 + R) + (tid/V*H + h)*V + tid%V;
    const float4 w0  = nemo_ld((const float4 *) a.conv + c0);
    float4       w1  = {};
    float x0[W + nt];
    float x1[W + nt] = {};
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        x0[W + t] = nemo_ld(warp < 4 ? a.x[0] + t*a.stride_x[0] + c0 : a.x[1] + t*a.stride_x[1] + c0 - H*D);
    }
    if (has_v) {
        w1 = nemo_ld((const float4 *) a.conv + c1);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            x1[W + t] = nemo_ld(a.x[2] + t*a.stride_x[2] + c1 - H*D*(1 + R));
        }
    }

    // alpha and beta: 12 warps share a row
    uint4  ab[1 + R]  = {};
    float4 y [nt][2]  = {};
    if (warp < 12) {
        ab[0] = nemo_ld((const uint4 *) (a.alpha + (size_t) h*E*2) + tid);
#pragma unroll
        for (int s = 0; s < R; ++s) {
            ab[1 + s] = nemo_ld((const uint4 *) (a.beta + (size_t) (s*H + h)*E*2) + tid);
        }
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            y[t][0] = nemo_ld((const float4 *) (a.cur + t*E) + 2*tid);
            y[t][1] = nemo_ld((const float4 *) (a.cur + t*E) + 2*tid + 1);
        }
    }

    // the other warps make the result, 16 lanes for each token
    const int  tz    = 2*(warp - 12) + lane/16;
    const bool has_z = warp >= 12 && tz < nt;
    float4 z     = {};
    float4 gamma = {};
    if (has_z) {
        z     = nemo_ld((const float4 *) (a.z + tz*a.stride_z + h*V) + lane%16);
        gamma = nemo_ld((const float4 *) (a.gamma + h*V) + lane%16);
    }
    const bool has_g = warp == 15 && lane < nt;
    float dt = 0.0f;
    float ga = 0.0f;
    if (has_g) {
        dt = nemo_ld(a.dt + h);
        ga = nemo_ld(a.a  + h);
    }

    float4 s[4];
    float4 * state = (float4 *) (a.state + (h*D + col)*D);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        s[m] = nemo_ld((const float4 *) state + 8*m + lc);
    }

#pragma unroll
    for (int j = 0; j < W; ++j) {
        x0[j] = nemo_ld((const float *) a.hist + (int64_t) c0*a.hist_c + (int64_t) cols[j]*a.hist_j);
        if (has_v) {
            x1[j] = nemo_ld((const float *) a.hist + (int64_t) c1*a.hist_c + (int64_t) cols[j]*a.hist_j);
        }
    }

    // pending steps: a thread has 4 values of k or of v, a lane of the last warp has a gate and a beta
    float4 pk = {};
    float2 pg = {};
    if constexpr (np > 0) {
        static_assert(np*(D + V)/4 <= NEMO_GDP_THREADS - 32 && np <= 32);
        const int i = tid < np*D/4 ? tid : tid - np*D/4;
        const int n = tid < np*D/4 ? D/4 : V/4;
        if (tid < np*(D + V)/4 && i/n < n_rep) {
            pk = nemo_ld((const float4 *) (a.pend[tid < np*D/4 ? 0 : 1] + ((int64_t) (cell*a.n_pend + i/n)*H + h)*D) + i%n);
        }
        if (warp == 15 && lane < np && lane < n_rep) {
            pg.x = nemo_ld(a.pend[2] + ((int64_t)  2*cell     *a.n_pend + lane)*H + h);
            pg.y = nemo_ld(a.pend[2] + ((int64_t) (2*cell + 1)*a.n_pend + lane)*H + h);
        }
    }

    if (warp < 12) {
        float v[nv];
#pragma unroll
        for (int r = 0; r < 1 + R; ++r) {
            const uint32_t u[4] = { ab[r].x, ab[r].y, ab[r].z, ab[r].w };
#pragma unroll
            for (int t = 0; t < nt2; ++t) {
                float sum = 0.0f;
                if (t < nt) {
                    const float f[8] = { y[t][0].x, y[t][0].y, y[t][0].z, y[t][0].w, y[t][1].x, y[t][1].y, y[t][1].z, y[t][1].w };
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum += nemo_bits(u[i] << 16)*f[2*i] + nemo_bits(u[i] & 0xFFFF0000u)*f[2*i + 1];
                    }
                }
                v[r*nt2 + t] = sum;
            }
        }
        nemo_sums<nv>(v, lane);
        if (lane % (32/nv) == 0) {
            s_part[warp][nemo_sum_of(nv, lane)] = v[0];
        }
    }

#pragma unroll
    for (int t = 0; t < nt; ++t) {
        ((float *) s_qk[t][warp/4])[tid%D] = nemo_silu(x0[t]*w0.x + x0[t + 1]*w0.y + x0[t + 2]*w0.z + x0[t + 3]*w0.w);
        if (has_v) {
            s_v[t*R + tid/V][tid%V] = nemo_silu(x1[t]*w1.x + x1[t + 1]*w1.y + x1[t + 2]*w1.z + x1[t + 3]*w1.w);
        }
    }
    if constexpr (np > 0) {
        if (tid < np*D/4) {
            s_pk[tid/(D/4)][tid%(D/4)] = pk;
        } else if (tid < np*(D + V)/4) {
            const int i = tid - np*D/4;
            ((float4 *) s_pv[i/(V/4)])[i%(V/4)] = pk;
        }
        if (warp == 15 && lane < np) {
            s_pg[lane] = expf(pg.x);
            s_pb[lane] = pg.y;
        }
    }
    __syncthreads();

    // the norms of q and k, a warp for each
    if (warp < (1 + R)*nt) {
        float4 & p = s_qk[warp/(1 + R)][warp%(1 + R)][lane];
        float4   v = p;
        const float sum   = nemo_sum<32>(nemo_dot(v, v));
        const float scale = rsqrtf(sum/D + a.eps)*a.qk_scale;
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        p = v;
    }
    float g_log = 0.0f;
    if (has_g) {
        float sum[1 + R];
#pragma unroll
        for (int r = 0; r < 1 + R; ++r) {
            sum[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) {
                sum[r] += s_part[w][r*nt2 + lane];
            }
        }
        const float alpha = sum[0] + dt;
        g_log = (alpha > 20.0f ? alpha : log1pf(expf(alpha)))*ga;
        s_g[lane] = expf(g_log);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_beta[lane][r] = 1.0f/(1.0f + expf(-sum[1 + r]));
        }
    }

    const auto store_state = [&]() {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            state[8*m + lc] = s[m];
        }
    };
    if constexpr (np > 0) {
#pragma unroll 1
        for (int i = 0; i < n_rep; ++i) {
            nemo_gdp_step(s, s_pk[i], lc, s_pv[i][col], s_pg[i], s_pb[i]);
        }
        if (a.keep) {
            store_state();
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            nemo_gdp_step(s, s_qk[t][1 + r], lc, s_v[t*R + r][col], r == 0 ? s_g[t] : 1.0f, s_beta[t][r]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            sum += nemo_dot(s[m], s_qk[t][0][8*m + lc]);
        }
        sum = nemo_sum<8>(sum);
        if (lc == 0) {
            ((float *) s_attn[t])[col] = sum*a.attn_scale;
        }
    }
    if (np == 0 || !a.keep) {
        store_state();
    }
    __syncthreads();

    if (warp >= 12 && 2*(warp - 12) < nt) {
        float4 v = {};
        if (has_z) {
            v = s_attn[tz][lane%16];
            v.x *= nemo_silu(z.x);
            v.y *= nemo_silu(z.y);
            v.z *= nemo_silu(z.z);
            v.w *= nemo_silu(z.w);
        }
        const float scale = rsqrtf(nemo_sum<16>(nemo_dot(v, v))/V + a.out_eps);
        v.x *= scale*gamma.x;
        v.y *= scale*gamma.y;
        v.z *= scale*gamma.z;
        v.w *= scale*gamma.w;
        const int64_t i = (int64_t) (tz*H + h)*(V/4) + lane%16;
        if (has_z) {
            ((float4 *) a.out)[i] = v;
        }
        if (a.out_q8 != nullptr) {
            q8_store4(a.out_q8, i, v, has_z);
        }
    }

    // nobody reads the old window and the pending steps any more
    const auto store_column = [&](const int j, const float v0, const float v1) {
        a.hist[(int64_t) c0*a.hist_c + (int64_t) j*a.hist_j] = v0;
        if (has_v) {
            a.hist[(int64_t) c1*a.hist_c + (int64_t) j*a.hist_j] = v1;
        }
    };
    if constexpr (np > 0) {
        if (a.keep) {
#pragma unroll
            for (int j = 0; j < W + nt; ++j) {
                store_column(j, x0[j], x1[j]);
            }
            // 4 values per thread, the rows of v have zeros at their end
#pragma unroll 1
            for (int i = tid; i < 2*R*nt*D/4; i += NEMO_GDP_THREADS) {
                const int  n    = i/(D/4) % (R*nt);
                const int  j    = i%(D/4);
                const bool is_v = i >= R*nt*D/4;
                float4 v = {};
                if (!is_v) {
                    v = s_qk[n/R][1 + n%R][j];
                } else if (j < V/4) {
                    v = ((const float4 *) s_v[n])[j];
                }
                ((float4 *) (a.pend_out[is_v] + (int64_t) (n*H + h)*D))[j] = v;
            }
            if (has_g) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    a.pend_out[2][(lane*R + r)*H + h] = r == 0 ? g_log : 0.0f;
                    a.pend_out[3][(lane*R + r)*H + h] = s_beta[lane][r];
                }
            }
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < W; ++j) {
        store_column(j, x0[j + nt], x1[j + nt]);
    }
}

//
// One step of the residual streams: next = mix*streams + w*(y0 + y1), then norm(r*next)*gamma for one or two readers r. A block has a token.
//

static constexpr int NEMO_MIX_THREADS = NEMO_EMBD/4;

struct nemo_mix_args {
    const float * y[2];     // [embd, nt], the second one may be null
    const float * w;        // [streams]
    const float * mix;      // [streams, streams]
    const float * streams;  // [streams, embd, nt]
    float       * next;     // [streams, embd, nt]
    const float * read [2]; // [streams]
    const float * gamma[2]; // [embd]
    float       * out  [2]; // [embd, nt]
    block_q8_1  * out_q8[2]; // may be null
    float         eps;
};

template <int n_reads>
__launch_bounds__(NEMO_MIX_THREADS, 1)
static __global__ void nemo_mix(const nemo_mix_args a) {
    constexpr int n_warps = NEMO_MIX_THREADS/32;
    static_assert(NEMO_STREAMS == 3 && n_warps <= 32);

    __shared__ float s_sum  [n_reads][32];
    __shared__ float s_scale[n_reads];

    // each thread has 4 values of the embedding
    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     tid  = warp*32 + lane;
    const int64_t i    = (int64_t) blockIdx.x*NEMO_MIX_THREADS + tid;

    // the small weights are read as 4 values too, their memory is padded
    const float4 s0 = nemo_ld((const float4 *) a.streams + 3*i);
    const float4 s1 = nemo_ld((const float4 *) a.streams + 3*i + 1);
    const float4 s2 = nemo_ld((const float4 *) a.streams + 3*i + 2);
    const float4 m0 = nemo_ld((const float4 *) a.mix);
    const float4 m1 = nemo_ld((const float4 *) a.mix + 1);
    const float  m2 = nemo_ld(a.mix + 8);
    const float4 w  = nemo_ld((const float4 *) a.w);
    float4 r    [n_reads];
    float4 gamma[n_reads];
#pragma unroll
    for (int k = 0; k < n_reads; ++k) {
        r    [k] = nemo_ld((const float4 *) a.read [k]);
        gamma[k] = nemo_ld((const float4 *) a.gamma[k] + tid);
    }
    float4 y = nemo_ld((const float4 *) a.y[0] + i);
    if (a.y[1] != nullptr) {
        const float4 y1 = nemo_ld((const float4 *) a.y[1] + i);
        y.x += y1.x;
        y.y += y1.y;
        y.z += y1.z;
        y.w += y1.w;
    }

    const auto mixed = [&](const float x0, const float x1, const float x2, const float u) {
        return make_float3(m0.x*x0 + m0.y*x1 + m0.z*x2 + w.x*u, m0.w*x0 + m1.x*x1 + m1.y*x2 + w.y*u, m1.z*x0 + m1.w*x1 + m2*x2 + w.z*u);
    };
    const float3 v0 = mixed(s0.x, s0.y, s0.z, y.x);
    const float3 v1 = mixed(s0.w, s1.x, s1.y, y.y);
    const float3 v2 = mixed(s1.z, s1.w, s2.x, y.z);
    const float3 v3 = mixed(s2.y, s2.z, s2.w, y.w);
    ((float4 *) a.next)[3*i]     = make_float4(v0.x, v0.y, v0.z, v1.x);
    ((float4 *) a.next)[3*i + 1] = make_float4(v1.y, v1.z, v2.x, v2.y);
    ((float4 *) a.next)[3*i + 2] = make_float4(v2.z, v3.x, v3.y, v3.z);

    float4 x[n_reads];
#pragma unroll
    for (int k = 0; k < n_reads; ++k) {
        const auto read = [&](const float3 v) { return r[k].x*v.x + r[k].y*v.y + r[k].z*v.z; };
        x[k] = make_float4(read(v0), read(v1), read(v2), read(v3));
        const float sum = nemo_sum<32>(nemo_dot(x[k], x[k]));
        if (lane == 0) {
            s_sum[k][warp] = sum;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < n_reads; ++k) {
            const float sum = nemo_sum<32>(lane < n_warps ? s_sum[k][lane] : 0.0f);
            if (lane == 0) {
                s_scale[k] = rsqrtf(sum/NEMO_EMBD + a.eps);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < n_reads; ++k) {
        const float  scale = s_scale[k];
        const float4 v     = make_float4(x[k].x*scale*gamma[k].x, x[k].y*scale*gamma[k].y, x[k].z*scale*gamma[k].z, x[k].w*scale*gamma[k].w);
        ((float4 *) a.out[k])[i] = v;
        if (a.out_q8[k] != nullptr) {
            q8_store4(a.out_q8[k], i, v);
        }
    }
}

// the activation of a dense FFN: relu(s1*tanh(s0*x))^2
static constexpr int NEMO_RELU_THREADS = 256;

static __global__ void nemo_relu(const float * x, float * out, block_q8_1 * out_q8, const float s0, const float s1) {
    const int64_t i = (int64_t) blockIdx.x*NEMO_RELU_THREADS + threadIdx.y*32 + threadIdx.x;
    const auto act = [&](const float u) {
        const float t = fmaxf(s1*tanhf(s0*u), 0.0f);
        return t*t;
    };
    const float4 u = nemo_ld((const float4 *) x + i);
    const float4 v = make_float4(act(u.x), act(u.y), act(u.z), act(u.w));
    ((float4 *) out)[i] = v;
    if (out_q8 != nullptr) {
        q8_store4(out_q8, i, v);
    }
}

// the sum of the routed experts: norm(y0 + y1)*gamma. A block has a token, the threads behind the values write the padding of the 8-bit row
static constexpr int NEMO_LATENT_THREADS = 256;

static __global__ void nemo_latent(const float * y0, const float * y1, const float * gamma, float * out, block_q8_1 * out_q8, const float eps) {
    constexpr int n_warps = NEMO_LATENT/4/32;
    __shared__ float s_sum[n_warps];

    const int     lane = threadIdx.x;
    const int     warp = threadIdx.y;
    const int     tid  = warp*32 + lane;
    const int64_t i    = (int64_t) blockIdx.x*(NEMO_LATENT/4) + tid;
    const bool    has  = warp < n_warps;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g = v;
    if (has) {
        const float4 a = nemo_ld((const float4 *) y0 + i);
        const float4 b = nemo_ld((const float4 *) y1 + i);
        g = nemo_ld((const float4 *) gamma + tid);
        v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        const float sum = nemo_sum<32>(nemo_dot(v, v));
        if (lane == 0) {
            s_sum[warp] = sum;
        }
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < n_warps; ++k) {
        sum += s_sum[k];
    }
    const float scale = rsqrtf(sum/NEMO_LATENT + eps);
    v = make_float4(v.x*scale*g.x, v.y*scale*g.y, v.z*scale*g.z, v.w*scale*g.w);
    if (has) {
        ((float4 *) out)[i] = v;
    }
    if (out_q8 != nullptr) {
        q8_store4(out_q8, (int64_t) blockIdx.x*NEMO_LATENT_THREADS + tid, v);
    }
}

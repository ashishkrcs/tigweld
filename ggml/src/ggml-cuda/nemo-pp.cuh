#pragma once

// The recurrent layer of a NemoChonk block for the batches of a prompt, one sequence. Four kernels for the nodes of nemo_gdp_match:
//   nemo_pp_rows:  q and k = norm(silu(conv of [window | x])), the gate and the betas, the products of the k rows of a token
//   nemo_pp_hist:  the last columns of q and k go to the window
//   nemo_pp_state: the steps of all tokens and the reads with q. A block has a head, the state is in registers. v gets its conv here
//   nemo_pp_out:   norm(attn*silu(z))*gamma
// The three steps of a token run as one, with the products of the state before the token and of the rows:
//   d1 = (v1 - k1.S)*b1, d2 = (v2 - k2.S - (k2.k1)*d1)*b2, d3 = (v3 - k3.S - (k3.k1)*d1 - (k3.k2)*d2)*b3, S += k1*d1 + k2*d2 + k3*d3
// The state is kept as S = G*s, G is the product of the gates. The decay costs nothing then, and one loop has the update, the read and the products with the k rows of the next token.

#include "nemo.cuh"
#include "common-reduce.cuh"

static constexpr int NEMO_PP_THREADS = 128;
static constexpr int NEMO_PP_ROWS    = 1 + NEMO_STEPS; // of a head and token: q, then k of each step
static constexpr int NEMO_PP_CHUNK   = 32;             // tokens of a block
static constexpr int NEMO_PP_Q       = NEMO_HEADS*NEMO_DIM*NEMO_PP_ROWS; // channels of q and k

struct nemo_pp_args {
    nemo_gdp_args g;      // without alpha, beta and cur
    const float * alpha;  // [heads, nt], results of the matmuls
    const float * beta;   // [heads*steps, nt]
    float       * rows;   // [dim, rows, heads, nt]
    float4      * pre;    // [2, heads, nt]: gate and betas, then k2.k1, k3.k1, k3.k2
    float       * attn;   // [value, heads, nt]
    int           nt;
};

static __device__ __forceinline__ float nemo_pp_silu(const float x) {
    return __fdividef(x, 1.0f + expf(-x));
}

// brings a line of a later token into L1
static __device__ __forceinline__ void nemo_pp_touch(const uint8_t * p) {
    asm volatile("prefetch.global.L1 [%0];" : : "l"(p));
}

static __device__ __forceinline__ float nemo_pp_window(const nemo_gdp_args & g, const int64_t channel, const int j) {
    return g.hist[channel*g.hist_c + (int64_t) (g.cols != nullptr ? g.cols[j] : j)*g.hist_j];
}

// a warp has the rows of a head
__launch_bounds__(NEMO_PP_THREADS, 1)
static __global__ void nemo_pp_rows(const nemo_pp_args a) {
    constexpr int H  = NEMO_HEADS;
    constexpr int D  = NEMO_DIM;
    constexpr int W  = NEMO_WINDOW;
    constexpr int N  = NEMO_PP_ROWS;
    constexpr int nw = NEMO_PP_THREADS/WARP_SIZE;
    constexpr int nb = H/nw; // blocks of a chunk

    const nemo_gdp_args & g = a.g;
    const int lane = threadIdx.x;
    const int h    = blockIdx.x%nb*nw + threadIdx.y;
    const int t0   = blockIdx.x/nb*NEMO_PP_CHUNK;
    const int t1   = min(t0 + NEMO_PP_CHUNK, a.nt);

    const auto row = [&](const int r, const int t) {
        return (const float4 *) (r == 0 ? g.x[0] + (int64_t) t*g.stride_x[0] + h*D : g.x[1] + (int64_t) t*g.stride_x[1] + ((r - 1)*H + h)*D) + lane;
    };

    float4 w[N][4];
    float4 x[N][W];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        const int c = (r*H + h)*D + lane*4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[r][i] = ((const float4 *) g.conv)[c + i];
        }
#pragma unroll
        for (int j = 0; j < W; ++j) {
            if (t0 > 0) {
                x[r][j] = *row(r, t0 - W + j);
            } else {
                x[r][j] = make_float4(nemo_pp_window(g, c, j), nemo_pp_window(g, c + 1, j), nemo_pp_window(g, c + 2, j), nemo_pp_window(g, c + 3, j));
            }
        }
    }

    const float dt = g.dt[h];
    const float ga = g.a[h];

#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        float4 y[N];
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const float4 c = *row(r, t);
            y[r].x = nemo_pp_silu(x[r][0].x*w[r][0].x + x[r][1].x*w[r][0].y + x[r][2].x*w[r][0].z + c.x*w[r][0].w);
            y[r].y = nemo_pp_silu(x[r][0].y*w[r][1].x + x[r][1].y*w[r][1].y + x[r][2].y*w[r][1].z + c.y*w[r][1].w);
            y[r].z = nemo_pp_silu(x[r][0].z*w[r][2].x + x[r][1].z*w[r][2].y + x[r][2].z*w[r][2].z + c.z*w[r][2].w);
            y[r].w = nemo_pp_silu(x[r][0].w*w[r][3].x + x[r][1].w*w[r][3].y + x[r][2].w*w[r][3].z + c.w*w[r][3].w);
            x[r][0] = x[r][1];
            x[r][1] = x[r][2];
            x[r][2] = c;
        }

        // sum k ends in the lanes with the bits of k in 16, 8 and 4
        float s[8] = { nemo_dot(y[0], y[0]), nemo_dot(y[1], y[1]), nemo_dot(y[2], y[2]), nemo_dot(y[3], y[3]), nemo_dot(y[2], y[1]), nemo_dot(y[3], y[1]), nemo_dot(y[3], y[2]), 0.0f };
        nemo_sums<8>(s, lane);
        float f[N];
#pragma unroll
        for (int r = 0; r < N; ++r) {
            f[r] = rsqrtf(ggml_cuda_shfl(s[0], (r & 1)*16 + (r >> 1)*8, WARP_SIZE)/D + g.eps)*g.qk_scale;
        }
        float4 * out = (float4 *) a.rows + ((int64_t) t*H + h)*N*(D/4) + lane;
#pragma unroll
        for (int r = 0; r < N; ++r) {
            out[r*(D/4)] = make_float4(y[r].x*f[r], y[r].y*f[r], y[r].z*f[r], y[r].w*f[r]);
        }

        float4 * pre = a.pre + ((int64_t) t*H + h)*2;
        if (lane == 4) {
            ((float *) (pre + 1))[0] = s[0]*f[2]*f[1];
        }
        if (lane == 20) {
            ((float *) (pre + 1))[1] = s[0]*f[3]*f[1];
        }
        if (lane == 12) {
            ((float *) (pre + 1))[2] = s[0]*f[3]*f[2];
        }
        if (lane == 0) {
            const float alpha = a.alpha[(int64_t) t*H + h] + dt;
            const float * b   = a.beta + (int64_t) t*H*NEMO_STEPS + h;
            pre[0] = make_float4(expf((alpha > 20.0f ? alpha : log1pf(expf(alpha)))*ga), 1.0f/(1.0f + expf(-b[0])), 1.0f/(1.0f + expf(-b[H])), 1.0f/(1.0f + expf(-b[2*H])));
        }
    }
}

__launch_bounds__(NEMO_PP_THREADS)
static __global__ void nemo_pp_hist(const nemo_pp_args a) {
    const nemo_gdp_args & g = a.g;
    const int i = blockIdx.x*NEMO_PP_THREADS + threadIdx.y*WARP_SIZE + threadIdx.x;
    const int j = i/NEMO_PP_Q;
    const int c = i%NEMO_PP_Q;
    const int t = a.nt - NEMO_WINDOW + j;
    g.hist[(int64_t) c*g.hist_c + (int64_t) j*g.hist_j] = c < NEMO_HEADS*NEMO_DIM ? g.x[0][(int64_t) t*g.stride_x[0] + c] : g.x[1][(int64_t) t*g.stride_x[1] + c - NEMO_HEADS*NEMO_DIM];
}

// 8 lanes have 4 columns of the state, value c of a lane belongs to column c ^ (lane % 8)/2. Returns the sum for the column of value 0
static __device__ __forceinline__ float nemo_pp_reduce(const float (&p)[4]) {
    const float a = p[0] + __shfl_xor_sync(0xffffffff, p[2], 4);
    const float b = p[1] + __shfl_xor_sync(0xffffffff, p[3], 4);
    const float c = a + __shfl_xor_sync(0xffffffff, b, 2);
    return c + __shfl_xor_sync(0xffffffff, c, 1);
}

// the way back: the value for each of the 4 columns
static __device__ __forceinline__ void nemo_pp_spread(float (&u)[4], const float v) {
    u[0] = v;
    u[1] = __shfl_xor_sync(0xffffffff, u[0], 2);
    u[2] = __shfl_xor_sync(0xffffffff, u[0], 4);
    u[3] = __shfl_xor_sync(0xffffffff, u[1], 4);
}

static __device__ __forceinline__ void nemo_pp_add_dot(float & p, const float4 a, const float4 b) {
    p += a.x*b.x;
    p += a.y*b.y;
    p += a.z*b.z;
    p += a.w*b.w;
}

static __device__ __forceinline__ void nemo_pp_axpy(float4 & s, const float4 k, const float u) {
    s.x += k.x*u;
    s.y += k.y*u;
    s.z += k.z*u;
    s.w += k.w*u;
}

static __device__ __forceinline__ void nemo_pp_scale(float4 (&s)[4][4], const float f) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[c][j] = make_float4(s[c][j].x*f, s[c][j].y*f, s[c][j].z*f, s[c][j].w*f);
        }
    }
}

// ahead: the lines of token t + ahead are touched, 0: none
template <int ahead>
__launch_bounds__(NEMO_PP_THREADS, 1)
static __global__ void nemo_pp_state(const nemo_pp_args a) {
    constexpr int H = NEMO_HEADS;
    constexpr int D = NEMO_DIM;
    constexpr int V = NEMO_VALUE;
    constexpr int R = NEMO_STEPS;
    constexpr int W = NEMO_WINDOW;
    constexpr int N = NEMO_PP_ROWS;
    static_assert(V*WARP_SIZE/NEMO_PP_THREADS == 16, "a warp has 16 columns");

    const nemo_gdp_args & g = a.g;
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*WARP_SIZE + lane;
    const int l    = lane%8;
    const int m    = l/2;  // this lane and the next one own column m of the group
    const int h    = blockIdx.x;
    const int col0 = threadIdx.y*16 + lane/8*4;
    const int col  = col0 + m;
    const int nt   = a.nt;

    float4 s[4][4]; // [column c ^ m][j]: rows 4*(8*j + l) and the next 3
    float4 * state = (float4 *) (g.state + (int64_t) (h*D + col0)*D) + l;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[c][j] = state[(c ^ m)*(D/4) + 8*j];
        }
    }

    if (g.cols != nullptr) {
        const int64_t cell  = *g.cell;
        const int     n_rep = *g.n_rep;
#pragma unroll 1
        for (int i = 0; i < n_rep; ++i) {
            const int64_t  at   = (cell*g.n_pend + i)*H + h;
            const float4 * pk   = (const float4 *) (g.pend[0] + at*D) + l;
            const float    gate = expf(g.pend[2][( 2*cell     *g.n_pend + i)*H + h]);
            const float    beta =      g.pend[2][((2*cell + 1)*g.n_pend + i)*H + h];
            float4 k[4];
            float  p[4] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                k[j] = pk[8*j];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    nemo_pp_add_dot(p[c], s[c][j], k[j]);
                }
            }
            float d[4];
            nemo_pp_spread(d, (g.pend[1][at*D + col] - gate*nemo_pp_reduce(p))*beta);
            nemo_pp_scale(s, gate);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    nemo_pp_axpy(s[c][j], k[j], d[c]);
                }
            }
        }
    }

    // v: two of the three steps, the other lane of the column has the third one
    const int step[2] = { 1, lane%2 ? 2 : 0 };
    float4 wv[2];
    float  xv[2][W];
    int64_t cv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        cv[i] = NEMO_PP_Q + (step[i]*H + h)*V + col;
        wv[i] = ((const float4 *) g.conv)[cv[i]];
#pragma unroll
        for (int j = 0; j < W; ++j) {
            xv[i][j] = nemo_pp_window(g, cv[i], j);
        }
    }

    // each thread touches a sector of 32 bytes: 64 of the rows, 24 of v, one of the factors
    const uint8_t * touch;
    int64_t         touch_step;
    if (tid%89 < 64) {
        touch      = (const uint8_t *) (a.rows + h*N*D) + tid%89*32;
        touch_step = H*N*D*sizeof(float);
    } else if (tid%89 < 88) {
        const int i = tid%89 - 64;
        touch      = (const uint8_t *) (g.x[2] + (i/8*H + h)*V) + i%8*32;
        touch_step = g.stride_x[2]*sizeof(float);
    } else {
        touch      = (const uint8_t *) (a.pre + h*2);
        touch_step = H*2*sizeof(float4);
    }
    touch += ahead*touch_step;

    const float4 * row = (const float4 *) a.rows + h*N*(D/4) + l;
    const float4 * pre = a.pre + h*2;
    const float  * v   = g.x[2] + h*V + col;
    float        * out = a.attn + h*V + col;

    float4 k[R][4];
    float  kv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float p[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[r][j] = row[(1 + r)*(D/4) + 8*j];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                nemo_pp_add_dot(p[c], s[c][j], k[r][j]);
            }
        }
        kv[r] = nemo_pp_reduce(p);
    }

    float G = 1.0f;
#pragma unroll 1
    for (int t = 0; t < nt; ++t) {
        const float4 * next = t + 1 < nt ? row + H*N*(D/4) : row;
        const float4 p0 = pre[0];
        const float4 p1 = pre[1];
        float vs[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float c = v[step[i]*H*V];
            vs[i] = nemo_pp_silu(xv[i][0]*wv[i].x + xv[i][1]*wv[i].y + xv[i][2]*wv[i].z + c*wv[i].w);
            xv[i][0] = xv[i][1];
            xv[i][1] = xv[i][2];
            xv[i][2] = c;
        }
        float4 q[4];
        float4 kn[R][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = row[8*j];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                kn[r][j] = next[(1 + r)*(D/4) + 8*j];
            }
        }
        if (ahead > 0 && t + ahead < nt) {
            nemo_pp_touch(touch);
            touch += touch_step;
        }

        G *= p0.x;
        if (G < 1e-15f) {
            // the gates go into the state before their product leaves the range of a float
            nemo_pp_scale(s, G);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                kv[r] *= G;
            }
            G = 1.0f;
        }
        const float ve = __shfl_xor_sync(0xffffffff, vs[1], 1);
        const float d0 = ((lane%2 ? ve : vs[1]) - G*kv[0])*p0.y;
        const float d1 = (vs[0]                 - G*kv[1] - p1.x*d0)*p0.z;
        const float d2 = ((lane%2 ? vs[1] : ve) - G*kv[2] - p1.y*d0 - p1.z*d1)*p0.w;
        const float f  = 1.0f/G;
        float u[R][4];
        nemo_pp_spread(u[0], d0*f);
        nemo_pp_spread(u[1], d1*f);
        nemo_pp_spread(u[2], d2*f);

        float o[4]    = {};
        float p[R][4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    nemo_pp_axpy(s[c][j], k[r][j], u[r][c]);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                nemo_pp_add_dot(o[c], s[c][j], q[j]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    nemo_pp_add_dot(p[r][c], s[c][j], kn[r][j]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            kv[r] = nemo_pp_reduce(p[r]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                k[r][j] = kn[r][j];
            }
        }
        const float res = nemo_pp_reduce(o)*G*g.attn_scale;
        if (lane%2 == 0) {
            *out = res;
        }
        row  = next;
        pre += H*2;
        v   += g.stride_x[2];
        out += H*V;
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            state[(c ^ m)*(D/4) + 8*j] = make_float4(s[c][j].x*G, s[c][j].y*G, s[c][j].z*G, s[c][j].w*G);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < W; ++j) {
            g.hist[cv[i]*g.hist_c + (int64_t) j*g.hist_j] = xv[i][j];
        }
    }
}

// 16 lanes have a head
static constexpr int NEMO_PP_OUT_CHUNK = 16;

__launch_bounds__(NEMO_PP_THREADS)
static __global__ void nemo_pp_out(const nemo_pp_args a) {
    constexpr int H  = NEMO_HEADS;
    constexpr int V  = NEMO_VALUE;
    constexpr int nh = NEMO_PP_THREADS/(V/4);
    constexpr int nb = H/nh;

    const nemo_gdp_args & g = a.g;
    const int i  = threadIdx.x%(V/4);
    const int h  = blockIdx.x%nb*nh + (threadIdx.y*WARP_SIZE + threadIdx.x)/(V/4);
    const int t0 = blockIdx.x/nb*NEMO_PP_OUT_CHUNK;
    const int t1 = min(t0 + NEMO_PP_OUT_CHUNK, a.nt);
    const float4 gamma = ((const float4 *) (g.gamma + h*V))[i];
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        const float4 z = ((const float4 *) (g.z + (int64_t) t*g.stride_z + h*V))[i];
        float4       v = ((const float4 *) (a.attn + ((int64_t) t*H + h)*V))[i];
        v.x *= nemo_pp_silu(z.x);
        v.y *= nemo_pp_silu(z.y);
        v.z *= nemo_pp_silu(z.z);
        v.w *= nemo_pp_silu(z.w);
        const float scale = rsqrtf(nemo_sum<V/4>(nemo_dot(v, v))/V + g.out_eps);
        ((float4 *) (g.out + ((int64_t) t*H + h)*V))[i] = make_float4(v.x*scale*gamma.x, v.y*scale*gamma.y, v.z*scale*gamma.z, v.w*scale*gamma.w);
    }
}

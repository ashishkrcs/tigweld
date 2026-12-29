#pragma once

// One kernel for the hand-over between two blocks of NemoChonk, for 1 to 4 tokens: from the experts of the CPU to the input of the next experts.
//   front: lat = norm(part + host)*gamma, up = latent_up*lat. The kernel starts before the CPU is done and waits for its flag
//   mix:   a step of the residual streams with y = side + up and the inputs of the next parts, see nemo_mix
//   back:  logits = router*x, the best experts of sigmoid(logits) + bias with their weights, see topk_moe_cuda, down = latent_down*x. All results also go to the host
// As 9 kernels most of the time is for their starts and ends, and each one waits for its weights. Here the weights come while something else is computed.
// The first 32 blocks have rows of the three matrices, each block behind them has a token.
// The order of the additions is that of nemo_latent, nemo_mix, mul_mat_vec_q_few, mul_mat_vec_f and topk_moe_cuda, so the results have the same bits.

#include "hc-mix-host.cuh"
#include "mmvf-few.cuh"
#include "moe-router.cuh"
#include "nemo.cuh"

static constexpr int NEMO_HAND_THREADS = 512;
static constexpr int NEMO_HAND_WARPS   = NEMO_HAND_THREADS/32;
static constexpr int NEMO_HAND_BLOCKS  = 32; // with rows of the matrices
static constexpr int NEMO_HAND_EXPERTS = 512;
static constexpr int NEMO_HAND_UP      = NEMO_EMBD/NEMO_HAND_BLOCKS;          // rows of latent_up per block
static constexpr int NEMO_HAND_DOWN    = NEMO_LATENT/NEMO_HAND_BLOCKS;        // rows of latent_down per block
static constexpr int NEMO_HAND_LAT     = GGML_PAD(NEMO_LATENT, MATRIX_ROW_PADDING); // values of a row of lat with its padding

// Each counter gets the arrivals of one stage. The first block with a token sets them back when all blocks are behind their last wait.
enum nemo_hand_stage {
    NEMO_HAND_AT_LAT,
    NEMO_HAND_AT_UP,
    NEMO_HAND_AT_X,
    NEMO_HAND_AT_LOGITS,
    NEMO_HAND_AT_END,
    NEMO_HAND_STAGES,
};

struct nemo_hand_args {
    // front
    const float    * part;      // [latent, nt] sum of the experts on the card
    const float    * host;      // [latent, nt] sum of the experts of the CPU, can be in pinned memory
    const uint32_t * flag;      // in pinned memory, not 0 when host is complete. May be null, then it is
    uint32_t       * late;      // see ggml_cuda_wait_host
    const float    * gamma;     // [latent]
    const char     * latent_up; // Q8_0 [latent, embd]
    block_q8_1     * lat;       // scratch, rows of NEMO_HAND_LAT values
    float          * up;        // scratch [embd, nt]
    float            eps;

    // y[0] is the side branch, with a front y[1] is not used. With a back the first reader is the one for the experts
    nemo_mix_args    mix;

    // back
    const void     * router;      // [embd, experts]
    const float    * bias;        // [experts]
    const char     * latent_down; // Q8_0 [embd, latent]
    float          * probs;       // scratch [experts, nt], sigmoid(logits)
    float          * scores;      // scratch [experts, nt], probs + bias
    float          * down;        // [latent, nt]
    float          * weights;     // [used, nt]
    int32_t        * ids;         // [used, nt] with a stride of experts
    int32_t        * ids_cont;    // [used, nt], may be null
    int              n_used;
    float            clamp_val;
    float            scale;

    // the same results in pinned host memory, each may be null
    float          * host_down;
    float          * host_weights;
    int32_t        * host_ids[2];
    uint32_t       * host_done;   // set to 1 when they are all there

    uint32_t       * arrived;     // NEMO_HAND_STAGES counters, 0 at first
};

static __device__ __forceinline__ void nemo_hand_wait(const nemo_hand_args & a, const nemo_hand_stage stage, const uint32_t n) {
    uint32_t v;
    do {
        asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(a.arrived + stage) : "memory");
    } while (v != n);
}

// a block of a q8_1 row: its values and its scale
static __device__ __forceinline__ float nemo_hand_load(const block_q8_1 * y, int (&u)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = nemo_ld((const int32_t *) y->qs + i);
    }
    return mmvq_few_h2f(*(const uint16_t *) &y->ds);
}

// nr rows of a Q8_0 matrix times nt columns: lane l < 8*nt2 of a warp gets the sum of the warp for row l/nt2 and column l%nt2
template <int nr, int nt>
static __device__ __forceinline__ float nemo_hand_sums(const hc_mix_block (&w)[nr], const int (&u)[nt][8], const float (&du)[nt], const int ib, const int lane) {
    constexpr int nt2 = mmvq_few_pow2(nt);
    constexpr int n   = 8*nt2;
    static_assert(nr <= 8 && n <= 32);
    float v[n];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int   q[8];
        float s = 0.0f;
        if (k < nr) {
            s = w[k].values(ib, q);
        }
#pragma unroll
        for (int j = 0; j < nt2; ++j) {
            v[k*nt2 + j] = k < nr && j < nt ? hc_mix_dot(q, u[j], s*du[j]) : 0.0f;
        }
    }
    float s = mmvq_few_reduce<n>(v, lane);
#pragma unroll
    for (int bit = n; bit < 32; bit *= 2) {
        s += __shfl_xor_sync(0xffffffff, s, bit);
    }
    return s;
}

template <typename T, int nt, bool front, bool back>
static __device__ __forceinline__ void nemo_hand_rows(const nemo_hand_args & a) {
    constexpr int nt2 = mmvq_few_pow2(nt);
    constexpr int nu  = NEMO_HAND_UP/NEMO_HAND_WARPS; // rows of latent_up per warp
    constexpr int ng  = 5;                            // groups of 3 warps, each group shares rows of latent_down
    constexpr int nd  = 5;                            // rows of latent_down per group
    constexpr int nr  = 8;                            // rows of the router per 256 threads
    constexpr int nk  = 4;                            // rows of the router that a thread has at a time
    constexpr int nc  = NEMO_EMBD/2/256;              // pairs of values of such a row per thread
    constexpr int nv  = nk*nt2;
    static_assert(nu*NEMO_HAND_WARPS == NEMO_HAND_UP && ng*nd >= NEMO_HAND_DOWN && 2*nr*NEMO_HAND_BLOCKS == NEMO_HAND_EXPERTS && nr == 2*nk);

    __shared__ float s_logits[2][2][8][nv];
    __shared__ float s_down[ng][3][8*nt2];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int b    = blockIdx.x;

    // the last warp signals the arrivals, because it has no rows of latent_down: a release waits for the loads under way
    const bool signals = tid == NEMO_HAND_THREADS - 32;

    const int  set        = tid / 256;
    const int  it         = tid % 256;
    const auto row_router = [&](const int k) { return 2*b + set + 2*NEMO_HAND_BLOCKS*k; };
    const auto at_router  = [&](const int k, const int c) { return (size_t) row_router(k)*(NEMO_EMBD/2) + 256*c + it; };
    mmvf_few_pair<T> wr[nk][nc];
    const auto load_router = [&](const int i, const int k) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            wr[i][c].load(a.router, at_router(k, c));
        }
    };
    const auto touch_router = [&](const int k) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"((const char *) a.router + at_router(k, c)*2*sizeof(T)));
        }
    };

    const int  g        = warp / 3;
    const int  ib       = warp % 3 * 32 + lane;
    const auto row_down = [&](const int k) { return g + ng*k; };
    hc_mix_block wd[nd];
    const auto load_down = [&]() {
#pragma unroll
        for (int k = 0; k < nd; ++k) {
            if (g < ng && row_down(k) < NEMO_HAND_DOWN) {
                wd[k].load(a.latent_down + (size_t) (b*NEMO_HAND_DOWN + row_down(k))*(NEMO_EMBD/QK8_0*sizeof(block_q8_0)), ib);
            } else {
                wd[k] = {}; // the sums are not used
            }
        }
    };

    // the thread that adds the parts of a logit makes its score too
    const int  sum_h  = it / nv;
    const int  sum_i  = it % nv;
    const int  sum_j  = sum_i % nt2;
    const bool has_sum = back && it < 2*nv && sum_j < nt;
    float bias = 0.0f;
    if (has_sum) {
        bias = nemo_ld(a.bias + row_router(sum_h*nk + sum_i/nt2));
    }

    if constexpr (front) {
        const bool has = lane < NEMO_LATENT/QK8_0; // the other lanes have the padding
        hc_mix_block wu[nu];
#pragma unroll
        for (int k = 0; k < nu; ++k) {
            if (has) {
                wu[k].load(a.latent_up + (size_t) (b*NEMO_HAND_UP + warp*nu + k)*(NEMO_LATENT/QK8_0*sizeof(block_q8_0)), lane);
            } else {
                wu[k] = {};
            }
        }
        if constexpr (back) {
            // the registers are full, the router waits in the L2
#pragma unroll
            for (int k = 0; k < nr; ++k) {
                touch_router(k);
            }
        }
        if (tid == 0) {
            nemo_hand_wait(a, NEMO_HAND_AT_LAT, nt);
        }
        __syncthreads();

        int   u [nt][8];
        float du[nt];
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            du[j] = nemo_hand_load(a.lat + j*(NEMO_HAND_LAT/QK8_1) + lane, u[j]);
        }
        const float s = nemo_hand_sums(wu, u, du, lane, lane);
        const int   k = lane / nt2;
        const int   j = lane % nt2;
        if (k < nu && j < nt) {
            a.up[j*NEMO_EMBD + b*NEMO_HAND_UP + warp*nu + k] = s;
        }
        __syncthreads();
        if (signals) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_UP);
        }
    }

    if constexpr (back) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            load_router(k, k);
        }
        load_down();
        if constexpr (!front) {
#pragma unroll
            for (int k = nk; k < nr; ++k) {
                touch_router(k);
            }
        }
        if (tid == 0) {
            nemo_hand_wait(a, NEMO_HAND_AT_X, nt);
        }
        __syncthreads();

        {
            // the registers have room for the values of 2 tokens, else each token is loaded for each half of the rows
            constexpr bool keep = nt <= 2;
            mmvf_few_pair<float> y[keep ? nt : 1][nc];
            const auto load_x = [&](const int i, const int j) {
#pragma unroll
                for (int c = 0; c < nc; ++c) {
                    y[i][c].load(a.mix.out[0], (size_t) j*(NEMO_EMBD/2) + 256*c + it);
                }
            };
            if constexpr (keep) {
#pragma unroll
                for (int j = 0; j < nt; ++j) {
                    load_x(j, j);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v[nv];
#pragma unroll
                for (int j = 0; j < nt2; ++j) {
                    if (!keep && j < nt) {
                        load_x(0, j);
                    }
#pragma unroll
                    for (int k = 0; k < nk; ++k) {
                        float s = 0.0f;
                        if (j < nt) {
                            const auto & yj = y[keep ? j : 0];
#pragma unroll
                            for (int c = 0; c < nc; ++c) {
                                const float2 p = wr[k][c].get();
                                ggml_cuda_mad(s, p.x, yj[c].v.x);
                                ggml_cuda_mad(s, p.y, yj[c].v.y);
                            }
                        }
                        v[k*nt2 + j] = s;
                    }
                }
                if (h == 0) {
#pragma unroll
                    for (int k = 0; k < nk; ++k) {
                        load_router(k, nk + k);
                    }
                }
                mmvf_few_reduce<nv>(v, lane);
                if (lane % (32/nv) == 0) {
                    s_logits[h][set][warp % 8][mmvf_few_sum_of(nv, lane)] = v[0];
                }
            }
        }
        __syncthreads();
        if (has_sum) {
            float p[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                p[n] = s_logits[sum_h][set][n][sum_i];
            }
            // the first steps of topk_moe_cuda
            float prob = 1.0f/(1.0f + expf(-mmvf_few_total(p)));
            if (__isnanf(prob)) {
                prob = -FLT_MAX;
            }
            float score = prob + bias;
            if (__isnanf(score)) {
                score = -FLT_MAX;
            }
            const int i = sum_j*NEMO_HAND_EXPERTS + row_router(sum_h*nk + sum_i/nt2);
            a.probs [i] = prob;
            a.scores[i] = score;
        }
        __syncthreads();
        if (signals) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_LOGITS);
        }

        if (g < ng) {
            int   u [nt][8];
            float du[nt];
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                du[j] = nemo_hand_load(a.mix.out_q8[0] + j*(NEMO_EMBD/QK8_1) + ib, u[j]);
            }
            const float s = nemo_hand_sums(wd, u, du, ib, lane);
            if (lane < 8*nt2) {
                s_down[g][warp % 3][lane] = s;
            }
        }
        __syncthreads();
        if (tid < NEMO_HAND_DOWN*nt) {
            const int   row = tid % NEMO_HAND_DOWN;
            const int   j   = tid / NEMO_HAND_DOWN;
            const int   i   = row/ng*nt2 + j;
            const auto &p   = s_down[row % ng];
            const float s   = p[0][i] + p[1][i] + p[2][i];
            const int   at  = j*NEMO_LATENT + b*NEMO_HAND_DOWN + row;
            a.down[at] = s;
            if (a.host_down != nullptr) {
                a.host_down[at] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_END);
        }
    }
}

// the experts of a token, for one warp. Lane k has the expert with rank k
static __device__ __forceinline__ void nemo_hand_top(const nemo_hand_args & a, const int it, const int lane) {
    constexpr int n = NEMO_HAND_EXPERTS/32;

    float prob [n];
    float score[n];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        prob [i] = a.probs [it*NEMO_HAND_EXPERTS + i*32 + lane];
        score[i] = a.scores[it*NEMO_HAND_EXPERTS + i*32 + lane];
    }

    float sum    = 0.0f;
    float out    = 0.0f;
    int   out_id = 0;
    for (int k = 0; k < a.n_used; ++k) {
        float best = score[0];
        float mine = prob[0];
        int   id   = lane;
#pragma unroll
        for (int i = 1; i < n; ++i) {
            if (score[i] > best) {
                best = score[i];
                mine = prob[i];
                id   = lane + i*32;
            }
        }
#pragma unroll
        for (int bit = 16; bit > 0; bit /= 2) {
            const float o  = __shfl_xor_sync(0xffffffff, best, bit);
            const int   oi = __shfl_xor_sync(0xffffffff, id,   bit);
            if (o > best || (o == best && oi < id)) {
                best = o;
                id   = oi;
            }
        }
        // the lane that has this expert found it as its own best one
        const float weight = __shfl_sync(0xffffffff, mine, id % 32);
        if (k == lane) {
            out    = weight;
            out_id = id;
        }
        if (id % 32 == lane) {
            // no index that depends on the data, the array stays in registers
#pragma unroll
            for (int i = 0; i < n; ++i) {
                score[i] = i == id/32 ? -INFINITY : score[i];
            }
            sum += weight;
        }
    }
    sum = max(warp_reduce_sum<32>(sum), a.clamp_val);
    out = out*(1.0f/sum)*a.scale;
    if (lane < a.n_used) {
        const int i = it*a.n_used + lane;
        a.weights[i] = out;
        a.ids[it*NEMO_HAND_EXPERTS + lane] = out_id;
        if (a.host_weights != nullptr) {
            a.host_weights[i] = out;
        }
        for (int32_t * ids : a.host_ids) {
            if (ids != nullptr) {
                ids[i] = out_id;
            }
        }
    }
}

template <int nt, bool front, bool back>
static __device__ __forceinline__ void nemo_hand_token(const nemo_hand_args & a, const int it) {
    constexpr int n_reads = back ? 2 : 1;
    constexpr int n_lat   = NEMO_LATENT/4; // threads with values of lat
    constexpr int n_sums  = NEMO_MIX_THREADS/32;
    static_assert(NEMO_STREAMS == 3 && NEMO_MIX_THREADS <= 2*NEMO_HAND_THREADS && n_sums <= 32);

    __shared__ float s_lat  [n_lat/32];
    __shared__ float s_sum  [n_reads][n_sums];
    __shared__ float s_scale[n_reads];

    const nemo_mix_args & m = a.mix;
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    // The threads of nemo_mix have 4 values of the embedding each. Here thread tid does the work of the threads tid and tid + 512 there
    const int64_t i0   = (int64_t) it*NEMO_MIX_THREADS + tid;
    const bool    more = tid < NEMO_MIX_THREADS - NEMO_HAND_THREADS;
    const auto each = [&](auto && fn) {
        fn(0);
        if (more) {
            fn(1);
        }
    };

    // all of this is read before the flag
    float4 v[2][3];
    float4 y[2];
    float4 gamma[2][n_reads];
    each([&](const int h) {
        const int64_t i = i0 + h*NEMO_HAND_THREADS;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            v[h][s] = nemo_ld((const float4 *) m.streams + 3*i + s);
        }
#pragma unroll
        for (int k = 0; k < n_reads; ++k) {
            gamma[h][k] = nemo_ld((const float4 *) m.gamma[k] + tid + h*NEMO_HAND_THREADS);
        }
        y[h] = nemo_ld((const float4 *) m.y[0] + i);
        if (!front && m.y[1] != nullptr) {
            const float4 y1 = nemo_ld((const float4 *) m.y[1] + i);
            y[h].x += y1.x;
            y[h].y += y1.y;
            y[h].z += y1.z;
            y[h].w += y1.w;
        }
    });
    // the small weights are read as 4 values too, their memory is padded
    const float4 m0 = nemo_ld((const float4 *) m.mix);
    const float4 m1 = nemo_ld((const float4 *) m.mix + 1);
    const float  m2 = nemo_ld(m.mix + 8);
    const float4 w  = nemo_ld((const float4 *) m.w);
    float4 r[n_reads];
#pragma unroll
    for (int k = 0; k < n_reads; ++k) {
        r[k] = nemo_ld((const float4 *) m.read[k]);
    }

    if constexpr (front) {
        const bool has = tid < n_lat;
        float4 x  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 gx = x;
        if (has) {
            x  = nemo_ld((const float4 *) a.part + it*n_lat + tid);
            gx = nemo_ld((const float4 *) a.gamma + tid);
        }
        if (tid == 0 && a.flag != nullptr) {
            ggml_cuda_wait_host(a.flag, a.late);
        }
        __syncthreads();
        if (has) {
            const float4 h = nemo_ld((const float4 *) a.host + it*n_lat + tid);
            x.x += h.x;
            x.y += h.y;
            x.z += h.z;
            x.w += h.w;
            const float sum = nemo_sum<32>(nemo_dot(x, x));
            if (lane == 0) {
                s_lat[warp] = sum;
            }
        }
        __syncthreads();
        if (tid < NEMO_HAND_LAT/4) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < n_lat/32; ++k) {
                sum += s_lat[k];
            }
            const float scale = rsqrtf(sum/NEMO_LATENT + a.eps);
            q8_store4(a.lat, it*(NEMO_HAND_LAT/4) + tid, make_float4(x.x*scale*gx.x, x.y*scale*gx.y, x.z*scale*gx.z, x.w*scale*gx.w));
        }
        __syncthreads();
        if (tid == 0) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_LAT);
            nemo_hand_wait(a, NEMO_HAND_AT_UP, NEMO_HAND_BLOCKS);
        }
        __syncthreads();
        each([&](const int h) {
            const float4 u = nemo_ld((const float4 *) a.up + i0 + h*NEMO_HAND_THREADS);
            y[h].x += u.x;
            y[h].y += u.y;
            y[h].z += u.z;
            y[h].w += u.w;
        });
    }

    const auto mixed = [&](const float x0, const float x1, const float x2, const float u) {
        return make_float3(m0.x*x0 + m0.y*x1 + m0.z*x2 + w.x*u, m0.w*x0 + m1.x*x1 + m1.y*x2 + w.y*u, m1.z*x0 + m1.w*x1 + m2*x2 + w.z*u);
    };
    float4 x[2][n_reads];
    each([&](const int h) {
        float4 (&s)[3] = v[h];
        const float3 v0 = mixed(s[0].x, s[0].y, s[0].z, y[h].x);
        const float3 v1 = mixed(s[0].w, s[1].x, s[1].y, y[h].y);
        const float3 v2 = mixed(s[1].z, s[1].w, s[2].x, y[h].z);
        const float3 v3 = mixed(s[2].y, s[2].z, s[2].w, y[h].w);
        s[0] = make_float4(v0.x, v0.y, v0.z, v1.x);
        s[1] = make_float4(v1.y, v1.z, v2.x, v2.y);
        s[2] = make_float4(v2.z, v3.x, v3.y, v3.z);
#pragma unroll
        for (int k = 0; k < n_reads; ++k) {
            const auto read = [&](const float3 u) { return r[k].x*u.x + r[k].y*u.y + r[k].z*u.z; };
            x[h][k] = make_float4(read(v0), read(v1), read(v2), read(v3));
            const float sum = nemo_sum<32>(nemo_dot(x[h][k], x[h][k]));
            if (lane == 0) {
                s_sum[k][h*NEMO_HAND_WARPS + warp] = sum;
            }
        }
    });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < n_reads; ++k) {
            const float sum = nemo_sum<32>(lane < n_sums ? s_sum[k][lane] : 0.0f);
            if (lane == 0) {
                s_scale[k] = rsqrtf(sum/NEMO_EMBD + m.eps);
            }
        }
    }
    __syncthreads();
    const auto store = [&](const int k) {
        const float scale = s_scale[k];
        each([&](const int h) {
            const int64_t i = i0 + h*NEMO_HAND_THREADS;
            const float4 & u = x[h][k];
            const float4 & g = gamma[h][k];
            const float4   t = make_float4(u.x*scale*g.x, u.y*scale*g.y, u.z*scale*g.z, u.w*scale*g.w);
            ((float4 *) m.out[k])[i] = t;
            if (m.out_q8[k] != nullptr) {
                q8_store4(m.out_q8[k], i, t);
            }
        });
    };
    store(0);
    if constexpr (back) {
        __syncthreads();
        if (tid == 0) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_X);
        }
        store(1);
    }
    // nobody in this kernel reads the new streams
    each([&](const int h) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ((float4 *) m.next)[3*(i0 + h*NEMO_HAND_THREADS) + s] = v[h][s];
        }
    });

    if (back && warp == NEMO_HAND_WARPS - 1) {
        nemo_hand_wait(a, NEMO_HAND_AT_LOGITS, NEMO_HAND_BLOCKS);
        nemo_hand_top(a, it, lane);
    }
    __syncthreads();
    if (it > 0) {
        if (tid == 0) {
            moe_router_arrive(a.arrived + NEMO_HAND_AT_END);
        }
        return;
    }
    if (tid == 0) {
        nemo_hand_wait(a, NEMO_HAND_AT_END, (back ? NEMO_HAND_BLOCKS : 0) + nt - 1);
        if (back && a.host_done != nullptr) {
            __threadfence_system();
            *(volatile uint32_t *) a.host_done = 1;
        }
#pragma unroll
        for (int k = 0; k < NEMO_HAND_STAGES; ++k) {
            ((volatile uint32_t *) a.arrived)[k] = 0; // for the next kernel
        }
    }
    if (back && a.ids_cont != nullptr) {
        // its memory can be a part of what the other blocks have read
        __syncthreads();
        if (warp < nt && lane < a.n_used) {
            a.ids_cont[warp*a.n_used + lane] = a.ids[warp*NEMO_HAND_EXPERTS + lane];
        }
    }
}

template <typename T, int nt, bool front, bool back>
__launch_bounds__(NEMO_HAND_THREADS, 1)
static __global__ void nemo_hand(const nemo_hand_args a) {
    static_assert(nt <= NEMO_TOKENS && (front || back));
    const int it = (int) blockIdx.x - NEMO_HAND_BLOCKS;
    if (it < 0) {
        nemo_hand_rows<T, nt, front, back>(a);
    } else {
        nemo_hand_token<nt, front, back>(a, it);
    }
}

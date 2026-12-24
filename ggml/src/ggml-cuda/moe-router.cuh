#pragma once

// One kernel for the router of the experts, for batches of 1 to 8 tokens:
//   logits = router*x, weights and ids of the best experts of softmax(logits), the weights divided by their sum
//   next   = the scores of the experts of the next layer, a second matrix for the same x (optional)
// As separate kernels (2 matmuls, topk_moe_cuda, a copy that closes the gaps of the ids) the starts and ends take most of the time.
// The operations and their order are those of mul_mat_vec_f with blocks of 256, topk_moe_cuda and mul_mat_vec_q_few, so the results have the same bits.

#include "hc-mix.cuh"
#include "mmvf-few.cuh"

static constexpr int MOE_ROUTER_EMBD    = 2048;
static constexpr int MOE_ROUTER_EXPERTS = 256;
static constexpr int MOE_ROUTER_THREADS = 512;
static constexpr int MOE_ROUTER_TOKENS  = 8; // max. batch
static constexpr int MOE_ROUTER_BLOCKS  = 33; // min. number of blocks: 8 rows of next in all but the first one

struct moe_router_args {
    const float      * x;        // [embd, nt]
    const void       * router;   // F32 or BF16 [embd, experts]
    const block_q8_1 * x_q8;     // q8_1 rows of x
    const char       * next;     // Q8_0 [embd, experts], may be null
    float            * logits;   // scratch [experts, nt]
    float            * weights;  // [used, nt]
    int32_t          * ids;      // [used, nt] with a stride of experts
    int32_t          * ids_cont; // [used, nt], may be null
    float            * next_out; // [experts, nt]
    uint32_t         * arrived;  // 2 counters, 0 at first
    int                n_used;
    float              clamp_val;

    // the same results in pinned host memory, each may be null
    float            * host_x;       // [embd, nt]
    float            * host_weights; // [used, nt]
    int32_t          * host_ids[2];  // [used, nt]
    float            * host_next;    // [experts, nt]
    uint32_t         * host_done;    // set to 1 when they are all there
};

// Only the first block waits, for the others and two times. The others do not wait after their first arrival, so each wait has a counter of its own:
// with one counter, the second arrival of a fast block could replace the missing first one of a slow block.
static __device__ __forceinline__ void moe_router_arrive(uint32_t * counter) {
    asm volatile("red.add.release.gpu.u32 [%0], 1;" :: "l"(counter) : "memory");
}

static __device__ __forceinline__ void moe_router_wait(uint32_t * counter, const uint32_t n) {
    uint32_t v;
    do {
        asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
    } while (v != n);
    *(volatile uint32_t *) counter = 0; // for the next kernel
}

// a warp per token, the steps of topk_moe_cuda for a softmax with normalized weights; returns the id with the rank of the lane and its weight
static __device__ __forceinline__ int moe_router_top(const moe_router_args & a, const int j, const int lane, float & weight) {
    constexpr int n = MOE_ROUTER_EXPERTS/WARP_SIZE;

    float wt[n];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        wt[i] = a.logits[j*MOE_ROUTER_EXPERTS + i*WARP_SIZE + lane];
    }

    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        max_val = max(max_val, wt[i]);
    }
    max_val = warp_reduce_max(max_val);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        wt[i] = expf(wt[i] - max_val);
        sum += wt[i];
    }
    sum = warp_reduce_sum(sum);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        wt[i] *= inv;
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    float wt_sum = 0.0f;
    float out    = 0.0f;
    int   out_id = 0;
    for (int k = 0; k < a.n_used; ++k) {
        float best = wt[0];
        int   id   = lane;
#pragma unroll
        for (int i = 1; i < n; ++i) {
            if (wt[i] > best) {
                best = wt[i];
                id   = lane + i*WARP_SIZE;
            }
        }
#pragma unroll
        for (int bit = WARP_SIZE/2; bit > 0; bit /= 2) {
            const float o  = __shfl_xor_sync(0xffffffff, best, bit);
            const int   oi = __shfl_xor_sync(0xffffffff, id,   bit);
            if (o > best || (o == best && oi < id)) {
                best = o;
                id   = oi;
            }
        }
        if (k == lane) {
            out    = best;
            out_id = id;
        }
        if (id % WARP_SIZE == lane) {
            // no index that depends on the data, the array stays in registers
#pragma unroll
            for (int i = 0; i < n; ++i) {
                wt[i] = i == id / WARP_SIZE ? -INFINITY : wt[i];
            }
            wt_sum += best;
        }
    }
    wt_sum = max(warp_reduce_sum(wt_sum), a.clamp_val);
    weight = out * (1.0f / wt_sum);
    if (lane < a.n_used) {
        a.weights[j*a.n_used + lane]       = weight;
        a.ids[j*MOE_ROUTER_EXPERTS + lane] = out_id;
    }
    return out_id;
}

template <typename T, int nt>
__launch_bounds__(MOE_ROUTER_THREADS, 1)
static __global__ void moe_router(const moe_router_args a) {
    constexpr int nh  = nt > 4 ? 2 : 1;     // halves of the batch, the registers have room for the values of 4 tokens
    constexpr int n0  = nh == 2 ? 4 : nt;   // tokens of the first half
    constexpr int nt2 = mmvq_few_pow2(n0);
    constexpr int nn2 = mmvq_few_pow2(nt);  // for next
    constexpr int nk  = 4; // rows of the router per thread
    constexpr int nc  = MOE_ROUTER_EMBD/2/256; // pairs of values of a row per thread
    constexpr int nv  = nk*nt2;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int nblk = gridDim.x;

    __shared__ float s_part[nh][2][8][nv];
    __shared__ float s_next[8][2][nn2];

    // 256 threads share a row of the router
    const int  set = tid / 256;
    const int  it  = tid % 256;
    const auto row = [&](const int k) { return 2*blockIdx.x + set + k*2*nblk; };
    mmvf_few_pair<T> w[nk][nc];
#pragma unroll
    for (int k = 0; k < nk; ++k) {
        if (row(k) < MOE_ROUTER_EXPERTS) {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[k][c].load(a.router, (size_t) row(k)*(MOE_ROUTER_EMBD/2) + 256*c + it);
            }
        } else {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                w[k][c] = {}; // the sums are not used
            }
        }
    }

    // 64 threads share a row of next, the first block has other work
    const int  row_next = 8*((int) blockIdx.x - 1) + tid/64;
    const int  ib       = tid % 64;
    const bool has_next = a.next != nullptr && blockIdx.x > 0 && 8*((int) blockIdx.x - 1) < MOE_ROUTER_EXPERTS;
    hc_mix_block wn;
    if (has_next) {
        wn.load(a.next + (size_t) row_next*(MOE_ROUTER_EMBD/QK8_0*sizeof(block_q8_0)), ib);
    }

    {
        mmvf_few_pair<float> y[n0][nc];
        const auto load_x = [&](const int i, const int j) {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                y[i][c].load(a.x, (size_t) j*(MOE_ROUTER_EMBD/2) + 256*c + it);
            }
        };
#pragma unroll
        for (int j = 0; j < n0; ++j) {
            load_x(j, j);
        }
        float2 x[nk][nc];
#pragma unroll
        for (int k = 0; k < nk; ++k) {
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                x[k][c] = w[k][c].get();
            }
        }
#pragma unroll
        for (int h = 0; h < nh; ++h) {
            float v[nv];
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
#pragma unroll
                for (int k = 0; k < nk; ++k) {
                    float s = 0.0f;
                    if (4*h + j < nt) {
#pragma unroll
                        for (int c = 0; c < nc; ++c) {
                            ggml_cuda_mad(s, x[k][c].x, y[j][c].v.x);
                            ggml_cuda_mad(s, x[k][c].y, y[j][c].v.y);
                        }
                    }
                    v[k*nt2 + j] = s;
                }
                // the values of a token make room for one of the second half
                if (h == 0 && 4 + j < nt) {
                    load_x(j, 4 + j);
                }
            }
            mmvf_few_reduce<nv>(v, lane);
            if (lane % (WARP_SIZE/nv) == 0) {
                s_part[h][set][warp % 8][mmvf_few_sum_of(nv, lane)] = v[0];
            }
        }
        __syncthreads();
        const int h = it / nv;
        const int i = it % nv;
        const int k = i / nt2;
        const int j = 4*h + i % nt2;
        if (h < nh && j < nt && row(k) < MOE_ROUTER_EXPERTS) {
            float p[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                p[n] = s_part[h][set][n][i];
            }
            a.logits[j*MOE_ROUTER_EXPERTS + row(k)] = mmvf_few_total(p);
        }
        __syncthreads();
        if (blockIdx.x > 0 && tid == 0) {
            moe_router_arrive(a.arrived);
        }
    }

    // the last blocks have the least work, each copies a token of x
    if (a.host_x != nullptr && nblk - 1 - (int) blockIdx.x < nt && set == 0) {
        const size_t   i   = (size_t) (nblk - 1 - blockIdx.x)*(MOE_ROUTER_EMBD/2) + it;
        const float2 * src = (const float2 *) a.x      + i;
        float2       * dst = (float2       *) a.host_x + i;
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            dst[256*c] = src[256*c];
        }
    }

    if (has_next) {
        int   u [nt][8];
        float du[nt];
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            const block_q8_1 & b = a.x_q8[j*(MOE_ROUTER_EMBD/QK8_1) + ib];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                u[j][i] = ((const int *) b.qs)[i];
            }
            du[j] = mmvq_few_h2f(*(const uint16_t *) &b.ds);
        }
        int q[8];
        const float s = wn.values(ib, q);
        float v[nn2];
#pragma unroll
        for (int j = 0; j < nn2; ++j) {
            float sum = 0.0f;
            if (j < nt) {
                int si = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    si = ggml_cuda_dp4a(q[i], u[j][i], si);
                }
                sum += mmvq_few_i2f(si)*(s*du[j]);
            }
            v[j] = sum;
        }
        float t = mmvq_few_reduce<nn2>(v, lane);
#pragma unroll
        for (int b = nn2; b < WARP_SIZE; b *= 2) {
            t += __shfl_xor_sync(0xffffffff, t, b);
        }
        if (lane < nn2) {
            s_next[tid/64][warp % 2][lane] = t;
        }
        __syncthreads();
        if (ib < nt) {
            a.next_out[ib*MOE_ROUTER_EXPERTS + row_next] = s_next[tid/64][0][ib] + s_next[tid/64][1][ib];
        }
        // the 8 neighbours of a token from the threads of one warp
        if (a.host_next != nullptr && tid < 8*nt) {
            const int k = tid % 8;
            const int j = tid / 8;
            a.host_next[j*MOE_ROUTER_EXPERTS + 8*((int) blockIdx.x - 1) + k] = s_next[k][0][j] + s_next[k][1][j];
        }
        __syncthreads();
    }

    if (blockIdx.x > 0) {
        if (tid == 0) {
            moe_router_arrive(a.arrived + 1);
        }
        return;
    }

    if (tid == 0) {
        moe_router_wait(a.arrived, nblk - 1);
    }
    __syncthreads();
    int   id     = 0;
    float weight = 0.0f;
    if (warp < nt) {
        id = moe_router_top(a, warp, lane, weight);
        if (lane < a.n_used) {
            const int i = warp*a.n_used + lane;
            if (a.host_weights != nullptr) {
                a.host_weights[i] = weight;
            }
            for (int32_t * ids : a.host_ids) {
                if (ids != nullptr) {
                    ids[i] = id;
                }
            }
        }
    }

    // ids_cont can have the memory of x_q8, which the other blocks read for next
    if (tid == 0) {
        moe_router_wait(a.arrived + 1, nblk - 1);
    }
    __syncthreads();
    if (a.host_done != nullptr && tid == 0) {
        __threadfence_system();
        *(volatile uint32_t *) a.host_done = 1;
    }
    if (a.ids_cont != nullptr && warp < nt && lane < a.n_used) {
        a.ids_cont[warp*a.n_used + lane] = id;
    }
}

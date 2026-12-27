#pragma once

// One kernel for the shared expert of a MoE layer, for batches of 2 to 8 tokens of 2048 values with 512 hidden values:
//   tmp = silu(gate*x)*(up*x), dst = (down*tmp)*sigmoid(gate_inp*x)
// It also does the small steps around it: the q8_1 rows of x for the matmuls of the routed experts, the table with the slots of the experts and its lookup.
// As 10 kernels, the starts and ends cost more time than the reads of the three matrices. Here the weights are requested long before their use,
// and the only wait between the blocks is the one for tmp.
// The operations and their order are the same as in the separate kernels, so the results have the same bits.

#include "hc-mix.cuh"
#include "mmvf-few.cuh"

#ifndef SHEXP_STAMP
#define SHEXP_STAMP(i)
#endif

static constexpr int SHEXP_EMBD    = 2048;
static constexpr int SHEXP_FF      = 512;
static constexpr int SHEXP_THREADS = 512;
static constexpr int SHEXP_TOKENS  = 8;  // max. batch
static constexpr int SHEXP_HALF    = 4;  // tokens whose sums fit in the registers at a time
static constexpr int SHEXP_MAIN    = 32; // blocks with rows of the matrices
static constexpr int SHEXP_HELP    = 4;  // blocks for the gate of the tokens and the slots
static constexpr int SHEXP_TMP     = (SHEXP_FF + 1)*SHEXP_TOKENS;

struct shexp_args {
    const float   * x;        // [embd, nt]
    const char    * gate;     // Q8_0 [embd, ff]
    const char    * up;       // Q8_0 [embd, ff]
    const char    * down;     // Q8_0 [ff, embd]
    const float   * gate_inp; // [embd]
    float         * tmp;      // scratch: [ff, 8], then sigmoid(gate_inp*x) of each token
    float         * dst;      // [embd, nt]
    block_q8_1    * x_q8;     // q8_1 rows of x, may be null
    uint32_t      * arrived;  // counter of the barrier, 0 at first
    const int32_t * map_host; // [n_map] in pinned memory, may be null: then there is nothing to look up
    int32_t       * map;      // [n_map]
    const int32_t * ids;      // [n_ids]
    int32_t       * slots;    // [n_ids], may be null
    int             n_map;
    int             n_ids;
};

// the gates of tokens h and h + 4 and the slots
template <int nt>
static __device__ __forceinline__ void shexp_help(const shexp_args & a, const int h, float (&s_part)[2][8]) {
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int it   = tid % 256; // as in mmvf_few_rows, 256 threads share the row
    const int set  = tid / 256;
    const int j    = h + SHEXP_HELP*set;

    if (a.map_host != nullptr) {
        if (h == 2 && tid < a.n_map) {
            a.map[tid] = a.map_host[tid];
        }
        if (h == 3 && tid < a.n_ids && a.slots != nullptr) {
            a.slots[tid] = a.map_host[a.ids[tid]];
        }
    }

    if (j < nt) {
        float2 w[4];
        float2 y[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            w[c] = ((const float2 *) a.gate_inp)[c*256 + it];
            y[c] = ((const float2 *) (a.x + j*SHEXP_EMBD))[c*256 + it];
        }
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ggml_cuda_mad(s, w[c].x, y[c].x);
            ggml_cuda_mad(s, w[c].y, y[c].y);
        }
        mmvf_few_reduce<1>(&s, lane);
        if (lane == 0) {
            s_part[set][it / WARP_SIZE] = s;
        }
    }
    __syncthreads();
    if (it == 0 && j < nt) {
        a.tmp[SHEXP_FF*SHEXP_TOKENS + j] = 1.0f / (1.0f + expf(-mmvf_few_total(s_part[set])));
    }
}

// A Q8_0 block of 34 bytes lies in 3 aligned pieces of 16 bytes. A load of 16 bytes costs the load unit as much as one of 4 bytes, so 3 loads replace 9.
// The weights stay as they are: the values that they are multiplied with get the same place in the pieces, with zeros around them.
struct q8_pieces {
    int4 p[3];

    // block ib of a row that is aligned to 16 bytes
    __device__ __forceinline__ void load(const char * row, const int ib) {
        const int4 * q = (const int4 *) (row + ib*sizeof(block_q8_0) - 2*(ib % 8));
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            p[i] = hc_mix_ld4(q + i);
        }
    }

    __device__ __forceinline__ float scale(const int ib) const {
        const int a = ib & 2 ? p[0].y : p[0].x;
        const int b = ib & 2 ? p[0].w : p[0].z;
        const uint32_t w = ib & 4 ? b : a;
        return mmvq_few_h2f(ib & 1 ? w >> 16 : w & 0xFFFF);
    }

    // first byte of the values in the pieces
    static __device__ __forceinline__ int offset(const int ib) {
        return 2*(ib % 8) + 2;
    }
};

// product of two blocks, u: values in their place, d: product of the scales
static __device__ __forceinline__ float q8_pieces_dot(const q8_pieces & w, const int4 (&u)[3], const float d) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        s = ggml_cuda_dp4a(w.p[i].x, u[i].x, s);
        s = ggml_cuda_dp4a(w.p[i].y, u[i].y, s);
        s = ggml_cuda_dp4a(w.p[i].z, u[i].z, s);
        s = ggml_cuda_dp4a(w.p[i].w, u[i].w, s);
    }
    return 0.0f + mmvq_few_i2f(s)*d;
}

template <int nt>
__launch_bounds__(SHEXP_THREADS, 1)
static __global__ void shexp_block(const shexp_args a) {
    constexpr int nh  = nt > SHEXP_HALF ? 2 : 1;    // halves of the batch
    constexpr int nt2 = mmvq_few_pow2(nh == 2 ? SHEXP_HALF : nt);
    static_assert(nt <= SHEXP_TOKENS);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int ibl  = blockIdx.x;

    __shared__ __align__(16) char s_x[nt][SHEXP_EMBD/QK8_1][48]; // the q8 values of x, later those of tmp, see q8_pieces
    __shared__ float s_dx[nt][SHEXP_EMBD/QK8_1];
    __shared__ float s_part[nh][8][2][16];

    if (ibl >= SHEXP_MAIN) {
        shexp_help<nt>(a, ibl - SHEXP_MAIN, *(float (*)[2][8]) s_part);
        __syncthreads();
        if (tid == 0) {
            hc_mix_arrive(a.arrived, ibl, SHEXP_MAIN + SHEXP_HELP);
        }
        return;
    }

    SHEXP_STAMP(0);
    float4 x[nt];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
        const float4 * p = (const float4 *) (a.x + j*SHEXP_EMBD) + tid;
        asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x[j].x), "=f"(x[j].y), "=f"(x[j].z), "=f"(x[j].w) : "l"(p));
    }

    for (int i = tid; i < nt*(SHEXP_EMBD/QK8_1)*3; i += SHEXP_THREADS) {
        ((int4 *) s_x)[i] = make_int4(0, 0, 0, 0);
    }

    // gate and up: 64 threads share a row, a block has the rows of 16 hidden values
    const int gw = tid / 64;
    const int iw = tid % 64;
    q8_pieces w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k].load((k < 2 ? a.gate : a.up) + (size_t) (16*ibl + 8*(k % 2) + gw)*(SHEXP_EMBD/QK8_0*sizeof(block_q8_0)), iw);
    }
    // down: 16 threads share a row, a block has 64 rows
    const int gd = tid / 16;
    const int id = tid % 16;
    q8_pieces wd[2];
    const auto row_down = [&](const int k, const int g) {
        return a.down + (size_t) (64*ibl + 32*k + g)*(SHEXP_FF/QK8_0*sizeof(block_q8_0));
    };
    const auto load_down = [&]() {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            wd[k].load(row_down(k, gd), id);
        }
    };
    SHEXP_STAMP(1);
    __syncthreads();
    // the rows of quantize_q8_1
#pragma unroll
    for (int j = 0; j < nt; ++j) {
        const float4 v = x[j];
        const float amax = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const float d    = amax / 127.0f;
        char4 q;
        q.x = amax == 0.0f ? 0 : roundf(v.x / d);
        q.y = amax == 0.0f ? 0 : roundf(v.y / d);
        q.z = amax == 0.0f ? 0 : roundf(v.z / d);
        q.w = amax == 0.0f ? 0 : roundf(v.w / d);
        {
            uint16_t * p = (uint16_t *) (s_x[j][tid / 8] + q8_pieces::offset(tid / 8) + 4*(tid % 8));
            p[0] = (uint16_t) ((uint8_t) q.x | (uint8_t) q.y << 8);
            p[1] = (uint16_t) ((uint8_t) q.z | (uint8_t) q.w << 8);
        }
        if (tid % 8 == 0) {
            s_dx[j][tid / 8] = __half2float(__float2half(d));
        }
        // 2 of the 64 blocks of the row for the other matmuls
        if (warp == ibl / 2) {
            const int sum = warp_reduce_sum<8>((int) q.x + q.y + q.z + q.w);
            if (a.x_q8 != nullptr && lane / 16 == ibl % 2) {
                block_q8_1 & b = a.x_q8[j*(SHEXP_EMBD/QK8_1) + tid / 8];
                ((char4 *) b.qs)[tid % 8] = q;
                if (tid % 8 == 0) {
                    b.ds = make_half2(d, d * sum);
                }
            }
        }
    }
    // The rows of down come after that, the shuffles above would wait behind these loads.
    // A release waits for the reads of its warp, so warp 0 has none under way at the barrier. Another warp gets its rows closer
    if (warp != 0) {
        load_down();
    }
    if (warp == 1) {
        const char * p = row_down(lane / 16, 0) + (lane % 16)*128;
        if ((lane % 16)*128 < 2*(int) (SHEXP_FF/QK8_0*sizeof(block_q8_0)) + 128) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
        }
    }
    SHEXP_STAMP(2);
    __syncthreads();

    // stage 1: the sums of gate*x and up*x
    {
        float s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s[k] = w[k].scale(iw);
        }
#pragma unroll
        for (int h = 0; h < nh; ++h) {
            constexpr int nv = 4*nt2;
            float v[nv];
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                if (h*SHEXP_HALF + j < nt) {
                    const int4 * p = (const int4 *) s_x[h*SHEXP_HALF + j][iw];
                    const int4   u[3] = { p[0], p[1], p[2] };
                    const float  d  = s_dx[h*SHEXP_HALF + j][iw];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k*nt2 + j] = q8_pieces_dot(w[k], u, s[k]*d);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k*nt2 + j] = 0.0f;
                    }
                }
            }
            float r = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
            for (int b = nv; b < WARP_SIZE; b *= 2) {
                r += __shfl_xor_sync(0xffffffff, r, b);
            }
            if (lane < nv) {
                s_part[h][gw][warp % 2][lane] = r;
            }
        }
    }
    SHEXP_STAMP(3);
    __syncthreads();
    if (tid < 16*nt) {
        const int j = tid / 16;
        const int g = tid % 8;
        const int i = (tid / 8 % 2)*nt2 + j % SHEXP_HALF;
        const auto & p = s_part[j / SHEXP_HALF][g];
        const float vg = p[0][i]         + p[1][i];
        const float vu = p[0][i + 2*nt2] + p[1][i + 2*nt2];
        a.tmp[j*SHEXP_FF + 16*ibl + tid % 16] = ggml_cuda_op_silu_single(vg) * vu;
    }
    __syncthreads();
    SHEXP_STAMP(4);
    if (tid == 0) {
        hc_mix_arrive(a.arrived, ibl, SHEXP_MAIN + SHEXP_HELP);
    }
    if (warp == 0) {
        load_down();
    }
    if (tid == 0) {
        hc_mix_wait(a.arrived, 1);
    }
    __syncthreads();

    SHEXP_STAMP(5);
    // stage 2: each block makes all the q8 rows of tmp
    {
        float t[nt];
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            t[j] = a.tmp[j*SHEXP_FF + tid];
        }
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            const float  amax = warp_reduce_max<QK8_1>(fabsf(t[j]));
            const float  d    = amax / 127.0f;
            const int8_t q    = amax == 0.0f ? 0 : roundf(t[j] / d);
            s_x[j][warp][q8_pieces::offset(warp) + lane] = q; // the zeros stay
            if (lane == 0) {
                s_dx[j][warp] = __half2float(__float2half(d));
            }
        }
    }
    float g[nt];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
        g[j] = a.tmp[SHEXP_FF*SHEXP_TOKENS + j];
    }
    SHEXP_STAMP(6);
    __syncthreads();

    {
        float s[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            s[k] = wd[k].scale(id);
        }
#pragma unroll
        for (int h = 0; h < nh; ++h) {
            constexpr int nv = 2*nt2;
            float v[nv];
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                if (h*SHEXP_HALF + j < nt) {
                    const int4 * p = (const int4 *) s_x[h*SHEXP_HALF + j][id];
                    const int4   u[3] = { p[0], p[1], p[2] };
                    const float  d  = s_dx[h*SHEXP_HALF + j][id];
                    v[j]       = q8_pieces_dot(wd[0], u, s[0]*d);
                    v[nt2 + j] = q8_pieces_dot(wd[1], u, s[1]*d);
                } else {
                    v[j]       = 0.0f;
                    v[nt2 + j] = 0.0f;
                }
            }
            float r = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
            for (int b = nv; b < 16; b *= 2) {
                r += __shfl_xor_sync(0xffffffff, r, b);
            }
            const int j = h*SHEXP_HALF + id % nt2;
            if (id < nv && j < nt) {
                a.dst[j*SHEXP_EMBD + 64*ibl + 32*(id / nt2) + gd] = r * g[j];
            }
        }
    }

    SHEXP_STAMP(7);
    // the counter is 0 again when all blocks are here
    if (tid == 0) {
        hc_mix_arrive(a.arrived, ibl, SHEXP_MAIN);
    }
}

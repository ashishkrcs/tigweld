#pragma once

// One kernel for the hyper-connection step between two parts of a layer, for batches of 1 to 4 tokens and 4 streams of 2048 values:
//   post  = residual + x*2*sigmoid(inject), norm = RMS norm of each stream of post times gamma
//   lo    = scale*(down*norm), mixed = scale * sum over the streams of norm*sigmoid(up*silu(lo))
// As 5 kernels, the starts and ends cost as much time as the reads of the two matrices. Here a barrier over all blocks separates the stages,
// and the weights of a stage are already on their way to the registers while the stage before it runs.
// The operations and their order are the same as in the separate kernels, so the results have the same bits.

#include "common.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mmvq-few.cuh"
#include "unary.cuh"

#include <cstdint>

static constexpr int HC_MIX_EMBD    = 2048;
static constexpr int HC_MIX_STREAMS = 4;
static constexpr int HC_MIX_WIDE    = HC_MIX_EMBD*HC_MIX_STREAMS;
static constexpr int HC_MIX_LO      = 256;
static constexpr int HC_MIX_DOWN    = HC_MIX_LO + HC_MIX_STREAMS; // rows of down: lo, then the inject weights of the next step
static constexpr int HC_MIX_THREADS = 512;
static constexpr int HC_MIX_BLOCKS  = 33; // min. number of blocks, each has 2 groups of threads with up to 4 rows of down

struct hc_mix_args {
    const float * x;        // [embd, nt]
    const float * residual; // [embd, streams, nt]
    const float * inject;   // [streams, nt] with stride_inject
    const float * gamma;    // [embd, streams]
    const char  * down;     // Q8_0 [wide, down]
    const char  * up;       // Q8_0 [lo, wide]
    float       * post;     // [embd, streams, nt]
    float       * norm;     // [embd, streams, nt], only used inside
    char        * norm_q8;  // scratch of 36*wide/32 bytes per token
    float       * lo;       // [down, nt]
    float       * mixed;    // [embd, nt]
    block_q8_1  * mixed_q8; // q8_1 rows of mixed, may be null
    uint32_t    * arrived;  // counter of the barrier, 0 at first
    int64_t       stride_inject;
    int           n_embd;
    float         inject_scale;
    float         eps;
    float         lo_scale;
    float         lo_bias;
    float         mix_scale;
};

// The barriers use a counter as grid_group::sync() of cooperative groups: arrivals with release, polls with acquire.
// The arrivals of a barrier add up to 0x80000000, so the top bit is 1 after the first barrier of a kernel and 0 after the second one.
static __device__ __forceinline__ void hc_mix_arrive(uint32_t * arrived, const int rank, const int n) {
    const uint32_t v = rank == 0 ? 0x80000000u - (n - 1) : 1u;
    asm volatile("red.add.release.gpu.u32 [%0], %1;" :: "l"(arrived), "r"(v) : "memory");
}

static __device__ __forceinline__ void hc_mix_wait(const uint32_t * arrived, const uint32_t top) {
    uint32_t v;
    do {
        asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(arrived) : "memory");
    } while (v >> 31 != top);
}

static __device__ __forceinline__ uint32_t hc_mix_ld(const uint32_t * p) {
    uint32_t v;
    // volatile keeps the place of the load, the compiler would move it to the first use
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// block ib of a Q8_0 row, see mmvq_few_type<GGML_TYPE_Q8_0>
struct hc_mix_block {
    uint32_t w[9];

    __device__ __forceinline__ void load(const char * row, const int ib) {
        const bool       odd = ib & 1;
        const uint32_t * p   = (const uint32_t *) (row + ib*sizeof(block_q8_0) - (odd ? 2 : 0));
        // even: d q0 q1 | q2 .. q5 | ... | q30 q31 (d of the next block), odd: (q30 q31 of the block before) d | q0 .. q3 | ...
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            w[i] = hc_mix_ld(p + i);
        }
    }

    __device__ __forceinline__ float values(const int ib, int (&v)[8]) const {
        const bool odd = ib & 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = odd ? (int) w[i + 1] : (int) __funnelshift_rc(w[i], w[i + 1], 16);
        }
        return mmvq_few_h2f(odd ? w[0] >> 16 : w[0] & 0xFFFF);
    }
};

// n sums over 8 lanes, with the same tree as mmvq_few_reduce: lane l gets the sums l, l + 8, ... or the sum l % n
template <int n, int bit = 1>
static __device__ __forceinline__ void hc_mix_reduce8(float * v, const int lane) {
    if constexpr (bit < 8) {
        if constexpr (n == 1) {
            v[0] += __shfl_xor_sync(0xffffffff, v[0], bit);
            hc_mix_reduce8<1, 2*bit>(v, lane);
        } else {
            const bool hi = lane & bit;
#pragma unroll
            for (int i = 0; i < n/2; ++i) {
                const float keep = hi ? v[2*i + 1] : v[2*i];
                const float send = hi ? v[2*i] : v[2*i + 1];
                v[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
            }
            hc_mix_reduce8<n/2, 2*bit>(v, lane);
        }
    }
}

// n_first: rows of down that the blocks of the first stage request before it
// early:   request the rows of up as soon as registers are free, else after the second barrier
// hold:    the warp that signals an arrival has no reads under way, a release waits for them
template <int nt, int n_first, bool early, bool hold>
__launch_bounds__(HC_MIX_THREADS, 1)
static __global__ void hc_mix_q8(const hc_mix_args a) {
    constexpr int nt2 = mmvq_few_pow2(nt);
    constexpr int nk  = 4; // rows of down per thread, rows of up per thread

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int nblk = gridDim.x;

    __shared__ float s_sum[HC_MIX_THREADS/WARP_SIZE];
    __shared__ float s_part[2][8][16];
    __shared__ __align__(16) char s_q[4][HC_MIX_LO];
    __shared__ float s_d[4][HC_MIX_LO/QK8_1];
    __shared__ float s_gate[16][64];

    // down: 256 threads share a row
    const int  gd  = 2*blockIdx.x + tid/256;
    const int  ibd = tid % 256;
    const auto row_down = [&](const int k) { return gd + k*2*nblk; };
    hc_mix_block wd[nk];
    const auto load_down = [&](const int k) {
        if (row_down(k) < HC_MIX_DOWN) {
            wd[k].load(a.down + (size_t) row_down(k)*(HC_MIX_WIDE/QK8_0*sizeof(block_q8_0)), ibd);
        } else {
            wd[k] = {}; // the sum is not used
        }
    };

    // up: 8 threads have the rows of all streams for one value of the result, 64 values per block
    const bool has_up = blockIdx.x < HC_MIX_EMBD/64;
    const int  gu     = tid / 8;
    const int  ibu    = tid % 8;
    hc_mix_block wu[nk];
    const auto load_up = [&](const int ih) {
        if (has_up) {
            wu[ih].load(a.up + (size_t) (ih*HC_MIX_EMBD + 64*blockIdx.x + gu)*(HC_MIX_LO/QK8_0*sizeof(block_q8_0)), ibu);
        }
    };

    constexpr int n_writers = nt*HC_MIX_STREAMS;
    const bool    writer    = blockIdx.x < n_writers;

    if (!hold || !writer || warp != 0) {
#pragma unroll
        for (int k = 0; k < n_first; ++k) {
            load_down(k);
        }
    }

    // stage 1: a block per stream and token, as hc_post_norm_q8
    if (writer) {
        const int row = blockIdx.x;
        const int ih  = row % HC_MIX_STREAMS;
        const int it  = row / HC_MIX_STREAMS;

        const float4 m = ((const float4 *) (a.gamma    + ih *HC_MIX_EMBD))[tid];
        const float4 r = ((const float4 *) (a.residual + row*HC_MIX_EMBD))[tid];
        const float4 x = ((const float4 *) (a.x        + it *HC_MIX_EMBD))[tid];
        const float  p = a.inject_scale * (1.0f / (1.0f + expf(-a.inject[ih + it*a.stride_inject])));

        float4 v = make_float4(x.x*p + r.x, x.y*p + r.y, x.z*p + r.z, x.w*p + r.w);
        ((float4 *) (a.post + row*HC_MIX_EMBD))[tid] = v;

        const float sum   = block_reduce<block_reduce_method::SUM, HC_MIX_THREADS>(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w, s_sum);
        const float scale = rsqrtf(sum / a.n_embd + a.eps);

        v.x = scale*v.x*m.x;
        v.y = scale*v.y*m.y;
        v.z = scale*v.z*m.z;
        v.w = scale*v.w*m.w;
        ((float4 *) (a.norm + row*HC_MIX_EMBD))[tid] = v;

        // the values and scales of quantize_q8_1, in two arrays
        const float amax = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const float d    = amax / 127.0f;
        char4 q;
        q.x = amax == 0.0f ? 0 : roundf(v.x / d);
        q.y = amax == 0.0f ? 0 : roundf(v.y / d);
        q.z = amax == 0.0f ? 0 : roundf(v.z / d);
        q.w = amax == 0.0f ? 0 : roundf(v.w / d);
        ((char4 *) (a.norm_q8 + row*HC_MIX_EMBD))[tid] = q;
        if (tid % 8 == 0) {
            ((float *) (a.norm_q8 + nt*HC_MIX_WIDE))[row*(HC_MIX_EMBD/QK8_1) + tid/8] = __half2float(__float2half(d));
        }
    }

    if (!hold || !writer || warp != 0) {
#pragma unroll
        for (int k = n_first; k < nk; ++k) {
            load_down(k);
        }
    }

    if (writer) {
        __syncthreads();
        if (tid == 0) {
            hc_mix_arrive(a.arrived, blockIdx.x, n_writers);
        }
        if (hold && warp == 0) {
#pragma unroll
            for (int k = 0; k < nk; ++k) {
                load_down(k);
            }
        }
    }
    if (tid == 0) {
        hc_mix_wait(a.arrived, 1);
    }
    __syncthreads();

    // stage 2: lo = down*norm
    int   u [nt][8];
    float du[nt];
#pragma unroll
    for (int j = 0; j < nt; ++j) {
        const int4 * q = (const int4 *) (a.norm_q8 + j*HC_MIX_WIDE) + 2*ibd;
        const int4 lo = q[0];
        const int4 hi = q[1];
        u[j][0] = lo.x; u[j][1] = lo.y; u[j][2] = lo.z; u[j][3] = lo.w;
        u[j][4] = hi.x; u[j][5] = hi.y; u[j][6] = hi.z; u[j][7] = hi.w;
        du[j] = ((const float *) (a.norm_q8 + nt*HC_MIX_WIDE))[j*(HC_MIX_WIDE/QK8_1) + ibd];
    }

    // for stage 3: the values that the result is a sum of
    float xn[HC_MIX_STREAMS] = {};
    if (has_up && tid < 64*nt) {
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            xn[ih] = a.norm[((tid/64)*HC_MIX_STREAMS + ih)*HC_MIX_EMBD + 64*blockIdx.x + tid%64];
        }
    }

    float v[nk*nt2];
#pragma unroll
    for (int k = 0; k < nk; ++k) {
        int q[8];
        const float s = wd[k].values(ibd, q);
#pragma unroll
        for (int j = 0; j < nt2; ++j) {
            float sum = 0.0f;
            if (j < nt) {
                int si = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    si = ggml_cuda_dp4a(q[i], u[j][i], si);
                }
                sum += mmvq_few_i2f(si)*(s*du[j]);
            }
            v[k*nt2 + j] = sum;
        }
        if (early && (!hold || warp != 0)) {
            load_up(k);
        }
    }
    {
        constexpr int nv = nk*nt2;
        const int     set = tid / 256;
        float s = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
        for (int b = nv; b < WARP_SIZE; b *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, b);
        }
        if (lane < nv) {
            s_part[set][warp % 8][lane] = s;
        }
        __syncthreads();
        const int i = tid % 256;
        if (i < nv && i % nt2 < nt && row_down(i / nt2) < HC_MIX_DOWN) {
            float t = s_part[set][0][i];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                t += s_part[set][w][i];
            }
            a.lo[(i % nt2)*HC_MIX_DOWN + row_down(i / nt2)] = a.lo_scale * t + a.lo_bias;
        }
    }

    __syncthreads();
    if (tid == 0) {
        hc_mix_arrive(a.arrived, blockIdx.x, nblk);
    }
    if (early && hold && warp == 0) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            load_up(k);
        }
    }
    if (!has_up) {
        return;
    }
    if (tid == 0) {
        hc_mix_wait(a.arrived, 0);
    }
    __syncthreads();

    if constexpr (!early) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            load_up(k);
        }
    }

    // each block makes all the q8_1 rows of silu(lo)
    for (int i = tid; i < HC_MIX_LO*nt; i += HC_MIX_THREADS) {
        const int   j    = i / HC_MIX_LO;
        const int   i0   = i % HC_MIX_LO;
        const float s    = ggml_cuda_op_silu_single(a.lo[j*HC_MIX_DOWN + i0]);
        const float amax = warp_reduce_max<QK8_1>(fabsf(s));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(s / d);
        s_q[j][i0] = q;
        if (lane == 0) {
            s_d[j][i0/QK8_1] = __half2float(__float2half(d));
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < nt; ++j) {
        const int4 * q = (const int4 *) s_q[j] + 2*ibu;
        const int4 lo = q[0];
        const int4 hi = q[1];
        u[j][0] = lo.x; u[j][1] = lo.y; u[j][2] = lo.z; u[j][3] = lo.w;
        u[j][4] = hi.x; u[j][5] = hi.y; u[j][6] = hi.z; u[j][7] = hi.w;
        du[j] = s_d[j][ibu];
    }

    // stage 3: gate = up*silu(lo), sum j*streams + ih is for token j and stream ih
#pragma unroll
    for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
        int q[8];
        const float s = wu[ih].values(ibu, q);
#pragma unroll
        for (int j = 0; j < nt2; ++j) {
            float sum = 0.0f;
            if (j < nt) {
                int si = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    si = ggml_cuda_dp4a(q[i], u[j][i], si);
                }
                sum += mmvq_few_i2f(si)*(s*du[j]);
            }
            v[j*HC_MIX_STREAMS + ih] = sum;
        }
    }
    hc_mix_reduce8<HC_MIX_STREAMS*nt2>(v, lane);
#pragma unroll
    for (int i = 0; i < (nt2 == 4 ? 2 : 1); ++i) {
        const int k = nt2 == 1 ? ibu % 4 : ibu + 8*i;
        s_gate[k][gu] = v[i];
    }
    __syncthreads();

    if (tid < 64*nt) {
        const int j  = tid / 64;
        const int i0 = 64*blockIdx.x + tid % 64;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            const float w = 1.0f / (1.0f + expf(-s_gate[j*HC_MIX_STREAMS + ih][tid % 64]));
            sum += xn[ih] * w;
        }
        const float r = a.mix_scale * sum;
        const int   i = j*HC_MIX_EMBD + i0;
        a.mixed[i] = r;

        const float  amax = warp_reduce_max<QK8_1>(fabsf(r));
        const float  d    = amax / 127.0f;
        const int8_t q    = amax == 0.0f ? 0 : roundf(r / d);
        const int    qsum = warp_reduce_sum<QK8_1, true>((int) q);
        if (a.mixed_q8 != nullptr) {
            block_q8_1 & b = a.mixed_q8[i / QK8_1];
            b.qs[i % QK8_1] = q;
            if (i % QK8_1 == 0) {
                b.ds = make_half2(d, d * qsum);
            }
        }
    }
}

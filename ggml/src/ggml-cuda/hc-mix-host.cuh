#pragma once

// hc-mix.cuh for a step whose x is not ready yet: x = (part + host) + side, and the CPU still writes the rows of host.
// The kernel starts before that. It gets the weights of the first matrix into the registers and those of the second one into the L2, then it waits
// for the flag of the CPU, reads the rows and has only the exchanges between the blocks left to do.
// A block per token makes the rows of all streams, so the blocks of a token need no barrier of their own.
// The operations and their order are the same as in hc_mix_q8 behind the two additions, so the results have the same bits.

#include "hc-mix.cuh"

#ifndef HC_MIX_STAMP
#define HC_MIX_STAMP(i)
#endif

struct hc_mix_host_args {
    const float    * part; // [embd, nt]
    const float    * host; // [embd, nt] in pinned memory
    const float    * side; // [embd, nt]
    const uint32_t * flag; // in pinned memory, not 0 when the rows are complete. May be null, then they are
    uint32_t       * late; // in pinned memory, set to 1 if the flag does not come
};

static __device__ __forceinline__ void hc_mix_wait_host(const uint32_t * flag, uint32_t * late) {
    const long long t0 = clock64();
    while (true) {
        uint32_t v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
        if (v != 0) {
            return;
        }
        // the display driver stops kernels that run for some seconds. After a late part the step is lost, so the next ones do not wait long
        const long long t = clock64() - t0;
        if (t > 2000000000ll || (t > 2000000ll && *(const volatile uint32_t *) late != 0)) {
            *(volatile uint32_t *) late = 1;
            return;
        }
    }
}

static __device__ __forceinline__ float4 hc_mix_ldf4(const float * p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ float hc_mix_ldf(const float * p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// from_host: x is made here as above, else a.x is ready
// touch:     how the rows of up get into the L2 before their use, 0: not at all, 1: prefetch, 2: loads
// hold:      see hc_mix_q8
template <int nt, bool from_host, int touch, bool hold>
__launch_bounds__(HC_MIX_THREADS, 1)
static __global__ void hc_mix_host_q8(const hc_mix_args a, const hc_mix_host_args h) {
    constexpr int nh  = nt > HC_MIX_HALF ? 2 : 1;
    constexpr int n0  = nh == 2 ? HC_MIX_HALF : nt;
    constexpr int nt2 = mmvq_few_pow2(n0);
    constexpr int nk  = 4;
    constexpr int nc  = 64; // columns of the result per block
    static_assert(nt <= HC_MIX_TOKENS);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int nblk = gridDim.x;

    __shared__ float s_sum  [HC_MIX_STREAMS][HC_MIX_THREADS/WARP_SIZE];
    __shared__ float s_scale[HC_MIX_STREAMS];
    __shared__ float s_part [nh][2][8][16];
    __shared__ __align__(16) char s_q[nh*HC_MIX_HALF][HC_MIX_LO];
    __shared__ float s_d    [nh*HC_MIX_HALF][HC_MIX_LO/QK8_1];
    __shared__ float s_gate [nh*16][nc];
    __shared__ float s_p    [nt][HC_MIX_STREAMS];
    __shared__ float s_res  [nt][HC_MIX_STREAMS][nc];
    __shared__ float s_gamma[HC_MIX_STREAMS][nc];

    // the last blocks make the rows, they have fewer rows of down
    const int  it     = (int) blockIdx.x - (nblk - nt);
    const bool writer = it >= 0;

    // the rows of x and the scales of the streams go from the first to the last stage in the memory of norm
    float * x_rows = a.norm;
    float * scales = a.norm + nt*HC_MIX_EMBD;

    const int  gd  = 2*blockIdx.x + tid/256;
    const int  ibd = tid % 256;
    const auto row_down = [&](const int k) { return gd + k*2*nblk; };
    hc_mix_block wd[nk];
    const auto load_down = [&]() {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            if (row_down(k) < HC_MIX_DOWN) {
                wd[k].load(a.down + (size_t) row_down(k)*(HC_MIX_WIDE/QK8_0*sizeof(block_q8_0)), ibd);
            } else {
                wd[k] = {};
            }
        }
    };

    const bool has_up = blockIdx.x < HC_MIX_EMBD/nc;
    const int  gu     = tid / 8;
    const int  ibu    = tid % 8;
    hc_mix_block wu[nk];
    const auto row_up = [&](const int ih) { return a.up + (size_t) (ih*HC_MIX_EMBD + nc*blockIdx.x + gu)*(HC_MIX_LO/QK8_0*sizeof(block_q8_0)); };
    const auto load_up = [&](const int ih) {
        if (has_up) {
            wu[ih].load(row_up(ih), ibu);
        }
    };
    const auto touch_up = [&]() {
        if (touch != 0 && has_up) {
#pragma unroll
            for (int ih = 0; ih < nk; ++ih) {
                const char * p = row_up(ih) + ibu*sizeof(block_q8_0) - (ibu & 1 ? 2 : 0);
                if constexpr (touch == 1) {
                    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
                } else {
                    uint32_t v;
                    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
                }
            }
        }
    };

    HC_MIX_STAMP(0);
    // stage 1: the rows of a token
    if (writer) {
        float4 part, side;
        if constexpr (from_host) {
            part = hc_mix_ldf4(h.part + it*HC_MIX_EMBD + 4*tid);
            side = hc_mix_ldf4(h.side + it*HC_MIX_EMBD + 4*tid);
        }
        float4 r[HC_MIX_STREAMS];
        float4 m[HC_MIX_STREAMS];
        float  p[HC_MIX_STREAMS];
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            r[ih] = hc_mix_ldf4(a.residual + (it*HC_MIX_STREAMS + ih)*HC_MIX_EMBD + 4*tid);
            m[ih] = hc_mix_ldf4(a.gamma    + ih*HC_MIX_EMBD + 4*tid);
            p[ih] = hc_mix_ldf (a.inject   + ih + it*a.stride_inject);
        }
        if (!hold || warp != 0) {
            load_down();
        }
        touch_up();
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            p[ih] = a.inject_scale * (1.0f / (1.0f + expf(-p[ih])));
        }

        float4 x;
        if constexpr (from_host) {
            if (tid == 0 && h.flag != nullptr) {
                hc_mix_wait_host(h.flag, h.late);
            }
            __syncthreads();
            HC_MIX_STAMP(1);
            x = hc_mix_ldf4(h.host + it*HC_MIX_EMBD + 4*tid);
            x.x = (part.x + x.x) + side.x;
            x.y = (part.y + x.y) + side.y;
            x.z = (part.z + x.z) + side.z;
            x.w = (part.w + x.w) + side.w;
        } else {
            x = hc_mix_ldf4(a.x + it*HC_MIX_EMBD + 4*tid);
        }

        float s[HC_MIX_STREAMS];
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            float4 & v = r[ih];
            v = make_float4(x.x*p[ih] + v.x, x.y*p[ih] + v.y, x.z*p[ih] + v.z, x.w*p[ih] + v.w);
            s[ih] = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        // the sums of block_reduce for 4 values at a time, with its tree: 6 shuffles in place of 20
        const bool  h16 = lane & 16;
        const bool  h8  = lane & 8;
        const float s0  = (h16 ? s[2] : s[0]) + __shfl_xor_sync(0xffffffff, h16 ? s[0] : s[2], 16);
        const float s1  = (h16 ? s[3] : s[1]) + __shfl_xor_sync(0xffffffff, h16 ? s[1] : s[3], 16);
        float       sum = (h8 ? s1 : s0) + __shfl_xor_sync(0xffffffff, h8 ? s0 : s1, 8);
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
        }
        if (lane % 8 == 0) {
            s_sum[lane / 8][warp] = sum;
        }
        __syncthreads();
        HC_MIX_STAMP(2);
        if (warp < HC_MIX_STREAMS) {
            sum = warp_reduce_sum(lane < HC_MIX_THREADS/WARP_SIZE ? s_sum[warp][lane] : 0.0f);
            if (lane == 0) {
                const float scale = rsqrtf(sum / a.n_embd + a.eps);
                s_scale[warp] = scale;
                scales[it*HC_MIX_STREAMS + warp] = scale;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            const int   row   = it*HC_MIX_STREAMS + ih;
            const float scale = s_scale[ih];
            float4 v = r[ih];
            v.x = scale*v.x*m[ih].x;
            v.y = scale*v.y*m[ih].y;
            v.z = scale*v.z*m[ih].z;
            v.w = scale*v.w*m[ih].w;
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
        __syncthreads();
        HC_MIX_STAMP(3);
        if (tid == 0) {
            hc_mix_arrive(a.arrived, it, nt);
        }
        // not needed before the last stage
        ((float4 *) (x_rows + it*HC_MIX_EMBD))[tid] = x;
        if (hold && warp == 0) {
            load_down();
        }
    } else {
        load_down();
        touch_up();
    }

    // what the last stage needs for its columns
    if (has_up) {
        const int j = tid / nc;
        const int c = tid % nc;
        if (j < nt) {
            float r[HC_MIX_STREAMS];
#pragma unroll
            for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
                r[ih] = hc_mix_ldf(a.residual + (j*HC_MIX_STREAMS + ih)*HC_MIX_EMBD + nc*blockIdx.x + c);
            }
#pragma unroll
            for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
                s_res[j][ih][c] = r[ih];
            }
        }
        if (tid < HC_MIX_STREAMS*nc) {
            s_gamma[j][c] = a.gamma[j*HC_MIX_EMBD + nc*blockIdx.x + c];
        }
        if (tid < HC_MIX_STREAMS*nt) {
            const int jp = tid / HC_MIX_STREAMS;
            const int ih = tid % HC_MIX_STREAMS;
            s_p[jp][ih] = a.inject_scale * (1.0f / (1.0f + expf(-a.inject[ih + jp*a.stride_inject])));
        }
    }

    if (tid == 0) {
        hc_mix_wait(a.arrived, 1);
    }
    __syncthreads();
    HC_MIX_STAMP(4);

    // stage 2: lo = down*norm
    int   u [n0][8];
    float du[n0];
    const auto load_norm = [&](const int i, const int j) {
        const int4 * q = (const int4 *) (a.norm_q8 + j*HC_MIX_WIDE) + 2*ibd;
        const int4 lo = nh == 1 ? q[0] : hc_mix_ld4(q);
        const int4 hi = nh == 1 ? q[1] : hc_mix_ld4(q + 1);
        u[i][0] = lo.x; u[i][1] = lo.y; u[i][2] = lo.z; u[i][3] = lo.w;
        u[i][4] = hi.x; u[i][5] = hi.y; u[i][6] = hi.z; u[i][7] = hi.w;
        const float * d = (const float *) (a.norm_q8 + nt*HC_MIX_WIDE) + j*(HC_MIX_WIDE/QK8_1) + ibd;
        du[i] = nh == 1 ? *d : hc_mix_ldf(d);
    };
#pragma unroll
    for (int j = 0; j < n0; ++j) {
        load_norm(j, j);
    }

    float v[nk*nt2];
    const auto sum_down = [&](const int hh) {
        constexpr int nv = nk*nt2;
        float s = mmvq_few_reduce<nv>(v, lane);
#pragma unroll
        for (int b = nv; b < WARP_SIZE; b *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, b);
        }
        if (lane < nv) {
            s_part[hh][tid/256][warp % 8][lane] = s;
        }
    };
    if constexpr (nh == 1) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            int q[8];
            const float s = wd[k].values(ibd, q);
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                v[k*nt2 + j] = j < nt ? hc_mix_dot(q, u[j], s*du[j]) : 0.0f;
            }
            if (!hold || warp != 0) {
                load_up(k);
            }
        }
        sum_down(0);
    } else {
        int   q[nk][8];
        float s[nk];
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            s[k] = wd[k].values(ibd, q[k]);
        }
        // the values of a token make room for one of the second half
#pragma unroll
        for (int j = 0; j < nt2; ++j) {
#pragma unroll
            for (int k = 0; k < nk; ++k) {
                v[k*nt2 + j] = hc_mix_dot(q[k], u[j], s[k]*du[j]);
            }
            if (HC_MIX_HALF + j < nt) {
                load_norm(j, HC_MIX_HALF + j);
            }
        }
        sum_down(0);
#pragma unroll
        for (int k = 0; k < nk; ++k) {
#pragma unroll
            for (int j = 0; j < nt2; ++j) {
                v[k*nt2 + j] = HC_MIX_HALF + j < nt ? hc_mix_dot(q[k], u[j], s[k]*du[j]) : 0.0f;
            }
            if (!hold || warp != 0) {
                load_up(k);
            }
        }
        sum_down(1);
    }
    __syncthreads();
    HC_MIX_STAMP(5);
    {
        constexpr int nv = nk*nt2;
        const int hh = tid % 256 / nv;
        const int i  = tid % nv;
        const int j  = hh*HC_MIX_HALF + i % nt2;
        if (hh < nh && j < nt && row_down(i / nt2) < HC_MIX_DOWN) {
            float t = s_part[hh][tid/256][0][i];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                t += s_part[hh][tid/256][w][i];
            }
            a.lo[j*HC_MIX_DOWN + row_down(i / nt2)] = a.lo_scale * t + a.lo_bias;
        }
    }

    __syncthreads();
    if (tid == 0) {
        hc_mix_arrive(a.arrived, blockIdx.x, nblk);
    }
    if (!has_up) {
        if (a.next_at == 1) {
            ggml_cuda_ask_next(a.next, HC_MIX_THREADS*blockIdx.x + tid, HC_MIX_THREADS*nblk);
        }
        return;
    }
    if (hold && warp == 0) {
#pragma unroll
        for (int k = 0; k < nk; ++k) {
            load_up(k);
        }
    }
    if (tid == 0) {
        hc_mix_wait(a.arrived, 0);
    }
    __syncthreads();
    HC_MIX_STAMP(6);

    // the values that the result is a sum of
    float xn[HC_MIX_STREAMS] = {};
    float xs[HC_MIX_STREAMS] = {};
    float xc = 0.0f;
    if (tid < nc*nt) {
        const int j = tid / nc;
        xc = hc_mix_ldf(x_rows + j*HC_MIX_EMBD + nc*blockIdx.x + tid % nc);
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            xs[ih] = hc_mix_ldf(scales + j*HC_MIX_STREAMS + ih);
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
    HC_MIX_STAMP(7);

    if (a.next_at == 1) {
        ggml_cuda_ask_next(a.next, HC_MIX_THREADS*blockIdx.x + tid, HC_MIX_THREADS*nblk);
    }

    // stage 3: gate = up*silu(lo), sum j*streams + ih is for token j and stream ih
    int   qu[HC_MIX_STREAMS][8];
    float su[HC_MIX_STREAMS];
#pragma unroll
    for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
        su[ih] = wu[ih].values(ibu, qu[ih]);
    }
#pragma unroll
    for (int hh = 0; hh < nh; ++hh) {
#pragma unroll
        for (int j = 0; j < nt2; ++j) {
            if (hh*HC_MIX_HALF + j < nt) {
                const int4 * q = (const int4 *) s_q[hh*HC_MIX_HALF + j] + 2*ibu;
                const int4 lo = q[0];
                const int4 hi = q[1];
                const int uj[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
                const float d = s_d[hh*HC_MIX_HALF + j][ibu];
#pragma unroll
                for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
                    v[j*HC_MIX_STREAMS + ih] = hc_mix_dot(qu[ih], uj, su[ih]*d);
                }
            } else {
#pragma unroll
                for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
                    v[j*HC_MIX_STREAMS + ih] = 0.0f;
                }
            }
        }
        hc_mix_reduce8<HC_MIX_STREAMS*nt2>(v, lane);
#pragma unroll
        for (int i = 0; i < (nt2 == 4 ? 2 : 1); ++i) {
            const int k = nt2 == 1 ? ibu % 4 : ibu + 8*i;
            s_gate[16*hh + k][gu] = v[i];
        }
    }
    __syncthreads();
    HC_MIX_STAMP(8);

    if (tid < nc*nt) {
        const int j  = tid / nc;
        const int c  = tid % nc;
        const int i0 = nc*blockIdx.x + c;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC_MIX_STREAMS; ++ih) {
            const float post = xc*s_p[j][ih] + s_res[j][ih][c];
            a.post[(j*HC_MIX_STREAMS + ih)*HC_MIX_EMBD + i0] = post;
            xn[ih] = xs[ih]*post*s_gamma[ih][c];
            const float w = 1.0f / (1.0f + expf(-s_gate[j*HC_MIX_STREAMS + ih][c]));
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

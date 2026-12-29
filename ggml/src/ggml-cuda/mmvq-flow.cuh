#pragma once

#include "mmvq-lane.cuh"

#include <algorithm>

// Matrices with rows of 3072 values, up to 3 columns of src1, for Turing. A block of the grid takes 16 rows at a time, a pass: its threads load the bytes as one stream,
// a warp gets 512 bytes in a row, so the load unit handles whole lines of the cache. The stream goes to shared memory, and a lane reads the block with its values there.
// The next pass is on its way meanwhile. One launch can have several matrices with the same src1, each block of the grid has a list of parts of them.

static constexpr int FLOW_COLS     = 3072;
static constexpr int FLOW_THREADS  = 384;
static constexpr int FLOW_ROWS     = 16;  // of a pass
static constexpr int FLOW_VALUES   = 128; // of a lane
static constexpr int FLOW_LANES    = 8;   // lanes of a warp that share a row
static constexpr int FLOW_CHUNKS   = 3;   // warps that share a row
static constexpr int FLOW_ALIGN    = 128; // of a matrix, then each pass starts with a line of the cache
static constexpr int FLOW_MEM      = 32*1024 - 64; // the L1 cache is smaller with more shared memory
static constexpr int FLOW_SUMS     = 3*FLOW_ROWS*FLOW_CHUNKS; // floats at the end of the shared memory
static constexpr int FLOW_MATRICES = 8;
static constexpr int FLOW_BLOCKS   = 72;  // at most, one for each SM

struct flow_matrix {
    const char * x;
    float      * dst;
    uint32_t     stride_col_dst;
    int          type;
};

// n passes of a matrix
struct flow_part {
    uint16_t matrix;
    uint16_t first;
    uint16_t n;
};

struct flow_work {
    const block_q8_1 * y;
    uint32_t    stride_col_y;
    uint8_t     first[FLOW_BLOCKS + 1]; // part of a block of the grid
    flow_part   part[FLOW_BLOCKS + FLOW_MATRICES];
    flow_matrix matrix[FLOW_MATRICES];
};

// n words at a multiple of 2 in the shared memory
template <int n>
static __device__ __forceinline__ void flow_words(const char * p, uint32_t * v) {
    const int        half = (int) ((uintptr_t) p & 2);
    const uint32_t * w    = (const uint32_t *) (p - half);
    uint32_t a = w[0];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const uint32_t b = w[i + 1];
        v[i] = __funnelshift_rc(a, b, 8*half);
        a = b;
    }
}

// bits 0 to 3 of a byte go to bit 3 of the bytes 3, 2, 1, 0, bits 4 to 7 go to bit 7 of them
static __device__ __forceinline__ uint32_t flow_spread(const uint32_t a) {
    return a*0x08040201u;
}

// fields: what a lane needs of its half h of a block, d: scale of the block
// unit: 32 values as signed bytes, i counts them in the half. table, order, split and s are the ones of lane_type
// small: the sum of 32 products times s is less than 2^22
template <ggml_type type> struct flow_type;

template <> struct flow_type<GGML_TYPE_IQ3_S> {
    static constexpr int  bs = sizeof(block_iq3_s), nt = 512;
    static constexpr bool split = false, small = true;

    struct fields {
        uint32_t q[8], sg[4], qh[2], sc;
        float d;
    };

    // the 4 values of an entry are in the order 3, 2, 1, 0
    static __device__ __forceinline__ uint32_t table(const int i) { return lane_prmt(iq3s_grid[i], 0, 0x0123); }

    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[i] = lane_prmt(u[i], 0, 0x0123);
        }
    }

    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        flow_words<8>(b + offsetof(block_iq3_s, qs)    + 32*h, f.q);
        flow_words<4>(b + offsetof(block_iq3_s, signs) + 16*h, f.sg);
        f.qh[0] = *(const uint16_t *) (b + offsetof(block_iq3_s, qh)     + 4*h);
        f.qh[1] = *(const uint16_t *) (b + offsetof(block_iq3_s, qh)     + 4*h + 2);
        f.sc    = *(const uint16_t *) (b + offsetof(block_iq3_s, scales) + 2*h);
        f.d     = wide_half(b);
    }

    static __device__ __forceinline__ void unit(const fields & f, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t t = flow_spread(i%2 ? f.qh[i/2] >> 8 : f.qh[i/2] & 0xFF);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q  = f.q[2*i + k];
            const uint32_t hb = (t >> (4*k + 3)) & 0x01010101u;
            const uint32_t e[2] = { lane_prmt(q, hb, 0x6170), lane_prmt(q, hb, 0x4352) };
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t m = flow_spread(lane_prmt(f.sg[i], 0, 0x4440 + 2*k + j));
                // the values of the grid are odd: -g == ~g | 1
                v[4*k + 2*j + 0] = (table[e[j] & 0xFFFF] ^ lane_prmt(m << 4, 0, 0xBA98)) | 0x01010101u;
                v[4*k + 2*j + 1] = (table[e[j] >> 16]    ^ lane_prmt(m,      0, 0xBA98)) | 0x01010101u;
            }
        }
        s[0] = s[1] = 2*((f.sc >> 4*i) & 15) + 1;
    }
};

// with the decoder of lane_type: w has the words of the half where it expects the ones of the first half
template <ggml_type type>
struct flow_type_lane {
    typedef lane_type<type> T;
    static constexpr int  bs = T::bs, nt = T::nt;
    static constexpr bool split = T::split, small = false;

    struct fields {
        uint32_t w[T::nw];
        float d;
    };

    static __device__ __forceinline__ uint32_t table(const int i) { return T::table(i); }

    static __device__ __forceinline__ void order(uint32_t (&u)[8]) { T::order(u); }

    static __device__ __forceinline__ void unit(const fields & f, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        T::template unit<FLOW_VALUES>(f.w, 0, i, table, v, s);
    }
};

template <> struct flow_type<GGML_TYPE_IQ3_XXS> : flow_type_lane<GGML_TYPE_IQ3_XXS> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        flow_words<8>(b + offsetof(block_iq3_xxs, qs)      + 32*h, f.w);
        flow_words<4>(b + offsetof(block_iq3_xxs, qs) + 64 + 16*h, f.w + 16);
        f.d = 0.25f*wide_half(b);
    }
};

template <> struct flow_type<GGML_TYPE_IQ2_S> : flow_type_lane<GGML_TYPE_IQ2_S> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        flow_words<4>(b + offsetof(block_iq2_s, qs)      + 16*h, f.w);
        flow_words<4>(b + offsetof(block_iq2_s, qs) + 32 + 16*h, f.w + 8);
        flow_words<1>(b + offsetof(block_iq2_s, qh)      + 4*h,  f.w + 16);
        flow_words<1>(b + offsetof(block_iq2_s, scales)  + 4*h,  f.w + 18);
        f.d = 0.125f*wide_half(b);
    }
};

template <> struct flow_type<GGML_TYPE_IQ2_XS> : flow_type_lane<GGML_TYPE_IQ2_XS> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        flow_words<8>(b + offsetof(block_iq2_xs, qs)     + 32*h, f.w);
        flow_words<1>(b + offsetof(block_iq2_xs, scales) + 4*h,  f.w + 16);
        f.d = 0.125f*wide_half(b);
    }
};

template <> struct flow_type<GGML_TYPE_IQ2_XXS> : flow_type_lane<GGML_TYPE_IQ2_XXS> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        flow_words<8>(b + offsetof(block_iq2_xxs, qs) + 32*h, f.w);
        f.d = 0.125f*wide_half(b);
    }
};

template <> struct flow_type<GGML_TYPE_IQ1_M> : flow_type_lane<GGML_TYPE_IQ1_M> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        const uint32_t * p = (const uint32_t *) b;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f.w[i] = p[4*h + i];
        }
        f.w[8]  = p[8 + 2*h];
        f.w[9]  = p[9 + 2*h];
        f.w[12] = p[12];
        f.w[13] = p[13];
        f.d = T::d(f.w, 0);
        f.w[12] = h ? f.w[13] : f.w[12];
    }
};

template <> struct flow_type<GGML_TYPE_IQ4_XS> : flow_type_lane<GGML_TYPE_IQ4_XS> {
    static __device__ __forceinline__ void load(const char * b, const int h, fields & f) {
        const uint2 * p = (const uint2 *) b;
        const uint2 head = p[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint2 q = p[1 + 8*h + i];
            f.w[2 + 2*i] = q.x;
            f.w[3 + 2*i] = q.y;
        }
        // the scales of the half come first
        f.w[0] = h ? (head.x & 0xFFFF) | ((head.x >> 8) & 0x00FF0000) : head.x;
        f.w[1] = h ? head.y >> 16 : head.y;
        f.d = T::d(f.w, head.x);
    }
};

template <ggml_type type> struct flow_size {
    static constexpr int row   = FLOW_COLS/256*flow_type<type>::bs;
    static constexpr int bytes = FLOW_ROWS*row; // of a pass
    static constexpr int units = bytes/16;
    static constexpr int nq    = (units + FLOW_THREADS - 1)/FLOW_THREADS; // units of a thread
    static constexpr int src1  = 3*FLOW_COLS/FLOW_VALUES*(FLOW_VALUES + 16 + FLOW_VALUES/8); // src1 is in the place of the first pass before it goes to registers
    static constexpr int table = std::max(bytes, src1);
    static_assert(bytes % FLOW_ALIGN == 0);
    static_assert(table + 4*flow_type<type>::nt + 4*FLOW_SUMS <= FLOW_MEM);
};

template <ggml_type type, int ncols>
static __device__ __forceinline__ void flow_run(
        char * mem, const char * x, float * dst, const uint32_t stride_col_dst, const int npass, const block_q8_1 * y, const uint32_t stride_col_y) {
    typedef flow_type<type> T;
    typedef flow_size<type> S;
    constexpr int nv = FLOW_VALUES;
    constexpr int nu = nv/32;
    constexpr int np = lane_pow2(ncols);
    constexpr int nq = S::nq;
    constexpr int sx = nv/4 + 4; // words from one part of src1 to the next, 4 more than it has: 8 lanes beside each other then read from all banks
    constexpr int nparts = FLOW_COLS/nv;

    const int lane  = threadIdx.x;
    const int id    = WARP_SIZE*threadIdx.y + lane;
    const int chunk = threadIdx.y%FLOW_CHUNKS;
    const int l     = lane%FLOW_LANES;
    const int p     = chunk*FLOW_LANES + l;                                             // part of the row
    const int h     = p%(256/nv);                                                       // part of the block
    const int pos   = threadIdx.y/FLOW_CHUNKS*(WARP_SIZE/FLOW_LANES) + lane/FLOW_LANES; // row of the pass
    const int col   = l%np;

    uint4    * stage = (uint4 *) mem;
    uint32_t * table = (uint32_t *) (mem + S::table);
    float    * sums  = (float *) (mem + FLOW_MEM) - FLOW_SUMS;

    uint4 q[nq];
    const auto load = [&](const int pass) {
        const uint4 * u = (const uint4 *) (x + (size_t) pass*S::bytes);
#pragma unroll
        for (int m = 0; m < nq; ++m) {
            const int i = m*FLOW_THREADS + id;
            if (m < nq - 1 || i < S::units) {
                q[m] = u[i];
            }
        }
    };
    load(0);

    uint32_t u [ncols][nv/4];
    float    du[ncols][nu];
    {
        uint32_t * xs = (uint32_t *) mem;
        float    * xd = (float *) (mem + 4*ncols*nparts*sx);
        const int nblocks = nparts*nu;
        for (int i = id; i < nblocks*ncols; i += FLOW_THREADS) {
            const int j = i/nblocks;
            const int t = i - j*nblocks;
            const block_q8_1 * yb = y + j*stride_col_y + t;
            uint32_t w[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                w[m] = ((const uint32_t *) yb->qs)[m];
            }
            T::order(w);
            uint4 * o = (uint4 *) (xs + (j*nparts + t/nu)*sx + t%nu*8);
            o[0] = make_uint4(w[0], w[1], w[2], w[3]);
            o[1] = make_uint4(w[4], w[5], w[6], w[7]);
            xd[(j*nparts + t/nu)*nu + t%nu] = wide_half(&yb->ds);
        }
        if constexpr (T::nt > 0) {
            for (int i = id; i < T::nt; i += FLOW_THREADS) {
                table[i] = T::table(i);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < nv/16; ++i) {
                const uint4 t = *(const uint4 *) (xs + (j*nparts + p)*sx + 4*i);
                u[j][4*i + 0] = t.x;
                u[j][4*i + 1] = t.y;
                u[j][4*i + 2] = t.z;
                u[j][4*i + 3] = t.w;
            }
            const float4 t = *(const float4 *) (xd + (j*nparts + p)*nu);
            du[j][0] = t.x;
            du[j][1] = t.y;
            du[j][2] = t.z;
            du[j][3] = t.w;
        }
        __syncthreads();
    }

    for (int pass = 0; pass < npass; ++pass) {
#pragma unroll
        for (int m = 0; m < nq; ++m) {
            const int i = m*FLOW_THREADS + id;
            if (m < nq - 1 || i < S::units) {
                stage[i] = q[m];
            }
        }
        if (pass + 1 < npass) {
            load(pass + 1);
        }
        __syncthreads();

        float sum[np];
        {
            typename T::fields f;
            T::load(mem + pos*S::row + p/(256/nv)*T::bs, h, f);
#pragma unroll
            for (int j = 0; j < np; ++j) {
                sum[j] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < nu; ++i) {
                uint32_t v[8];
                int      s[2];
                T::unit(f, i, table, v, s);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    int a = 0;
                    int c = 0;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        a = ggml_cuda_dp4a((int) v[m], (int) u[j][8*i + m], a);
                    }
#pragma unroll
                    for (int m = 4; m < 8; ++m) {
                        if constexpr (T::split) {
                            c = ggml_cuda_dp4a((int) v[m], (int) u[j][8*i + m], c);
                        } else {
                            a = ggml_cuda_dp4a((int) v[m], (int) u[j][8*i + m], a);
                        }
                    }
                    float t;
                    if constexpr (T::small) {
                        t = wide_i2f(a*s[0]);
                    } else {
                        t = wide_i2f(a)*wide_i2f(s[0]);
                    }
                    if constexpr (T::split) {
                        t += wide_i2f(c)*wide_i2f(s[1]);
                    }
                    sum[j] += t*du[j][i];
                }
            }
#pragma unroll
            for (int j = 0; j < np; ++j) {
                sum[j] *= f.d;
            }
        }
        float s = lane_reduce<np>(sum, lane);
#pragma unroll
        for (int bit = np; bit < FLOW_LANES; bit *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, bit);
        }
        if (l < np && col < ncols) {
            sums[(chunk*ncols + col)*FLOW_ROWS + pos] = s;
        }
        __syncthreads();
        if (id < FLOW_ROWS*ncols) {
            const int j = id/FLOW_ROWS;
            const int i = id%FLOW_ROWS;
            dst[j*stride_col_dst + pass*FLOW_ROWS + i] = sums[j*FLOW_ROWS + i] + sums[(ncols + j)*FLOW_ROWS + i] + sums[(2*ncols + j)*FLOW_ROWS + i];
        }
    }
}

template <int ncols>
__launch_bounds__(FLOW_THREADS, 1)
static __global__ void mul_mat_vec_q_flow(const flow_work work) {
    __shared__ __align__(16) char mem[FLOW_MEM];

    for (int i = work.first[blockIdx.x]; i < work.first[blockIdx.x + 1]; ++i) {
        const flow_part     part = work.part[i];
        const flow_matrix & m    = work.matrix[part.matrix];

        const auto run = [&](auto t) {
            constexpr ggml_type type = decltype(t)::value;
            flow_run<type, ncols>(mem, m.x + (size_t) part.first*flow_size<type>::bytes, m.dst + part.first*FLOW_ROWS, m.stride_col_dst, part.n, work.y, work.stride_col_y);
        };
        switch (m.type) {
            case GGML_TYPE_IQ1_M:   run(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   break;
            case GGML_TYPE_IQ2_XXS: run(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); break;
            case GGML_TYPE_IQ2_XS:  run(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  break;
            case GGML_TYPE_IQ2_S:   run(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   break;
            case GGML_TYPE_IQ3_XXS: run(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); break;
            case GGML_TYPE_IQ3_S:   run(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   break;
            case GGML_TYPE_IQ4_XS:  run(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  break;
            default: break;
        }
    }
}

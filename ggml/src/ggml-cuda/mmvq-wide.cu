#include "mmvq-wide.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

// The general kernel reads src1 again for each row and looks the grids up in global memory, where the 32 lanes hit many cache lines at once.
// Here a lane owns 32 values of a row and keeps its part of all the columns of src1 in registers while it goes down the rows, the grid is in shared memory.

// exact for |s| < 2^22
static __device__ __forceinline__ float wide_i2f(const int s) {
    return __int_as_float(s + 0x4B400000) - 12582912.0f;
}

static __device__ __forceinline__ float wide_half(const void * p) {
    return __half2float(__ushort_as_half(*(const uint16_t *) p));
}

// n ints at an address that is a multiple of 2
template <int n>
static __device__ __forceinline__ void wide_load(const char * p, uint32_t * v) {
    const bool half = (uintptr_t) p & 2;
    const uint32_t * q = (const uint32_t *) (p - (half ? 2 : 0));
    uint32_t w = q[0];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const uint32_t next = i < n - 1 || half ? q[i + 1] : 0;
        v[i] = __funnelshift_rc(w, next, half ? 16 : 0);
        w = next;
    }
}

// g: 4 bytes > 0, the low 4 bits of s are their signs
static __device__ __forceinline__ int wide_sign(const uint32_t g, const uint32_t s) {
    const uint32_t m = ((s & 15)*0x00204081u) & 0x01010101u;
    return (int) ((g ^ (m*255u)) + m);
}

// the 8th sign makes the number of negative values even
static __device__ __forceinline__ uint32_t wide_parity(const uint32_t s) {
    return (s & 127) | ((__popc(s & 127) & 1) << 7);
}

// low nibbles g in 0..2 -> 8*(g - 1) + 1, or - 1 with minus
static __device__ __forceinline__ int wide_ternary(const uint32_t g, const bool minus) {
    return (int) (((g & 0x0F0F0F0F)*8u + (minus ? 0x77777777u : 0x79797979u)) ^ 0x80808080u);
}

// load: values [32*i, 32*i + 32) of the block at b as signed bytes, s: scale of each half of them
// split: the halves have scales of their own, nt: ints of the grid
template <ggml_type type> struct wide_type;

template <> struct wide_type<GGML_TYPE_IQ2_XXS> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq2_xxs), nt = 512;
    static constexpr bool split = false;
    static __device__ const void * grid() { return iq2xxs_grid; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q[2];
        wide_load<2>(b + offsetof(block_iq2_xxs, qs) + 8*i, q);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2    g  = ((const uint2 *) grid)[(q[0] >> 8*l) & 255];
            const uint32_t sg = wide_parity(q[1] >> 7*l);
            v[2*l + 0] = wide_sign(g.x, sg);
            v[2*l + 1] = wide_sign(g.y, sg >> 4);
        }
        s[0] = s[1] = 0.125f*wide_half(b)*wide_i2f((q[1] >> 27) | 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ2_XS> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq2_xs), nt = 1024;
    static constexpr bool split = true;
    static __device__ const void * grid() { return iq2xs_grid; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q[2];
        wide_load<2>(b + offsetof(block_iq2_xs, qs) + 8*i, q);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t e  = q[l/2] >> 16*(l%2);
            const uint2    g  = ((const uint2 *) grid)[e & 511];
            const uint32_t sg = wide_parity(e >> 9);
            v[2*l + 0] = wide_sign(g.x, sg);
            v[2*l + 1] = wide_sign(g.y, sg >> 4);
        }
        const uint32_t sc = *(const uint8_t *) (b + offsetof(block_iq2_xs, scales) + i);
        const float    d  = 0.125f*wide_half(b);
        s[0] = d*wide_i2f(2*(sc & 15) + 1);
        s[1] = d*wide_i2f(2*(sc >> 4) + 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ2_S> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq2_s), nt = 2048;
    static constexpr bool split = true;
    static __device__ const void * grid() { return iq2s_grid; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q;
        uint32_t sg;
        wide_load<1>(b + offsetof(block_iq2_s, qs)          + 4*i, &q);
        wide_load<1>(b + offsetof(block_iq2_s, qs) + QK_K/8 + 4*i, &sg);
        const uint32_t qh = *(const uint8_t *) (b + offsetof(block_iq2_s, qh)     + i);
        const uint32_t sc = *(const uint8_t *) (b + offsetof(block_iq2_s, scales) + i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2 *) grid)[((q >> 8*l) & 255) | ((qh << (8 - 2*l)) & 0x300)];
            v[2*l + 0] = wide_sign(g.x, sg >> (8*l + 0));
            v[2*l + 1] = wide_sign(g.y, sg >> (8*l + 4));
        }
        const float d = 0.125f*wide_half(b);
        s[0] = d*wide_i2f(2*(sc & 15) + 1);
        s[1] = d*wide_i2f(2*(sc >> 4) + 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ3_XXS> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq3_xxs), nt = 256;
    static constexpr bool split = false;
    static __device__ const void * grid() { return iq3xxs_grid; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q[2];
        uint32_t a;
        wide_load<2>(b + offsetof(block_iq3_xxs, qs)          + 8*i, q);
        wide_load<1>(b + offsetof(block_iq3_xxs, qs) + QK_K/4 + 4*i, &a);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t e  = q[l/2] >> 16*(l%2);
            const uint32_t sg = wide_parity(a >> 7*l);
            v[2*l + 0] = wide_sign(grid[(e >> 0) & 255], sg);
            v[2*l + 1] = wide_sign(grid[(e >> 8) & 255], sg >> 4);
        }
        s[0] = s[1] = 0.25f*wide_half(b)*wide_i2f((a >> 27) | 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ3_S> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq3_s), nt = 512;
    static constexpr bool split = false;
    static __device__ const void * grid() { return iq3s_grid; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q[2];
        uint32_t sg;
        wide_load<2>(b + offsetof(block_iq3_s, qs)    + 8*i, q);
        wide_load<1>(b + offsetof(block_iq3_s, signs) + 4*i, &sg);
        const uint32_t qh = *(const uint8_t *) (b + offsetof(block_iq3_s, qh)     + i);
        const uint32_t sc = *(const uint8_t *) (b + offsetof(block_iq3_s, scales) + i/2);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            v[l] = wide_sign(grid[((q[l/4] >> 8*(l%4)) & 255) | ((qh << (8 - l)) & 0x100)], sg >> 4*l);
        }
        s[0] = s[1] = wide_half(b)*wide_i2f(2*((sc >> 4*(i%2)) & 15) + 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ1_S> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq1_s), nt = NGRID_IQ1S;
    static constexpr bool split = false;
    static __device__ const void * grid() { return iq1s_grid_gpu; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        uint32_t q;
        wide_load<1>(b + offsetof(block_iq1_s, qs) + 4*i, &q);
        const uint32_t qh = *(const uint16_t *) (b + offsetof(block_iq1_s, qh) + 2*i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = grid[((q >> 8*l) & 255) | (((qh >> 3*l) & 7) << 8)];
            v[2*l + 0] = wide_ternary(g,      qh & 0x8000);
            v[2*l + 1] = wide_ternary(g >> 4, qh & 0x8000);
        }
        s[0] = s[1] = 0.125f*wide_half(b)*wide_i2f(((qh >> 11) & 14) + 1);
    }
};

template <> struct wide_type<GGML_TYPE_IQ1_M> {
    static constexpr int  qk = QK_K, bs = sizeof(block_iq1_m), nt = NGRID_IQ1S;
    static constexpr bool split = true;
    static __device__ const void * grid() { return iq1s_grid_gpu; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t * grid, int (&v)[8], float (&s)[2]) {
        const uint32_t q  = *(const uint32_t *) (b + offsetof(block_iq1_m, qs) + 4*i);
        const uint32_t qh = *(const uint16_t *) (b + offsetof(block_iq1_m, qh) + 2*i);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g     = grid[((q >> 8*l) & 255) | (((qh >> 4*l) & 7) << 8)];
            const bool     minus = qh & (8 << 4*l);
            v[2*l + 0] = wide_ternary(g,      minus);
            v[2*l + 1] = wide_ternary(g >> 4, minus);
        }
        const uint2 sc = *(const uint2 *) (b + offsetof(block_iq1_m, scales));
        const float d  = 0.125f*__half2float(__ushort_as_half((unsigned short)
            (((sc.x >> 12) & 0xF) | ((sc.x >> 24) & 0xF0) | ((sc.y >> 4) & 0xF00) | ((sc.y >> 16) & 0xF000))));
        const uint32_t t = (i < 4 ? sc.x : sc.y) >> (16*((i >> 1) & 1) + 6*(i & 1));
        s[0] = d*wide_i2f(2*((t >> 0) & 7) + 1);
        s[1] = d*wide_i2f(2*((t >> 3) & 7) + 1);
    }
};

template <> struct wide_type<GGML_TYPE_Q2_0> {
    static constexpr int  qk = QK2_0, bs = sizeof(block_q2_0), nt = 0;
    static constexpr bool split = false;
    static __device__ const void * grid() { return nullptr; }
    static __device__ __forceinline__ void load(const char * b, const int i, const uint32_t *, int (&v)[8], float (&s)[2]) {
        uint32_t q[2];
        wide_load<2>(b + offsetof(block_q2_0, qs) + 8*i, q);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t e  = q[l/2] >> 16*(l%2);
            const uint32_t qe = __byte_perm(0x020100FF, 0x020100FF, e);
            const uint32_t qo = __byte_perm(0x020100FF, 0x020100FF, e >> 2);
            v[2*l + 0] = (int) __byte_perm(qe, qo, 0x5140);
            v[2*l + 1] = (int) __byte_perm(qe, qo, 0x7362);
        }
        s[0] = s[1] = wide_half(b);
    }
};

static constexpr __host__ __device__ int wide_pow2(const int n) {
    return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
}

// v[n] of each lane -> the sum of v[k] over groups of n lanes, in the lanes l with l % n == k
template <int n, int bit = 1>
static __device__ __forceinline__ float wide_reduce(const float * v, const int lane) {
    if constexpr (n == 1) {
        return v[0];
    } else {
        const bool hi = lane & bit;
        float h[n/2];
#pragma unroll
        for (int i = 0; i < n/2; ++i) {
            const float keep = hi ? v[2*i + 1] : v[2*i];
            const float send = hi ? v[2*i] : v[2*i + 1];
            h[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
        }
        return wide_reduce<n/2, 2*bit>(h, lane);
    }
}

static constexpr int WIDE_ROWS = 64; // rows per block

// 16 lanes share 512 values of a row, the two halves of a warp have different rows, the warps of a block share nwarps*512 values
// nchunks: chunks of 512 values in a row, nr: rows that a lane reads at a time
template <ggml_type type, int ncols, int nwarps, int nr>
__launch_bounds__(32*nwarps, 2)
static __global__ void mul_mat_vec_q_wide(
        const char * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int nrows, const int nchunks, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    typedef wide_type<type> T;
    constexpr int np = wide_pow2(ncols);
    constexpr int nv = nr*np;
    static_assert(nv <= 16 && WIDE_ROWS % (2*nr) == 0);

    __shared__ float part[nwarps][WIDE_ROWS*ncols];
    __shared__ __align__(8) uint32_t grid[T::nt > 0 ? T::nt : 1];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int l    = lane%16;
    const int half = lane/16;
    const int id   = 32*warp + lane;
    const int row0 = blockIdx.x*WIDE_ROWS;

    if constexpr (T::nt > 0) {
        const uint32_t * src = (const uint32_t *) T::grid();
        for (int i = id; i < T::nt; i += 32*nwarps) {
            grid[i] = src[i];
        }
    }
    for (int i = lane; i < WIDE_ROWS*ncols; i += 32) {
        part[warp][i] = 0.0f;
    }
    __syncthreads();

    for (int chunk = warp; chunk < nchunks; chunk += nwarps) {
        const int ib = 16*chunk + l;

        int   u [ncols][8];
        float du[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const block_q8_1 * yj = y + j*stride_col_y + ib;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                u[j][i] = ((const int *) yj->qs)[i];
            }
            du[j] = wide_half(&yj->ds);
        }

        for (int r = 0; r < WIDE_ROWS; r += 2*nr) {
            float v[nv];
#pragma unroll
            for (int k = 0; k < nr; ++k) {
                const int row = min(row0 + r + half*nr + k, nrows - 1);
                int   q[8];
                float s[2];
                T::load(x + (size_t) row*stride_row + ib/(T::qk/32)*T::bs, ib%(T::qk/32), grid, q, s);
#pragma unroll
                for (int j = 0; j < np; ++j) {
                    float sum = 0.0f;
                    if (j < ncols) {
                        int s0 = 0;
                        int s1 = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s0 = ggml_cuda_dp4a(q[i], u[j][i], s0);
                        }
                        if constexpr (T::split) {
#pragma unroll
                            for (int i = 4; i < 8; ++i) {
                                s1 = ggml_cuda_dp4a(q[i], u[j][i], s1);
                            }
                            sum = (wide_i2f(s0)*s[0] + wide_i2f(s1)*s[1])*du[j];
                        } else {
#pragma unroll
                            for (int i = 4; i < 8; ++i) {
                                s0 = ggml_cuda_dp4a(q[i], u[j][i], s0);
                            }
                            sum = wide_i2f(s0)*(s[0]*du[j]);
                        }
                    }
                    v[k*np + j] = sum;
                }
            }
            float s = wide_reduce<nv>(v, lane);
#pragma unroll
            for (int b = nv; b < 16; b *= 2) {
                s += __shfl_xor_sync(0xffffffff, s, b);
            }
            if (l < nv && l%np < ncols) {
                part[warp][(r + half*nr + l/np)*ncols + l%np] += s;
            }
        }
    }

    __syncthreads();
    for (int i = id; i < WIDE_ROWS*ncols; i += 32*nwarps) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            s += part[w][i];
        }
        const int row = row0 + i/ncols;
        if (row < nrows) {
            dst[(i%ncols)*stride_col_dst + row] = s;
        }
    }
}

// The K quants keep 4 values 32 apart in a byte, so a lane owns 8 bytes, that is 8 values of each of the 4 parts of 128 values. Each part has a scale of its own.
// scale: factors of the sums of the products, minus: factors of the sums of src1
template <ggml_type type> struct wide_k_type;

template <> struct wide_k_type<GGML_TYPE_Q3_K> {
    static constexpr int  bs = sizeof(block_q3_K);
    static constexpr bool has_minus = false;
    static __device__ __forceinline__ void load(const char * b, const int i, int (&v)[8], float (&scale)[4], float (&)[4]) {
        uint32_t hm[2];
        uint32_t q[2];
        uint32_t sc[3];
        wide_load<2>(b + offsetof(block_q3_K, hmask) + 8*(i%4), hm);
        wide_load<2>(b + offsetof(block_q3_K, qs)    + 8*i, q);
        wide_load<3>(b + offsetof(block_q3_K, scales), sc);
        const float d = wide_half(b + offsetof(block_q3_K, d));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                v[2*g + k] = (int) (((q[k] >> 2*g) & 0x03030303u) | (((~hm[k] >> (4*(i/4) + g)) & 0x01010101u)*0xFCu));
            }
            const int k  = 2*g + (i%4)/2; // of 8 scales
            const uint32_t lo = (sc[k/4] >> (8*(k%4) + 4*(i/4))) & 15;
            const uint32_t hi = (sc[2] >> (8*(k%4) + 2*(k/4) + 4*(i/4))) & 3;
            scale[g] = d*wide_i2f((int) (lo | hi << 4) - 32);
        }
    }
};

template <> struct wide_k_type<GGML_TYPE_Q2_K> {
    static constexpr int  bs = sizeof(block_q2_K);
    static constexpr bool has_minus = true;
    static __device__ __forceinline__ void load(const char * b, const int i, int (&v)[8], float (&scale)[4], float (&minus)[4]) {
        const uint32_t * sc = (const uint32_t *) (b + offsetof(block_q2_K, scales) + 8*(i/4));
        const uint32_t * q  = (const uint32_t *) (b + offsetof(block_q2_K, qs)     + 8*i);
        const uint32_t  sc0 = sc[0];
        const uint32_t  sc1 = sc[1];
        const uint32_t   q0 = q[0];
        const uint32_t   q1 = q[1];
        const float d    = wide_half(b + offsetof(block_q2_K, dm));
        const float dmin = wide_half(b + offsetof(block_q2_K, dm) + sizeof(ggml_half));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            v[2*g + 0] = (int) ((q0 >> 2*g) & 0x03030303u);
            v[2*g + 1] = (int) ((q1 >> 2*g) & 0x03030303u);
            const uint32_t t = (g < 2 ? sc0 : sc1) >> (16*(g%2) + 8*((i%4)/2));
            scale[g] = d*wide_i2f(t & 15);
            minus[g] = dmin*wide_i2f((t >> 4) & 15);
        }
    }
};

template <ggml_type type, int ncols, int nwarps, int nr>
__launch_bounds__(32*nwarps, 2)
static __global__ void mul_mat_vec_q_wide_k(
        const char * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int nrows, const int nchunks, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    typedef wide_k_type<type> T;
    constexpr int np = wide_pow2(ncols);
    constexpr int nv = nr*np;
    static_assert(nv <= 16 && WIDE_ROWS % (2*nr) == 0);

    __shared__ float part[nwarps][WIDE_ROWS*ncols];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int l    = lane%16;
    const int half = lane/16;
    const int id   = 32*warp + lane;
    const int row0 = blockIdx.x*WIDE_ROWS;

    for (int i = lane; i < WIDE_ROWS*ncols; i += 32) {
        part[warp][i] = 0.0f;
    }

    for (int chunk = warp; chunk < nchunks; chunk += nwarps) {
        const int ib = 2*chunk + l/8;
        const int i  = l%8;

        int   u [ncols][8];
        float du[ncols][4];
        float su[ncols][4];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const block_q8_1 * yj = y + j*stride_col_y + 8*ib + 4*(i/4) + g;
                u [j][2*g + 0] = ((const int *) yj->qs)[2*(i%4) + 0];
                u [j][2*g + 1] = ((const int *) yj->qs)[2*(i%4) + 1];
                du[j][g] = wide_half(&yj->ds);
                if constexpr (T::has_minus) {
                    su[j][g] = du[j][g]*wide_i2f(ggml_cuda_dp4a(0x01010101, u[j][2*g + 1], ggml_cuda_dp4a(0x01010101, u[j][2*g + 0], 0)));
                }
            }
        }

        for (int r = 0; r < WIDE_ROWS; r += 2*nr) {
            float v[nv];
#pragma unroll
            for (int k = 0; k < nr; ++k) {
                const int row = min(row0 + r + half*nr + k, nrows - 1);
                int   q[8];
                float scale[4];
                float minus[4];
                T::load(x + (size_t) row*stride_row + ib*T::bs, i, q, scale, minus);
#pragma unroll
                for (int j = 0; j < np; ++j) {
                    float sum = 0.0f;
                    if (j < ncols) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int s = ggml_cuda_dp4a(q[2*g + 1], u[j][2*g + 1], ggml_cuda_dp4a(q[2*g + 0], u[j][2*g + 0], 0));
                            sum += wide_i2f(s)*scale[g]*du[j][g];
                            if constexpr (T::has_minus) {
                                sum -= minus[g]*su[j][g];
                            }
                        }
                    }
                    v[k*np + j] = sum;
                }
            }
            float s = wide_reduce<nv>(v, lane);
#pragma unroll
            for (int b = nv; b < 16; b *= 2) {
                s += __shfl_xor_sync(0xffffffff, s, b);
            }
            if (l < nv && l%np < ncols) {
                part[warp][(r + half*nr + l/np)*ncols + l%np] += s;
            }
        }
    }

    __syncthreads();
    for (int i = id; i < WIDE_ROWS*ncols; i += 32*nwarps) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            s += part[w][i];
        }
        const int row = row0 + i/ncols;
        if (row < nrows) {
            dst[(i%ncols)*stride_col_dst + row] = s;
        }
    }
}

// columns per pass. The K quants need too many registers with more columns
static int wide_cols(const ggml_type type) {
    return type == GGML_TYPE_Q2_K ? 6 : type == GGML_TYPE_Q3_K ? 7 : 8;
}

// with more columns two passes are slower than the general matrix kernel. 0: no kernel for the type
static int wide_cols_max(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
            return 16;
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_Q2_0:
            return 12;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return 8;
        default:
            return 0;
    }
}

bool ggml_cuda_mul_mat_vec_q_wide_supported(
        const ggml_type type, const void * x, const int64_t ncols_x, const int64_t nrows, const int64_t ncols) {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_MMVQ_WIDE");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!enabled || ncols > wide_cols_max(type) || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_TURING) {
        return false;
    }
    // few rows do not pay for the grid
    const bool k_quant = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
    return ncols_x >= 4096 && ncols_x % 512 == 0 && nrows >= (k_quant ? 1024 : 2048) && (uintptr_t) x % 8 == 0;
}

bool ggml_cuda_mul_mat_vec_q_wide_try(
        const ggml_type type, const void * x, const void * y, float * dst, const int64_t ncols_x, const int64_t nrows, const int64_t ncols,
        const size_t row_size, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    if (!ggml_cuda_mul_mat_vec_q_wide_supported(type, x, ncols_x, nrows, ncols)) {
        return false;
    }
    if (ncols > wide_cols(type)) {
        const int64_t n = (ncols + 1)/2;
        return ggml_cuda_mul_mat_vec_q_wide_try(type, x, y, dst, ncols_x, nrows, n, row_size, stride_col_y, stride_col_dst, stream) &&
               ggml_cuda_mul_mat_vec_q_wide_try(type, x, (const block_q8_1 *) y + n*stride_col_y, dst + n*stride_col_dst, ncols_x, nrows, ncols - n,
                   row_size, stride_col_y, stride_col_dst, stream);
    }
    const bool k_quant = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
    const int nchunks = ncols_x/512;
    // the warps of a block wait for the one with the most chunks. The K quants need more registers per lane, two blocks of 13 warps do not have them
    const int more   = k_quant || ncols >= 4 ? 7 : 13;
    const int nwarps = 8*((nchunks + 7)/8) < more*((nchunks + more - 1)/more) ? 8 : more;

    const auto launch = [&](auto t, auto nc, auto nw) {
        constexpr int n  = decltype(nc)::value;
        constexpr int nr = n == 1 ? 8 : n == 2 ? 4 : 2;
        const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(
            dim3((nrows + WIDE_ROWS - 1)/WIDE_ROWS, 1, 1), dim3(32, decltype(nw)::value, 1), 0, stream);
        constexpr ggml_type tt = decltype(t)::value;
        const auto run = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params,
                (const char *) x, (const block_q8_1 *) y, dst, (int) nrows, nchunks, (uint32_t) row_size, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
        };
        if constexpr (tt == GGML_TYPE_Q2_K || tt == GGML_TYPE_Q3_K) {
            run(mul_mat_vec_q_wide_k<tt, n, decltype(nw)::value, nr>);
        } else {
            run(mul_mat_vec_q_wide<tt, n, decltype(nw)::value, nr>);
        }
        return true;
    };
    const auto launch_nw = [&](auto t, auto nc) {
        constexpr ggml_type tt = decltype(t)::value;
        constexpr int more = tt == GGML_TYPE_Q2_K || tt == GGML_TYPE_Q3_K || decltype(nc)::value >= 4 ? 7 : 13;
        return nwarps == 8 ? launch(t, nc, std::integral_constant<int, 8>{}) : launch(t, nc, std::integral_constant<int, more>{});
    };
    const auto launch_nc = [&](auto t) {
        switch (ncols) {
            case 1:  return launch_nw(t, std::integral_constant<int, 1>{});
            case 2:  return launch_nw(t, std::integral_constant<int, 2>{});
            case 3:  return launch_nw(t, std::integral_constant<int, 3>{});
            case 4:  return launch_nw(t, std::integral_constant<int, 4>{});
            case 5:  return launch_nw(t, std::integral_constant<int, 5>{});
            case 6:  return launch_nw(t, std::integral_constant<int, 6>{});
            case 7:  return launch_nw(t, std::integral_constant<int, 7>{});
            case 8:  return launch_nw(t, std::integral_constant<int, 8>{});
            default: return false;
        }
    };
    switch (type) {
        case GGML_TYPE_IQ1_S:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});
        case GGML_TYPE_IQ1_M:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
        case GGML_TYPE_IQ2_XXS: return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ3_XXS: return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ3_S:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        case GGML_TYPE_Q2_0:    return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});
        case GGML_TYPE_Q2_K:    return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
        case GGML_TYPE_Q3_K:    return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        default:                return false;
    }
}

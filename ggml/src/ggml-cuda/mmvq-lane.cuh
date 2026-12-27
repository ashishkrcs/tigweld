#pragma once

#include "common.cuh"
#include "common-math.cuh"
#include "mmvq-wide-types.cuh"

#include <cstdint>

// Turing has only 16 load units per SM, and a warp needs one load for each piece of a row that its lanes read. Kernels where a lane owns 32 values of a row
// wait for these units and not for the memory. Here a lane reads a whole block of 256 values with loads of 16 bytes, for one column of src1 it uses all of it,
// for two or three columns one half. The warps of a block split the row in chunks, so the lanes keep their part of src1 in registers.

// like __byte_perm, but bit 3 of a selector fills the byte with the sign of the chosen byte
static __device__ __forceinline__ uint32_t lane_prmt(const uint32_t a, const uint32_t b, const uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// bytes with all bits set where one of the low 4 bits of s is set
static __device__ __forceinline__ uint32_t lane_mask(const uint32_t s) {
    return lane_prmt((s & 15)*0x10204080u, 0, 0xBA98);
}

// bit 7 of each byte makes the number of its bits even, it is 0 before
static __device__ __forceinline__ uint32_t lane_even(const uint32_t a) {
    uint32_t p = a ^ (a >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return a | ((p << 7) & 0x80808080u);
}

// the low 28 bits of a have 7 bits for each byte
static __device__ __forceinline__ uint32_t lane_spread7(uint32_t a) {
    a = (a & 0x00003FFFu) | ((a << 2) & 0x3FFF0000u);
    return (a & 0x007F007Fu) | ((a << 1) & 0x7F007F00u);
}

// 16-byte units that hold nb bytes at a multiple of al
static constexpr __host__ __device__ int lane_units(const int nb, const int al) {
    return (16 - al + nb + 15)/16;
}

// all the units that the nb bytes at b touch. The last one can be outside, then the one before it is loaded again
template <int nb, int al>
static __device__ __forceinline__ void lane_load(const char * b, uint4 (&q)[lane_units(nb, al)]) {
    constexpr int n = lane_units(nb, al);
    const int     off  = (uintptr_t) b & 15;
    const uint4 * p    = (const uint4 *) (b - off);
    const int     last = (off + nb - 1)/16;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        q[i] = p[i < n - 1 ? i : min(i, last)];
    }
}

// nw words from the byte off + first of the units on, first: 0 or 2
template <int nw, int first, int al, int n>
static __device__ __forceinline__ void lane_words(const uint4 (&q)[n], const int off, uint32_t (&w)[nw], uint32_t & head) {
    uint32_t v[4*n + 3];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        v[4*i + 0] = q[i].x;
        v[4*i + 1] = q[i].y;
        v[4*i + 2] = q[i].z;
        v[4*i + 3] = q[i].w;
    }
    v[4*n + 0] = v[4*n + 1] = v[4*n + 2] = 0;
#pragma unroll
    for (int i = 0; i < nw + 2; ++i) {
        v[i] = off & 8 ? v[i + 2] : v[i];
    }
    if constexpr (al < 8) {
#pragma unroll
        for (int i = 0; i < nw + 1; ++i) {
            v[i] = off & 4 ? v[i + 1] : v[i];
        }
        const int shift = 8*((off & 2) + first);
        head = v[0] >> (8*(off & 2));
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            w[i] = __funnelshift_rc(v[i], v[i + 1], shift);
        }
    } else {
        head = v[0];
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            w[i] = v[i];
        }
    }
}

// word i of the part h of a field with n words, a part has nv of the 256 values of a block
template <int nv, int n>
static __device__ __forceinline__ uint32_t lane_at(const uint32_t * w, const int h, const int i) {
    static_assert(nv == 256 || (nv == 128 && n >= 2));
    if constexpr (nv == 256) {
        return w[i];
    } else {
        return h ? w[n/2 + i] : w[i];
    }
}

// bs: bytes of a block of 256 values, al: alignment of it, nw: words after the first 2 bytes (al == 2) or all of them, nt: ints of the table in shared memory
// split: each half of 32 values has a scale of its own
// table: entry i of the table
// order: 32 values of src1 in the order of the values of unit
// unit: 32 values as signed bytes, i counts them in part h of the block. s: scale of each half, whole numbers
// d: scale of the block, head: first word of it
template <ggml_type type> struct lane_type;

template <> struct lane_type<GGML_TYPE_IQ3_S> {
    static constexpr int  bs = sizeof(block_iq3_s), al = 2, nw = 27, nt = 512;
    static constexpr bool split = false;

    static __device__ __forceinline__ uint32_t table(const int i) { return iq3s_grid[i]; }

    static __device__ __forceinline__ void order(uint32_t (&)[8]) {}

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t sg = lane_at<nv, 8>(w + 18, h, i);
        const uint32_t qh = lane_at<nv, 2>(w + 16, h, i/4) >> 8*(i%4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q  = lane_at<nv, 16>(w, h, 2*i + k);
            const uint32_t hb = (((qh >> 4*k) & 15)*0x00204081u) & 0x01010101u;
            const uint32_t e[2] = { __byte_perm(q, hb, 0x5140), __byte_perm(q, hb, 0x7362) };
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = table[l%2 ? e[l/2] >> 16 : e[l/2] & 0xFFFF];
                // the values of the grid are odd: -g == ~g | 1
                v[4*k + l] = (g ^ lane_mask(sg >> (16*k + 4*l))) | 0x01010101u;
            }
        }
        const uint32_t sc = nv == 256 ? w[26] : w[26] >> 16*h;
        s[0] = s[1] = 2*((sc >> 4*i) & 15) + 1;
    }

    static __device__ __forceinline__ float d(const uint32_t *, const uint32_t head) { return __half2float(__ushort_as_half((unsigned short) head)); }
};

template <> struct lane_type<GGML_TYPE_IQ3_XXS> {
    static constexpr int  bs = sizeof(block_iq3_xxs), al = 2, nw = 24, nt = 256;
    static constexpr bool split = false;

    static __device__ __forceinline__ uint32_t table(const int i) { return iq3xxs_grid[i]; }

    static __device__ __forceinline__ void order(uint32_t (&)[8]) {}

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t a  = lane_at<nv, 8>(w + 16, h, i);
        const uint32_t sg = lane_even(lane_spread7(a));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t g = table[(lane_at<nv, 16>(w, h, 2*i + k/4) >> 8*(k%4)) & 0xFF];
            const uint32_t m = lane_mask(sg >> 4*k);
            // the values of the grid are even and not 0: no carry leaves a byte
            v[k] = (g ^ m) + (m & 0x01010101u);
        }
        s[0] = s[1] = (a >> 27) | 1;
    }

    static __device__ __forceinline__ float d(const uint32_t *, const uint32_t head) { return 0.25f*__half2float(__ushort_as_half((unsigned short) head)); }
};

// The grids of the 2-bit types have the values 8, 25 and 43. The table has them as 0, 1, 2 in 4 bits each, 8 values in the order 3, 7, 2, 6, 1, 5, 0, 4:
// then one product brings the 8 signs to the same places, and a number together with its sign selects a byte.
struct lane_type_iq2 {
    static __device__ __forceinline__ uint32_t codes(const uint64_t * grid, const int i) {
        const uint2 g = ((const uint2 *) grid)[i];
        return lane_prmt(((g.x >> 4) & 0x03030303u) | (g.y & 0x30303030u), 0, 0x0123);
    }

    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const uint32_t a = u[i];
            const uint32_t b = u[i + 1];
            u[i + 0] = lane_prmt(a, b, 0x6273);
            u[i + 1] = lane_prmt(a, b, 0x4051);
        }
    }

    // s: signs of 8 values, 0 above bit 7
    static __device__ __forceinline__ void values(const uint32_t code, const uint32_t s, uint32_t * v) {
        const uint32_t e = code ^ (((s*0x08040201u) >> 1) & 0x44444444u);
        v[0] = lane_prmt(0x002B1908u, 0x00D5E7F8u, e);
        v[1] = lane_prmt(0x002B1908u, 0x00D5E7F8u, e >> 16);
    }

    static __device__ __forceinline__ float d(const uint32_t *, const uint32_t head) { return 0.125f*__half2float(__ushort_as_half((unsigned short) head)); }
};

template <> struct lane_type<GGML_TYPE_IQ2_S> : lane_type_iq2 {
    static constexpr int  bs = sizeof(block_iq2_s), al = 2, nw = 20, nt = 1024;
    static constexpr bool split = true;

    static __device__ __forceinline__ uint32_t table(const int i) { return codes(iq2s_grid, i); }

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t q  = lane_at<nv, 8>(w,     h, i);
        const uint32_t sg = lane_at<nv, 8>(w + 8, h, i);
        const uint32_t qh = lane_at<nv, 2>(w + 16, h, i/4) >> 8*(i%4);
        const uint32_t sc = lane_at<nv, 2>(w + 18, h, i/4) >> 8*(i%4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            values(table[((q >> 8*k) & 0xFF) | ((qh << (8 - 2*k)) & 0x300)], (sg >> 8*k) & 0xFF, v + 2*k);
        }
        s[0] = 2*(sc & 15) + 1;
        s[1] = ((sc >> 3) & 30) + 1;
    }
};

template <> struct lane_type<GGML_TYPE_IQ2_XS> : lane_type_iq2 {
    static constexpr int  bs = sizeof(block_iq2_xs), al = 2, nw = 18, nt = 512;
    static constexpr bool split = true;

    static __device__ __forceinline__ uint32_t table(const int i) { return codes(iq2xs_grid, i); }

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t sc = lane_at<nv, 2>(w + 16, h, i/4) >> 8*(i%4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q  = lane_at<nv, 16>(w, h, 2*i + k);
            const uint32_t sg = lane_even((q >> 9) & 0x007F007Fu);
            values(table[q & 0x1FF],         sg & 0xFF, v + 4*k + 0);
            values(table[(q >> 16) & 0x1FF], sg >> 16,  v + 4*k + 2);
        }
        s[0] = 2*(sc & 15) + 1;
        s[1] = ((sc >> 3) & 30) + 1;
    }
};

template <> struct lane_type<GGML_TYPE_IQ2_XXS> : lane_type_iq2 {
    static constexpr int  bs = sizeof(block_iq2_xxs), al = 2, nw = 16, nt = 256;
    static constexpr bool split = false;

    static __device__ __forceinline__ uint32_t table(const int i) { return codes(iq2xxs_grid, i); }

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t q  = lane_at<nv, 16>(w, h, 2*i + 0);
        const uint32_t a  = lane_at<nv, 16>(w, h, 2*i + 1);
        const uint32_t sg = lane_even(lane_spread7(a));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            values(table[(q >> 8*k) & 0xFF], (sg >> 8*k) & 0xFF, v + 2*k);
        }
        s[0] = s[1] = (a >> 27) | 1;
    }
};

template <> struct lane_type<GGML_TYPE_IQ1_M> {
    static constexpr int  bs = sizeof(block_iq1_m), al = 8, nw = 14, nt = NGRID_IQ1S;
    static constexpr bool split = true;
    static_assert(IQ1M_DELTA == 0.125f);

    // 0, 1, 2 for -1, 0, 1 in 4 bits each, 8 values in the order 0, 4, 1, 5, 2, 6, 3, 7
    static __device__ __forceinline__ uint32_t table(const int i) { return iq1s_grid_gpu[i]; }

    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const uint32_t a = u[i];
            const uint32_t b = u[i + 1];
            u[i + 0] = lane_prmt(a, b, 0x5140);
            u[i + 1] = lane_prmt(a, b, 0x7362);
        }
    }

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t * table, uint32_t (&v)[8], int (&s)[2]) {
        const uint32_t q  = lane_at<nv, 8>(w, h, i);
        const uint32_t qh = lane_at<nv, 4>(w + 8, h, i/2) >> 16*(i%2);
        const uint32_t sc = lane_at<nv, 2>(w + 12, h, i/4) >> (16*((i/2)%2) + 6*(i%2));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            // -7, 1, 9 or -9, -1, 7
            const uint32_t e = table[((q >> 8*k) & 0xFF) | (((qh << 8) >> 4*k) & 0x700)] | ((qh >> (4*k + 3)) & 1)*0x44444444u;
            v[2*k + 0] = lane_prmt(0x000901F9u, 0x0007FFF7u, e);
            v[2*k + 1] = lane_prmt(0x000901F9u, 0x0007FFF7u, e >> 16);
        }
        s[0] = 2*(sc & 7) + 1;
        s[1] = ((sc >> 2) & 14) + 1;
    }

    static __device__ __forceinline__ float d(const uint32_t * w, const uint32_t) {
        const uint32_t b = ((w[12] >> 12) & 0x000Fu) | ((w[12] >> 24) & 0x00F0u) | ((w[13] >> 4) & 0x0F00u) | ((w[13] >> 16) & 0xF000u);
        return 0.125f*__half2float(__ushort_as_half((unsigned short) b));
    }
};

template <> struct lane_type<GGML_TYPE_IQ4_XS> {
    static constexpr int  bs = sizeof(block_iq4_xs), al = 8, nw = 34, nt = 0;
    static constexpr bool split = false;

    static __device__ __forceinline__ uint32_t table(const int) { return 0; }

    // a word of the weights has the values i, i + 16, i + 1, i + 17, ...
    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
        uint32_t r[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[2*i + 0] = __byte_perm(u[i], u[i + 4], 0x5140);
            r[2*i + 1] = __byte_perm(u[i], u[i + 4], 0x7362);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[i] = r[i];
        }
    }

    template <int nv>
    static __device__ __forceinline__ void unit(const uint32_t * w, const int h, const int i, const uint32_t *, uint32_t (&v)[8], int (&s)[2]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q  = lane_at<nv, 32>(w + 2, h, 4*i + k);
            const uint32_t q4 = q << 4;
            const uint32_t e  = q & 0x77777777u;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const uint32_t el = l ? e >> 16 : e;
                const uint32_t lo = lane_prmt(0xBFAD9881u, 0xF6EADDCFu, el); // -127, -104, -83, -65, -49, -35, -22, -10
                const uint32_t hi = lane_prmt(0x26190D01u, 0x71594535u, el); //    1,   13,  25,  38,  53,  69,  89, 113
                const uint32_t m  = lane_prmt(q4, q, l ? 0xFBEA : 0xD9C8);
                v[2*k + l] = (lo & ~m) | (hi & m);
            }
        }
        const uint32_t j = nv == 256 ? i : i + 4*h;
        s[0] = s[1] = (int) (((w[1] >> 4*j) & 15) | ((w[0] >> (16 + 2*j)) & 3) << 4) - 32;
    }

    static __device__ __forceinline__ float d(const uint32_t *, const uint32_t head) { return __half2float(__ushort_as_half((unsigned short) head)); }
};

static constexpr __host__ __device__ int lane_pow2(const int n) {
    return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
}

// v[n] of each lane -> the sum of v[k] over groups of n lanes, in the lanes l with l % n == k
template <int n, int bit = 1>
static __device__ __forceinline__ float lane_reduce(const float * v, const int lane) {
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
        return lane_reduce<n/2, 2*bit>(h, lane);
    }
}

static constexpr int LANE_COLS = 4096; // most values of a row
static constexpr int LANE_SUMS = 2304; // sums of a block before they go to dst

// nv: values of a row that a lane owns, nwarps: warps of a block, nper: blocks of an SM
// nchunks: parts of a row, each belongs to one warp. nchunks*nlanes*nv values are in a row, nlanes is a power of 2
// listed: row i of the result is row list[i] of the matrix
template <ggml_type type, int ncols, int nv, int nwarps, int nper, bool listed = false>
__launch_bounds__(32*nwarps, nper)
static __global__ void mul_mat_vec_q_lane(
        const char * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int32_t * __restrict__ list,
        const int nrows, const int nchunks, const int nlanes, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    typedef lane_type<type> T;
    constexpr int np = lane_pow2(ncols);
    constexpr int nu = nv/32;
    constexpr int nq = lane_units(T::bs, T::al);
    // words from one part of the row to the next, 4 more than it has if needed: 8 lanes beside each other then read from all 32 banks of the shared memory
    constexpr int sx = nv/4 + 4;
    constexpr int sd = nu%8 == 0 ? nu + 4 : nu;

    __shared__ __align__(16) uint32_t xs[ncols][LANE_COLS/nv*sx];
    __shared__ __align__(16) float    xd[ncols][LANE_COLS/nv*sd];
    __shared__ __align__(16) uint32_t table[T::nt > 0 ? T::nt : 1];
    __shared__ float part[LANE_SUMS];

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int id    = 32*warp + lane;
    const int chunk = warp%nchunks;
    const int l     = lane%nlanes;
    const int k     = lane/nlanes;                                      // of the rows that the warp has at a time
    const int step  = (nwarps/nchunks)*(32/nlanes);                     // rows that all warps have at a time
    const int rows  = LANE_SUMS/(nchunks*ncols)/step*step;              // rows between two times that the sums go to dst
    const int p     = chunk*nlanes + l;                                 // part of the row
    const int h     = nv == 256 ? 0 : p%(256/nv);                       // part of the block
    const int pos   = (warp/nchunks)*(32/nlanes) + k;                   // of the rows that all warps have at a time
    const int col   = l%np;

    // the first blocks have one row more
    const int base = nrows/(int) gridDim.x;
    const int more = nrows%(int) gridDim.x;
    const int ib   = blockIdx.x;
    const int row0 = ib*base + min(ib, more);
    const int nr   = base + (ib < more ? 1 : 0);

    const char * x0 = x + p/(256/nv)*T::bs;
    const auto address = [&](const int r) {
        const int i = row0 + min(r + pos, nr - 1);
        return x0 + (size_t) (listed ? list[i] : i)*stride_row;
    };

    // the first weights are on their way while the lanes get src1 and the table
    uint4 q[nq];
    const char * b = address(0);
    lane_load<T::bs, T::al>(b, q);

    const int nblocks = nchunks*nlanes*nu;
    for (int i = id; i < nblocks*ncols; i += 32*nwarps) {
        const int j = i/nblocks;
        const int t = i - j*nblocks;
        const block_q8_1 * yb = y + j*stride_col_y + t;
        uint32_t u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            u[m] = ((const uint32_t *) yb->qs)[m];
        }
        T::order(u);
        const int o = t/nu*sx + t%nu*8;
        *(uint4 *) &xs[j][o + 0] = make_uint4(u[0], u[1], u[2], u[3]);
        *(uint4 *) &xs[j][o + 4] = make_uint4(u[4], u[5], u[6], u[7]);
        xd[j][t/nu*sd + t%nu] = wide_half(&yb->ds);
    }
    if constexpr (T::nt > 0) {
        for (int i = id; i < T::nt; i += 32*nwarps) {
            table[i] = T::table(i);
        }
    }
    __syncthreads();

    uint32_t u [ncols][nv/4];
    float    du[ncols][nu];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nv/16; ++i) {
            const uint4 t = *(const uint4 *) &xs[j][p*sx + 4*i];
            u[j][4*i + 0] = t.x;
            u[j][4*i + 1] = t.y;
            u[j][4*i + 2] = t.z;
            u[j][4*i + 3] = t.w;
        }
#pragma unroll
        for (int i = 0; i < nu/4; ++i) {
            const float4 t = *(const float4 *) &xd[j][p*sd + 4*i];
            du[j][4*i + 0] = t.x;
            du[j][4*i + 1] = t.y;
            du[j][4*i + 2] = t.z;
            du[j][4*i + 3] = t.w;
        }
    }

    for (int r = 0; r < nr; ) {
        const int r0 = r;
        const int r1 = min(r + rows, nr);
        while (r < r1) {
            float sum[np];
            {
                uint32_t w[T::nw];
                uint32_t head;
                lane_words<T::nw, T::al < 8 ? 2 : 0, T::al>(q, (uintptr_t) b & 15, w, head);
#pragma unroll
                for (int j = 0; j < np; ++j) {
                    sum[j] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < nu; ++i) {
                    uint32_t v[8];
                    int      s[2];
                    T::template unit<nv>(w, h, i, table, v, s);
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
                        // all of this is exact but the last sum
                        float t = wide_i2f(a)*wide_i2f(s[0]);
                        if constexpr (T::split) {
                            t += wide_i2f(c)*wide_i2f(s[1]);
                        }
                        sum[j] += t*du[j][i];
                    }
                }
                const float d = T::d(w, head);
#pragma unroll
                for (int j = 0; j < np; ++j) {
                    sum[j] *= d;
                }
            }
            const int r2 = r;
            r += step;
            if (r < nr) {
                b = address(r);
                lane_load<T::bs, T::al>(b, q);
            }
            float s = lane_reduce<np>(sum, lane);
            for (int bit = np; bit < nlanes; bit *= 2) {
                s += __shfl_xor_sync(0xffffffff, s, bit);
            }
            if (l < np && col < ncols && r2 + pos < r1) {
                part[(chunk*rows + r2 + pos - r0)*ncols + col] = s;
            }
        }
        __syncthreads();
        for (int i = id; i < (r1 - r0)*ncols; i += 32*nwarps) {
            float s = part[i];
            for (int c = 1; c < nchunks; ++c) {
                s += part[c*rows*ncols + i];
            }
            const int m = i/ncols;
            dst[(i - m*ncols)*stride_col_dst + row0 + r0 + m] = s;
        }
        if (r < nr) {
            __syncthreads();
        }
    }
}

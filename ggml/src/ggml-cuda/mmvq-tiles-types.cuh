#pragma once

// the bits of each weight type in a tile, see mmvq-tiles.cuh

#include "common-math.cuh"
#include "ggml-impl.h"
#include "mmvq-tiles.cuh"

#include <cstdint>
#include <cstring>

static constexpr int TILE_ROWS = GGML_CUDA_TILE_ROWS;
static constexpr int TILE_COLS = 512;

// A sum of products starts at TILE_BIAS: its bits as a float are then 12582912 + sum, exact for |sum| < 2^22
static constexpr int   TILE_BIAS   = 0x4B400000;
static constexpr float TILE_BIAS_F = 12582912.0f;

static __device__ __forceinline__ float tile_as_float(const uint32_t v) {
    return __int_as_float((int) v);
}

static __device__ __forceinline__ float tile_half(const uint32_t h) {
    return __half2float(__ushort_as_half((unsigned short) h));
}

// byte i of the result: byte n of b:a, n: nibble i of c. A nibble of 8 + n: the sign of byte n in all 8 bits
static __device__ __forceinline__ uint32_t tile_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// v & m, the compiler does not merge it with the shift of an address
static __device__ __forceinline__ uint32_t tile_and(const uint32_t v, const uint32_t m) {
    uint32_t r;
    asm("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(m));
    return r;
}

// the compiler knows nothing about the value and keeps it in a register
static __device__ __forceinline__ uint32_t tile_hide(const uint32_t v) {
    uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}

static __device__ __forceinline__ uint32_t tile_rotr(const uint32_t w, const int n) {
    return __funnelshift_rc(w, w, n);
}

static __device__ __forceinline__ uint32_t tile_look(const char * table, const uint32_t a) {
    return *(const uint32_t *) (table + a);
}

static __device__ __forceinline__ uint32_t tile_look16(const char * table, const uint32_t a) {
    return *(const uint16_t *) (table + a);
}

// bits 0, 4, .. 28 to the bits 0 to 7
static __device__ __forceinline__ uint32_t tile_gather4(const uint32_t w) {
    uint32_t x = w & 0x11111111u;
    x = (x | x >> 3) & 0x03030303u;
    x = (x | x >> 6) & 0x000F000Fu;
    return (x | x >> 12) & 0xFF;
}

// bits 0, 8, 16, 24 to the bits 0 to 3
static __device__ __forceinline__ uint32_t tile_gather8(const uint32_t w) {
    const uint32_t x = w & 0x01010101u;
    return (x | x >> 7 | x >> 14 | x >> 21) & 15;
}

// 4 bytes at an even address
static __device__ __forceinline__ void tile_store(void * p, const uint32_t v) {
    ((uint16_t *) p)[0] = (uint16_t) v;
    ((uint16_t *) p)[1] = (uint16_t) (v >> 16);
}

// 4x4 values of 2 bits: value i of byte k <-> value k of byte i
static __host__ __device__ __forceinline__ uint32_t tile_transpose(uint32_t x) {
    uint32_t t = (x ^ (x >> 6)) & 0x00CC00CCu;
    x ^= t ^ (t << 6);
    t = (x ^ (x >> 12)) & 0x0000F0F0u;
    return x ^ t ^ (t << 12);
}

template <typename T>
static T tile_read(const void * p) {
    T v;
    memcpy(&v, p, sizeof(v));
    return v;
}

template <typename T>
static void tile_write(char * p, const T & v) {
    memcpy(p, &v, sizeof(v));
}

// for fields with bits of two rows or two lanes
template <typename T>
static void tile_or(char * p, const uint32_t v) {
    tile_write<T>(p, (T) (tile_read<T>(p) | v));
}

// the inverse of tile_gather4
static uint32_t tile_spread4(const uint32_t v) {
    uint32_t x = v & 0xFF;
    x = (x | x << 12) & 0x000F000Fu;
    x = (x | x << 6)  & 0x03030303u;
    return (x | x << 3) & 0x11111111u;
}

// the inverse of tile_gather8
static uint32_t tile_spread8(const uint32_t v) {
    return ((v & 15)*0x00204081u) & 0x01010101u;
}

// Each of the 32 lanes has 32 values of two rows: lane/16 is the pair of rows, lane%16 the place in the 512 values.
// Slot k (0 or 1) of a lane has row k ^ (lane & 1) of the pair. Two lanes that add their sums have the rows in another order, so no lane has to select.

// what is different for each lane
struct tile_lane {
    uint32_t bits; // 16*(lane & 1)
    uint32_t addr; // of the type: the copy in a line of the table, IQ1_M: a shift
};

// constants of the loop, in registers
struct tile_const {
    uint32_t bias; // TILE_BIAS
    uint32_t odd;  // TILE_BIAS + 1
    uint32_t lo;   // of the type: the bytes that a selector takes, the first 4 and the last 4
    uint32_t hi;
};

// The table in shared memory has 64 lines of 512 bytes. At most 32 bytes of a line are different, so that the lanes do not wait for the same bank. TILE_PLAIN: a table without copies
struct tile_lines {
    uint2 v[256];
};

enum tile_mode { TILE_NONE, TILE_PLAIN, TILE_LINES };

// A type of weights:
// size, bytes, np, lo, hi: bytes of the table and of a tile, number of loads of a lane, constants of decode
// raw, start, fetch:       the bits of a lane as they are in memory, their addresses and the loads
// col, order_col:          32 values of a column of src1
// row, decode:             32 weights as signed bytes with their scales
// product:                 the part of a lane of the sum for one row and one column
// pack:                    host: 32 values of a block of the usual format to slot k of a lane. All bits of the tile are 0 before
// unpack:                  the inverse for row r of the pair, all lanes of a warp take part
template <ggml_type type> struct tile_type;

// The factors d of the blocks of a pair of rows are in one word: 4 bytes for the n lanes of a block
static void tile_put_factor(char * plane, const int lane, const int k, const void * d, const int n = 8) {
    memcpy(plane + 4*(lane/n) + 2*(k ^ (lane & 1)), d, 2);
}

static __device__ __forceinline__ void tile_store_factor(const uint32_t d, const int lane, const int r, ggml_half & dst, const int n = 8) {
    if (lane % n == 0) {
        *(uint16_t *) &dst = (uint16_t) (r ? d >> 16 : d);
    }
}

static __device__ __forceinline__ float tile_factor(const uint32_t d, const int k) {
    return tile_half(k ? d >> 16 : d & 0xFFFF);
}

// 4 indices of 8 bits in a word: the first two are at the bits 7 and 23, the other two at the bits 31 and 15
static uint32_t tile_put_indices(const uint32_t e) {
    const uint32_t x = (e >> 16 & 0xFF) | (e & 0xFF) << 8 | (e >> 24) << 16 | (e >> 8 & 0xFF) << 24;
    return x >> 1 | x << 31;
}

// c: other bits of the addresses
static __device__ __forceinline__ void tile_addresses(const uint32_t w, const uint32_t c, uint32_t (&p)[2]) {
    p[0] = (w & 0x7F807F80u) | c;
    p[1] = (tile_rotr(w, 24) & 0x7F807F80u) | c;
}

// the indices as 4 bytes
static __device__ __forceinline__ uint32_t tile_get_indices(const uint32_t w) {
    return tile_prmt(w >> 7, tile_rotr(w, 31), 0x6420);
}

// The signs of 8 values are 4 bits apart. The last one is not stored, it makes the number of negative values even: its place (nibble 7) has something else.
static __device__ __forceinline__ uint32_t tile_even(const uint32_t w) {
    uint32_t p = w ^ (w << 16);
    p ^= p << 8;
    p ^= p << 4;
    return w ^ (p & 0xF0000000u);
}

static __device__ __forceinline__ uint4 tile_same(const uint32_t e) {
    return make_uint4(e, e, e, e);
}

// the two words of slot k
static __device__ __forceinline__ uint2 tile_slot(const uint4 & a, const int k) {
    return k ? make_uint2(a.z, a.w) : make_uint2(a.x, a.y);
}

// split: each half of the 32 values has a scale of its own. biased: the values are one too large
template <bool split, bool biased = false>
struct tile_base {
    static constexpr uint32_t lo = 0, hi = 0;
    struct col { uint32_t u[8]; uint32_t h; float d; int start; };
    struct row { uint32_t v[8]; float s0, k0, s1, k1; };

    static __device__ __forceinline__ void lane(const int, tile_lane &) {}
    static __device__ __forceinline__ void order(uint32_t (&)[8]) {}

    template <typename T>
    static __device__ __forceinline__ void order_col(col & c) {
        c.d     = T::dscale*tile_half(c.h);
        c.start = TILE_BIAS;
        if constexpr (biased) {
            int su = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                su = ggml_cuda_dp4a(0x01010101, (int) c.u[i], su);
            }
            c.start -= su;
        }
        T::order(c.u);
    }

    // m0, m1: the bits of the float 12582912 + 2*s + 1 for a scale s: the result is d*(2*s + 1) without a conversion
    static __device__ __forceinline__ void scales(row & r, const float d, const uint32_t m0, const uint32_t m1) {
        const float kd = d*TILE_BIAS_F;
        r.s0 = fmaf(tile_as_float(m0), d, -kd);
        if constexpr (split) {
            r.s1 = fmaf(tile_as_float(m1), d, -kd);
            r.k1 = r.s1*TILE_BIAS_F;
        } else {
            r.k0 = r.s0*TILE_BIAS_F;
        }
    }

    // exact but one rounding for each product with a scale and for the sum
    static __device__ __forceinline__ float product(const row & r, const col & c, const tile_const & k) {
        int t0 = biased ? c.start : (int) k.bias;
        int t1 = (int) k.bias;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            t0 = ggml_cuda_dp4a((int) r.v[i], (int) c.u[i], t0);
        }
        if constexpr (split) {
#pragma unroll
            for (int i = 4; i < 8; ++i) {
                t1 = ggml_cuda_dp4a((int) r.v[i], (int) c.u[i], t1);
            }
            return fmaf(tile_as_float(t0) - TILE_BIAS_F, r.s0, fmaf(tile_as_float(t1), r.s1, -r.k1))*c.d;
        } else {
#pragma unroll
            for (int i = 4; i < 8; ++i) {
                t0 = ggml_cuda_dp4a((int) r.v[i], (int) c.u[i], t0);
            }
            return fmaf(tile_as_float(t0), r.s0, -r.k0)*c.d;
        }
    }
};

// The grids of the 2-bit types have the values 8, 25 and 43. A nibble of a selector: 0, 1 or 2, and 4 for a negative value
template <bool split>
struct tile_iq2 : tile_base<split> {
    static constexpr tile_mode mode = TILE_LINES;
    static constexpr int       size = 32*1024;
    static constexpr float     dscale = 0.125f;
    static constexpr uint32_t  lo = 0x002B1908u, hi = 0x00D5E7F8u;

    static __device__ __forceinline__ uint32_t code(const uint64_t * grid, const int i, const int k) {
        return (((const uint8_t *) (grid + i))[k] >> 4) & 3;
    }

    // the place in a nibble of the signs of group j
    static __host__ __device__ constexpr int sign_bit(const int j) {
        return j == 0 ? 2 : j == 1 ? 3 : j == 2 ? 1 : 0;
    }

    // e: codes of the 8 values of group j, s: signs of all groups
    template <int j>
    static __device__ __forceinline__ void values(const uint32_t e, const uint32_t s, const tile_const & c, uint32_t (&v)[8]) {
        const uint32_t a = e | ((j == 0 ? s : j == 1 ? s >> 1 : j == 2 ? s << 1 : s << 2) & 0x44444444u);
        v[2*j + 0] = tile_prmt(c.lo, c.hi, a);
        v[2*j + 1] = tile_prmt(c.lo, c.hi, a >> 16);
    }
};

template <> struct tile_type<GGML_TYPE_IQ2_XXS> : tile_iq2<false> {
    typedef block_iq2_xxs block;
    static constexpr int bytes = 528, np = 2;
    struct raw { uint4 a; uint32_t d; };

    static __device__ __forceinline__ uint2 line(const int i) {
        uint32_t e = 0;
        for (int k = 0; k < 8; ++k) {
            e |= code(iq2xxs_grid, i, k) << 4*k;
        }
        return make_uint2(e, e);
    }
    static __device__ __forceinline__ uint4 entry(const uint2 & v, const int) { return tile_same(v.x); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = lane*0x00040004u; }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a = *(const uint4    *) (x + (size_t) o[0]);
        w.d = *(const uint32_t *) (x + (size_t) o[1]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2    q = tile_slot(w.a, k);
            const uint32_t s = tile_even(q.y);
            uint32_t p[2];
            tile_addresses(q.x, a.addr, p);
            values<0>(tile_look(table, tile_and(p[0], 0xFFFF)), s, c, r[k].v);
            values<1>(tile_look(table, p[0] >> 16),             s, c, r[k].v);
            values<2>(tile_look(table, tile_and(p[1], 0xFFFF)), s, c, r[k].v);
            values<3>(tile_look(table, p[1] >> 16),             s, c, r[k].v);
            scales(r[k], tile_factor(d, k), ((q.y >> 27) & 30) | c.odd, 0);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int      i = lane % 8;
        const uint32_t q = tile_read<uint32_t>(b.qs + 4*i);
        const uint32_t s = tile_read<uint32_t>(b.qs + 4*i + 2);
        uint32_t w = s & 0xF0000000u; // the scale
        for (int j = 0; j < 4; ++j) {
            w |= tile_spread4((s >> 7*j) & 127) << sign_bit(j);
        }
        tile_write(dst + 16*lane + 8*k + 0, tile_put_indices(q));
        tile_write(dst + 16*lane + 8*k + 4, w);
        tile_put_factor(dst + 512, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int   i = lane % 8;
        const uint2 q = tile_slot(w.a, r ^ (lane & 1));
        uint32_t s = q.y & 0xF0000000u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s |= (tile_gather4(q.y >> sign_bit(j)) & 127) << 7*j;
        }
        tile_store(b.qs + 4*i, tile_get_indices(q.x));
        tile_store(b.qs + 4*i + 2, s);
        tile_store_factor(w.d, lane, r, b.d);
    }
};

template <> struct tile_type<GGML_TYPE_IQ2_XS> : tile_iq2<true> {
    typedef block_iq2_xs block;
    static constexpr int bytes = 592, np = 3;
    struct raw { uint4 a; uint32_t sc, d; };

    // the nibble of value i of a group: the sign that is not stored has nibble 5
    static __host__ __device__ constexpr int nibble(const int i) { return i == 5 ? 7 : i == 7 ? 5 : i; }

    static __device__ __forceinline__ uint32_t codes(const int i) {
        uint32_t e = 0;
        for (int k = 0; k < 8; ++k) {
            e |= code(iq2xs_grid, i, k) << 4*nibble(k);
        }
        return e;
    }
    static __device__ __forceinline__ uint2 line(const int i) { return make_uint2(codes(2*i), codes(2*i + 1)); }
    static __device__ __forceinline__ uint4 entry(const uint2 & v, const int lane) { return tile_same(lane & 4 ? v.y : v.x); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = 4*(lane & 15); }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 2*lane;
        o[2] = b + 576 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a  = *(const uint4    *) (x + (size_t) o[0]);
        w.sc = *(const uint16_t *) (x + (size_t) o[1]);
        w.d  = *(const uint32_t *) (x + (size_t) o[2]);
    }
    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
#pragma unroll
        for (int i = 1; i < 8; i += 2) {
            u[i] = __byte_perm(u[i], 0, 0x1230);
        }
    }
    // the indices have 9 bits: at 6 and 15 of the first word, at 20 and 29 of the second one. The signs have the other bits
    static __device__ __forceinline__ uint32_t signs(const uint2 & q) {
        const uint32_t t = (q.x & 0xFF00003Fu) | (q.y & 0x00FFFFC0u);
        uint32_t p = t ^ tile_rotr(t, 16);
        p ^= tile_rotr(p, 24);
        p ^= tile_rotr(p, 28);
        return t ^ (p & 0x00F00000u);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2    q = tile_slot(w.a, k);
            const uint32_t s = signs(q);
            values<0>(tile_look(table, (q.x                & 0x7FC0u) | a.addr), s, c, r[k].v);
            values<1>(tile_look(table, ((q.x >> 9)         & 0x7FC0u) | a.addr), s, c, r[k].v);
            values<2>(tile_look(table, ((q.y >> 14)        & 0x7FC0u) | a.addr), s, c, r[k].v);
            values<3>(tile_look(table, (tile_rotr(q.y, 23) & 0x7FC0u) | a.addr), s, c, r[k].v);
            scales(r[k], tile_factor(d, k), ((k ? w.sc >> 7 : w.sc << 1) & 30) | c.odd, ((k ? w.sc >> 11 : w.sc >> 3) & 30) | c.odd);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int i = lane % 8;
        uint32_t g[4];
        uint32_t s = 0;
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = b.qs[4*i + j];
            g[j] = q & 511;
            s |= tile_spread4(((q >> 9) & 0x5F) | ((q >> 14) & 1) << nibble(5)) << sign_bit(j);
        }
        tile_write(dst + 16*lane + 8*k + 0, (s & 0xFF00003Fu) | g[0] << 6  | g[1] << 15);
        tile_write(dst + 16*lane + 8*k + 4, (s & 0x000FFFC0u) | g[2] << 20 | g[3] << 29 | g[3] >> 3);
        tile_write(dst + 512 + 2*lane + k, b.scales[i]);
        tile_put_factor(dst + 576, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i    = lane % 8;
        const int      k    = r ^ (lane & 1);
        const uint2    q    = tile_slot(w.a, k);
        const uint32_t t    = (q.x & 0xFF00003Fu) | (q.y & 0x000FFFC0u);
        const uint32_t g[4] = { q.x >> 6, q.x >> 15, q.y >> 20, tile_rotr(q.y, 29) };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t s = tile_gather4(t >> sign_bit(j));
            b.qs[4*i + j] = (uint16_t) ((g[j] & 511) | (s & 0x5F) << 9 | ((s >> 7) & 1) << 14);
        }
        b.scales[i] = (uint8_t) (w.sc >> 8*k);
        tile_store_factor(w.d, lane, r, b.d);
    }
};

// The table has 2 bits for each value: 2, 6, 3, 7 in the low half of a nibble, 0, 4, 1, 5 in the high one
template <> struct tile_type<GGML_TYPE_IQ2_S> : tile_iq2<true> {
    typedef block_iq2_s block;
    static constexpr int bytes = 656, np = 3;
    struct raw { uint4 a; uint32_t b, d; };

    static __device__ __forceinline__ uint32_t codes(const int i) {
        const uint2    g = ((const uint2 *) iq2s_grid)[i];
        const uint32_t x = (g.x >> 4) & 0x03030303u;
        const uint32_t y = (g.y >> 4) & 0x03030303u;
        return ((x >> 16 | x << 2) & 0x0F0Fu) | (((y >> 16 | y << 2) & 0x0F0Fu) << 4);
    }
    static __device__ __forceinline__ uint2 line(const int i) {
        return make_uint2(codes(i) | codes(i + 256) << 16, codes(i + 512) | codes(i + 768) << 16);
    }
    static __device__ __forceinline__ uint4 entry(const uint2 & v, const int) { return make_uint4(v.x, v.y, v.x, v.y); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = (lane & 15)*0x08080808u; }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 4*lane;
        o[2] = b + 640 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a = *(const uint4    *) (x + (size_t) o[0]);
        w.b = *(const uint32_t *) (x + (size_t) o[1]);
        w.d = *(const uint32_t *) (x + (size_t) o[2]);
    }
    static __device__ __forceinline__ void order(uint32_t (&u)[8]) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const uint32_t x = u[i];
            const uint32_t y = u[i + 1];
            u[i]     = __byte_perm(x, y, 0x7362);
            u[i + 1] = __byte_perm(x, y, 0x5140);
        }
    }
    // f: entries of 16 values, s: their signs at the bits 2 and 0 of the nibbles
    static __device__ __forceinline__ void values16(const uint32_t f, const uint32_t s, const tile_const & c, uint32_t * v) {
        const uint32_t a = (f & 0x33333333u)        | (s & 0xCCCCCCCCu);
        const uint32_t b = ((f >> 2) & 0x33333333u) | ((s << 2) & 0xCCCCCCCCu);
        v[0] = tile_prmt(c.lo, c.hi, a);
        v[1] = tile_prmt(c.lo, c.hi, b);
        v[2] = tile_prmt(c.lo, c.hi, a >> 16);
        v[3] = tile_prmt(c.lo, c.hi, b >> 16);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2 q = tile_slot(w.a, k);
            // low byte of an address: the lowest bit of the index, the copy, the 2 high bits of the index. High byte: the other 7 bits
            const uint32_t t  = ((k ? w.b >> 2 : w.b) & 0x06060606u) | a.addr;
            const uint32_t lo = (q.x & 0x80808080u) | t;
            const uint32_t hi = q.x & 0x7F7F7F7Fu;
            const uint32_t e0 = tile_look16(table, tile_prmt(lo, hi, 0xCC40));
            const uint32_t e1 = tile_look16(table, tile_prmt(lo, hi, 0xCC51));
            const uint32_t e2 = tile_look16(table, tile_prmt(lo, hi, 0xCC62));
            const uint32_t e3 = tile_look16(table, tile_prmt(lo, hi, 0xCC73));
            values16(__byte_perm(e0, e1, 0x5410), q.y & 0x55555555u,        c, r[k].v + 0);
            values16(__byte_perm(e2, e3, 0x5410), (q.y >> 1) & 0x55555555u, c, r[k].v + 4);
            scales(r[k], tile_factor(d, k), ((k ? w.b >> 20 : w.b >> 4) & 30) | c.odd, ((k ? tile_rotr(w.b, 28) : w.b >> 12) & 30) | c.odd);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int      i  = lane % 8;
        const uint32_t s0 = b.scales[i] & 15;
        const uint32_t s1 = b.scales[i] >> 4;
        uint32_t w0 = 0;
        uint32_t w1 = 0;
        uint32_t t  = k == 0 ? s0 << 5 | s1 << 13 : s0 << 21 | s1 << 29 | s1 >> 3;
        for (int j = 0; j < 4; ++j) {
            const uint32_t g = b.qs[4*i + j];
            const uint32_t s = b.qs[QK_K/8 + 4*i + j];
            w0 |= ((g >> 1) | (g << 7 & 128)) << 8*j;
            w1 |= ((s & 0x55) | ((s >> 1) & 0x55) << 8) << (16*(j % 2) + j/2);
            t  |= ((uint32_t) (b.qh[i] >> 2*j) & 3) << (8*j + 1 + 2*k);
        }
        tile_write(dst + 16*lane + 8*k + 0, w0);
        tile_write(dst + 16*lane + 8*k + 4, w1);
        tile_or<uint32_t>(dst + 512 + 4*lane, t);
        tile_put_factor(dst + 640, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i = lane % 8;
        const int      k = r ^ (lane & 1);
        const uint2    q = tile_slot(w.a, k);
        const uint32_t x = q.y & 0x55555555u;
        const uint32_t y = (q.y >> 1) & 0x55555555u;
        const uint32_t h = (w.b >> (1 + 2*k)) & 0x03030303u;
        const uint32_t t = k ? tile_rotr(w.b, 16) : w.b;
        tile_store(b.qs + 4*i, ((q.x << 1) & 0xFEFEFEFEu) | ((q.x >> 7) & 0x01010101u));
        tile_store(b.qs + QK_K/8 + 4*i, tile_prmt(x | x >> 7, y | y >> 7, 0x6420));
        b.qh[i]     = (uint8_t) (h | h >> 6 | h >> 12 | h >> 18);
        b.scales[i] = (uint8_t) (((t >> 5) & 15) | ((t >> 13) & 15) << 4);
        tile_store_factor(w.d, lane, r, b.d);
    }
};

// The table has 4 values in 4 bytes. The signs of the values 4*j + i are at the bits (j/2) + 4*(j%2) + 8*i
template <> struct tile_type<GGML_TYPE_IQ3_XXS> : tile_base<false> {
    typedef block_iq3_xxs block;
    static constexpr tile_mode mode = TILE_LINES;
    static constexpr int size = 32*1024, bytes = 784, np = 3;
    static constexpr float    dscale = 0.25f;
    struct raw { uint4 a; uint2 s; uint32_t d; };

    static __device__ __forceinline__ uint2 line(const int i) { return make_uint2(iq3xxs_grid[i], iq3xxs_grid[i]); }
    static __device__ __forceinline__ uint4 entry(const uint2 & v, const int) { return tile_same(v.x); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = lane*0x00040004u; }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 8*lane;
        o[2] = b + 768 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a = *(const uint4    *) (x + (size_t) o[0]);
        w.s = *(const uint2    *) (x + (size_t) o[1]);
        w.d = *(const uint32_t *) (x + (size_t) o[2]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2    q = tile_slot(w.a, k);
            const uint32_t t = k ? w.s.y : w.s.x;
            const uint32_t s = tile_even(t);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t p[2];
                tile_addresses(h ? q.y : q.x, a.addr, p);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t g = tile_look(table, j % 2 ? p[j/2] >> 16 : tile_and(p[j/2], 0xFFFF));
                    const int      n = 7 - (2*h + j/2) - 4*(j % 2);
                    const uint32_t v = tile_prmt(n ? s << n : s, 0, 0xBA98); // 255 for a negative value
                    r[k].v[4*h + j] = (g ^ v) + (v & 0x01010101u);
                }
            }
            scales(r[k], tile_factor(d, k), ((t >> 27) & 30) | c.odd, 0);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int      i = lane % 8;
        const uint32_t s = tile_read<uint32_t>(b.qs + QK_K/4 + 4*i);
        uint32_t t = s & 0xF0000000u; // the scale
        for (int g = 0; g < 4; ++g) {
            t |= (tile_spread8(s >> 7*g) | tile_spread8((s >> (7*g + 4)) & 7) << 4) << g;
        }
        tile_write(dst + 16*lane + 8*k + 0, tile_put_indices(tile_read<uint32_t>(b.qs + 8*i)));
        tile_write(dst + 16*lane + 8*k + 4, tile_put_indices(tile_read<uint32_t>(b.qs + 8*i + 4)));
        tile_write(dst + 512 + 8*lane + 4*k, t);
        tile_put_factor(dst + 768, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i = lane % 8;
        const int      k = r ^ (lane & 1);
        const uint2    q = tile_slot(w.a, k);
        const uint32_t t = k ? w.s.y : w.s.x;
        uint32_t s = t & 0xF0000000u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            s |= (tile_gather8(t >> g) | (tile_gather8(t >> (g + 4)) & 7) << 4) << 7*g;
        }
        tile_store(b.qs + 8*i,     tile_get_indices(q.x));
        tile_store(b.qs + 8*i + 4, tile_get_indices(q.y));
        tile_store(b.qs + QK_K/4 + 4*i, s);
        tile_store_factor(w.d, lane, r, b.d);
    }
};

// The table has 4 values in 4 bytes. The signs of the values 4*j + i are at the bits j + 8*i
template <> struct tile_type<GGML_TYPE_IQ3_S> : tile_base<false> {
    typedef block_iq3_s block;
    static constexpr tile_mode mode = TILE_LINES;
    static constexpr int size = 32*1024, bytes = 880, np = 5;
    static constexpr float    dscale = 1.0f;
    struct raw { uint4 a; uint2 s; uint32_t h, sc, d; };

    static __device__ __forceinline__ uint2 line(const int i) { return make_uint2(iq3s_grid[2*i], iq3s_grid[2*i + 1]); }
    static __device__ __forceinline__ uint4 entry(const uint2 & v, const int lane) { return tile_same(lane & 4 ? v.y : v.x); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = (lane & 15)*0x00040004u; }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 8*lane;
        o[2] = b + 768 + 2*lane;
        o[3] = b + 832 + lane;
        o[4] = b + 864 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a  = *(const uint4    *) (x + (size_t) o[0]);
        w.s  = *(const uint2    *) (x + (size_t) o[1]);
        w.h  = *(const uint16_t *) (x + (size_t) o[2]);
        w.sc = *(const uint8_t  *) (x + (size_t) o[3]);
        w.d  = *(const uint32_t *) (x + (size_t) o[4]);
    }
    // the lowest bits of the indices 2*g and 2*g + 1 of slot k are the bits 6 + low and 2 + low of h
    static __host__ __device__ constexpr int low(const int k, const int g) { return 8*k + (g == 0 ? 0 : g == 1 ? 1 : g == 2 ? -1 : -2); }

    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
        const uint32_t h = w.h*0x00100001u;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2    q = tile_slot(w.a, k);
            const uint32_t s = k ? w.s.y : w.s.x;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t p[2];
                tile_addresses(i ? q.y : q.x, a.addr, p);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j % 2 == 0) {
                        const int n = low(k, 2*i + j/2);
                        p[j/2] |= (n > 0 ? h >> n : h << -n) & 0x00400040u;
                    }
                    const uint32_t g = tile_look(table, j % 2 ? p[j/2] >> 16 : tile_and(p[j/2], 0xFFFF));
                    const int      n = 7 - (4*i + j);
                    // the values are odd: -g == ~g | 1
                    r[k].v[4*i + j] = (g ^ tile_prmt(n ? s << n : s, 0, 0xBA98)) | 0x01010101u;
                }
            }
            scales(r[k], tile_factor(d, k), ((k ? w.sc >> 3 : w.sc << 1) & 30) | c.odd, 0);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int      i = lane % 8;
        const uint32_t s = tile_read<uint32_t>(b.signs + 4*i);
        uint32_t t = 0;
        uint32_t h = 0;
        for (int j = 0; j < 8; ++j) {
            h |= (b.qs[8*i + j] & 1u) << ((j % 2 ? 2 : 6) + low(k, j/2));
            t |= tile_spread8(s >> 4*j) << j;
        }
        for (int j = 0; j < 2; ++j) {
            const uint32_t g = tile_read<uint32_t>(b.qs + 8*i + 4*j);
            tile_write(dst + 16*lane + 8*k + 4*j, tile_put_indices(((g >> 1) & 0x7F7F7F7Fu) | tile_spread8(b.qh[i] >> 4*j) << 7));
        }
        tile_write(dst + 512 + 8*lane + 4*k, t);
        tile_or<uint16_t>(dst + 768 + 2*lane, h);
        tile_or<uint8_t>(dst + 832 + lane, ((b.scales[i/2] >> 4*(i % 2)) & 15) << 4*k);
        tile_put_factor(dst + 864, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i  = lane % 8;
        const int      k  = r ^ (lane & 1);
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t h  = w.h >> 8*k;
        const uint32_t e0 = tile_get_indices(q.x);
        const uint32_t e1 = tile_get_indices(q.y);
        const uint32_t h0 = ((h >> 6) & 1) | ((h >> 2) & 1) << 8 | ((h >> 7) & 1) << 16 | ((h >> 3) & 1) << 24;
        const uint32_t h1 = ((h >> 5) & 1) | ((h >> 1) & 1) << 8 | ((h >> 4) & 1) << 16 | (h & 1) << 24;
        const uint32_t t  = k ? w.s.y : w.s.x;
        uint32_t s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s |= tile_gather8(t >> j) << 4*j;
        }
        tile_store(b.qs + 8*i,     ((e0 << 1) & 0xFEFEFEFEu) | h0);
        tile_store(b.qs + 8*i + 4, ((e1 << 1) & 0xFEFEFEFEu) | h1);
        b.qh[i] = (uint8_t) (tile_gather8(e0 >> 7) | tile_gather8(e1 >> 7) << 4);
        tile_store(b.signs + 4*i, s);
        // two lanes have half a byte each
        const uint32_t own   = (w.sc >> 4*k) & 15;
        const uint32_t other = __shfl_xor_sync(0xffffffff, own, 1);
        if (i % 2 == 0) {
            b.scales[i/2] = (uint8_t) (own | other << 4);
        }
        tile_store_factor(w.d, lane, r, b.d);
    }
};

// The table has 0, 1, 2 for -1, 0, 1 in 4 bits each. With the shift the values are -9, -1, 7 and not -7, 1, 9
template <bool split>
struct tile_iq1 : tile_base<split> {
    static constexpr tile_mode mode = TILE_PLAIN;
    static constexpr float     dscale = 0.125f;
    static constexpr uint32_t  lo = 0x000901F9u, hi = 0x0007FFF7u;

    // iq1s_grid_gpu has the values in the order 0, 4, 1, 5, 2, 6, 3, 7
    static __device__ __forceinline__ uint32_t codes(const int i) {
        const uint32_t g = iq1s_grid_gpu[i];
        const uint32_t a = g & 0x0F0F0F0Fu;
        const uint32_t b = (g >> 4) & 0x0F0F0F0Fu;
        const uint32_t x = (a | a >> 4) & 0x00FF00FFu;
        const uint32_t y = (b | b >> 4) & 0x00FF00FFu;
        return ((x | x >> 8) & 0xFFFF) | (y | y >> 8) << 16;
    }
};

// A slot has 32 bits and 16 bits. The indices of 11 bits: at 2 and 13, at 24 with bit 12 of the 16 bits, at bit 1 of the 16 bits. Bit 0 of these is the shift, the bits 13 to 15 are the scale
template <> struct tile_type<GGML_TYPE_IQ1_S> : tile_iq1<false> {
    typedef block_iq1_s block;
    static constexpr int size = 4*NGRID_IQ1S, bytes = 400, np = 3;
    struct raw { uint2 a; uint32_t h, d; };

    static __device__ __forceinline__ uint32_t table(const int i) { return codes(i & (NGRID_IQ1S - 1)); }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 8*lane;
        o[1] = b + 256 + 4*lane;
        o[2] = b + 384 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a = *(const uint2    *) (x + (size_t) o[0]);
        w.h = *(const uint32_t *) (x + (size_t) o[1]);
        w.d = *(const uint32_t *) (x + (size_t) o[2]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q = k ? w.a.y : w.a.x;
            const uint32_t h = k ? w.h >> 16 : w.h;
            const uint32_t e[4] = {
                tile_look(table, q & 0x1FFCu),
                tile_look(table, (q >> 11) & 0x1FFCu),
                tile_look(table, (tile_rotr(q, 22) & 0x0FFCu) | (h & 0x1000u)),
                tile_look(table, (h << 1) & 0x1FFCu),
            };
            const uint32_t v = h & 1 ? c.hi : c.lo;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                r[k].v[2*j + 0] = tile_prmt(v, 0, e[j]);
                r[k].v[2*j + 1] = tile_prmt(v, 0, e[j] >> 16);
            }
            scales(r[k], tile_factor(d, k), ((h >> 12) & 14) | c.odd, 0);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int      i = lane % 8;
        const uint32_t h = b.qh[i];
        uint32_t g[4];
        for (int j = 0; j < 4; ++j) {
            g[j] = b.qs[4*i + j] | ((h >> 3*j) & 7) << 8;
        }
        tile_write(dst + 8*lane + 4*k, g[0] << 2 | g[1] << 13 | g[2] << 24 | ((g[2] >> 8) & 3));
        tile_write(dst + 256 + 4*lane + 2*k, (uint16_t) ((g[2] >> 10) << 12 | g[3] << 1 | h >> 15 | ((h >> 12) & 7) << 13));
        tile_put_factor(dst + 384, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i  = lane % 8;
        const int      k  = r ^ (lane & 1);
        const uint32_t q  = k ? w.a.y : w.a.x;
        const uint32_t h  = k ? w.h >> 16 : w.h & 0xFFFF;
        const uint32_t g0 = (q >> 2) & 2047;
        const uint32_t g1 = (q >> 13) & 2047;
        const uint32_t g2 = q >> 24 | (q & 3) << 8 | ((h >> 12) & 1) << 10;
        const uint32_t g3 = (h >> 1) & 2047;
        tile_store(b.qs + 4*i, (g0 & 255) | (g1 & 255) << 8 | (g2 & 255) << 16 | g3 << 24);
        b.qh[i] = (uint16_t) (g0 >> 8 | (g1 >> 8) << 3 | (g2 >> 8) << 6 | (g3 >> 8) << 9 | (h >> 13) << 12 | (h & 1) << 15);
        tile_store_factor(w.d, lane, r, b.d);
    }
};

// The indices have 12 bits, bit 11 is the shift: at 2 and 14, at 26 with the bits 12 to 15 of the 16 bits, the bits 0 to 11 of these.
// The scales of two slots have 12 bits: 8 in a byte, 4 in a byte for two lanes. The factor is in the high bits of the scales of the usual format
template <> struct tile_type<GGML_TYPE_IQ1_M> : tile_iq1<true> {
    typedef block_iq1_m block;
    static constexpr int size = 8*NGRID_IQ1S, bytes = 448, np = 5;
    struct raw { uint2 a; uint32_t h, sc, sh, d; };

    static __device__ __forceinline__ uint32_t table(const int i) { return codes(i & (NGRID_IQ1S - 1)) | (i & NGRID_IQ1S ? 0x44444444u : 0); }
    static __device__ __forceinline__ void lane(const int lane, tile_lane & a) { a.addr = 8 - 4*(lane & 1); }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 8*lane;
        o[1] = b + 256 + 4*lane;
        o[2] = b + 384 + lane;
        o[3] = b + 416 + lane/2;
        o[4] = b + 432 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a  = *(const uint2    *) (x + (size_t) o[0]);
        w.h  = *(const uint32_t *) (x + (size_t) o[1]);
        w.sc = *(const uint8_t  *) (x + (size_t) o[2]);
        w.sh = *(const uint8_t  *) (x + (size_t) o[3]);
        w.d  = *(const uint32_t *) (x + (size_t) o[4]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char * table, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
        const uint32_t z = w.sc | ((w.sh << a.addr) & 0xF00u);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q = k ? w.a.y : w.a.x;
            const uint32_t e[4] = {
                tile_look(table, q & 0x3FFCu),
                tile_look(table, (q >> 12) & 0x3FFCu),
                tile_look(table, (tile_rotr(q, 24) & 0x03FCu) | ((k ? w.h >> 18 : w.h >> 2) & 0x3C00u)),
                tile_look(table, (k ? w.h >> 14 : w.h << 2) & 0x3FFCu),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                r[k].v[2*j + 0] = tile_prmt(c.lo, c.hi, e[j]);
                r[k].v[2*j + 1] = tile_prmt(c.lo, c.hi, e[j] >> 16);
            }
            scales(r[k], tile_factor(d, k), ((k ? z >> 5 : z << 1) & 14) | c.odd, ((k ? z >> 8 : z >> 2) & 14) | c.odd);
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int i = lane % 8;
        uint16_t sc[4];
        memcpy(sc, b.scales, sizeof(sc)); // 4 times 3 bits, then 4 bits of the factor
        uint32_t g[4];
        for (int j = 0; j < 4; ++j) {
            g[j] = b.qs[4*i + j] | ((uint32_t) (b.qh[2*i + j/2] >> 4*(j % 2)) & 15) << 8;
        }
        const uint32_t z = ((sc[i/2] >> 6*(i % 2)) & 63) << 6*k;
        const uint16_t d = (uint16_t) (sc[0] >> 12 | (sc[1] >> 12) << 4 | (sc[2] >> 12) << 8 | (sc[3] >> 12) << 12);
        tile_write(dst + 8*lane + 4*k, g[0] << 2 | g[1] << 14 | g[2] << 26 | ((g[2] >> 6) & 3));
        tile_write(dst + 256 + 4*lane + 2*k, (uint16_t) (g[3] | (g[2] >> 8) << 12));
        tile_or<uint8_t>(dst + 384 + lane, z & 255);
        tile_or<uint8_t>(dst + 416 + lane/2, (z >> 8) << 4*(lane % 2));
        tile_put_factor(dst + 432, lane, k, &d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i  = lane % 8;
        const int      k  = r ^ (lane & 1);
        const uint32_t q  = k ? w.a.y : w.a.x;
        const uint32_t h  = k ? w.h >> 16 : w.h & 0xFFFF;
        const uint32_t g0 = (q >> 2) & 4095;
        const uint32_t g1 = (q >> 14) & 4095;
        const uint32_t g2 = q >> 26 | (q & 3) << 6 | (h >> 12) << 8;
        const uint32_t g3 = h & 4095;
        tile_store(b.qs + 4*i, (g0 & 255) | (g1 & 255) << 8 | (g2 & 255) << 16 | g3 << 24);
        *(uint16_t *) (b.qh + 2*i) = (uint16_t) (g0 >> 8 | (g1 >> 8) << 4 | (g2 >> 8) << 8 | (g3 >> 8) << 12);
        // two lanes have 6 bits each
        const uint32_t z     = w.sc | ((w.sh >> 4*(lane & 1)) & 15) << 8;
        const uint32_t own   = (z >> 6*k) & 63;
        const uint32_t other = __shfl_xor_sync(0xffffffff, own, 1);
        const uint32_t d     = r ? w.d >> 16 : w.d & 0xFFFF;
        if (i % 2 == 0) {
            ((uint16_t *) b.scales)[i/2] = (uint16_t) (own | other << 6 | ((d >> 2*i) & 15) << 12);
        }
    }
};

// 16 values of 2 bits in a word: value 4*i + n is at bit 2*i of byte n
static __device__ __forceinline__ void tile_values2(const uint2 & w, uint32_t (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = i < 4 ? w.x : w.y;
        v[i] = (i % 4 ? q >> 2*(i % 4) : q) & 0x03030303u;
    }
}

template <> struct tile_type<GGML_TYPE_Q2_0> : tile_base<false, true> {
    typedef block_q2_0 block;
    static constexpr tile_mode mode = TILE_NONE;
    static constexpr int size = 0, bytes = 576, np = 2;
    static constexpr float    dscale = 1.0f;
    struct raw { uint4 a; uint32_t d; };
    static_assert(QK2_0 == 64);

    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 4*(lane/2);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a = *(const uint4    *) (x + (size_t) o[0]);
        w.d = *(const uint32_t *) (x + (size_t) o[1]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char *, const tile_const &, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            tile_values2(tile_slot(w.a, k), r[k].v);
            r[k].s0 = tile_factor(d, k);
            r[k].k0 = r[k].s0*TILE_BIAS_F;
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        for (int j = 0; j < 2; ++j) {
            tile_write(dst + 16*lane + 8*k + 4*j, tile_transpose(tile_read<uint32_t>(b.qs + 8*(lane % 2) + 4*j)));
        }
        tile_put_factor(dst + 512, lane, k, &b.d, 2);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const uint2 q = tile_slot(w.a, r ^ (lane & 1));
        tile_store(b.qs + 8*(lane % 2),     tile_transpose(q.x));
        tile_store(b.qs + 8*(lane % 2) + 4, tile_transpose(q.y));
        tile_store_factor(w.d, lane, r, b.d, 2);
    }
};

// The 2 low bits of the K quants: value n of 128 is in byte n%32 at the bit 2*(n/32), so 4 lanes have a part of each byte. x: 32 values of a lane as in tile_values2
static __device__ __forceinline__ void tile_store_low2(uint8_t * qs, const uint2 & x, const int lane) {
    const int i = lane % 4;
    uint32_t v0 = 0;
    uint32_t v1 = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int      p = i ^ n; // the other lane
        const uint32_t y = __shfl_xor_sync(0xffffffff, ((p & 2 ? x.y : x.x) >> 4*(p & 1)) & 0x0F0F0F0Fu, n);
        v0 |= (y & 0x03030303u) << 2*p;
        v1 |= ((y >> 2) & 0x03030303u) << 2*p;
    }
    tile_store(qs + 8*i,     v0);
    tile_store(qs + 8*i + 4, v1);
}

// 16 bits for the scales of a slot: two scales, two minima
template <> struct tile_type<GGML_TYPE_Q2_K> {
    typedef block_q2_K block;
    static constexpr tile_mode mode = TILE_NONE;
    static constexpr int size = 0, bytes = 672, np = 3;
    static constexpr uint32_t lo = 0, hi = 0;
    struct col { uint32_t u[8]; uint32_t h; float d, su0, su1; };
    struct row { uint32_t v[8]; float s0, s1, k1, m0, m1; };
    struct raw { uint4 a; uint32_t sc; uint2 d; };

    static __device__ __forceinline__ void lane(const int, tile_lane &) {}
    template <typename T>
    static __device__ __forceinline__ void order_col(col & c) {
        c.d = tile_half(c.h);
        int s0 = TILE_BIAS;
        int s1 = TILE_BIAS;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0 = ggml_cuda_dp4a(0x01010101, (int) c.u[i],     s0);
            s1 = ggml_cuda_dp4a(0x01010101, (int) c.u[i + 4], s1);
        }
        c.su0 = c.d*(TILE_BIAS_F - tile_as_float(s0));
        c.su1 = c.d*(TILE_BIAS_F - tile_as_float(s1));
    }
    static __device__ __forceinline__ float product(const row & r, const col & c, const tile_const & k) {
        int t0 = (int) k.bias;
        int t1 = (int) k.bias;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            t0 = ggml_cuda_dp4a((int) r.v[i],     (int) c.u[i],     t0);
            t1 = ggml_cuda_dp4a((int) r.v[i + 4], (int) c.u[i + 4], t1);
        }
        const float s = fmaf(tile_as_float(t0) - TILE_BIAS_F, r.s0, fmaf(tile_as_float(t1), r.s1, -r.k1));
        return fmaf(s, c.d, fmaf(r.m0, c.su0, r.m1*c.su1));
    }
    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 4*lane;
        o[2] = b + 640 + 8*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a  = *(const uint4    *) (x + (size_t) o[0]);
        w.sc = *(const uint32_t *) (x + (size_t) o[1]);
        w.d  = *(const uint2    *) (x + (size_t) o[2]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char *, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d.x, a.bits);
        const uint32_t n = tile_rotr(w.d.y, a.bits);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            tile_values2(tile_slot(w.a, k), r[k].v);
            const float dk = tile_factor(d, k);
            const float nk = tile_factor(n, k);
            const float kd = dk*TILE_BIAS_F;
            const float kn = nk*TILE_BIAS_F;
            const uint32_t s = k ? w.sc >> 16 : w.sc;
            r[k].s0 = fmaf(tile_as_float((s         & 15) | c.bias), dk, -kd);
            r[k].s1 = fmaf(tile_as_float(((s >> 4)  & 15) | c.bias), dk, -kd);
            r[k].m0 = fmaf(tile_as_float(((s >> 8)  & 15) | c.bias), nk, -kn);
            r[k].m1 = fmaf(tile_as_float(((s >> 12) & 15) | c.bias), nk, -kn);
            r[k].k1 = r[k].s1*TILE_BIAS_F;
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int i = lane % 8;
        uint32_t w[2] = { 0, 0 };
        for (int v = 0; v < 8; ++v) {
            w[v/4] |= ((tile_read<uint32_t>(b.qs + 32*(i/4) + 4*v) >> 2*(i % 4)) & 0x03030303u) << 2*(v % 4);
        }
        const uint32_t s0 = b.scales[2*i];
        const uint32_t s1 = b.scales[2*i + 1];
        tile_write(dst + 16*lane + 8*k, w);
        tile_write(dst + 512 + 4*lane + 2*k, (uint16_t) ((s0 & 15) | (s1 & 15) << 4 | (s0 >> 4) << 8 | (s1 >> 4) << 12));
        memcpy(dst + 640 + 8*(lane/8) + 2*(k ^ (lane & 1)),     &b.dm.x, 2);
        memcpy(dst + 640 + 8*(lane/8) + 2*(k ^ (lane & 1)) + 4, &b.dm.y, 2);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i = lane % 8;
        const int      k = r ^ (lane & 1);
        const uint32_t s = k ? w.sc >> 16 : w.sc;
        *(uint16_t *) (b.scales + 2*i) = (uint16_t) ((s & 0xF00Fu) | ((s >> 4) & 0x00F0u) | ((s << 4) & 0x0F00u));
        tile_store_low2(b.qs + 32*(i/4), tile_slot(w.a, k), lane);
        tile_store_factor(w.d.x, lane, r, b.dm.x);
        tile_store_factor(w.d.y, lane, r, b.dm.y);
    }
};

// 3 bits of a value: the 2 low bits and then the high bit upside down, at the top of a signed byte this is 32 times the value.
// Each byte of 3 words has two of them at the bits 5 and 2. The last two of 8 are in the rest: 2 bits at 0 of the words 0 and 1, the lowest ones at the bits 0 and 1 of word 2
template <> struct tile_type<GGML_TYPE_Q3_K> : tile_base<true> {
    typedef block_q3_K block;
    static constexpr tile_mode mode = TILE_NONE;
    static constexpr int size = 0, bytes = 880, np = 5;
    static constexpr float    dscale = 1.0f/(32*256);
    struct raw { uint4 a; uint2 b; uint32_t s0, s1, d; };

    static __device__ __forceinline__ void start(const uint32_t b, const int lane, uint32_t (&o)[np]) {
        o[0] = b + 16*lane;
        o[1] = b + 512 + 8*lane;
        o[2] = b + 768 + 2*lane;
        o[3] = b + 832 + lane;
        o[4] = b + 864 + 4*(lane/8);
    }
    static __device__ __forceinline__ void fetch(const char * x, const uint32_t (&o)[np], raw & w) {
        w.a  = *(const uint4    *) (x + (size_t) o[0]);
        w.b  = *(const uint2    *) (x + (size_t) o[1]);
        w.s0 = *(const uint16_t *) (x + (size_t) o[2]);
        w.s1 = *(const uint8_t  *) (x + (size_t) o[3]);
        w.d  = *(const uint32_t *) (x + (size_t) o[4]);
    }
    static __device__ __forceinline__ void decode(const raw & w, const tile_lane & a, const char *, const tile_const & c, row (&r)[2]) {
        const uint32_t d = tile_rotr(w.d, a.bits);
        const uint32_t s = w.s0 | w.s1 << 16; // 4 times 6 bits
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2    q  = tile_slot(w.a, k);
            const uint32_t q2 = k ? w.b.y : w.b.x;
            r[k].v[0] = q.x & 0xE0E0E0E0u;
            r[k].v[1] = (q.x << 3) & 0xE0E0E0E0u;
            r[k].v[2] = q.y & 0xE0E0E0E0u;
            r[k].v[3] = (q.y << 3) & 0xE0E0E0E0u;
            r[k].v[4] = q2 & 0xE0E0E0E0u;
            r[k].v[5] = (q2 << 3) & 0xE0E0E0E0u;
            r[k].v[6] = ((q.x << 6) & 0xC0C0C0C0u) | ((q2 << 5) & 0x20202020u);
            r[k].v[7] = ((q.y << 6) & 0xC0C0C0C0u) | ((q2 << 4) & 0x20202020u);
            // 256 times the scale, minus 32 of it: the product with d is exact
            const float dk = tile_factor(d, k);
            const float kd = dk*(TILE_BIAS_F + 256*32.0f);
            r[k].s0 = fmaf(tile_as_float(((k ? s >> 4  : s << 8) & 0x3F00u) | c.bias), dk, -kd);
            r[k].s1 = fmaf(tile_as_float(((k ? s >> 10 : s << 2) & 0x3F00u) | c.bias), dk, -kd);
            r[k].k1 = r[k].s1*TILE_BIAS_F;
        }
    }
    static void pack(const block & b, const int lane, const int k, char * dst) {
        const int i = lane % 8;
        uint32_t w[3] = { 0, 0, 0 };
        for (int v = 0; v < 8; ++v) {
            // the 3 bits of 4 values as bytes
            const uint32_t lo = (tile_read<uint32_t>(b.qs + 32*(i/4) + 4*v) >> 2*(i % 4)) & 0x03030303u;
            const uint32_t q  = lo | ((~tile_read<uint32_t>(b.hmask + 4*v) >> i) & 0x01010101u) << 2;
            if (v < 6) {
                w[v/2] |= q << (v % 2 ? 2 : 5);
            } else {
                w[v - 6] |= (q >> 1) & 0x03030303u;
                w[2]     |= (q & 0x01010101u) << (v - 6);
            }
        }
        uint32_t s = 0;
        for (int j = 2*i; j < 2*i + 2; ++j) {
            const uint32_t lo = (b.scales[j % 8] >> 4*(j/8)) & 15;
            const uint32_t hi = (b.scales[8 + j % 4] >> 2*(j/4)) & 3;
            s |= (lo | hi << 4) << 6*(2*k + j % 2);
        }
        tile_write(dst + 16*lane + 8*k + 0, w[0]);
        tile_write(dst + 16*lane + 8*k + 4, w[1]);
        tile_write(dst + 512 + 8*lane + 4*k, w[2]);
        tile_or<uint16_t>(dst + 768 + 2*lane, s & 0xFFFF);
        tile_or<uint8_t>(dst + 832 + lane, s >> 16);
        tile_put_factor(dst + 864, lane, k, &b.d);
    }
    static __device__ __forceinline__ void unpack(const raw & w, const int lane, const int r, block & b) {
        const int      i  = lane % 8;
        const int      k  = r ^ (lane & 1);
        const uint2    q  = tile_slot(w.a, k);
        const uint32_t q2 = k ? w.b.y : w.b.x;
        // the 3 bits of the values 4*v to 4*v + 3 as bytes
        const uint32_t e[8] = {
            (q.x >> 5) & 0x07070707u, (q.x >> 2) & 0x07070707u, (q.y >> 5) & 0x07070707u, (q.y >> 2) & 0x07070707u,
            (q2 >> 5) & 0x07070707u, (q2 >> 2) & 0x07070707u,
            ((q.x << 1) & 0x06060606u) | (q2 & 0x01010101u), ((q.y << 1) & 0x06060606u) | ((q2 >> 1) & 0x01010101u),
        };
        uint32_t x0 = 0;
        uint32_t x1 = 0;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            x0 |= (e[v]     & 0x03030303u) << 2*v;
            x1 |= (e[v + 4] & 0x03030303u) << 2*v;
        }
        tile_store_low2(b.qs + 32*(i/4), make_uint2(x0, x1), lane);

        // byte n of hmask has the high bits of the values n of 8 lanes, a lane collects 4 bytes
        uint32_t h = 0;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int      p  = i ^ n; // the other lane, it needs the values 4*p to 4*p + 3
            const uint32_t y0 = p & 4 ? e[4] : e[0];
            const uint32_t y1 = p & 4 ? e[5] : e[1];
            const uint32_t y2 = p & 4 ? e[6] : e[2];
            const uint32_t y3 = p & 4 ? e[7] : e[3];
            const uint32_t y  = p & 2 ? (p & 1 ? y3 : y2) : (p & 1 ? y1 : y0);
            h |= __shfl_xor_sync(0xffffffff, (~y >> 2) & 0x01010101u, n) << p;
        }
        tile_store(b.hmask + 4*i, h);

        // two scales of 6 bits: the 4 low bits of 16 scales, then the 2 high bits
        const uint32_t s     = ((w.s0 | w.s1 << 16) >> 12*k) & 4095;
        const uint32_t own   = (s & 15) | ((s >> 6) & 15) << 8;
        const uint32_t other = __shfl_xor_sync(0xffffffff, own, 4);
        if (i < 4) {
            *(uint16_t *) (b.scales + 2*i) = (uint16_t) (own | other << 4);
        }
        uint32_t c = (((s >> 4) & 3) | ((s >> 10) & 3) << 8) << 2*(i/2);
        c |= __shfl_xor_sync(0xffffffff, c, 2);
        c |= __shfl_xor_sync(0xffffffff, c, 4);
        if (i < 2) {
            *(uint16_t *) (b.scales + 8 + 2*i) = (uint16_t) c;
        }
        tile_store_factor(w.d, lane, r, b.d);
    }
};

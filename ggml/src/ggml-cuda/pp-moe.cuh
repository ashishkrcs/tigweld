#pragma once

// Matmuls with the experts (MUL_MAT_ID) for the large batches of a prompt, weights Q2_0, Q2_K and Q3_K.
// The columns are sorted by expert. A warp owns nrg*8 rows x ncg*8 columns of one expert and decodes its rows to int8 in registers.
// The int8 values and scales are the ones of mmq-load-tiles.cuh, so the results are the same.
//
// Order of K in the MMA: for each 32 values the lane k of a group of 4 lanes holds the words 2*k and 2*k + 1 (4 values each).
// This way a lane needs only one of the two scales that the K-quants have for 32 values.

#include "pp-conv.cuh"
#include "pp-mm.cuh"

constexpr int PP_MOE_THREADS = 512;

struct pp_moe_tile {
    int expert; // < 0: skipped slots, their result is 0
    int first;  // place of the first column, a multiple of 8
    int count;
    int pad;
};

// n_distinct: how many different experts the slots can have at most
static inline int pp_moe_n_tiles(const int64_t n_slots, const int64_t n_distinct, const int tile) {
    return n_slots/tile + n_distinct + 1;
}

static inline int64_t pp_moe_n_places(const int64_t n_slots, const int64_t n_distinct) {
    return n_slots + 8*(n_distinct + 1);
}

// sorts the slots (token*n_used + k) by expert, every expert starts at a multiple of 8 places. The order inside of an expert is not fixed
// cols: place -> slot, places: slot -> place
// pool: the experts are the positions of a cache, too many for the shared memory. Their counters are in mem, 2*(n_experts + 1) values
template <bool pool>
__global__ void __launch_bounds__(PP_MOE_THREADS, 1) pp_moe_sort_kernel(
        const int32_t * __restrict__ ids, int32_t * __restrict__ cols, int32_t * __restrict__ places, pp_moe_tile * __restrict__ tiles, int * mem,
        const int64_t s1, const int n_used, const int n_slots, const int n_experts, const int tile, const int n_tiles) {
    extern __shared__ int pp_moe_sh[];
    const int n   = n_experts + 1; // the last one takes the skipped slots
    int *     cnt = pool ? mem     : pp_moe_sh;
    int *     pos = pool ? mem + n : pp_moe_sh + n;
    uint32_t * sum = (uint32_t *) pp_moe_sh + (pool ? 0 : 2*n); // 2 x [PP_MOE_THREADS]
    const int me  = threadIdx.y*32 + threadIdx.x;

    for (int e = me; e < n; e += PP_MOE_THREADS) {
        cnt[e] = 0;
    }
    __syncthreads();

    for (int i = me; i < n_slots; i += PP_MOE_THREADS) {
        const int id = ids[(i/n_used)*s1 + i % n_used];
        atomicAdd(&cnt[id < 0 ? n_experts : id], 1);
    }
    __syncthreads();

    // prefix sums over the experts of this thread, then over the threads. Low half: groups of 8 places, high half: tiles
    // the order of the experts is free: in a pool the lanes of a warp read neighbours
    const int per = (n + PP_MOE_THREADS - 1)/PP_MOE_THREADS;
    const int e0  = pool ? me : min(me*per, n);
    const int e1  = pool ? n  : min(e0 + per, n);
    const int es  = pool ? PP_MOE_THREADS : 1;
    uint32_t mine = 0;
    for (int e = e0; e < e1; e += es) {
        mine += (uint32_t) ((cnt[e] + 7) >> 3) + ((uint32_t) ((cnt[e] + tile - 1)/tile) << 16);
    }
    uint32_t v = mine;
    sum[me] = v;
    __syncthreads();
    int cur = 0;
#pragma unroll
    for (int o = 1; o < PP_MOE_THREADS; o *= 2) {
        if (me >= o) {
            v += sum[cur*PP_MOE_THREADS + me - o];
        }
        cur ^= 1;
        sum[cur*PP_MOE_THREADS + me] = v;
        __syncthreads();
    }
    const int n_all = sum[cur*PP_MOE_THREADS + PP_MOE_THREADS - 1] >> 16;

    int p = ((v - mine) & 0xFFFFu)*8;
    int t = (v - mine) >> 16;
    for (int e = e0; e < e1; e += es) {
        const int c = cnt[e];
        if (pool && c == 0) {
            continue;
        }
        pos[e] = p;
        for (int i = 0; i < c; i += tile) {
            pp_moe_tile r;
            r.expert = e < n_experts ? e : -1;
            r.first  = p + i;
            r.count  = min(tile, c - i);
            r.pad    = 0;
            tiles[t++] = r;
        }
        p += (c + 7) & ~7;
    }
    __syncthreads();

    for (int i = n_all + me; i < n_tiles; i += PP_MOE_THREADS) {
        pp_moe_tile r;
        r.expert = -1;
        r.first  = 0;
        r.count  = 0;
        r.pad    = 0;
        tiles[i] = r;
    }

    for (int i = me; i < n_slots; i += PP_MOE_THREADS) {
        const int id = ids[(i/n_used)*s1 + i % n_used];
        const int q  = atomicAdd(&pos[id < 0 ? n_experts : id], 1);
        cols[q]   = i;
        places[i] = q;
    }
}

// activations -> int8 for pp_moe_kernel, same values and scales as quantize_mmq_q8_1. One warp per column and 128 values of K
// glu: the activations are silu(x)*u. swap: the middle bytes of a word change their places (Q2_K). 1 << dup slots share a column
// y: [nk] bytes per column, words in the order [64 values][lane of the MMA][32 values][word]
// s: the scales in the order of the places, [8 places][64 values][lane of the MMA][32 values][place]
template <bool glu>
__global__ void pp_moe_quantize_kernel(
        const float * __restrict__ x, const float * __restrict__ u, const int32_t * __restrict__ places, uint8_t * __restrict__ y, float * __restrict__ s,
        const int64_t sx, const int nk, const int dup, const bool swap) {
    const int lane = threadIdx.x;
    const int k    = blockIdx.x*blockDim.y + threadIdx.y;
    const int col  = blockIdx.y;
    if (k*128 >= nk) {
        return;
    }

    float4 v = *(const float4 *) (x + (int64_t) col*sx + k*128 + lane*4);
    if (glu) {
        const float4 g = *(const float4 *) (u + (int64_t) col*sx + k*128 + lane*4);
        v.x = pp_silu(v.x)*g.x;
        v.y = pp_silu(v.y)*g.y;
        v.z = pp_silu(v.z)*g.z;
        v.w = pp_silu(v.w)*g.w;
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float d_inv = 127.0f / amax;
    const int q0 = (int8_t) roundf(v.x*d_inv);
    const int q1 = (int8_t) roundf(v.y*d_inv);
    const int q2 = (int8_t) roundf(v.z*d_inv);
    const int q3 = (int8_t) roundf(v.w*d_inv);
    const float d = 1.0f / d_inv;

    const int b = lane >> 3; // 32 values
    const int w = lane & 7;  // word

    const uint32_t mid = swap ? ((q2 & 0xFF) << 8) | ((q1 & 0xFF) << 16) : ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16);
    *(uint32_t *) (y + (int64_t) col*nk + k*128 + (b >> 1)*64 + (w >> 1)*16 + (b & 1)*8 + (w & 1)*4) = (q0 & 0xFF) | mid | ((uint32_t) (q3 & 0xFF) << 24);

    if (w < (1 << dup)) {
        const int p = places[(col << dup) + w];
        s[(int64_t) (p >> 3)*(nk/4) + (k*2 + (b >> 1))*16 + ((p & 7) >> 1)*4 + (b & 1)*2 + (p & 1)] = d;
    }
}

//
// decoders. step(k): the int8 words of the values 64*k .. 64*k + 63 for the row li of each group of 8 rows, a[..][0..1] and a[..][2..3]: the two parts of 32 values,
// da: scales of these parts, nm: -PP_SUM_BIAS_F*da. The steps must come in order
//

// block_q2_0: 64 values, d, then the values q in 2 bits, w = d*(q - 1)
template <int nrg>
struct pp_dec_q2_0 {
    static constexpr int  NRG   = nrg;
    static constexpr int  BYTES = 4*18; // for 256 values
    static constexpr bool SWAP  = false;

    static __device__ __forceinline__ uint32_t word(const uint32_t v) {
        const uint32_t t = (v*0x1001u) & 0x000F000Fu;
        return (((t*0x41u) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u;
    }

    __device__ __forceinline__ void step(const uint8_t * x, const int64_t rs8, const int k, const int lane, uint32_t (&a)[nrg][4], float (&da)[nrg][2], float (&nm)[nrg][2]) {
        const int lk = lane & 3;
        x += k*18;
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            const uint8_t * p = x + r*rs8;
            const uint32_t v0 = *(const uint16_t *) (p + 2 + lk*2);
            const uint32_t v1 = *(const uint16_t *) (p + 10 + lk*2);
            a[r][0] = word(v0 & 0xFFu);
            a[r][1] = word(v0 >> 8);
            a[r][2] = word(v1 & 0xFFu);
            a[r][3] = word(v1 >> 8);
            da[r][0] = da[r][1] = pp_half(*(const uint16_t *) p);
            nm[r][0] = nm[r][1] = __fmul_rn(da[r][0], -PP_SUM_BIAS_F);
        }
    }
};

// block_q3_K: 256 values, w = d*sc*(q - 4), sc is a 6 bit scale for 16 values. The int8 values are sc*(4 - q), their scale is -d
template <int nrg>
struct pp_dec_q3_k {
    static constexpr int  NRG   = nrg;
    static constexpr int  BYTES = 110;
    static constexpr bool SWAP  = false;

    uint32_t hm[nrg][2]; // high bits of q for 256 values, word 0 and 1 of this lane
    uint32_t qs[nrg][2]; // low bits of q for 128 values
    uint32_t sc[nrg][2]; // the scales of this lane, one byte for each 32 values
    float    d[nrg];

    // every second block starts 2 bytes behind a word
    template <bool odd>
    static __device__ __forceinline__ void load2(const uint8_t * p, uint32_t (&v)[2]) {
        if (odd) {
            const uint32_t w0 = pp_ld32(p - 2);
            const uint32_t w1 = pp_ld32(p + 2);
            const uint32_t w2 = pp_ld32(p + 6);
            v[0] = __funnelshift_r(w0, w1, 16);
            v[1] = __funnelshift_r(w1, w2, 16);
        } else {
            v[0] = pp_ld32(p);
            v[1] = pp_ld32(p + 4);
        }
    }

    template <bool odd>
    __device__ __forceinline__ void load_qs(const uint8_t * x, const int64_t rs8, const int half, const int lk) {
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            load2<odd>(x + r*rs8 + 32 + half*32 + lk*8, qs[r]);
        }
    }

    template <bool odd>
    __device__ __forceinline__ void load_block(const uint8_t * x, const int64_t rs8, const int lk) {
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            const uint8_t * p = x + r*rs8;
            load2<odd>(p + lk*8, hm[r]);

            uint32_t s0, s1, s2, h;
            if (odd) {
                const uint32_t w0 = pp_ld32(p +  94);
                const uint32_t w1 = pp_ld32(p +  98);
                const uint32_t w2 = pp_ld32(p + 102);
                const uint32_t w3 = pp_ld32(p + 106);
                s0 = __funnelshift_r(w0, w1, 16);
                s1 = __funnelshift_r(w1, w2, 16);
                s2 = __funnelshift_r(w2, w3, 16);
                h  = w3 >> 16;
            } else {
                s0 = pp_ld32(p +  96);
                s1 = pp_ld32(p + 100);
                s2 = pp_ld32(p + 104);
                h  = pp_ld32(p + 108) & 0xFFFFu;
            }
            d[r] = -pp_half(h);

            // scale i: 4 low bits in the nibble i/8 of the byte i%8, 2 high bits at 2*(i/4) of the byte 8 + i%4. This lane needs i = 2*b + (lk >> 1), b = 0..7
            const uint32_t lo = __byte_perm(s0, s1, lk >> 1 ? 0x7531 : 0x6420);
            const uint32_t hi = __byte_perm(s2, s2, lk >> 1 ? 0x3131 : 0x2020);
            sc[r][0] = ( lo       & 0x0F0F0F0Fu) | ((hi << 4) & 0x00003030u) | ((hi << 2) & 0x30300000u);
            sc[r][1] = ((lo >> 4) & 0x0F0F0F0Fu) | ( hi       & 0x00003030u) | ((hi >> 2) & 0x30300000u);
        }
    }

    __device__ __forceinline__ void step(const uint8_t * x, const int64_t rs8, const int k, const int lane, uint32_t (&a)[nrg][4], float (&da)[nrg][2], float (&nm)[nrg][2]) {
        const int lk = lane & 3;
        const int i  = k & 3;
        x += (k >> 2)*BYTES;
        if ((k >> 2) & 1) {
            if (i == 0) {
                load_block<true>(x, rs8, lk);
            }
            if ((i & 1) == 0) {
                load_qs<true>(x, rs8, i >> 1, lk);
            }
        } else {
            if (i == 0) {
                load_block<false>(x, rs8, lk);
            }
            if ((i & 1) == 0) {
                load_qs<false>(x, rs8, i >> 1, lk);
            }
        }
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            const uint32_t sr = (i >> 1) ? sc[r][1] : sc[r][0];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int      b = (i & 1)*2 + j; // part of 32 values in the half
                const int      s = (int) ((sr >> 8*b) & 0x3Fu) - 32;
                const uint32_t c = 0x04040404u*(uint32_t) s + 0x80808080u;
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    // 4 values of 3 bits, then 4 products that do not leave their bytes: sc*(4 - q) + 128 is in 0..252
                    const uint32_t q = ((qs[r][w] >> 2*b) & 0x03030303u) | (__funnelshift_r(hm[r][w], hm[r][w], (i*2 + j + 30) & 31) & 0x04040404u);
                    a[r][j*2 + w] = (c - q*(uint32_t) s) ^ 0x80808080u;
                }
                da[r][j] = d[r];
                nm[r][j] = __fmul_rn(d[r], -PP_SUM_BIAS_F);
            }
        }
    }
};

// block_q2_K: 256 values, w = d*(sc & 15)*q - dmin*(sc >> 4), sc: one byte for 16 values. The values are quantized again with one scale 2^e for 32 values
template <int nrg>
struct pp_dec_q2_k {
    static constexpr int  NRG   = nrg;
    static constexpr int  BYTES = 84;
    static constexpr bool SWAP  = true;

    // the bytes q of t (values 0..3) of the table lut, in the order 0, 2, 1, 3
    static __device__ __forceinline__ uint32_t lookup(const uint32_t lut, const uint32_t t) {
        uint32_t v;
        const uint32_t sel = (t*0x1001u) >> 12;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(lut), "r"(0), "r"(sel));
        return v;
    }

    __device__ __forceinline__ void step(const uint8_t * x, const int64_t rs8, const int k, const int lane, uint32_t (&a)[nrg][4], float (&da)[nrg][2], float (&nm)[nrg][2]) {
        const int lk = lane & 3;
        const int i  = k & 3;
        x += (k >> 2)*BYTES;
#pragma unroll
        for (int r = 0; r < nrg; ++r) {
            const uint8_t * p  = x + r*rs8;
            const uint32_t  q0 = pp_ld32(p + 16 + (i >> 1)*32 + lk*8);
            const uint32_t  q1 = pp_ld32(p + 16 + (i >> 1)*32 + lk*8 + 4);

            // the lanes lk and lk ^ 1 need the same two tables, each lane makes one of them. The lane lk ^ 2 has the other 16 values with the same scale
            const uint32_t s  = p[i*4 + (lk & 1)*2 + (lk >> 1)];
            const uint32_t dm = pp_ld32(p + 80);
            const float    d0 = pp_half(dm & 0xFFFFu);
            const float    d1 = pp_half(dm >> 16);
            // d*float(s): the bits are 2^23 + s
            const float    ds = __fmaf_rn(d0, __uint_as_float((s & 0x0Fu) | 0x4B000000u), __fmul_rn(d0, -8388608.0f));
            const float    ms = __fmaf_rn(d1, __uint_as_float((s >> 4)    | 0x4B000000u), __fmul_rn(d1, -8388608.0f));
            float amax = fmaxf(fabsf(ms), fabsf(__fmaf_rn(3.0f, ds, -ms)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

            const uint32_t e   = __float_as_uint(__fmul_rn(amax, 128.0f/127.0f)) & 0x7F800000u;
            const float    dq8 = amax != 0.0f ? __uint_as_float(e - (6u << 23)) : 0.0f;
            const float    id  = amax != 0.0f ? __uint_as_float((268u << 23) - e) : 0.0f;

            // the table in 8.8 fixed point: t0 + q*dt, rounded to integers by the addition of 1.5*2^23
            const uint32_t t0  = __float_as_uint(__fmaf_rn(-ms, id, PP_SUM_BIAS_F)) - PP_SUM_BIAS_I + 128u + 0x8000u;
            const uint32_t dt  = __float_as_uint(__fmaf_rn( ds, id, PP_SUM_BIAS_F)) - PP_SUM_BIAS_I;
            const uint32_t t01 = t0*0x10001u + (dt << 16);
            const uint32_t t23 = dt*0x20002u + t01;
            const uint32_t lut = __byte_perm(t01, t23, 0x7531) ^ 0x80808080u;

            const uint32_t lut_o = __shfl_xor_sync(0xFFFFFFFFu, lut, 1);
            const float    dq8_o = __shfl_xor_sync(0xFFFFFFFFu, dq8, 1);
            const uint32_t l0 = lk & 1 ? lut_o : lut;
            const uint32_t l1 = lk & 1 ? lut : lut_o;
            da[r][0] = lk & 1 ? dq8_o : dq8;
            da[r][1] = lk & 1 ? dq8 : dq8_o;
            nm[r][0] = __fmul_rn(da[r][0], -PP_SUM_BIAS_F);
            nm[r][1] = __fmul_rn(da[r][1], -PP_SUM_BIAS_F);

            const int sh = (i & 1)*4;
            a[r][0] = lookup(l0, (q0 >> sh)       & 0x03030303u);
            a[r][1] = lookup(l0, (q1 >> sh)       & 0x03030303u);
            a[r][2] = lookup(l1, (q0 >> (sh + 2)) & 0x03030303u);
            a[r][3] = lookup(l1, (q1 >> (sh + 2)) & 0x03030303u);
        }
    }
};

struct pp_moe_args {
    const uint8_t *     x;      // the experts
    const uint8_t *     y;      // pp_moe_quantize_kernel
    const float *       s;
    const int32_t *     cols;   // pp_moe_sort_kernel
    const pp_moe_tile * tiles;
    float *             dst;    // [n_rows] for each slot
    int64_t             xs;     // bytes per expert
    int                 rs;     // bytes per row
    int                 nk;
    int                 n_rows;
    int                 dup;    // 1 << dup slots share a column of y
};

// nw warps per block, they share the columns. nb: blocks per SM that must fit into the registers. tmode: see pp_touch, dist: how many blocks of 256 values it runs ahead
template <typename dec_t, int ncg, int nw, int nb, int tmode, int dist>
__global__ void __launch_bounds__(32*nw, nb) pp_moe_kernel(const pp_moe_args a) {
    constexpr int nrg = dec_t::NRG;

    const int lane = threadIdx.x;
    const int li   = lane >> 2;
    const int lk   = lane & 3;
    const int row0 = (blockIdx.x*nw + threadIdx.y)*nrg*8;

    const pp_moe_tile t = a.tiles[blockIdx.y];
    if (t.count == 0) {
        return;
    }
    if (t.expert < 0) {
        for (int p = 0; p < t.count; ++p) {
            float * d = a.dst + (int64_t) a.cols[t.first + p]*a.n_rows + row0 + lane;
#pragma unroll
            for (int r = 0; r < nrg*8; r += 32) {
                d[r] = 0.0f;
            }
        }
        return;
    }
    const int nc  = (t.count + 7) >> 3; // groups of 8 columns in this tile
    const int n64 = a.nk/64;

    uint32_t col[ncg];
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int p = c*8 + li;
        col[c] = (uint32_t) a.cols[t.first + (p < t.count ? p : 0)] >> a.dup;
    }

    float s[nrg][ncg][2];
    pp_mm_zero(s);

    const int64_t   rs  = a.rs;
    const uint8_t * xe  = a.x + (int64_t) t.expert*a.xs + row0*rs;
    const uint8_t * xr  = xe + li*rs;
    const uint8_t * yk  = a.y + lk*16;
    const float *   st  = a.s + (int64_t) (t.first >> 3)*(a.nk/4);
    const float4 *  sk  = (const float4 *) st + lk;
    const int       sg  = a.nk/16;
    const int       m   = PP_SUM_BIAS_I;

    dec_t dec;
    pp_touch<tmode> touch;
    uint32_t acc = 0;

    for (int k = 0; k < n64; ++k) {
        if (tmode > 0 && (k & 3) == 0 && k + 4*dist < n64) {
            const int     ka = k + 4*dist;
            const int     hw = threadIdx.y & 1;
            // each warp its own rows
#pragma unroll
            for (int r = 0; r < nrg*8; r += 32) {
#pragma unroll
                for (int o = 0; o < dec_t::BYTES; o += 32) {
                    touch(xe + (r + lane)*rs + (((ka >> 2)*dec_t::BYTES + o) & ~3), acc);
                }
            }
            // the warps of a block share the columns, 256 bytes for each one
            static_assert(nw % 2 == 0, "two warps touch the two halves");
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                if (c % (nw/2) == (threadIdx.y >> 1) && c < nc) {
                    touch(a.y + (uint64_t) col[c]*(uint32_t) a.nk + ka*64 + (hw*4 + lk)*32, acc);
                }
            }
            if (threadIdx.y < 2 && li < nc) {
                touch((const uint8_t *) (st + li*(a.nk/4) + ka*16) + (hw*4 + lk)*32, acc);
            }
        }

        uint32_t w[nrg][4];
        float    da[nrg][2];
        float    nm[nrg][2];
        dec.step(xr, 8*rs, k, lane, w, da, nm);

#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            if (c >= nc) {
                break;
            }
            const int4   b = *(const int4 *) (yk + (uint64_t) col[c]*(uint32_t) a.nk);
            const float4 d = sk[c*sg];
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                int h0, h1, e0, e1;
                pp_mma_s8(h0, h1, w[r][0], b.x, m, m);
                pp_mma_s8(e0, e1, w[r][1], b.y, h0, h1);
                // same rounding as sum += float(c)*da*db, the bias of the product is exact because da has 11 bits
                s[r][c][0] = __fmaf_rn(__fmaf_rn(__int_as_float(e0), da[r][0], nm[r][0]), d.x, s[r][c][0]);
                s[r][c][1] = __fmaf_rn(__fmaf_rn(__int_as_float(e1), da[r][0], nm[r][0]), d.y, s[r][c][1]);
            }
#pragma unroll
            for (int r = 0; r < nrg; ++r) {
                int h0, h1, e0, e1;
                pp_mma_s8(h0, h1, w[r][2], b.z, m, m);
                pp_mma_s8(e0, e1, w[r][3], b.w, h0, h1);
                s[r][c][0] = __fmaf_rn(__fmaf_rn(__int_as_float(e0), da[r][1], nm[r][1]), d.z, s[r][c][0]);
                s[r][c][1] = __fmaf_rn(__fmaf_rn(__int_as_float(e1), da[r][1], nm[r][1]), d.w, s[r][c][1]);
            }
        }
        yk += 64;
        sk += 4;
    }

    float * d = a.dst + row0 + li;
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        if (c >= nc) {
            break;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = c*8 + lk*2 + i;
            if (p < t.count) {
                float * o = d + (int64_t) a.cols[t.first + p]*a.n_rows;
#pragma unroll
                for (int r = 0; r < nrg; ++r) {
                    o[r*8] = s[r][c][i];
                }
            }
        }
    }

    // keeps the touch loads alive. When it is true it stores a value that is already there
    if (tmode == 2 && acc == 0x9E3779B9u && lk*2 < t.count) {
        d[(int64_t) a.cols[t.first + lk*2]*a.n_rows] = s[0][0][0];
    }
}

static inline size_t pp_moe_y_size(const int64_t nk, const int64_t n_cols) {
    return nk*n_cols;
}

// floats
static inline size_t pp_moe_s_size(const int64_t nk, const int64_t n_slots, const int64_t n_distinct) {
    return pp_moe_n_places(n_slots, n_distinct)/8*(nk/4);
}

// n_experts: the ids are below, n_tiles: pp_moe_n_tiles, mem: see pp_moe_sort_kernel, nullptr: the counters are in the shared memory
static inline void pp_moe_sort_launch(const int32_t * ids, const int64_t s1, int32_t * cols, int32_t * places, pp_moe_tile * tiles,
        const int n_used, const int64_t n_slots, const int n_experts, const int tile, const int n_tiles, cudaStream_t stream, int * mem = nullptr) {
    const size_t shmem = ((mem ? 0 : 2*(n_experts + 1)) + 2*PP_MOE_THREADS)*sizeof(int);
    const dim3   block(32, PP_MOE_THREADS/32);
    if (mem) {
        pp_moe_sort_kernel<true ><<<1, block, shmem, stream>>>(ids, cols, places, tiles, mem, s1, n_used, n_slots, n_experts, tile, n_tiles);
    } else {
        pp_moe_sort_kernel<false><<<1, block, shmem, stream>>>(ids, cols, places, tiles, mem, s1, n_used, n_slots, n_experts, tile, n_tiles);
    }
}

// u != nullptr: the activations are silu(x)*u
static inline void pp_moe_quantize_launch(const float * x, const float * u, const int64_t sx, const int32_t * places, uint8_t * y, float * s,
        const int nk, const int64_t n_cols, const int dup, const bool swap, cudaStream_t stream) {
    const int nw = nk/128 < 8 ? nk/128 : 8;
    const dim3 grid((nk/128 + nw - 1)/nw, n_cols);
    if (u != nullptr) {
        pp_moe_quantize_kernel<true ><<<grid, dim3(32, nw), 0, stream>>>(x, u, places, y, s, sx, nk, dup, swap);
    } else {
        pp_moe_quantize_kernel<false><<<grid, dim3(32, nw), 0, stream>>>(x, u, places, y, s, sx, nk, dup, swap);
    }
}

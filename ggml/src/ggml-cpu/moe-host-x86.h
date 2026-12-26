#pragma once

// rows of Q2_0, Q2_K, Q3_K, Q4_K and Q5_K weights times a few input rows, for moe-host.cpp
// one decode of a weight row for all input rows, and few multiplies: Zen 2 has one pipe for them, but two for shuffles and three for adds
// the sums are exact integers, as in ggml_vec_dot_q2_K_q8_K and the others, only the rounding of the last float sum differs

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define GGML_MOE_HOST_FAST

#include "ggml.h"
#include "quants.h"

#include <immintrin.h>
#include <cstdint>
#include <cstring>

namespace moe_x86 {

// the values of a block_q8_K, with the sums of its blocks in the order of the products
struct alignas(32) block_x {
    int8_t  qs[QK_K];
    int16_t half[QK_K/8]; // 4 times the sums of 8 values, see sum4
    int16_t bsums[QK_K/16];
    float   d;
    float   pad[7];
};

// the same place with the values of 8 block_q8_0, for Q2_0: every 4th value of 128, the blocks of d and sum in the order 0 1 4 5 2 3 6 7
struct alignas(32) block_x0 {
    int8_t  qs[QK_K];
    int32_t sum[8];
    float   d[8];
};
static_assert(sizeof(block_x0) <= sizeof(block_x), "block_x0 is too large");

// the sums of 4 neighbours, without the pipe that multiplies
static inline __m256i sum2(__m256i a, __m256i b) {
    return _mm256_add_epi16(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
}

// pair sums of 4 vectors -> 2 sums per block of 16 values, lane 0 has the blocks 0 2 4 6, lane 1 has 1 3 5 7
static inline __m256i sum4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256 e = _mm256_castsi256_ps(sum2(a, b));
    const __m256 f = _mm256_castsi256_ps(sum2(c, d));
    return _mm256_add_epi16(_mm256_castps_si256(_mm256_shuffle_ps(e, f, _MM_SHUFFLE(2, 0, 2, 0))), _mm256_castps_si256(_mm256_shuffle_ps(e, f, _MM_SHUFFLE(3, 1, 3, 1))));
}

static inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

// the same values as quantize_row_q8_K
static inline void convert(const float * x, block_x * y, int64_t n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int64_t i = 0; i < n/QK_K; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1)));
        if (!(amax > 0.0f)) {
            memset(&y[i], 0, sizeof(y[i]));
            continue;
        }
        // the sign of the first value with this size
        float max = amax;
        for (int j = 0; j < QK_K; j += 8) {
            const __m256 v = _mm256_loadu_ps(x + j);
            const int hit = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, v), _mm256_set1_ps(amax), _CMP_EQ_OQ));
            if (hit) {
                max = x[j + __builtin_ctz(hit)];
                break;
            }
        }
        const float iscale = -127.f/max;
        const __m256 s = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x + j)));
            const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x + j + 8)));
            const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x + j + 16)));
            const __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x + j + 24)));
            const __m256i v = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            _mm256_store_si256((__m256i *) (y[i].qs + j), _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
        const __m256i one = _mm256_set1_epi8(1);
        const __m256i * q = (const __m256i *) y[i].qs;
        const __m256i h0 = sum4(_mm256_maddubs_epi16(one, q[0]), _mm256_maddubs_epi16(one, q[1]), _mm256_maddubs_epi16(one, q[2]), _mm256_maddubs_epi16(one, q[3]));
        const __m256i h1 = sum4(_mm256_maddubs_epi16(one, q[4]), _mm256_maddubs_epi16(one, q[5]), _mm256_maddubs_epi16(one, q[6]), _mm256_maddubs_epi16(one, q[7]));
        _mm256_store_si256((__m256i *) y[i].half,        _mm256_slli_epi16(h0, 2));
        _mm256_store_si256((__m256i *) (y[i].half + 16), _mm256_slli_epi16(h1, 2));
        const __m256i b = _mm256_hadd_epi16(h0, h1); // the even blocks, then the odd ones
        const __m128i even = _mm256_castsi256_si128(b);
        const __m128i odd  = _mm256_extracti128_si256(b, 1);
        _mm_store_si128((__m128i *) y[i].bsums,       _mm_unpacklo_epi16(even, odd));
        _mm_store_si128((__m128i *) (y[i].bsums + 8), _mm_unpackhi_epi16(even, odd));
        y[i].d = 1/iscale;
    }
}

static inline void convert_x0(const float * x, block_x * y, int64_t n) {
    static const int place[8] = { 0, 1, 4, 5, 2, 3, 6, 7 };
    for (int64_t i = 0; i < n/QK_K; ++i, x += QK_K) {
        block_q8_0 q[QK_K/QK8_0];
        quantize_row_q8_0(x, q, QK_K);
        block_x0 & o = *(block_x0 *) &y[i];
        for (int b = 0; b < QK_K/QK8_0; ++b) {
            int32_t sum = 0;
            for (int j = 0; j < QK8_0; ++j) {
                sum += q[b].qs[j];
                o.qs[(b/4)*128 + (j%4)*32 + (b%4)*8 + j/4] = q[b].qs[j];
            }
            o.sum[place[b]] = sum;
            o.d[place[b]]   = _cvtsh_ss(q[b].d);
        }
    }
}

// the scale of a block in the high byte of the two int16 of the block in sum4
static inline __m256i scale_order(int first) {
    const __m256i o = _mm256_setr_epi8(-1, 0, -1, 0, -1, 2, -1, 2, -1, 4, -1, 4, -1, 6, -1, 6, -1, 1, -1, 1, -1, 3, -1, 3, -1, 5, -1, 5, -1, 7, -1, 7);
    return _mm256_or_si256(o, _mm256_and_si256(_mm256_set1_epi16((short) (first << 8)), _mm256_set1_epi16((short) 0xff00)));
}

static inline __m256i field(__m256i q, int shift, __m256i mask) {
    return _mm256_and_si256(shift > 0 ? _mm256_srli_epi16(q, shift) : q, mask);
}

struct q3_block {
    typedef block_q3_K type;

    __m256i s0, s1; // scales
    __m256i u[8];   // values + 4
    float   d;

    inline __attribute__((always_inline)) void decode(const block_q3_K & w) {
        const __m256i m3 = _mm256_set1_epi8(3);
        // 6 bits per scale: the low 4 bits, then the high 2 bits of all
        const __m128i lo = _mm_loadl_epi64((const __m128i *) w.scales);
        const __m128i l4 = _mm_and_si128(_mm_unpacklo_epi64(lo, _mm_srli_epi16(lo, 4)), _mm_set1_epi8(15));
        const __m128i h2 = _mm_srlv_epi32(_mm_castps_si128(_mm_broadcast_ss((const float *) (w.scales + 8))), _mm_setr_epi32(0, 2, 4, 6));
        const __m128i hi = _mm_shuffle_epi8(_mm_set1_epi32(0x1000f0e0), _mm_and_si128(h2, _mm256_castsi256_si128(m3))); // 16*h2 - 32
        const __m256i sc = _mm256_broadcastsi128_si256(_mm_add_epi8(l4, hi));
        s0 = _mm256_shuffle_epi8(sc, scale_order(0));
        s1 = _mm256_shuffle_epi8(sc, scale_order(8));
        d  = _cvtsh_ss(w.d)*(1.0f/256);

        // the high bits by tables: 4 where bit 0, 1, 2 or 3 of the index is set
        const __m256i mf = _mm256_set1_epi8(15);
        const __m256i l0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4));
        const __m256i l1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4));
        const __m256i l2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4));
        const __m256i l3 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4));
        const __m256i h  = _mm256_loadu_si256((const __m256i *) w.hmask);
        const __m256i h0 = field(h, 0, mf);
        const __m256i h1 = field(h, 4, mf);
        const __m256i q0 = _mm256_loadu_si256((const __m256i *) w.qs);
        const __m256i q1 = _mm256_loadu_si256((const __m256i *) (w.qs + 32));
        u[0] = _mm256_or_si256(field(q0, 0, m3), _mm256_shuffle_epi8(l0, h0));
        u[1] = _mm256_or_si256(field(q0, 2, m3), _mm256_shuffle_epi8(l1, h0));
        u[2] = _mm256_or_si256(field(q0, 4, m3), _mm256_shuffle_epi8(l2, h0));
        u[3] = _mm256_or_si256(field(q0, 6, m3), _mm256_shuffle_epi8(l3, h0));
        u[4] = _mm256_or_si256(field(q1, 0, m3), _mm256_shuffle_epi8(l0, h1));
        u[5] = _mm256_or_si256(field(q1, 2, m3), _mm256_shuffle_epi8(l1, h1));
        u[6] = _mm256_or_si256(field(q1, 4, m3), _mm256_shuffle_epi8(l2, h1));
        u[7] = _mm256_or_si256(field(q1, 6, m3), _mm256_shuffle_epi8(l3, h1));
    }

    inline __attribute__((always_inline)) __m256 add(__m256 acc, const block_x & x) const {
        const __m256i * v = (const __m256i *) x.qs;
        const __m256i * b = (const __m256i *) x.half;
        const __m256i t0 = sum4(_mm256_maddubs_epi16(u[0], v[0]), _mm256_maddubs_epi16(u[1], v[1]), _mm256_maddubs_epi16(u[2], v[2]), _mm256_maddubs_epi16(u[3], v[3]));
        const __m256i t1 = sum4(_mm256_maddubs_epi16(u[4], v[4]), _mm256_maddubs_epi16(u[5], v[5]), _mm256_maddubs_epi16(u[6], v[6]), _mm256_maddubs_epi16(u[7], v[7]));
        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(_mm256_sub_epi16(t0, b[0]), s0), _mm256_madd_epi16(_mm256_sub_epi16(t1, b[1]), s1));
        return _mm256_fmadd_ps(_mm256_set1_ps(d*x.d), _mm256_cvtepi32_ps(s), acc);
    }
};

struct q2_block {
    typedef block_q2_K type;

    __m256i s[4]; // the scales of 4 blocks each, times what the values lack to 16
    __m256i mins;
    __m256i u[8]; // the values times 1, 4, 16 and 16, only the last one needs a shift
    float   d, dmin;

    inline __attribute__((always_inline)) void decode(const block_q2_K & w) {
        const __m128i mf = _mm_set1_epi8(15);
        const __m128i ms = _mm_loadu_si128((const __m128i *) w.scales);
        const __m256i sc = _mm256_broadcastsi128_si256(_mm_and_si128(ms, mf));
        // the order of sum2: blocks 0 2 | 1 3
        const __m256i o  = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 2, -1, 2, -1, 2, -1, 2, -1, 1, -1, 1, -1, 1, -1, 1, -1, 3, -1, 3, -1, 3, -1, 3, -1);
        const __m256i by = _mm256_setr_epi16(16, 16, 16, 16, 4, 4, 4, 4, 16, 16, 16, 16, 4, 4, 4, 4);
        s[0] = _mm256_mullo_epi16(_mm256_shuffle_epi8(sc, o), by);
        s[1] = _mm256_shuffle_epi8(sc, _mm256_or_si256(o, _mm256_set1_epi8(4)));
        s[2] = _mm256_mullo_epi16(_mm256_shuffle_epi8(sc, _mm256_or_si256(o, _mm256_set1_epi8(8))), by);
        s[3] = _mm256_shuffle_epi8(sc, _mm256_or_si256(o, _mm256_set1_epi8(12)));
        mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(ms, 4), mf));
        d    = _cvtsh_ss(w.d)*(1.0f/16);
        dmin = _cvtsh_ss(w.dmin);

        const __m256i m0 = _mm256_set1_epi8(3);
        const __m256i m1 = _mm256_set1_epi8(12);
        const __m256i m2 = _mm256_set1_epi8(48);
        const __m256i q0 = _mm256_loadu_si256((const __m256i *) w.qs);
        const __m256i q1 = _mm256_loadu_si256((const __m256i *) (w.qs + 32));
        u[0] = field(q0, 0, m0);
        u[1] = field(q0, 0, m1);
        u[2] = field(q0, 0, m2);
        u[3] = field(q0, 2, m2);
        u[4] = field(q1, 0, m0);
        u[5] = field(q1, 0, m1);
        u[6] = field(q1, 0, m2);
        u[7] = field(q1, 2, m2);
    }

    inline __attribute__((always_inline)) __m256 add(__m256 acc, const block_x & x) const {
        const __m256i * v = (const __m256i *) x.qs;
        __m256i t = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            t = _mm256_add_epi32(t, _mm256_madd_epi16(sum2(_mm256_maddubs_epi16(u[2*k], v[2*k]), _mm256_maddubs_epi16(u[2*k + 1], v[2*k + 1])), s[k]));
        }
        const __m256i m = _mm256_madd_epi16(mins, *(const __m256i *) x.bsums);
        acc = _mm256_fmadd_ps (_mm256_set1_ps(d*x.d),    _mm256_cvtepi32_ps(t), acc);
        return _mm256_fnmadd_ps(_mm256_set1_ps(dmin*x.d), _mm256_cvtepi32_ps(m), acc);
    }
};

// Q4_K and Q5_K: 8 blocks of 32 values
template <typename T>
struct q45_block {
    typedef T type;

    __m256i s0, s1; // scales
    __m256i mins;
    __m256i u[8];
    float   d, dmin;

    static inline void values(const block_q4_K & w, __m256i * u) {
        const __m256i mf = _mm256_set1_epi8(15);
        for (int k = 0; k < 4; ++k) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (w.qs + 32*k));
            u[2*k]     = field(q, 0, mf);
            u[2*k + 1] = field(q, 4, mf);
        }
    }

    static inline void values(const block_q5_K & w, __m256i * u) {
        const __m256i mf = _mm256_set1_epi8(15);
        // the high bits by tables, as in q3_block
        const __m256i l[4] = {
            _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16)),
            _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 16, 16, 0, 0, 16, 16, 0, 0, 16, 16, 0, 0, 16, 16)),
            _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 16, 16, 16, 16, 0, 0, 0, 0, 16, 16, 16, 16)),
            _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16)),
        };
        const __m256i h    = _mm256_loadu_si256((const __m256i *) w.qh);
        const __m256i h2[] = { field(h, 0, mf), field(h, 4, mf) };
        for (int k = 0; k < 4; ++k) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (w.qs + 32*k));
            u[2*k]     = _mm256_or_si256(field(q, 0, mf), _mm256_shuffle_epi8(l[2*(k & 1)],     h2[k >> 1]));
            u[2*k + 1] = _mm256_or_si256(field(q, 4, mf), _mm256_shuffle_epi8(l[2*(k & 1) + 1], h2[k >> 1]));
        }
    }

    inline __attribute__((always_inline)) void decode(const T & w) {
        // 6 bits per scale and min: 4 scales, 4 mins, the low 4 bits of the others
        uint32_t a[3];
        memcpy(a, w.scales, sizeof(a));
        const __m128i sm = _mm_setr_epi32(
            a[0] & 0x3f3f3f3f, (a[2]        & 0x0f0f0f0f) | ((a[0] >> 2) & 0x30303030),
            a[1] & 0x3f3f3f3f, ((a[2] >> 4) & 0x0f0f0f0f) | ((a[1] >> 2) & 0x30303030));
        const __m256i sc = _mm256_broadcastsi128_si256(sm);
        const __m256i o  = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1));
        const __m256i o4 = _mm256_broadcastsi128_si256(_mm_setr_epi8(4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1));
        s0 = _mm256_shuffle_epi8(sc, o);
        s1 = _mm256_shuffle_epi8(sc, o4);
        const __m128i mn = _mm_unpackhi_epi8(sm, sm);
        mins = _mm256_cvtepu8_epi16(mn);
        d    = _cvtsh_ss(w.d);
        dmin = _cvtsh_ss(w.dmin);
        values(w, u);
    }

    inline __attribute__((always_inline)) __m256 add(__m256 acc, const block_x & x) const {
        const __m256i * v = (const __m256i *) x.qs;
        // sums of 8 products: at most 8*31*127, that fits
        const __m256i t0 = sum4(_mm256_maddubs_epi16(u[0], v[0]), _mm256_maddubs_epi16(u[1], v[1]), _mm256_maddubs_epi16(u[2], v[2]), _mm256_maddubs_epi16(u[3], v[3]));
        const __m256i t1 = sum4(_mm256_maddubs_epi16(u[4], v[4]), _mm256_maddubs_epi16(u[5], v[5]), _mm256_maddubs_epi16(u[6], v[6]), _mm256_maddubs_epi16(u[7], v[7]));
        const __m256i t  = _mm256_add_epi32(_mm256_madd_epi16(t0, s0), _mm256_madd_epi16(t1, s1));
        const __m256i m  = _mm256_madd_epi16(mins, *(const __m256i *) x.bsums);
        acc = _mm256_fmadd_ps (_mm256_set1_ps(d*x.d),    _mm256_cvtepi32_ps(t), acc);
        return _mm256_fnmadd_ps(_mm256_set1_ps(dmin*x.d), _mm256_cvtepi32_ps(m), acc);
    }
};

// 4 block_q2_0
struct q2_0_block {
    struct type { block_q2_0 b[QK_K/QK2_0]; };

    __m256i u[8]; // values + 1
    __m256  d;

    inline __attribute__((always_inline)) void decode(const type & w) {
        const __m256i m3 = _mm256_set1_epi8(3);
        for (int h = 0; h < 2; ++h) {
            const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) w.b[2*h].qs)), _mm_loadu_si128((const __m128i *) w.b[2*h + 1].qs), 1);
            u[4*h]     = field(q, 0, m3);
            u[4*h + 1] = field(q, 2, m3);
            u[4*h + 2] = field(q, 4, m3);
            u[4*h + 3] = field(q, 6, m3);
        }
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16(w.b[0].d, w.b[2].d, w.b[1].d, w.b[3].d, 0, 0, 0, 0));
        d = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(d4, d4)), _mm_unpackhi_ps(d4, d4), 1);
    }

    static inline __m256i sum(const __m256i * u, const __m256i * v) {
        const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(u[0], v[0]), _mm256_maddubs_epi16(u[1], v[1]));
        const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(u[2], v[2]), _mm256_maddubs_epi16(u[3], v[3]));
        return _mm256_madd_epi16(_mm256_add_epi16(a, b), _mm256_set1_epi16(1));
    }

    inline __attribute__((always_inline)) __m256 add(__m256 acc, const block_x & x) const {
        const block_x0 & x0 = (const block_x0 &) x;
        const __m256i * v = (const __m256i *) x0.qs;
        const __m256 a = _mm256_castsi256_ps(sum(u,     v));
        const __m256 b = _mm256_castsi256_ps(sum(u + 4, v + 4));
        const __m256i t = _mm256_add_epi32(_mm256_castps_si256(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0))), _mm256_castps_si256(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1))));
        return _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_load_ps(x0.d)), _mm256_cvtepi32_ps(_mm256_sub_epi32(t, *(const __m256i *) x0.sum)), acc);
    }
};

// n_rows rows of weights times NR input rows: out[r][i]
template <typename B, int NR>
static void rows_n(int64_t n, const char * w, int64_t n_rows, const block_x * const * x, float * const * out) {
    const int64_t nb = n/QK_K;
    const typename B::type * b = (const typename B::type *) w;
    for (int64_t i = 0; i < n_rows; ++i, b += nb) {
        __m256 acc[NR];
        for (int r = 0; r < NR; ++r) {
            acc[r] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            B v;
            v.decode(b[k]);
            for (int r = 0; r < NR; ++r) {
                acc[r] = v.add(acc[r], x[r][k]);
            }
        }
        for (int r = 0; r < NR; ++r) {
            out[r][i] = hsum(acc[r]);
        }
    }
}

template <typename B>
static void rows_b(int64_t n, const char * w, int64_t n_rows, int nr, const block_x * const * x, float * const * out) {
    for (; nr >= 8; nr -= 8, x += 8, out += 8) {
        rows_n<B, 8>(n, w, n_rows, x, out);
    }
    switch (nr) {
        case 7: rows_n<B, 7>(n, w, n_rows, x, out); break;
        case 6: rows_n<B, 6>(n, w, n_rows, x, out); break;
        case 5: rows_n<B, 5>(n, w, n_rows, x, out); break;
        case 4: rows_n<B, 4>(n, w, n_rows, x, out); break;
        case 3: rows_n<B, 3>(n, w, n_rows, x, out); break;
        case 2: rows_n<B, 2>(n, w, n_rows, x, out); break;
        case 1: rows_n<B, 1>(n, w, n_rows, x, out); break;
        default: break;
    }
}

typedef void (*rows_fn)(int64_t n, const char * w, int64_t n_rows, int nr, const block_x * const * x, float * const * out);

static inline rows_fn get_rows(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0: return rows_b<q2_0_block>;
        case GGML_TYPE_Q2_K: return rows_b<q2_block>;
        case GGML_TYPE_Q3_K: return rows_b<q3_block>;
        case GGML_TYPE_Q4_K: return rows_b<q45_block<block_q4_K>>;
        case GGML_TYPE_Q5_K: return rows_b<q45_block<block_q5_K>>;
        default:             return nullptr;
    }
}

typedef void (*convert_fn)(const float * x, block_x * y, int64_t n);

// the input rows for weights of this type
static inline convert_fn get_convert(ggml_type type) {
    return type == GGML_TYPE_Q2_0 ? convert_x0 : convert;
}

} // namespace moe_x86

#endif

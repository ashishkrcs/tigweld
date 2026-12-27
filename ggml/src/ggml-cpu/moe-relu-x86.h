#pragma once

// kernels for experts without a gate: y = down relu(c*tanh(up x/c))^2, for moe-relu.cpp
// up:   by rows, as in the model file
// down: by columns in a form with the same number of bytes, so the columns of hidden units that are zero are not read
// include it after ggml-common.h with GGML_COMMON_IMPL_C

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define GGML_MOE_RELU

#include "ggml.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace moe_relu {

#define MOE_RELU_INLINE inline __attribute__((always_inline))

static constexpr int max_rows = 1024; // the width of the input and of the result

// an input row, 8 bits and a scale per 256 values
struct alignas(32) in_x {
    int8_t q[QK_K];
    float  d;
    float  pad[7];
};

static inline float hmax(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}

static inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

static MOE_RELU_INLINE __m256i load32 (const void * p)      { return _mm256_loadu_si256((const __m256i *) p); }
static MOE_RELU_INLINE void    store32(void * p, __m256i v) { _mm256_storeu_si256((__m256i *) p, v); }

// the sums of 4 products: qword 0 has the values 0-15, 1: 32-47, 2: 16-31, 3: 48-63
static MOE_RELU_INLINE __m256i sum2(__m256i a, __m256i b) {
    return _mm256_add_epi16(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
}

static inline void convert_in(const float * x, in_x * y, int64_t n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int64_t i = 0; i < n/QK_K; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)));
        }
        const float amax = hmax(m);
        const __m256 s = _mm256_set1_ps(amax > 0.0f ? 127.0f/amax : 0.0f);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                v[k] = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x + j + 8*k)));
            }
            const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
            _mm256_store_si256((__m256i *) (y[i].q + j), _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
        y[i].d = amax/127.0f;
    }
}

// ---- tables

struct tables {
    alignas(64) uint64_t iq1s  [2048];    // 8 times the values
    alignas(64) uint32_t iq3xxs[256 + 4]; // these two can be read with 16 bytes per entry
    alignas(64) uint32_t iq3s  [512 + 4];

    tables() {
        memset(iq3xxs, 0, sizeof(iq3xxs));
        memset(iq3s,   0, sizeof(iq3s));
        memcpy(iq3xxs, iq3xxs_grid, 256*4);
        memcpy(iq3s,   iq3s_grid,   512*4);
        for (int i = 0; i < 2048; ++i) {
            int8_t v[8];
            memcpy(v, (const char *) iq1s_grid + 8*i, 8);
            for (int8_t & x : v) {
                x *= 8;
            }
            memcpy(&iq1s[i], v, 8);
        }
    }
};
static const tables tab;

// ---- parts of the decoders

// the compiler must read these values from the memory: it would take them out of the vector with two shuffles each
#define MOE_RELU_IN_MEMORY(a) __asm__("" : "+m"(a))

static MOE_RELU_INLINE __m256i gather4(const uint64_t * t, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const __m128 lo = _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (t + a))), (const __m64 *) (t + b));
    const __m128 hi = _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (t + c))), (const __m64 *) (t + d));
    return _mm256_castps_si256(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
}

// 4 indices of 16 bits with one load: the loads are the limit
static MOE_RELU_INLINE __m256i gather4(const uint64_t * t, const uint16_t * idx) {
    uint64_t v;
    memcpy(&v, idx, sizeof(v));
    return gather4(t, (uint16_t) v, (uint16_t) (v >> 16), (uint16_t) (v >> 32), (uint32_t) (v >> 48));
}
static MOE_RELU_INLINE __m256i gather4(const uint64_t * t, const uint8_t * idx) {
    uint32_t v;
    memcpy(&v, idx, sizeof(v));
    return gather4(t, (uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), v >> 24);
}

// 4 values per entry, the table can be read with 16 bytes per entry
static MOE_RELU_INLINE __m128i gather4x4(const uint32_t * t, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const __m128i lo = _mm_unpacklo_epi32(_mm_loadu_si32(t + a), _mm_loadu_si128((const __m128i *) (t + b)));
    const __m128i hi = _mm_unpacklo_epi32(_mm_loadu_si32(t + c), _mm_loadu_si128((const __m128i *) (t + d)));
    return _mm_unpacklo_epi64(lo, hi);
}

// 32 values from 8 indices in a row
static MOE_RELU_INLINE __m256i gather8x4(const uint32_t * t, const uint8_t * i) {
    uint64_t v;
    memcpy(&v, i, sizeof(v));
    const __m128i lo = gather4x4(t, (uint8_t) v,         (uint8_t) (v >> 8),  (uint8_t) (v >> 16), (uint8_t) (v >> 24));
    const __m128i hi = gather4x4(t, (uint8_t) (v >> 32), (uint8_t) (v >> 40), (uint8_t) (v >> 48), (uint32_t) (v >> 56));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static MOE_RELU_INLINE __m256i gather8x4(const uint32_t * t, const uint16_t * i) {
    uint64_t v[2];
    memcpy(v, i, sizeof(v));
    const __m128i lo = gather4x4(t, (uint16_t) v[0], (uint16_t) (v[0] >> 16), (uint16_t) (v[0] >> 32), (uint32_t) (v[0] >> 48));
    const __m128i hi = gather4x4(t, (uint16_t) v[1], (uint16_t) (v[1] >> 16), (uint16_t) (v[1] >> 32), (uint32_t) (v[1] >> 48));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// from 2 times 4 indices that take turns
static MOE_RELU_INLINE __m256i gather4x2x4(const uint32_t * t, const uint8_t * a, const uint8_t * b) {
    uint32_t u, v;
    memcpy(&u, a, sizeof(u));
    memcpy(&v, b, sizeof(v));
    const __m128i lo = gather4x4(t, (uint8_t) u,         (uint8_t) v,         (uint8_t) (u >> 8), (uint8_t) (v >> 8));
    const __m128i hi = gather4x4(t, (uint8_t) (u >> 16), (uint8_t) (v >> 16), u >> 24,            v >> 24);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static MOE_RELU_INLINE __m256i gather4x2x4(const uint32_t * t, const uint16_t * a, const uint16_t * b) {
    uint64_t u, v;
    memcpy(&u, a, sizeof(u));
    memcpy(&v, b, sizeof(v));
    const __m128i lo = gather4x4(t, (uint16_t) u,         (uint16_t) v,         (uint16_t) (u >> 16), (uint16_t) (v >> 16));
    const __m128i hi = gather4x4(t, (uint16_t) (u >> 32), (uint16_t) (v >> 32), (uint32_t) (u >> 48), (uint32_t) (v >> 48));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// 4 bytes of sign bits -> 32 bytes, -1 for a set bit
static MOE_RELU_INLINE __m256i signs32(const uint8_t * p) {
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits   = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(v), spread), bits), bits);
}

// 32 bytes with 7 sign bits: the 8th bit makes the number of set bits even
static MOE_RELU_INLINE __m256i add_parity(__m256i b) {
    const __m256i t  = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i p  = _mm256_xor_si256(_mm256_shuffle_epi8(t, _mm256_and_si256(b, m4)), _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(b, 4), m4)));
    return _mm256_or_si256(b, p);
}

// 8 times 4 x 7 bits -> 32 bytes
static MOE_RELU_INLINE __m256i spread7(__m256i a) {
    const __m256i b01 = _mm256_or_si256(_mm256_and_si256(a, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_slli_epi32(a, 1), _mm256_set1_epi32(0x7f00)));
    const __m256i b23 = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(a, 2), _mm256_set1_epi32(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32(a, 3), _mm256_set1_epi32(0x7f000000)));
    return _mm256_or_si256(b01, b23);
}

// 16 indices: 8 low bits each and 2 high bits each
static MOE_RELU_INLINE void index_hi2(const uint8_t * lo, const uint8_t * hi, uint16_t * idx) {
    int32_t h;
    memcpy(&h, hi, sizeof(h));
    const __m256i place = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1);
    const __m256i mul   = _mm256_set1_epi64x(0x0004001000400100ll);
    const __m256i v     = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(_mm256_set1_epi32(h), place), mul), _mm256_set1_epi16(0x300));
    _mm256_store_si256((__m256i *) idx, _mm256_or_si256(v, _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) lo))));
}

// 16 indices: 8 low bits each and 1 high bit each
static MOE_RELU_INLINE void index_hi1(const uint8_t * lo, const uint8_t * hi, uint16_t * idx) {
    int16_t h;
    memcpy(&h, hi, sizeof(h));
    const __m256i bits = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short) 0x8000);
    const __m256i v    = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(h), bits), bits), _mm256_set1_epi16(0x100));
    _mm256_store_si256((__m256i *) idx, _mm256_or_si256(v, _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) lo))));
}

// a scale per 16 values, as 16 bits in the order of sum2
struct scales16 {
    __m256i s[4];

    MOE_RELU_INLINE void set(__m128i sc) {
        const __m256i b = _mm256_broadcastsi128_si256(sc);
        const __m256i o = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 2, -1, 2, -1, 2, -1, 2, -1, 1, -1, 1, -1, 1, -1, 1, -1, 3, -1, 3, -1, 3, -1, 3, -1);
        s[0] = _mm256_shuffle_epi8(b, o);
        s[1] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(4)));
        s[2] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(8)));
        s[3] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(12)));
    }

    // 4 bits per scale -> 2 s + 1
    static MOE_RELU_INLINE __m128i odd4(__m128i t) {
        const __m128i m4 = _mm_set1_epi8(15);
        const __m128i v  = _mm_unpacklo_epi8(_mm_and_si128(t, m4), _mm_and_si128(_mm_srli_epi16(t, 4), m4));
        return _mm_or_si128(_mm_add_epi8(v, v), _mm_set1_epi8(1));
    }
};

// ---- the decoders of a block of 256 weights: 8 times 32 values as size (lev) and sign (neg), a scale per 16 values

struct iq2_xxs_dec : scales16 {
    typedef block_iq2_xxs type;
    alignas(32) uint8_t sg[32];
    const uint8_t * q;
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        q = (const uint8_t *) w.qs;
        const __m256 a = _mm256_loadu_ps((const float *) q);
        const __m256 b = _mm256_loadu_ps((const float *) (q + 32));
        // the second word of each pair: 4 x 7 sign bits and a scale of 4 bits
        const __m256i v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xdd)), 0xd8);
        _mm256_store_si256((__m256i *) sg, add_parity(spread7(v)));
        MOE_RELU_IN_MEMORY(sg);
        const __m256i s8 = _mm256_or_si256(_mm256_srli_epi32(v, 27), _mm256_set1_epi32(1));
        const __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1)); // 8 x 16 bits below 32
        set(_mm_or_si128(s2, _mm_slli_epi16(s2, 8)));
        d = 0.125f*_cvtsh_ss(w.d);
    }
    MOE_RELU_INLINE __m256i lev(int k) const { return gather4(iq2xxs_grid, q + 8*k); }
    MOE_RELU_INLINE __m256i neg(int k) const { return signs32(sg + 4*k); }
};

struct iq2_xs_dec : scales16 {
    typedef block_iq2_xs type;
    alignas(32) uint16_t idx[32];
    alignas(32) uint8_t  sg[32];
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        const __m256i a = _mm256_loadu_si256((const __m256i *) w.qs);
        const __m256i b = _mm256_loadu_si256((const __m256i *) (w.qs + 16));
        const __m256i m = _mm256_set1_epi16(511);
        _mm256_store_si256((__m256i *) idx,        _mm256_and_si256(a, m));
        _mm256_store_si256((__m256i *) (idx + 16), _mm256_and_si256(b, m));
        const __m256i v = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(b, 9)), 0xd8);
        _mm256_store_si256((__m256i *) sg, add_parity(v));
        MOE_RELU_IN_MEMORY(idx);
        MOE_RELU_IN_MEMORY(sg);
        set(odd4(_mm_loadl_epi64((const __m128i *) w.scales)));
        d = 0.125f*_cvtsh_ss(w.d);
    }
    MOE_RELU_INLINE __m256i lev(int k) const { return gather4(iq2xs_grid, idx + 4*k); }
    MOE_RELU_INLINE __m256i neg(int k) const { return signs32(sg + 4*k); }
};

struct iq2_s_dec : scales16 {
    typedef block_iq2_s type;
    alignas(32) uint16_t idx[32];
    const uint8_t * sg;
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        index_hi2(w.qs,      w.qh,     idx);
        index_hi2(w.qs + 16, w.qh + 4, idx + 16);
        MOE_RELU_IN_MEMORY(idx);
        sg = w.qs + 32;
        set(odd4(_mm_loadl_epi64((const __m128i *) w.scales)));
        d = 0.125f*_cvtsh_ss(w.d);
    }
    MOE_RELU_INLINE __m256i lev(int k) const { return gather4(iq2s_grid, idx + 4*k); }
    MOE_RELU_INLINE __m256i neg(int k) const { return signs32(sg + 4*k); }
};

struct iq3_xxs_dec : scales16 {
    typedef block_iq3_xxs type;
    alignas(32) uint8_t sg[32];
    const uint8_t * q;
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        q = w.qs;
        const __m256i v = _mm256_loadu_si256((const __m256i *) (q + 64));
        _mm256_store_si256((__m256i *) sg, add_parity(spread7(v)));
        MOE_RELU_IN_MEMORY(sg);
        const __m256i s8 = _mm256_or_si256(_mm256_srli_epi32(v, 27), _mm256_set1_epi32(1));
        const __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        set(_mm_or_si128(s2, _mm_slli_epi16(s2, 8)));
        d = 0.25f*_cvtsh_ss(w.d);
    }
    MOE_RELU_INLINE __m256i lev(int k) const {
        return gather8x4(tab.iq3xxs, q + 8*k);
    }
    MOE_RELU_INLINE __m256i neg(int k) const { return signs32(sg + 4*k); }
};

struct iq3_s_dec : scales16 {
    typedef block_iq3_s type;
    alignas(32) uint16_t idx[64];
    const uint8_t * sg;
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        for (int k = 0; k < 4; ++k) {
            index_hi1(w.qs + 16*k, w.qh + 2*k, idx + 16*k);
        }
        MOE_RELU_IN_MEMORY(idx);
        sg = w.signs;
        int32_t s4;
        memcpy(&s4, w.scales, sizeof(s4));
        const __m128i s8 = odd4(_mm_cvtsi32_si128(s4));
        set(_mm_unpacklo_epi8(s8, s8));
        d = _cvtsh_ss(w.d);
    }
    MOE_RELU_INLINE __m256i lev(int k) const {
        return gather8x4(tab.iq3s, idx + 8*k);
    }
    MOE_RELU_INLINE __m256i neg(int k) const { return signs32(sg + 4*k); }
};

// values 8 g + 1 or 8 g - 1 with g = -1, 0, 1
struct iq1_m_dec : scales16 {
    typedef block_iq1_m type;
    alignas(32) uint16_t idx[32];
    alignas(32) int8_t   dl[32]; // 1 or -1 per 8 values
    float d;

    MOE_RELU_INLINE void begin(const type & w) {
        const __m128i h  = _mm_loadu_si128((const __m128i *) w.qh);
        const __m128i m4 = _mm_set1_epi8(15);
        const __m128i h0 = _mm_and_si128(h, m4);
        const __m128i h1 = _mm_and_si128(_mm_srli_epi16(h, 4), m4);
        const __m256i n  = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(h0, h1)), _mm_unpackhi_epi8(h0, h1), 1);
        const __m256i m7 = _mm256_set1_epi8(7);
        const __m256i hi = _mm256_and_si256(n, m7);
        for (int k = 0; k < 2; ++k) {
            const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (w.qs + 16*k)));
            const __m256i up = _mm256_cvtepu8_epi16(k == 0 ? _mm256_castsi256_si128(hi) : _mm256_extracti128_si256(hi, 1));
            _mm256_store_si256((__m256i *) (idx + 16*k), _mm256_or_si256(lo, _mm256_slli_epi16(up, 8)));
        }
        _mm256_store_si256((__m256i *) dl, _mm256_or_si256(_mm256_cmpgt_epi8(n, m7), _mm256_set1_epi8(1)));
        MOE_RELU_IN_MEMORY(idx);
        MOE_RELU_IN_MEMORY(dl);

        uint16_t sc[4];
        memcpy(sc, w.scales, sizeof(sc));
        alignas(16) uint8_t s[16];
        for (int k = 0; k < 16; ++k) {
            s[k] = 2*(sc[k/4] >> 3*(k%4) & 7) + 1;
        }
        set(_mm_load_si128((const __m128i *) s));
        d = 0.125f*_cvtsh_ss((uint16_t) (sc[0] >> 12 | (sc[1] >> 8 & 0x00f0) | (sc[2] >> 4 & 0x0f00) | (sc[3] & 0xf000)));
    }
    MOE_RELU_INLINE __m256i value(int k) const {
        const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        int32_t v;
        memcpy(&v, dl + 4*k, sizeof(v));
        return _mm256_add_epi8(gather4(tab.iq1s, idx + 4*k), _mm256_shuffle_epi8(_mm256_set1_epi32(v), spread));
    }
    MOE_RELU_INLINE __m256i lev(int k) const { return _mm256_abs_epi8(value(k)); }
    MOE_RELU_INLINE __m256i neg(int k) const { return _mm256_cmpgt_epi8(_mm256_setzero_si256(), value(k)); }
};

// ---- up: rows of weights times NR input rows

template <typename B, int NR>
static void up_rows_n(const char * w, int64_t nb, int64_t n_rows, const in_x * const * x, float * const * out) {
    const typename B::type * b = (const typename B::type *) w;
    for (int64_t i = 0; i < n_rows; ++i) {
        __m256 acc[NR];
        for (int r = 0; r < NR; ++r) {
            acc[r] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k, ++b) {
            _mm_prefetch((const char *) b + 1024, _MM_HINT_T0);
            B v;
            v.begin(*b);
            __m256i t[NR];
            for (int r = 0; r < NR; ++r) {
                t[r] = _mm256_setzero_si256();
            }
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i l0 = v.lev(2*j);
                const __m256i n0 = v.neg(2*j);
                const __m256i l1 = v.lev(2*j + 1);
                const __m256i n1 = v.neg(2*j + 1);
#pragma GCC unroll 8
                for (int r = 0; r < NR; ++r) {
                    const __m256i * q = (const __m256i *) x[r][k].q + 2*j;
                    const __m256i p0 = _mm256_maddubs_epi16(l0, _mm256_sub_epi8(_mm256_xor_si256(n0, q[0]), n0));
                    const __m256i p1 = _mm256_maddubs_epi16(l1, _mm256_sub_epi8(_mm256_xor_si256(n1, q[1]), n1));
                    t[r] = _mm256_add_epi32(t[r], _mm256_madd_epi16(sum2(p0, p1), v.s[j]));
                }
            }
            for (int r = 0; r < NR; ++r) {
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(v.d*x[r][k].d), _mm256_cvtepi32_ps(t[r]), acc[r]);
            }
        }
        for (int r = 0; r < NR; ++r) {
            out[r][i] = hsum(acc[r]);
        }
    }
}

// n_rows rows of n weights at w, times nr input rows: out[r][0 .. n_rows - 1]
typedef void (*up_rows_t)(const char * w, int64_t n, int64_t n_rows, int nr, const in_x * const * x, float * const * out);

template <typename B>
static void up_rows(const char * w, int64_t n, int64_t n_rows, int nr, const in_x * const * x, float * const * out) {
    const int64_t nb = n/QK_K;
    for (; nr >= 8; nr -= 8, x += 8, out += 8) {
        up_rows_n<B, 8>(w, nb, n_rows, x, out);
    }
    switch (nr) {
        case 7: up_rows_n<B, 7>(w, nb, n_rows, x, out); break;
        case 6: up_rows_n<B, 6>(w, nb, n_rows, x, out); break;
        case 5: up_rows_n<B, 5>(w, nb, n_rows, x, out); break;
        case 4: up_rows_n<B, 4>(w, nb, n_rows, x, out); break;
        case 3: up_rows_n<B, 3>(w, nb, n_rows, x, out); break;
        case 2: up_rows_n<B, 2>(w, nb, n_rows, x, out); break;
        case 1: up_rows_n<B, 1>(w, nb, n_rows, x, out); break;
        default: break;
    }
}

static inline up_rows_t get_up_rows(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_M:   return up_rows<iq1_m_dec>;
        case GGML_TYPE_IQ2_XXS: return up_rows<iq2_xxs_dec>;
        case GGML_TYPE_IQ2_XS:  return up_rows<iq2_xs_dec>;
        case GGML_TYPE_IQ2_S:   return up_rows<iq2_s_dec>;
        case GGML_TYPE_IQ3_XXS: return up_rows<iq3_xxs_dec>;
        case GGML_TYPE_IQ3_S:   return up_rows<iq3_s_dec>;
        default:                return nullptr;
    }
}

// ---- the hidden units: relu(c*tanh(y/c))^2 as 8 bits without sign

// a block of 256 units: it needs only its rows of up, and only its columns of down need it
struct alignas(32) hidden {
    uint8_t  q[QK_K];
    uint32_t on[QK_K/32]; // a bit per unit that is not zero
    float    d;           // the scale
    float    pad[7];

    // the units of a group of 8 that are not zero
    uint32_t group(int g) const { return on[g/4] >> 8*(g%4) & 255; }
};

static inline void make_hidden(const float * y, float c, hidden & h) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 inv  = _mm256_set1_ps(1.0f/c);
    alignas(32) float t[QK_K];
    __m256 m = zero;
    for (int i = 0; i < QK_K; i += 8) {
        __m256 v = _mm256_max_ps(_mm256_loadu_ps(y + i), zero);
        if (c > 0.0f) {
            // tanh as a fraction of polynomials, the error is below 1e-4 for all inputs
            const __m256 u  = _mm256_mul_ps(v, inv);
            const __m256 u2 = _mm256_mul_ps(u, u);
            const __m256 p  = _mm256_mul_ps(u, _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_add_ps(u2, _mm256_set1_ps(378.0f)), u2, _mm256_set1_ps(17325.0f)), u2, _mm256_set1_ps(135135.0f)));
            const __m256 q  = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(28.0f), u2, _mm256_set1_ps(3150.0f)), u2, _mm256_set1_ps(62370.0f)), u2, _mm256_set1_ps(135135.0f));
            v = _mm256_mul_ps(_mm256_min_ps(_mm256_div_ps(p, q), _mm256_set1_ps(1.0f)), _mm256_set1_ps(c));
        }
        v = _mm256_mul_ps(v, v);
        _mm256_store_ps(t + i, v);
        m = _mm256_max_ps(m, v);
    }
    const float vmax = hmax(m);
    h.d = vmax/255.0f;
    const __m256 s = _mm256_set1_ps(vmax > 0.0f ? 255.0f/vmax : 0.0f);
    for (int i = 0; i < 8; ++i) {
        __m256i v[4];
        for (int k = 0; k < 4; ++k) {
            v[k] = _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_load_ps(t + 32*i + 8*k)));
        }
        const __m256i p = _mm256_packus_epi16(_mm256_packus_epi32(v[0], v[1]), _mm256_packus_epi32(v[2], v[3]));
        const __m256i q = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_store_si256((__m256i *) (h.q + 32*i), q);
        h.on[i] = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, _mm256_setzero_si256()));
    }
}

// ---- down by columns
// a block has 256 columns: d [n_rows] F16 | scales, 4 bits per row for each group of 16 or 32 columns | 32 groups of 8 columns
// a group of 8 columns: the low 8 bits of the indices, 1 or 2 per row | their high bits | the signs, a bit per row for each column
// 7 signs: the 8th one makes the number of negative values even

struct form {
    int n_idx;       // indices per row and group of 8 columns
    int hi_bits;     // high bits of an index
    int n_sign;      // signs per row and group of 8 columns
    int scale_group; // columns per scale

    // in bytes
    constexpr int64_t scales(int64_t nr) const { return 2*nr; }
    constexpr int64_t groups(int64_t nr) const { return scales(nr) + QK_K/scale_group*nr/2; }
    constexpr int64_t hi    (int64_t nr) const { return n_idx*nr; }
    constexpr int64_t sign  (int64_t nr) const { return hi(nr) + n_idx*hi_bits*nr/8; }
    constexpr int64_t group (int64_t nr) const { return sign(nr) + n_sign*nr/8; }
    constexpr int64_t block (int64_t nr) const { return groups(nr) + QK_K/8*group(nr); }
};

template <ggml_type T> struct form_of;
template <> struct form_of<GGML_TYPE_IQ2_XXS> { static constexpr form f = { 1, 0, 7, 32 }; static constexpr float k = 0.125f; };
template <> struct form_of<GGML_TYPE_IQ2_XS>  { static constexpr form f = { 1, 1, 7, 16 }; static constexpr float k = 0.125f; };
template <> struct form_of<GGML_TYPE_IQ2_S>   { static constexpr form f = { 1, 2, 8, 16 }; static constexpr float k = 0.125f; };
template <> struct form_of<GGML_TYPE_IQ3_XXS> { static constexpr form f = { 2, 0, 7, 32 }; static constexpr float k = 0.25f; };
template <> struct form_of<GGML_TYPE_IQ3_S>   { static constexpr form f = { 2, 1, 8, 32 }; static constexpr float k = 1.0f; };

static inline bool get_form(ggml_type type, form & f) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: f = form_of<GGML_TYPE_IQ2_XXS>::f; return true;
        case GGML_TYPE_IQ2_XS:  f = form_of<GGML_TYPE_IQ2_XS >::f; return true;
        case GGML_TYPE_IQ2_S:   f = form_of<GGML_TYPE_IQ2_S  >::f; return true;
        case GGML_TYPE_IQ3_XXS: f = form_of<GGML_TYPE_IQ3_XXS>::f; return true;
        case GGML_TYPE_IQ3_S:   f = form_of<GGML_TYPE_IQ3_S  >::f; return true;
        default: return false;
    }
}

// 4 times 8 x 8 bits
static MOE_RELU_INLINE __m256i transpose_bits(__m256i y) {
    __m256i t;
    t = _mm256_and_si256(_mm256_xor_si256(y, _mm256_srli_epi64(y, 7)),  _mm256_set1_epi64x(0x00aa00aa00aa00aall));
    y = _mm256_xor_si256(_mm256_xor_si256(y, t), _mm256_slli_epi64(t, 7));
    t = _mm256_and_si256(_mm256_xor_si256(y, _mm256_srli_epi64(y, 14)), _mm256_set1_epi64x(0x0000cccc0000ccccll));
    y = _mm256_xor_si256(_mm256_xor_si256(y, t), _mm256_slli_epi64(t, 14));
    t = _mm256_and_si256(_mm256_xor_si256(y, _mm256_srli_epi64(y, 28)), _mm256_set1_epi64x(0x00000000f0f0f0f0ll));
    y = _mm256_xor_si256(_mm256_xor_si256(y, t), _mm256_slli_epi64(t, 28));
    return y;
}

// 8 planes of 32 bits -> 32 bytes with a bit of each plane
static MOE_RELU_INLINE __m256i planes_to_bytes(__m256i v) {
    const __m256i by = _mm256_shuffle_epi8(v, _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    return transpose_bits(_mm256_permutevar8x32_epi32(by, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))); // the qword k has the bytes k of the planes
}

static inline void prefetch(const void * p, int64_t size) {
    for (int64_t i = 0; i < size; i += 64) {
        _mm_prefetch((const char *) p + i, _MM_HINT_T0);
    }
}

// a group of 8 columns times the values x of N hidden rows: 2 sums per row are added to each acc
// scale: 4 times per row
template <ggml_type T, int N>
static void down_group(const uint8_t * q, int64_t nr, const int16_t * scale, const uint64_t * xv, int32_t * const * acc) {
    constexpr form f = form_of<T>::f;
    const uint8_t * q1  = q + nr;
    const uint8_t * qh  = q + f.hi(nr);
    const uint8_t * qs  = q + f.sign(nr);
    alignas(32) uint16_t idx[64];
    alignas(32) uint8_t  sb[32];
    __m256i x[N];
    int32_t * a[N];
    for (int t = 0; t < N; ++t) {
        x[t] = _mm256_set1_epi64x((long long) xv[t]);
        a[t] = acc[t];
    }
    for (int64_t r = 0; r < nr; r += 32) {
        // the signs of 32 rows, a byte per row
        {
            const int64_t n = nr/8;
            const uint8_t * p = qs + r/8;
            const __m128i p0 = _mm_loadu_si32(p),       p1 = _mm_loadu_si32(p + n),   p2 = _mm_loadu_si32(p + 2*n), p3 = _mm_loadu_si32(p + 3*n);
            const __m128i p4 = _mm_loadu_si32(p + 4*n), p5 = _mm_loadu_si32(p + 5*n), p6 = _mm_loadu_si32(p + 6*n);
            const __m128i p7 = f.n_sign == 8 ? _mm_loadu_si32(p + 7*n) :
                _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(p0, p1), _mm_xor_si128(p2, p3)), _mm_xor_si128(_mm_xor_si128(p4, p5), p6));
            // 8 planes of 4 bytes -> a qword per 8 rows
            const __m128i a0 = _mm_unpacklo_epi8(p0, p1), a1 = _mm_unpacklo_epi8(p2, p3), a2 = _mm_unpacklo_epi8(p4, p5), a3 = _mm_unpacklo_epi8(p6, p7);
            const __m128i b0 = _mm_unpacklo_epi16(a0, a1), b1 = _mm_unpacklo_epi16(a2, a3);
            _mm256_store_si256((__m256i *) sb, transpose_bits(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(b0, b1)), _mm_unpackhi_epi32(b0, b1), 1)));
            MOE_RELU_IN_MEMORY(sb);
        }
        if (f.hi_bits == 2) {
            index_hi2(q + r,      qh + r/4,     idx);
            index_hi2(q + r + 16, qh + r/4 + 4, idx + 16);
            MOE_RELU_IN_MEMORY(idx);
        }
        if (f.hi_bits == 1) {
            index_hi1(q + r,      qh + r/8,     idx);
            index_hi1(q + r + 16, qh + r/8 + 2, idx + 16);
            if (f.n_idx == 2) {
                index_hi1(q1 + r,      qh + nr/8 + r/8,     idx + 32);
                index_hi1(q1 + r + 16, qh + nr/8 + r/8 + 2, idx + 48);
            }
            MOE_RELU_IN_MEMORY(idx);
        }
#pragma GCC unroll 8
        for (int k = 0; k < 32; k += 4) {
            __m256i lev;
            if (T == GGML_TYPE_IQ2_XXS) {
                lev = gather4(iq2xxs_grid, q + r + k);
            } else if (T == GGML_TYPE_IQ2_XS) {
                lev = gather4(iq2xs_grid, idx + k);
            } else if (T == GGML_TYPE_IQ2_S) {
                lev = gather4(iq2s_grid, idx + k);
            } else if (T == GGML_TYPE_IQ3_XXS) {
                lev = gather4x2x4(tab.iq3xxs, q + r + k, q1 + r + k);
            } else {
                lev = gather4x2x4(tab.iq3s, idx + k, idx + 32 + k);
            }
            const __m256i neg = signs32(sb + k);
            const __m256i v   = _mm256_sub_epi8(_mm256_xor_si256(lev, neg), neg);
            const __m256i sc  = _mm256_load_si256((const __m256i *) (scale + 4*(r + k)));
#pragma GCC unroll 8
            for (int t = 0; t < N; ++t) {
                __m256i * y = (__m256i *) (a[t] + 2*(r + k));
                _mm256_store_si256(y, _mm256_add_epi32(_mm256_load_si256(y), _mm256_madd_epi16(_mm256_maddubs_epi16(x[t], v), sc)));
            }
        }
    }
}

// ---- single columns of down: few units of a group are not zero, so their weights are found without the values of the others
// a column needs from each code only the size of its own weight, one of 3 or 8: yes/no answers for all codes, 16 bytes per table

// the bits 0-3 of a code select the byte, the bits 4-6 the bit, the bits above them the table
// IQ2, sizes 8 25 43: larger than 8, equal to 43. IQ3, 8 sizes: the 3 bits of the number of the size
template <ggml_type T>
struct answers {
    static constexpr form f  = form_of<T>::f;
    static constexpr int  NU = 8/f.n_idx;            // columns per code
    static constexpr int  NF = f.n_idx == 1 ? 2 : 3; // questions
    static constexpr int  NT = 2 << f.hi_bits;       // tables per question
    alignas(64) uint8_t t[NU][NF][NT][16];
    alignas(16) uint8_t size[16];

    answers() {
        memset(this, 0, sizeof(*this));
        static const uint8_t sizes[3][8] = { { 8, 25, 43 }, { 4, 12, 20, 28, 36, 44, 52, 62 }, { 1, 3, 5, 7, 9, 11, 13, 15 } };
        const void * grid = T == GGML_TYPE_IQ2_XXS ? (const void *) iq2xxs_grid : T == GGML_TYPE_IQ2_XS ? (const void *) iq2xs_grid : T == GGML_TYPE_IQ2_S ? (const void *) iq2s_grid :
            T == GGML_TYPE_IQ3_XXS ? (const void *) iq3xxs_grid : (const void *) iq3s_grid;
        memcpy(size, sizes[NF == 2 ? 0 : T == GGML_TYPE_IQ3_XXS ? 1 : 2], 8);
        for (int c = 0; c < 128*NT; ++c) {
            for (int u = 0; u < NU; ++u) {
                const int l = (int) (std::find(size, size + 8, ((const uint8_t *) grid)[c*NU + u]) - size);
                for (int k = 0; k < NF; ++k) {
                    if (NF == 2 ? l > k : (l >> k & 1) != 0) {
                        t[u][k][c >> 7][c & 15] |= 1 << (c >> 4 & 7);
                    }
                }
            }
        }
    }
};

// 32 codes: the index bytes for each table, the top bit is set if another table has the code, and the bit to test
template <int HI>
struct codes {
    __m256i ix[2 << HI];
    __m256i bit;

    MOE_RELU_INLINE void set(const uint8_t * lo, const uint8_t * hi) {
        const __m256i top = _mm256_set1_epi8(-128);
        const __m256i v   = load32(lo);
        ix[0] = _mm256_and_si256(v, _mm256_set1_epi8((char) 0x8f));
        ix[1] = _mm256_xor_si256(ix[0], top);
        __m256i m[2]; // -1 for a high bit that is set
        if (HI == 1) {
            m[0] = signs32(hi);
        }
        if (HI == 2) {
            const __m256i place = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
            int64_t h;
            memcpy(&h, hi, sizeof(h));
            const __m256i w  = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long) h), place);
            const __m256i b0 = _mm256_set1_epi32(0x40100401);
            const __m256i b1 = _mm256_add_epi8(b0, b0);
            m[0] = _mm256_cmpeq_epi8(_mm256_and_si256(w, b0), b0);
            m[1] = _mm256_cmpeq_epi8(_mm256_and_si256(w, b1), b1);
        }
        for (int k = 0; k < HI; ++k) {
            const __m256i a = _mm256_and_si256(m[k], top);
            const __m256i n = _mm256_xor_si256(a, top);
#pragma GCC unroll 4
            for (int i = 0; i < 2 << k; ++i) {
                ix[(2 << k) + i] = _mm256_or_si256(ix[i], n);
                ix[i]            = _mm256_or_si256(ix[i], a);
            }
        }
        const __m256i bits = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128));
        bit = _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(15)));
    }
};

// the weights of 32 rows in column u of a code, without the scale
template <ggml_type T>
static MOE_RELU_INLINE __m256i column_values(const answers<T> & an, int u, const codes<form_of<T>::f.hi_bits> & c, const uint8_t * plane, __m256i sizes) {
    typedef answers<T> A;
    __m256i y[A::NF];
#pragma GCC unroll 3
    for (int k = 0; k < A::NF; ++k) {
        __m256i x = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) an.t[u][k][0])), c.ix[0]);
#pragma GCC unroll 8
        for (int i = 1; i < A::NT; ++i) {
            x = _mm256_or_si256(x, _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) an.t[u][k][i])), c.ix[i]));
        }
        y[k] = _mm256_cmpeq_epi8(_mm256_and_si256(x, c.bit), c.bit);
    }
    __m256i size;
    if (A::NF == 2) {
        size = _mm256_xor_si256(_mm256_xor_si256(_mm256_set1_epi8(8), _mm256_and_si256(y[0], _mm256_set1_epi8(8 ^ 25))), _mm256_and_si256(y[1], _mm256_set1_epi8(25 ^ 43)));
    } else {
        // y[0] + 2 y[1] + 4 y[2] with the answers as 0 and -1, then the low 4 bits of the negative number
        const __m256i n = _mm256_or_si256(_mm256_and_si256(y[0], _mm256_set1_epi8(1)), _mm256_and_si256(y[1], _mm256_set1_epi8(2)));
        size = _mm256_shuffle_epi8(sizes, _mm256_or_si256(n, _mm256_and_si256(y[A::NF - 1], _mm256_set1_epi8(4))));
    }
    const __m256i neg = signs32(plane);
    return _mm256_sub_epi8(_mm256_xor_si256(size, neg), neg);
}

// up to 4 columns of a scale group, ascending
struct column_call {
    int     n;
    uint8_t u[4];
};

// N columns times nt hidden rows. sc, acc: 4 vectors of int32 per 32 rows
template <ggml_type T, int N, bool ONE>
static void add_columns(const answers<T> & an, const uint8_t * p, int64_t nr, const uint8_t * u, const __m256i * sc, int nt, const hidden * const * h, __m256i * const * acc) {
    constexpr form f = form_of<T>::f;
    typedef answers<T> A;
    const uint8_t * lo[N];
    const uint8_t * hi[N];
    const uint8_t * pl[N];
    alignas(32) uint8_t last[N][max_rows/8];
    for (int i = 0; i < N; ++i) {
        const uint8_t * q = p + f.groups(nr) + u[i]/8*f.group(nr);
        const uint8_t * s = q + f.sign(nr);
        const int       j = u[i]%8/A::NU;
        lo[i] = q + j*nr;
        hi[i] = q + f.hi(nr) + j*f.hi_bits*nr/8;
        pl[i] = s + u[i]%8*nr/8;
        if (f.n_sign == 7 && u[i]%8 == 7) {
            for (int64_t k = 0; k < nr/8; k += 32) {
                __m256i v = load32(s + k);
                for (int b = 1; b < 7; ++b) {
                    v = _mm256_xor_si256(v, load32(s + b*nr/8 + k));
                }
                store32(last[i] + k, v);
            }
            pl[i] = last[i];
        }
    }
    __m256i   x[8][2];
    __m256i * a[8] = { acc[0] };
    x[0][0] = x[0][1] = _mm256_setzero_si256();
    int n = 0;
    for (int t = 0; t < nt; ++t) {
        uint8_t v[4] = {};
        for (int i = 0; i < N; ++i) {
            v[i] = h[t]->q[u[i]];
        }
        if (v[0] | v[1] | v[2] | v[3]) {
            x[n][0] = _mm256_set1_epi16((short) (v[0] | v[1] << 8));
            x[n][1] = _mm256_set1_epi16((short) (v[2] | v[3] << 8));
            a[n++]  = acc[t];
        }
    }
    const __m256i sizes = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) an.size));
    const __m256i zero  = _mm256_setzero_si256();
    for (int64_t r = 0; r < nr; r += 32) {
        codes<f.hi_bits> c;
        __m256i v[N];
#pragma GCC unroll 4
        for (int i = 0; i < N; ++i) {
            if (i == 0 || lo[i] != lo[i - 1]) {
                c.set(lo[i] + r, hi[i] + r*f.hi_bits/8);
            }
            v[i] = column_values<T>(an, u[i]%A::NU, c, pl[i] + r/8, sizes);
        }
        const __m256i a0 = _mm256_unpacklo_epi8(v[0], N > 1 ? v[N > 1 ? 1 : 0] : zero);
        const __m256i a1 = _mm256_unpackhi_epi8(v[0], N > 1 ? v[N > 1 ? 1 : 0] : zero);
        const __m256i b0 = N > 2 ? _mm256_unpacklo_epi8(v[N > 2 ? 2 : 0], N > 3 ? v[N > 3 ? 3 : 0] : zero) : zero;
        const __m256i b1 = N > 2 ? _mm256_unpackhi_epi8(v[N > 2 ? 2 : 0], N > 3 ? v[N > 3 ? 3 : 0] : zero) : zero;
        const __m256i * s = sc + r/8;
        for (int t = 0; t < (ONE ? 1 : n); ++t) {
            // two products of at most 255*62 fit into 16 bits, 4 do not
            const __m256i p0 = _mm256_maddubs_epi16(x[t][0], a0);
            const __m256i p1 = _mm256_maddubs_epi16(x[t][0], a1);
            const __m256i q0 = N > 2 ? _mm256_maddubs_epi16(x[t][1], b0) : zero;
            const __m256i q1 = N > 2 ? _mm256_maddubs_epi16(x[t][1], b1) : zero;
            __m256i * y = a[t] + r/8;
            y[0] = _mm256_add_epi32(y[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(p0, q0), s[0]));
            y[1] = _mm256_add_epi32(y[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(p0, q0), s[1]));
            y[2] = _mm256_add_epi32(y[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(p1, q1), s[2]));
            y[3] = _mm256_add_epi32(y[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(p1, q1), s[3]));
        }
    }
}

// a block of 256 columns, acc: [4*nr/32] per hidden row, zero at the start
template <ggml_type T>
static void down_block_columns(const uint8_t * p, int64_t nr, int nt, const hidden * const * h, __m256i * const * acc) {
    constexpr form f = form_of<T>::f;
    static const answers<T> an;

    column_call calls[QK_K];
    int first[QK_K/16 + 1]; // the first call of a scale group
    int n_calls = 0;
    const int n_groups = QK_K/f.scale_group;
    for (int s = 0; s < n_groups; ++s) {
        first[s] = n_calls;
        uint32_t m = 0; // the columns that a hidden row uses
        for (int t = 0; t < nt; ++t) {
            m |= f.scale_group == 32 ? h[t]->on[s] : h[t]->on[s/2] >> 16*(s%2) & 0xffff;
        }
        while (m != 0) {
            column_call & c = calls[n_calls++];
            c.n = 0;
            for (; c.n < 4 && m != 0; m &= m - 1) {
                c.u[c.n++] = (uint8_t) (s*f.scale_group + __builtin_ctz(m));
            }
        }
    }
    first[n_groups] = n_calls;

    // the parts that a call reads
    const auto fetch = [&](const column_call & c) {
        int last = -1;
        for (int i = 0; i < c.n; ++i) {
            const int g = c.u[i]/8;
            const int j = c.u[i]%8/answers<T>::NU;
            const uint8_t * q = p + f.groups(nr) + g*f.group(nr);
            const uint8_t * s = q + f.sign(nr);
            if (last != 2*g + j) {
                last = 2*g + j;
                prefetch(q + j*nr, nr);
                if (f.hi_bits > 0) {
                    prefetch(q + f.hi(nr) + j*f.hi_bits*nr/8, f.hi_bits*nr/8);
                }
            }
            if (f.n_sign == 7 && c.u[i]%8 == 7) {
                prefetch(s, f.n_sign*nr/8);
            } else {
                prefetch(s + c.u[i]%8*nr/8, nr/8);
            }
        }
    };
    for (int k = 0; k < std::min(n_calls, 2); ++k) {
        fetch(calls[k]);
    }

    alignas(32) __m256i sc[max_rows/8];
    for (int s = 0; s < n_groups; ++s) {
        if (first[s] == first[s + 1]) {
            continue;
        }
        const uint8_t * ps = p + f.scales(nr) + s*nr/2;
        const __m256i   o  = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1));
        const __m128i   m4 = _mm_set1_epi8(15);
        for (int64_t r = 0; r < nr; r += 32) {
            // 2 s + 1, twice per row, in the order of the sums
            const __m128i b = _mm_loadu_si128((const __m128i *) (ps + r/2));
            const __m128i l = _mm_and_si128(b, m4);
            const __m128i g = _mm_and_si128(_mm_srli_epi16(b, 4), m4);
            __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l, g)), _mm_unpackhi_epi8(l, g), 1);
            v = _mm256_or_si256(_mm256_add_epi8(v, v), _mm256_set1_epi8(1));
#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                sc[r/8 + k] = _mm256_shuffle_epi8(v, _mm256_or_si256(o, _mm256_and_si256(_mm256_set1_epi16((short) (4*k)), _mm256_set1_epi16(255))));
            }
        }
        for (int k = first[s]; k < first[s + 1]; ++k) {
            if (k + 2 < n_calls) {
                fetch(calls[k + 2]);
            }
            const column_call & c = calls[k];
            if (nt == 1) {
                switch (c.n) {
                    case 1: add_columns<T, 1, true>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 2: add_columns<T, 2, true>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 3: add_columns<T, 3, true>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 4: add_columns<T, 4, true>(an, p, nr, c.u, sc, nt, h, acc); break;
                }
            } else {
                switch (c.n) {
                    case 1: add_columns<T, 1, false>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 2: add_columns<T, 2, false>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 3: add_columns<T, 3, false>(an, p, nr, c.u, sc, nt, h, acc); break;
                    case 4: add_columns<T, 4, false>(an, p, nr, c.u, sc, nt, h, acc); break;
                }
            }
        }
    }
}

// for this number of tokens the single columns are faster than the groups of 8, the results are the same
template <ggml_type T>
static constexpr bool down_single(int nt) {
    return T == GGML_TYPE_IQ2_S ? nt < 2 : T == GGML_TYPE_IQ3_S ? nt < 5 : true;
}

// adds 8 rows: their scales at d times k times the sums
static MOE_RELU_INLINE void add_rows(const uint8_t * d, __m256 k, __m256i sum, float * out) {
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) d)), k), _mm256_cvtepi32_ps(sum));
    __asm__("" : "+x"(y)); // no FMA: the compiler makes one of the two, and the result of a single block must have the same bits
    _mm256_storeu_ps(out, _mm256_add_ps(y, _mm256_loadu_ps(out)));
}

// the blocks [b0, b1) of a down matrix with nr rows, a multiple of 32, times nt hidden rows: added to out[t][0 .. nr - 1]
// h[t]: the blocks of hidden units from b0 on
// the sum of the results of single blocks, in their order, gives the same bits
template <ggml_type T, bool SINGLE>
static void down_columns_n(const uint8_t * w, int64_t nr, int b0, int b1, int nt, const hidden * const * h, float * const * out) {
    constexpr form f = form_of<T>::f;
    const int64_t size_group = f.group(nr);
    const int64_t size_block = f.block(nr);
    const int     g_scale    = f.scale_group/8;

    alignas(32) int16_t scale[4*max_rows]; // 4 times per row
    alignas(32) int32_t acc[8][2*max_rows];

    for (int b = b0; b < b1; ++b) {
        const uint8_t * p = w + b*size_block;

        // the groups that a hidden row uses
        int list[32], n_list = 0;
        for (int g = 0; g < 32; ++g) {
            bool any = false;
            for (int t = 0; t < nt; ++t) {
                any = any || h[t][b - b0].group(g) != 0;
            }
            if (any) {
                list[n_list++] = g;
            }
        }
        if (n_list == 0) {
            continue;
        }
        if (SINGLE) {
            const hidden * hb[8];
            __m256i *      ab[8];
            for (int t = 0; t < nt; ++t) {
                hb[t] = &h[t][b - b0];
                ab[t] = (__m256i *) acc[t];
                memset(acc[t], 0, nr*sizeof(int32_t));
            }
            down_block_columns<T>(p, nr, nt, hb, ab);
            for (int t = 0; t < nt; ++t) {
                const __m256 k = _mm256_set1_ps(hb[t]->d*form_of<T>::k);
                for (int64_t r = 0; r < nr; r += 32) {
                    const __m256i * y = ab[t] + r/8;
                    add_rows(p + 2*r,      k, _mm256_permute2x128_si256(y[0], y[1], 0x20), out[t] + r);
                    add_rows(p + 2*r + 16, k, _mm256_permute2x128_si256(y[2], y[3], 0x20), out[t] + r + 8);
                    add_rows(p + 2*r + 32, k, _mm256_permute2x128_si256(y[0], y[1], 0x31), out[t] + r + 16);
                    add_rows(p + 2*r + 48, k, _mm256_permute2x128_si256(y[2], y[3], 0x31), out[t] + r + 24);
                }
            }
            continue;
        }
        for (int l = 0; l < std::min(n_list, 2); ++l) {
            prefetch(p + f.groups(nr) + list[l]*size_group, size_group);
        }
        for (int t = 0; t < nt; ++t) {
            memset(acc[t], 0, 2*nr*sizeof(int32_t));
        }
        int s_last = -1;
        for (int l = 0; l < n_list; ++l) {
            const int g = list[l];
            const int s = g/g_scale;
            if (s != s_last) {
                s_last = s;
                const uint8_t * ps = p + f.scales(nr) + s*nr/2;
                const __m256i o = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1);
                for (int64_t r = 0; r < nr; r += 16) {
                    const __m256i v = _mm256_broadcastsi128_si256(scales16::odd4(_mm_loadl_epi64((const __m128i *) (ps + r/2))));
                    _mm256_store_si256((__m256i *) (scale + 4*r),      _mm256_shuffle_epi8(v, o));
                    _mm256_store_si256((__m256i *) (scale + 4*r + 16), _mm256_shuffle_epi8(v, _mm256_or_si256(o, _mm256_set1_epi8(4))));
                    _mm256_store_si256((__m256i *) (scale + 4*r + 32), _mm256_shuffle_epi8(v, _mm256_or_si256(o, _mm256_set1_epi8(8))));
                    _mm256_store_si256((__m256i *) (scale + 4*r + 48), _mm256_shuffle_epi8(v, _mm256_or_si256(o, _mm256_set1_epi8(12))));
                }
            }
            if (l + 2 < n_list) {
                prefetch(p + f.groups(nr) + list[l + 2]*size_group, size_group);
            }

            uint64_t  x[8];
            int32_t * a[8];
            int n = 0;
            for (int t = 0; t < nt; ++t) {
                if (h[t][b - b0].group(g) != 0) {
                    memcpy(&x[n], h[t][b - b0].q + 8*g, 8);
                    a[n++] = acc[t];
                }
            }
            const uint8_t * q = p + f.groups(nr) + g*size_group;
            switch (n) {
                case 1: down_group<T, 1>(q, nr, scale, x, a); break;
                case 2: down_group<T, 2>(q, nr, scale, x, a); break;
                case 3: down_group<T, 3>(q, nr, scale, x, a); break;
                case 4: down_group<T, 4>(q, nr, scale, x, a); break;
                case 5: down_group<T, 5>(q, nr, scale, x, a); break;
                case 6: down_group<T, 6>(q, nr, scale, x, a); break;
                case 7: down_group<T, 7>(q, nr, scale, x, a); break;
                case 8: down_group<T, 8>(q, nr, scale, x, a); break;
                default: break;
            }
        }
        for (int t = 0; t < nt; ++t) {
            const __m256 k = _mm256_set1_ps(h[t][b - b0].d*form_of<T>::k);
            for (int64_t r = 0; r < nr; r += 8) {
                const __m256i v = _mm256_hadd_epi32(_mm256_load_si256((const __m256i *) (acc[t] + 2*r)), _mm256_load_si256((const __m256i *) (acc[t] + 2*r + 8)));
                add_rows(p + 2*r, k, _mm256_permute4x64_epi64(v, 0xd8), out[t] + r);
            }
        }
    }
}

typedef void (*down_columns_t)(const uint8_t * w, int64_t nr, int b0, int b1, int nt, const hidden * const * h, float * const * out);

template <ggml_type T>
static void down_columns(const uint8_t * w, int64_t nr, int b0, int b1, int nt, const hidden * const * h, float * const * out) {
    for (; nt > 0; nt -= 8, h += 8, out += 8) {
        const int n = std::min(nt, 8);
        if (down_single<T>(n)) {
            down_columns_n<T, true>(w, nr, b0, b1, n, h, out);
        } else {
            down_columns_n<T, false>(w, nr, b0, b1, n, h, out);
        }
    }
}

static inline down_columns_t get_down_columns(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: return down_columns<GGML_TYPE_IQ2_XXS>;
        case GGML_TYPE_IQ2_XS:  return down_columns<GGML_TYPE_IQ2_XS>;
        case GGML_TYPE_IQ2_S:   return down_columns<GGML_TYPE_IQ2_S>;
        case GGML_TYPE_IQ3_XXS: return down_columns<GGML_TYPE_IQ3_XXS>;
        case GGML_TYPE_IQ3_S:   return down_columns<GGML_TYPE_IQ3_S>;
        default:                return nullptr;
    }
}

// ---- rows as in the model file <-> columns

// 32 x 32 bytes
static inline void transpose32(const uint8_t (*src)[32], uint8_t (*dst)[32]) {
    for (int h = 0; h < 2; ++h) {
        __m256i a[16], b[16];
        for (int i = 0; i < 16; ++i) {
            a[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i *) (src[i] + 16*h))), _mm_load_si128((const __m128i *) (src[i + 16] + 16*h)), 1);
        }
        // 4 times the perfect shuffle of the 16 rows
        for (int k = 0; k < 2; ++k) {
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) {
                b[2*i]     = _mm256_unpacklo_epi8(a[i], a[i + 8]);
                b[2*i + 1] = _mm256_unpackhi_epi8(a[i], a[i + 8]);
            }
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) {
                a[2*i]     = _mm256_unpacklo_epi8(b[i], b[i + 8]);
                a[2*i + 1] = _mm256_unpackhi_epi8(b[i], b[i + 8]);
            }
        }
        for (int i = 0; i < 16; ++i) {
            _mm256_store_si256((__m256i *) dst[i + 16*h], a[i]);
        }
    }
}

// the parts of 32 blocks: a byte per row (first index) and group of 8 columns, or the other way round
struct alignas(32) parts {
    uint8_t lo[2][32][32]; // the low 8 bits of the indices
    uint8_t hi[2][32][32]; // the high bits
    uint8_t sg[32][32];    // the signs, 7 or 8 bits
};

// 4 bits per scale: n bytes per row -> a row of 16 bytes per scale, for 32 rows
static inline void scales_to_columns(const uint8_t * const * rows, int n, uint8_t * dst, int64_t stride) {
    for (int r = 0; r < 32; r += 2) {
        uint64_t a = 0, b = 0;
        memcpy(&a, rows[r],     n);
        memcpy(&b, rows[r + 1], n);
        const uint64_t m = 0x0f0f0f0f0f0f0f0full;
        const uint64_t e = (a & m) | (b & m) << 4;
        const uint64_t o = (a >> 4 & m) | (b & ~m);
        for (int i = 0; i < n; ++i) {
            dst[(2*i    )*stride + r/2] = (uint8_t) (e >> 8*i);
            dst[(2*i + 1)*stride + r/2] = (uint8_t) (o >> 8*i);
        }
    }
}

static inline void scales_to_rows(const uint8_t * src, int64_t stride, uint8_t * const * rows, int n) {
    for (int r = 0; r < 32; r += 2) {
        uint64_t e = 0, o = 0;
        for (int i = 0; i < n; ++i) {
            e |= (uint64_t) src[(2*i    )*stride + r/2] << 8*i;
            o |= (uint64_t) src[(2*i + 1)*stride + r/2] << 8*i;
        }
        const uint64_t m = 0x0f0f0f0f0f0f0f0full;
        const uint64_t a = (e & m) | (o & m) << 4;
        const uint64_t b = (e >> 4 & m) | (o & ~m);
        memcpy(rows[r],     &a, n);
        memcpy(rows[r + 1], &b, n);
    }
}

// the reverse of spread7
static MOE_RELU_INLINE __m256i gather7(__m256i b) {
    const __m256i b01 = _mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_srli_epi32(b, 1), _mm256_set1_epi32(0x7f << 7)));
    const __m256i b23 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), _mm256_set1_epi32(0x7f << 14)), _mm256_and_si256(_mm256_srli_epi32(b, 3), _mm256_set1_epi32(0x7f << 21)));
    return _mm256_or_si256(b01, b23);
}

template <ggml_type T> struct block_of;
template <> struct block_of<GGML_TYPE_IQ2_XXS> { typedef block_iq2_xxs type; };
template <> struct block_of<GGML_TYPE_IQ2_XS>  { typedef block_iq2_xs  type; };
template <> struct block_of<GGML_TYPE_IQ2_S>   { typedef block_iq2_s   type; };
template <> struct block_of<GGML_TYPE_IQ3_XXS> { typedef block_iq3_xxs type; };
template <> struct block_of<GGML_TYPE_IQ3_S>   { typedef block_iq3_s   type; };

// the parts of row r, sc: up to 8 bytes of scales
static MOE_RELU_INLINE void read_block(const block_iq2_xxs & w, parts & x, int r, uint8_t * sc) {
    const __m256 a = _mm256_loadu_ps((const float *) w.qs);
    const __m256 b = _mm256_loadu_ps((const float *) w.qs + 8);
    const __m256i i = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), 0xd8);
    const __m256i s = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xdd)), 0xd8);
    store32(x.lo[0][r], i);
    store32(x.sg[r], spread7(s));
    alignas(32) uint32_t v[8];
    store32(v, _mm256_srli_epi32(s, 28));
    for (int k = 0; k < 4; ++k) {
        sc[k] = (uint8_t) (v[2*k] | v[2*k + 1] << 4);
    }
}
static MOE_RELU_INLINE void write_block(block_iq2_xxs & w, const parts & x, int r, const uint8_t * sc) {
    const __m256i i = _mm256_permute4x64_epi64(load32(x.lo[0][r]), 0xd8);
    alignas(32) uint32_t v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = (uint32_t) (sc[k/2] >> 4*(k%2) & 15) << 28;
    }
    const __m256i s = _mm256_permute4x64_epi64(_mm256_or_si256(gather7(load32(x.sg[r])), load32(v)), 0xd8);
    store32(w.qs,                       _mm256_unpacklo_epi32(i, s));
    store32((uint8_t *) w.qs + 32,      _mm256_unpackhi_epi32(i, s));
}

static MOE_RELU_INLINE void read_block(const block_iq2_xs & w, parts & x, int r, uint8_t * sc) {
    const __m256i a = load32(w.qs);
    const __m256i b = load32(w.qs + 16);
    const __m256i m = _mm256_set1_epi16(255);
    store32(x.lo[0][r], _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(a, m), _mm256_and_si256(b, m)), 0xd8));
    const __m256i h = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8)), 0xd8);
    store32(x.hi[0][r], _mm256_and_si256(h, _mm256_set1_epi8(1)));
    store32(x.sg[r],    _mm256_and_si256(_mm256_srli_epi16(h, 1), _mm256_set1_epi8(127)));
    memcpy(sc, w.scales, 8);
}
static MOE_RELU_INLINE void write_block(block_iq2_xs & w, const parts & x, int r, const uint8_t * sc) {
    const __m256i sg = load32(x.sg[r]);
    const __m256i h  = _mm256_permute4x64_epi64(_mm256_or_si256(_mm256_add_epi8(sg, sg), load32(x.hi[0][r])), 0xd8);
    const __m256i l  = _mm256_permute4x64_epi64(load32(x.lo[0][r]), 0xd8);
    store32(w.qs,      _mm256_unpacklo_epi8(l, h));
    store32(w.qs + 16, _mm256_unpackhi_epi8(l, h));
    memcpy(w.scales, sc, 8);
}

static MOE_RELU_INLINE void read_block(const block_iq2_s & w, parts & x, int r, uint8_t * sc) {
    store32(x.lo[0][r], load32(w.qs));
    store32(x.sg[r],    load32(w.qs + 32));
    // 2 bits per group: a dword per byte, a shift for each of its bytes
    const __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) w.qh));
    const __m256i v = _mm256_or_si256(_mm256_or_si256(h, _mm256_slli_epi32(h, 6)), _mm256_or_si256(_mm256_slli_epi32(h, 12), _mm256_slli_epi32(h, 18)));
    store32(x.hi[0][r], _mm256_and_si256(v, _mm256_set1_epi8(3)));
    memcpy(sc, w.scales, 8);
}
static MOE_RELU_INLINE void write_block(block_iq2_s & w, const parts & x, int r, const uint8_t * sc) {
    store32(w.qs,      load32(x.lo[0][r]));
    store32(w.qs + 32, load32(x.sg[r]));
    const __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(load32(x.hi[0][r]), _mm256_set1_epi16(0x0401)), _mm256_set1_epi32(0x00100001));
    const __m128i t = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storel_epi64((__m128i *) w.qh, _mm_packus_epi16(t, t));
    memcpy(w.scales, sc, 8);
}

// two indices per group: the even ones, then the odd ones
static MOE_RELU_INLINE void read_pairs(const uint8_t * qs, parts & x, int r) {
    const __m256i a = load32(qs);
    const __m256i b = load32(qs + 32);
    const __m256i m = _mm256_set1_epi16(255);
    store32(x.lo[0][r], _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(a, m), _mm256_and_si256(b, m)), 0xd8));
    store32(x.lo[1][r], _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8)), 0xd8));
}
static MOE_RELU_INLINE void write_pairs(uint8_t * qs, const parts & x, int r) {
    const __m256i a = _mm256_permute4x64_epi64(load32(x.lo[0][r]), 0xd8);
    const __m256i b = _mm256_permute4x64_epi64(load32(x.lo[1][r]), 0xd8);
    store32(qs,      _mm256_unpacklo_epi8(a, b));
    store32(qs + 32, _mm256_unpackhi_epi8(a, b));
}

static MOE_RELU_INLINE void read_block(const block_iq3_xxs & w, parts & x, int r, uint8_t * sc) {
    read_pairs(w.qs, x, r);
    const __m256i s = load32(w.qs + 64);
    store32(x.sg[r], spread7(s));
    alignas(32) uint32_t v[8];
    store32(v, _mm256_srli_epi32(s, 28));
    for (int k = 0; k < 4; ++k) {
        sc[k] = (uint8_t) (v[2*k] | v[2*k + 1] << 4);
    }
}
static MOE_RELU_INLINE void write_block(block_iq3_xxs & w, const parts & x, int r, const uint8_t * sc) {
    write_pairs(w.qs, x, r);
    alignas(32) uint32_t v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = (uint32_t) (sc[k/2] >> 4*(k%2) & 15) << 28;
    }
    store32(w.qs + 64, _mm256_or_si256(gather7(load32(x.sg[r])), load32(v)));
}

static MOE_RELU_INLINE void read_block(const block_iq3_s & w, parts & x, int r, uint8_t * sc) {
    read_pairs(w.qs, x, r);
    uint64_t h;
    memcpy(&h, w.qh, 8);
    // bit 2 g + j is the high bit of index j of group g
    const __m256i place = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i v     = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long) h), place);
    const __m256i one   = _mm256_set1_epi8(1);
    store32(x.hi[0][r], _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, _mm256_set1_epi32(0x40100401)),       _mm256_setzero_si256()), one));
    store32(x.hi[1][r], _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, _mm256_set1_epi32((int) 0x80200802)), _mm256_setzero_si256()), one));
    store32(x.sg[r], load32(w.signs));
    memcpy(sc, w.scales, 4);
}
static MOE_RELU_INLINE void write_block(block_iq3_s & w, const parts & x, int r, const uint8_t * sc) {
    write_pairs(w.qs, x, r);
    const __m256i b = _mm256_or_si256(load32(x.hi[0][r]), _mm256_add_epi8(load32(x.hi[1][r]), load32(x.hi[1][r]))); // 2 bits per group
    const __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(b, _mm256_set1_epi16(0x0401)), _mm256_set1_epi32(0x00100001));
    const __m128i t = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storel_epi64((__m128i *) w.qh, _mm_packus_epi16(t, t));
    store32(w.signs, load32(x.sg[r]));
    memcpy(w.scales, sc, 4);
}

// a down matrix with nr rows (a multiple of 32) of n weights, as in the model file -> by columns
// src has the rows from r_first on, those before r_last are converted. Both are multiples of 32
template <ggml_type T>
static void to_columns(const void * src, uint8_t * dst, int64_t nr, int64_t n, int64_t r_first, int64_t r_last) {
    typedef typename block_of<T>::type block;
    constexpr form f = form_of<T>::f;
    const int64_t nb         = n/QK_K;
    const int64_t size_group = f.group(nr);
    const int     n_sc       = QK_K/f.scale_group/2; // bytes of scales per row
    parts x, y;
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t * p = dst + b*f.block(nr);
        for (int64_t r0 = r_first; r0 < r_last; r0 += 32) {
            uint8_t sc[32][8];
            const uint8_t * ps[32];
            for (int r = 0; r < 32; ++r) {
                const block & w = ((const block *) src)[(r0 - r_first + r)*nb + b];
                _mm_prefetch((const char *) (&w + nb*16), _MM_HINT_T0);
                memcpy(p + 2*(r0 + r), &w.d, 2);
                read_block(w, x, r, sc[r]);
                ps[r] = sc[r];
            }
            scales_to_columns(ps, n_sc, p + f.scales(nr) + r0/2, nr/2);
            for (int j = 0; j < f.n_idx; ++j) {
                transpose32(x.lo[j], y.lo[j]);
                if (f.hi_bits) {
                    transpose32(x.hi[j], y.hi[j]);
                }
            }
            transpose32(x.sg, y.sg);
            for (int g = 0; g < 32; ++g) {
                uint8_t * q = p + f.groups(nr) + g*size_group;
                for (int j = 0; j < f.n_idx; ++j) {
                    store32(q + j*nr + r0, load32(y.lo[j][g]));
                    const __m256i h = load32(y.hi[j][g]);
                    if (f.hi_bits == 1) {
                        const int32_t m = _mm256_movemask_epi8(_mm256_slli_epi16(h, 7));
                        memcpy(q + f.hi(nr) + j*nr/8 + r0/8, &m, 4);
                    }
                    if (f.hi_bits == 2) {
                        const __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_set1_epi16(0x0401)), _mm256_set1_epi32(0x00100001));
                        const __m128i t = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                        _mm_storel_epi64((__m128i *) (q + f.hi(nr) + r0/4), _mm_packus_epi16(t, t));
                    }
                }
                __m256i s = load32(y.sg[g]);
                if (f.n_sign == 7) {
                    s = _mm256_add_epi8(s, s);
                }
                for (int u = f.n_sign - 1; u >= 0; --u) {
                    const int32_t m = _mm256_movemask_epi8(s);
                    memcpy(q + f.sign(nr) + u*nr/8 + r0/8, &m, 4);
                    s = _mm256_add_epi8(s, s);
                }
            }
        }
    }
}

// and back, the same bytes as in the model file
template <ggml_type T>
static void to_rows(const uint8_t * src, void * dst, int64_t nr, int64_t n, int64_t r_first, int64_t r_last) {
    typedef typename block_of<T>::type block;
    constexpr form f = form_of<T>::f;
    const int64_t nb         = n/QK_K;
    const int64_t size_group = f.group(nr);
    const int     n_sc       = QK_K/f.scale_group/2;
    parts x, y;
    for (int64_t r0 = r_first; r0 < r_last; r0 += 32) {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * p = src + b*f.block(nr);
            for (int g = 0; g < 32; ++g) {
                const uint8_t * q = p + f.groups(nr) + g*size_group;
                for (int j = 0; j < f.n_idx; ++j) {
                    store32(y.lo[j][g], load32(q + j*nr + r0));
                    if (f.hi_bits == 1) {
                        store32(y.hi[j][g], _mm256_and_si256(signs32(q + f.hi(nr) + j*nr/8 + r0/8), _mm256_set1_epi8(1)));
                    }
                    if (f.hi_bits == 2) {
                        const __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q + f.hi(nr) + r0/4)));
                        const __m256i v = _mm256_or_si256(_mm256_or_si256(h, _mm256_slli_epi32(h, 6)), _mm256_or_si256(_mm256_slli_epi32(h, 12), _mm256_slli_epi32(h, 18)));
                        store32(y.hi[j][g], _mm256_and_si256(v, _mm256_set1_epi8(3)));
                    }
                }
                alignas(32) uint32_t pl[8] = {};
                for (int u = 0; u < f.n_sign; ++u) {
                    memcpy(&pl[u], q + f.sign(nr) + u*nr/8 + r0/8, 4);
                }
                store32(y.sg[g], planes_to_bytes(load32(pl)));
            }
            for (int j = 0; j < f.n_idx; ++j) {
                transpose32(y.lo[j], x.lo[j]);
                if (f.hi_bits) {
                    transpose32(y.hi[j], x.hi[j]);
                }
            }
            transpose32(y.sg, x.sg);
            uint8_t sc[32][8] = {};
            uint8_t * ps[32];
            for (int r = 0; r < 32; ++r) {
                ps[r] = sc[r];
            }
            scales_to_rows(p + f.scales(nr) + r0/2, nr/2, ps, n_sc);
            for (int r = 0; r < 32; ++r) {
                block & w = ((block *) dst)[(r0 - r_first + r)*nb + b];
                memcpy(&w.d, p + 2*(r0 + r), 2);
                write_block(w, x, r, sc[r]);
            }
        }
    }
}

} // namespace moe_relu

#endif

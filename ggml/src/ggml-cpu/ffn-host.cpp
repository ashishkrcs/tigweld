#define GGML_COMMON_IMPL_C
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "few-rows.h"
#include "vec.h"
#include "moe-host-x86.h"
#include "win-compat.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#if defined(__x86_64__)
#include <cpuid.h>
#include <x86intrin.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

// Some neurons of a SwiGLU FFN, computed by the CPU in one op.
// The matrices are packed without loss: 8 rows side by side, so that a vector has 4 values of each row and no sum goes across a vector.
// The grids of the IQ types become codes that a few shuffles turn into values: three values of 6 in a byte, or two of 16.

#if defined(GGML_MOE_HOST_FAST)

namespace {

using moe_x86::block_x;

constexpr int     ROWS   = 8;
constexpr int64_t UNIT   = 16; // a thread takes 1 to MAX_UNITS units of rows at a time
constexpr int64_t MAX_UNITS = 4;
constexpr int64_t CHUNK  = UNIT*MAX_UNITS;
constexpr int     MAX_NR = 8;

enum pack_kind {
    PACK_NONE,
    PACK_2, // 2 bits per value, a scale per 64 values (Q2_0)
    PACK_3, // three values in a byte (IQ1, IQ2)
    PACK_4, // 4 bits per value (IQ3)
    PACK_K, // the rows as they are (Q2_K, Q3_K)
};

struct pack_info {
    pack_kind kind;
    int       n_scales; // of 4 bits per 256 values
    int       bias;     // added to the values, the largest one
    float     factor;
    int       n_values;
    int8_t    values[16];

    size_t block_size() const;
};

const pack_info & get_info(ggml_type type) {
    static const pack_info none  = { PACK_NONE,  0,  0, 0.0f,   0, {} };
    static const pack_info k     = { PACK_K,     0,  0, 0.0f,   0, {} };
    static const pack_info q2_0  = { PACK_2,     0,  1, 1.0f,   4, { -1, 0, 1, 2 } };
    static const pack_info iq1s  = { PACK_3,     8,  9, 0.125f, 6, { -9, -7, -1, 1, 7, 9 } };
    static const pack_info iq1m  = { PACK_3,    16,  9, 0.125f, 6, { -9, -7, -1, 1, 7, 9 } };
    static const pack_info iq2xx = { PACK_3,     8, 43, 0.125f, 6, { -43, -25, -8, 8, 25, 43 } };
    static const pack_info iq2   = { PACK_3,    16, 43, 0.125f, 6, { -43, -25, -8, 8, 25, 43 } };
    static const pack_info iq3xx = { PACK_4,     8, 62, 0.25f, 16, { -62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62 } };
    static const pack_info iq3s  = { PACK_4,     8, 15, 1.0f,  16, { -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15 } };
    switch (type) {
        case GGML_TYPE_Q2_0:    return q2_0;
        case GGML_TYPE_IQ1_S:   return iq1s;
        case GGML_TYPE_IQ1_M:   return iq1m;
        case GGML_TYPE_IQ2_XXS: return iq2xx;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return iq2;
        case GGML_TYPE_IQ3_XXS: return iq3xx;
        case GGML_TYPE_IQ3_S:   return iq3s;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:    return k;
        default:                return none;
    }
}

// 256 values: d[] has one scale, or one per 64 values with PACK_2
struct plain_block {
    int8_t      v[QK_K];
    uint8_t     s[QK_K/16]; // the scale is 2*s + 1
    ggml_fp16_t d[4];
};

void set_signed(int8_t * v, const void * grid, int n, uint32_t signs) {
    for (int j = 0; j < n; ++j) {
        const int g = ((const uint8_t *) grid)[j];
        v[j] = (int8_t) (signs >> j & 1 ? -g : g);
    }
}

// the 8th sign makes the number of negative values even
uint32_t with_parity(uint32_t s) {
    s &= 127;
    return s | ((__builtin_popcount(s) & 1) << 7);
}

void set_ternary(int8_t * v, uint32_t index, bool minus) {
    const int8_t * g = (const int8_t *) (iq1s_grid + index);
    for (int j = 0; j < 8; ++j) {
        v[j] = (int8_t) (8*g[j] + (minus ? -1 : 1));
    }
}

void read_block(ggml_type type, const char * p, plain_block & y) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: {
            const auto * b = (const block_iq2_xxs *) p;
            y.d[0] = b->d;
            for (int i = 0; i < 8; ++i) {
                uint32_t q[2];
                memcpy(q, b->qs + 4*i, sizeof(q));
                for (int l = 0; l < 4; ++l) {
                    set_signed(y.v + 32*i + 8*l, iq2xxs_grid + (q[0] >> 8*l & 255), 8, with_parity(q[1] >> 7*l));
                }
                y.s[2*i] = y.s[2*i + 1] = q[1] >> 28;
            }
        } break;
        case GGML_TYPE_IQ2_XS: {
            const auto * b = (const block_iq2_xs *) p;
            y.d[0] = b->d;
            for (int l = 0; l < 32; ++l) {
                set_signed(y.v + 8*l, iq2xs_grid + (b->qs[l] & 511), 8, with_parity(b->qs[l] >> 9));
            }
            for (int i = 0; i < 16; ++i) {
                y.s[i] = b->scales[i/2] >> 4*(i%2) & 15;
            }
        } break;
        case GGML_TYPE_IQ2_S: {
            const auto * b = (const block_iq2_s *) p;
            y.d[0] = b->d;
            for (int l = 0; l < 32; ++l) {
                set_signed(y.v + 8*l, iq2s_grid + (b->qs[l] | (b->qh[l/4] >> 2*(l%4) & 3) << 8), 8, b->qs[QK_K/8 + l]);
            }
            for (int i = 0; i < 16; ++i) {
                y.s[i] = b->scales[i/2] >> 4*(i%2) & 15;
            }
        } break;
        case GGML_TYPE_IQ3_XXS: {
            const auto * b = (const block_iq3_xxs *) p;
            y.d[0] = b->d;
            for (int i = 0; i < 8; ++i) {
                uint32_t a;
                memcpy(&a, b->qs + QK_K/4 + 4*i, sizeof(a));
                for (int l = 0; l < 4; ++l) {
                    const uint32_t signs = with_parity(a >> 7*l);
                    set_signed(y.v + 32*i + 8*l + 0, iq3xxs_grid + b->qs[8*i + 2*l + 0], 4, signs);
                    set_signed(y.v + 32*i + 8*l + 4, iq3xxs_grid + b->qs[8*i + 2*l + 1], 4, signs >> 4);
                }
                y.s[2*i] = y.s[2*i + 1] = a >> 28;
            }
        } break;
        case GGML_TYPE_IQ3_S: {
            const auto * b = (const block_iq3_s *) p;
            y.d[0] = b->d;
            for (int l = 0; l < 64; ++l) {
                set_signed(y.v + 4*l, iq3s_grid + (b->qs[l] | (b->qh[l/8] >> l%8 & 1) << 8), 4, b->signs[l/2] >> 4*(l%2));
            }
            for (int i = 0; i < 16; ++i) {
                y.s[i] = b->scales[i/4] >> 4*(i/2%2) & 15;
            }
        } break;
        case GGML_TYPE_IQ1_S: {
            const auto * b = (const block_iq1_s *) p;
            y.d[0] = b->d;
            for (int l = 0; l < 32; ++l) {
                const uint32_t qh = b->qh[l/4];
                set_ternary(y.v + 8*l, b->qs[l] | (qh >> 3*(l%4) & 7) << 8, qh & 0x8000);
            }
            for (int i = 0; i < 16; ++i) {
                y.s[i] = b->qh[i/2] >> 12 & 7;
            }
        } break;
        case GGML_TYPE_IQ1_M: {
            const auto * b = (const block_iq1_m *) p;
            uint16_t sc[4];
            memcpy(sc, b->scales, sizeof(sc));
            y.d[0] = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            for (int l = 0; l < 32; ++l) {
                const uint32_t qh = b->qh[l/2] >> 4*(l%2);
                set_ternary(y.v + 8*l, b->qs[l] | (qh & 7) << 8, qh & 8);
            }
            for (int i = 0; i < 16; ++i) {
                y.s[i] = sc[i/4] >> 3*(i%4) & 7;
            }
        } break;
        case GGML_TYPE_Q2_0: {
            const auto * b = (const block_q2_0 *) p;
            for (int i = 0; i < 4; ++i) {
                y.d[i] = b[i].d;
                for (int j = 0; j < 64; ++j) {
                    y.v[64*i + j] = (int8_t) ((b[i].qs[j/4] >> 2*(j%4) & 3) - 1);
                }
            }
        } break;
        default: GGML_ABORT("type");
    }
}

// 256 values of 8 rows: the codes of 64 vectors, then a float16 per row and 64 values (PACK_2) or 256 values, then 8 bytes per two scales
constexpr size_t code_bytes(pack_kind kind) {
    return kind == PACK_2 ? 16*32 : kind == PACK_3 ? 21*32 + 16 : 32*32;
}

size_t pack_info::block_size() const {
    return code_bytes(kind) + (kind == PACK_2 ? 4*16 : 16) + 4*n_scales;
}

// Which value of a row is at place i. A vector has the places 4*j to 4*j + 3 of each row.
// The two int16 sums of a row belong to the first and the last 16 of 32 values, so one multiplication takes both scales
constexpr int value_at(int i) {
    return i/32*32 + i/2%2*16 + i/4%8*2 + i%2;
}

// Three values of 6 in a byte with the halves h and l: SIX_T[(a + b) % 16] with a + b = F[h] + G[l], G[h] + F[l] and K[h] + F[l]
// a search found the tables, each of the 216 triples has a byte
constexpr uint8_t SIX_F[16] = {  5,  5,  2,  5,  5,  5,  2, 10, 10,  5, 10, 10, 10,  2, 10,  2 };
constexpr uint8_t SIX_G[16] = { 10, 11, 10,  2,  3, 12, 12,  5,  6,  4,  8, 13,  7, 15, 15, 11 };
constexpr uint8_t SIX_K[16] = {  4,  3, 14, 14,  5,  8, 15,  4,  5, 10, 15,  3, 15, 15,  4,  9 };
constexpr uint8_t SIX_T[16] = {  1,  3,  4,  3,  2,  4,  3,  2,  4,  5,  1,  3,  5,  0,  1,  0 };

struct six_codes {
    uint8_t of[6*6*6];
    uint8_t half[6]; // of a value alone, with h = 0

    six_codes() {
        int n = 0;
        bool seen[6*6*6] = {};
        for (int c = 0; c < 256; ++c) {
            const int h = c >> 4;
            const int l = c & 15;
            const int v = SIX_T[(SIX_F[h] + SIX_G[l]) & 15] + 6*SIX_T[(SIX_G[h] + SIX_F[l]) & 15] + 36*SIX_T[(SIX_K[h] + SIX_F[l]) & 15];
            n += !seen[v];
            seen[v] = true;
            of[v] = (uint8_t) c;
        }
        for (int l = 0; l < 16; ++l) {
            half[SIX_T[(SIX_F[0] + SIX_G[l]) & 15]] = (uint8_t) l;
        }
        GGML_ASSERT(n == 6*6*6);
    }
};

void write_block(const pack_info & info, const plain_block * x, uint8_t * y) {
    static const six_codes six;
    uint8_t code_of[256] = {};
    for (int i = 0; i < info.n_values; ++i) {
        code_of[(uint8_t) info.values[i]] = (uint8_t) i;
    }
    memset(y, 0, info.block_size());
    for (int b = 0; b < 32; ++b) {
        uint8_t c[QK_K/4];
        for (int j = 0; j < QK_K/4; ++j) {
            c[j] = code_of[(uint8_t) x[b/4].v[value_at(4*j + b%4)]];
        }
        switch (info.kind) {
            case PACK_2:
                for (int j = 0; j < 64; ++j) {
                    y[32*(j/4) + b] |= c[j] << 2*(j%4);
                }
                break;
            case PACK_3:
                for (int j = 0; j < 63; j += 3) {
                    y[32*(j/3) + b] = six.of[c[j] + 6*c[j + 1] + 36*c[j + 2]];
                }
                y[32*21 + b/2] |= six.half[c[63]] << 4*(b%2);
                break;
            case PACK_4:
                for (int j = 0; j < 64; ++j) {
                    y[32*(j/2) + b] |= c[j] << 4*(j%2);
                }
                break;
            default: GGML_ABORT("kind");
        }
    }
    y += code_bytes(info.kind);
    for (int i = 0; i < (info.kind == PACK_2 ? 4 : 1); ++i, y += 16) {
        for (int r = 0; r < ROWS; ++r) {
            memcpy(y + 2*r, &x[r].d[i], 2);
        }
    }
    for (int i = 0; i < info.n_scales; ++i) {
        for (int r = 0; r < ROWS; ++r) {
            y[8*(i/2) + r] |= x[r].s[i*(16/info.n_scales)] << 4*(i%2);
        }
    }
}

// after so many vectors the int16 sums go to int32: a sum has 32, 16 or 8 products
constexpr int sum_vectors(pack_kind kind) {
    return kind == PACK_2 ? 16 : kind == PACK_3 ? 8 : 4;
}

// 256 values of an input row in the order of value_at
struct alignas(32) ffn_x {
    struct {
        int8_t  qs[32];
        int32_t bias[2][2]; // for two matrices: the bias times the sums of the values that belong to the two int16 sums of a row, where these sums end
    } unit[QK_K/32];
    float d;
    float pad[7];
};

// the largest sums of the sizes of 8 and of 16 values
void max_sums(const int8_t * qs, int & max8, int & max16) {
    __m256i m8  = _mm256_setzero_si256();
    __m256i m16 = _mm256_setzero_si256();
    for (int i = 0; i < QK_K; i += 32) {
        const __m256i s = _mm256_sad_epu8(_mm256_abs_epi8(_mm256_loadu_si256((const __m256i *) (qs + i))), _mm256_setzero_si256());
        m8  = _mm256_max_epi32(m8,  s);
        m16 = _mm256_max_epi32(m16, _mm256_add_epi32(s, _mm256_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2))));
    }
    alignas(32) int32_t v[2][8];
    _mm256_store_si256((__m256i *) v[0], m8);
    _mm256_store_si256((__m256i *) v[1], m16);
    max8  = std::max(std::max(v[0][0], v[0][2]), std::max(v[0][4], v[0][6]));
    max16 = std::max(v[1][0], v[1][4]);
}

// how much smaller the values have to be so that the int16 sums of the matrix cannot overflow
float room_for(const pack_info & info, int max8, int max16) {
    if (info.kind != PACK_3 && info.kind != PACK_4) {
        return 1.0f;
    }
    const int n     = info.kind == PACK_3 ? 16 : 8;
    const int sum   = info.kind == PACK_3 ? max16 : max8;
    const int limit = 32767/info.bias;
    return sum <= limit ? 1.0f : (limit - 0.5f*n)/(sum + 0.5f*n); // the rounding can add 0.5 to each value
}

// a and b: the matrices, or nullptr
void set_x(ffn_x & y, const int8_t * qs, float d, const pack_info * a, const pack_info * b) {
    __m256i sum[8]; // of 8 values each
    for (int i = 0; i < 8; ++i) {
        const __m256i v  = _mm256_loadu_si256((const __m256i *) (qs + 32*i));
        const __m128i v0 = _mm256_castsi256_si128(v);
        const __m128i v1 = _mm256_extracti128_si256(v, 1);
        _mm_store_si128((__m128i *) y.unit[i].qs,        _mm_unpacklo_epi16(v0, v1));
        _mm_store_si128((__m128i *) (y.unit[i].qs + 16), _mm_unpackhi_epi16(v0, v1));
        sum[i] = _mm256_sub_epi64(_mm256_sad_epu8(_mm256_xor_si256(v, _mm256_set1_epi8(-128)), _mm256_setzero_si256()), _mm256_set1_epi64x(8*128));
    }
    y.d = d;
    const pack_info * m[2] = { a, b };
    for (int j = 0; j < 2; ++j) {
        if (m[j] == nullptr || m[j]->kind == PACK_K) {
            continue;
        }
        const __m256i low  = _mm256_set1_epi64x(0xffff);
        const __m256i bias = _mm256_set1_epi16((short) m[j]->bias);
        const auto pairs = [&](__m256i s) { // the int16 of the values 0 to 7 and 16 to 23, then of the others
            const __m256i p = _mm256_and_si256(_mm256_mullo_epi16(s, bias), low);
            return _mm_shuffle_epi32(_mm_or_si128(_mm256_castsi256_si128(p), _mm_slli_epi64(_mm256_extracti128_si256(p, 1), 16)), _MM_SHUFFLE(3, 1, 2, 0));
        };
        switch (m[j]->kind) {
            case PACK_2:
                for (int i = 0; i < 4; ++i) {
                    const __m256i s = _mm256_add_epi64(sum[2*i], sum[2*i + 1]);
                    y.unit[2*i + 1].bias[j][0] = _mm_cvtsi128_si32(pairs(_mm256_add_epi64(s, _mm256_unpackhi_epi64(s, s))));
                }
                break;
            case PACK_3:
                for (int i = 0; i < 8; ++i) {
                    y.unit[i].bias[j][0] = _mm_cvtsi128_si32(pairs(_mm256_add_epi64(sum[i], _mm256_unpackhi_epi64(sum[i], sum[i]))));
                }
                break;
            default:
                for (int i = 0; i < 8; ++i) {
                    _mm_storel_epi64((__m128i *) y.unit[i].bias[j], pairs(sum[i]));
                }
        }
    }
}

struct tile_tables {
    __m256i value; // of a code, plus the bias
    __m256i f, g, k, t; // PACK_3

    tile_tables(const pack_info & info) {
        uint8_t v[16] = {};
        uint8_t u[16] = {};
        for (int i = 0; i < info.n_values; ++i) {
            v[i] = (uint8_t) (info.values[i] + info.bias);
        }
        for (int i = 0; i < 16; ++i) {
            u[i] = v[SIX_T[i]];
        }
        const auto load = [](const uint8_t * p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) p)); };
        value = load(v);
        f = load(SIX_F);
        g = load(SIX_G);
        k = load(SIX_K);
        t = load(u);
    }
};

#define FFN_INLINE __attribute__((always_inline))

// f(0) to f(N - 1), the numbers are types
template <typename F, int... I>
inline FFN_INLINE void repeat(std::integer_sequence<int, I...>, F && f) {
    (f(std::integral_constant<int, I>()), ...);
}
template <int N, typename F>
inline FFN_INLINE void repeat(F && f) {
    repeat(std::make_integer_sequence<int, N>(), f);
}

// the values plus the bias of the vectors of a block, in this order
template <pack_kind kind>
struct reader {
    const tile_tables & tab;
    __m256i a = _mm256_setzero_si256(); // what the next vectors need
    __m256i b = _mm256_setzero_si256();

    // vector J from w on, half: the bytes of J have one value each
    template <int J>
    inline FFN_INLINE __m256i get(const uint8_t * w, bool half) {
        const __m256i lo4 = _mm256_set1_epi8(15);
        if constexpr (kind == PACK_2) {
            if constexpr (J%4 == 0) {
                a = _mm256_loadu_si256((const __m256i *) (w + 8*J));
                return _mm256_and_si256(a, _mm256_set1_epi8(3));
            } else {
                return _mm256_and_si256(_mm256_srli_epi16(a, 2*(J%4)), _mm256_set1_epi8(3));
            }
        } else if constexpr (kind == PACK_4) {
            if constexpr (J%2 == 0) {
                a = _mm256_loadu_si256((const __m256i *) (w + 16*J));
                return _mm256_shuffle_epi8(tab.value, _mm256_and_si256(a, lo4));
            } else {
                return _mm256_shuffle_epi8(tab.value, _mm256_and_si256(_mm256_srli_epi16(a, 4), lo4));
            }
        } else if constexpr (J%3 == 0) {
            __m256i c;
            if (half) {
                c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (w + 32*(J/3))));
                c = _mm256_and_si256(_mm256_or_si256(c, _mm256_slli_epi16(c, 4)), lo4);
            } else {
                c = _mm256_loadu_si256((const __m256i *) (w + 32*(J/3)));
            }
            const __m256i l = _mm256_and_si256(c, lo4);
            a = _mm256_and_si256(_mm256_srli_epi16(c, 4), lo4);
            b = _mm256_shuffle_epi8(tab.f, l);
            return _mm256_shuffle_epi8(tab.t, _mm256_add_epi8(_mm256_shuffle_epi8(tab.f, a), _mm256_shuffle_epi8(tab.g, l)));
        } else {
            return _mm256_shuffle_epi8(tab.t, _mm256_add_epi8(_mm256_shuffle_epi8(J%3 == 1 ? tab.g : tab.k, a), b));
        }
    }
};

// The products of u with 4 values of an input row, added to s.
// As one piece: the compilers else load the values long before they need them and run out of registers
inline FFN_INLINE __m256i dot4(__m256i u, const int8_t * x) {
    __m256i v;
    __asm__("vpbroadcastd %2, %0\n\tvpmaddubsw %0, %1, %0" : "=&x"(v) : "x"(u), "m"(*(const int32_t *) x));
    return v;
}
inline FFN_INLINE __m256i add_dot4(__m256i s, __m256i u, const int8_t * x) {
    __m256i v;
    __asm__("vpbroadcastd %3, %1\n\tvpmaddubsw %1, %2, %1\n\tvpaddw %1, %0, %0" : "+x"(s), "=&x"(v) : "x"(u), "m"(*(const int32_t *) x));
    return s;
}

inline FFN_INLINE __m256i bias_of(const int32_t * b) {
    return _mm256_castps_si256(_mm256_broadcast_ss((const float *) b));
}

// 2*s + 1 for the first and the last 16 values of unit i of 32 values, as int16 pairs
template <int n_scales>
inline FFN_INLINE __m256i scales_of(const uint8_t * s, int i) {
    const __m256i lo4 = _mm256_set1_epi16(15);
    __m256i v;
    if constexpr (n_scales == 16) {
        v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (s + 8*i)));
        v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    } else {
        v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (s + 8*(i/2))));
        v = _mm256_or_si256(v, _mm256_slli_epi32(v, 16));
        v = i%2 ? _mm256_srli_epi16(v, 4) : v;
    }
    v = _mm256_and_si256(v, lo4);
    return _mm256_add_epi16(_mm256_add_epi16(v, v), _mm256_set1_epi16(1));
}

// what a tile fetches
struct tile_fetch {
    bool memory = false;            // its own weights are not in the cache
    const uint8_t * next = nullptr; // the start of the next weights that are not in the cache
};

// The units of 32 values in a pass of the loop over a block. The passes keep the code small, the decoded instructions of a whole block have no place in their cache.
// PACK_3 has whole bytes after 3 units, its last pass ends after 2
constexpr int pass_units(pack_kind kind) {
    return kind == PACK_2 ? 2 : kind == PACK_3 ? 3 : 1;
}

// 8 rows times NR input rows. The int16 sums can wrap, they fit again without the bias
template <pack_kind kind, int n_scales, int NR>
void tile(const pack_info & info, const tile_tables & tab, const uint8_t * w, int64_t nb, const ffn_x * x, int ibias, float * out, size_t stride_out, tile_fetch fetch) {
    constexpr int    N    = sum_vectors(kind);
    constexpr int    U    = pass_units(kind);
    constexpr size_t size = code_bytes(kind) + (kind == PACK_2 ? 4*16 : 16) + 4*n_scales;
    const __m256 factor = _mm256_set1_ps(info.factor);
    __m256 acc[NR];
    repeat<NR>([&](auto r) FFN_INLINE { acc[r] = _mm256_setzero_ps(); });
    for (int64_t k = 0; k < nb; ++k, w += size, x += NR) {
        const uint8_t * ds = w + code_bytes(kind); // the scales
        __m256i scale[8];
        __m256i t[NR];
        if constexpr (kind != PACK_2) {
            repeat<8>([&](auto i) FFN_INLINE { scale[i] = scales_of<n_scales>(ds + 16, i); });
            repeat<NR>([&](auto r) FFN_INLINE { t[r] = _mm256_setzero_si256(); });
        }
        const uint8_t * codes = w;
        for (int i = 0; i < 8; i += U, codes += U*(kind == PACK_2 ? 64 : kind == PACK_3 ? 0 : 128) + (kind == PACK_3 ? 256 : 0)) {
            reader<kind> values{tab};
            __m256i s[NR];
            const auto vector = [&](auto j) FFN_INLINE {
                if constexpr (j%4 == 0) {
                    // NTA: these weights do not go to the L3 cache of a Zen CPU, the ones that wait there for their turn stay
                    if (fetch.memory) {
                        _mm_prefetch((const char *) codes + 2048 + 16*j, _MM_HINT_NTA);
                    } else {
                        _mm_prefetch((const char *) codes + 2048 + 16*j, _MM_HINT_T0);
                    }
                    if (fetch.next != nullptr && i == 0 && j < 8) {
                        _mm_prefetch((const char *) fetch.next, _MM_HINT_T2);
                        fetch.next += 64;
                    }
                }
                const __m256i u = values.template get<j>(codes, kind == PACK_3 && j == 15 && i == 6);
                repeat<NR>([&](auto r) FFN_INLINE {
                    const int8_t * q = x[r].unit[i + j/8].qs + 4*(j%8);
                    s[r] = j%N == 0 ? dot4(u, q) : add_dot4(s[r], u, q);
                });
                if constexpr (j%N == N - 1) {
                    const __m256 d = kind == PACK_2 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ds + 8*i))) : factor;
                    repeat<NR>([&](auto r) FFN_INLINE {
                        const __m256i v = _mm256_sub_epi16(s[r], bias_of(&x[r].unit[i + j/8].bias[ibias][N == 4 ? j/4%2 : 0]));
                        if constexpr (kind == PACK_2) {
                            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[r].d)), _mm256_cvtepi32_ps(_mm256_madd_epi16(v, _mm256_set1_epi16(1))), acc[r]);
                        } else {
                            t[r] = _mm256_add_epi32(t[r], _mm256_madd_epi16(v, scale[i + j/8]));
                        }
                    });
                }
            };
            if constexpr (kind == PACK_3) {
                repeat<16>(vector);
                if (i == 6) {
                    break;
                }
                repeat<8>([&](auto j) FFN_INLINE { vector(std::integral_constant<int, 16 + j>()); });
            } else {
                repeat<8*U>(vector);
            }
        }
        if constexpr (kind != PACK_2) {
            const __m256 d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ds)), factor);
            repeat<NR>([&](auto r) FFN_INLINE {
                acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[r].d)), _mm256_cvtepi32_ps(t[r]), acc[r]);
            });
        }
    }
    repeat<NR>([&](auto r) FFN_INLINE { _mm256_storeu_ps(out + r*stride_out, acc[r]); });
}

typedef void (*tile_fn)(const pack_info & info, const tile_tables & tab, const uint8_t * w, int64_t nb, const ffn_x * x, int ibias, float * out, size_t stride_out, tile_fetch fetch);

template <pack_kind kind, int n_scales>
tile_fn get_tile_nr(int nr) {
    switch (nr) {
        case 1:  return tile<kind, n_scales, 1>;
        case 2:  return tile<kind, n_scales, 2>;
        case 3:  return tile<kind, n_scales, 3>;
        case 4:  return tile<kind, n_scales, 4>;
        case 5:  return tile<kind, n_scales, 5>;
        case 6:  return tile<kind, n_scales, 6>;
        case 7:  return tile<kind, n_scales, 7>;
        case 8:  return tile<kind, n_scales, 8>;
        default: GGML_ABORT("too many rows");
    }
}

tile_fn get_tile(const pack_info & info, int nr) {
    switch (info.kind) {
        case PACK_2: return get_tile_nr<PACK_2, 0>(nr);
        case PACK_3: return info.n_scales == 8 ? get_tile_nr<PACK_3, 8>(nr) : get_tile_nr<PACK_3, 16>(nr);
        case PACK_4: return get_tile_nr<PACK_4, 8>(nr);
        default:     GGML_ABORT("kind");
    }
}

struct memory {
    uint8_t * data = nullptr;
    size_t    size = 0;

    memory() = default;
    memory(const memory &) = delete;
    memory & operator=(const memory &) = delete;
    ~memory() { clear(); }

    bool alloc(size_t n, bool large_pages) {
        clear();
#if defined(__linux__)
        void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            return false;
        }
        if (large_pages) {
            madvise(p, n, MADV_HUGEPAGE);
        }
#else
        GGML_UNUSED(large_pages);
        void * p = malloc(n);
#endif
        data = (uint8_t *) p;
        size = n;
        return p != nullptr;
    }

    void clear() {
#if defined(__linux__)
        if (data != nullptr) {
            munmap(data, size);
        }
#else
        free(data);
#endif
        data = nullptr;
        size = 0;
    }
};

struct matrix {
    ggml_type       type;
    const pack_info * info = nullptr;
    std::unique_ptr<tile_tables> tab;
    int64_t         n_in  = 0;
    int64_t         n_out = 0;
    uint8_t *       data  = nullptr;
    size_t          stride = 0; // of 8 rows, or of a row with PACK_K
    int64_t         cut    = 0; // the columns before this one are not in use: they are behind all others, so that these have no gaps

    int64_t n_strides() const {
        return info->kind == PACK_K ? n_out : n_out/ROWS;
    }

    size_t size() const {
        return stride*n_strides();
    }

    // bytes of n columns in a stride
    size_t col_size(int64_t n) const {
        return info->kind == PACK_K ? ggml_row_size(type, n) : n/QK_K*info->block_size();
    }

    size_t used() const {
        return stride - col_size(cut);
    }

    // the same of UNIT rows
    size_t unit_size() const {
        return used()*(info->kind == PACK_K ? UNIT : UNIT/ROWS);
    }

    const uint8_t * row(int64_t r) const {
        return data + r/(info->kind == PACK_K ? 1 : ROWS)*used();
    }

    // the strides i0..i1 from and to memory in which each one has its columns in the usual order
    void save(uint8_t * mem, int64_t i0, int64_t i1) const {
        const size_t n_cut = col_size(cut);
        for (int64_t i = i0; i < i1; ++i) {
            memcpy(mem + i*stride, data + n_strides()*used() + i*n_cut, n_cut);
            memcpy(mem + i*stride + n_cut, data + i*used(), used());
        }
    }

    void load(const uint8_t * mem, int64_t i0, int64_t i1) {
        const size_t n_cut = col_size(cut);
        for (int64_t i = i0; i < i1; ++i) {
            memcpy(data + n_strides()*used() + i*n_cut, mem + i*stride, n_cut);
            memcpy(data + i*used(), mem + i*stride + n_cut, used());
        }
    }

    void init(const ggml_tensor * t, int64_t n_in, int64_t n_out) {
        type = t->type;
        info = &get_info(type);
        tab.reset(new tile_tables(*info));
        this->n_in  = n_in;
        this->n_out = n_out;
        stride = info->kind == PACK_K ? ggml_row_size(type, n_in) : info->block_size()*(n_in/QK_K);
    }

    // the rows from r0 on, src has the first one
    void pack(const char * src, size_t stride_src, int64_t r0, int64_t r1) {
        if (info->kind == PACK_K) {
            for (int64_t r = r0; r < r1; ++r) {
                memcpy(data + r*stride, src + r*stride_src, stride);
            }
            return;
        }
        const size_t bs = ggml_row_size(type, QK_K);
        plain_block b[ROWS];
        for (int64_t r = r0; r < r1; r += ROWS) {
            for (int64_t k = 0; k < n_in/QK_K; ++k) {
                for (int i = 0; i < ROWS; ++i) {
                    read_block(type, src + (r + i)*stride_src + k*bs, b[i]);
                }
                write_block(*info, b, data + r/ROWS*stride + k*info->block_size());
            }
        }
    }
};

// the input rows of up to two matrices
struct input_rows {
    std::vector<block_q8_K> k; // for PACK_K
    ffn_x *                 y = nullptr;
    size_t                  n_y = 0;

    ~input_rows() { ggml_cpu_aligned_delete(y); }

    void resize(size_t n) {
        if (n > n_y) {
            ggml_cpu_aligned_delete(y);
            y = (ffn_x *) ggml_cpu_aligned_new(64, GGML_PAD(n*sizeof(ffn_x), 64));
            GGML_ASSERT(y);
            n_y = n;
            k.resize(n);
        }
    }
};

struct spin_barrier {
    alignas(64) std::atomic<int>      n{0};
    alignas(64) std::atomic<uint32_t> gen{0};

    // the last thread calls f before the others go on
    template <typename F>
    void wait(int nth, F && f) {
        const uint32_t g = gen.load(std::memory_order_relaxed);
        if (n.fetch_add(1, std::memory_order_acq_rel) == nth - 1) {
            f();
            n.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
            return;
        }
        while (gen.load(std::memory_order_acquire) == g) {
            _mm_pause();
        }
    }
};

constexpr int MAX_L3 = 16;

// the L3 cache of each CPU
struct l3_map {
    int n = 1;
    std::vector<int> cpu;

    l3_map() {
#if defined(__linux__)
        std::vector<int> ids;
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", i);
            FILE * f = fopen(path, "r");
            if (f == nullptr) {
                break;
            }
            int id = 0;
            if (fscanf(f, "%d", &id) != 1) {
                id = 0;
            }
            fclose(f);
            size_t k = std::find(ids.begin(), ids.end(), id) - ids.begin();
            if (k == ids.size()) {
                ids.push_back(id);
            }
            cpu.push_back((int) k);
        }
        n = std::max<int>(1, ids.size());
        if (n > MAX_L3) {
            n = 1;
            cpu.clear();
        }
#endif
    }

    int current() const {
#if defined(__linux__)
        const int c = sched_getcpu();
        return c >= 0 && c < (int) cpu.size() ? cpu[c] : 0;
#else
        return 0;
#endif
    }
};

// rows of work, each L3 cache has its own range. A thread helps the others when its range is done
// near the end of a range it takes fewer rows, so that all threads end at about the same time
struct row_queue {
    struct alignas(64) range {
        std::atomic<int64_t> next{0};
        int64_t end = 0;
    };
    range r[MAX_L3];
    int     n         = 1;
    int64_t min_units = 1;
    int64_t max_units = 1;
    int64_t per_take  = 1; // the units that are left in a range per unit that a thread takes

    // units: how many a thread takes at most. whole chunks per L3 cache, see unit_order
    void set(int64_t n_rows, int n_l3, int nth, bool whole, int64_t units) {
        const int64_t n_chunks = (n_rows + CHUNK - 1)/CHUNK;
        n         = n_l3;
        min_units = whole ? MAX_UNITS : 1;
        max_units = std::max(units, min_units);
        per_take  = std::max(1, 2*nth/n_l3);
        for (int i = 0; i < n; ++i) {
            r[i].end = std::min(n_chunks*(i + 1)/n*MAX_UNITS, (n_rows + UNIT - 1)/UNIT);
            r[i].next.store(n_chunks*i/n*MAX_UNITS, std::memory_order_relaxed);
        }
    }

    // the units first to last - 1 of the range of the L3 cache from, false if all are taken
    bool take(int l3, int & from, int64_t & first, int64_t & last) {
        for (int i = 0; i < n; ++i) {
            from = (l3 + i)%n;
            range & q = r[from];
            const int64_t left = q.end - q.next.load(std::memory_order_relaxed);
            if (left > 0) {
                const int64_t k = std::max(min_units, std::min(left/per_take, max_units));
                const int64_t c = q.next.fetch_add(k, std::memory_order_relaxed);
                if (c < q.end) {
                    first = c;
                    last  = std::min(c + k, q.end);
                    return true;
                }
            }
        }
        return false;
    }
};

// The cores of an L3 cache work on units of UNIT rows: those of gate and up, then those of down. The read-ahead has brought the first units of both halves into the cache.
// These come by turns with the ones from memory. So about the same number of cores reads from memory all the time, and it is busy until the end of the op.
struct unit_order {
    struct half {
        int64_t first  = 0;
        int64_t n      = 0;
        int64_t cached = 0; // the units from first on that are in the cache
    };
    half h[2];
    int  id = 0;

    unit_order() = default;
    unit_order(const ggml_cpu_ffn & f, int id, int n);

    int64_t n_units() const {
        return h[0].n + h[1].n;
    }

    // how many of the first k units of the read-ahead are of down: the same share of both halves
    int64_t n_down(int64_t k) const {
        return k == 0 ? 0 : k*h[1].n/n_units();
    }

    void set_cached(int64_t k) {
        h[1].cached = n_down(k);
        h[0].cached = k - h[1].cached;
    }

    // the unit that is at place i of a half
    int64_t get(int k, int64_t i, bool & memory) const {
        const half & q = h[k];
        i -= q.first;
        memory = true;
        if (q.cached > 0 && i < q.n) {
            // units from memory before place i. The L3 caches do not start at the same point of the pattern
            const auto n_memory = [&](int64_t i) { return (i*(q.n - q.cached) + q.n*(id%4)/4)/q.n; };
            const int64_t m = n_memory(i);
            memory = n_memory(i + 1) > m;
            i = memory ? q.cached + m : i - m;
        }
        return q.first + i;
    }
};

// While the CPU waits for the device, a thread per L3 cache reads weights that the next op needs
struct read_ahead {
    const l3_map & l3;
    const size_t   size; // per L3 cache

    alignas(64) std::atomic<uint32_t> gen{0}; // odd: read
    const ggml_cpu_ffn * ffn = nullptr;
    std::atomic<int>  n_busy{0};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable cv;
    int n_sleep = 0;
    struct alignas(64) counter { std::atomic<size_t> n{0}; };
    counter done[MAX_L3]; // units, see unit_order
    std::vector<std::thread> threads;

    read_ahead(const l3_map & l3, size_t size) : l3(l3), size(size) {
        for (int i = 0; i < l3.n; ++i) {
            threads.emplace_back([this, i] { run(i); });
        }
    }

    ~read_ahead() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void begin(const ggml_cpu_ffn * f) {
        ffn = f;
        for (int i = 0; i < l3.n; ++i) {
            done[i].n.store(0, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lock(mutex);
        gen.fetch_add(1);
        if (n_sleep > 0) {
            cv.notify_all();
        }
    }

    void end() {
        if (gen.load(std::memory_order_relaxed) & 1) {
            gen.fetch_add(1);
        }
        while (n_busy.load() > 0) {
            _mm_pause();
        }
    }

    // the weights can change after this
    void forget() {
        end();
        ffn = nullptr;
    }

    void run(int id);
};

} // namespace

struct ggml_cpu_ffn_work {
    input_rows   in;
    input_rows   mid;
    std::vector<float> act;
    spin_barrier barrier;
    l3_map       l3;
    row_queue    queue;
    alignas(64) std::atomic<int> n_done{0};
    std::unique_ptr<read_ahead> ahead;
    int64_t cached[MAX_L3] = {}; // units of the op that the read-ahead has read
    memory tmp;
};

struct ggml_cpu_ffn {
    matrix gate;
    matrix up;
    matrix down;
    memory  mem;
    int64_t skip = 0; // neurons that something else computes
    const ggml_cpu_ffn * next = nullptr; // the one that runs after this one
    ggml_cpu_ffn_work * work = nullptr;

    ~ggml_cpu_ffn() {
        if (work != nullptr && work->ahead) {
            work->ahead->forget();
        }
    }
};

namespace {

unit_order::unit_order(const ggml_cpu_ffn & f, int id, int n) : id(id) {
    const int64_t n_rows[2] = { f.down.n_in - f.skip, f.down.n_out };
    for (int k = 0; k < 2; ++k) {
        const int64_t n_chunks = (n_rows[k] + CHUNK - 1)/CHUNK;
        h[k].first = n_chunks*id/n*MAX_UNITS;
        h[k].n     = std::max<int64_t>(0, std::min(n_chunks*(id + 1)/n*MAX_UNITS, n_rows[k]/UNIT) - h[k].first);
    }
}

#if defined(__linux__)
bool has_mwaitx() {
    unsigned a, b, c, d;
    return __get_cpuid(0x80000001, &a, &b, &c, &d) && (c >> 29 & 1);
}

// waits until v is not g, or for about a millisecond. A thread that sleeps leaves the whole core to the other thread, one that spins does not
__attribute__((target("mwaitx"))) void sleep_on(const std::atomic<uint32_t> & v, uint32_t g) {
    _mm_monitorx(const_cast<std::atomic<uint32_t> *>(&v), 0, 0);
    if (v.load() == g) {
        _mm_mwaitx(2, 0, 4000000);
    }
}
#else
bool has_mwaitx() { return false; }
void sleep_on(const std::atomic<uint32_t> &, uint32_t) {}
#endif

void read_ahead::run(int id) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (size_t c = 0; c < l3.cpu.size(); ++c) {
        if (l3.cpu[c] == id) {
            CPU_SET(c, &set);
        }
    }
    if (CPU_COUNT(&set) > 0) {
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
    static const bool mwaitx = has_mwaitx();
    uint32_t last = 0;
    while (true) {
        uint32_t g = gen.load();
        const auto ready = [&] { return g != last && (g & 1); };
        for (int i = 0; i < (mwaitx ? 8 : 50000) && !ready() && !stop.load(std::memory_order_relaxed); ++i) {
            if (mwaitx) {
                sleep_on(gen, g);
            } else {
                _mm_pause();
            }
            g = gen.load(std::memory_order_acquire);
        }
        if (!ready()) {
            std::unique_lock<std::mutex> lock(mutex);
            n_sleep++;
            cv.wait(lock, [&] { g = gen.load(); return stop.load() || ready(); });
            n_sleep--;
        }
        if (stop.load()) {
            return;
        }
        last = g;

        n_busy.fetch_add(1);
        if (gen.load() == g) {
            const unit_order order(*ffn, id, l3.n);
            size_t n = 0;
            // false if the op has started
            const auto read = [&](const matrix & w, int64_t row) {
                const uint8_t * p = w.row(row);
                for (size_t i = 0; i < w.unit_size(); i += 64) {
                    if (i%4096 == 0 && gen.load(std::memory_order_relaxed) != g) {
                        return false;
                    }
                    (void) *(const volatile uint8_t *) (p + i);
                }
                n += w.unit_size();
                return true;
            };
            for (int64_t k = 0; k < order.n_units() && n < size; ++k) {
                const int64_t c   = order.n_down(k);
                const int64_t row = ffn->skip + (order.h[0].first + k - c)*UNIT;
                if (order.n_down(k + 1) > c ? !read(ffn->down, (order.h[1].first + c)*UNIT) : !read(ffn->gate, row) || !read(ffn->up, row)) {
                    break;
                }
                done[id].n.store(k + 1, std::memory_order_relaxed);
            }
        }
        n_busy.fetch_sub(1);
    }
}

// the values of a block again with 1/d smaller by the factor f
inline __m256 to_float(const float * x)  { return _mm256_loadu_ps(x); }
inline __m256 to_float(const int8_t * x) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) x))); }

template <typename T>
void convert_again(const T * x, float scale, int8_t * qs) {
    const __m256 s = _mm256_set1_ps(scale);
    for (int j = 0; j < QK_K; j += 32) {
        const __m256i a = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s, to_float(x + j))),      _mm256_cvtps_epi32(_mm256_mul_ps(s, to_float(x + j + 8))));
        const __m256i b = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s, to_float(x + j + 16))), _mm256_cvtps_epi32(_mm256_mul_ps(s, to_float(x + j + 24))));
        _mm256_store_si256((__m256i *) (qs + j), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    }
}

// x: float or block_q8_K rows, stride in bytes. in.y has groups of up to MAX_NR rows, in a group the rows of a block are side by side
template <typename T>
void convert_rows(input_rows & in, const T * x, size_t stride, int64_t n, int nr, const pack_info * a, const pack_info * b, int ith, int nth) {
    const int64_t nb = n/QK_K;
    const int64_t i0 = nb*nr*ith/nth;
    const int64_t i1 = nb*nr*(ith + 1)/nth;
    const bool need_k = (a && a->kind == PACK_K) || (b && b->kind == PACK_K);
    const bool need_y = (a && a->kind != PACK_K) || (b && b->kind != PACK_K);
    for (int64_t i = i0; i < i1; ++i) {
        const T * row = (const T *) ((const char *) x + i/nb*stride);
        // t has the values of v
        const auto set = [&](const auto & t, const auto * v, float scale) {
            if (need_k) {
                block_q8_K & k = in.k[i];
                memcpy(k.qs, t.qs, sizeof(k.qs));
                memcpy(k.bsums, t.bsums, sizeof(k.bsums));
                k.d = t.d;
            }
            if (!need_y) {
                return;
            }
            int max8, max16;
            max_sums(t.qs, max8, max16);
            const int64_t j = i/nb/MAX_NR*MAX_NR;
            ffn_x & y = in.y[j*nb + i%nb*std::min<int64_t>(MAX_NR, nr - j) + i/nb - j];
            const float f = std::min(a ? room_for(*a, max8, max16) : 1.0f, b ? room_for(*b, max8, max16) : 1.0f);
            if (f < 1.0f) {
                alignas(32) int8_t qs[QK_K];
                convert_again(v, scale*f, qs);
                set_x(y, qs, t.d/f, a, b);
            } else {
                set_x(y, t.qs, t.d, a, b);
            }
        };
        if constexpr (std::is_same_v<T, block_q8_K>) {
            set(row[i%nb], row[i%nb].qs, 1.0f);
        } else {
            block_x t;
            moe_x86::convert(row + i%nb*QK_K, &t, QK_K);
            set(t, row + i%nb*QK_K, 1.0f/t.d);
        }
    }
}

// rows r0..r1 of the matrix times the input rows j..j + nr, out has the first of these rows
void mul_rows(const matrix & w, const input_rows & in, int ibias, int64_t r0, int64_t r1, int j, int nr, float * out, size_t stride_out, bool memory, const uint8_t * next) {
    const int64_t nb = (w.n_in - w.cut)/QK_K;
    if (w.info->kind == PACK_K) {
        ggml_cpu_few_rows(w.type, w.n_in - w.cut, (const char *) w.row(r0), w.used(), 0, r1 - r0, (const char *) (in.k.data() + j*nb), nb*sizeof(block_q8_K), nr, out, stride_out);
        return;
    }
    const tile_fn fn = get_tile(*w.info, nr);
    for (int64_t r = r0; r < r1; r += ROWS) {
        fn(*w.info, *w.tab, w.row(r), nb, in.y + j*nb, ibias, out + (r - r0), stride_out, { memory, r + ROWS < r1 ? nullptr : next });
    }
}

} // namespace

bool ggml_cpu_ffn_supported(enum ggml_type type) {
    return get_info(type).kind != PACK_NONE;
}

double ggml_cpu_ffn_bytes(enum ggml_type type, int64_t n) {
    const pack_info & info = get_info(type);
    return info.kind == PACK_K ? (double) ggml_row_size(type, n) : (double) n*info.block_size()/(ROWS*QK_K);
}

struct ggml_cpu_ffn_work * ggml_cpu_ffn_work_new(void) {
    auto * work = new ggml_cpu_ffn_work();
    // TIGWELD_FFN_AHEAD: how many MiB per L3 cache to read ahead
    const char * env = getenv("TIGWELD_FFN_AHEAD");
    if (env != nullptr && atof(env) > 0) {
        work->ahead.reset(new read_ahead(work->l3, (size_t) (atof(env)*1024*1024)));
    }
    return work;
}

void ggml_cpu_ffn_work_free(struct ggml_cpu_ffn_work * work) {
    delete work;
}

size_t ggml_cpu_ffn_ahead(const struct ggml_cpu_ffn_work * work) {
    return work->ahead ? work->ahead->size*work->l3.n : 0;
}

struct ggml_cpu_ffn * ggml_cpu_ffn_new(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * down,
        int64_t first, int64_t n, struct ggml_cpu_ffn_work * work) {
    GGML_ASSERT(first % QK_K == 0 && n % QK_K == 0 && n > 0 && gate->ne[0] % QK_K == 0 && down->ne[1] % ROWS == 0);
    auto * f = new ggml_cpu_ffn();
    f->work = work;
    f->gate.init(gate, gate->ne[0], n);
    f->up  .init(up,   up->ne[0],   n);
    f->down.init(down, n, down->ne[1]);

    const size_t s0 = GGML_PAD(f->gate.size(), 4096);
    const size_t s1 = GGML_PAD(f->up.size(),   4096);
    if (!f->mem.alloc(GGML_PAD(s0 + s1 + f->down.size() + 4096, 2u << 20), true)) {
        delete f;
        return nullptr;
    }
    f->gate.data = f->mem.data;
    f->up  .data = f->mem.data + s0;
    f->down.data = f->mem.data + s0 + s1;

    std::atomic<int64_t> next{0};
    const int64_t n_chunks = n/CHUNK;
    const int64_t n_down   = (down->ne[1] + CHUNK - 1)/CHUNK;
    const auto run = [&] {
        for (int64_t i; (i = next.fetch_add(1)) < n_chunks + n_down;) {
            if (i < n_chunks) {
                f->gate.pack((const char *) gate->data + first*gate->nb[1], gate->nb[1], i*CHUNK, (i + 1)*CHUNK);
                f->up  .pack((const char *) up->data   + first*up->nb[1],   up->nb[1],   i*CHUNK, (i + 1)*CHUNK);
            } else {
                const int64_t r = (i - n_chunks)*CHUNK;
                f->down.pack((const char *) down->data + ggml_row_size(down->type, first), down->nb[1], r, std::min(r + CHUNK, down->ne[1]));
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < std::thread::hardware_concurrency(); ++i) {
        threads.emplace_back(run);
    }
    run();
    for (auto & t : threads) {
        t.join();
    }
    return f;
}

void ggml_cpu_ffn_free(struct ggml_cpu_ffn * ffn) {
    delete ffn;
}

size_t ggml_cpu_ffn_size(const struct ggml_cpu_ffn * ffn) {
    return ffn->mem.size;
}

void ggml_cpu_ffn_skip(struct ggml_cpu_ffn * ffn, int64_t n) {
    GGML_ASSERT(n >= 0 && n < ffn->down.n_in && n % CHUNK == 0 && n % QK_K == 0);
    if (ffn->work->ahead) {
        ffn->work->ahead->forget();
    }
    ffn->skip = n;
}

void ggml_cpu_ffn_set_next(struct ggml_cpu_ffn * ffn, const struct ggml_cpu_ffn * next) {
    ffn->next = next;
}

void ggml_cpu_ffn_set_work(struct ggml_cpu_ffn * ffn, struct ggml_cpu_ffn_work * work) {
    if (ffn->work->ahead) {
        ffn->work->ahead->forget();
    }
    ffn->work = work;
}

void ggml_cpu_ffn_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    ggml_cpu_ffn      & f = *(ggml_cpu_ffn *) userdata;
    ggml_cpu_ffn_work & w = *f.work;
    const ggml_tensor * x = dst->src[0];
    const int     nr = (int) x->ne[1];
    const int64_t r0 = f.skip;
    const int64_t n  = f.down.n_in - r0;
    const bool    x_q8 = x->type   == GGML_TYPE_Q8_K;
    const bool    bf16 = dst->type == GGML_TYPE_BF16;
    GGML_ASSERT((x_q8 || x->type == GGML_TYPE_F32) && x->ne[0] == f.gate.n_in && dst->ne[0] == f.down.n_out && dst->ne[1] == nr);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || (bf16 && nr <= MAX_NR));

    const int l3 = w.l3.current();
    w.barrier.wait(nth, [&] {
        w.in .resize(nr*f.gate.n_in/QK_K);
        w.mid.resize(nr*n/QK_K);
        if (w.act.size() < (size_t) (nr*n + 16)) {
            w.act.resize(nr*n + 16);
        }
        w.queue.set(n, w.l3.n, nth, f.gate.info->kind == PACK_K || f.up.info->kind == PACK_K, 1);
    });
    // no cache line belongs to two threads
    float * act = (float *) GGML_PAD((uintptr_t) w.act.data(), 64);
    if (x_q8) {
        convert_rows(w.in, (const block_q8_K *) x->data, x->nb[1], f.gate.n_in, nr, f.gate.info, f.up.info, ith, nth);
    } else {
        convert_rows(w.in, (const float *) x->data, x->nb[1], f.gate.n_in, nr, f.gate.info, f.up.info, ith, nth);
    }
    // all threads need the same order, and the read-ahead can be at the next op before the last one is done here
    w.barrier.wait(nth, [&] {
        if (w.ahead) {
            w.ahead->end();
        }
        for (int i = 0; i < w.l3.n; ++i) {
            w.cached[i] = w.ahead && w.ahead->ffn == &f ? w.ahead->done[i].n.load(std::memory_order_relaxed) : 0;
        }
    });
    if (f.down.cut != r0) {
        const int64_t i0 = f.down.n_strides()*ith/nth;
        const int64_t i1 = f.down.n_strides()*(ith + 1)/nth;
        w.barrier.wait(nth, [&] { GGML_ASSERT(w.tmp.alloc(f.down.size(), false)); });
        f.down.save(w.tmp.data, i0, i1);
        w.barrier.wait(nth, [&] { f.down.cut = r0; });
        f.down.load(w.tmp.data, i0, i1);
        w.barrier.wait(nth, [&] { w.tmp.clear(); });
    }
    unit_order order[MAX_L3];
    for (int i = 0; i < w.l3.n; ++i) {
        order[i] = unit_order(f, i, w.l3.n);
        order[i].set_cached(w.cached[i]);
    }

    int  from;
    bool memory;
    for (int64_t i, i_end; w.queue.take(l3, from, i, i_end);) {
        for (; i < i_end; ++i) {
            const int64_t r      = order[from].get(0, i, memory)*UNIT;
            const int64_t r_end  = std::min(r + UNIT, n);
            float g[UNIT*MAX_NR];
            float u[UNIT*MAX_NR];
            for (int j = 0; j < nr; j += MAX_NR) {
                const int m = std::min(MAX_NR, nr - j);
                memory = memory && j == 0;
                mul_rows(f.gate, w.in, 0, r0 + r, r0 + r_end, j, m, g, UNIT, memory, memory ? f.up.row(r0 + r) : nullptr);
                mul_rows(f.up,   w.in, 1, r0 + r, r0 + r_end, j, m, u, UNIT, memory, nullptr);
                for (int k = 0; k < m; ++k) {
                    float * out = act + (j + k)*n + r;
                    ggml_vec_silu_f32(r_end - r, out, g + k*UNIT);
                    for (int64_t l = 0; l < r_end - r; ++l) {
                        out[l] *= u[k*UNIT + l];
                    }
                }
            }
        }
    }
    w.barrier.wait(nth, [&] {
        w.queue.set(f.down.n_out, w.l3.n, nth, f.down.info->kind == PACK_K, 2);
    });
    convert_rows(w.mid, act, n*sizeof(float), n, nr, f.down.info, nullptr, ith, nth);
    w.barrier.wait(nth, [] {});

    for (int64_t i, i_end; w.queue.take(l3, from, i, i_end);) {
        for (; i < i_end; ++i) {
            const int64_t r     = order[from].get(1, i, memory)*UNIT;
            const int64_t r_end = std::min(r + UNIT, f.down.n_out);
            bool memory_next = false;
            const uint8_t * next = i + 1 < i_end ? f.down.row(order[from].get(1, i + 1, memory_next)*UNIT) : nullptr;
            float tmp[UNIT*MAX_NR];
            float *      out    = bf16 ? tmp  : (float *) dst->data + r;
            const size_t stride = bf16 ? UNIT : dst->nb[1]/sizeof(float);
            for (int j = 0; j < nr; j += MAX_NR) {
                mul_rows(f.down, w.mid, 0, r, r_end, j, std::min(MAX_NR, nr - j), out + j*stride, stride, memory && j == 0, memory_next && j == 0 ? next : nullptr);
            }
            for (int j = 0; bf16 && j < nr; ++j) {
                ggml_cpu_fp32_to_bf16(tmp + j*UNIT, (ggml_bf16_t *) ((char *) dst->data + j*dst->nb[1]) + r, r_end - r);
            }
        }
    }
    if (w.ahead && w.n_done.fetch_add(1) == nth - 1) {
        w.n_done.store(0);
        if (f.next != nullptr) {
            w.ahead->begin(f.next);
        }
    }
}

#else

bool ggml_cpu_ffn_supported(enum ggml_type) { return false; }
double ggml_cpu_ffn_bytes(enum ggml_type, int64_t) { return 0.0; }
struct ggml_cpu_ffn_work * ggml_cpu_ffn_work_new(void) { return nullptr; }
void ggml_cpu_ffn_work_free(struct ggml_cpu_ffn_work *) {}
size_t ggml_cpu_ffn_ahead(const struct ggml_cpu_ffn_work *) { return 0; }
struct ggml_cpu_ffn * ggml_cpu_ffn_new(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int64_t, int64_t, struct ggml_cpu_ffn_work *) { return nullptr; }
void ggml_cpu_ffn_free(struct ggml_cpu_ffn *) {}
size_t ggml_cpu_ffn_size(const struct ggml_cpu_ffn *) { return 0; }
void ggml_cpu_ffn_skip(struct ggml_cpu_ffn *, int64_t) {}
void ggml_cpu_ffn_set_next(struct ggml_cpu_ffn *, const struct ggml_cpu_ffn *) {}
void ggml_cpu_ffn_set_work(struct ggml_cpu_ffn *, struct ggml_cpu_ffn_work *) {}
void ggml_cpu_ffn_compute(struct ggml_tensor *, int, int, void *) { GGML_ABORT("not supported"); }

#endif

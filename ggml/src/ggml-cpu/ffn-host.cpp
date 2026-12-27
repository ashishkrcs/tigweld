#define GGML_COMMON_IMPL_C
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "few-rows.h"
#include "vec.h"
#include "moe-host-x86.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

// Some neurons of a SwiGLU FFN, computed by the CPU in one op.
// The matrices are packed without loss: 8 rows side by side, so that a vector has 4 values of each row and no sum goes across a vector.
// The grids of the IQ types become codes of 3 or 4 bits, which one shuffle turns into values.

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
    PACK_3, // 3 bits per value, a scale of 4 bits per 16 values (IQ1, IQ2)
    PACK_4, // 4 bits per value, a scale of 4 bits per 16 values (IQ3)
    PACK_K, // the rows as they are (Q2_K, Q3_K)
};

struct pack_info {
    pack_kind kind;
    int       bias;     // added to the values, the largest one
    float     factor;
    int       n_values;
    int8_t    values[16];
};

const pack_info & get_info(ggml_type type) {
    static const pack_info none = { PACK_NONE, 0, 0.0f,   0, {} };
    static const pack_info k    = { PACK_K,    0, 0.0f,   0, {} };
    static const pack_info q2_0 = { PACK_2,    1, 1.0f,   4, { -1, 0, 1, 2 } };
    static const pack_info iq1  = { PACK_3,    9, 0.125f, 6, { -9, -7, -1, 1, 7, 9 } };
    static const pack_info iq2  = { PACK_3,   43, 0.125f, 6, { -43, -25, -8, 8, 25, 43 } };
    static const pack_info iq3x = { PACK_4,   62, 0.25f, 16, { -62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62 } };
    static const pack_info iq3s = { PACK_4,   15, 1.0f,  16, { -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15 } };
    switch (type) {
        case GGML_TYPE_Q2_0:    return q2_0;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return iq1;
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return iq2;
        case GGML_TYPE_IQ3_XXS: return iq3x;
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

// the bytes of 256 values of 8 rows
//   d, 16 bytes per scale
//   PACK_3 and PACK_4: 8 bytes per 32 values, a scale in each half of a byte
//   the codes, a vector has the values 4*j..4*j + 3 of each row
size_t pack_block_size(pack_kind kind) {
    switch (kind) {
        case PACK_2: return 4*16 + 16*32;
        case PACK_3: return 16 + 64 + 16*32 + 8*32;
        case PACK_4: return 16 + 64 + 32*32;
        default:     GGML_ABORT("kind");
    }
}

// the bit of a code of 3 bits in the half byte of the high bits, the low two bits are in the other half of the index
constexpr int HIGH_BIT[4] = { 2, 0, 3, 1 };

void write_block(const pack_info & info, const plain_block * x, uint8_t * y) {
    uint8_t code_of[256] = {};
    for (int i = 0; i < info.n_values; ++i) {
        code_of[(uint8_t) info.values[i]] = (uint8_t) i;
    }
    memset(y, 0, pack_block_size(info.kind));
    const int nd = info.kind == PACK_2 ? 4 : 1;
    for (int i = 0; i < nd; ++i) {
        for (int r = 0; r < ROWS; ++r) {
            memcpy(y + 2*r, &x[r].d[i], 2);
        }
        y += 16;
    }
    if (info.kind != PACK_2) {
        for (int i = 0; i < 16; ++i) {
            for (int r = 0; r < ROWS; ++r) {
                y[8*(i/2) + r] |= x[r].s[i] << 4*(i%2);
            }
        }
        y += 64;
    }
    for (int j = 0; j < QK_K/4; ++j) {
        for (int b = 0; b < 32; ++b) {
            const uint8_t c = code_of[(uint8_t) x[b/4].v[4*j + b%4]];
            switch (info.kind) {
                case PACK_2: y[32*(j/4) + b] |= c << 2*(j%4); break;
                case PACK_4: y[32*(j/2) + b] |= c << 4*(j%2); break;
                default: {
                    uint8_t * p = y + 96*(j/8); // two vectors of low bits, one of high bits
                    p[32*(j/4%2) + b] |= (c & 3) << 2*(j%4);
                    p[64 + b]         |= (c >> 2) << (HIGH_BIT[j%4] + 4*(j/4%2));
                } break;
            }
        }
    }
}

// 256 values of an input row
struct alignas(32) ffn_x {
    int8_t  qs[QK_K];
    int32_t bias[2][QK_K/8]; // for two matrices: the bias times the sums of src1 that the int16 lanes of a row have
    float   d;
    float   pad[7];
};

void set_bias(const pack_info & info, bool halves, const int8_t * qs, int32_t * out) {
    const int n = info.kind == PACK_2 ? 64 : halves ? 8 : 16;
    for (int i = 0; i < QK_K/n; ++i) {
        int s[2] = {};
        for (int j = 0; j < n; ++j) {
            s[j/2%2] += qs[n*i + j];
        }
        const int16_t v[2] = { (int16_t) (s[0]*info.bias), (int16_t) (s[1]*info.bias) };
        memcpy(out + i, v, sizeof(v));
    }
}

struct tile_tables {
    __m256i t[4];

    tile_tables(const pack_info & info) {
        alignas(16) uint8_t v[4][16] = {};
        for (int i = 0; i < 16; ++i) {
            if (info.kind == PACK_4) {
                v[0][i] = (uint8_t) (info.values[i] + info.bias);
                continue;
            }
            for (int j = 0; j < 4; ++j) {
                const int c = (j%2 ? i >> 2 : i & 3) | (i >> HIGH_BIT[j] & 1) << 2;
                v[j][i] = (uint8_t) (c < info.n_values ? info.values[c] + info.bias : 0);
            }
        }
        for (int j = 0; j < 4; ++j) {
            t[j] = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) v[j]));
        }
    }
};

inline __attribute__((always_inline)) __m256i dot4(__m256i u, const int8_t * x) {
    return _mm256_maddubs_epi16(u, _mm256_castps_si256(_mm256_broadcast_ss((const float *) x)));
}

inline __attribute__((always_inline)) __m256i bias_of(const int32_t * b) {
    return _mm256_castps_si256(_mm256_broadcast_ss((const float *) b));
}

// weights that a later tile needs: prefetched a few lines at a time
struct far_lines {
    const uint8_t * p = nullptr;
    int n = 0;       // lines at p
    const uint8_t * p2 = nullptr; // the lines after these
    int per_block = 0; // up to 16

    __attribute__((always_inline)) void next() {
        _mm_prefetch((const char *) p, _MM_HINT_T2);
        p += 64;
        if (--n == 0) {
            p = p2;
        }
    }
};

// 8 rows times NR input rows. The int16 sums can wrap, they fit again without the bias. halves: only sums of 4 products fit
template <pack_kind kind, int NR, bool halves>
void tile(const pack_info & info, const tile_tables & tab, const uint8_t * w, int64_t nb, const ffn_x * x, int ibias, float * out, size_t stride_out, far_lines far) {
    const __m256i lo2 = _mm256_set1_epi8(3);
    const __m256i hi2 = _mm256_set1_epi8(12);
    const __m256i lo4 = _mm256_set1_epi8(15);
    __m256 acc[NR];
    for (int r = 0; r < NR; ++r) {
        acc[r] = _mm256_setzero_ps();
    }
    for (int64_t k = 0; k < nb; ++k) {
        const uint8_t * p = w + (kind == PACK_2 ? 64 : 80);
        const __m256 factor = _mm256_set1_ps(info.factor);
        if constexpr (kind == PACK_2) {
            for (int i = 0; i < 4; ++i) {
                const __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w + 16*i)));
                __m256i s[NR];
                for (int r = 0; r < NR; ++r) {
                    s[r] = _mm256_sub_epi16(_mm256_setzero_si256(), bias_of(&x[r*nb + k].bias[ibias][i]));
                }
                for (int j = 0; j < 4; ++j, p += 32) {
                    if (4*i + j < far.per_block) {
                        far.next();
                    }
                    const __m256i q  = _mm256_loadu_si256((const __m256i *) p);
                    const __m256i u0 = _mm256_and_si256(q, lo2);
                    const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(q, 2), lo2);
                    const __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lo2);
                    const __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(q, 6), lo2);
                    for (int r = 0; r < NR; ++r) {
                        const int8_t * v = x[r*nb + k].qs + 64*i + 16*j;
                        const __m256i a = _mm256_add_epi16(dot4(u0, v),     dot4(u1, v + 4));
                        const __m256i b = _mm256_add_epi16(dot4(u2, v + 8), dot4(u3, v + 12));
                        s[r] = _mm256_add_epi16(s[r], _mm256_add_epi16(a, b));
                    }
                }
                for (int r = 0; r < NR; ++r) {
                    const __m256 t = _mm256_cvtepi32_ps(_mm256_madd_epi16(s[r], _mm256_set1_epi16(1)));
                    acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[r*nb + k].d)), t, acc[r]);
                }
            }
        } else {
            __m256i t[NR];
            for (int r = 0; r < NR; ++r) {
                t[r] = _mm256_setzero_si256();
            }
            for (int i = 0; i < 8; ++i) {
                _mm_prefetch((const char *) p + 2048,      _MM_HINT_T0);
                _mm_prefetch((const char *) p + 2048 + 64, _MM_HINT_T0);
                if (i < far.per_block) {
                    far.next();
                }
                if (i + 8 < far.per_block) {
                    far.next();
                }
                const __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (w + 16 + 8*i)));
                const __m256i s2 = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
                const __m256i m  = _mm256_set1_epi16(15);
                const __m256i one = _mm256_set1_epi16(1);
                __m256i h = _mm256_setzero_si256();
                if constexpr (kind == PACK_3) {
                    h = _mm256_loadu_si256((const __m256i *) (p + 64));
                }
                for (int g = 0; g < 2; ++g) {
                    __m256i s = _mm256_and_si256(g ? _mm256_srli_epi16(s2, 4) : s2, m);
                    s = _mm256_add_epi16(_mm256_add_epi16(s, s), one);
                    __m256i u0, u1, u2, u3;
                    if constexpr (kind == PACK_3) {
                        const __m256i q  = _mm256_loadu_si256((const __m256i *) (p + 32*g));
                        const __m256i q4 = _mm256_srli_epi16(q, 4);
                        const __m256i hg = g ? _mm256_srli_epi16(h, 4) : h;
                        u0 = _mm256_shuffle_epi8(tab.t[0], _mm256_or_si256(_mm256_and_si256(q,  lo2), _mm256_and_si256(hg, _mm256_set1_epi8(1 << HIGH_BIT[0]))));
                        u1 = _mm256_shuffle_epi8(tab.t[1], _mm256_or_si256(_mm256_and_si256(q,  hi2), _mm256_and_si256(hg, _mm256_set1_epi8(1 << HIGH_BIT[1]))));
                        u2 = _mm256_shuffle_epi8(tab.t[2], _mm256_or_si256(_mm256_and_si256(q4, lo2), _mm256_and_si256(hg, _mm256_set1_epi8(1 << HIGH_BIT[2]))));
                        u3 = _mm256_shuffle_epi8(tab.t[3], _mm256_or_si256(_mm256_and_si256(q4, hi2), _mm256_and_si256(hg, _mm256_set1_epi8(1 << HIGH_BIT[3]))));
                    } else {
                        const __m256i a = _mm256_loadu_si256((const __m256i *) (p + 64*g));
                        const __m256i b = _mm256_loadu_si256((const __m256i *) (p + 64*g + 32));
                        u0 = _mm256_shuffle_epi8(tab.t[0], _mm256_and_si256(a, lo4));
                        u1 = _mm256_shuffle_epi8(tab.t[0], _mm256_and_si256(_mm256_srli_epi16(a, 4), lo4));
                        u2 = _mm256_shuffle_epi8(tab.t[0], _mm256_and_si256(b, lo4));
                        u3 = _mm256_shuffle_epi8(tab.t[0], _mm256_and_si256(_mm256_srli_epi16(b, 4), lo4));
                    }
                    for (int r = 0; r < NR; ++r) {
                        const ffn_x  & xr = x[r*nb + k];
                        const int8_t * v  = xr.qs + 32*i + 16*g;
                        const __m256i a = _mm256_add_epi16(dot4(u0, v),     dot4(u1, v + 4));
                        const __m256i b = _mm256_add_epi16(dot4(u2, v + 8), dot4(u3, v + 12));
                        if constexpr (halves) {
                            t[r] = _mm256_add_epi32(t[r], _mm256_madd_epi16(_mm256_sub_epi16(a, bias_of(&xr.bias[ibias][4*i + 2*g + 0])), s));
                            t[r] = _mm256_add_epi32(t[r], _mm256_madd_epi16(_mm256_sub_epi16(b, bias_of(&xr.bias[ibias][4*i + 2*g + 1])), s));
                        } else {
                            t[r] = _mm256_add_epi32(t[r], _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(a, b), bias_of(&xr.bias[ibias][2*i + g])), s));
                        }
                    }
                }
                p += kind == PACK_3 ? 96 : 128;
            }
            const __m256 d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) w)), factor);
            for (int r = 0; r < NR; ++r) {
                acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(x[r*nb + k].d)), _mm256_cvtepi32_ps(t[r]), acc[r]);
            }
        }
        w = p;
    }
    for (int r = 0; r < NR; ++r) {
        _mm256_storeu_ps(out + r*stride_out, acc[r]);
    }
}

typedef void (*tile_fn)(const pack_info & info, const tile_tables & tab, const uint8_t * w, int64_t nb, const ffn_x * x, int ibias, float * out, size_t stride_out, far_lines far);

template <pack_kind kind, bool halves>
tile_fn get_tile_nr(int nr) {
    switch (nr) {
        case 1:  return tile<kind, 1, halves>;
        case 2:  return tile<kind, 2, halves>;
        case 3:  return tile<kind, 3, halves>;
        case 4:  return tile<kind, 4, halves>;
        case 5:  return tile<kind, 5, halves>;
        case 6:  return tile<kind, 6, halves>;
        case 7:  return tile<kind, 7, halves>;
        case 8:  return tile<kind, 8, halves>;
        default: GGML_ABORT("too many rows");
    }
}

tile_fn get_tile(pack_kind kind, bool halves, int nr) {
    switch (kind) {
        case PACK_2: return get_tile_nr<PACK_2, false>(nr);
        case PACK_3: return halves ? get_tile_nr<PACK_3, true>(nr) : get_tile_nr<PACK_3, false>(nr);
        case PACK_4: return halves ? get_tile_nr<PACK_4, true>(nr) : get_tile_nr<PACK_4, false>(nr);
        default:     GGML_ABORT("kind");
    }
}

struct matrix {
    ggml_type       type;
    const pack_info * info = nullptr;
    std::unique_ptr<tile_tables> tab;
    int64_t         n_in  = 0;
    int64_t         n_out = 0;
    uint8_t *       data  = nullptr;
    size_t          stride = 0; // of 8 rows, or of a row with PACK_K

    size_t size() const {
        return info->kind == PACK_K ? stride*n_out : stride*(n_out/ROWS);
    }

    void init(const ggml_tensor * t, int64_t n_in, int64_t n_out) {
        type = t->type;
        info = &get_info(type);
        tab.reset(new tile_tables(*info));
        this->n_in  = n_in;
        this->n_out = n_out;
        stride = info->kind == PACK_K ? ggml_row_size(type, n_in) : pack_block_size(info->kind)*(n_in/QK_K);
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
                write_block(*info, b, data + r/ROWS*stride + k*pack_block_size(info->kind));
            }
        }
    }
};

// the input rows of up to two matrices
struct input_rows {
    std::vector<block_x>    x;
    std::vector<block_q8_K> k; // for PACK_K
    ffn_x *                 y = nullptr;
    size_t                  n_y = 0;
    std::atomic<int>        max_sum{0};

    ~input_rows() { free(y); }

    void resize(size_t n) {
        if (n > n_y) {
            free(y);
            y = (ffn_x *) aligned_alloc(64, GGML_PAD(n*sizeof(ffn_x), 64));
            GGML_ASSERT(y);
            n_y = n;
            k.resize(n);
        }
    }

    // the largest sum of the 8 (or 4 with halves) sizes that go to an int16 lane
    static int lane_sum(const int8_t * qs) {
        const __m256i one = _mm256_set1_epi8(1);
        __m256i m = _mm256_setzero_si256();
        for (int i = 0; i < QK_K; i += 32) {
            // lanes of 2 values, 8 of them per 16 values: the lanes j and j + 2 and so on add up
            const __m256i a = _mm256_maddubs_epi16(_mm256_abs_epi8(_mm256_load_si256((const __m256i *) (qs + i))), one);
            const __m256i b = _mm256_add_epi16(a, _mm256_srli_si256(a, 8));
            m = _mm256_max_epi16(m, _mm256_add_epi16(b, _mm256_srli_si256(b, 4)));
        }
        alignas(32) int16_t v[16];
        _mm256_store_si256((__m256i *) v, m);
        return std::max(std::max(v[0], v[1]), std::max(v[8], v[9]));
    }
};

bool needs_halves(const pack_info & info, int max_sum) {
    return info.kind != PACK_2 && info.bias*max_sum > 32767;
}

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
    int64_t per_take  = 1; // the units that are left in a range per unit that a thread takes

    // whole chunks per L3 cache, see read_order
    void set(int64_t n_rows, int n_l3, int nth, bool whole) {
        const int64_t n_chunks = (n_rows + CHUNK - 1)/CHUNK;
        n         = n_l3;
        min_units = whole ? MAX_UNITS : 1;
        per_take  = std::max(1, 2*nth/n_l3);
        for (int i = 0; i < n; ++i) {
            r[i].end = std::min(n_chunks*(i + 1)/n*MAX_UNITS, (n_rows + UNIT - 1)/UNIT);
            r[i].next.store(n_chunks*i/n*MAX_UNITS, std::memory_order_relaxed);
        }
    }

    // the rows first to last - 1, false if all are taken
    bool take(int l3, int64_t & first, int64_t & last) {
        for (int i = 0; i < n; ++i) {
            range & q = r[(l3 + i)%n];
            const int64_t left = q.end - q.next.load(std::memory_order_relaxed);
            if (left > 0) {
                const int64_t k = std::max(min_units, std::min(left/per_take, MAX_UNITS));
                const int64_t c = q.next.fetch_add(k, std::memory_order_relaxed);
                if (c < q.end) {
                    first = c*UNIT;
                    last  = std::min(c + k, q.end)*UNIT;
                    return true;
                }
            }
        }
        return false;
    }
};

// the order in which the cores of an L3 cache read the weights of an op: their chunks of gate and up, then those of down
struct read_order {
    const ggml_cpu_ffn * f = nullptr;
    int64_t a0 = 0, n0 = 0; // the first chunk and the number of chunks of gate and up
    int64_t a1 = 0, n1 = 0; // the same of down
    size_t  sg = 0, su = 0, sd = 0; // bytes of a chunk
    size_t  size = 0;

    read_order() = default;
    read_order(const ggml_cpu_ffn & f, int id, int n);

    // where the byte pos is, left: the bytes there
    const uint8_t * find(size_t pos, size_t & left) const;
};

// While the CPU waits for the device, a thread per L3 cache reads the first weights that the next op needs.
// The op itself then fetches the others long before it needs them, so the memory is busy all the time and the head start lasts until the end of the op.
struct read_ahead {
    static constexpr size_t PIECE = 4096;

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
    counter done[MAX_L3]; // bytes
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
};

struct ggml_cpu_ffn {
    matrix gate;
    matrix up;
    matrix down;
    uint8_t * data = nullptr;
    size_t    size = 0;
    int64_t   skip = 0; // neurons that something else computes
    const ggml_cpu_ffn * next = nullptr; // the one that runs after this one
    ggml_cpu_ffn_work * work = nullptr;

    ~ggml_cpu_ffn() {
        if (work != nullptr && work->ahead) {
            work->ahead->forget();
        }
#if defined(__linux__)
        if (data != nullptr) {
            munmap(data, size);
        }
#else
        free(data);
#endif
    }
};

namespace {

read_order::read_order(const ggml_cpu_ffn & f, int id, int n) : f(&f) {
    const auto bytes = [](const matrix & w, int64_t c0) {
        return w.info->kind == PACK_K ? (w.stride - ggml_row_size(w.type, c0))*CHUNK : (w.stride - c0/QK_K*pack_block_size(w.info->kind))*(CHUNK/ROWS);
    };
    const int64_t m0 = (f.down.n_in - f.skip)/CHUNK;
    const int64_t m1 = f.down.n_out/CHUNK;
    a0   = m0*id/n;
    n0   = m0*(id + 1)/n - a0;
    a1   = m1*id/n;
    n1   = m1*(id + 1)/n - a1;
    sg   = bytes(f.gate, 0);
    su   = bytes(f.up,   0);
    sd   = bytes(f.down, f.skip);
    size = n0*(sg + su) + n1*sd;
}

const uint8_t * read_order::find(size_t pos, size_t & left) const {
    const auto at = [&](const matrix & w, int64_t c0, int64_t row, size_t offs) {
        const bool   k    = w.info->kind == PACK_K;
        const size_t skip = k ? ggml_row_size(w.type, c0) : c0/QK_K*pack_block_size(w.info->kind);
        const size_t n    = w.stride - skip;
        left = n - offs%n;
        return w.data + (row/(k ? 1 : ROWS) + offs/n)*w.stride + skip + offs%n;
    };
    const size_t s0 = sg + su;
    if (pos >= n0*s0) {
        pos -= n0*s0;
        return at(f->down, f->skip, (a1 + pos/sd)*CHUNK, pos%sd);
    }
    const int64_t row  = f->skip + (a0 + pos/s0)*CHUNK;
    const size_t  offs = pos%s0;
    return offs < sg ? at(f->gate, 0, row, offs) : at(f->up, 0, row, offs - sg);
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
            const read_order order(*ffn, id, l3.n);
            const size_t n = std::min(size, order.size);
            for (size_t pos = 0; pos < n && gen.load(std::memory_order_relaxed) == g;) {
                size_t left;
                const uint8_t * p = order.find(pos, left);
                left = std::min(left, PIECE);
                for (size_t i = 0; i < left; i += 64) {
                    (void) *(const volatile uint8_t *) (p + i);
                }
                pos += left;
                done[id].n.store(pos, std::memory_order_relaxed);
            }
        }
        n_busy.fetch_sub(1);
    }
}

// what a thread fetches for later while it computes
struct far_reader {
    read_order order;
    size_t     head = 0; // bytes that are in the cache at the start of the op

    // for the tiles that read n bytes from pos on, in nb blocks
    far_lines get(size_t pos, size_t n, int64_t nb) const {
        far_lines r;
        if (head == 0) {
            return r;
        }
        const double f = (double) (order.size - head)/order.size;
        const size_t from = head + (size_t) (pos*f);
        const size_t to   = std::min(order.size, head + (size_t) ((pos + n)*f));
        if (from >= to) {
            return r;
        }
        size_t left;
        r.p = order.find(from, left);
        r.n = (int) ((left + 63)/64);
        size_t left2;
        r.p2 = from + left < order.size ? order.find(from + left, left2) : r.p;
        r.per_block = (int) std::min<int64_t>(16, ((int64_t) (to - from)/64 + nb - 1)/nb);
        return r;
    }
};

void convert_rows(input_rows & in, const float * x, size_t stride, int64_t n, int nr, const pack_info * a, const pack_info * b, int ith, int nth) {
    const int64_t nb = n/QK_K;
    const int64_t i0 = nb*nr*ith/nth;
    const int64_t i1 = nb*nr*(ith + 1)/nth;
    int max_sum = 0;
    for (int64_t i = i0; i < i1; ++i) {
        block_x t;
        moe_x86::convert(x + i/nb*stride + i%nb*QK_K, &t, QK_K);
        ffn_x & y = in.y[i];
        memcpy(y.qs, t.qs, sizeof(y.qs));
        y.d = t.d;
        max_sum = std::max(max_sum, input_rows::lane_sum(y.qs));
        if ((a && a->kind == PACK_K) || (b && b->kind == PACK_K)) {
            block_q8_K & k = in.k[i];
            memcpy(k.qs, t.qs, sizeof(k.qs));
            memcpy(k.bsums, t.bsums, sizeof(k.bsums));
            k.d = t.d;
        }
    }
    int m = in.max_sum.load(std::memory_order_relaxed);
    while (m < max_sum && !in.max_sum.compare_exchange_weak(m, max_sum, std::memory_order_relaxed)) {
    }
}

// after convert_rows of all threads
void convert_bias(input_rows & in, int64_t n, int nr, const pack_info * a, const pack_info * b, int ith, int nth) {
    const int64_t nb = n/QK_K;
    const int max_sum = in.max_sum.load(std::memory_order_relaxed);
    for (int64_t i = nb*nr*ith/nth; i < nb*nr*(ith + 1)/nth; ++i) {
        const pack_info * m[2] = { a, b };
        for (int j = 0; j < 2; ++j) {
            if (m[j] && m[j]->kind != PACK_K) {
                set_bias(*m[j], needs_halves(*m[j], max_sum), in.y[i].qs, in.y[i].bias[j]);
            }
        }
    }
}

// rows r0..r1 of the matrix without its first c0 columns times all input rows, out has the first of these rows
void mul_rows(const matrix & w, int64_t c0, const input_rows & in, int ibias, int64_t r0, int64_t r1, int nr, float * out, size_t stride_out, const far_reader & far, size_t pos) {
    const int64_t nb = (w.n_in - c0)/QK_K;
    if (w.info->kind == PACK_K) {
        ggml_cpu_few_rows(w.type, w.n_in - c0, (const char *) w.data + ggml_row_size(w.type, c0) + r0*w.stride, w.stride, 0, r1 - r0, (const char *) in.k.data(), nb*sizeof(block_q8_K), nr, out, stride_out);
        return;
    }
    const bool halves = needs_halves(*w.info, in.max_sum.load(std::memory_order_relaxed));
    const size_t offs = c0/QK_K*pack_block_size(w.info->kind);
    const size_t n    = w.stride - offs; // bytes of a tile
    for (int j = 0; j < nr; j += MAX_NR) {
        const tile_fn fn = get_tile(w.info->kind, halves, std::min(MAX_NR, nr - j));
        for (int64_t r = r0; r < r1; r += ROWS) {
            fn(*w.info, *w.tab, w.data + r/ROWS*w.stride + offs, nb, in.y + j*nb, ibias, out + j*stride_out + (r - r0), stride_out,
                j == 0 ? far.get(pos + (r - r0)/ROWS*n, n, nb) : far_lines());
        }
    }
}

} // namespace

bool ggml_cpu_ffn_supported(enum ggml_type type) {
    return get_info(type).kind != PACK_NONE;
}

double ggml_cpu_ffn_bytes(enum ggml_type type, int64_t n) {
    const pack_info & info = get_info(type);
    return info.kind == PACK_K ? (double) ggml_row_size(type, n) : (double) n*pack_block_size(info.kind)/(ROWS*QK_K);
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
    f->size = GGML_PAD(s0 + s1 + f->down.size() + 4096, 2u << 20);
#if defined(__linux__)
    f->data = (uint8_t *) mmap(nullptr, f->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (f->data == MAP_FAILED) {
        f->data = nullptr;
    } else {
        madvise(f->data, f->size, MADV_HUGEPAGE);
    }
#else
    f->data = (uint8_t *) malloc(f->size);
#endif
    if (f->data == nullptr) {
        delete f;
        return nullptr;
    }
    f->gate.data = f->data;
    f->up  .data = f->data + s0;
    f->down.data = f->data + s0 + s1;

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
    return ffn->size;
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

void ggml_cpu_ffn_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    ggml_cpu_ffn      & f = *(ggml_cpu_ffn *) userdata;
    ggml_cpu_ffn_work & w = *f.work;
    const ggml_tensor * x = dst->src[0];
    const int     nr = (int) x->ne[1];
    const int64_t r0 = f.skip;
    const int64_t n  = f.down.n_in - r0;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->ne[0] == f.gate.n_in && dst->ne[0] == f.down.n_out && dst->ne[1] == nr);

    const int l3 = w.l3.current();
    w.barrier.wait(nth, [&] {
        w.in .resize(nr*f.gate.n_in/QK_K);
        w.mid.resize(nr*n/QK_K);
        if (w.act.size() < (size_t) (nr*n + 16)) {
            w.act.resize(nr*n + 16);
        }
        w.in .max_sum = 0;
        w.mid.max_sum = 0;
        w.queue.set(n, w.l3.n, nth, f.gate.info->kind == PACK_K || f.up.info->kind == PACK_K);
    });
    // no cache line belongs to two threads
    float * act = (float *) GGML_PAD((uintptr_t) w.act.data(), 64);
    convert_rows(w.in, (const float *) x->data, x->nb[1]/sizeof(float), f.gate.n_in, nr, f.gate.info, f.up.info, ith, nth);
    w.barrier.wait(nth, [] {});
    convert_bias(w.in, f.gate.n_in, nr, f.gate.info, f.up.info, ith, nth);
    w.barrier.wait(nth, [&] {
        if (w.ahead) {
            w.ahead->end();
        }
    });
    far_reader far;
    if (w.ahead && w.ahead->ffn == &f) {
        far.order = read_order(f, l3, w.l3.n);
        far.head  = w.ahead->done[l3].n.load(std::memory_order_relaxed);
    }
    const far_reader far_none;

    for (int64_t r, r_end; w.queue.take(l3, r, r_end);) {
        const int64_t n_rows = r_end - r;
        // the rows of another L3 cache have no place in the order
        const int64_t r_own = r - far.order.a0*CHUNK;
        const bool    own   = r_own >= 0 && r_own < far.order.n0*CHUNK;
        float g[CHUNK*MAX_NR];
        float u[CHUNK*MAX_NR];
        for (int j = 0; j < nr; j += MAX_NR) {
            const int m = std::min(MAX_NR, nr - j);
            // the input rows from j on
            struct { const matrix & w; int ibias; float * out; } todo[2] = { { f.gate, 0, g }, { f.up, 1, u } };
            for (auto & t : todo) {
                const int64_t nb = t.w.n_in/QK_K;
                if (t.w.info->kind == PACK_K) {
                    ggml_cpu_few_rows(t.w.type, t.w.n_in, (const char *) t.w.data + (r0 + r)*t.w.stride, t.w.stride, 0, n_rows, (const char *) (w.in.k.data() + j*nb), nb*sizeof(block_q8_K), m, t.out, CHUNK);
                    continue;
                }
                const tile_fn fn = get_tile(t.w.info->kind, needs_halves(*t.w.info, w.in.max_sum.load(std::memory_order_relaxed)), m);
                for (int64_t i = 0; i < n_rows; i += ROWS) {
                    const size_t pos = (r_own + i)/CHUNK*(far.order.sg + far.order.su) + t.ibias*far.order.sg + (r_own + i)%CHUNK/ROWS*t.w.stride;
                    fn(*t.w.info, *t.w.tab, t.w.data + (r0 + r + i)/ROWS*t.w.stride, nb, w.in.y + j*nb, t.ibias, t.out + i, CHUNK,
                        own && j == 0 ? far.get(pos, t.w.stride, nb) : far_lines());
                }
            }
            for (int k = 0; k < m; ++k) {
                float * out = act + (j + k)*n + r;
                ggml_vec_silu_f32(n_rows, out, g + k*CHUNK);
                for (int64_t i = 0; i < n_rows; ++i) {
                    out[i] *= u[k*CHUNK + i];
                }
            }
        }
    }
    w.barrier.wait(nth, [&] {
        w.queue.set(f.down.n_out, w.l3.n, nth, f.down.info->kind == PACK_K);
    });
    convert_rows(w.mid, act, n, n, nr, f.down.info, nullptr, ith, nth);
    w.barrier.wait(nth, [] {});
    convert_bias(w.mid, n, nr, f.down.info, nullptr, ith, nth);
    w.barrier.wait(nth, [] {});

    for (int64_t r, r_end; w.queue.take(l3, r, r_end);) {
        const int64_t r_own = r - far.order.a1*CHUNK;
        const bool    own   = r_own >= 0 && r_own < far.order.n1*CHUNK;
        const size_t  pos   = far.order.n0*(far.order.sg + far.order.su) + r_own/ROWS*(far.order.sd/(CHUNK/ROWS));
        mul_rows(f.down, r0, w.mid, 0, r, std::min(r_end, f.down.n_out), nr, (float *) dst->data + r, dst->nb[1]/sizeof(float), own ? far : far_none, pos);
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
struct ggml_cpu_ffn * ggml_cpu_ffn_new(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int64_t, int64_t, struct ggml_cpu_ffn_work *) { return nullptr; }
void ggml_cpu_ffn_free(struct ggml_cpu_ffn *) {}
size_t ggml_cpu_ffn_size(const struct ggml_cpu_ffn *) { return 0; }
void ggml_cpu_ffn_skip(struct ggml_cpu_ffn *, int64_t) {}
void ggml_cpu_ffn_set_next(struct ggml_cpu_ffn *, const struct ggml_cpu_ffn *) {}
void ggml_cpu_ffn_compute(struct ggml_tensor *, int, int, void *) { GGML_ABORT("not supported"); }

#endif

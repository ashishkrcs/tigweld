#define GGML_COMMON_IMPL_C
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "few-rows.h"
#include "moe-host-x86.h"
#include "win-compat.h"

#include <cstdlib>
#include <memory>

#if defined(GGML_MOE_HOST_FAST)

namespace {

using namespace moe_x86;

constexpr int BIAS = 43;

// the values of a block_q8_K
struct alignas(32) few_x {
    int8_t  qs[QK_K];
    int16_t quad[QK_K/4]; // BIAS times the sums of 4 values, in the order of sum2
    float   d;
    float   pad[7];
};

void few_convert(const block_q8_K * x, few_x * y, int64_t nb) {
    const __m256i one  = _mm256_set1_epi8(1);
    const __m256i bias = _mm256_set1_epi16(BIAS);
    for (int64_t i = 0; i < nb; ++i) {
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i *) (x[i].qs + 64*k));
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[i].qs + 64*k + 32));
            _mm256_store_si256((__m256i *) (y[i].qs + 64*k),      a);
            _mm256_store_si256((__m256i *) (y[i].qs + 64*k + 32), b);
            _mm256_store_si256((__m256i *) (y[i].quad + 16*k), _mm256_mullo_epi16(bias, sum2(_mm256_maddubs_epi16(one, a), _mm256_maddubs_epi16(one, b))));
        }
        y[i].d = x[i].d;
    }
}

// the signs of 8 values as bytes of 1 or -1
struct sign_table {
    alignas(64) uint64_t all [256];
    alignas(64) uint64_t even[128]; // the 8th sign makes the number of negative values even
    sign_table() {
        for (int i = 0; i < 256; ++i) {
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) {
                v |= (uint64_t) (i >> j & 1 ? 0xff : 0x01) << 8*j;
            }
            all[i] = v;
        }
        for (int i = 0; i < 128; ++i) {
            even[i] = all[i | ((__builtin_popcount(i) & 1) << 7)];
        }
    }
};
const sign_table signs;

inline __attribute__((always_inline)) __m256i gather4(const uint64_t * t, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const __m128i lo = _mm_insert_epi64(_mm_loadl_epi64((const __m128i *) (t + a)), (long long) t[b], 1);
    const __m128i hi = _mm_insert_epi64(_mm_loadl_epi64((const __m128i *) (t + c)), (long long) t[d], 1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// values of up to +-43 as unsigned bytes with a bias. The sums of 4 products can wrap, they fit again when the sums of the bias are taken away.
struct iq2_values {
    __m256i u[8];
    __m256i s[4]; // the scales in the order of sum2
    float   d;

    // sc: a scale per 16 values
    inline __attribute__((always_inline)) void set_scales(__m128i sc) {
        const __m256i b = _mm256_broadcastsi128_si256(sc);
        const __m256i o = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 2, -1, 2, -1, 2, -1, 2, -1, 1, -1, 1, -1, 1, -1, 1, -1, 3, -1, 3, -1, 3, -1, 3, -1);
        s[0] = _mm256_shuffle_epi8(b, o);
        s[1] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(4)));
        s[2] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(8)));
        s[3] = _mm256_shuffle_epi8(b, _mm256_or_si256(o, _mm256_set1_epi8(12)));
    }

    // 16 scales of 4 bits, times 2 plus 1
    inline __attribute__((always_inline)) void set_scales4(const uint8_t * p) {
        const __m128i t  = _mm_loadl_epi64((const __m128i *) p);
        const __m128i m4 = _mm_set1_epi8(15);
        const __m128i v  = _mm_unpacklo_epi8(_mm_and_si128(t, m4), _mm_and_si128(_mm_srli_epi16(t, 4), m4));
        set_scales(_mm_or_si128(_mm_add_epi8(v, v), _mm_set1_epi8(1)));
    }

    inline __attribute__((always_inline)) void set(int k, __m256i grid, __m256i sign) {
        u[k] = _mm256_add_epi8(_mm256_sign_epi8(grid, sign), _mm256_set1_epi8(BIAS));
    }

    inline __attribute__((always_inline)) __m256 add(__m256 acc, const few_x & x) const {
        const __m256i * v = (const __m256i *) x.qs;
        const __m256i * q = (const __m256i *) x.quad;
        __m256i t = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i p = sum2(_mm256_maddubs_epi16(u[2*k], v[2*k]), _mm256_maddubs_epi16(u[2*k + 1], v[2*k + 1]));
            t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_sub_epi16(p, q[k]), s[k]));
        }
        return _mm256_fmadd_ps(_mm256_set1_ps(d*x.d), _mm256_cvtepi32_ps(t), acc);
    }
};

struct iq2_xxs_values : iq2_values {
    typedef block_iq2_xxs type;

    inline __attribute__((always_inline)) void decode(const block_iq2_xxs & w) {
        alignas(16) uint8_t sc[16];
        for (int k = 0; k < 8; ++k) {
            uint32_t q[2];
            memcpy(q, w.qs + 4*k, sizeof(q));
            set(k, gather4(iq2xxs_grid, q[0] & 255, q[0] >> 8 & 255, q[0] >> 16 & 255, q[0] >> 24),
                   gather4(signs.even,  q[1] & 127, q[1] >> 7 & 127, q[1] >> 14 & 127, q[1] >> 21 & 127));
            sc[2*k] = sc[2*k + 1] = (q[1] >> 27) | 1;
        }
        set_scales(_mm_load_si128((const __m128i *) sc));
        d = 0.125f*_cvtsh_ss(w.d);
    }
};

struct iq2_xs_values : iq2_values {
    typedef block_iq2_xs type;

    inline __attribute__((always_inline)) void decode(const block_iq2_xs & w) {
        for (int k = 0; k < 8; ++k) {
            const uint16_t * q = w.qs + 4*k;
            set(k, gather4(iq2xs_grid, q[0] & 511, q[1] & 511, q[2] & 511, q[3] & 511),
                   gather4(signs.even, q[0] >> 9,  q[1] >> 9,  q[2] >> 9,  q[3] >> 9));
        }
        set_scales4(w.scales);
        d = 0.125f*_cvtsh_ss(w.d);
    }
};

struct iq2_s_values : iq2_values {
    typedef block_iq2_s type;

    inline __attribute__((always_inline)) void decode(const block_iq2_s & w) {
        const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bits   = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        const __m256i one    = _mm256_set1_epi8(1);
        for (int k = 0; k < 8; ++k) {
            const uint8_t * q = w.qs + 4*k;
            const uint32_t  h = w.qh[k];
            int32_t sg;
            memcpy(&sg, w.qs + QK_K/8 + 4*k, sizeof(sg));
            const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sg), spread), bits), bits);
            set(k, gather4(iq2s_grid, q[0] | (h << 8 & 0x300), q[1] | (h << 6 & 0x300), q[2] | (h << 4 & 0x300), q[3] | (h << 2 & 0x300)),
                   _mm256_or_si256(neg, one));
        }
        set_scales4(w.scales);
        d = 0.125f*_cvtsh_ss(w.d);
    }
};

// the kernels for K quants take another form of the input
void k_convert(const block_q8_K * x, block_x * y, int64_t nb) {
    const __m256i one = _mm256_set1_epi8(1);
    for (int64_t i = 0; i < nb; ++i) {
        memcpy(y[i].qs, x[i].qs, sizeof(y[i].qs));
        memcpy(y[i].bsums, x[i].bsums, sizeof(y[i].bsums));
        const __m256i * q = (const __m256i *) y[i].qs;
        for (int k = 0; k < 2; ++k) {
            const __m256i h = sum4(_mm256_maddubs_epi16(one, q[4*k]), _mm256_maddubs_epi16(one, q[4*k + 1]), _mm256_maddubs_epi16(one, q[4*k + 2]), _mm256_maddubs_epi16(one, q[4*k + 3]));
            _mm256_store_si256((__m256i *) (y[i].half + 16*k), _mm256_slli_epi16(h, 2));
        }
        y[i].d = x[i].d;
    }
}

template <typename B, typename X, int NR>
void few_rows_n(int64_t nb, const char * w, size_t stride_w, int64_t r0, int64_t r1, const X * x, float * out, size_t stride_out) {
    for (int64_t i = r0; i < r1; ++i) {
        const typename B::type * b = (const typename B::type *) (w + i*stride_w);
        __m256 acc[NR];
        for (int r = 0; r < NR; ++r) {
            acc[r] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            _mm_prefetch((const char *) (b + k) + 1024, _MM_HINT_T0);
            B v;
            v.decode(b[k]);
            for (int r = 0; r < NR; ++r) {
                acc[r] = v.add(acc[r], x[r*nb + k]);
            }
        }
        for (int r = 0; r < NR; ++r) {
            out[r*stride_out + i] = hsum(acc[r]);
        }
    }
}

template <typename B, typename X>
void few_rows_t(int64_t nb, const char * w, size_t stride_w, int64_t r0, int64_t r1, const X * x, int nr, float * out, size_t stride_out) {
    switch (nr) {
        case 1: few_rows_n<B, X, 1>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 2: few_rows_n<B, X, 2>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 3: few_rows_n<B, X, 3>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 4: few_rows_n<B, X, 4>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 5: few_rows_n<B, X, 5>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 6: few_rows_n<B, X, 6>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 7: few_rows_n<B, X, 7>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        case 8: few_rows_n<B, X, 8>(nb, w, stride_w, r0, r1, x, out, stride_out); break;
        default: GGML_ABORT("too many rows");
    }
}

template <typename T>
T * few_buffer(size_t n) {
    struct free_buf { void operator()(void * p) const { ggml_cpu_aligned_delete(p); } };
    static thread_local std::unique_ptr<void, free_buf> buf;
    static thread_local size_t size = 0;
    const size_t need = GGML_PAD(n*sizeof(T), 64);
    if (need > size) {
        buf.reset(ggml_cpu_aligned_new(64, need));
        GGML_ASSERT(buf);
        size = need;
    }
    return (T *) buf.get();
}

} // namespace

bool ggml_cpu_few_rows_supported(enum ggml_type type) {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_CPU_FEW");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return true;
        default:
            return false;
    }
}

void ggml_cpu_few_rows(enum ggml_type type, int64_t n, const char * w, size_t stride_w, int64_t r0, int64_t r1,
        const char * x, size_t stride_x, int nr, float * out, size_t stride_out) {
    const int64_t nb = n/QK_K;
    for (; nr > 0; nr -= 8, x += 8*stride_x, out += 8*stride_out) {
        const int m = nr < 8 ? nr : 8;
        if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
            block_x * y = few_buffer<block_x>(m*nb);
            for (int r = 0; r < m; ++r) {
                k_convert((const block_q8_K *) (x + r*stride_x), y + r*nb, nb);
            }
            if (type == GGML_TYPE_Q2_K) {
                few_rows_t<q2_block>(nb, w, stride_w, r0, r1, y, m, out, stride_out);
            } else {
                few_rows_t<q3_block>(nb, w, stride_w, r0, r1, y, m, out, stride_out);
            }
            continue;
        }
        few_x * y = few_buffer<few_x>(m*nb);
        for (int r = 0; r < m; ++r) {
            few_convert((const block_q8_K *) (x + r*stride_x), y + r*nb, nb);
        }
        switch (type) {
            case GGML_TYPE_IQ2_XXS: few_rows_t<iq2_xxs_values>(nb, w, stride_w, r0, r1, y, m, out, stride_out); break;
            case GGML_TYPE_IQ2_XS:  few_rows_t<iq2_xs_values> (nb, w, stride_w, r0, r1, y, m, out, stride_out); break;
            case GGML_TYPE_IQ2_S:   few_rows_t<iq2_s_values>  (nb, w, stride_w, r0, r1, y, m, out, stride_out); break;
            default: GGML_ABORT("type");
        }
    }
}

#else

bool ggml_cpu_few_rows_supported(enum ggml_type) {
    return false;
}

void ggml_cpu_few_rows(enum ggml_type, int64_t, const char *, size_t, int64_t, int64_t, const char *, size_t, int, float *, size_t) {
    GGML_ABORT("not supported");
}

#endif

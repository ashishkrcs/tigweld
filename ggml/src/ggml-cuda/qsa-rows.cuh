#pragma once

// The selection of the sparse attention (qwen4exp QSA) for up to 8 tokens, see ggml_compute_forward_internal_qsa_rows.
// Two kernels: the scores of the pooled keys, 4 heads of 128 values, with the m16n8k8 FP16 MMA (Turing) on the Q8_0 rows in place,
// then one block per token that finds the best keys and lists their cells.
// The number of keys comes from the cells in device memory: a captured graph works at any length of the sequence.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

constexpr int QR_KEYS      = 8;         // keys per MMA tile
constexpr int QR_ROW       = 4*34;      // bytes per key: 4 blocks of Q8_0
constexpr int QR_MEMBERS   = 4;         // cells per key
constexpr int QR_MAX_TOK   = 8;
constexpr int QR_SC_NWARPS = 4;
constexpr int QR_NWARPS    = 16;        // of a block of the selection
constexpr int QR_NTHREADS  = QR_NWARPS*32;
constexpr int QR_NBINS     = 1024;
constexpr int QR_NCAND     = 4*QR_NTHREADS;
constexpr int QR_NTIES     = 128;
constexpr int QR_BIN0      = 117 << 6;  // 2^-10, the bins of the sample have 6 bits of the mantissa

static __device__ __forceinline__ void qr_mma_f16(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

static __device__ __forceinline__ uint32_t qr_half2(const float x, const float y) {
    const half2 h = make_half2(__float2half(x), __float2half(y));
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ float qr_half_float(const uint32_t x) {
    const uint16_t h = (uint16_t) x;
    return __half2float(*(const half *) &h);
}

// 2 int8 values, in the low bytes of x with the sign bit inverted, as FP16: 1024 + (v + 128) - 1152
template <int hi>
static __device__ __forceinline__ uint32_t qr_int8_half2(const uint32_t x) {
    const uint32_t v = __byte_perm(x, 0x64646464u, hi ? 0x4342 : 0x4140);
    const uint32_t c = 0x64806480u;
    const half2 r = __hsub2(*(const half2 *) &v, *(const half2 *) &c);
    return *(const uint32_t *) &r;
}

// the score of a key: the sum of the rectified dot products of the heads. nt: groups of 4 tokens
// parts: 1: the queries as FP16, 2: with a second FP16 part for the rest, about the precision of F32
// the part of a lane: the values 2*(lane%4) and the next one of each step of 8, of the heads odd and odd + 2 of the token lane/8 of each group
template <int nt, int parts>
static __device__ __forceinline__ void qr_queries(
        const char * __restrict__ q, const int64_t nbq1, const int64_t nbq2, const int n_tokens, uint32_t (&a)[nt][parts][16][2]) {
    const int lc   = threadIdx.x & 3;
    const int odd  = (threadIdx.x >> 2) & 1;
    const int tok0 = threadIdx.x >> 3;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int  tok  = tok0 + 4*t;
        const bool live = tok < n_tokens;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 * row = (const float4 *) (q + (live ? tok : 0)*nbq2 + (odd + 2*h)*nbq1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = row[(i/2)*8 + lc*2 + i%2];
                a[t][0][2*i + 0][h] = qr_half2(v.x, v.y);
                a[t][0][2*i + 1][h] = qr_half2(v.z, v.w);
                if constexpr (parts == 2) {
                    a[t][1][2*i + 0][h] = qr_half2(v.x - __half2float(__float2half(v.x)), v.y - __half2float(__float2half(v.y)));
                    a[t][1][2*i + 1][h] = qr_half2(v.z - __half2float(__float2half(v.z)), v.w - __half2float(__float2half(v.w)));
                }
            }
        }
    }
}

// 8 keys with one MMA per 8 values and group. row: the values 8*(lane%4) and the next 7 of the first Q8_0 block of key lane/4
// a lane gets the scores of the key 2*(lane%4) + (lane/4)%2 for the tokens lane/8 + 4*t
template <int nt, int parts>
static __device__ __forceinline__ void qr_score_tile(const uint8_t * row, const uint32_t (&a)[nt][parts][16][2], const float weight, float (&score)[nt]) {
    const int lc  = threadIdx.x & 3;
    const int odd = (threadIdx.x >> 2) & 1;

    // the values of block b are at 34*b + 2 + 8*lc, the rows are aligned to 8 bytes
    const uint2 w0 = *(const uint2 *) (row +   0);
    const uint2 w1 = *(const uint2 *) (row +   8);
    const uint2 w2 = *(const uint2 *) (row +  64);
    const uint2 w3 = *(const uint2 *) (row +  72);
    const uint2 w4 = *(const uint2 *) (row + 104);
    uint32_t x[4][2];
    x[0][0] = (w0.x >> 16) | (w0.y << 16);
    x[0][1] = (w0.y >> 16) | (w1.x << 16);
    x[1][0] = *(const uint32_t *) (row + 36);
    x[1][1] = *(const uint32_t *) (row + 40);
    x[2][0] = (w2.y >> 16) | (w3.x << 16);
    x[2][1] = (w3.x >> 16) | (w3.y << 16);
    x[3][0] = w4.x;
    x[3][1] = w4.y;

    // the scales of the blocks 0 and 2 are in the words of the lanes with lc = 0, the ones of the blocks 1 and 3 in those with lc = 3
    const uint32_t scales = lc == 0 ? (w0.x & 0xFFFFu) | (w2.y << 16) : (w1.x >> 16) | (w3.y & 0xFFFF0000u);
    uint32_t d02[2];
    uint32_t d13[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        d02[i] = __shfl_sync(0xFFFFFFFFu, scales, (2*lc + i)*4 + 0);
        d13[i] = __shfl_sync(0xFFFFFFFFu, scales, (2*lc + i)*4 + 3);
    }

    float sum[nt][4];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        sum[t][0] = sum[t][1] = sum[t][2] = sum[t][3] = 0.0f;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float c[nt][4];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t v  = x[b][i] ^ 0x80808080u;
            const uint32_t v0 = qr_int8_half2<0>(v);
            const uint32_t v1 = qr_int8_half2<1>(v);
#pragma unroll
            for (int t = 0; t < nt; ++t) {
#pragma unroll
                for (int k = parts - 1; k >= 0; --k) {
                    qr_mma_f16(c[t], a[t][k][4*b + 2*i + 0][0], a[t][k][4*b + 2*i + 0][1], v0);
                    qr_mma_f16(c[t], a[t][k][4*b + 2*i + 1][0], a[t][k][4*b + 2*i + 1][1], v1);
                }
            }
        }
        const uint32_t * s = b % 2 == 0 ? d02 : d13;
        const float d0 = qr_half_float(b < 2 ? s[0] & 0xFFFFu : s[0] >> 16);
        const float d1 = qr_half_float(b < 2 ? s[1] & 0xFFFFu : s[1] >> 16);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            sum[t][0] += c[t][0]*d0;
            sum[t][1] += c[t][1]*d1;
            sum[t][2] += c[t][2]*d0;
            sum[t][3] += c[t][3]*d1;
        }
    }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        // the lane with the other two heads has the same keys
        const float s0    = fmaxf(sum[t][0], 0.0f) + fmaxf(sum[t][2], 0.0f);
        const float s1    = fmaxf(sum[t][1], 0.0f) + fmaxf(sum[t][3], 0.0f);
        const float other = __shfl_xor_sync(0xFFFFFFFFu, odd ? s0 : s1, 4);
        score[t] = ((odd ? s1 : s0) + other)*weight;
    }
}

struct qr_args {
    const char    * q;        // F32 [128, 4, n_tokens]
    int64_t         nbq1;
    int64_t         nbq2;
    const uint8_t * keys;     // Q8_0 [128, n_max], the key of block 0 first
    const int32_t * cells;    // the cell of each token, in ascending order
    float         * score;    // work memory [n_max, n_tokens]
    char          * rows;     // I32 [n_res, n_tokens]
    char          * mask;     // F16 [n_res, n_tokens]
    int64_t         nbr;
    int64_t         nbm;
    float           weight;
    int             n_tokens;
    int             n_max;    // a multiple of 8
    int             n_top;
    int             n_res;
};

// the scores of all the keys, -inf behind the ones that a token sees. nwarps warps share the work
template <int nt, int parts>
static __device__ __forceinline__ void qr_score_all(const qr_args & a, const int iwarp, const int nwarps) {
    const int lane = threadIdx.x;
    const int lr   = lane >> 2;
    const int lc   = lane & 3;
    const int odd  = lr & 1;
    const int tok0 = lr >> 1;

    const int n_keys = (a.cells[a.n_tokens - 1] + 1)/QR_MEMBERS; // the last token sees the most

    uint32_t q[nt][parts][16][2];
    int      n_visible[nt];
    qr_queries<nt, parts>(a.q, a.nbq1, a.nbq2, a.n_tokens, q);
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int tok = tok0 + 4*t;
        n_visible[t] = tok < a.n_tokens ? (a.cells[tok] + 1)/QR_MEMBERS : 0;
    }

    for (int p0 = iwarp*QR_KEYS; p0 < n_keys; p0 += nwarps*QR_KEYS) {
        float score[nt];
        qr_score_tile<nt, parts>(a.keys + (int64_t) (p0 + lr)*QR_ROW + lc*8, q, a.weight, score);

        const int key = p0 + 2*lc + odd;
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const int tok = tok0 + 4*t;
            if (tok < a.n_tokens) {
                a.score[(int64_t) tok*a.n_max + key] = key < n_visible[t] ? score[t] : -INFINITY;
            }
        }
    }
}

template <int nt, int parts>
__global__ void __launch_bounds__(QR_SC_NWARPS*32, 1) qr_score_kernel(const qr_args a) {
    qr_score_all<nt, parts>(a, blockIdx.x*QR_SC_NWARPS + threadIdx.y, gridDim.x*QR_SC_NWARPS);
}

// in the warp: the sum of the lanes before this one, all: the sum of all lanes
static __device__ __forceinline__ int qr_warp_before(const int count, int & all) {
    int sum = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int prev = __shfl_up_sync(0xFFFFFFFFu, sum, o);
        sum += threadIdx.x >= o ? prev : 0;
    }
    all = __shfl_sync(0xFFFFFFFFu, sum, 31);
    return sum - count;
}

// in the warp: the last lane from which on the counts sum up to at least need. need becomes the rest for this lane, found its count
static __device__ __forceinline__ int qr_find_lane(const int count, int & need, int & found) {
    int sum = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int next = __shfl_down_sync(0xFFFFFFFFu, sum, o);
        sum += threadIdx.x + o < 32 ? next : 0;
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, sum >= need);
    const int      lane   = ballot ? 31 - __clz(ballot) : 0;
    need  = __shfl_sync(0xFFFFFFFFu, need - (sum - count), lane);
    found = __shfl_sync(0xFFFFFFFFu, count, lane);
    return lane;
}

// the last bin from which on the counts sum up to at least need: res = { bin, the rest for this bin, its count }. A warp calls it
static __device__ __forceinline__ void qr_find_bin(const int * hist, int need, int * res) {
    int count = 0;
#pragma unroll
    for (int i = 0; i < QR_NBINS/32; ++i) {
        count += hist[threadIdx.x*(QR_NBINS/32) + i];
    }
    int       found = 0;
    const int group = qr_find_lane(count, need, found);
    const int bin   = group*32 + qr_find_lane(hist[group*32 + threadIdx.x], need, found);
    if (threadIdx.x == 0) {
        res[0] = bin;
        res[1] = need;
        res[2] = found;
    }
}

// the size of the dynamic shared memory for n_max keys: a bit per key
static inline size_t qr_select_smem(const int n_max) {
    return (size_t) (n_max + 31)/32*sizeof(uint32_t);
}

struct qr_cand {
    float score;
    int   key;
};

// the shared memory of the selection, then the taken keys with a bit per key
struct qr_select_mem {
    int   hist  [QR_NBINS];
    float cand_s[QR_NCAND];
    int   cand_p[QR_NCAND];
    float tie_s [QR_NTIES];
    int   tie_p [QR_NTIES];
    int   warp_n[QR_NWARPS];
    int   sh[4];
};

// a block of QR_NTHREADS lists the best keys of the token blockIdx.x. The scores are >= 0, or -inf behind the visible keys. With equal scores the first key wins
// list: with it all the keys with a score of at least list_low are known, n_top or more and up to QR_NCAND, and there are no other scores
static __device__ __forceinline__ void qr_select(const qr_args & a, qr_select_mem & m, uint32_t * bits, const qr_cand * list, const int n_list, const float list_low) {
    const int tid = threadIdx.y*32 + threadIdx.x;

    const int     n_top  = a.n_top;
    const int     n_res  = a.n_res;
    const float * score  = a.score + (int64_t) blockIdx.x*a.n_max;
    int32_t     * rows   = (int32_t  *) (a.rows + (int64_t) blockIdx.x*a.nbr);
    uint16_t    * mask   = (uint16_t *) (a.mask + (int64_t) blockIdx.x*a.nbm);
    const int     cell   = a.cells[blockIdx.x];
    const int     n_keys = (cell + 1)/QR_MEMBERS;

    int   (&hist)  [QR_NBINS]  = m.hist;
    float (&cand_s)[QR_NCAND]  = m.cand_s;
    int   (&cand_p)[QR_NCAND]  = m.cand_p;
    float (&tie_s) [QR_NTIES]  = m.tie_s;
    int   (&tie_p) [QR_NTIES]  = m.tie_p;
    int   (&warp_n)[QR_NWARPS] = m.warp_n;
    int   (&sh)[4]             = m.sh;
    int * before = hist; // of the output, the histogram is free then

    const bool all     = n_keys <= n_top;
    const int  n_words = (n_keys + 31)/32;
    const int  per_thr = (n_words + QR_NTHREADS - 1)/QR_NTHREADS;

    if (!all) {
#pragma unroll
        for (int i = 0; i < QR_NBINS; i += QR_NTHREADS) {
            hist[i + tid] = 0;
        }
        for (int w = tid; w < n_words; w += QR_NTHREADS) {
            bits[w] = 0;
        }
        if (tid == 0) {
            sh[3] = n_list;
        }
        __syncthreads();

        float low = list_low;
        if (list != nullptr) {
            for (int i = tid; i < n_list; i += QR_NTHREADS) {
                const qr_cand c = list[i];
                cand_s[i] = c.score;
                cand_p[i] = c.key;
            }
        } else {
            // a cut from a sample of the scores, low enough that more than n_top scores are above it
            // a long sequence needs more of them, neighbours come with the same load
            const auto count = [&](const float s) {
                atomicAdd(hist + min(max((int) (__float_as_uint(s) >> 17) - QR_BIN0, 0), QR_NBINS - 1), 1);
            };
            const bool wide = n_keys > 16*QR_NCAND;
            for (int i = tid; i < QR_NCAND; i += QR_NTHREADS) {
                if (wide) {
                    const float4 v = ((const float4 *) score)[(int) (((int64_t) i*(n_keys/4))/QR_NCAND)];
                    count(v.x);
                    count(v.y);
                    count(v.z);
                    count(v.w);
                } else {
                    count(score[(int) (((int64_t) i*n_keys)/QR_NCAND)]);
                }
            }
            __syncthreads();
            if (threadIdx.y == 0) {
                const int   n_sample = wide ? 4*QR_NCAND : QR_NCAND;
                const float place    = (float) n_top*n_sample/n_keys;
                qr_find_bin(hist, min((int) (place + (wide ? 4.5f : 3.0f)*sqrtf(place)) + 2, n_sample), sh);
            }
            __syncthreads();
            low = sh[0] > 0 ? __uint_as_float((uint32_t) (sh[0] + QR_BIN0) << 17) : 0.0f;

            // the scores from the cut on
            for (int w0 = 0; w0*4 < n_keys; w0 += 4*QR_NTHREADS) {
                float4 v[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int w = w0 + c*QR_NTHREADS + tid;
                    v[c] = w*4 < n_keys ? ((const float4 *) score)[w] : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
                }
                uint32_t take = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    take |= (v[c].x >= low ? 1u : 0u) << (4*c + 0);
                    take |= (v[c].y >= low ? 1u : 0u) << (4*c + 1);
                    take |= (v[c].z >= low ? 1u : 0u) << (4*c + 2);
                    take |= (v[c].w >= low ? 1u : 0u) << (4*c + 3);
                }
                int       n_warp;
                int       slot = qr_warp_before(__popc(take), n_warp);
                int       base = 0;
                if (n_warp > 0) {
                    if (threadIdx.x == 0) {
                        base = atomicAdd(sh + 3, n_warp);
                    }
                    slot += __shfl_sync(0xFFFFFFFFu, base, 0);
                }
                for (; take != 0; take &= take - 1, ++slot) {
                    const int   i = __ffs(take) - 1;
                    const float4 u = v[i >> 2];
                    const float s = (i & 3) == 0 ? u.x : (i & 3) == 1 ? u.y : (i & 3) == 2 ? u.z : u.w;
                    if (slot < QR_NCAND) {
                        cand_s[slot] = s;
                        cand_p[slot] = (w0 + (i >> 2)*QR_NTHREADS + tid)*4 + (i & 3);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < QR_NBINS; i += QR_NTHREADS) {
                hist[i + tid] = 0;
            }
        }
        __syncthreads();
        const int n_cand = sh[3];
        bool      done   = n_cand >= n_top && n_cand <= QR_NCAND;

        if (done) {
            // the bin of the last taken score, with a cut 1024 bins per octave above it
            const uint32_t low_u = low > 0.0f ? __float_as_uint(low) : (uint32_t) QR_BIN0 << 17;
            const int      shift = low > 0.0f ? 13 : 17; // without a cut the bins of the sample
            const auto bin_of = [&](const float s) {
                const uint32_t u = __float_as_uint(s);
                return u <= low_u ? 0 : (int) min((u - low_u) >> shift, (uint32_t) QR_NBINS - 1);
            };
            for (int i = tid; i < n_cand; i += QR_NTHREADS) {
                atomicAdd(hist + bin_of(cand_s[i]), 1);
            }
            __syncthreads();
            if (threadIdx.y == 0) {
                qr_find_bin(hist, n_top, sh);
                if (threadIdx.x == 0) {
                    sh[3] = 0;
                }
            }
            __syncthreads();
            const int  bin     = sh[0];
            const int  need    = sh[1];
            const int  n_ties  = sh[2];
            const bool all_bin = need == n_ties;
            __syncthreads();
            const bool few = n_ties <= QR_NTIES;
            done = all_bin || few || list != nullptr;

            if (done) {
                for (int i = tid; i < n_cand; i += QR_NTHREADS) {
                    const float s = cand_s[i];
                    const int   p = cand_p[i];
                    const int   b = bin_of(s);
                    if (b > bin || (b == bin && all_bin)) {
                        atomicOr(bits + p/32, 1u << (p % 32));
                    } else if (b == bin && few) {
                        const int c = atomicAdd(sh + 3, 1);
                        tie_s[c] = s;
                        tie_p[c] = p;
                    } else if (b == bin) {
                        int rank = 0;
                        for (int j = 0; j < n_cand; ++j) {
                            rank += bin_of(cand_s[j]) == bin && (cand_s[j] > s || (cand_s[j] == s && cand_p[j] < p));
                        }
                        if (rank < need) {
                            atomicOr(bits + p/32, 1u << (p % 32));
                        }
                    }
                }
                __syncthreads();
                if (!all_bin && few && tid < n_ties) {
                    const float s = tie_s[tid];
                    const int   p = tie_p[tid];
                    int rank = 0;
                    for (int j = 0; j < n_ties; ++j) {
                        rank += tie_s[j] > s || (tie_s[j] == s && tie_p[j] < p);
                    }
                    if (rank < need) {
                        atomicOr(bits + p/32, 1u << (p % 32));
                    }
                }
            }
        }

        if (!done) {
            // the sample was bad or there are too many equal scores: search the last taken score by its bits, then take the equal ones in key order
            const auto count_from = [&](const float cut) {
                int n = 0;
                for (int w = tid; w*4 < n_keys; w += QR_NTHREADS) {
                    const float4 v = ((const float4 *) score)[w];
                    n += (v.x >= cut) + (v.y >= cut) + (v.z >= cut) + (v.w >= cut);
                }
                int total = 0;
                qr_warp_before(n, total);
                if (threadIdx.x == 0) {
                    warp_n[threadIdx.y] = total;
                }
                __syncthreads();
                total = 0;
#pragma unroll
                for (int w = 0; w < QR_NWARPS; ++w) {
                    total += warp_n[w];
                }
                __syncthreads();
                return total;
            };
            // the numbers below the smallest normal one count as 0
            const bool zero = count_from(__uint_as_float(0x00800000u)) < n_top;
            uint32_t   lo   = 0x007FFFFFu;
            uint32_t   hi   = zero ? lo : 0x7F7FFFFFu;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo + 1)/2;
                if (count_from(__uint_as_float(mid)) >= n_top) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const float last = __uint_as_float(lo);
            const int   need = n_top - count_from(__uint_as_float(lo + 1));
            int n_tie = 0;
            for (int w0 = 0; w0*4 < n_keys; w0 += QR_NTHREADS) {
                const int    w = w0 + tid;
                const float4 u = w*4 < n_keys ? ((const float4 *) score)[w] : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
                const float  s[4] = { u.x, u.y, u.z, u.w };
                int n = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    n += s[i] == last;
                }
                int total;
                int place = qr_warp_before(n, total);
                if (threadIdx.x == 0) {
                    warp_n[threadIdx.y] = total;
                }
                __syncthreads();
                total = 0;
#pragma unroll
                for (int i = 0; i < QR_NWARPS; ++i) {
                    place += i < threadIdx.y ? warp_n[i] : 0;
                    total += warp_n[i];
                }
                __syncthreads();
                place += n_tie;
                n_tie += total;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (s[i] > last || (s[i] == last && place < need)) {
                        atomicOr(bits + w/8, 1u << (4*(w % 8) + i));
                    }
                    place += s[i] == last;
                }
            }
        }
        __syncthreads();

        // the number of taken keys before the words of this thread
        int n = 0;
        for (int i = 0; i < per_thr; ++i) {
            const int w = tid*per_thr + i;
            n += w < n_words ? __popc(bits[w]) : 0;
        }
        int total;
        int place = qr_warp_before(n, total);
        if (threadIdx.x == 0) {
            warp_n[threadIdx.y] = total;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < QR_NWARPS; ++i) {
            place += i < threadIdx.y ? warp_n[i] : 0;
        }
        before[tid] = place;
        __syncthreads();
    }

    // the cells of the taken keys in key order
    for (int i = tid; i < n_top; i += QR_NTHREADS) {
        int  p    = i;
        bool live = i < n_keys;
        if (!all) {
            int thr = 0;
#pragma unroll
            for (int s = QR_NTHREADS/2; s > 0; s >>= 1) {
                thr += before[thr + s] <= i ? s : 0;
            }
            int      rest = i - before[thr];
            int      w    = thr*per_thr;
            uint32_t x    = bits[w];
            for (int n = __popc(x); rest >= n; n = __popc(x)) {
                rest -= n;
                x = bits[++w];
            }
            int pos = 0;
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const int n = __popc((x >> pos) & ((1u << s) - 1));
                if (rest >= n) {
                    rest -= n;
                    pos  += s;
                }
            }
            p    = 32*w + pos;
            live = true;
        }
        ((int4  *) rows)[i] = live ? make_int4(4*p, 4*p + 1, 4*p + 2, 4*p + 3) : make_int4(-1, -1, -1, -1);
        ((uint2 *) mask)[i] = live ? make_uint2(0, 0) : make_uint2(0xFC00FC00u, 0xFC00FC00u); // FP16: 0 or -inf
    }

    // the cells of the open block have a fixed place, the rest is padding
    const int n_open = (cell + 1)%QR_MEMBERS;
    for (int e = n_top*QR_MEMBERS + tid; e < n_res; e += QR_NTHREADS) {
        const int k = e - n_top*QR_MEMBERS;
        rows[e] = k < n_open ? cell - k : -1;
        mask[e] = k < n_open ? 0 : 0xFC00;
    }
}

__global__ void __launch_bounds__(QR_NTHREADS, 1) qr_select_kernel(const qr_args a) {
    extern __shared__ uint32_t bits[];
    __shared__ qr_select_mem m;
    qr_select(a, m, bits, nullptr, 0, 0.0f);
}

static inline dim3 qr_score_grid(const qr_args & a, const int nsm, const int blocks_per_sm) {
    const int n_tiles = (a.n_max/QR_KEYS + QR_SC_NWARPS - 1)/QR_SC_NWARPS;
    return dim3(n_tiles < blocks_per_sm*nsm ? n_tiles : blocks_per_sm*nsm);
}

static inline void qr_launch(const qr_args & a, const int nsm, const int parts, const int blocks_per_sm, cudaStream_t stream) {
    const dim3 grid = qr_score_grid(a, nsm, blocks_per_sm);
    const dim3 block(32, QR_SC_NWARPS);
    if (a.n_tokens <= 4) {
        (parts == 2 ? qr_score_kernel<1, 2> : qr_score_kernel<1, 1>)<<<grid, block, 0, stream>>>(a);
    } else {
        (parts == 2 ? qr_score_kernel<2, 2> : qr_score_kernel<2, 1>)<<<grid, block, 0, stream>>>(a);
    }
    if (a.n_max > 65536) { // more than the 48 KB that a kernel can use without asking
        cudaFuncSetAttribute(qr_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, qr_select_smem(a.n_max));
    }
    qr_select_kernel<<<dim3(a.n_tokens), dim3(32, QR_NWARPS), qr_select_smem(a.n_max), stream>>>(a);
}

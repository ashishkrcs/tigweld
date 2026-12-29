#pragma once

// The selection of the sparse attention for up to 8 tokens as one kernel: the same lists as the two kernels of qsa-rows.cuh, from fewer bytes per key.
// The keys have a copy with 4 bits per value. It finds the few keys that can be among the best ones, and only these get an exact score:
// 1. the 4-bit scores of a sample of the keys give a low cut for each token, a score that more than n_top keys reach
// 2. the 4-bit scores of the other keys: a key stays if its score and a bound of its error reach the cut of a token
// 3. the exact scores of these keys, a list per token of the ones that reach its cut
// 4. the best n_top of the list. When a cut was too high for that, all keys get an exact score as in qsa-rows.cuh
// There is a block of 512 threads per SM. All of them run at the same time and wait for each other with counters in the head of the copy.
// While block t makes the cut of token t, the others go on with their keys and keep the scores.
// The number of keys comes from the cells: a captured graph works at any length.
// When K and V are in host memory, one more block of threads has the work of ks_kernel (kv-slots.cuh). It reads the blocks of the keys that are sure to be
// in a list while the others still look for the rest. An SM returns its reads in order, so the slow ones of host memory need an SM without other work.

#include "common-launch.cuh"
#include "kv-slots.cuh"
#include "qsa-rows.cuh"

#include <algorithm>
#include <climits>

#ifndef QS_STAMP
#define QS_STAMP(i)
#endif
#ifndef QS_NOTE_BEGIN
#define QS_NOTE_BEGIN
#define QS_NOTE_END
#endif
#ifndef QS_WAIT // in the loops that wait for other warps
#define QS_WAIT
#endif

constexpr int   QS_CTRL   = 256;  // bytes for qs_ctrl at the start of the copy
constexpr int   QS_ASK    = 4096; // blocks to read before the lists are complete: the run and the block, 32 bits each
constexpr int   QS_HEAD   = QS_CTRL + 8*QS_ASK; // the first group of the copy
constexpr int   QS_VALUES = 512;  // bytes of the values of a tile, 8 keys: [8][4][4] words
constexpr int   QS_SCALES = 40;   // bytes of its scales [8][4] and of the errors [8], they follow the values of the group
constexpr int   QS_GROUP  = 16;   // tiles, one per warp of a block
constexpr int   QS_STRIDE = QS_GROUP*(QS_VALUES + QS_SCALES);

constexpr int   QS_SHARE  = 7;    // 1 of so many tiles is in the sample
constexpr int   QS_SAMPLE = 8;    // most tiles of a warp in the sample
constexpr int   QS_KEEP   = 14;   // tiles of a warp whose scores wait for the cuts
#ifndef QS_LATE
#define QS_LATE 2                 // more tiles for the warps of a block without a cut to make
#endif
constexpr int   QS_CAND   = 2048; // keys with a chance per block
constexpr int   QS_HITS   = 448;  // keys that reach the cut of a token per block
constexpr float QS_MARGIN = 6.0f; // of the error of a 4-bit score, in units of |q||e|/sqrt(128)
constexpr int   QS_SURE   = 116;  // keys per block that are sure to be in a list
constexpr int   QS_ASK_MIN = 8;   // so many of them go to the store at once, fewer at the end
#ifndef QS_PLACE
#define QS_PLACE 0.8f             // of n_top: the place in the list from which on a key counts as sure
#endif
constexpr int   QS_WORDS_4 = 5;   // words of a lane for K and V of a block in NVFP4 (144 words), and in Q8_0 (272 words)
constexpr int   QS_WORDS_8 = 9;
constexpr float QS_ZERO   = 12582912.0f; // 1.5*2^23: the bits of this number plus a small integer are the ones of the sum

constexpr uint32_t QS_SCALE0 = 118u << 23; // the scales have 3 bits of the exponent and 5 of the mantissa, from 2^-9 on
constexpr uint32_t QS_ERROR0 = 119u << 23; // the errors have 4 and 4 bits, from 2^-8 on

struct qs_set {
    uint32_t sampled;            // 0x10000 for each warp that has written its part of the sample, plus the tiles in it
    uint32_t scored;             // blocks that have written their exact scores of all keys
    uint32_t n_ask;              // blocks in the list for the store
    uint32_t done;               // tokens with a complete list
    uint32_t low   [QR_MAX_TOK]; // the cuts of each token, see qs_low and qs_high, never the bits 0 once they are known
    uint32_t n_best[QR_MAX_TOK]; // keys that reach it
    uint32_t listed[QR_MAX_TOK]; // blocks that have written theirs
};

struct qs_ctrl {
    uint32_t run;
    int32_t  n_valid; // the first keys that the copy has
    uint32_t unused[2];
    qs_set   set[2]; // the one of this run and the one of the next run, which is all 0
};
static_assert(sizeof(qs_ctrl) <= QS_CTRL);

struct qs_args {
    qr_args   r;        // cells has one more value: the number of the first keys that did not change since the last run of the kernel
    uint8_t * copy;     // QS_HEAD bytes, then the groups, all 0 at first
    int       min_keys; // sequences with fewer keys get exact scores for all keys
    int       n_warps;
    ks_args   store;    // tab = nullptr: without it

    __host__ __device__ uint64_t * ask() const { return (uint64_t *) (copy + QS_CTRL); }

    // the parts of the work memory
    __host__ __device__ float   * sample() const { return r.score; } // [n_tokens][n_warps][8]
    __host__ __device__ qr_cand * best()   const { return (qr_cand *) (sample() + (int64_t) r.n_tokens*n_warps*8); } // [n_tokens][QR_NCAND]
    __host__ __device__ bool      fits()   const { return (char *) (best() + (int64_t) r.n_tokens*QR_NCAND) <= (char *) (r.score + (int64_t) r.n_tokens*r.n_max); }
};

static inline size_t qs_copy_size(const int64_t n_max) {
    return QS_HEAD + (n_max + QS_GROUP*QR_KEYS - 1)/(QS_GROUP*QR_KEYS)*QS_STRIDE;
}

struct qs_mem {
    uint32_t qf    [QR_MAX_TOK][4][64]; // the queries as FP16
    uint32_t q8    [QR_MAX_TOK][4][32]; // with 8 bits
    int      c0    [QR_MAX_TOK][4][4];  // the start of the sum of each Q8_0 block, it takes the place of the middle of the 4-bit values
    float    unit  [QR_MAX_TOK][4];     // of these sums
    float    norm2 [QR_MAX_TOK][4];
    uint32_t low   [QR_MAX_TOK];
    int      n_hit [QR_MAX_TOK];
    int      n_list[QR_MAX_TOK];
    int      n_cand;
    int      n_sample;
    int      sh[8];
    int      n_sure;
    int      n_asked;
    int      sure  [QS_SURE]; // -1: not yet written
    int      cand  [QS_CAND];
    union {
        struct {
            uint32_t keep     [QR_NWARPS][QS_KEEP][32]; // the bounds of the 2 keys of a lane as FP16
            int      keep_tile[QR_NWARPS][QS_KEEP];
            int      hist     [QR_NBINS];
        };
        qr_cand hit[QR_MAX_TOK][QS_HITS];
    };
};

static inline size_t qs_smem(const int n_max) {
    const size_t select = sizeof(qr_select_mem) + qr_select_smem(n_max);
    return select > sizeof(qs_mem) ? select : sizeof(qs_mem);
}

static __device__ __forceinline__ uint32_t qs_ld(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ uint64_t qs_ld(const uint64_t * p) {
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void qs_st(uint64_t * p, const uint64_t v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

static __device__ __forceinline__ uint32_t qs_ld_acquire(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void qs_st(uint32_t * p, const uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void qs_add_release(uint32_t * p, const uint32_t v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// a word has two cuts: the low one for the lists and the bin of the high one for the keys that are sure to be in a list
static __device__ __forceinline__ float qs_low(const uint32_t v) {
    return __uint_as_float(v & 0xFFFE0000u);
}

static __device__ __forceinline__ float qs_high(const uint32_t v) {
    return __uint_as_float(((v & 0x1FFFFu) + QR_BIN0) << 17);
}

static __device__ __forceinline__ void qs_mma_s8u8(int (&d)[2], const uint32_t a, const uint32_t b, const int (&c)[2]) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(d[0]), "=r"(d[1]) : "r"(a), "r"(b), "r"(c[0]), "r"(c[1]));
}

// a scale from byte i of x
template <int i>
static __device__ __forceinline__ float qs_scale(const uint32_t x) {
    const uint32_t b = x & (0xFFu << 8*i);
    if constexpr (i < 3) {
        return __uint_as_float((b << (18 - 8*i)) + QS_SCALE0);
    } else {
        return __uint_as_float((b >> 6) + QS_SCALE0);
    }
}

static __device__ __forceinline__ float qs_error(const uint32_t x) {
    return __uint_as_float((x << 19) + QS_ERROR0);
}

// Q8_0 rows of the 8 keys -> tile. A lane has the values 4*(lane%4) to + 3 of each step of 16 of key lane/4
// a value is 16*(u - 8) + 7.5 with u from 0 to 15, the middle of the numbers with the same upper 4 bits
static __device__ __forceinline__ void qs_convert(const uint8_t * keys, uint8_t * values, uint8_t * scales) {
    const int part = threadIdx.x & 3;
    const int key  = threadIdx.x >> 2;

    float    err = 0.0f;
    uint32_t w[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t * block = keys + key*QR_ROW + b*34;
        const float     d     = __half2float(*(const half *) block);
        const int       code  = min(max(((int) (__float_as_uint(d) - QS_SCALE0) + (1 << 17)) >> 18, 0), 255);
        const float     d4    = __uint_as_float(((uint32_t) code << 18) + QS_SCALE0);
        w[b] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int   v = *(const int8_t *) (block + 2 + 16*(i/4) + 4*part + i%4);
            const int   u = (v >> 4) + 8;
            const float e = d*v - d4*(16.0f*u - 120.5f);
            w[b] |= (uint32_t) u << (8*(i%4) + 4*(i/4));
            err  += e*e;
        }
        if (part == b) {
            scales[4*key + b] = (uint8_t) code;
        }
    }
    *(uint4 *) (values + 16*threadIdx.x) = make_uint4(w[0], w[1], w[2], w[3]);
    err += __shfl_xor_sync(0xFFFFFFFFu, err, 1);
    err += __shfl_xor_sync(0xFFFFFFFFu, err, 2);
    if (part == 0) {
        // rounded up
        scales[32 + key] = (uint8_t) min(max(((int) (__float_as_uint(sqrtf(err)) - QS_ERROR0) + (1 << 19)) >> 19, 0), 255);
    }
    __syncwarp(); // the lanes read what others wrote
}

// a warp makes one head of 1 or 2 tokens
template <int nt>
static __device__ __forceinline__ void qs_make_queries(const qr_args & a, qs_mem & m) {
    const int lane = threadIdx.x;
    const int head = threadIdx.y & 3;
    const int tok0 = threadIdx.y >> 2;

    float4 v[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int tok = tok0 + 4*t;
        v[t] = *(const float4 *) (a.q + (tok < a.n_tokens ? tok : 0)*a.nbq2 + head*a.nbq1 + 16*lane);
    }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int    tok = tok0 + 4*t;
        const float4 x   = v[t];
        ((uint2 *) m.qf[tok][head])[lane] = make_uint2(qr_half2(x.x, x.y), qr_half2(x.z, x.w));

        float top = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
        float sum = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            top  = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        }
        const float scale = top > 0.0f ? top/127.0f : 1.0f;
        const float inv   = 1.0f/scale;
        const int   n0    = __float2int_rn(x.x*inv);
        const int   n1    = __float2int_rn(x.y*inv);
        const int   n2    = __float2int_rn(x.z*inv);
        const int   n3    = __float2int_rn(x.w*inv);
        m.q8[tok][head][lane] = (n0 & 0xFF) | (n1 & 0xFF) << 8 | (n2 & 0xFF) << 16 | (uint32_t) n3 << 24;

        int n = n0 + n1 + n2 + n3;
        n += __shfl_xor_sync(0xFFFFFFFFu, n, 1);
        n += __shfl_xor_sync(0xFFFFFFFFu, n, 2);
        n += __shfl_xor_sync(0xFFFFFFFFu, n, 4);
        if ((lane & 7) == 0) {
            m.c0[tok][head][lane >> 3] = 0x4B400000 - __float2int_rn(7.53125f*n);
        }
        if (lane == 0) {
            m.unit [tok][head] = 16.0f*scale*a.weight;
            m.norm2[tok][head] = sum;
        }
    }
}

// the part of the lane for qr_score_tile
template <int nt>
static __device__ __forceinline__ void qs_exact_queries(const qs_mem & m, uint32_t (&q)[nt][1][16][2]) {
    const int lc  = threadIdx.x & 3;
    const int odd = (threadIdx.x >> 2) & 1;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 * row = (const uint4 *) m.qf[(threadIdx.x >> 3) + 4*t][odd + 2*h];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint4 v = row[4*b + lc];
                q[t][0][4*b + 0][h] = v.x;
                q[t][0][4*b + 1][h] = v.y;
                q[t][0][4*b + 2][h] = v.z;
                q[t][0][4*b + 3][h] = v.w;
            }
        }
    }
}

// the 4-bit scores of a tile for the token of the lane and the keys 2*(lane%4) + i, and the errors of these keys
// ns: heads of a lane. 4: a row of the MMA is a token, 2: a row is a token with the heads 0 and 1 or 2 and 3
template <int ns>
static __device__ __forceinline__ void qs_tile(
        const uint8_t * values, const uint8_t * scales, const uint32_t (&q)[ns][8], const int (&c0)[ns][4], const float (&unit)[ns], float (&r)[2], float (&e)[2]) {
    const int      lc = threadIdx.x & 3;
    const uint4    v  = *(const uint4    *) (values + 16*threadIdx.x);
    const uint2    d  = *(const uint2    *) (scales +  8*lc);
    const uint32_t d2 = *(const uint16_t *) (scales + 32 + 2*lc);

    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    uint32_t b[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b[2*i + 0] = w[i] & 0x0F0F0F0Fu;
        b[2*i + 1] = (w[i] >> 4) & 0x0F0F0F0Fu;
    }
    const float s[2][4] = {
        { qs_scale<0>(d.x), qs_scale<1>(d.x), qs_scale<2>(d.x), qs_scale<3>(d.x) },
        { qs_scale<0>(d.y), qs_scale<1>(d.y), qs_scale<2>(d.y), qs_scale<3>(d.y) },
    };
    const float start[2] = { -QS_ZERO*(s[0][0] + s[0][1] + s[0][2] + s[0][3]), -QS_ZERO*(s[1][0] + s[1][1] + s[1][2] + s[1][3]) };

    r[0] = r[1] = 0.0f;
#pragma unroll
    for (int h = 0; h < ns; ++h) {
        float f[2] = { start[0], start[1] };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c[2] = { c0[h][i], c0[h][i] };
            int x[2];
            int y[2];
            qs_mma_s8u8(x, q[h][2*i + 0], b[2*i + 0], c);
            qs_mma_s8u8(y, q[h][2*i + 1], b[2*i + 1], x);
            f[0] = fmaf(s[0][i], __int_as_float(y[0]), f[0]);
            f[1] = fmaf(s[1][i], __int_as_float(y[1]), f[1]);
        }
        r[0] = fmaf(fmaxf(f[0], 0.0f), unit[h], r[0]);
        r[1] = fmaf(fmaxf(f[1], 0.0f), unit[h], r[1]);
    }
    if constexpr (ns == 2) {
        r[0] += __shfl_xor_sync(0xFFFFFFFFu, r[0], 16);
        r[1] += __shfl_xor_sync(0xFFFFFFFFu, r[1], 16);
    }
    e[0] = qs_error(d2 & 0xFFu);
    e[1] = qs_error(d2 >> 8);
}

// the cut of token blockIdx.x: the place that n_top keys have in the sample, and some more. All threads of the block call it
static __device__ __forceinline__ void qs_make_cut(const qs_args & a, qs_mem & m, qs_set * set, const int n_warps, const int n_keys) {
    const int tid = threadIdx.y*32 + threadIdx.x;
#pragma unroll
    for (int i = 0; i < QR_NBINS; i += QR_NTHREADS) {
        m.hist[i + tid] = 0;
    }
    if (tid == 0) {
        uint32_t v;
        do {
            v = qs_ld_acquire(&set->sampled);
            QS_WAIT;
        } while ((v >> 16) != (uint32_t) n_warps);
        m.n_sample = v & 0xFFFFu;
    }
    __syncthreads();
    const float4 * sample = (const float4 *) (a.sample() + (int64_t) blockIdx.x*n_warps*8);
    for (int i = tid; i < n_warps*2; i += QR_NTHREADS) {
        const float4 v = sample[i];
        const float  x[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(m.hist + min(max((int) (__float_as_uint(x[j]) >> 17) - QR_BIN0, 0), QR_NBINS - 1), 1);
        }
    }
    __syncthreads();
    if (threadIdx.y < 2) {
        const float place = (float) a.r.n_top*(m.n_sample*QR_KEYS)/n_keys;
        qr_find_bin(m.hist, threadIdx.y == 0 ? (int) (place + 5.0f*sqrtf(place)) + 2 : max((int) (QS_PLACE*place), 1), m.sh + 4*threadIdx.y);
    }
    __syncthreads();
    if (tid == 0) {
        qs_st(&set->low[blockIdx.x], (m.sh[0] > 0 ? (uint32_t) (m.sh[0] + QR_BIN0) << 17 : 0x80000000u) | (uint32_t) m.sh[4]);
    }
}

// a warp of the store block reads the blocks that the scan asks for, until the lists are complete. returns their number
// N_LANE: words per lane, enough for K and V of a block
template <int N_LANE>
static __device__ __forceinline__ int qs_read_blocks(const qs_args & a, ks_mem & m, const uint16_t * order, const qs_set * set, const uint32_t run, const int now) {
    const ks_args & l = a.store;

    const int lane = threadIdx.x;

    int32_t * slot_of  = l.tab + KS_HEAD;
    int32_t * block_of = slot_of + l.n_blocks;
    int32_t * last_use = block_of + l.n_cache;

    // each warp has two blocks on the way: the reads of a block start before the ones of the block before it are back
    const int  n_words = QR_MEMBERS*(l.words[0] + l.words[1]);
    const auto word_of = [&](const int b, const int s, const int j) {
        return ks_word(l, min(lane + 32*j, n_words - 1), QR_MEMBERS, (int64_t) b*QR_MEMBERS, (int64_t) s*QR_MEMBERS);
    };
    const auto take = [&]() {
        int k = 0;
        if (lane == 0) {
            k = atomicAdd(&m.n_taken, 1);
        }
        return __shfl_sync(0xFFFFFFFFu, k, 0);
    };
    // the oldest slot that no one has taken, but not the ones that a scan found: they have the age of the last step
    const auto slot_at = [&](int & s, uint32_t & used) {
        const int i = atomicAdd(&m.n_slots, 1);
        s    = i < l.n_cache ? order[i] : -1;
        used = i < l.n_cache ? qs_ld((const uint32_t *) last_use + s) : 0;
    };
    int      k    = take();
    int      s2   = 0;
    uint32_t used = 0;
    if (lane == 0) {
        slot_at(s2, used);
    }
    uint64_t next = 0;
    uint32_t done = 0;
    int      n    = 0;
    int      b1   = -1; // the block before, its slot, the block that it replaces and its words
    int      s1   = 0;
    int      old1 = -1;
    uint4    v1[N_LANE];
    const auto finish = [&]() {
        if (b1 < 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < N_LANE; ++j) {
            *word_of(b1, s1, j).dev = v1[j];
        }
        if (lane == 0) {
            if (old1 >= 0) {
                qs_st((uint32_t *) slot_of + old1, (uint32_t) -1);
            }
            block_of[s1] = b1;
            last_use[s1] = now - 1; // no list has it so far
            qs_st((uint32_t *) slot_of + b1, (uint32_t) s1);
        }
        b1 = -1;
        ++n;
    };
    for (;;) {
        // the next block, until the lists are complete
        int b = -1;
        if (lane == 0 && done != (uint32_t) l.n_tokens && (uint32_t) (next >> 32) == run + 1) {
            b = (int) (uint32_t) next;
        }
        b = __shfl_sync(0xFFFFFFFFu, b, 0);
        if (b < 0) {
            finish();
            QS_NOTE_BEGIN;
            if (lane == 0) {
                while ((uint32_t) (next >> 32) != run + 1 && done != (uint32_t) l.n_tokens) {
                    QS_WAIT;
                    next = qs_ld(a.ask() + k);
                    done = qs_ld(&set->done);
                }
                b = done != (uint32_t) l.n_tokens ? (int) (uint32_t) next : -1;
            }
            b = __shfl_sync(0xFFFFFFFFu, b, 0);
            QS_NOTE_END;
            if (b < 0) {
                break;
            }
        }
        if (lane == 0) {
            while (s2 >= 0 && used >= (uint32_t) now - 1) {
                slot_at(s2, used);
            }
        }
        const int s = __shfl_sync(0xFFFFFFFFu, s2, 0);
        if (s < 0) {
            finish();
            break;
        }
        k = take();

        int old = -1;
        if (lane == 0) {
            // no acquire here: the reads behind it would wait for all the reads that are on the way
            next = qs_ld(a.ask() + k);
            done = qs_ld(&set->done);
            old  = block_of[s];
            slot_at(s2, used);
        }
        uint4 v[N_LANE];
#pragma unroll
        for (int j = 0; j < N_LANE; ++j) {
            v[j] = *word_of(b, s, j).host;
        }
        finish();
        b1   = b;
        s1   = s;
        old1 = old;
#pragma unroll
        for (int j = 0; j < N_LANE; ++j) {
            v1[j] = v[j];
        }
    }
    return n;
}

// the block of threads with the store: the work of ks_kernel, and the blocks that the others ask for are read before the lists are complete
static __device__ __forceinline__ void qs_store(const qs_args & a, void * smem, const qs_set * set, const uint32_t run) {
    const ks_args & l = a.store;
    ks_mem   & m     = *(ks_mem *) smem;
    uint16_t * order = (uint16_t *) (&m + 1);

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*32 + lane;

    const int now   = l.tab[0] + 1;
    const int first = ks_ring_begin(l);

    ks_new_rows(l);
    if (tid == 0) {
        m.n_miss  = 0;
        m.n_list  = 0;
        m.n_ring  = 0;
        m.n_taken = 0;
        m.n_slots = 0;
        m.n_early = 0;
    }
    ks_sort_slots(l, m, order, now);
    QS_STAMP(1);

    const int n_words = QR_MEMBERS*(l.words[0] + l.words[1]);
    const int n = n_words <= 32*QS_WORDS_4 ? qs_read_blocks<QS_WORDS_4>(a, m, order, set, run, now) : qs_read_blocks<QS_WORDS_8>(a, m, order, set, run, now);
    if (lane == 0) {
        atomicAdd(&m.n_early, n);
        // a warp without a free slot is here before the lists are complete
        while (qs_ld_acquire(&set->done) != (uint32_t) l.n_tokens) {
            QS_WAIT;
        }
    }
    QS_STAMP(2);
    __syncthreads();
    QS_STAMP(3);
    ks_lists(l, m, order, true, min(m.n_slots, l.n_cache), now, first);
    QS_STAMP(4);
}

// nt: groups of 4 tokens
template <int nt>
static __global__ void __launch_bounds__(QR_NTHREADS, 1) qs_kernel(const qs_args a) {
    constexpr int ns = nt == 1 ? 2 : 4;

    const int  lane     = threadIdx.x;
    const int  warp     = threadIdx.y;
    const int  tid      = warp*32 + lane;
    const int  lc       = lane & 3;
    const int  lr       = lane >> 2;
    const int  odd      = lr & 1;
    const int  iwarp    = blockIdx.x*QR_NWARPS + warp;
    const bool store    = a.store.tab != nullptr;
    const int  n_blocks = gridDim.x - store; // without the one of the store
    const int  n_warps  = n_blocks*QR_NWARPS;
    const int  n_tokens = a.r.n_tokens;
    const int  n_keys   = (a.r.cells[n_tokens - 1] + 1)/QR_MEMBERS;
    const bool maker    = blockIdx.x < n_tokens;

    qs_ctrl *      ctrl = (qs_ctrl *) a.copy;
    const uint32_t run  = ctrl->run;
    qs_set *       set  = ctrl->set + (run & 1);
    const int      n_same = min(ctrl->n_valid, a.r.cells[n_tokens]); // the first keys of the copy that are right
    const bool     scan   = n_keys >= a.min_keys;

    extern __shared__ uint4 smem[];
    qs_mem & m = *(qs_mem *) smem;

    // for the next run, when all blocks have read the head
    const auto next_run = [&]() {
        memset(ctrl->set + ((run + 1) & 1), 0, sizeof(qs_set));
        ctrl->n_valid = scan ? n_keys : n_same;
        ctrl->run     = run + 1;
    };

    QS_STAMP(0);
    if (blockIdx.x == n_blocks) {
        qs_store(a, smem, set, run);
        if (tid == 0) {
            next_run();
        }
        return;
    }
    if (warp == 0 && lane < QR_MAX_TOK) {
        m.low  [lane] = 0;
        m.n_hit[lane] = 0;
    }
    if (tid == 0) {
        m.n_cand  = 0;
        m.n_sure  = 0;
        m.n_asked = 0;
    }
    if (tid < QS_SURE) {
        m.sure[tid] = -1;
    }
    qs_make_queries<nt>(a.r, m);
    __syncthreads();
    QS_STAMP(1);

    bool all_scores = !scan;
    if (!all_scores) {
        const int  tok  = nt == 1 ? lr & 3 : lr;
        const bool live = tok < n_tokens;
        const int  t0   = live ? tok : 0;

        uint32_t q   [ns][8];
        int      c0  [ns][4];
        float    unit[ns];
#pragma unroll
        for (int i = 0; i < ns; ++i) {
            const int h = ns == 2 ? 2*(lane >> 4) + i : i;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q[i][j] = m.q8[t0][h][4*j + lc];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0[i][j] = m.c0[t0][h][j];
            }
            unit[i] = m.unit[t0][h];
        }
        const float margin = QS_MARGIN*a.r.weight/sqrtf(128.0f)*sqrtf(m.norm2[t0][0] + m.norm2[t0][1] + m.norm2[t0][2] + m.norm2[t0][3]);

        // the tiles of a warp: iwarp + i*n_warps, then the last ones for the blocks without a cut to make
        const int n_tiles  = (n_keys + QR_KEYS - 1)/QR_KEYS;
        const int n_others = n_warps - QR_NWARPS*n_tokens;
        const int n_late   = n_others > 0 ? QS_LATE : 0;
        const int n_full   = max((n_tiles - n_others*n_late + n_warps - 1)/n_warps, 0);
        const int n_rounds = maker ? n_full : n_full + n_late;
        const auto tile_of = [&](const int i) {
            return i >= n_rounds ? n_tiles : i < n_full ? iwarp + i*n_warps : n_full*n_warps + (i - n_full)*n_others + iwarp - QR_NWARPS*n_tokens;
        };
        // each step-th one is in the sample, with another first one for each warp
        const int step  = max(min(n_full + n_late, QS_SHARE), (n_full + n_late + QS_SAMPLE - 1)/QS_SAMPLE);
        const int phase = (int) (((uint32_t) iwarp*2654435761u) >> 16)%step;

        uint8_t * groups = a.copy + QS_HEAD;

        float cut  = 0.0f;
        float high = 0.0f;

        // the store reads the blocks of up to 32 sure keys that it does not have. n_min: only if so many wait
        int32_t *      slot_of  = a.store.tab + KS_HEAD;
        int32_t *      last_use = slot_of + a.store.n_blocks + a.store.n_cache;
        const int      step_now = store ? a.store.tab[0] + 1 : 0;
        const uint32_t mark     = store ? ks_mark(step_now, false) : 0;
        const int      first    = store ? ks_ring_begin(a.store) : 0;
        const auto ask = [&](const int n_min) {
            int i0 = 0;
            int n  = 0;
            if (lane == 0) {
                i0 = *(volatile int *) &m.n_asked;
                n  = min(min(*(volatile int *) &m.n_sure, QS_SURE) - i0, 32);
                if (n < n_min || atomicCAS(&m.n_asked, i0, i0 + n) != i0) {
                    n = 0;
                }
            }
            n = __shfl_sync(0xFFFFFFFFu, n, 0);
            if (n <= 0) {
                return;
            }
            i0 = __shfl_sync(0xFFFFFFFFu, i0, 0);
            int key = INT_MAX/QR_MEMBERS;
            if (lane < n) {
                do {
                    key = *(volatile int *) &m.sure[i0 + lane];
                } while (key < 0);
            }
            const uint32_t slot = key*QR_MEMBERS < first ? atomicMin((uint32_t *) slot_of + key, mark) : mark;
            const bool     mine = slot > mark;
            if (slot < (uint32_t) a.store.n_cache) {
                last_use[slot] = step_now - 1; // it must stay
            }
            const uint32_t all  = __ballot_sync(0xFFFFFFFFu, mine);
            if (all != 0) {
                int at = 0;
                if (lane == 0) {
                    at = (int) atomicAdd(&set->n_ask, (uint32_t) __popc(all));
                }
                at = __shfl_sync(0xFFFFFFFFu, at, 0) + __popc(all & ((1u << lane) - 1u));
                if (mine) {
                    qs_st(a.ask() + at, (uint64_t) (run + 1) << 32 | (uint32_t) key);
                }
            }
        };

        // the keys of a tile that any lane takes go to a list
        const auto add = [&](const int tile, const bool take0, const bool take1, int * list, int * n_list, const int n_max) {
            uint32_t m0 = __ballot_sync(0xFFFFFFFFu, take0);
            uint32_t m1 = __ballot_sync(0xFFFFFFFFu, take1);
            if ((m0 | m1) == 0) {
                return false;
            }
            // a bit per key, for any token
            m0 |= m0 >> 16; m0 |= m0 >> 8; m0 |= m0 >> 4;
            m1 |= m1 >> 16; m1 |= m1 >> 8; m1 |= m1 >> 4;
            const uint32_t keys = (m0 & 15u) | (m1 & 15u) << 4;
            int slot = 0;
            if (lane == 0) {
                slot = atomicAdd(n_list, __popc(keys));
            }
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            if (lane < QR_KEYS && (keys >> lane & 1u)) {
                slot += __popc(keys & ((1u << lane) - 1u));
                if (slot < n_max) {
                    list[slot] = tile*QR_KEYS + 2*(lane & 3) + (lane >> 2);
                }
            }
            return true;
        };
        // the ones with a bound of the score that reaches a cut. r0, r1: the scores
        const auto push = [&](const int tile, const float b0, const float b1, const float r0, const float r1) {
            if (add(tile, live && b0 >= cut, live && b1 >= cut, m.cand, &m.n_cand, QS_CAND) && store &&
                add(tile, live && r0 >= high, live && r1 >= high, m.sure, &m.n_sure, QS_SURE)) {
                ask(QS_ASK_MIN);
            }
        };

        bool  sampling = true;  // the tiles of the sample come first
        bool  known    = false; // the cuts
        float slack    = 0.0f;  // from a score to its bound, about
        float top[2]   = { 0.0f, 0.0f };
        int   n_kept   = 0;
        int   skip     = phase;
        int   i        = phase;
        for (;;) {
            int tile = tile_of(i);
            if (sampling && tile >= n_tiles) {
                if (live && (ns == 4 || lane < 16)) {
                    *(float2 *) (a.sample() + ((int64_t) tok*n_warps + iwarp)*8 + 2*lc) = make_float2(top[0], top[1]);
                }
                __syncwarp();
                if (lane == 0) {
                    qs_add_release(&set->sampled, 0x10000u + n_kept);
                }
                QS_STAMP(2);
                if (maker) {
                    qs_make_cut(a, m, set, n_warps, n_keys);
                }
                // now the others
                sampling = false;
                if (step == 1) {
                    i = n_rounds;
                } else if (skip == 0) {
                    i    = 1;
                    skip = step;
                } else {
                    i = 0;
                }
                tile = tile_of(i);
            }
            if (!sampling && !known) {
                // the last warp looks for the cuts, the others find them in the shared memory
                do {
                    QS_WAIT;
                    if (warp == QR_NWARPS - 1 && lane < n_tokens) {
                        const uint32_t v = qs_ld(&set->low[lane]);
                        if (v != 0) {
                            *(volatile uint32_t *) &m.low[lane] = v;
                        }
                    }
                    const uint32_t v = *(volatile uint32_t *) &m.low[t0];
                    known = __all_sync(0xFFFFFFFFu, v != 0);
                    cut   = qs_low(v);
                    high  = qs_high(v);
                } while (!known && (tile >= n_tiles || n_kept == QS_KEEP));
                if (known) {
                    QS_STAMP(3);
                    for (int k = 0; k < n_kept; ++k) {
                        const uint32_t v = m.keep[warp][k][lane];
                        const float    b0 = qr_half_float(v & 0xFFFFu);
                        const float    b1 = qr_half_float(v >> 16);
                        push(m.keep_tile[warp][k], b0, b1, b0 - slack, b1 - slack);
                    }
                }
            }
            if (tile >= n_tiles) {
                break;
            }

            uint8_t * group  = groups + (int64_t) (tile/QS_GROUP)*QS_STRIDE;
            uint8_t * values = group + warp*QS_VALUES;
            uint8_t * scales = group + QS_GROUP*QS_VALUES + warp*QS_SCALES;
            if (tile >= n_same/QR_KEYS) {
                qs_convert(a.r.keys + (int64_t) tile*(QR_KEYS*QR_ROW), values, scales);
            }
            float r[2];
            float e[2];
            qs_tile<ns>(values, scales, q, c0, unit, r, e);
            const float b0 = fmaf(e[0], margin, r[0]);
            const float b1 = fmaf(e[1], margin, r[1]);
            if (known) {
                push(tile, b0, b1, r[0], r[1]);
            } else {
                slack = e[0]*margin;
                const half2 h = make_half2(__float2half_ru(b0), __float2half_ru(b1));
                m.keep[warp][n_kept][lane] = *(const uint32_t *) &h;
                if (lane == 0) {
                    m.keep_tile[warp][n_kept] = tile;
                }
                ++n_kept;
                if (sampling) {
                    top[0] = fmaxf(top[0], r[0]);
                    top[1] = fmaxf(top[1], r[1]);
                }
            }
            if (sampling) {
                i += step;
            } else if (++i == skip) {
                ++i;
                skip += step;
            }
        }
        while (store && __shfl_sync(0xFFFFFFFFu, min(*(volatile int *) &m.n_sure, QS_SURE) - *(volatile int *) &m.n_asked, 0) > 0) {
            ask(1);
        }
        QS_STAMP(4);
        __syncthreads();
        QS_STAMP(5);

        // the exact scores of the keys with a chance
        const int n_cand = m.n_cand;
        const int n      = min(n_cand, QS_CAND);
        {
            uint32_t qf[nt][1][16][2];
            int      n_visible[nt];
            float    low[nt];
            qs_exact_queries<nt>(m, qf);
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const int k = (lr >> 1) + 4*t;
                n_visible[t] = k < n_tokens ? (a.r.cells[k] + 1)/QR_MEMBERS : 0;
                low[t]       = qs_low(m.low[k]);
            }
            for (int j0 = warp*QR_KEYS; j0 < n; j0 += QR_NWARPS*QR_KEYS) {
                float score[nt];
                qr_score_tile<nt, 1>(a.r.keys + (int64_t) m.cand[min(j0 + lr, n - 1)]*QR_ROW + lc*8, qf, a.r.weight, score);
                const int j = j0 + 2*lc + odd;
                if (j < n) {
                    const int key = m.cand[j];
#pragma unroll
                    for (int t = 0; t < nt; ++t) {
                        if (key < n_visible[t] && score[t] >= low[t]) {
                            const int k    = (lr >> 1) + 4*t;
                            const int slot = atomicAdd(&m.n_hit[k], 1);
                            if (slot < QS_HITS) {
                                qr_cand c;
                                c.score = score[t];
                                c.key   = key;
                                m.hit[k][slot] = c;
                            }
                        }
                    }
                }
            }
        }
        QS_STAMP(6);
        __syncthreads();
        if (warp < n_tokens) {
            // a list that does not fit counts as too long
            const int n_hit = m.n_hit[warp];
            const int n_add = n_cand > QS_CAND || n_hit > QS_HITS ? QR_NCAND + 1 : n_hit;
            int base = 0;
            if (lane == 0) {
                base = (int) atomicAdd(&set->n_best[warp], (uint32_t) n_add);
            }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (n_add <= QR_NCAND) {
                for (int j = lane; j < n_add; j += 32) {
                    if (base + j < QR_NCAND) {
                        a.best()[warp*QR_NCAND + base + j] = m.hit[warp][j];
                    }
                }
            }
            __syncwarp();
            if (lane == 0) {
                qs_add_release(&set->listed[warp], 1);
            }
        }
        QS_STAMP(7);
        if (warp == QR_NWARPS - 1 && lane < n_tokens) {
            while (qs_ld_acquire(&set->listed[lane]) != (uint32_t) n_blocks) {
                QS_WAIT;
            }
            m.n_list[lane] = (int) qs_ld(&set->n_best[lane]);
        }
        __syncthreads();
        QS_STAMP(8);
#pragma unroll
        for (int t = 0; t < 4*nt; ++t) {
            all_scores = all_scores || (t < n_tokens && (m.n_list[t] < a.r.n_top || m.n_list[t] > QR_NCAND));
        }
    }

    if (all_scores) {
        uint32_t qf[nt][1][16][2];
        int      n_visible[nt];
        qs_exact_queries<nt>(m, qf);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const int k = (lr >> 1) + 4*t;
            n_visible[t] = k < n_tokens ? (a.r.cells[k] + 1)/QR_MEMBERS : 0;
        }
        for (int p0 = iwarp*QR_KEYS; p0 < n_keys; p0 += n_blocks*QR_NWARPS*QR_KEYS) {
            float score[nt];
            qr_score_tile<nt, 1>(a.r.keys + (int64_t) (p0 + lr)*QR_ROW + lc*8, qf, a.r.weight, score);
            const int key = p0 + 2*lc + odd;
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const int k = (lr >> 1) + 4*t;
                if (k < n_tokens) {
                    a.r.score[(int64_t) k*a.r.n_max + key] = key < n_visible[t] ? score[t] : -INFINITY;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            qs_add_release(&set->scored, 1);
            if (maker) {
                while (qs_ld_acquire(&set->scored) != (uint32_t) n_blocks) {
                    QS_WAIT;
                }
            }
        }
    }
    if (tid == 0 && blockIdx.x == 0 && !store) {
        next_run();
    }
    if (maker) {
        const int   n_list = all_scores ? 0 : m.n_list[blockIdx.x];
        const float low    = all_scores ? 0.0f : qs_low(m.low[blockIdx.x]);
        __syncthreads(); // the shared memory gets another use
        qr_select_mem & s = *(qr_select_mem *) smem;
        qr_select(a.r, s, (uint32_t *) (&s + 1), all_scores ? nullptr : a.best() + blockIdx.x*QR_NCAND, n_list, low);
        if (store) {
            __syncthreads();
            if (tid == 0) {
                qs_add_release(&set->done, 1);
            }
        }
    }
    QS_STAMP(9);
}

// one kernel for the lists and the store
static inline bool qs_store_fits(const ks_args & s, const int nsm) {
    return nsm > QR_MAX_TOK && (nsm - 1)*QS_SURE <= std::min(s.n_cache, QS_ASK) - QR_NWARPS && ks_smem(s.n_cache) <= 64*1024 &&
        QR_MEMBERS*(s.words[0] + s.words[1]) <= 32*QS_WORDS_8;
}

// nsm: 8 or more, see ggml_cuda_can_launch_together
static inline void qs_launch(qs_args a, const int nsm, cudaStream_t stream) {
    a.n_warps = nsm*QR_NWARPS;
    const size_t smem = std::max(qs_smem(a.r.n_max), a.store.tab != nullptr ? ks_smem(a.store.n_cache) : 0);
    auto * kernel = a.r.n_tokens <= 4 ? qs_kernel<1> : qs_kernel<2>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); // more than the 48 KB that a kernel can use without asking
    ggml_cuda_kernel_launch_together(kernel, ggml_cuda_kernel_launch_params(dim3(nsm), dim3(32, QR_NWARPS), smem, stream), a);
}

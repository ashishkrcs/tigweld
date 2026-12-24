#pragma once

// Scores of the pooled keys for the sparse attention, 4 heads of 128 values, with the m16n8k8 FP16 MMA (Turing).
// The keys are first written as FP16 in the order of the MMA lanes. A warp keeps the queries of its tokens in registers and
// goes through its keys, they come through the L1 cache. There is no shared memory and no barrier.

#include <cstdint>

constexpr int PP_QSA_KEYS = 8;                 // keys per MMA tile
constexpr int PP_QSA_KB   = PP_QSA_KEYS*128*2; // bytes per group of keys: [4][32] words of 4 steps

static __device__ __forceinline__ void pp_mma_f16(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

static __device__ __forceinline__ uint32_t pp_half2(const float x, const float y) {
    const half2 h = make_half2(__float2half(x), __float2half(y));
    return *(const uint32_t *) &h;
}

// without lists of the keys: ggml_internal_qsa_rows, key p has the cells 4*p to 4*p + 3, and the cells of the tokens (ascending) say which keys are visible
constexpr int PP_QSA_MEMBERS = 4;

static __device__ __forceinline__ int pp_qsa_visible(const int32_t * cells, const int tok) {
    return (cells[tok] + 1)/PP_QSA_MEMBERS;
}

// keys -> FP16 tiles, one warp per group of 8 keys. Lane: key lane/4 of the group, values 2*(lane%4) and the next one of each step of 8
// with cells: Q8_0 rows, key p is in the row cells[p], else F32 rows in the order of the keys
// with last: Q8_0 rows in the order of the keys, *last is the cell of the last token
static __global__ void pp_qsa_keys_kernel(
        const char * __restrict__ k, const int32_t * __restrict__ cells, uint8_t * __restrict__ kf, const int64_t nbk, const int n_max, const int32_t * __restrict__ last) {
    const int lane = threadIdx.x;
    const int lc   = lane & 3;
    const int g    = blockIdx.x*blockDim.y + threadIdx.y;
    const int key  = g*PP_QSA_KEYS + (lane >> 2);
    const int n_pool = last ? pp_qsa_visible(last, 0) : n_max;
    if (g*PP_QSA_KEYS >= n_pool) {
        return;
    }
    const bool   live = key < n_pool;
    const bool   q8   = cells || last;
    const char * row  = live ? k + (int64_t) (cells ? cells[key] : key)*nbk : nullptr;
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
        const char * block = row + s4*34;
        const float  d     = live && q8 ? __half2float(*(const half *) block) : 0.0f;
        uint32_t w[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float2 v = make_float2(0.0f, 0.0f);
            if (live && q8) {
                const uint32_t b = *(const uint16_t *) (block + 2 + s*8 + lc*2);
                v = make_float2(d*float(int8_t(b)), d*float(int8_t(b >> 8)));
            } else if (live) {
                v = ((const float2 *) row)[(s4*4 + s)*4 + lc];
            }
            w[s] = pp_half2(v.x, v.y);
        }
        *(uint4 *) (kf + (int64_t) g*PP_QSA_KB + s4*512 + lane*16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

enum pp_qsa_vis {
    PP_QSA_MASK,  // one FP16 value per key and token
    PP_QSA_RANGE, // {first visible key, number of visible keys} per token
    PP_QSA_CELLS, // the cell of each token, see pp_qsa_visible
};

// nt: groups of 4 tokens per warp
template <int nt, pp_qsa_vis vis>
static __global__ void __launch_bounds__(32, 16) pp_qsa_score_kernel(
        const char * __restrict__ q, const uint8_t * __restrict__ kf, const char * __restrict__ m, char * __restrict__ dst,
        const float weight, const int n_pool, const int n_tokens, const int n_chunk,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbm, const int64_t nbd) {
    const int lane = threadIdx.x;
    const int lr   = lane >> 2;
    const int lc   = lane & 3;
    const int tok0 = blockIdx.x*nt*4 + (lr >> 1); // the lane has the heads lr%2 and lr%2 + 2 of this token in each group
    const int odd  = lr & 1;

    // the weight goes into the queries, it is not negative
    uint32_t a[nt][16][2];
    int lo[nt];
    int hi[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const int tok = tok0 + t*4;
        const bool live = tok < n_tokens;
        const char * qt = q + (int64_t) tok*nbq2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 * row = (const float2 *) (qt + (odd + 2*h)*nbq1);
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const float2 v = live ? row[s*4 + lc] : make_float2(0.0f, 0.0f);
                a[t][s][h] = pp_half2(v.x*weight, v.y*weight);
            }
        }
        lo[t] = 0;
        hi[t] = 0;
        if (vis == PP_QSA_RANGE && live) {
            const int2 r = *(const int2 *) (m + (int64_t) tok*nbm);
            lo[t] = r.x;
            hi[t] = r.x + r.y;
        }
        if (vis == PP_QSA_CELLS && live) {
            hi[t] = pp_qsa_visible((const int32_t *) m, tok);
        }
    }

    const int n_keys = vis == PP_QSA_CELLS ? pp_qsa_visible((const int32_t *) m, n_tokens - 1) : n_pool;
    const int g0 = blockIdx.y*n_chunk;
    const int g1 = min(g0 + n_chunk, (n_keys + PP_QSA_KEYS - 1)/PP_QSA_KEYS);

    for (int g = g0; g < g1; ++g) {
        const uint8_t * kg = kf + (int64_t) g*PP_QSA_KB + lane*16;
        uint32_t b[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            const uint4 w = *(const uint4 *) (kg + s4*512);
            b[s4*4 + 0] = w.x;
            b[s4*4 + 1] = w.y;
            b[s4*4 + 2] = w.z;
            b[s4*4 + 3] = w.w;
        }

        float c[nt][4];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 16; ++s) {
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                pp_mma_f16(c[t], a[t][s][0], a[t][s][1], b[s]);
            }
        }

        const int key = g*PP_QSA_KEYS + lc*2 + odd;
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            // two heads of this lane, the lane with the other two heads has the same keys
            const float v0 = fmaxf(c[t][0], 0.0f) + fmaxf(c[t][2], 0.0f);
            const float v1 = fmaxf(c[t][1], 0.0f) + fmaxf(c[t][3], 0.0f);
            const float other = __shfl_xor_sync(0xFFFFFFFFu, odd ? v0 : v1, 4);
            float score = (odd ? v1 : v0) + other;

            const int tok = tok0 + t*4;
            if (tok < n_tokens && key < n_pool) {
                if (vis != PP_QSA_MASK) {
                    score = key >= lo[t] && key < hi[t] ? score : -INFINITY;
                } else {
                    score += __half2float(((const half *) (m + (int64_t) tok*nbm))[key]);
                }
                ((float *) (dst + (int64_t) tok*nbd))[key] = score;
            }
        }
    }
}

static inline size_t pp_qsa_keys_size(const int64_t n_pool) {
    return (size_t) (n_pool + PP_QSA_KEYS - 1)/PP_QSA_KEYS*PP_QSA_KB;
}

// q: F32 [128, 4, n_tokens], k and cells: see pp_qsa_keys_kernel, dst: F32 [n_pool, n_tokens], kf: pp_qsa_keys_size bytes
static inline void pp_qsa_score_launch(
        const char * q, const char * k, const int32_t * cells, const char * m, const bool range, char * dst, uint8_t * kf, const float weight, const int n_pool, const int n_tokens,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbk, const int64_t nbm, const int64_t nbd, cudaStream_t stream, const int n_chunk = 128) {
    const int n_groups = (n_pool + PP_QSA_KEYS - 1)/PP_QSA_KEYS;
    pp_qsa_keys_kernel<<<dim3((n_groups + 3)/4), dim3(32, 4), 0, stream>>>(k, cells, kf, nbk, n_pool, nullptr);

    constexpr int nt = 2;
    const dim3 grid((n_tokens + nt*4 - 1)/(nt*4), (n_groups + n_chunk - 1)/n_chunk);
    if (range) {
        pp_qsa_score_kernel<nt, PP_QSA_RANGE><<<grid, dim3(32), 0, stream>>>(q, kf, m, dst, weight, n_pool, n_tokens, n_chunk, nbq1, nbq2, nbm, nbd);
    } else {
        pp_qsa_score_kernel<nt, PP_QSA_MASK ><<<grid, dim3(32), 0, stream>>>(q, kf, m, dst, weight, n_pool, n_tokens, n_chunk, nbq1, nbq2, nbm, nbd);
    }
}

// Selection for groups of 8 tokens: the n_top best keys of each token, then the members of the keys that at least one token takes, in key order.
// One block per group. The scores are >= 0 or -inf, equal scores: the lowest key wins. Two passes over the scores of a token:
// a histogram finds the bin of the last taken score, then the scores of this bin are ranked.
// With cells there are no lists of the members and of the extra cells: a token reads the cells of the open block up to its own, last cell first.

constexpr int PP_QSA_GROUP  = 8;
constexpr int PP_QSA_NWARPS = 16;
constexpr int PP_QSA_BINS   = 4096;
constexpr int PP_QSA_BIN0   = 107 << 7; // 2^-20, the bins have 7 bits of the mantissa
constexpr int PP_QSA_CAND   = 1024;     // scores of the last bin that fit in shared memory

// bin 0 is for the score 0
static __device__ __forceinline__ int pp_qsa_bin(const float s) {
    const int b = (int) (__float_as_uint(s) >> 16) - PP_QSA_BIN0;
    return s > 0.0f ? min(max(b, 1), PP_QSA_BINS - 1) : 0;
}

// sums over the threads before this one in the block and over the block
static __device__ __forceinline__ void pp_count_before(const int count, int * warp_count, int & before, int & total) {
    const int lane = threadIdx.x;
    int sum = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int prev = __shfl_up_sync(0xFFFFFFFFu, sum, o);
        sum += lane >= o ? prev : 0;
    }
    if (lane == 31) {
        warp_count[threadIdx.y] = sum;
    }
    __syncthreads();
    before = sum - count;
    total  = 0;
#pragma unroll
    for (int w = 0; w < PP_QSA_NWARPS; ++w) {
        const int c = warp_count[w];
        before += w < threadIdx.y ? c : 0;
        total  += c;
    }
    __syncthreads();
}

// in the warp: the last lane from which on the counts sum up to at least need. need becomes the rest for this lane, found its count
static __device__ __forceinline__ int pp_find_lane(const int count, int & need, int & found) {
    const int self = threadIdx.x;
    int sum = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int next = __shfl_down_sync(0xFFFFFFFFu, sum, o);
        sum += self + o < 32 ? next : 0;
    }
    const int lane = 31 - __clz(__ballot_sync(0xFFFFFFFFu, sum >= need));
    need  = __shfl_sync(0xFFFFFFFFu, need - (sum - count), lane);
    found = __shfl_sync(0xFFFFFFFFu, count, lane);
    return lane;
}

static __global__ void __launch_bounds__(PP_QSA_NWARPS*32, 2) pp_qsa_select_kernel(
        const char * __restrict__ score_all, const int4 * __restrict__ members, const char * __restrict__ extra_all,
        char * __restrict__ rows_all, char * __restrict__ mask_all, uint32_t * __restrict__ marks_all,
        const int n_pool, const int n_tokens, const int n_top, const int n_extra, const int n_res, const int n_kv,
        const int64_t nbs, const int64_t nbe, const int64_t nbr, const int64_t nbm, const int32_t * __restrict__ cells) {
    constexpr int nthreads = PP_QSA_NWARPS*32;

    const int tid     = threadIdx.y*32 + threadIdx.x;
    const int n_words = cells ? (pp_qsa_visible(cells, min(blockIdx.x*PP_QSA_GROUP + PP_QSA_GROUP, n_tokens) - 1) + 3)/4 : n_pool/4;

    uint32_t * marks = marks_all + (int64_t) blockIdx.x*(n_pool/4); // a byte per key, a bit per token
    int32_t  * rows  = (int32_t *) (rows_all + (int64_t) blockIdx.x*nbr);
    char     * mask  = mask_all + (int64_t) blockIdx.x*PP_QSA_GROUP*nbm;

    __shared__ int   hist[PP_QSA_BINS];
    __shared__ float cand_s[PP_QSA_CAND];
    __shared__ int   cand_p[PP_QSA_CAND];
    __shared__ int   warp_count[PP_QSA_NWARPS];
    __shared__ int   sh[4];

    for (int w = tid; w < n_words; w += nthreads) {
        marks[w] = 0;
    }

    for (int t = 0; t < PP_QSA_GROUP; ++t) {
        const int tok = blockIdx.x*PP_QSA_GROUP + t;
        if (tok >= n_tokens) {
            break;
        }
        const float4 * score = (const float4 *) (score_all + (int64_t) tok*nbs);

#pragma unroll
        for (int i = 0; i < PP_QSA_BINS; i += nthreads) {
            hist[i + tid] = 0;
        }
        if (tid == 0) {
            sh[3] = 0;
        }
        __syncthreads();
        for (int w = tid; w < n_words; w += nthreads) {
            const float4 v = score[w];
            const float s[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (s[i] >= 0.0f) {
                    atomicAdd(hist + pp_qsa_bin(s[i]), 1);
                }
            }
        }
        __syncthreads();
        if (threadIdx.y == 0) {
            int c0 = 0;
            for (int i = 0; i < PP_QSA_BINS/32; ++i) {
                c0 += hist[threadIdx.x*(PP_QSA_BINS/32) + i];
            }
            int live = c0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                live += __shfl_xor_sync(0xFFFFFFFFu, live, o);
            }
            int bin  = 0;
            int need = n_top;
            int n    = n_top; // all live keys are taken
            if (live > n_top) {
                const int b0 = pp_find_lane(c0, need, n)*(PP_QSA_BINS/32);
                int c1 = 0;
#pragma unroll
                for (int i = 0; i < PP_QSA_BINS/1024; ++i) {
                    c1 += hist[b0 + threadIdx.x*(PP_QSA_BINS/1024) + i];
                }
                const int b1 = b0 + pp_find_lane(c1, need, n)*(PP_QSA_BINS/1024);
                bin = b1 + pp_find_lane(threadIdx.x < PP_QSA_BINS/1024 ? hist[b1 + threadIdx.x % (PP_QSA_BINS/1024)] : 0, need, n);
            }
            if (threadIdx.x == 0) {
                sh[0] = bin;
                sh[1] = need;
                sh[2] = n;
            }
        }
        __syncthreads();
        const int  bin  = sh[0];
        int        need = sh[1];
        const int  n    = sh[2];
        const bool all  = need == n;
        __syncthreads();

        if (all || (bin > 0 && n <= PP_QSA_CAND)) {
            for (int w = tid; w < n_words; w += nthreads) {
                const float4 v = score[w];
                const float s[4] = { v.x, v.y, v.z, v.w };
                uint32_t take = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int b = s[i] >= 0.0f ? pp_qsa_bin(s[i]) : -1;
                    if (b > bin || (b == bin && all)) {
                        take |= 1u << (8*i);
                    } else if (b == bin) {
                        const int c = atomicAdd(sh + 3, 1);
                        cand_s[c] = s[i];
                        cand_p[c] = w*4 + i;
                    }
                }
                if (take) {
                    atomicOr(marks + w, take << t);
                }
            }
            __syncthreads();
            for (int c = tid; c < n && !all; c += nthreads) {
                const float s = cand_s[c];
                const int   p = cand_p[c];
                int rank = 0;
                for (int j = 0; j < n; ++j) {
                    rank += cand_s[j] > s || (cand_s[j] == s && cand_p[j] < p);
                }
                if (rank < need) {
                    atomicOr(marks + p/4, 1u << (8*(p % 4) + t));
                }
            }
            __syncthreads();
            continue;
        }

        // too many scores in the bin: search the last taken score by its bits, then take the equal ones in key order
        const auto count_from = [&](const uint32_t bits) {
            int c = 0;
            for (int w = tid; w < n_words; w += nthreads) {
                const float4 v = score[w];
                const float s[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c += s[i] > 0.0f && __float_as_uint(s[i]) >= bits;
                }
            }
            int before, total;
            pp_count_before(c, warp_count, before, total);
            return total;
        };
        uint32_t lo = 0;
        if (bin > 0) {
            lo = bin == 1 ? 1u : (uint32_t) (bin + PP_QSA_BIN0) << 16;
            uint32_t hi = bin == PP_QSA_BINS - 1 ? 0x7F7FFFFFu : ((uint32_t) (bin + 1 + PP_QSA_BIN0) << 16) - 1;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo + 1)/2;
                if (count_from(mid) >= n_top) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
        }
        const float last = __uint_as_float(lo);
        need = n_top - count_from(lo + 1);

        int n_tie = 0;
        for (int w0 = 0; w0 < n_words; w0 += nthreads) {
            const int w = w0 + tid;
            const float4 v = w < n_words ? score[w] : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
            const float s[4] = { v.x, v.y, v.z, v.w };
            uint32_t take = 0;
            int      c    = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                take |= s[i] > last ? 1u << (8*i) : 0;
                c    += s[i] == last;
            }
            int before, total;
            pp_count_before(c, warp_count, before, total);
            before += n_tie;
            n_tie  += total;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (s[i] == last) {
                    take |= before < need ? 1u << (8*i) : 0;
                    before++;
                }
            }
            if (take) {
                atomicOr(marks + w, take << t);
            }
        }
        __syncthreads();
    }

    // F16: 0 for a live cell of a token that takes it, else -inf
    const auto mask2 = [](const bool x, const bool y) {
        return (x ? 0u : 0x0000FC00u) | (y ? 0u : 0xFC000000u);
    };

    int n_listed = 0;
    for (int w0 = 0; w0 < n_words; w0 += nthreads) {
        const int      w    = w0 + tid;
        const uint32_t bits = w < n_words ? marks[w] : 0;
        const int      c    = ((bits & 0xFFu) != 0) + ((bits & 0xFF00u) != 0) + ((bits & 0xFF0000u) != 0) + ((bits & 0xFF000000u) != 0);
        int slot, total;
        pp_count_before(c, warp_count, slot, total);
        slot     += n_listed;
        n_listed += total;

#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const uint32_t taken = (bits >> (8*i)) & 0xFFu;
            if (taken == 0) {
                continue;
            }
            int4 m;
            if (cells) {
                const int c0 = (w*4 + i)*PP_QSA_MEMBERS;
                m = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
            } else {
                m = members[w*4 + i];
                m.x = (uint32_t) m.x < (uint32_t) n_kv ? m.x : -1;
                m.y = (uint32_t) m.y < (uint32_t) n_kv ? m.y : -1;
                m.z = (uint32_t) m.z < (uint32_t) n_kv ? m.z : -1;
                m.w = (uint32_t) m.w < (uint32_t) n_kv ? m.w : -1;
            }
            ((int4 *) rows)[slot] = m;
#pragma unroll
            for (int t = 0; t < PP_QSA_GROUP; ++t) {
                const bool on = (taken >> t) & 1u;
                ((uint2 *) (mask + t*nbm))[slot] = make_uint2(mask2(on && m.x >= 0, on && m.y >= 0), mask2(on && m.z >= 0, on && m.w >= 0));
            }
            ++slot;
        }
    }

    // the extra cells of each token, then the padding
    const int e_extra = n_listed*4;
    for (int e = e_extra + tid; e < n_res; e += nthreads) {
        const int k   = e - e_extra;
        const int own = k/n_extra;
        const int tok = blockIdx.x*PP_QSA_GROUP + own;
        int32_t c = -1;
        if (own < PP_QSA_GROUP && tok < n_tokens) {
            if (cells) {
                const int cell = cells[tok];
                c = k % n_extra < (cell + 1) % PP_QSA_MEMBERS ? cell - k % n_extra : -1;
            } else {
                c = ((const int32_t *) (extra_all + (int64_t) tok*nbe))[k % n_extra];
            }
        }
        c = c >= 0 && c < n_kv ? c : -1;
        rows[e] = c;
#pragma unroll
        for (int t = 0; t < PP_QSA_GROUP; ++t) {
            ((uint16_t *) (mask + t*nbm))[e] = c >= 0 && t == own ? 0 : 0xFC00;
        }
    }
}

static inline size_t pp_qsa_marks_size(const int64_t n_pool, const int64_t n_tokens) {
    return (size_t) (n_tokens + PP_QSA_GROUP - 1)/PP_QSA_GROUP*n_pool;
}

// score: F32 [n_pool, n_tokens], members: I32 [4, n_pool], extra: I32 [n_extra, n_tokens], rows: I32 [n_res, n_groups], mask: F16 [n_res, n_groups*8]
// n_pool is a multiple of 4, the rows of score, rows and mask are aligned to 16 bytes, marks: pp_qsa_marks_size bytes
static inline void pp_qsa_select_launch(
        const char * score, const int4 * members, const char * extra, char * rows, char * mask, uint32_t * marks,
        const int n_pool, const int n_tokens, const int n_top, const int n_extra, const int n_res, const int n_kv,
        const int64_t nbs, const int64_t nbe, const int64_t nbr, const int64_t nbm, cudaStream_t stream) {
    pp_qsa_select_kernel<<<dim3((n_tokens + PP_QSA_GROUP - 1)/PP_QSA_GROUP), dim3(32, PP_QSA_NWARPS), 0, stream>>>(
        score, members, extra, rows, mask, marks, n_pool, n_tokens, n_top, n_extra, n_res, n_kv, nbs, nbe, nbr, nbm, nullptr);
}

// bytes per key of the work memory of pp_qsa_rows_launch for slices of n_slice tokens (a multiple of 8): FP16 keys, scores and marks
static inline size_t pp_qsa_rows_work(const int n_slice) {
    return PP_QSA_KB/PP_QSA_KEYS + n_slice*sizeof(float) + n_slice/PP_QSA_GROUP;
}

// score and select for Q8_0 keys in the order of the blocks, with the cell of each token (ascending)
// q: F32 [128, 4, n_tokens], n_max: number of keys, a multiple of 8. rows: I32 [n_res, n_groups], mask: F16 [n_res, n_groups*8], work: n_max*pp_qsa_rows_work(n_slice) bytes
static inline void pp_qsa_rows_launch(
        const char * q, const char * k, const int32_t * cells, char * rows, char * mask, uint8_t * work, const float weight, const int n_max, const int n_tokens, const int n_slice,
        const int n_top, const int n_res, const int64_t nbq1, const int64_t nbq2, const int64_t nbk, const int64_t nbr, const int64_t nbm, cudaStream_t stream) {
    constexpr int nt      = 2;
    constexpr int n_chunk = 128;
    const int     n_groups = n_max/PP_QSA_KEYS;

    uint8_t  * kf    = work;
    char     * score = (char     *) (kf    + pp_qsa_keys_size(n_max));
    uint32_t * marks = (uint32_t *) (score + (size_t) n_max*n_slice*sizeof(float));

    pp_qsa_keys_kernel<<<dim3((n_groups + 3)/4), dim3(32, 4), 0, stream>>>(k, nullptr, kf, nbk, n_max, cells + n_tokens - 1);

    for (int t0 = 0; t0 < n_tokens; t0 += n_slice) {
        const int  T = n_tokens - t0 < n_slice ? n_tokens - t0 : n_slice;
        const int  G = (T + PP_QSA_GROUP - 1)/PP_QSA_GROUP;
        const dim3 grid((T + nt*4 - 1)/(nt*4), (n_groups + n_chunk - 1)/n_chunk);
        const int64_t nbs = n_max*sizeof(float);
        pp_qsa_score_kernel<nt, PP_QSA_CELLS><<<grid, dim3(32), 0, stream>>>(
            q + t0*nbq2, kf, (const char *) (cells + t0), score, weight, n_max, T, n_chunk, nbq1, nbq2, sizeof(int32_t), nbs);
        pp_qsa_select_kernel<<<dim3(G), dim3(32, PP_QSA_NWARPS), 0, stream>>>(
            score, nullptr, nullptr, rows + t0/PP_QSA_GROUP*nbr, mask + t0*nbm, marks, n_max, T, n_top, PP_QSA_MEMBERS - 1, n_res, n_max*PP_QSA_MEMBERS, nbs, 0, nbr, nbm, cells + t0);
    }
}

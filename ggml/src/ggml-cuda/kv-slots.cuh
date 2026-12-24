#pragma once

// Lists of cells -> lists of rows in the K/V store of the sparse attention, see ggml_compute_forward_internal_kv_slots and llama_kv_slots.
// One block of threads writes the rows of the new tokens to host memory, finds the blocks of the lists in the store and reads the missing ones from
// host memory itself: the time without a missing block is that of one short kernel, and a captured graph works with any number of them.

#include "qsa-rows.cuh"

constexpr int KS_NWARPS   = 16;
constexpr int KS_NTHREADS = KS_NWARPS*32;
constexpr int KS_MAX_TOP  = KS_NTHREADS;            // blocks per list
constexpr int KS_MAX_TOK  = 8;
constexpr int KS_MAX_MISS = KS_MAX_TOP*KS_MAX_TOK;
constexpr int KS_HEAD     = 16;                     // values before slot_of
constexpr int KS_WORD     = 16;                     // bytes per copy
constexpr int KS_ON_WAY   = 4;                      // words of a thread that are on the way from host memory

struct ks_args {
    const int32_t * rows;     // I32 [n_res, n_tokens]: n_top blocks of QR_MEMBERS cells, then single cells of the ring, -1: none
    const int32_t * cells;    // the cell of each token
    int32_t       * tab;      // the step, 3 counters, the first cell of the ring, from KS_HEAD on slot_of [n_blocks], block_of [n_cache], last_use [n_cache]
    int32_t       * dst;      // I32 [n_res, n_tokens]
    char          * dev [2];  // K and V on the device: the slots, then the ring
    char          * host[2];  // K and V in host memory, cell c in row c
    int             words[2]; // KS_WORDs per row
    int             n_tokens;
    int             n_res;
    int             n_top;
    int             n_blocks;
    int             n_cache;
    int             n_ring;
};

// word i of the rows from row_h on in host memory and from row_d on on the device: n_rows rows of K, then n_rows of V
struct ks_word {
    uint4 * host;
    uint4 * dev;

    __device__ __forceinline__ ks_word() {}
    __device__ __forceinline__ ks_word(const ks_args & a, const int i, const int n_rows, const int64_t row_h, const int64_t row_d) {
        const int n_k = n_rows*a.words[0];
        const bool k  = i < n_k;
        host = (uint4 *) (k ? a.host[0] : a.host[1]) + row_h*(k ? a.words[0] : a.words[1]) + (k ? i : i - n_k);
        dev  = (uint4 *) (k ? a.dev [0] : a.dev [1]) + row_d*(k ? a.words[0] : a.words[1]) + (k ? i : i - n_k);
    }
};

static __global__ void __launch_bounds__(KS_NTHREADS, 1) ks_kernel(const ks_args a) {
    const int tid = threadIdx.y*32 + threadIdx.x;

    int32_t * slot_of  = a.tab + KS_HEAD;
    int32_t * block_of = slot_of + a.n_blocks;
    int32_t * last_use = block_of + a.n_cache;

    __shared__ int hist[QR_NBINS];
    __shared__ int miss  [KS_MAX_MISS];
    __shared__ int victim[KS_MAX_MISS];
    __shared__ int sh[8]; // 0 - 2: the result of qr_find_bin, 3: missing blocks, 4: victims, 5: victims with the age of the last one, 6: blocks in the lists, 7: of them in the ring

    const int ring0 = a.n_cache*QR_MEMBERS;
    const int n_row = a.words[0] + a.words[1];

    // it never goes back: the rows of cells that a cut removed were written over older cells
    const int now   = a.tab[0] + 1;
    const int first = max(a.tab[4], (a.cells[a.n_tokens - 1] + 1 - a.n_ring + QR_MEMBERS - 1) & ~(QR_MEMBERS - 1));

    // the new rows
    for (int i = tid; i < a.n_tokens*n_row; i += KS_NTHREADS) {
        const int     c = a.cells[i/n_row];
        const ks_word w(a, i % n_row, 1, c, ring0 + c % a.n_ring);
        *w.host = *w.dev;
    }

    if (tid < 8) {
        sh[tid] = 0;
    }
    __syncthreads();

    // the first cell of each block of the lists and its slot
    int c[KS_MAX_TOK];
    int s[KS_MAX_TOK];
#pragma unroll
    for (int t = 0; t < KS_MAX_TOK; ++t) {
        c[t] = a.rows[(t < a.n_tokens ? t : 0)*a.n_res + min(tid, a.n_top - 1)*QR_MEMBERS];
    }
#pragma unroll
    for (int t = 0; t < KS_MAX_TOK; ++t) {
        c[t] = t < a.n_tokens && tid < a.n_top ? c[t] : -1;
        s[t] = slot_of[c[t] >= 0 && c[t] < first ? c[t]/QR_MEMBERS : 0];
    }
    int n_list = 0;
    int n_in_ring = 0;
#pragma unroll
    for (int t = 0; t < KS_MAX_TOK; ++t) {
        n_list += __popc(__ballot_sync(0xFFFFFFFFu, c[t] >= 0));
        n_in_ring += __popc(__ballot_sync(0xFFFFFFFFu, c[t] >= first));
        if (c[t] < 0 || c[t] >= first) {
            continue;
        }
        const int b = c[t]/QR_MEMBERS;
        if (s[t] >= 0) {
            last_use[s[t]] = now;
        } else if (s[t] == -1 && atomicCAS(slot_of + b, -1, -2) == -1) {
            miss[atomicAdd(sh + 3, 1)] = b;
        }
    }
    if (threadIdx.x == 0) {
        atomicAdd(sh + 6, n_list);
        atomicAdd(sh + 7, n_in_ring);
    }
#pragma unroll
    for (int i = 0; i < QR_NBINS; i += KS_NTHREADS) {
        hist[i + tid] = 0;
    }
    __syncthreads();

    const int n_miss = sh[3];
    if (n_miss > 0) {
        // the slots that were not used for the longest time, the ones of this step have the age 0
        const auto age_of = [&](const int i) {
            return i < a.n_cache ? min(now - last_use[i], QR_NBINS - 1) : -1;
        };
        for (int i0 = tid; i0 - tid < a.n_cache; i0 += 4*KS_NTHREADS) {
            int age[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                age[k] = age_of(i0 + k*KS_NTHREADS);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // the slots of a step are side by side: one lane adds all the lanes with the same age
                const uint32_t same = __match_any_sync(0xFFFFFFFFu, age[k]);
                if (age[k] >= 0 && threadIdx.x == __ffs(same) - 1) {
                    atomicAdd(hist + age[k], __popc(same));
                }
            }
        }
        __syncthreads();
        if (threadIdx.y == 0) {
            qr_find_bin(hist, n_miss, sh);
        }
        __syncthreads();
        const int bin  = sh[0];
        const int rest = sh[1];
        for (int i0 = tid; i0 - tid < a.n_cache; i0 += 4*KS_NTHREADS) {
            int age[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                age[k] = age_of(i0 + k*KS_NTHREADS);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                bool take = age[k] > bin;
                int  n;
                // some of the slots with the age of the last victim
                int  tie = qr_warp_before(age[k] == bin, n);
                if (n > 0) {
                    int base = 0;
                    if (threadIdx.x == 0) {
                        base = atomicAdd(sh + 5, n);
                    }
                    tie += __shfl_sync(0xFFFFFFFFu, base, 0);
                    take = take || (age[k] == bin && tie < rest);
                }
                int place = qr_warp_before(take, n);
                if (n > 0) {
                    int base = 0;
                    if (threadIdx.x == 0) {
                        base = atomicAdd(sh + 4, n);
                    }
                    place += __shfl_sync(0xFFFFFFFFu, base, 0);
                    if (take) {
                        victim[place] = i0 + k*KS_NTHREADS;
                    }
                }
            }
        }
        __syncthreads();

        for (int m = tid; m < n_miss; m += KS_NTHREADS) {
            const int slot = victim[m];
            const int old  = block_of[slot];
            if (old >= 0) {
                slot_of[old] = -1;
            }
            block_of[slot]   = miss[m];
            last_use[slot]   = now;
            slot_of[miss[m]] = slot;
        }

        const int n_block = QR_MEMBERS*n_row;
        for (int i0 = tid; i0 < n_miss*n_block; i0 += KS_ON_WAY*KS_NTHREADS) {
            // all the addresses first, then the reads can be on the way together
            ks_word w[KS_ON_WAY];
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                const int i = i0 + k*KS_NTHREADS < n_miss*n_block ? i0 + k*KS_NTHREADS : i0;
                const int m = i/n_block;
                w[k] = ks_word(a, i - m*n_block, QR_MEMBERS, (int64_t) miss[m]*QR_MEMBERS, (int64_t) victim[m]*QR_MEMBERS);
            }
            uint4 v[KS_ON_WAY];
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                v[k] = *w[k].host;
            }
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                *w[k].dev = v[k];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        a.tab[0]  = now;
        a.tab[1] += sh[6];
        a.tab[2] += sh[7];
        a.tab[3] += n_miss;
        a.tab[4]  = first;
    }

    // a block has its rows in order, in a slot and in the ring
#pragma unroll
    for (int t = 0; t < KS_MAX_TOK; ++t) {
        if (t < a.n_tokens && tid < a.n_top) {
            int r = -1;
            if (c[t] >= first) {
                r = ring0 + c[t] % a.n_ring;
            } else if (c[t] >= 0) {
                r = (s[t] >= 0 ? s[t] : slot_of[c[t]/QR_MEMBERS])*QR_MEMBERS;
            }
            ((int4 *) (a.dst + t*a.n_res))[tid] = r >= 0 ? make_int4(r, r + 1, r + 2, r + 3) : make_int4(-1, -1, -1, -1);
        }
    }
    for (int e = a.n_top*QR_MEMBERS + tid; e < a.n_res; e += KS_NTHREADS) {
        for (int t = 0; t < a.n_tokens; ++t) {
            const int cell = a.rows[t*a.n_res + e];
            a.dst[t*a.n_res + e] = cell >= 0 ? ring0 + cell % a.n_ring : -1;
        }
    }
}

static inline void ks_launch(const ks_args & a, cudaStream_t stream) {
    ks_kernel<<<dim3(1), dim3(32, KS_NWARPS), 0, stream>>>(a);
}

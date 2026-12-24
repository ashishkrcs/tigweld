#pragma once

// Lists of cells -> lists of rows in the K/V store of the sparse attention, see ggml_compute_forward_internal_kv_slots and llama_kv_slots.
// One block of threads writes the rows of the new tokens to host memory, finds the blocks of the lists in the store and reads the missing ones from
// host memory itself: the time without a missing block is that of one short kernel, and a captured graph works with any number of them.
// The kernel of qsa-scan.cuh does the same work in one of its blocks and starts to read before the lists are complete.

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
    int32_t       * tab;      // the step, 3 counters: blocks of the lists, of them in the ring, read from host memory, then the first cell of the ring and
                              // a counter of the blocks that were read before the lists were complete.
                              // from KS_HEAD on slot_of [n_blocks], block_of [n_cache], last_use [n_cache]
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

// the shared memory of the block, the numbers of all slots (16 bits) follow
struct ks_mem {
    int hist  [QR_NBINS];
    int miss  [KS_MAX_MISS];
    int victim[KS_MAX_MISS];
    int warp_n[KS_NWARPS];
    int n_miss;
    int n_list; // blocks in the lists
    int n_ring; // of them in the ring
    int n_taken;
    int n_slots;
    int n_early;
};
static_assert(QR_NBINS == 2*KS_NTHREADS);

static inline size_t ks_smem(const int n_cache) {
    return sizeof(ks_mem) + n_cache*sizeof(uint16_t);
}

// slot_of of a block without a slot is negative: -1 or the mark of the thread that takes care of it. The marks get smaller from step to step as unsigned
// numbers, so atomicMin leaves a slot as it is and tells the first thread of a step. A mark from the lists comes after the one of an early read
static __device__ __forceinline__ uint32_t ks_mark(const int now, const bool lists) {
    return 0xFFFFFFFEu - 2u*now - lists;
}

static __device__ __forceinline__ bool ks_first(int32_t * slot, const uint32_t mark) {
    return atomicMin((uint32_t *) slot, mark) > mark;
}

// the first cell of the ring. it never goes back: the rows of cells that a cut removed were written over older cells
static __device__ __forceinline__ int ks_ring_begin(const ks_args & a) {
    return max(a.tab[4], (a.cells[a.n_tokens - 1] + 1 - a.n_ring + QR_MEMBERS - 1) & ~(QR_MEMBERS - 1));
}

// the rows of the new tokens go to host memory
static __device__ __forceinline__ void ks_new_rows(const ks_args & a) {
    const int n_row = a.words[0] + a.words[1];
    for (int i = threadIdx.y*32 + threadIdx.x; i < a.n_tokens*n_row; i += KS_NTHREADS) {
        const int     c = a.cells[i/n_row];
        const ks_word w(a, i % n_row, 1, c, a.n_cache*QR_MEMBERS + c % a.n_ring);
        *w.host = *w.dev;
    }
}

// in the block: the sum of the threads before this one, all: the sum of all threads
static __device__ __forceinline__ int ks_before(const int count, int & all, int * warp_n) {
    int n;
    int place = qr_warp_before(count, n);
    if (threadIdx.x == 0) {
        warp_n[threadIdx.y] = n;
    }
    __syncthreads();
    all = 0;
#pragma unroll
    for (int w = 0; w < KS_NWARPS; ++w) {
        place += w < threadIdx.y ? warp_n[w] : 0;
        all   += warp_n[w];
    }
    __syncthreads();
    return place;
}

// order: all slots, the ones that were not used for the longest time first
static __device__ __forceinline__ void ks_sort_slots(const ks_args & a, ks_mem & m, uint16_t * order, const int now) {
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*32 + lane;

    const int32_t * last_use = a.tab + KS_HEAD + a.n_blocks + a.n_cache;
    const auto bin_of = [&](const int slot) {
        return slot < a.n_cache ? max(QR_NBINS - 1 - (now - last_use[slot]), 0) : -1;
    };

#pragma unroll
    for (int i = 0; i < QR_NBINS; i += KS_NTHREADS) {
        m.hist[i + tid] = 0;
    }
    __syncthreads();
    // the size of the bins, then the places
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        for (int i0 = tid; i0 - tid < a.n_cache; i0 += 4*KS_NTHREADS) {
            int bin[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                bin[k] = bin_of(i0 + k*KS_NTHREADS);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // the slots of a step are side by side: one lane adds all the lanes with the same bin
                const uint32_t same = __match_any_sync(0xFFFFFFFFu, bin[k]);
                const int      from = __ffs(same) - 1;
                int at = 0;
                if (bin[k] >= 0 && lane == from) {
                    at = atomicAdd(m.hist + bin[k], __popc(same));
                }
                if (step == 1) {
                    at = __shfl_sync(0xFFFFFFFFu, at, from);
                    if (bin[k] >= 0) {
                        order[at + __popc(same & ((1u << lane) - 1u))] = (uint16_t) (i0 + k*KS_NTHREADS);
                    }
                }
            }
        }
        __syncthreads();
        if (step == 0) {
            const int n0 = m.hist[2*tid + 0];
            const int n1 = m.hist[2*tid + 1];
            int n;
            const int place = ks_before(n0 + n1, n, m.warp_n);
            m.hist[2*tid + 0] = place;
            m.hist[2*tid + 1] = place + n0;
            __syncthreads();
        }
    }
}

// The rows of the lists. The missing blocks get the next slots in `order` that no list uses. n_used: the first slots of it are taken by blocks of this step
// sorted: `order` is known
static __device__ __forceinline__ void ks_lists(const ks_args & a, ks_mem & m, uint16_t * order, const bool sorted, const int n_used, const int now, const int first) {
    const int tid = threadIdx.y*32 + threadIdx.x;

    int32_t * slot_of  = a.tab + KS_HEAD;
    int32_t * block_of = slot_of + a.n_blocks;
    int32_t * last_use = block_of + a.n_cache;

    const uint32_t mark = ks_mark(now, true);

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
    int n_ring = 0;
#pragma unroll
    for (int t = 0; t < KS_MAX_TOK; ++t) {
        n_list += __popc(__ballot_sync(0xFFFFFFFFu, c[t] >= 0));
        n_ring += __popc(__ballot_sync(0xFFFFFFFFu, c[t] >= first));
        if (c[t] < 0 || c[t] >= first) {
            continue;
        }
        const int b = c[t]/QR_MEMBERS;
        if (s[t] >= 0) {
            last_use[s[t]] = now;
        } else if ((uint32_t) s[t] > mark && ks_first(slot_of + b, mark)) {
            m.miss[atomicAdd(&m.n_miss, 1)] = b;
        }
    }
    if (threadIdx.x == 0) {
        atomicAdd(&m.n_list, n_list);
        atomicAdd(&m.n_ring, n_ring);
    }
    __syncthreads();

    const int n_miss = m.n_miss;
    if (n_miss > 0) {
        if (!sorted) {
            ks_sort_slots(a, m, order, now);
        }
        for (int i0 = n_used, found = 0; found < n_miss && i0 < n_used + a.n_cache; i0 += KS_NTHREADS) {
            const int  i    = i0 + tid;
            const int  slot = order[i % a.n_cache];
            const bool take = i < n_used + a.n_cache && last_use[slot] != now;
            int n;
            const int place = found + ks_before(take, n, m.warp_n);
            if (take && place < n_miss) {
                m.victim[place] = slot;
            }
            found += n;
        }
        __syncthreads();

        for (int k = tid; k < n_miss; k += KS_NTHREADS) {
            const int slot = m.victim[k];
            const int old  = block_of[slot];
            if (old >= 0) {
                slot_of[old] = -1;
            }
            block_of[slot]     = m.miss[k];
            last_use[slot]     = now;
            slot_of[m.miss[k]] = slot;
        }

        const int n_block = QR_MEMBERS*(a.words[0] + a.words[1]);
        for (int i0 = tid; i0 < n_miss*n_block; i0 += KS_ON_WAY*KS_NTHREADS) {
            // all the addresses first, then the reads can be on the way together
            ks_word w[KS_ON_WAY];
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                const int i = i0 + k*KS_NTHREADS < n_miss*n_block ? i0 + k*KS_NTHREADS : i0;
                const int j = i/n_block;
                w[k] = ks_word(a, i - j*n_block, QR_MEMBERS, (int64_t) m.miss[j]*QR_MEMBERS, (int64_t) m.victim[j]*QR_MEMBERS);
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
        a.tab[1] += m.n_list;
        a.tab[2] += m.n_ring;
        a.tab[3] += n_miss;
        a.tab[4]  = first;
        a.tab[5] += m.n_early;
    }

    // a block has its rows in order, in a slot and in the ring
    const int ring0 = a.n_cache*QR_MEMBERS;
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

static __global__ void __launch_bounds__(KS_NTHREADS, 1) ks_kernel(const ks_args a) {
    extern __shared__ uint4 smem[];
    ks_mem & m = *(ks_mem *) smem;

    const int now   = a.tab[0] + 1;
    const int first = ks_ring_begin(a);

    ks_new_rows(a);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        m.n_miss  = 0;
        m.n_list  = 0;
        m.n_ring  = 0;
        m.n_early = 0;
    }
    __syncthreads();
    ks_lists(a, m, (uint16_t *) (&m + 1), false, 0, now, first);
}

static inline void ks_launch(const ks_args & a, cudaStream_t stream) {
    if (ks_smem(a.n_cache) > 48*1024) { // more than a kernel can use without asking
        cudaFuncSetAttribute(ks_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ks_smem(a.n_cache));
    }
    ks_kernel<<<dim3(1), dim3(32, KS_NWARPS), ks_smem(a.n_cache), stream>>>(a);
}

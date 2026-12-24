#pragma once

// The rows of all cells of the lists of an ubatch go from host memory to the stage, see ggml_compute_forward_internal_kv_stage and llama_kv_slots.
// Three kernels: the rows of the new tokens to host memory and to the ring of the store, the marks of the listed blocks, the copies of the marked blocks.

#include "kv-slots.cuh"

constexpr int KT_HEAD    = 16; // values before the marks in the work memory, the first one is the next block to look at
constexpr int KT_NEW     = 256;
constexpr int KT_MARK    = 256;
constexpr int KT_NWARPS  = 8;
constexpr int KT_NBLOCKS = 16;

struct kt_args {
    ks_args k;       // rows, cells, tab, host, words, n_tokens, n_blocks, n_cache, n_ring, dev: the stage
    char *  store[2];
    int *   work;    // I32 [KT_HEAD + n_blocks]
    int     n_lists;
};

static __global__ void kt_new_kernel(const kt_args a) {
    const int tid = blockIdx.x*KT_NEW + threadIdx.x;
    const int n   = gridDim.x*KT_NEW;

    const int c0    = a.k.cells[0];
    const int c1    = a.k.cells[a.k.n_tokens - 1] + 1;
    const int n_row = a.k.words[0] + a.k.words[1];

    for (int i = tid; i < a.k.n_tokens*n_row; i += n) {
        const int     c = c0 + i/n_row;
        const ks_word w(a.k, i % n_row, 1, c, c);
        const uint4   v = *w.dev;
        *w.host = v;
        if (c >= c1 - a.k.n_ring) {
            const bool k = i % n_row < a.k.words[0];
            const int  j = k ? i % n_row : i % n_row - a.k.words[0];
            ((uint4 *) (k ? a.store[0] : a.store[1]))[(int64_t) (a.k.n_cache*QR_MEMBERS + c % a.k.n_ring)*(k ? a.k.words[0] : a.k.words[1]) + j] = v;
        }
    }
    for (int i = tid; i < KT_HEAD + a.k.n_blocks; i += n) {
        a.work[i] = 0;
    }
    if (tid == 0) {
        // it never goes back, as in ks_kernel
        a.k.tab[4] = max(a.k.tab[4], (c1 - a.k.n_ring + QR_MEMBERS - 1) & ~(QR_MEMBERS - 1));
    }
}

static __global__ void kt_mark_kernel(const kt_args a) {
    const int64_t tid = blockIdx.x*KT_MARK + threadIdx.x;
    const int64_t n   = gridDim.x*KT_MARK;

    int *     mark = a.work + KT_HEAD;
    const int c0   = a.k.cells[0];

    if (tid == 0 && c0 % QR_MEMBERS != 0) {
        mark[c0/QR_MEMBERS] = 1;
    }
    // a block has its rows in order, then come single cells of the last blocks
    const int64_t n_entries = (int64_t) a.n_lists*a.k.n_res/QR_MEMBERS;
    for (int64_t i0 = tid; i0 < n_entries; i0 += 4*n) {
        int c[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            c[k] = a.k.rows[(i0 + k*n < n_entries ? i0 + k*n : i0)*QR_MEMBERS];
        }
        int m[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            c[k] = c[k] >= 0 && c[k] < c0 ? c[k]/QR_MEMBERS : -1;
            m[k] = mark[max(c[k], 0)];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (c[k] >= 0 && m[k] == 0) {
                mark[c[k]] = 1;
            }
        }
    }
}

static __global__ void kt_load_kernel(const kt_args a) {
    __shared__ int list[KT_NWARPS][32];

    const int   lane   = threadIdx.x;
    int *       l      = list[threadIdx.y];
    const int * mark   = a.work + KT_HEAD;
    const int   c0     = a.k.cells[0];
    const int   n_look = (c0 + QR_MEMBERS - 1)/QR_MEMBERS;
    const int   n_k    = QR_MEMBERS*a.k.words[0];
    const int   n_word = QR_MEMBERS*(a.k.words[0] + a.k.words[1]); // of a block

    while (true) {
        int b0 = 0;
        if (lane == 0) {
            b0 = atomicAdd(a.work, 32);
        }
        b0 = __shfl_sync(0xFFFFFFFFu, b0, 0);
        if (b0 >= n_look) {
            break;
        }
        const int      b    = b0 + lane;
        const bool     take = b < n_look && mark[b] != 0;
        const uint32_t m    = __ballot_sync(0xFFFFFFFFu, take);
        if (m == 0) {
            continue;
        }
        if (take) {
            l[__popc(m & ((1u << lane) - 1))] = b;
        }
        __syncwarp();

        const int n = __popc(m)*n_word;
        for (int i0 = lane; i0 < n; i0 += KS_ON_WAY*32) {
            // all the addresses first, then the reads can be on the way together
            ks_word w[KS_ON_WAY];
            bool    old[KS_ON_WAY];
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                const int     i = i0 + k*32 < n ? i0 + k*32 : i0;
                const int     j = i % n_word;
                const int64_t c = (int64_t) l[i/n_word]*QR_MEMBERS;
                w  [k] = ks_word(a.k, j, QR_MEMBERS, c, c);
                old[k] = c + (j < n_k ? j/a.k.words[0] : (j - n_k)/a.k.words[1]) < c0; // the ubatch has written the other rows of its first block
            }
            uint4 v[KS_ON_WAY];
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                v[k] = *w[k].host;
            }
#pragma unroll
            for (int k = 0; k < KS_ON_WAY; ++k) {
                if (old[k]) {
                    *w[k].dev = v[k];
                }
            }
        }
        __syncwarp();
    }
}

static inline void kt_launch(const kt_args & a, const int n_sm, cudaStream_t stream) {
    const int n_new = (a.k.n_tokens*(a.k.words[0] + a.k.words[1]) + KT_NEW - 1)/KT_NEW;
    kt_new_kernel <<<n_new < 4*n_sm ? n_new : 4*n_sm, KT_NEW, 0, stream>>>(a);
    const int n_mark = (int) (((int64_t) a.n_lists*a.k.n_res/QR_MEMBERS + KT_MARK - 1)/KT_MARK);
    kt_mark_kernel<<<n_mark < 4*n_sm ? n_mark : 4*n_sm, KT_MARK, 0, stream>>>(a);
    kt_load_kernel<<<dim3(KT_NBLOCKS), dim3(32, KT_NWARPS), 0, stream>>>(a);
}

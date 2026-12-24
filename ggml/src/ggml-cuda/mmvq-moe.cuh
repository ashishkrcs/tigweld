#pragma once

// Matmul of the selected experts with a small batch: up to 8 tokens with up to 8 experts each, Q2_K and Q3_K.
// mul_mat_vec_q_moe has blocks per token and expert, so an expert that several tokens selected is read and decoded once per token.
// Here these tokens share the rows. There is one block per SM, each warp has an equal part of the rows of all the distinct experts and no warp waits for another.
// The sums are those of mul_mat_vec_q_moe in the same order, so the results have the same bits.

#include "common.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "mmvf-few.cuh"
#include "mmvq-few.cuh"
#include "unary.cuh"

#include <cstdint>
#include <type_traits>

static constexpr int MMVQ_MOE_THREADS = 256;
static constexpr int MMVQ_MOE_WARPS   = MMVQ_MOE_THREADS/WARP_SIZE;
static constexpr int MMVQ_MOE_SLOTS   = 8; // max. number of experts per token
static constexpr int MMVQ_MOE_TOKENS  = 8;
static constexpr int MMVQ_MOE_GROUP   = WARP_SIZE/MMVQ_MOE_SLOTS; // tokens whose pairs with an expert fit in the lanes of a warp

struct mmvq_moe_args {
    const char       * x[2]; // up and gate, or one matrix
    const block_q8_1 * y;
    const int32_t    * ids;
    void             * dst;
    size_t stride_matrix;    // bytes between experts
    int nrows;
    int n_slots;
    int n_tokens;
    int ids_stride;
    int stride_slot_y;
    int stride_token_y;
    int stride_slot_dst;
    int stride_token_dst;
};

// the same matmul with other sums, see mmvq-moe64.cuh. Q2_K or Q3_K, fused: 2048 values per row and up*silu(gate), or 512 values per row
void ggml_cuda_mul_mat_vec_q_moe64(ggml_type type, bool fused, const mmvq_moe_args & args, int nsm, cudaStream_t stream);

// i + 2^23 + 2^22 as a float, for |i| < 2^22
static constexpr int   MMVQ_MOE_BIAS_I = 0x4B400000;
static constexpr float MMVQ_MOE_BIAS_F = 12582912.0f;

// volatile keeps the place of the load, the compiler would move it to the first use
static __device__ __forceinline__ uint32_t mmvq_moe_load(const char * p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int mmvq_moe_popc(const uint32_t m) { return __popc(m); }
static __device__ __forceinline__ int mmvq_moe_popc(const uint64_t m) { return __popcll(m); }
static __device__ __forceinline__ int mmvq_moe_ffs (const uint32_t m) { return __ffs(m); }
static __device__ __forceinline__ int mmvq_moe_ffs (const uint64_t m) { return __ffsll(m); }

// 32 values of a row belong to a thread: 8 bytes of a block of 256 values with 4 shifts, thread k has bytes 8*k to 8*k + 7
template <ggml_type type> struct mmvq_moe_type;

template <> struct mmvq_moe_type<GGML_TYPE_Q3_K> {
    static constexpr int size = sizeof(block_q3_K);
    static constexpr int nw   = 10; // ints per 32 values

    struct vals_y {
        int   u[8];
        float d[4];
        __device__ __forceinline__ void finish() {}
    };

    struct vals_x {
        int   q[8];
        float s[4]; // scales
        float c[4]; // removes the bias of the integer sums
        float d;
    };

    int off_q, off_h, off_s; // bytes in a row
    int sh_q, sh_h, sh_s;

    __device__ __forceinline__ mmvq_moe_type(const int ib, const int k) {
        // the size of a block is a multiple of 2 only
        const int odd = ib & 1;
        const int b   = ib*size - 2*odd;
        off_q = b + (int) offsetof(block_q3_K, qs) + 8*k;
        off_h = b + (int) offsetof(block_q3_K, hmask) + 8*(k%4);
        off_s = b + (int) offsetof(block_q3_K, scales);
        sh_q  = 16*odd;
        sh_h  = sh_q + 4*(k/4);
        sh_s  = sh_h + 8*((k%4)/2);
    }

    __device__ __forceinline__ void load(const char * row, const int offset, uint32_t (&w)[nw]) const {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w[i] = mmvq_moe_load(row + off_q + (offset + 4*i));
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w[3 + i] = mmvq_moe_load(row + off_h + (offset + 4*i));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[6 + i] = mmvq_moe_load(row + off_s + (offset + 4*i));
        }
    }

    __device__ __forceinline__ void decode(const uint32_t (&w)[nw], vals_x & x) const {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t lo = __funnelshift_rc(w[j],     w[j + 1], sh_q);
            const uint32_t hi = __funnelshift_rc(w[3 + j], w[4 + j], sh_h);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // bytes of (lo | hi << 2) - 4, no byte borrows from the next one
                x.q[2*i + j] = (int) (((lo >> (2*i)) | 0xFCFCFCFCu) - ((hi >> i) & 0x01010101u)*0xFCu);
            }
        }
        // 4 low bits of each scale in the first 8 bytes, 2 high bits in the next 4
        const uint32_t a = __funnelshift_rc(w[6], w[7], sh_s);
        const uint32_t b = __funnelshift_rc(w[7], w[8], sh_s);
        const uint32_t c = __funnelshift_rc(w[8], w[9], sh_s);
        const uint32_t s01 = (a & 0x000F000Fu) | ((c << 4) & 0x00300030u);
        const uint32_t s23 = (b & 0x000F000Fu) | ((c << 2) & 0x00300030u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t s = i < 2 ? s01 : s23;
            const uint32_t v = i%2 == 0 ? s & 0x3Fu : s >> 16;
            x.s[i] = __uint_as_float(v | MMVQ_MOE_BIAS_I) - (MMVQ_MOE_BIAS_F + 32.0f);
            x.c[i] = x.s[i]*-MMVQ_MOE_BIAS_F;
        }
        x.d = mmvq_few_h2f(sh_q ? w[9] >> 16 : w[9] & 0xFFFFu);
    }

    // sum + the products of 32 values
    static __device__ __forceinline__ float dot(const vals_x & x, const vals_y & y, const float sum) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int si = ggml_cuda_dp4a(x.q[2*i + 1], y.u[2*i + 1], ggml_cuda_dp4a(x.q[2*i], y.u[2*i], MMVQ_MOE_BIAS_I));
            // the inner result is exact
            s = fmaf(y.d[i], fmaf(__int_as_float(si), x.s[i], x.c[i]), s);
        }
        return fmaf(x.d, s, sum);
    }
};

template <> struct mmvq_moe_type<GGML_TYPE_Q2_K> {
    static constexpr int size = sizeof(block_q2_K);
    static constexpr int nw   = 5;

    struct vals_y {
        int   u[8];
        float d[4];
        float m[4]; // d*(sum of the values), exact
        __device__ __forceinline__ void finish() {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int si = ggml_cuda_dp4a(0x01010101, u[2*i + 1], ggml_cuda_dp4a(0x01010101, u[2*i], MMVQ_MOE_BIAS_I));
                m[i] = d[i]*(__int_as_float(si) - MMVQ_MOE_BIAS_F);
            }
        }
    };

    struct vals_x {
        int   q[8];
        float s[4];
        float c[4];
        float m[4];
        float d;
        float dmin;
    };

    int off_q, off_s, off_d;
    int sh_s;

    __device__ __forceinline__ mmvq_moe_type(const int ib, const int k) {
        const int b = ib*size;
        off_q = b + (int) offsetof(block_q2_K, qs) + 8*k;
        off_s = b + (int) offsetof(block_q2_K, scales) + 8*(k/4);
        off_d = b + (int) offsetof(block_q2_K, dm);
        sh_s  = 8*((k%4)/2);
    }

    __device__ __forceinline__ void load(const char * row, const int offset, uint32_t (&w)[nw]) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i]     = mmvq_moe_load(row + off_q + (offset + 4*i));
            w[2 + i] = mmvq_moe_load(row + off_s + (offset + 4*i));
        }
        w[4] = mmvq_moe_load(row + off_d + offset);
    }

    __device__ __forceinline__ void decode(const uint32_t (&w)[nw], vals_x & x) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                x.q[2*i + j] = (int) ((w[j] >> (2*i)) & 0x03030303u);
            }
            const uint32_t s = (w[2 + i/2] >> sh_s) >> (16*(i%2));
            x.s[i] = __uint_as_float((s & 0xFu) | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
            x.c[i] = x.s[i]*-MMVQ_MOE_BIAS_F;
            x.m[i] = __uint_as_float(((s >> 4) & 0xFu) | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
        }
        x.d    = mmvq_few_h2f(w[4] & 0xFFFFu);
        x.dmin = mmvq_few_h2f(w[4] >> 16);
    }

    static __device__ __forceinline__ float dot(const vals_x & x, const vals_y & y, const float sum) {
        float s = 0.0f;
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int si = ggml_cuda_dp4a(x.q[2*i + 1], y.u[2*i + 1], ggml_cuda_dp4a(x.q[2*i], y.u[2*i], MMVQ_MOE_BIAS_I));
            s = fmaf(y.d[i], fmaf(__int_as_float(si), x.s[i], x.c[i]), s);
            m = fmaf(y.m[i], x.m[i], m);
        }
        return sum + (x.d*s - x.dmin*m);
    }
};

// ncols: 512 or 2048 values per row, fused: the results are up*silu(gate), nm: tokens that share a read, nr: rows that a thread requests at a time
// ng: groups of 4 tokens in the batch
template <ggml_type type, int ncols, bool fused, int nm, int nr, typename T, int ng = 1>
__launch_bounds__(MMVQ_MOE_THREADS, 1)
static __global__ void mul_mat_vec_q_moe_few(const mmvq_moe_args a) {
    typedef mmvq_moe_type<type> Q;
    constexpr int nblocks    = ncols/QK_K;
    constexpr int lanes      = nblocks >= 4 ? 32 : 16; // threads that share a row
    constexpr int nh         = nblocks*8/lanes;        // parts of 32 values that a thread has of a row
    constexpr int rpu        = nr*(WARP_SIZE/lanes);   // rows of a unit of work
    constexpr int nx         = fused ? 2 : 1;
    constexpr int nv         = nr*nx;                  // sums per token
    constexpr int stride_row = nblocks*Q::size;
    static_assert(nv <= lanes);

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = blockIdx.x*MMVQ_MOE_WARPS + threadIdx.x/WARP_SIZE;
    const int il   = lane % lanes;
    const int row_lane = (lane/lanes)*nr;

    // each lane looks at one pair of a token and an expert per group, the first one of up to nm pairs with the same expert stands for them
    typedef std::conditional_t<ng == 1, uint32_t, uint64_t> mask_t; // a bit per pair
    const auto below = [&](const int g) {
        return ((mask_t) 1 << (g*WARP_SIZE + lane)) - 1;
    };
    const auto ballot = [&](const auto & test) {
        mask_t m = 0;
#pragma unroll
        for (int g = 0; g < ng; ++g) {
            m |= (mask_t) __ballot_sync(0xffffffff, test(g)) << (g*WARP_SIZE);
        }
        return m;
    };
    const auto pair = [&](const int g) {
        return lane % MMVQ_MOE_SLOTS < a.n_slots && g*MMVQ_MOE_GROUP + lane/MMVQ_MOE_SLOTS < a.n_tokens;
    };
    int id[ng];
#pragma unroll
    for (int g = 0; g < ng; ++g) {
        id[g] = pair(g) ? a.ids[lane % MMVQ_MOE_SLOTS + (g*MMVQ_MOE_GROUP + lane/MMVQ_MOE_SLOTS)*a.ids_stride] : -1;
    }
    mask_t same[ng]; // the pairs with the same expert
    if constexpr (ng == 1) {
        same[0] = __match_any_sync(0xffffffff, id[0]);
    } else {
        // the pairs that agree in each bit of the id
        int any = 0;
#pragma unroll
        for (int g = 0; g < ng; ++g) {
            any |= max(id[g], 0);
            same[g] = ~(mask_t) 0;
        }
#pragma unroll
        for (int b = 1; b < WARP_SIZE; b *= 2) {
            any |= __shfl_xor_sync(0xffffffff, any, b);
        }
        const mask_t valid = ballot([&](const int g) { return id[g] >= 0; });
        for (int b = 0; any >> b; ++b) {
            const mask_t m = ballot([&](const int g) { return (id[g] >> b) & 1; });
#pragma unroll
            for (int g = 0; g < ng; ++g) {
                same[g] &= (id[g] >> b) & 1 ? m : ~m;
            }
        }
#pragma unroll
        for (int g = 0; g < ng; ++g) {
            same[g] &= valid;
        }
    }
    const mask_t m_zero = ballot([&](const int g) { return pair(g) && id[g] < 0; });
    const auto lead = [&](const int g) {
        return id[g] >= 0 && mmvq_moe_popc(same[g] & below(g)) % nm == 0;
    };
    const mask_t m_lead = ballot(lead);
    int item[ng];
#pragma unroll
    for (int g = 0; g < ng; ++g) {
        item[g] = lead(g) ? mmvq_moe_popc(m_lead & below(g)) : -1;
    }

    const int upi     = a.nrows/rpu; // units per item
    const int n_units = mmvq_moe_popc(m_lead)*upi;
    const int n_warps = gridDim.x*MMVQ_MOE_WARPS;
    const int unit0   = n_units*warp/n_warps;
    const int n_mine  = n_units*(warp + 1)/n_warps - unit0;

    // the part of a warp has rows of one or two items
    const auto find = [&](const int i, int & x_id, mask_t & x_pairs) {
        const int src = mmvq_moe_ffs(ballot([&](const int g) { return item[g] == i; })) - 1;
        const int g   = src >= WARP_SIZE ? ng - 1 : 0;
        x_id    = __shfl_sync(0xffffffff, g == 0 ? id[0] : id[ng - 1], src);
        x_pairs = __shfl_sync(0xffffffff, g == 0 ? same[0] & ~below(0) : same[ng - 1] & ~below(ng - 1), src);
    };
    int    id1, id2;
    mask_t pairs1, pairs2;
    find(unit0/upi,     id1, pairs1);
    find(unit0/upi + 1, id2, pairs2);

    const Q q(il/8, il%8);
    uint32_t w[nr][nx][nh][Q::nw];
    const auto request = [&](const int i, const int x, const int h, const size_t offset) {
        q.load(a.x[x] + offset, i*stride_row + h*(lanes/8)*Q::size, w[i][x][h]);
    };

    int    unit   = unit0 % upi; // in the item
    size_t offset = id1*a.stride_matrix + (size_t) (unit*rpu + row_lane)*stride_row;
    if (n_mine > 0) {
#pragma unroll
        for (int i = 0; i < nr*nx*nh; ++i) {
            request(i/(nx*nh), (i/nh) % nx, i % nh, offset);
        }
    }

    // experts that are not here have results of zero
    for (int i = blockIdx.x*MMVQ_MOE_THREADS + threadIdx.x; i < mmvq_moe_popc(m_zero)*a.nrows; i += gridDim.x*MMVQ_MOE_THREADS) {
        mask_t m = m_zero;
        for (int k = i/a.nrows; k > 0; --k) {
            m &= m - 1;
        }
        const int p = mmvq_moe_ffs(m) - 1;
        ((T *) a.dst)[(p % MMVQ_MOE_SLOTS)*a.stride_slot_dst + (p/MMVQ_MOE_SLOTS)*a.stride_token_dst + i % a.nrows] = ggml_cuda_cast<T>(0.0f);
    }

    typename Q::vals_y y[nm][nh];
    T * dst[nm];
    int n_pairs = 0;
    const auto select = [&](mask_t pairs) {
        n_pairs = min(mmvq_moe_popc(pairs), nm);
#pragma unroll
        for (int j = 0; j < nm; ++j) {
            if (j < n_pairs) {
                const int p     = mmvq_moe_ffs(pairs) - 1;
                const int slot  = p % MMVQ_MOE_SLOTS;
                const int token = p / MMVQ_MOE_SLOTS;
                pairs &= pairs - 1;
                dst[j] = (T *) a.dst + slot*a.stride_slot_dst + token*a.stride_token_dst + row_lane;
                const block_q8_1 * yj = a.y + slot*a.stride_slot_y + token*a.stride_token_y + (il/8)*8 + ((il%8)/4)*4;
#pragma unroll
                for (int h = 0; h < nh; ++h) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const block_q8_1 * yb = yj + h*lanes + i;
                        const int * qs = (const int *) yb->qs + 2*(il%4);
                        y[j][h].u[2*i]     = qs[0];
                        y[j][h].u[2*i + 1] = qs[1];
                        y[j][h].d[i]       = mmvq_few_h2f(*(const uint16_t *) &yb->ds);
                    }
                    y[j][h].finish();
                }
            }
        }
    };
    if (n_mine > 0) {
        select(pairs1);
    }

    for (int n = 0; n < n_mine; ++n) {
        const bool   more = n + 1 < n_mine;
        const bool   turn = unit + 1 == upi; // the next unit is the first one of the next item
        const size_t next = turn ? id2*a.stride_matrix + (size_t) row_lane*stride_row : offset + rpu*stride_row;

        float s[nm][nv];
#pragma unroll
        for (int k = 0; k < nv; ++k) {
#pragma unroll
            for (int h = 0; h < nh; ++h) {
                typename Q::vals_x x;
                q.decode(w[k/nx][k%nx][h], x);
                // the next rows are on their way while the sums are added
                if (more) {
                    request(k/nx, k%nx, h, next);
                }
                const auto add = [&](const int j) {
                    s[j][k] = Q::dot(x, y[j][h], h == 0 ? 0.0f : s[j][k]);
                };
                add(0);
                if constexpr (nm > 1) {
                    if (n_pairs > 1) {
                        add(1);
                        if constexpr (nm > 2) {
                            if (n_pairs > 2) {
                                add(2);
                                if (n_pairs > 3) {
                                    add(3);
                                }
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < nm; ++j) {
            if (j < n_pairs) {
                mmvf_few_reduce<nv, lanes/2>(s[j], lane);
                const int k = mmvf_few_sum_of(nv, lane, lanes/2);
                float r = s[j][0];
                if constexpr (fused) {
                    r *= ggml_cuda_op_silu_single(__shfl_xor_sync(0xffffffff, r, lanes/2)); // the gate
                }
                if (il % (lanes/nv) == 0 && k % nx == 0) {
                    dst[j][unit*rpu + k/nx] = ggml_cuda_cast<T>(r);
                }
            }
        }

        offset = next;
        unit   = turn ? 0 : unit + 1;
        if (turn && more) {
            select(pairs2);
        }
    }
}

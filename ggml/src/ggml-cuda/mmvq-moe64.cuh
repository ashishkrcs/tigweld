#pragma once

// Matmul of the selected experts with a small batch, Q2_K and Q3_K, like mmvq-moe.cuh, but a thread has 64 values of a row:
// the 16 bytes of a block that hold them are 4 whole groups of 16 values with one scale each. So there are half as many scales to decode and half as many float operations.
// The integer sums are over 16 values and not over 8, so the results are rounded in another way than those of mul_mat_vec_q_moe.

#include "mmvq-moe.cuh"

#if defined(_MSC_VER)
#define MOE64_INLINE_LAMBDA // cl.exe does not know the attribute
#else
#define MOE64_INLINE_LAMBDA __attribute__((always_inline))
#endif

static __device__ __forceinline__ int moe64_dp4a(const uint32_t x, const int y, const int s) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s));
    return r;
}

// thread k of 4 per block: half j = k/2 of the values, bytes 16*m to 16*m + 15 of this half with m = k%2, plane i of 2 bits has the values 128*j + 32*i + 16*m to + 15
template <ggml_type type> struct moe64_type;

template <> struct moe64_type<GGML_TYPE_Q2_K> {
    static constexpr int size = sizeof(block_q2_K);
    static constexpr int nw   = 7; // ints per 64 values

    struct vals_y {
        int   u[4][4];
        float d[4];
        float m[4]; // d*(sum of the values)
        __device__ __forceinline__ void finish() {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int si = MMVQ_MOE_BIAS_I;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    si = ggml_cuda_dp4a(0x01010101, u[i][n], si);
                }
                m[i] = d[i]*(__int_as_float(si) - MMVQ_MOE_BIAS_F);
                // the weights of plane i are used as they lie in the byte, every other scale as it lies in the upper half of an int
                constexpr float f[4] = { 1.0f, 1.0f/(4*65536), 1.0f/16, 1.0f/(64*65536.0f) };
                d[i] *= f[i];
                if (i%2 == 1) {
                    m[i] *= 1.0f/65536;
                }
            }
        }
    };

    struct vals_x {
        uint32_t q[4][4];
        float s[4];
        float c[4];
        float m[4];
        float d;
        float dmin;
    };

    int off_q, off_s, off_d; // bytes in a row
    int sh_s;

    __device__ __forceinline__ moe64_type(const int ib, const int k) {
        const int b = ib*size;
        off_q = b + (int) offsetof(block_q2_K, qs) + 16*k;
        off_s = b + (int) offsetof(block_q2_K, scales) + 8*(k/2);
        off_d = b + (int) offsetof(block_q2_K, dm);
        sh_s  = 8*(k%2);
    }

    __device__ __forceinline__ void load(const char * p, const int offset, uint32_t (&w)[nw]) const {
        const char * pq = p + off_q;
        const char * ps = p + off_s;
        const char * pd = p + off_d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = mmvq_moe_load(pq + offset + 4*i);
        }
        w[4] = mmvq_moe_load(ps + offset);
        w[5] = mmvq_moe_load(ps + offset + 4);
        w[6] = mmvq_moe_load(pd + offset);
    }

    __device__ __forceinline__ void decode(const uint32_t (&w)[nw], vals_x & x) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                x.q[i][n] = w[n] & (0x03030303u << (2*i));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t s = w[4 + h] >> sh_s;
            const uint32_t m = w[4 + h] >> (sh_s + 4);
            x.s[2*h]     = __uint_as_float((s & 0xFu)     | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
            x.s[2*h + 1] = __uint_as_float((s & 0xF0000u) | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
            x.m[2*h]     = __uint_as_float((m & 0xFu)     | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
            x.m[2*h + 1] = __uint_as_float((m & 0xF0000u) | MMVQ_MOE_BIAS_I) - MMVQ_MOE_BIAS_F;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x.c[i] = x.s[i]*-MMVQ_MOE_BIAS_F;
        }
        x.d    = mmvq_few_h2f(w[6] & 0xFFFFu);
        x.dmin = mmvq_few_h2f(w[6] >> 16);
    }

    static __device__ __forceinline__ float dot(const vals_x & x, const vals_y & y) {
        float s = 0.0f;
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int si = MMVQ_MOE_BIAS_I;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                si = moe64_dp4a(x.q[i][n], y.u[i][n], si);
            }
            // the inner result is exact
            s = fmaf(y.d[i], fmaf(__int_as_float(si), x.s[i], x.c[i]), s);
            m = fmaf(y.m[i], x.m[i], m);
        }
        return fmaf(x.d, s, -x.dmin*m);
    }
};

template <> struct moe64_type<GGML_TYPE_Q3_K> {
    static constexpr int size = sizeof(block_q3_K);
    static constexpr int nw   = 14;

    struct vals_y {
        int   u[4][4];
        float d[4];
        int   b[4]; // start of the integer sums: the weights are 0 to 7 there and not -4 to 3
        __device__ __forceinline__ void finish() {
            // place of the values in the byte: bits 0, 2, 4 and 5
            constexpr int   p[4] = { 1, 4, 16, 32 };
            constexpr float f[4] = { 1.0f, 1.0f/(4*65536), 1.0f/16, 1.0f/(32*65536.0f) };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int si = 0;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    si = ggml_cuda_dp4a(0x01010101, u[i][n], si);
                }
                b[i] = MMVQ_MOE_BIAS_I - 4*p[i]*si;
                d[i] *= f[i];
            }
        }
    };

    struct vals_x {
        uint32_t q[4][4];
        float s[4];
        float c[4];
        float d;
    };

    int off_q, off_h, off_s;
    int sh_q, sh_h, sh_s;

    __device__ __forceinline__ moe64_type(const int ib, const int k) {
        // the size of a block is a multiple of 2 only
        const int odd = ib & 1;
        const int b   = ib*size - 2*odd;
        off_q = b + (int) offsetof(block_q3_K, qs) + 16*k;
        off_h = b + (int) offsetof(block_q3_K, hmask) + 16*(k%2);
        off_s = b + (int) offsetof(block_q3_K, scales);
        sh_q  = 16*odd;
        sh_h  = sh_q + 4*(k/2);
        sh_s  = sh_h + 8*(k%2);
    }

    __device__ __forceinline__ void load(const char * p, const int offset, uint32_t (&w)[nw]) const {
        const char * pq = p + off_q;
        const char * ph = p + off_h;
        const char * ps = p + off_s;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[i] = mmvq_moe_load(pq + offset + 4*i);
        }
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[5 + i] = mmvq_moe_load(ph + offset + 4*i);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[10 + i] = mmvq_moe_load(ps + offset + 4*i);
        }
    }

    __device__ __forceinline__ void decode(const uint32_t (&w)[nw], vals_x & x) const {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t lo = __funnelshift_rc(w[n],     w[n + 1], sh_q);
            const uint32_t hi = __funnelshift_rc(w[5 + n], w[6 + n], sh_h); // bit i of a byte: plane i
            // the 3 bits of a value next to each other
            const uint32_t h4 = hi << 4;
            const uint32_t l1 = lo >> 1;
            x.q[0][n] = ((lo & 0x03030303u) | ((hi << 2) & ~0x03030303u)) & 0x07070707u;
            x.q[1][n] = ((lo & 0x0C0C0C0Cu) | ((hi << 3) & ~0x0C0C0C0Cu)) & 0x1C1C1C1Cu;
            x.q[2][n] = ((lo & 0x30303030u) | (h4        & ~0x30303030u)) & 0x70707070u;
            x.q[3][n] = ((l1 & 0x60606060u) | (h4        & ~0x60606060u)) & 0xE0E0E0E0u;
        }
        // 4 low bits of each scale in the first 8 bytes, 2 high bits in the next 4
        const uint32_t a = __funnelshift_rc(w[10], w[11], sh_s);
        const uint32_t b = __funnelshift_rc(w[11], w[12], sh_s);
        const uint32_t c = __funnelshift_rc(w[12], w[13], sh_s);
        const uint32_t s01 = (a & 0x000F000Fu) | ((c << 4) & ~0x000F000Fu);
        const uint32_t s23 = (b & 0x000F000Fu) | ((c << 2) & ~0x000F000Fu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t s = i < 2 ? s01 : s23;
            if (i%2 == 0) {
                x.s[i] = __uint_as_float((s & 0x3Fu)     | MMVQ_MOE_BIAS_I) - (MMVQ_MOE_BIAS_F + 32.0f);
            } else {
                x.s[i] = __uint_as_float((s & 0x3F0000u) | MMVQ_MOE_BIAS_I) - (MMVQ_MOE_BIAS_F + 32.0f*65536.0f);
            }
            x.c[i] = x.s[i]*-MMVQ_MOE_BIAS_F;
        }
        x.d = mmvq_few_h2f(sh_q ? w[13] >> 16 : w[13] & 0xFFFFu);
    }

    static __device__ __forceinline__ float dot(const vals_x & x, const vals_y & y) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int si = y.b[i];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                si = moe64_dp4a(x.q[i][n], y.u[i][n], si);
            }
            s = fmaf(y.d[i], fmaf(__int_as_float(si), x.s[i], x.c[i]), s);
        }
        return x.d*s;
    }
};

// y: the blocks of 32 values of a row, ib and k: place of the thread in a row
template <typename Q>
static __device__ __forceinline__ void moe64_load_y(const block_q8_1 * y, const int ib, const int k, typename Q::vals_y & v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_q8_1 * b = y + ib*8 + (k/2)*4 + i;
        const int * qs = (const int *) b->qs + 4*(k%2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            v.u[i][n] = qs[n];
        }
        v.d[i] = mmvq_few_h2f(*(const uint16_t *) &b->ds);
    }
    v.finish();
}

// results of zero for the experts that are not here
template <typename T, typename mask_t>
static __device__ __forceinline__ void moe64_zeros(const mmvq_moe_args & a, const mask_t m_zero) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < mmvq_moe_popc(m_zero)*a.nrows; i += gridDim.x*blockDim.x) {
        mask_t m = m_zero;
        for (int k = i/a.nrows; k > 0; --k) {
            m &= m - 1;
        }
        const int p = mmvq_moe_ffs(m) - 1;
        ((T *) a.dst)[(p % MMVQ_MOE_SLOTS)*a.stride_slot_dst + (p/MMVQ_MOE_SLOTS)*a.stride_token_dst + i % a.nrows] = ggml_cuda_cast<T>(0.0f);
    }
}

// n sums over 2*bit lanes like mmvf_few_reduce, the last n - n_used ones are not needed
template <int n, int n_used, int bit>
static __device__ __forceinline__ void moe64_reduce(float * v, const int lane) {
    if constexpr (bit > 0) {
        if constexpr (n == 1) {
            v[0] += __shfl_xor_sync(0xffffffff, v[0], bit);
            moe64_reduce<1, 1, bit/2>(v, lane);
        } else {
            const bool hi = lane & bit;
#pragma unroll
            for (int i = 0; i < n/2; ++i) {
                if (2*i < n_used) {
                    const float even = v[2*i];
                    const float odd  = 2*i + 1 < n_used ? v[2*i + 1] : 0.0f;
                    v[i] = (hi ? odd : even) + __shfl_xor_sync(0xffffffff, hi ? even : odd, bit);
                }
            }
            moe64_reduce<n/2, (n_used + 1)/2, bit/2>(v, lane);
        }
    }
}

// ncols: 512 or 2048 values per row, fused: the results are up*silu(gate), nm: tokens that share a read, ng: groups of 4 tokens in the batch
// The loop over the rows has no branches: there is one for each number of tokens that share an expert. A skipped part of the code costs more than its work.
template <ggml_type type, int ncols, bool fused, int nm, int nr, typename T, int ng = 1>
__launch_bounds__(MMVQ_MOE_THREADS, 1)
static __global__ void mul_mat_vec_q_moe64(const mmvq_moe_args a) {
    typedef moe64_type<type> Q;
    constexpr int nblocks    = ncols/QK_K;
    constexpr int lanes      = 4*nblocks;            // threads that share a row
    constexpr int rpu        = nr*(WARP_SIZE/lanes); // rows of a unit of work
    constexpr int nx         = fused ? 2 : 1;
    constexpr int nv         = nr*nx;                // sums per token
    constexpr int stride_row = nblocks*Q::size;

    const int lane = threadIdx.x % WARP_SIZE;
    // the work per row depends on the number of tokens: the warps of a block have rows of different experts
    const int warp = fused ? threadIdx.x/WARP_SIZE*gridDim.x + blockIdx.x : blockIdx.x*MMVQ_MOE_WARPS + threadIdx.x/WARP_SIZE;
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
    int    x_id[2];
    mask_t x_pairs[2];
    find(unit0/upi,     x_id[0], x_pairs[0]);
    find(unit0/upi + 1, x_id[1], x_pairs[1]);

    const Q q(il/4, il%4);
    uint32_t w[nr][nx][Q::nw];
    const char * p[nx]; // rows that are requested next
    const auto place = [&](const int x, const int i, const int unit) {
        return a.x[x] + x_id[i]*a.stride_matrix + (size_t) (unit*rpu + row_lane)*stride_row;
    };
    int unit = unit0 % upi; // in the item
#pragma unroll
    for (int x = 0; x < nx; ++x) {
        p[x] = place(x, 0, unit);
    }
    if (n_mine > 0) {
#pragma unroll
        for (int i = 0; i < nr*nx; ++i) {
            q.load(p[i%nx], (i/nx)*stride_row, w[i/nx][i%nx]);
        }
    }

    moe64_zeros<T>(a, m_zero);

    int left = n_mine;
    for (int i_item = 0; i_item < 2 && left > 0; ++i_item) {
        const int n_here = min(left, upi - unit);
        left -= n_here;

        typename Q::vals_y y[nm];
        T * dst[nm];
        mask_t    pairs   = x_pairs[i_item];
        const int n_pairs = min(mmvq_moe_popc(pairs), nm);
#pragma unroll
        for (int j = 0; j < nm; ++j) {
            if (j < n_pairs) {
                const int b     = mmvq_moe_ffs(pairs) - 1;
                const int slot  = b % MMVQ_MOE_SLOTS;
                const int token = b / MMVQ_MOE_SLOTS;
                pairs &= pairs - 1;
                dst[j] = (T *) a.dst + slot*a.stride_slot_dst + token*a.stride_token_dst;
                moe64_load_y<Q>(a.y + slot*a.stride_slot_y + token*a.stride_token_y, il/4, il%4, y[j]);
            }
        }

        // the rows after those of this item. At the end the same ones again, that costs less than a branch
        const char * p_end[nx];
#pragma unroll
        for (int x = 0; x < nx; ++x) {
            p_end[x] = left > 0 ? place(x, 1, 0) : p[x] + (size_t) (n_here - 1)*rpu*stride_row;
        }

        const auto rows = [&](auto np) MOE64_INLINE_LAMBDA {
            constexpr int n_used = decltype(np)::value*nv;                  // sums
            constexpr int n_all  = decltype(np)::value == 3 ? 4*nv : n_used;
            constexpr int n_rest = n_all > lanes ? n_all/lanes : 1;          // sums that a lane has at the end
            // the first bit of the number of a sum is that of the biggest distance of lanes
            const int k = mmvf_few_sum_of(n_all/n_rest, lane, lanes/2);
            T *  out[n_rest];
            bool mine[n_rest];
#pragma unroll
            for (int i = 0; i < n_rest; ++i) {
                const int kk = k + i*lanes;
                T * d = dst[0];
#pragma unroll
                for (int j = 1; j < decltype(np)::value; ++j) {
                    d = kk/nv == j ? dst[j] : d;
                }
                out[i]  = d + unit*rpu + row_lane + (kk % nv)/nx;
                mine[i] = kk < n_used && kk % nx == 0 && il % (lanes/(n_all/n_rest)) == 0;
            }

            int n = n_here;
            do {
                const bool last = n == 1;
#pragma unroll
                for (int x = 0; x < nx; ++x) {
                    p[x] = last ? p_end[x] : p[x] + rpu*stride_row;
                }
                float s[n_all];
#pragma unroll
                for (int i = 0; i < nv; ++i) {
                    typename Q::vals_x v;
                    q.decode(w[i/nx][i%nx], v);
                    // the next rows are on their way while the sums are added
                    q.load(p[i%nx], (i/nx)*stride_row, w[i/nx][i%nx]);
#pragma unroll
                    for (int j = 0; j < decltype(np)::value; ++j) {
                        s[j*nv + i] = Q::dot(v, y[j]);
                    }
                }
                moe64_reduce<n_all, n_used, lanes/2>(s, lane);
#pragma unroll
                for (int i = 0; i < n_rest; ++i) {
                    float r = s[i];
                    if constexpr (fused) {
                        r *= ggml_cuda_op_silu_single(__shfl_xor_sync(0xffffffff, r, lanes/2)); // the gate
                    }
                    if (mine[i]) {
                        *out[i] = ggml_cuda_cast<T>(r);
                    }
                    out[i] += rpu;
                }
            } while (--n > 0);
        };
        if (n_pairs == 1) {
            rows(std::integral_constant<int, 1>{});
        } else if constexpr (nm > 1) {
            if (n_pairs == 2) {
                rows(std::integral_constant<int, 2>{});
            } else if constexpr (nm > 2) {
                if (n_pairs == 3) {
                    rows(std::integral_constant<int, 3>{});
                } else {
                    rows(std::integral_constant<int, 4>{});
                }
            }
        }
        unit = 0;
    }
}

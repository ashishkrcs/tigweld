#include "common-context.cuh"
#include "fattn-common.cuh"
#include "fattn-long.cuh"

#include <algorithm>

// A block works on both K/V heads for the same cells, for a group of T tokens. A warp has one K/V head and C tokens, so 16*C columns of Q.
// The blocks of a group share its cells, each block has its own softmax reference, flash_attn_long_combine adds their parts.
// K stays in 4 bits in shared memory, V is FP16 there. The 16 data bytes of a Q4_0 block stay at their place modulo 16 of the row, so nothing has to be shifted:
// byte q of the data of block i of a row is at (q + 2*i + 2) % 16. The bytes of Q get the same order, and the sums are put in order at the end.
template<int T, int C>
struct fattn_long {
    static_assert(T % C == 0, "bad shape");
    static constexpr int WH     = T/C;      // warps per K/V head
    static constexpr int W      = 2*WH;
    static constexpr int NIT    = 4*W;      // cells per iteration: a warp loads 4 rows of K and 4 rows of V
    static constexpr int NG     = NIT/8;    // steps of 8 cells
    static constexpr int KROW   = 80;       // 64 bytes for the values of a cell and a head, 16 bytes for scales
    static constexpr int VROW   = 256;
    static constexpr int KHEAD  = NIT*KROW + 64; // the lanes of a store use other banks for each head
    static constexpr int VHEAD  = NIT*VROW;
    static constexpr int BUF    = 2*KHEAD + 2*VHEAD;
    static constexpr int QROW   = 144;      // a column of Q while the block starts
    static constexpr int SHARED = 2*T*16*QROW > 2*BUF ? 2*T*16*QROW : 2*BUF;
    static constexpr int NCOL   = 32*T;
    static constexpr int CELL   = 144;      // bytes of a row of K or V
    static constexpr int NFLUSH = 1024/NIT; // iterations until the FP16 sums move. The weights are below 1, so values of V up to 64 cannot overflow
    static constexpr int NMOVE  = 32;       // FP16 pairs that move at a time
    static constexpr int SHIFT  = 8;        // the moved sums have a factor of 2^-8
    static constexpr int CELLS  = 65536;    // of a block. With more of them the FP16 sums lose weak cells
    static_assert(NIT % 8 == 0, "bad shape");
};

// addr is an offset in shared memory: without .shared it would be taken as a generic address
static __device__ __forceinline__ void fal_ldsm(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ void fal_ldsm_t(uint32_t (&x)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

static __device__ __forceinline__ uint32_t fal_h2u(const half2 x) { return *((const uint32_t *) &x); }
static __device__ __forceinline__ half2    fal_u2h(const uint32_t x) { return *((const half2 *) &x); }

// blockIdx.y: group of T tokens, blockIdx.x: part of the cells
template<int T, int C>
static __global__ void flash_attn_long(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const int32_t * __restrict__ lens,
        uint4 * __restrict__ tmp, float2 * __restrict__ meta,
        const float scale, const int n_kv, const int nt, const int stride_Q1, const int stride_Q2) {
#ifdef TURING_MMA_AVAILABLE
    using P = fattn_long<T, C>;
    constexpr int NIT = P::NIT, NG = P::NG, KROW = P::KROW, VROW = P::VROW, KHEAD = P::KHEAD, VHEAD = P::VHEAD, BUF = P::BUF;
    extern __shared__ __align__(16) char smem[];
    const uint32_t smem32 = __cvta_generic_to_shared(smem);

    const int t  = threadIdx.x;
    const int w  = threadIdx.y;
    const int h  = w/P::WH;
    const int jg = blockIdx.y*T;
    const int jw = (w % P::WH)*C;
    const int j0 = jg + jw;

    const int64_t blk = int64_t(blockIdx.y)*gridDim.x + blockIdx.x;
    tmp  += blk*P::NCOL*16;
    meta += int64_t(jg)*32*gridDim.x + blockIdx.x;

    int len_max = lens ? 0 : n_kv;
    if (lens) {
#pragma unroll 1
        for (int j = jg; j < min(jg + T, nt); ++j) {
            len_max = max(len_max, lens[j]);
        }
        len_max = min(len_max, n_kv);
    }
    int len[C];
    int len_min = n_kv;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        len[c]  = lens ? min(lens[min(j0 + c, nt - 1)], n_kv) : n_kv;
        len_min = min(len_min, len[c]);
    }

    const int n_it = (len_max + NIT - 1)/NIT;
    const int i0 = int64_t(n_it)*blockIdx.x/gridDim.x;
    const int i1 = int64_t(n_it)*(blockIdx.x + 1)/gridDim.x;

    if (i0 == i1) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int col = (jw + c)*32 + 16*h;
            if (t < 16) {
                meta[(col + t)*gridDim.x] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tmp[col*16 + 8*t + l] = make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    // Q as INT8, each column with its own scale
    uint32_t q8[C][2][2][4]; // group of 16 columns, half of it, dims 0-15 or 16-31 of a block, block
    float    qs[C][2] = {};
    {
        const int b = t/8;
        const int i = 4*h + b;
        const int o_q = 32*b + 16*((t/4) % 2);
        const int o_0 = o_q + 2*((2*(t % 4) + 0 + i + 1) % 8);
        const int o_1 = o_q + 2*((2*(t % 4) + 1 + i + 1) % 8);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float * src = Q + 16*h*stride_Q2 + min(j0 + c, nt - 1)*stride_Q1 + 4*t;
#pragma unroll 4
            for (int x = 0; x < 16; ++x) {
                const float4 v = *((const float4 *) (src + x*stride_Q2));
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
                }
                const float mul = amax > 0.0f ? 127.0f/amax : 0.0f;
                const auto  i8  = [&](const float y) { return uint32_t(__float2int_rn(mul*y)) & 0xFF; };
                char * row = smem + ((w*C + c)*16 + x)*P::QROW;
                *((uint16_t *) (row + o_0)) = i8(v.x) | (i8(v.y) << 8);
                *((uint16_t *) (row + o_1)) = i8(v.z) | (i8(v.w) << 8);
                // the scales of K are used with a factor of 2^-112, its values with a factor of 16. Base 2 for the softmax.
                const float col_scale = amax*scale*(1.4426950408889634f*5.192296858534828e33f/(127.0f*16.0f));
                qs[c][0] = x == t/4     ? col_scale : qs[c][0];
                qs[c][1] = x == t/4 + 8 ? col_scale : qs[c][1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    fal_ldsm(q8[c][half][o], smem32 + ((w*C + c)*16 + 8*half + t % 8)*P::QROW + 32*(t/8) + 16*o);
                }
            }
        }
        __syncthreads();
    }

    // loads and stores of K and V: thread = block i of the row and cell of the unit
    const int      ui   = t % 8;
    const uint32_t m0   = (0 > ui ? 0x0000FFFF : 0) | (1 > ui ? 0xFFFF0000 : 0); // bytes of the first 16-byte word
    const uint32_t m1   = (2 > ui ? 0x0000FFFF : 0) | (3 > ui ? 0xFFFF0000 : 0);
    const uint32_t m2   = (4 > ui ? 0x0000FFFF : 0) | (5 > ui ? 0xFFFF0000 : 0);
    const uint32_t m3   = (6 > ui ? 0x0000FFFF : 0) | (7 > ui ? 0xFFFF0000 : 0);
    const uint32_t selh = ui % 2 ? 0x4432 : 0x4410;
    const int o_k   = (ui/4)*KHEAD + (4*w + t/8)*KROW + 16*(ui % 4);
    const int o_pad = (ui/4)*KHEAD + (4*w + ((t/8) & 2))*KROW + 64 + 4*(ui % 4) + 2*((t/8) % 2);
    // V: word l of block b of a cell is at 16*((4*l + b) ^ z) of its row, z = row ^ 4*head: the 8 rows of a matrix must be in different banks, else a load takes 8 times as long
    const int zs    = ((4*w + t/8) % 8) ^ (ui & 4);
    const int o_v   = 2*KHEAD + (ui/4)*VHEAD + (4*w + t/8)*VROW + 16*((ui % 4) ^ (zs & 3));
    const int o_v2[2] = { o_v + 64*(zs >> 2), o_v - 64*(zs >> 2) };
    K += 16*ui;
    V += 16*ui;

    // constants that the compiler does not know: it would load them again and again
    const uint32_t zero   = uint32_t(n_it) >> 30;
    const uint32_t c_high = 0xF0F0F0F0 + zero;
    const uint32_t c_mant = 0x03C003C0 + zero;

    uint4 words[2][2];
    const auto load = [&](const int it) {
        const int64_t o = int64_t(min(it*NIT + 4*w + t/8, n_kv - 1))*P::CELL; // the last iteration can have cells after the end, they are not visible
        words[0][0] = ((const uint4 *) (K + o))[0];
        words[0][1] = ((const uint4 *) (K + o))[1];
        words[1][0] = ((const uint4 *) (V + o))[0];
        words[1][1] = ((const uint4 *) (V + o))[1];
    };
    const auto store = [&](const int buf) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 a = words[u][0];
            const uint4 b = words[u][1];
            const uint32_t x[4] = { (a.x & m0) | (b.x & ~m0), (a.y & m1) | (b.y & ~m1), (a.z & m2) | (b.z & ~m2), (a.w & m3) | (b.w & ~m3) };
            const uint32_t d32 = ui & 4 ? (ui & 2 ? a.w : a.z) : (ui & 2 ? a.y : a.x);
            const uint32_t d16 = __byte_perm(d32, 0, selh);
            if (u == 0) {
                *((uint4 *) (smem + buf*BUF + o_k)) = make_uint4(x[0], x[1], x[2], x[3]);
                *((uint16_t *) (smem + buf*BUF + o_pad)) = d16;
            } else {
                // 4 bits in the mantissa of 16.0, one matrix row of 8 values for each word
                const half2 d = fal_u2h(__byte_perm(d16, 0, 0x1010));
                const half2 m = __hmul2(d, make_half2(-24.0f, -24.0f));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const half2 y0 = __hfma2(fal_u2h(((x[l] << 6) & c_mant) | 0x4C004C00), d, m);
                    const half2 y1 = __hfma2(fal_u2h(((x[l] >> 2) & c_mant) | 0x4C004C00), d, m);
                    const half2 y2 = __hfma2(fal_u2h(((x[l] << 2) & c_mant) | 0x4C004C00), d, m);
                    const half2 y3 = __hfma2(fal_u2h(((x[l] >> 6) & c_mant) | 0x4C004C00), d, m);
                    *((uint4 *) (smem + buf*BUF + o_v2[l % 2] + 64*l)) = make_uint4(fal_h2u(y0), fal_h2u(y1), fal_h2u(y2), fal_h2u(y3));
                }
            }
        }
    };

    uint32_t acc[C][4][4][2]; // group, word of the data of a block, block, half of the group: half2 for two values
#pragma unroll
    for (int l = 0; l < C*32; ++l) {
        (&acc[0][0][0][0])[l] = 0;
    }
    volatile uint32_t sums[C*32];
    float nref_sums[C][2];
    bool  has_sums = false;
    constexpr float shift = 1.0f/(1 << P::SHIFT);

    float    nref[C][2], sum[C][2]; // -reference of the scores in base 2, sum of the weights
    uint32_t a[C][2];               // weights of 8 cells
#pragma unroll
    for (int l = 0; l < 2*C; ++l) {
        (&nref[0][0])[l] = 0.0f;
        (&sum[0][0])[l]  = 0.0f;
        (&a[0][0])[l]    = 0;
    }
    uint32_t v[4][4]; // word, block: half2 for two cells
#pragma unroll
    for (int l = 0; l < 16; ++l) {
        (&v[0][0])[l] = 0;
    }

    // 1.5*2^23 as FP32: an integer added to it is added to the number. Two of them, for a pair of registers.
    const int start0 = 0x4B400000 + int(uint32_t(n_it) >> 31);
    const int start1 = 0x4B400000 + int(zero);

    const int      zl  = (t % 8) ^ (4*h);
    const uint32_t a_v = smem32 + 2*KHEAD + h*VHEAD + (t % 8)*VROW + 16*((t/8) ^ (zl & 3));
    const uint32_t a_v2[2] = { a_v + 64*(zl >> 2), a_v - 64*(zl >> 2) };
    const auto load_v = [&](const uint32_t o) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            fal_ldsm_t(v[b], a_v2[b % 2] + o + 64*b);
        }
    };
    const auto product_v = [&](const int b) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
                    : "+r"(acc[c][b][l][0]), "+r"(acc[c][b][l][1]) : "r"(a[c][0]), "r"(a[c][1]), "r"(v[b][l]));
            }
        }
    };
    const uint32_t a_k = smem32 + h*KHEAD + (t % 8)*KROW + 16*(t/8);
    const int      a_s = h*KHEAD + 2*(t % 4)*KROW + 64;

    // cells after the first 8 of the block that all tokens of the warp see
    const uint32_t n_fast = max(0, len_min - 7 - (i0*NIT + 8));

    load(i0);
    store(0);
    load(min(i0 + 1, i1 - 1));
    __syncthreads();

    // the loop over the cells must stay small: a quarter of an SM has an instruction cache of 16 KB
    for (int it = i0; it < i1; ++it) {
        const int buf = (it - i0) & 1;
        store(buf ^ 1);
        load(min(it + 2, i1 - 1));

#pragma unroll 1
        for (int gr = 0; gr < NG; ++gr) {
            uint32_t k[4];
            fal_ldsm(k, a_k + buf*BUF + gr*8*KROW);
            const uint4 s = *((const uint4 *) (smem + a_s + buf*BUF + gr*8*KROW));
            // the V product of 8 cells comes one step after their K product
            product_v(0);
            product_v(1);
            const uint32_t ss[4] = { s.x, s.y, s.z, s.w };
            float d[4][2];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                d[b][0] = __int_as_float((int(ss[b] << 16) >> 3) & 0x8FFFE000);
                d[b][1] = __int_as_float((int(ss[b])       >> 3) & 0x8FFFE000);
            }
            const float off[2] = { (d[0][0] + d[1][0] + d[2][0] + d[3][0])*-12582912.0f, (d[0][1] + d[1][1] + d[2][1] + d[3][1])*-12582912.0f };

            float x[C][2][2];
#pragma unroll
            for (int l = 0; l < 4*C; ++l) {
                (&x[0][0][0])[l] = off[l % 2];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t k0 = ((k[b] << 4) ^ 0x80808080) & c_high;
                const uint32_t k1 = ( k[b]       ^ 0x80808080) & c_high;
                int y[C][2][2];
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
                        : "=r"(y[l/2][l % 2][0]), "=r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][0][b]), "r"(k0), "r"(start0), "r"(start1));
                }
#pragma unroll
                for (int l = 0; l < 2*C; ++l) {
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                        : "+r"(y[l/2][l % 2][0]), "+r"(y[l/2][l % 2][1]) : "r"(q8[l/2][l % 2][1][b]), "r"(k1));
                }
#pragma unroll
                for (int l = 0; l < 4*C; ++l) {
                    (&x[0][0][0])[l] += d[b][l % 2]*__int_as_float((&y[0][0][0])[l]);
                }
            }
            // a sign bit is 0: a score is over the reference
            uint32_t neg = 0x80000000;
#pragma unroll
            for (int l = 0; l < 4*C; ++l) {
                float & u = (&x[0][0][0])[l];
                u = u*qs[l/4][(l/2) % 2] + nref[l/4][(l/2) % 2];
                neg &= __float_as_uint(u);
            }

            const uint32_t rel = (it - i0)*NIT + 8*gr - 8;
            if (__any_sync(0xFFFFFFFF, neg == 0 || rel >= n_fast)) {
                const int  cell  = it*NIT + 8*gr;
                const bool first = int(rel) < 0;
#pragma unroll
                for (int c = 0; c < C; ++c) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        float (&u)[2] = x[c][half];
                        u[0] = cell + 2*(t % 4) + 0 < len[c] ? u[0] : -FLT_MAX/4;
                        u[1] = cell + 2*(t % 4) + 1 < len[c] ? u[1] : -FLT_MAX/4;
                        // new reference with room for weights 8 times as large
                        float m = fmaxf(u[0], u[1]);
                        m = fmaxf(m, ggml_cuda_shfl_xor(m, 1, WARP_SIZE));
                        m = fmaxf(m, ggml_cuda_shfl_xor(m, 2, WARP_SIZE));
                        const bool  upd = (m >= 0.0f || first) && m > -1e30f;
                        const float add = upd ? -(ceilf(m) + 3.0f) : 0.0f;
                        const float f   = first ? 0.0f : exp2f(add);
                        nref[c][half] += add;
                        u[0] += add;
                        u[1] += add;
                        sum[c][half] *= f;
                        const half2 f2 = make_half2(f, f);
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            uint32_t & z = acc[c][l/4][l % 4][half];
                            z = fal_h2u(__hmul2(fal_u2h(z), f2));
                        }
                        a[c][half] = fal_h2u(__hmul2(fal_u2h(a[c][half]), f2));
                    }
                }
            }

            uint32_t an[C][2];
#pragma unroll
            for (int l = 0; l < 2*C; ++l) {
                float p0, p1;
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p0) : "f"(x[l/2][l % 2][0]));
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p1) : "f"(x[l/2][l % 2][1]));
                sum[l/2][l % 2] += p0;
                sum[l/2][l % 2] += p1;
                an[l/2][l % 2] = fal_h2u(make_half2(p0, p1));
            }
            product_v(2);
            product_v(3);
#pragma unroll
            for (int l = 0; l < 2*C; ++l) {
                a[l/2][l % 2] = an[l/2][l % 2];
            }
            load_v(buf*BUF + gr*8*VROW);
        }

        if ((it - i0) % P::NFLUSH == P::NFLUSH - 1) {
            half2 f2[2*C];
#pragma unroll
            for (int l = 0; l < 2*C; ++l) {
                const float f = has_sums ? exp2f(nref[l/2][l % 2] - nref_sums[l/2][l % 2]) : 0.0f;
                f2[l] = make_half2(f, f);
                nref_sums[l/2][l % 2] = nref[l/2][l % 2];
            }
#pragma unroll
            for (int l0 = 0; l0 < C*32; l0 += P::NMOVE) {
                // all reads before the first use, each of them takes hundreds of clocks
                uint32_t s[P::NMOVE];
#pragma unroll
                for (int l = 0; l < P::NMOVE; ++l) {
                    s[l] = 0;
                }
                if (has_sums) {
#pragma unroll
                    for (int l = 0; l < P::NMOVE; ++l) {
                        s[l] = sums[l0 + l];
                    }
                }
#pragma unroll
                for (int l = 0; l < P::NMOVE; ++l) {
                    const int m = l0 + l;
                    uint32_t & z = acc[m/32][(m/8) % 4][(m/2) % 4][m % 2];
                    s[l] = fal_h2u(__hfma2(fal_u2h(s[l]), f2[2*(m/32) + m % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
                    z = 0;
                }
#pragma unroll
                for (int l = 0; l < P::NMOVE; ++l) {
                    sums[l0 + l] = s[l];
                }
            }
            has_sums = true;
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        product_v(b);
    }
    if (has_sums) {
        half2 f2[2*C];
#pragma unroll
        for (int l = 0; l < 2*C; ++l) {
            const float f = exp2f(nref[l/2][l % 2] - nref_sums[l/2][l % 2]);
            f2[l] = make_half2(f, f);
        }
        uint32_t s[C*32];
#pragma unroll
        for (int l = 0; l < C*32; ++l) {
            s[l] = sums[l];
        }
#pragma unroll
        for (int l = 0; l < C*32; ++l) {
            uint32_t & z = acc[l/32][(l/8) % 4][(l/2) % 4][l % 2];
            z = fal_h2u(__hfma2(fal_u2h(s[l]), f2[2*(l/32) + l % 2], __hmul2(fal_u2h(z), make_half2(shift, shift))));
        }
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (jw + c)*32 + 16*h + 8*half + t/4;
            float x = sum[c][half];
            x += ggml_cuda_shfl_xor(x, 1, WARP_SIZE);
            x += ggml_cuda_shfl_xor(x, 2, WARP_SIZE);
            if (t % 4 == 0) {
                meta[col*gridDim.x] = has_sums ? make_float2(P::SHIFT - nref[c][half], shift*x) : make_float2(-nref[c][half], x);
            }
            uint4 * dst = tmp + col*16 + t % 4;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                dst[4*b] = make_uint4(acc[c][0][b][half], acc[c][1][b][half], acc[c][2][b][half], acc[c][3][b][half]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, lens, tmp, meta, scale, n_kv, nt, stride_Q1, stride_Q2);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

// adds the parts of a group of blocks for two columns
static __global__ void flash_attn_long_combine(const uint4 * __restrict__ tmp, const float2 * __restrict__ meta, float2 * __restrict__ dst, const int n_parts, const int ncol) {
    extern __shared__ float f[];
    const int t    = threadIdx.x % 16;
    const int side = threadIdx.x/16;
    const int col  = 2*blockIdx.x + side;
    meta += int64_t(col)*n_parts;

    float ref = -FLT_MAX;
    for (int s = t; s < n_parts; s += 16) {
        const float2 m = meta[s];
        ref = m.y > 0.0f ? fmaxf(ref, m.x) : ref;
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset /= 2) {
        ref = fmaxf(ref, ggml_cuda_shfl_xor(ref, offset, WARP_SIZE));
    }
    float total = 0.0f;
    for (int s = t; s < n_parts; s += 16) {
        const float2 m = meta[s];
        const float  x = m.y > 0.0f ? exp2f(m.x - ref) : 0.0f;
        total += x*m.y;
        f[side*n_parts + s] = x;
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset /= 2) {
        total += ggml_cuda_shfl_xor(total, offset, WARP_SIZE);
    }
    __syncthreads();

    float y[8] = {};
    const auto add = [&](const uint4 v, const float x) {
        const uint32_t vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float2 z = __half22float2(fal_u2h(vv[l]));
            y[2*l + 0] += x*z.x;
            y[2*l + 1] += x*z.y;
        }
    };
    const int64_t stride = int64_t(ncol)*16;
    tmp += int64_t(col/ncol)*n_parts*stride + (col % ncol)*16 + t;
    constexpr int NS = 6;
    int s = 0;
    for (; s + NS <= n_parts; s += NS) {
        uint4 v[NS];
#pragma unroll
        for (int l = 0; l < NS; ++l) {
            v[l] = tmp[(s + l)*stride];
        }
#pragma unroll
        for (int l = 0; l < NS; ++l) {
            add(v[l], f[side*n_parts + s + l]);
        }
    }
    for (; s < n_parts; ++s) {
        add(tmp[s*stride], f[side*n_parts + s]);
    }

    const float mul = total > 0.0f ? 1.0f/total : 0.0f;
    const int   b   = t/4;
    const int   i   = 4*((col % 32)/16) + b;
    float     * out = (float *) dst + int64_t(col)*128 + 32*b + 16*((t % 4)/2) + t % 2;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        out[2*((l - i - 1) & 7)] = mul*y[l];
    }
}

template<int T, int C>
static void ggml_cuda_flash_attn_long(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using P = fattn_long<T, C>;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const auto kernel = flash_attn_long<T, C>;
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};
    if (per_sm[ctx.device] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SHARED));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[ctx.device], kernel, 32*P::W, P::SHARED));
        GGML_ASSERT(per_sm[ctx.device] > 0);
    }
    const int n_blocks   = nsm*per_sm[ctx.device]; // that run at the same time
    const int max_groups = std::clamp<int64_t>(int64_t(n_blocks)*P::CELLS/K->ne[1], 1, n_blocks);

    ggml_cuda_pool_alloc<uint4>  tmp(ctx.pool(), size_t(n_blocks)*P::NCOL*16);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), size_t(n_blocks)*P::NCOL);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    const int nt = Q->ne[1];
    const int stride_Q1 = Q->nb[1]/sizeof(float);
    const int stride_Q2 = Q->nb[2]/sizeof(float);
    int n_groups = 0;
    for (int j = 0; j < nt; j += n_groups*T) {
        // each launch has work for all blocks, and its results fit in tmp
        n_groups = std::min((nt - j + T - 1)/T, max_groups);
        while (n_blocks % n_groups != 0) {
            --n_groups;
        }
        const int n_parts = std::min<int64_t>(n_blocks/n_groups, (K->ne[1] + P::NIT - 1)/P::NIT);
        const int n_cols  = std::min(n_groups*T, nt - j)*32;

        ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(n_parts, n_groups, 1), dim3(32, P::W, 1), P::SHARED, stream),
            (const float *) Q->data + int64_t(j)*stride_Q1, (const char *) K->data, (const char *) V->data, mask ? (const int32_t *) mask->data + j : nullptr,
            tmp.ptr, meta.ptr, scale, int(K->ne[1]), nt - j, stride_Q1, stride_Q2);
        ggml_cuda_kernel_launch(flash_attn_long_combine, ggml_cuda_kernel_launch_params(dim3(n_cols/2, 1, 1), dim3(32, 1, 1), 2*n_parts*sizeof(float), stream),
            tmp.ptr, meta.ptr, (float2 *) dst->data + int64_t(j)*32*64, n_parts, int(P::NCOL));
    }
}

bool ggml_cuda_flash_attn_ext_long_supported(const int device, const ggml_tensor * dst) {
    static const int64_t min_cells = getenv("TIGWELD_FATTN_LONG") ? atoll(getenv("TIGWELD_FATTN_LONG")) : 0;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (min_cells <= 0 || K->ne[1] < min_cells || !GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_TURING) {
        return false;
    }
    const auto both_heads_in_a_row = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q4_0 && t->ne[0] == 128 && t->ne[2] == 2 && t->ne[3] == 1 && t->nb[1] == fattn_long<8, 2>::CELL && t->nb[2] == fattn_long<8, 2>::CELL/2 && t->view_offs % 16 == 0;
    };
    return Q->ne[0] == 128 && Q->ne[2] == 32 && Q->ne[3] == 1 && both_heads_in_a_row(K) && both_heads_in_a_row(V) && K->ne[1] <= INT_MAX/2 &&
        (!mask || mask->type == GGML_TYPE_I32) && !dst->src[4] && !dst->src[5] && !dst->src[6] && ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
}

void ggml_cuda_flash_attn_ext_long(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t nt = dst->src[0]->ne[1];
    if (nt <= 2) {
        ggml_cuda_flash_attn_long<2, 1>(ctx, dst);
    } else if (nt <= 4) {
        ggml_cuda_flash_attn_long<4, 2>(ctx, dst);
    } else if (nt <= 6) {
        ggml_cuda_flash_attn_long<6, 1>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_long<8, 2>(ctx, dst);
    }
}

#pragma once

// Gated DeltaNet for the large batches of a prompt: one block per head, the whole state of the head stays in registers.
// A warp owns 32 columns of the state in 4 groups of 8 lanes. Each lane of a group holds 16 rows of all 8 columns.
//
//   kv = S^T k;  delta = (v - g*kv)*beta;  S = g*S + k*delta;  out = S^T q * scale
//
// The state is kept as S = G*s, G is the product of the gates. Then the decay costs nothing and the dot product
// with the next k runs in the same loop as the update and the dot product with q: 3 FMA per element and token.

#include "pp-mm.cuh"

struct pp_gdn_args {
    const float *  q;      // rows before the norm: [128] at (head*s1 + token*s2)
    const float *  k;
    const float *  v;
    const float4 * pre;    // [n_heads, n_pend + n_tokens]: g, beta, factor of the k row, factor of the q row and of the result
    const int32_t * n_rep; // number of pending tokens, <= n_pend. Their rows in pre are the last ones before the new tokens
    const float *  s_in;   // [128 rows, 128 columns, n_heads]
    float *        s_out;
    float *        dst;    // [128, n_heads, n_tokens]
    const float *  pk;     // pending tokens that run first: k (after the norm) and v
    const float *  pv;
    int64_t        sq1, sq2, sv1, sv2, spk1, spk2, spv1, spv2;
    int            n_heads;
    int            n_kheads;
    int            n_tokens;
    int            n_pend;  // rows of pre before the new tokens
};

// each lane has the sums of its 16 rows for 8 columns, p[c] belongs to column c ^ l. Returns the full sum of column l
static __device__ __forceinline__ float pp_gdn_reduce(float * p) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
#pragma unroll
        for (int c = 0; c < o; ++c) {
            p[c] += __shfl_xor_sync(0xFFFFFFFFu, p[c + o], o);
        }
    }
    return p[0];
}

static __device__ __forceinline__ void pp_gdn_load_row(float * r, const float * row, const int l) {
    const float4 * p = (const float4 *) row + l;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 w = p[j*8];
        r[4*j + 0] = w.x;
        r[4*j + 1] = w.y;
        r[4*j + 2] = w.z;
        r[4*j + 3] = w.w;
    }
}

// tmode: see pp_touch
template <int tmode, bool pend>
__global__ void __launch_bounds__(128, 1) pp_gdn_kernel(const pp_gdn_args a) {
    const int lane = threadIdx.x;
    const int l    = lane & 7;
    const int h    = blockIdx.x;
    const int hk   = h % a.n_kheads;
    const int col0 = threadIdx.y*32 + (lane & ~7);

    const int np = pend ? *a.n_rep : 0;
    const int n  = np + a.n_tokens;

    const float * q  = a.q  + hk*a.sq1;
    const float * k  = a.k  + hk*a.sq1;
    const float * v  = a.v  + h*a.sv1;
    const float * pk = a.pk + hk*a.spk1;
    const float * pv = a.pv + h*a.spv1;

    auto row_k = [&](const int t) { return pend && t < np ? pk + t*a.spk2 : k + (t - np)*a.sq2; };
    auto row_v = [&](const int t) { return pend && t < np ? pv + t*a.spv2 : v + (t - np)*a.sv2; };
    auto row_q = [&](const int t) { return pend && t < np ? pk + t*a.spk2 : q + (t - np)*a.sq2; }; // pending tokens have no output

    // s[c][16 rows], column col0 + (c ^ l)
    float s[8][16];
    {
        const float * p = a.s_in + ((int64_t) h*128 + col0)*128;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            pp_gdn_load_row(s[c], p + (c ^ l)*128, l);
        }
    }

    float kr[16];
    pp_gdn_load_row(kr, row_k(0), l);

    float kv;
    {
        float p[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            p[c] = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                p[c] += s[c][j]*kr[j];
            }
        }
        kv = pp_gdn_reduce(p);
    }

    pp_touch<tmode> t_a, t_b;
    uint32_t acc = 0;

    float g_all = 1.0f;
    float * dst = a.dst + h*128 + col0 + l;
    const float4 * pre = a.pre + (a.n_pend - np)*a.n_heads + h;

    for (int t = 0; t < n; ++t) {
        const float4 pr = *pre;  // g, beta, factor of k, factor of the result
        const float  vt = row_v(t)[col0 + l];

        kv    *= pr.z;
        g_all *= pr.x;
        if (g_all < 1e-15f) {
            // put the gates into the state before the product leaves the range of a float
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s[c][j] *= g_all;
                }
            }
            kv   *= g_all;
            g_all = 1.0f;
        }
        const float dh = (vt*(1.0f/g_all) - kv)*pr.y*pr.z;

        float d[8];
        d[0] = dh;
#pragma unroll
        for (int c = 1; c < 8; ++c) {
            d[c] = __shfl_xor_sync(0xFFFFFFFFu, dh, c);
        }

        float qr[16];
        float kn[16];
        pp_gdn_load_row(qr, row_q(t), l);
        pp_gdn_load_row(kn, row_k(t + 1 < n ? t + 1 : t), l);

        if constexpr (tmode > 0) {
            const int ta = t + 3 < n ? t + 3 : n - 1;
            const int tb = t + 2 < n ? t + 2 : n - 1;
            t_a((const uint8_t *) (lane < 16 ? row_k(ta) + lane*8 : row_q(tb) + (lane - 16)*8), acc);
            t_b((const uint8_t *) (lane < 16 ? row_v(tb) + lane*8 : (const float *) (pre + (tb - t)*a.n_heads)), acc);
        }

        float pq[8];
        float pn[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            pq[c] = 0.0f;
            pn[c] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                s[c][j] += kr[j]*d[c];
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                pn[c] += s[c][j]*kn[j];
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                pq[c] += s[c][j]*qr[j];
            }
        }

        kv = pp_gdn_reduce(pn);
        const float out = pp_gdn_reduce(pq);

        if (!pend || t >= np) {
            *dst = out*(g_all*pr.w);
            dst += a.n_heads*128;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            kr[j] = kn[j];
        }
        pre += a.n_heads;
    }

    {
        float4 * p = (float4 *) (a.s_out + ((int64_t) h*128 + col0)*128) + l;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[(c ^ l)*32 + j*8] = make_float4(s[c][4*j + 0]*g_all, s[c][4*j + 1]*g_all, s[c][4*j + 2]*g_all, s[c][4*j + 3]*g_all);
            }
        }
    }
    // keeps the touch loads alive, stores a value that is already there
    if (tmode == 2 && acc == 0x9E3779B9u) {
        ((float4 *) (a.s_out + ((int64_t) h*128 + col0)*128) + l)[l*32] = make_float4(s[0][0]*g_all, s[0][1]*g_all, s[0][2]*g_all, s[0][3]*g_all);
    }
}

// what the kernel above needs per token and head: the gate, beta and the factors of the rows (rms_norm and scale of q and k)
struct pp_gdn_pre_args {
    const float * q;
    const float * k;
    const float * alpha;  // the gate is exp(softplus(alpha + dt)*a), beta the sigmoid of its logit. [head*sb1 + token*sb2]
    const float * beta;
    const float * dt;
    const float * a;
    const float * pgb;    // pending tokens: log gates, then betas: [head*spg1 + token*spg2], [head*spg1 + (n_pend + token)*spg2]
    const int32_t * n_rep;
    float4 *      pre;
    int64_t       sq1, sq2, sb1, sb2, spg1, spg2;
    float         eps;
    float         qk_scale;
    float         out_scale;
    int           n_heads;
    int           n_kheads;
    int           n_pend;
    // rs_replay: the first n_st tokens store k (after the norm), v, the log of the gate and beta: [head*st1 + token*st2]
    int           n_st;
    const float * v;
    int64_t       sv1, sv2;
    float *       st[4];
    int64_t       st1[4], st2[4];
};

// one block per token, one warp per head of q and k
__global__ void pp_gdn_pre_kernel(const pp_gdn_pre_args a) {
    const int lane = threadIdx.x;
    const int hk   = threadIdx.y;
    const int t    = (int) blockIdx.x - a.n_pend;

    if (t < 0) {
        const int h = hk*32 + lane;
        const int p = t + *a.n_rep;
        if (h < a.n_heads && p >= 0) {
            const float * gb = a.pgb + h*a.spg1;
            a.pre[blockIdx.x*a.n_heads + h] = make_float4(expf(gb[p*a.spg2]), gb[(a.n_pend + p)*a.spg2], 1.0f, 0.0f);
        }
        return;
    }

    const float4 q = ((const float4 *) (a.q + t*a.sq2 + hk*a.sq1))[lane];
    const float4 k = ((const float4 *) (a.k + t*a.sq2 + hk*a.sq1))[lane];
    float nq = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
    float nk = k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        nq += __shfl_xor_sync(0xFFFFFFFFu, nq, o);
        nk += __shfl_xor_sync(0xFFFFFFFFu, nk, o);
    }
    const float fk = rsqrtf(nk/128 + a.eps)*a.qk_scale;
    const float fq = rsqrtf(nq/128 + a.eps)*a.qk_scale*a.out_scale;

    const int h = lane*a.n_kheads + hk;
    if (h < a.n_heads) {
        const float x    = a.alpha[t*a.sb2 + h*a.sb1] + a.dt[h];
        const float g    = (x > 20.0f ? x : log1pf(expf(x)))*a.a[h];
        const float beta = 1.0f/(1.0f + expf(-a.beta[t*a.sb2 + h*a.sb1]));
        a.pre[blockIdx.x*a.n_heads + h] = make_float4(expf(g), beta, fk, fq);
        if (t < a.n_st) {
            a.st[2][t*a.st2[2] + h*a.st1[2]] = g;
            a.st[3][t*a.st2[3] + h*a.st1[3]] = beta;
        }
    }
    if (t < a.n_st) {
        ((float4 *) (a.st[0] + t*a.st2[0] + hk*a.st1[0]))[lane] = make_float4(k.x*fk, k.y*fk, k.z*fk, k.w*fk);
        for (int hv = hk; hv < a.n_heads; hv += a.n_kheads) {
            ((float4 *) (a.st[1] + t*a.st2[1] + hv*a.st1[1]))[lane] = ((const float4 *) (a.v + t*a.sv2 + hv*a.sv1))[lane];
        }
    }
}

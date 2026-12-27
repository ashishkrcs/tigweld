#pragma once

#include "common.cuh"
#include "common-math.cuh"
#include "mmvq-lane.cuh"

#include <cstdint>

// The experts of a MoE layer without a gate for a few tokens: for each token the sum over its experts of w*down(relu(c*tanh(up x/c))^2), in two kernels.
// up: a warp has 32 rows of an expert, their results are one group of 8-bit values for the next matmul.
// down: a block has the same rows of all experts, so it also has their sum.
// Experts with a negative id count as zero. Tokens with the same expert share the decoding of its weights.
// A lane reads whole blocks of 256 values, see mmvq-lane.cuh.

static constexpr int MOE_RELU_EMBD   = 768;
static constexpr int MOE_RELU_FF     = 4096;
static constexpr int MOE_RELU_PAIRS  = 64; // most pairs of a token and one of its experts
static constexpr int MOE_RELU_TOKENS = 6;
static constexpr int MOE_RELU_ROWS   = 32; // most rows of down that a block has

struct moe_relu_args {
    const char *  up;             // the experts one after the other
    const char *  down;
    const float * x;              // a row for each token
    const int *   ids;            // a row for each token
    const float * w;
    char *        h;              // what the second kernel gets: moe_relu_list, then MOE_RELU_STRIDE_H bytes for each pair
    float *       dst;
    size_t        stride_up;      // bytes of an expert
    size_t        stride_down;
    uint32_t      stride_x;
    uint32_t      stride_ids;
    uint32_t      stride_w;
    uint32_t      stride_dst;
    int           n_slots;        // experts of a token
    int           n_tokens;
    float         clamp;          // c, 0: no tanh
    int           order_up;       // see moe_relu_place
    int           order_down;
};

// the experts that are here, each with its pairs
struct __align__(16) moe_relu_list {
    int     n_experts;
    int     n_pairs;
    int     pad[2];
    int     id   [MOE_RELU_PAIRS];
    float   w    [MOE_RELU_PAIRS];     // of pair k
    uint8_t token[MOE_RELU_PAIRS];
    uint8_t first[MOE_RELU_PAIRS + 16]; // the pairs of expert e are first[e] to first[e + 1] - 1
};

// the 8-bit values and their scales
static constexpr int MOE_RELU_STRIDE_H = MOE_RELU_FF + MOE_RELU_FF/32*sizeof(float);

static constexpr size_t moe_relu_size_h(const int n_pairs) {
    return sizeof(moe_relu_list) + (size_t) n_pairs*MOE_RELU_STRIDE_H;
}

// the first operand has unsigned bytes
static __device__ __forceinline__ int moe_relu_dp4a_us(const uint32_t a, const uint32_t b, const int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// lane_type::order as a number
static constexpr int moe_relu_order(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return 1;
        case GGML_TYPE_IQ1_M:   return 2;
        case GGML_TYPE_IQ4_XS:  return 3;
        default:                return 0;
    }
}

// place of value i in a group of 32
static __device__ __forceinline__ int moe_relu_place(const int order, const int i) {
    switch (order) {
        case 1:  return (i & 24) + 2*(3 - (i & 3)) + ((i >> 2) & 1);
        case 2:  return (i & 24) + 2*(i & 3)       + ((i >> 2) & 1);
        case 3:  return 2*(i & 15) + (i >> 4);
        default: return i;
    }
}

// decoded weights of a block
struct moe_relu_block {
    uint32_t v[8][8];
    int      s[8][2];
};

// sum of the products of a block and the 8-bit values at y (in shared memory), without the scale of the block
// stride: number of the next 16 bytes of the same block, see moe_relu_down
template <typename T, bool y_unsigned, int stride>
static __device__ __forceinline__ float moe_relu_dot_unit(const uint32_t (&v)[8], const int (&s)[2], const uint32_t * y, const float dy) {
    const uint4 y0 = ((const uint4 *) y)[0];
    const uint4 y1 = ((const uint4 *) y)[stride];
    const uint32_t u[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
    int a = 0;
    int c = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int & t = T::split && m >= 4 ? c : a;
        t = y_unsigned ? moe_relu_dp4a_us(u[m], v[m], t) : ggml_cuda_dp4a((int) v[m], (int) u[m], t);
    }
    // all of this is exact but the product with dy
    float t = wide_i2f(a)*wide_i2f(s[0]);
    if constexpr (T::split) {
        t += wide_i2f(c)*wide_i2f(s[1]);
    }
    return t*dy;
}

template <typename T, bool y_unsigned, int stride = 1>
static __device__ __forceinline__ float moe_relu_dot(const uint32_t * w, const uint32_t * table, const uint32_t * y, const float * yd) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float4 d = *(const float4 *) (yd + i*stride);
        const float  dy[4] = { d.x, d.y, d.z, d.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t v[8];
            int      s[2];
            T::template unit<256>(w, 0, i + k, table, v, s);
            sum += moe_relu_dot_unit<T, y_unsigned, stride>(v, s, y + 8*(i + k)*stride, dy[k]);
        }
    }
    return sum;
}

template <typename T, bool y_unsigned, int stride = 1>
static __device__ __forceinline__ float moe_relu_dot(const moe_relu_block & b, const uint32_t * y, const float * yd) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float4 d = *(const float4 *) (yd + i*stride);
        const float  dy[4] = { d.x, d.y, d.z, d.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum += moe_relu_dot_unit<T, y_unsigned, stride>(b.v[i + k], b.s[i + k], y + 8*(i + k)*stride, dy[k]);
        }
    }
    return sum;
}

static __device__ __forceinline__ float moe_relu_max(float m) {
#pragma unroll
    for (int bit = 1; bit < WARP_SIZE; bit *= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, bit));
    }
    return m;
}

// id, same, list: shared memory. i: number of the thread in the block
static __device__ __forceinline__ void moe_relu_make_list(const moe_relu_args & a, const int i, int * ids, uint64_t * same, moe_relu_list & list) {
    const int n     = a.n_slots*a.n_tokens;
    const int token = i/a.n_slots;
    const int slot  = i - token*a.n_slots;
    int   id = -1;
    float w  = 0.0f;
    if (i < n) {
        id = a.ids[token*a.stride_ids + slot];
        w  = a.w  [token*a.stride_w   + slot];
        ids[i] = id;
    }
    __syncthreads();
    // the first pair of an expert has all of them
    uint64_t m = 0;
    if (id >= 0) {
        for (int j = 0; j < n; ++j) {
            m |= (uint64_t) (ids[j] == id) << j;
        }
    }
    const int k = __popcll(m & (((uint64_t) 1 << i%64) - 1));
    if (i < n) {
        same[i] = k == 0 ? m : 0;
    }
    __syncthreads();
    if (i < n) {
        const int lead = id >= 0 ? __ffsll(m) - 1 : i;
        int rank  = 0;
        int first = 0;
        for (int j = 0; j < lead; ++j) {
            const uint64_t t = same[j];
            rank  += t != 0;
            first += __popcll(t);
        }
        if (id >= 0) {
            if (k == 0) {
                list.id   [rank] = id;
                list.first[rank] = first;
            }
            list.w    [first + k] = w;
            list.token[first + k] = token;
        }
        if (i == n - 1) {
            const int ne = rank  + (id >= 0);
            const int np = first + __popcll(m);
            // the experts between the first pair of this one and the last pair
            int ne_all = ne;
            int np_all = np;
            for (int j = lead + 1; j < n; ++j) {
                const uint64_t t = same[j];
                ne_all += t != 0;
                np_all += __popcll(t);
            }
            list.n_experts = ne_all;
            list.n_pairs   = np_all;
            list.first[ne_all] = np_all;
        }
    }
    __syncthreads();
}

// one: there is one token
template <ggml_type type, bool one, int nwarps>
__launch_bounds__(32*nwarps, 1)
static __global__ void moe_relu_up(const moe_relu_args a) {
    typedef lane_type<type> T;
    constexpr int nq     = lane_units(T::bs, T::al);
    constexpr int nc     = MOE_RELU_EMBD/QK_K; // blocks of a row
    constexpr int groups = MOE_RELU_FF/32;     // of an expert
    constexpr int nt     = one ? 1 : MOE_RELU_TOKENS;

    __shared__ __align__(16) uint32_t xs[nt][MOE_RELU_EMBD/4];
    __shared__ __align__(16) float    xd[nt][MOE_RELU_EMBD/32];
    __shared__ __align__(16) uint32_t table[T::nt > 0 ? T::nt : 1];
    __shared__ int           ids [MOE_RELU_PAIRS];
    __shared__ uint64_t      same[MOE_RELU_PAIRS];
    __shared__ moe_relu_list list;
    __shared__ float         part[one ? 1 : nwarps][nt][WARP_SIZE];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int id   = 32*warp + lane;

    moe_relu_make_list(a, id, ids, same, list);

    const int n_units = list.n_experts*groups;
    const int u1      = n_units*((int) blockIdx.x + 1)/(int) gridDim.x;
    int       u       = n_units*(int) blockIdx.x/(int) gridDim.x + warp;
    int       c       = 0;
    const auto address = [&] {
        const int e = u/groups;
        return a.up + list.id[e]*a.stride_up + (size_t) (((u - e*groups)*32 + lane)*nc + c)*T::bs;
    };

    // the first weights are on their way while the block gets the input and the table
    uint4 q[nq];
    const char * b = nullptr;
    if (u < u1) {
        b = address();
        lane_load<T::bs, T::al>(b, q);
    }

    if (blockIdx.x == 0) {
        for (int i = id; i < (int) sizeof(moe_relu_list)/16; i += 32*nwarps) {
            ((uint4 *) a.h)[i] = ((const uint4 *) &list)[i];
        }
    }
    const int place_x = moe_relu_place(a.order_up, lane);
    for (int g = warp; g < MOE_RELU_EMBD/32*(one ? 1 : a.n_tokens); g += nwarps) {
        const int   t = g/(MOE_RELU_EMBD/32);
        const int   k = g - t*(MOE_RELU_EMBD/32);
        const float v = a.x[t*a.stride_x + 32*k + lane];
        const float m = moe_relu_max(fabsf(v));
        ((int8_t *) xs[t])[32*k + place_x] = (int8_t) (m > 0.0f ? roundf(v*(127.0f/m)) : 0.0f);
        if (lane == 0) {
            xd[t][k] = m/127.0f;
        }
    }
    if constexpr (T::nt > 0) {
        for (int i = id; i < T::nt; i += 32*nwarps) {
            table[i] = T::table(i);
        }
    }
    __syncthreads();

    const int place_h = moe_relu_place(a.order_down, lane);
    const auto finish = [&](const int pair, const int g, const float sum) {
        float r = a.clamp > 0.0f ? a.clamp*tanhf(sum/a.clamp) : sum;
        r = fmaxf(r, 0.0f);
        r = r*r;
        // the values are not negative: 8 bits without a sign
        const float m = moe_relu_max(r);
        char * h = a.h + sizeof(moe_relu_list) + pair*MOE_RELU_STRIDE_H;
        ((uint8_t *) h)[32*g + place_h] = (uint8_t) (m > 0.0f ? roundf(r*(255.0f/m)) : 0.0f);
        if (lane == 0) {
            ((float *) (h + MOE_RELU_FF))[g] = m/255.0f;
        }
    };

    float sum = 0.0f;
    while (u < u1) {
        uint32_t w[T::nw];
        uint32_t head;
        lane_words<T::nw, T::al < 8 ? 2 : 0, T::al>(q, (uintptr_t) b & 15, w, head);

        const int  e     = u/groups;
        const int  g     = u - e*groups;
        const int  chunk = c;
        const bool last  = chunk == nc - 1;
        c = last ? 0 : chunk + 1;
        u = last ? u + nwarps : u;
        if (u < u1) {
            b = address();
            lane_load<T::bs, T::al>(b, q);
        }

        const float d = T::d(w, head);
        if constexpr (one) {
            sum += moe_relu_dot<T, false>(w, table, xs[0] + 64*chunk, xd[0] + 8*chunk)*d;
            if (last) {
                finish(e, g, sum);
                sum = 0.0f;
            }
        } else {
            moe_relu_block block;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                T::template unit<256>(w, 0, i, table, block.v[i], block.s[i]);
            }
            const int k0 = list.first[e];
            const int k1 = list.first[e + 1];
            for (int k = k0; k < k1; ++k) {
                const int t = list.token[k];
                float s = moe_relu_dot<T, false>(block, xs[t] + 64*chunk, xd[t] + 8*chunk)*d;
                if (chunk > 0) {
                    s += part[warp][k - k0][lane];
                }
                if (last) {
                    finish(k, g, s);
                } else {
                    part[warp][k - k0][lane] = s;
                }
            }
        }
    }
}

// pairs whose values fit into the shared memory
template <typename T>
static constexpr __host__ __device__ int moe_relu_pairs() {
    const int n = (48*1024 - (int) sizeof(moe_relu_list) - 4*T::nt - 64)/(MOE_RELU_STRIDE_H + 4*MOE_RELU_ROWS);
    return n < 10 ? n : 10;
}

template <ggml_type type, bool one, int nwarps>
__launch_bounds__(32*nwarps, 1)
static __global__ void moe_relu_down(const moe_relu_args a) {
    typedef lane_type<type> T;
    constexpr int nq = lane_units(T::bs, T::al);
    constexpr int nc = MOE_RELU_FF/QK_K; // blocks of a row, a lane has one of them
    constexpr int nr = WARP_SIZE/nc;     // rows that a warp has at a time
    constexpr int np = moe_relu_pairs<T>();
    static_assert(np >= MOE_RELU_TOKENS);
    static_assert(32*nwarps >= MOE_RELU_ROWS*MOE_RELU_TOKENS);

    __shared__ __align__(16) uint32_t hs[np][MOE_RELU_STRIDE_H/4];
    __shared__ __align__(16) uint32_t table[T::nt > 0 ? T::nt : 1];
    __shared__ moe_relu_list list;
    __shared__ float         part[np][MOE_RELU_ROWS];

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int id    = 32*warp + lane;
    const int chunk = lane%nc;

    const int row0 = MOE_RELU_EMBD*(int) blockIdx.x/(int) gridDim.x;
    const int rows = MOE_RELU_EMBD*((int) blockIdx.x + 1)/(int) gridDim.x - row0;
    const int half = (rows + nr - 1)/nr; // steps for an expert

    for (int i = id; i < (int) sizeof(moe_relu_list)/16; i += 32*nwarps) {
        ((uint4 *) &list)[i] = ((const uint4 *) a.h)[i];
    }
    if constexpr (T::nt > 0) {
        for (int i = id; i < T::nt; i += 32*nwarps) {
            table[i] = T::table(i);
        }
    }
    __syncthreads();

    const int n_experts = list.n_experts;
    const int my_row    = id%MOE_RELU_ROWS;
    const int my_token  = id/MOE_RELU_ROWS;
    float     sum       = 0.0f; // of this row and this token

    for (int e0 = 0; e0 < n_experts; ) {
        const int p0 = list.first[e0];
        int e1 = e0 + 1;
        while (e1 < n_experts && list.first[e1 + 1] - p0 <= np) {
            ++e1;
        }
        const int n_pairs = list.first[e1] - p0;
        const int n_steps = (e1 - e0)*half;

        int step = warp;
        const auto address = [&] {
            const int e = step/half;
            const int r = min((step - e*half)*nr + lane/nc, rows - 1);
            return a.down + list.id[e0 + e]*a.stride_down + (size_t) ((row0 + r)*nc + chunk)*T::bs;
        };
        uint4 q[nq];
        const char * b = nullptr;
        if (step < n_steps) {
            b = address();
            lane_load<T::bs, T::al>(b, q);
        }
        {
            // 16 bytes of each chunk side by side: 8 lanes beside each other then read from all 32 banks of the shared memory and not from the same 4
            const uint4 * h = (const uint4 *) (a.h + sizeof(moe_relu_list) + p0*MOE_RELU_STRIDE_H);
            for (int i = id; i < n_pairs*MOE_RELU_STRIDE_H/16; i += 32*nwarps) {
                constexpr int n  = MOE_RELU_STRIDE_H/16;
                constexpr int nh = MOE_RELU_FF/16;
                const int t = i%n;
                const int c = t%nc;
                ((uint4 *) hs)[i] = h[i - t + (t < nh ? nh/nc*c + t/nc : nh + (n - nh)/nc*c + (t - nh)/nc)];
            }
        }
        __syncthreads();

        while (step < n_steps) {
            uint32_t w[T::nw];
            uint32_t head;
            lane_words<T::nw, T::al < 8 ? 2 : 0, T::al>(q, (uintptr_t) b & 15, w, head);

            const int e = step/half;
            const int r = (step - e*half)*nr + lane/nc;
            step += nwarps;
            if (step < n_steps) {
                b = address();
                lane_load<T::bs, T::al>(b, q);
            }

            const auto store = [&](const int p, float s) {
#pragma unroll
                for (int bit = 1; bit < nc; bit *= 2) {
                    s += __shfl_xor_sync(0xffffffff, s, bit);
                }
                if (chunk == 0 && r < rows) {
                    part[p][r] = s;
                }
            };
            const float d = T::d(w, head);
            if constexpr (one) {
                store(e, moe_relu_dot<T, true, nc>(w, table, hs[e] + 4*chunk, (const float *) hs[e] + MOE_RELU_FF/4 + 4*chunk)*d);
            } else {
                moe_relu_block block;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    T::template unit<256>(w, 0, i, table, block.v[i], block.s[i]);
                }
                const int k1 = list.first[e0 + e + 1] - p0;
                for (int k = list.first[e0 + e] - p0; k < k1; ++k) {
                    store(k, moe_relu_dot<T, true, nc>(block, hs[k] + 4*chunk, (const float *) hs[k] + MOE_RELU_FF/4 + 4*chunk)*d);
                }
            }
        }
        __syncthreads();

        if (my_token < a.n_tokens && my_row < rows) {
            for (int p = 0; p < n_pairs; ++p) {
                if (list.token[p0 + p] == my_token) {
                    sum += part[p][my_row]*list.w[p0 + p];
                }
            }
        }
        e0 = e1;
        if (e0 < n_experts) {
            __syncthreads();
        }
    }
    if (my_token < a.n_tokens && my_row < rows) {
        a.dst[my_token*a.stride_dst + row0 + my_row] = sum;
    }
}

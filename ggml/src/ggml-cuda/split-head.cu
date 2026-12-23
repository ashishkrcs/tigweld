#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "mmvq-few.cuh"
#include "split-head.cuh"

static constexpr int SH_D       = GGML_SPLIT_HEAD_EMBD;
static constexpr int SH_DIRS    = GGML_SPLIT_HEAD_DIRS;
static constexpr int SH_ROW     = SH_D/QK_K*sizeof(block_q6_K);
static constexpr int SH_THREADS = 256;
static constexpr int SH_BEST    = 512; // values of the list that are looked at for the threshold

// a state for the screen, the values of the rest are in u
struct split_head_state {
    float   thr;   // the k-th best logit of the list
    float   du;    // scale of u and share
    float   len;   // length of the rest times the margin
    float   slack; // the shares of a row are rounded
    int8_t  share[SH_DIRS]; // of the directions
};

struct split_head_args {
    ggml_split_head         h;
    const float *           logits; // [nc][n_list]
    const float *           x;      // [nc][SH_D]
    block_q8_1 *            y;      // [nc][SH_D/QK8_1]
    int8_t *                u;      // [nc][SH_D]
    split_head_state *      state;  // [nc]
    int *                   count;  // [nc] entries of out, then the number of candidates
    uint32_t *              cand;   // token + (column << 28)
    ggml_split_head_logit * out;
    int32_t *               n_cand;
    int                     nc;
    int                     k;
    int                     cap;
};

// the logits of the list that are not below the k-th best one
static __device__ void split_head_best(const split_head_args & a, const int col) {
    __shared__ float part[SH_THREADS];
    __shared__ float val[SH_BEST];
    __shared__ int   pos[SH_BEST];
    __shared__ int   n;
    __shared__ int   n_out;
    __shared__ int   bad;
    __shared__ float thr;

    const int     t = threadIdx.x;
    const int     n_list = a.h.n_list;
    const float * x = a.logits + (int64_t) col*n_list;
    if (t == 0) {
        n     = 0;
        n_out = 0;
        bad   = 0;
    }

    // the k-th largest maximum of the parts is not above the k-th best logit
    float v   = -INFINITY;
    bool  nan = false;
    for (int i = t; i < n_list; i += SH_THREADS) {
        v = fmaxf(v, x[i]);
        nan = nan || (__float_as_uint(x[i]) & 0x7FFFFFFF) > 0x7F800000;
    }
    part[t] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < SH_THREADS; ++i) {
        rank += part[i] > v || (part[i] == v && i < t);
    }
    if (rank == a.k - 1) {
        thr = v;
    }
    if (nan) {
        bad = 1;
    }
    __syncthreads();
    const float low = thr;
    for (int i = t; i < n_list; i += SH_THREADS) {
        if (x[i] >= low) {
            const int p = atomicAdd(&n, 1);
            if (p < SH_BEST) {
                val[p] = x[i];
                pos[p] = i;
            }
        }
    }
    __syncthreads();
    const int m = min(n, SH_BEST);
    for (int p = t; p < m; p += SH_THREADS) {
        rank = 0;
        for (int i = 0; i < m; ++i) {
            rank += val[i] > val[p] || (val[i] == val[p] && i < p);
        }
        if (rank == a.k - 1) {
            thr = val[p];
        }
    }
    __syncthreads();
    const float best = thr;
    ggml_split_head_logit * out = a.out + (int64_t) col*a.cap;
    for (int p = t; p < m; p += SH_THREADS) {
        if (val[p] >= best) {
            const int i = atomicAdd(&n_out, 1);
            if (i < a.cap) {
                out[i] = { a.h.ids[pos[p]], val[p] };
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        const bool ok = !bad && n <= SH_BEST;
        if (!ok) {
            out[0] = { 0, __int_as_float(0x7FC00000) }; // NaN, the caller looks for it
        }
        a.state[col].thr = ok ? best : INFINITY;
        a.count[col]     = n_out;
    }
}

template <int n>
static __device__ __forceinline__ void split_head_butterfly(float (&v)[n]) {
#pragma unroll
    for (int h = 1; h < n; h *= 2) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            if ((i & h) == 0) {
                const float p = v[i];
                const float q = v[i + h];
                v[i]     = p + q;
                v[i + h] = p - q;
            }
        }
    }
}

// the state with 8 bits per value for the exact rows, and its shares of the directions and the rotated rest for the screen
static __device__ void split_head_prepare(const split_head_args & a, const int col) {
    __shared__ float s[SH_D];
    __shared__ float part[SH_THREADS/WARP_SIZE][SH_DIRS];
    __shared__ float share[SH_DIRS];
    __shared__ float red[SH_THREADS/WARP_SIZE][2];
    constexpr int per = SH_D/SH_THREADS;

    const int     t    = threadIdx.x;
    const int     lane = t%WARP_SIZE;
    const int     warp = t/WARP_SIZE;
    const float * x    = a.x + (int64_t) col*SH_D;
    block_q8_1  * y    = a.y + (int64_t) col*(SH_D/QK8_1);

    // the same bits as from quantize_q8_1
#pragma unroll
    for (int m = 0; m < per; ++m) {
        const int    i    = m*SH_THREADS + t;
        const float  xi   = x[i];
        const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float  d    = amax / 127.0f;
        const int8_t q    = amax == 0.0f ? 0 : roundf(xi / d);
        const int    sum  = warp_reduce_sum<QK8_1, true>((int) q);
        y[i/QK8_1].qs[lane] = q;
        if (lane == 0) {
            y[i/QK8_1].ds = make_half2(d, d * sum);
        }
        s[i] = __int_as_float(__float_as_int(xi) ^ (int) ((a.h.sign[i/32] >> (i%32)) << 31));
    }
    __syncthreads();

    // Hadamard transform: 3 of the 11 steps at a time, 2 at the end
#pragma unroll
    for (int st = 1; st <= 64; st *= 8) {
        const int base = t/st*8*st + t%st;
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = s[base + k*st];
        }
        split_head_butterfly(v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s[base + k*st] = v[k];
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int base = m*SH_THREADS + t;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = s[base + k*512];
        }
        split_head_butterfly(v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s[base + k*512] = v[k];
        }
    }
    __syncthreads();

    float w[per];
#pragma unroll
    for (int m = 0; m < per; ++m) {
        w[m] = s[m*SH_THREADS + t]*0.02209708691207961f; // 1/sqrt(2048)
    }
#pragma unroll
    for (int k = 0; k < SH_DIRS; ++k) {
        float sum = 0.0f;
#pragma unroll
        for (int m = 0; m < per; ++m) {
            sum += a.h.dirs[k*SH_D + m*SH_THREADS + t]*w[m];
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            part[warp][k] = sum;
        }
    }
    __syncthreads();
    if (t < SH_DIRS) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < SH_THREADS/WARP_SIZE; ++i) {
            sum += part[i][t];
        }
        share[t] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SH_DIRS; ++k) {
        const float c = share[k]/(a.h.dir_scale[k]*a.h.dir_scale[k]);
#pragma unroll
        for (int m = 0; m < per; ++m) {
            w[m] -= c*a.h.dirs[k*SH_D + m*SH_THREADS + t];
        }
    }

    float amax = 0.0f;
    float sq   = 0.0f;
#pragma unroll
    for (int m = 0; m < per; ++m) {
        amax = fmaxf(amax, fabsf(w[m]));
        sq  += w[m]*w[m];
    }
    amax = warp_reduce_max(amax);
    sq   = warp_reduce_sum(sq);
    if (lane == 0) {
        red[warp][0] = amax;
        red[warp][1] = sq;
    }
    __syncthreads();
    amax = 0.0f;
    sq   = 0.0f;
#pragma unroll
    for (int i = 0; i < SH_THREADS/WARP_SIZE; ++i) {
        amax = fmaxf(amax, red[i][0]);
        sq  += red[i][1];
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < SH_DIRS; ++k) {
        amax = fmaxf(amax, fabsf(share[k]));
        sum += fabsf(share[k]);
    }
    const float du = amax > 0.0f ? amax/127.0f : 1.0f;
#pragma unroll
    for (int m = 0; m < per; ++m) {
        a.u[(int64_t) col*SH_D + m*SH_THREADS + t] = (int8_t) roundf(w[m]/du);
    }
    split_head_state & o = a.state[col];
    if (t < SH_DIRS) {
        o.share[t] = (int8_t) roundf(share[t]/du);
    }
    if (t == 0) {
        o.du    = du;
        o.len   = a.h.margin*sqrtf(sq);
        o.slack = 0.5f*sum;
    }
}

static __global__ void split_head_start(const split_head_args a) {
    if (blockIdx.x == 0) {
        split_head_best(a, blockIdx.y);
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            a.count[a.nc] = 0;
        }
    } else {
        split_head_prepare(a, blockIdx.y);
    }
}

// sum of +-u, a set bit of the plane is +
static __device__ __forceinline__ int split_head_plane(const uint2 w, const int (&u)[16], int s) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t v = g ? w.y : w.x;
        s = ggml_cuda_dp4a((int) ((v << 1) & 0x02020202), u[8*g], s);
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            s = ggml_cuda_dp4a((int) ((v >> (k - 1)) & 0x02020202), u[8*g + k], s);
        }
    }
    return s;
}

// v[n] of each lane -> the sum of v[k] over the warp in the lanes l with l%n == k, see mmvq_few_reduce
template <int n, int bit = 1, typename T>
static __device__ __forceinline__ T split_head_reduce(const T * v, const int lane) {
    if constexpr (n == 1) {
        T s = v[0];
#pragma unroll
        for (int b = bit; b < WARP_SIZE; b *= 2) {
            s += __shfl_xor_sync(0xffffffff, s, b);
        }
        return s;
    } else {
        const bool high = lane & bit;
        T h[n/2];
#pragma unroll
        for (int i = 0; i < n/2; ++i) {
            const T keep = high ? v[2*i + 1] : v[2*i];
            const T send = high ? v[2*i] : v[2*i + 1];
            h[i] = keep + __shfl_xor_sync(0xffffffff, send, bit);
        }
        return split_head_reduce<n/2, 2*bit>(h, lane);
    }
}

// The tokens that can be above the threshold of one of NC columns. NR rows at a time in a warp, each lane has 64 values of a row
template <int NC, int NR>
static __global__ void split_head_screen(const split_head_args a, const int col0, const int rows_per_warp) {
    constexpr int nc2 = mmvq_few_pow2(NC);
    constexpr int nv  = nc2*NR;
    static_assert(nv <= WARP_SIZE);
    const int lane = threadIdx.x%WARP_SIZE;
    const int warp = threadIdx.x/WARP_SIZE;
    const int word = lane%8; // 4 to 7 have the shares

    int u    [NC][16];
    int start[NC];
    int share[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int * uj = (const int *) (a.u + (int64_t) (col0 + j)*SH_D) + 16*lane;
        int s = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            u[j][k] = uj[k];
            s = ggml_cuda_dp4a(0x01010101, u[j][k], s);
        }
        start[j] = -s;
        share[j] = lane >= 4 && lane < 8 ? ((const int *) a.state[col0 + j].share)[word - 4] : 0;
    }

    // the column of this lane
    const int   col   = col0 + lane%nc2;
    const int   k_own = lane%nv/nc2;
    const bool  mine  = lane < nv && lane%nc2 < NC;
    split_head_state st = {};
    if (mine) {
        st = a.state[col];
    }

    const int n_vocab = a.h.n_vocab;
    const int row0 = (blockIdx.x*(blockDim.x/WARP_SIZE) + warp)*rows_per_warp;
    const int row1 = min(row0 + rows_per_warp, n_vocab);

    const uint2 * plane1 = (const uint2 *) a.h.plane1;
    const uint2 * plane2 = (const uint2 *) a.h.plane2;

    for (int r = row0; r < row1; r += NR) {
        int v[nv];
#pragma unroll
        for (int k = 0; k < NR; ++k) {
            const int   row = min(r + k, n_vocab - 1);
            const uint2 w   = plane1[(int64_t) row*WARP_SIZE + lane];
            const int   d   = ((const int *) (a.h.row + row))[word];
#pragma unroll
            for (int j = 0; j < nc2; ++j) {
                v[k*nc2 + j] = 0;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                v[k*nc2 + j] = ggml_cuda_dp4a(d, share[j], start[j]);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t g = i < 8 ? w.x : w.y;
                const int      m = (i%8 == 0 ? g << 1 : g >> (i%8 - 1)) & 0x02020202;
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    v[k*nc2 + j] = ggml_cuda_dp4a(m, u[j][i], v[k*nc2 + j]);
                }
            }
        }
        const float s1 = st.du*(float) split_head_reduce<nv>(v, lane);

        const int  row = r + k_own;
        const bool on  = mine && row < row1;
        float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (on) {
            p = *(const float4 *) (a.h.row + row);
        }
        const uint32_t mask = __ballot_sync(0xffffffff, on && p.x*(s1 + st.slack) + p.y*st.len >= st.thr);
        if (mask == 0) {
            continue;
        }
        for (int k = 0; k < NR; ++k) {
            if ((mask >> (k*nc2) & ((1u << nc2) - 1)) == 0) {
                continue;
            }
            const uint2  w   = plane2[(int64_t) (r + k)*WARP_SIZE + lane];
            const int    d   = ((const int *) (a.h.row + r + k))[word];
            const float4 pk  = *(const float4 *) (a.h.row + r + k);
            const float  rho = (pk.x - 2.0f*pk.z)/pk.z;
            float z[nc2];
#pragma unroll
            for (int j = 0; j < nc2; ++j) {
                z[j] = j < NC ? mmvq_few_i2f(split_head_plane(w, u[j], start[j])) + rho*mmvq_few_i2f(ggml_cuda_dp4a(d, share[j], 0)) : 0.0f;
            }
            const float s2 = st.du*split_head_reduce<nc2>(z, lane);
            if (k == k_own && (mask >> lane & 1) && p.z*(2.0f*s1 + s2) + p.x*st.slack + p.w*st.len >= st.thr && (a.h.listed[row >> 5] >> (row & 31) & 1) == 0) {
                const int i = atomicAdd(a.count + a.nc, 1);
                if (i < GGML_SPLIT_HEAD_CAND) {
                    a.cand[i] = (uint32_t) row | (uint32_t) col << 28;
                }
            }
        }
    }
}

// the exact logits of the candidates, the same operations as in mul_mat_vec_q_few with one column and one row
static __global__ void split_head_exact(const split_head_args a) {
    typedef mmvq_few_type<GGML_TYPE_Q6_K> T;
    __shared__ __align__(16) char row[SH_ROW];
    __shared__ float part[2];

    const int t    = threadIdx.x;
    const int lane = t%WARP_SIZE;
    const int warp = t/WARP_SIZE;
    const int n    = min(a.count[a.nc], GGML_SPLIT_HEAD_CAND);
    if (blockIdx.x == 0 && t == 0) {
        *a.n_cand = a.count[a.nc];
    }

    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const uint32_t c     = a.cand[i];
        const int      token = c & 0x0FFFFFFF;
        const int      col   = c >> 28;

        // large reads, each one goes over PCIe
        const uint4 * src = (const uint4 *) ((const char *) a.h.rows + (int64_t) token*SH_ROW);
        for (int k = t; k < SH_ROW/16; k += 2*WARP_SIZE) {
            ((uint4 *) row)[k] = src[k];
        }
        __syncthreads();

        const block_q8_1 * y = a.y + (int64_t) col*(SH_D/QK8_1);
        int   q[8];
        float s[T::ny];
        T::load(row, t, q, s);
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < T::ny; ++b) {
            int si = 0;
#pragma unroll
            for (int k = b*8/T::ny; k < (b + 1)*8/T::ny; ++k) {
                si = ggml_cuda_dp4a(q[k], ((const int *) y[T::y_block(t, k*T::ny/8)].qs)[T::y_int(t, k)], si);
            }
            const float du = T::y_scale*mmvq_few_h2f(*(const uint16_t *) &y[T::y_block(t, b)].ds);
            sum += mmvq_few_i2f(si)*(s[b]*du);
        }
#pragma unroll
        for (int b = 1; b < WARP_SIZE; b *= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, b);
        }
        if (lane == 0) {
            part[warp] = sum;
        }
        __syncthreads();
        if (t == 0) {
            const float v = part[0] + part[1];
            if (v >= a.state[col].thr) {
                const int p = atomicAdd(a.count + col, 1);
                if (p < a.cap) {
                    a.out[(int64_t) col*a.cap + p] = { token, v };
                }
            }
        }
        __syncthreads();
    }
}

template <int NC, int NR>
static void split_head_screen_launch(const split_head_args & a, const int col0, cudaStream_t stream) {
    constexpr int warps = 4;
    const int     rows  = NC == 1 ? 64 : 128;
    ggml_cuda_kernel_launch(split_head_screen<NC, NR>,
        ggml_cuda_kernel_launch_params(dim3((a.h.n_vocab + warps*rows - 1)/(warps*rows)), dim3(warps*WARP_SIZE), 0, stream), a, col0, rows);
}

static void split_head_launch(const split_head_args & a, cudaStream_t stream) {
    ggml_cuda_kernel_launch(split_head_start, ggml_cuda_kernel_launch_params(dim3(2, a.nc), dim3(SH_THREADS), 0, stream), a);
    // more columns would need too many registers
    for (int col = 0; col < a.nc;) {
        const int left = a.nc - col;
        const int n    = left <= 4 ? left : left == 5 ? 3 : left == 6 ? 3 : 4;
        switch (n) {
            case 1: split_head_screen_launch<1, 4>(a, col, stream); break;
            case 2: split_head_screen_launch<2, 4>(a, col, stream); break;
            case 3: split_head_screen_launch<3, 4>(a, col, stream); break;
            case 4: split_head_screen_launch<4, 4>(a, col, stream); break;
        }
        col += n;
    }
    ggml_cuda_kernel_launch(split_head_exact, ggml_cuda_kernel_launch_params(dim3(576), dim3(2*WARP_SIZE), 0, stream), a);
}

static size_t split_head_scratch_size(const int nc) {
    return GGML_SPLIT_HEAD_CAND*sizeof(uint32_t) + nc*(SH_D/QK8_1*sizeof(block_q8_1) + SH_D + sizeof(split_head_state)) + (nc + 1)*sizeof(int);
}

static void split_head_scratch(split_head_args & a, char * p) {
    a.cand  = (uint32_t *) p;
    a.y     = (block_q8_1 *) (a.cand + GGML_SPLIT_HEAD_CAND);
    a.u     = (int8_t *) (a.y + a.nc*(SH_D/QK8_1));
    a.state = (split_head_state *) (a.u + a.nc*SH_D);
    a.count = (int *) (a.state + a.nc);
}

bool ggml_backend_cuda_split_head(ggml_backend_t backend, const ggml_split_head * head, const ggml_tensor * logits, const ggml_tensor * x, int k, int cap, ggml_split_head_logit * out, int32_t * n_cand) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    if (ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    const int64_t nc = x->ne[1];
    const auto is_rows = [&](const ggml_tensor * t, const int64_t n) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == n && t->ne[1] == nc && ggml_is_matrix(t) && ggml_is_contiguous(t);
    };
    if (nc < 1 || nc > GGML_SPLIT_HEAD_ROWS || !is_rows(logits, head->n_list) || !is_rows(x, SH_D) || head->n_list < SH_THREADS || k < 1 || k > SH_THREADS || head->n_vocab >= 1 << 28) {
        return false;
    }
    for (const void * p : { (const void *) out, (const void *) n_cand, head->rows }) {
        cudaPointerAttributes attr;
        if (cudaPointerGetAttributes(&attr, p) != cudaSuccess || attr.type != cudaMemoryTypeHost || attr.devicePointer != p) {
            return false;
        }
    }

    ggml_cuda_set_device(ctx.device);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), split_head_scratch_size(nc));

    split_head_args a = {};
    a.h      = *head;
    a.logits = (const float *) logits->data;
    a.x      = (const float *) x->data;
    a.out    = out;
    a.n_cand = n_cand;
    a.nc     = nc;
    a.k      = k;
    a.cap    = cap;
    split_head_scratch(a, tmp.get());
    split_head_launch(a, ctx.stream());
    return true;
}

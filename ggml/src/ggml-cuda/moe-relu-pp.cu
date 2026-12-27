#include "moe-relu-op.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <thread>
#include <vector>

#include <cuda.h>

// The experts of a MoE layer without a gate for the batch of a prompt: for each token the sum over its experts of w*down(relu(c*tanh(up x/c))^2).
// Only the pairs of a token and an expert that the device has get a row, the rows of an expert are next to each other.
// The host knows how many rows each expert has, see ggml-moe-rows.h, so it plans the tiles: wide ones and a smaller width for the rests.
// The rows stay in memory that the caller gives, if there is not enough for all of them the batch is computed in parts.

static constexpr int MOE_PP_J = 128; // the widest tile

struct moe_pp_i8x4 { int8_t x, y, z, w; };

// next: the first row of each expert, by its position from first_pos on
static __global__ void moe_pp_group(
        const int * __restrict__ ids, const float * __restrict__ w, int * __restrict__ next, int * __restrict__ row_of, float * __restrict__ w_of,
        int * __restrict__ token_of, int * __restrict__ self, const int stride_ids, const int stride_w, const int n_slots, const int n_pairs, const int n_rows,
        const int first_pos, const int n_pos) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n_rows + MOE_PP_J) {
        self[i] = i;
    }
    if (i >= n_pairs) {
        return;
    }
    const int token = i/n_slots;
    const int slot  = i - token*n_slots;
    const int pos   = ids[token*stride_ids + slot] - first_pos;
    int row = -1;
    if (pos >= 0 && pos < n_pos) {
        row = atomicAdd(next + pos, 1);
        if (row < n_rows) {
            token_of[row] = token;
        } else {
            row = -1;
        }
    }
    row_of[i] = row;
    w_of[i]   = w[token*stride_w + slot];
}

template <bool has_clamp>
static __device__ __forceinline__ float moe_pp_unit(const float x, const float scale, const float clamp) {
    const float r = fmaxf(has_clamp ? tanhf(scale*x)*clamp : x, 0.0f);
    return r*r;
}

// the hidden units of a row as 8-bit values, a warp has 128 of them
template <bool has_clamp>
static __global__ void moe_pp_act(
        const float * __restrict__ h, block_q8_1_mmq * __restrict__ y, const int n_ff, const int n_rows, const float scale, const float clamp) {
    const float4 * x = (const float4 *) (h + (size_t) blockIdx.x*n_ff);
    for (int k = threadIdx.y; k < n_ff/QK8_1_MMQ; k += blockDim.y) {
        float4 v = x[k*WARP_SIZE + threadIdx.x];
        v.x = moe_pp_unit<has_clamp>(v.x, scale, clamp);
        v.y = moe_pp_unit<has_clamp>(v.y, scale, clamp);
        v.z = moe_pp_unit<has_clamp>(v.z, scale, clamp);
        v.w = moe_pp_unit<has_clamp>(v.w, scale, clamp);
        float amax = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        for (int offset = 4; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP_SIZE));
        }
        const float d_inv = 127.0f/amax;
        moe_pp_i8x4 q;
        q.x = roundf(v.x*d_inv);
        q.y = roundf(v.y*d_inv);
        q.z = roundf(v.z*d_inv);
        q.w = roundf(v.w*d_inv);
        block_q8_1_mmq * b = y + (size_t) k*n_rows + blockIdx.x;
        *(int *) (b->qs + 4*threadIdx.x) = *(const int *) &q;
        if (threadIdx.x % 8 == 0) {
            b->d4[threadIdx.x/8] = 1.0f/d_inv;
        }
    }
}

// rows first to first + n - 1 are here, the others come with other calls
template <bool add>
static __global__ void moe_pp_sum(
        const float * __restrict__ y, const int * __restrict__ row_of, const float * __restrict__ w_of, float * __restrict__ dst,
        const int n_embd, const int n_slots, const int stride_dst, const int first, const int n) {
    const int token = blockIdx.x;
    float4 * out = (float4 *) (dst + (size_t) token*stride_dst);
    for (int i = threadIdx.x; i < n_embd/4; i += blockDim.x) {
        float4 sum = add ? out[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < n_slots; ++s) {
            const int row = row_of[token*n_slots + s] - first;
            if (row < 0 || row >= n) {
                continue;
            }
            const float  w = w_of[token*n_slots + s];
            const float4 v = ((const float4 *) (y + (size_t) row*n_embd))[i];
            sum.x += v.x*w;
            sum.y += v.y*w;
            sum.z += v.z*w;
            sum.w += v.w*w;
        }
        out[i] = sum;
    }
}

template <typename F>
static bool moe_pp_switch(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_IQ1_M:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ2_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        default:                return false;
    }
}

namespace {

// a pair of widths. The time of a tile is about that of moe_pp_tile_cost() + J of its columns
struct moe_pp_widths {
    int   J[2];
    float cost;                // of a wide tile
    float launch;              // of the second width
    float   rest[MOE_PP_J];    // the best cost for n < J[0] rows
    uint8_t small[MOE_PP_J];   // tiles of the second width for them, 0: one wide tile
};

struct moe_pp_tiles {
    std::vector<ggml_cuda_mm_id_tile_spec> spec; // the wide tiles first
    int J[2] = {};
    int n[2] = {};
};

struct moe_pp_expert {
    int pos;
    int first; // row
    int n;
};

} // namespace

static float moe_pp_tile_cost() {
    static const float cost = [] {
        const char * env = getenv("TIGWELD_MOE_PP_TILE");
        return env != nullptr ? (float) atof(env) : 107.0f;
    }();
    return cost;
}

static const std::vector<moe_pp_widths> & moe_pp_get_widths(const ggml_type type) {
    static std::map<ggml_type, std::vector<moe_pp_widths>> all;
    auto it = all.find(type);
    if (it != all.end()) {
        return it->second;
    }
    std::vector<moe_pp_widths> & res = all[type];
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const auto fits = [&](const int J) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, /*fallback =*/ false, dev.cc, GGML_PREC_Q8);
        return config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, dev.cc) <= (size_t) dev.smpbo;
    };
    const float tile = moe_pp_tile_cost();
    for (const int J0 : { 128, 112, 96, 80, 64 }) {
        for (const int J1 : { 0, 8, 16, 24, 32, 48, 64, 80 }) {
            if (!fits(J0) || J1 >= J0 || (J1 != 0 && !fits(J1))) {
                continue;
            }
            moe_pp_widths p = {};
            p.J[0]   = J0;
            p.J[1]   = J1;
            p.cost   = tile + J0;
            p.launch = J1 != 0 ? 110.0f : 0.0f;
            for (int n = 1; n < J0; ++n) {
                p.rest[n] = p.cost;
                const int n_small = J1 != 0 ? (n + J1 - 1)/J1 : 0;
                if (n_small != 0 && n_small*(tile + J1) < p.cost) {
                    p.rest[n]  = n_small*(tile + J1);
                    p.small[n] = n_small;
                }
            }
            res.push_back(p);
        }
    }
    return res;
}

// tiles for the rows first to first + n - 1, with columns that count from first
static void moe_pp_plan(const ggml_type type, const std::vector<moe_pp_expert> & experts, moe_pp_tiles & t) {
    const moe_pp_widths * best = nullptr;
    float cost = 0.0f;
    for (const auto & p : moe_pp_get_widths(type)) {
        float sum = p.launch;
        const uint32_t J = p.J[0];
        for (const auto & e : experts) {
            const uint32_t n = e.n;
            const uint32_t full = n/J;
            sum += full*p.cost + p.rest[n - full*J];
        }
        if (best == nullptr || sum < cost) {
            best = &p;
            cost = sum;
        }
    }
    GGML_ASSERT(best != nullptr);
    t.spec.clear();
    t.J[0] = best->J[0];
    t.J[1] = best->J[1];
    for (int k = 0; k < 2; ++k) {
        const size_t before = t.spec.size();
        for (const auto & e : experts) {
            const int full  = e.n/best->J[0];
            const int rest  = e.n - full*best->J[0];
            const int small = rest > 0 ? best->small[rest] : 0;
            const int end   = e.first + e.n;
            int col = e.first;
            if (k == 0) {
                for (int i = 0; i < full + (rest > 0 && small == 0); ++i) {
                    t.spec.push_back({ e.pos, col, std::min(col + best->J[0], end), 0 });
                    col += best->J[0];
                }
            } else {
                col += full*best->J[0];
                for (int i = 0; i < small; ++i) {
                    t.spec.push_back({ e.pos, col, std::min(col + best->J[1], end), 0 });
                    col += best->J[1];
                }
            }
        }
        t.n[k] = t.spec.size() - before;
    }
}

static void moe_pp_mul_mat(
        ggml_backend_cuda_context & ctx, const ggml_type type, const void * x, const size_t stride_x, const int ncols_x, const int nrows_x,
        const void * y, const int n_rows, const int * self, const moe_pp_tiles & t, const ggml_cuda_mm_id_tile_spec * spec, float * dst, cudaStream_t stream) {
    const size_t ts = ggml_type_size(type);
    for (int k = 0; k < 2; ++k) {
        if (t.n[k] == 0) {
            continue;
        }
        // that many channels: each tile gets a block of its own, so the results do not depend on the order of the rows
        const mmq_args args = {
            (const char *) x, type, (const int *) y, self, spec + (k == 0 ? 0 : t.n[0]), dst, GGML_TYPE_F32, nullptr,
            ncols_x, nrows_x, n_rows, (int64_t) (ggml_row_size(type, ncols_x)/ts), n_rows, nrows_x,
            1 << 24, 1, (int64_t) (stride_x/ts), 0, 0,
            1, 1, 0, 0, 0,
            t.n[k], t.J[k]};
        moe_pp_switch(type, [&](auto c) {
            mul_mat_q_case<decltype(c)::value, GGML_PREC_Q8>(ctx, args, stream);
        });
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_moe_relu_pp_supported(const ggml_cuda_moe_relu_params & p, const int64_t n_embd, const int64_t n_ff) {
    const auto none = [](auto) {};
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return dev.cc == GGML_CUDA_CC_TURING && moe_pp_switch(p.type_up, none) && moe_pp_switch(p.type_down, none) &&
        n_embd % 256 == 0 && n_ff % 256 == 0 && !ggml_cuda_mmq_needs_fallback(n_embd) && !ggml_cuda_mmq_needs_fallback(n_ff) &&
        p.stride_up % ggml_type_size(p.type_up) == 0 && p.stride_down % ggml_type_size(p.type_down) == 0 &&
        p.stride_x % 4 == 0 && p.stride_dst % 4 == 0 && (uintptr_t) p.dst % 16 == 0;
}

static thread_local struct {
    const ggml_backend_cuda_context * ctx = nullptr;
    bool (*written)(void * data) = nullptr;
    void * data = nullptr;
} moe_pp_wait;

void ggml_cuda_moe_before_copy(const ggml_backend_cuda_context & ctx) {
    if (moe_pp_wait.ctx != &ctx) {
        return;
    }
    while (!moe_pp_wait.written(moe_pp_wait.data)) {
        std::this_thread::yield();
    }
    moe_pp_wait.ctx = nullptr;
}

size_t ggml_cuda_moe_relu_pp_mem(const int64_t n_embd, const int64_t n_ff, const int64_t n_rows) {
    const size_t pad = MOE_PP_J*sizeof(block_q8_1_mmq) + 512;
    return n_rows*(n_ff*sizeof(float) + (n_ff + n_embd)/QK8_1_MMQ*sizeof(block_q8_1_mmq)) + 2*pad;
}

void ggml_cuda_moe_relu_pp(
        ggml_backend_cuda_context & ctx, const ggml_cuda_moe_relu_params & p, const ggml_moe_rows & rows, const int64_t n_embd, const int64_t n_ff,
        const int64_t n_pos, void * mem, const size_t mem_size) {
    cudaStream_t stream = ctx.stream();
    const int n_rows  = rows.n_rows;
    const int n_pairs = p.n_slots*p.n_tokens;

    static int n_log = [] {
        const char * env = getenv("TIGWELD_MOE_PP_LOG");
        return env != nullptr ? atoi(env) : 0;
    }();
    static const bool check = [] {
        const char * env = getenv("TIGWELD_MOE_PP_CHECK");
        return env != nullptr && atoi(env) != 0;
    }();

    if (n_rows == 0) {
        for (int i = 0; i < (p.stride_dst == n_embd ? 1 : p.n_tokens); ++i) {
            CUDA_CHECK(cudaMemsetAsync(p.dst + (size_t) i*p.stride_dst, 0, (p.stride_dst == n_embd ? p.n_tokens : 1)*n_embd*sizeof(float), stream));
        }
        return;
    }
    GGML_ASSERT(n_rows <= n_pairs);

    // the memory: the rows of x as 8-bit values, then for a part the hidden units and their 8-bit values. The results of a part take the place of its hidden units
    const size_t pad    = MOE_PP_J*sizeof(block_q8_1_mmq);
    const size_t row_x  = n_embd/QK8_1_MMQ*sizeof(block_q8_1_mmq);
    const size_t row_h  = n_ff*sizeof(float);
    const size_t row_qh = n_ff/QK8_1_MMQ*sizeof(block_q8_1_mmq);
    char * base = (char *) GGML_PAD((uintptr_t) mem, 256);
    char * end  = (char *) mem + mem_size;
    char * qx   = base;
    base += GGML_PAD(n_rows*row_x + pad, 256);
    GGML_ASSERT(base + pad + 256 < end);
    const int n_part = std::min<size_t>(n_rows, (end - base - pad - 256)/(row_h + row_qh));
    GGML_ASSERT(n_part >= 1);
    float * h  = (float *) base;
    char  * qh = base + GGML_PAD(n_part*row_h, 256);

    // a part has whole experts if it can, so the order of a sum does not depend on the order of the rows
    static thread_local std::vector<int> cuts;
    cuts.assign(1, 0);
    for (int i = 0, first = 0; i < rows.n; first += rows.rows[i++]) {
        const int last = first + rows.rows[i];
        if (last - cuts.back() > n_part && first > cuts.back()) {
            cuts.push_back(first);
        }
        while (last - cuts.back() > n_part) {
            cuts.push_back(cuts.back() + n_part);
        }
    }
    const int n_parts = cuts.size();
    cuts.push_back(n_rows);

    // the plan. The tables have the positions from the first to the last expert
    static thread_local std::vector<int32_t>       next;
    static thread_local std::vector<moe_pp_expert> experts;
    static thread_local std::vector<moe_pp_tiles>  t_up;
    static thread_local std::vector<moe_pp_tiles>  t_down;
    const auto [pos_0, pos_1] = std::minmax_element(rows.pos, rows.pos + rows.n);
    const int first_pos = *pos_0;
    const int n_table   = *pos_1 - first_pos + 1;
    GGML_ASSERT(first_pos >= 0 && *pos_1 < n_pos);
    next.assign(n_table, INT_MAX/2);
    if ((int) t_up.size() < n_parts) {
        t_up.resize(n_parts);
        t_down.resize(n_parts);
    }
    size_t n_spec = 0;
    for (int ip = 0; ip < n_parts; ++ip) {
        const int c0 = cuts[ip];
        const int c1 = cuts[ip + 1];
        experts.clear();
        int first = 0;
        for (int i = 0; i < rows.n; ++i) {
            next[rows.pos[i] - first_pos] = first;
            const int a = std::max(first, c0);
            const int b = std::min(first + rows.rows[i], c1);
            if (a < b) {
                experts.push_back({ rows.pos[i], a - c0, b - a });
            }
            first += rows.rows[i];
        }
        GGML_ASSERT(first == n_rows);
        moe_pp_plan(p.type_up,   experts, t_up[ip]);
        moe_pp_plan(p.type_down, experts, t_down[ip]);
        n_spec += t_up[ip].spec.size() + t_down[ip].spec.size();
    }
    if (n_log > 0) {
        n_log--;
        GGML_LOG_INFO("%s: %d tokens, %d rows of %d experts, %d parts, %s %dx%d %dx%d, %s %dx%d %dx%d\n", __func__, p.n_tokens, n_rows, rows.n, n_parts,
            ggml_type_name(p.type_up),   t_up[0].n[0],   t_up[0].J[0],   t_up[0].n[1],   t_up[0].J[1],
            ggml_type_name(p.type_down), t_down[0].n[0], t_down[0].J[0], t_down[0].n[1], t_down[0].J[1]);
    }

    ggml_cuda_pool_alloc<int32_t> tables(ctx.pool(), n_table + 2*n_pairs + 2*(size_t) (n_pairs + MOE_PP_J));
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> specs(ctx.pool(), n_spec);
    int32_t * d_next  = tables.get();
    int32_t * row_of  = d_next + n_table;
    float   * w_of    = (float *) (row_of + n_pairs);
    int32_t * token_of = row_of + 2*n_pairs;
    int32_t * self    = token_of + n_pairs + MOE_PP_J;
    CUDA_CHECK(cudaMemcpyAsync(d_next, next.data(), n_table*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    {
        static thread_local std::vector<ggml_cuda_mm_id_tile_spec> all;
        all.clear();
        for (int ip = 0; ip < n_parts; ++ip) {
            all.insert(all.end(), t_up[ip].spec.begin(),   t_up[ip].spec.end());
            all.insert(all.end(), t_down[ip].spec.begin(), t_down[ip].spec.end());
        }
        CUDA_CHECK(cudaMemcpyAsync(specs.get(), all.data(), all.size()*sizeof(all[0]), cudaMemcpyHostToDevice, stream));
    }

    constexpr int nthreads = 256;
    moe_pp_group<<<dim3((std::max(n_pairs, n_rows + MOE_PP_J) + nthreads - 1)/nthreads, 1, 1), dim3(nthreads, 1, 1), 0, stream>>>(
        p.ids, p.w, d_next, row_of, w_of, token_of, self, p.stride_ids, p.stride_w, p.n_slots, n_pairs, n_rows, first_pos, n_table);
    CUDA_CHECK(cudaGetLastError());
    if (check) {
        std::vector<int32_t> last(n_table);
        CUDA_CHECK(cudaMemcpyAsync(last.data(), d_next, n_table*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < rows.n; ++i) {
            next[rows.pos[i] - first_pos] += rows.rows[i];
        }
        GGML_ASSERT(last == next && "the table and its row counts do not match");
    }

    quantize_mmq_q8_1_cuda(p.x, GGML_TYPE_F32, token_of, qx, p.type_up, n_embd, p.stride_x, 0, 0, n_embd, n_rows, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());

    if (rows.number != nullptr) {
        // the first launch of a kernel loads it, and that can wait until all queues are done: then the other queue needs its work before
        static thread_local std::set<int> loaded;
        bool first = loaded.insert(n_parts > 1).second;
        for (int ip = 0; ip < n_parts; ++ip) {
            for (int k = 0; k < 2; ++k) {
                first = (t_up  [ip].n[k] > 0 && loaded.insert(p.type_up  *1024 + 2 + t_up  [ip].J[k]).second) || first;
                first = (t_down[ip].n[k] > 0 && loaded.insert(p.type_down*1024 + 2 + t_down[ip].J[k]).second) || first;
            }
        }
        while (first && !rows.written(rows.data)) {
            std::this_thread::yield();
        }
        const CUresult res = cuStreamWaitValue32(stream, (CUdeviceptr) rows.number, rows.value, CU_STREAM_WAIT_VALUE_GEQ);
        GGML_ASSERT(res == CUDA_SUCCESS);
        ++*rows.n_waits;
        moe_pp_wait = { &ctx, rows.written, rows.data };
    }

    const ggml_cuda_mm_id_tile_spec * spec = specs.get();
    for (int ip = 0; ip < n_parts; ++ip) {
        const int c0 = cuts[ip];
        const int n  = cuts[ip + 1] - c0;
        // the 8-bit rows of x have the stride of all rows
        moe_pp_tiles & tu = t_up[ip];
        const char * y = qx + c0*sizeof(block_q8_1_mmq);
        moe_pp_mul_mat(ctx, p.type_up, p.up, p.stride_up, n_embd, n_ff, y, n_rows, self, tu, spec, h, stream);
        spec += tu.spec.size();

        const dim3 grid(n, 1, 1);
        const dim3 block(WARP_SIZE, 8, 1);
        if (p.clamp > 0.0f) {
            moe_pp_act<true> <<<grid, block, 0, stream>>>(h, (block_q8_1_mmq *) qh, n_ff, n, 1.0f/p.clamp, p.clamp);
        } else {
            moe_pp_act<false><<<grid, block, 0, stream>>>(h, (block_q8_1_mmq *) qh, n_ff, n, 0.0f, 0.0f);
        }
        CUDA_CHECK(cudaGetLastError());

        moe_pp_mul_mat(ctx, p.type_down, p.down, p.stride_down, n_ff, n_embd, qh, n, self, t_down[ip], spec, h, stream);
        spec += t_down[ip].spec.size();

        const dim3 grid_sum(p.n_tokens, 1, 1);
        const dim3 block_sum(std::min<int64_t>(256, n_embd/4), 1, 1);
        if (ip == 0) {
            moe_pp_sum<false><<<grid_sum, block_sum, 0, stream>>>(h, row_of, w_of, p.dst, n_embd, p.n_slots, p.stride_dst, c0, n);
        } else {
            moe_pp_sum<true> <<<grid_sum, block_sum, 0, stream>>>(h, row_of, w_of, p.dst, n_embd, p.n_slots, p.stride_dst, c0, n);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

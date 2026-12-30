#define GGML_COMMON_IMPL_C
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "moe-relu-x86.h"
#include "win-compat.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

// The experts of a MoE layer without a gate, computed by the CPU in one op: the sum of w*down(relu(c*tanh(up x/c))^2).
// An expert has blocks of 256 hidden units. A block needs its rows of up and its columns of down, and nothing of the other blocks:
// a thread computes a block from the input to its part of the output, the threads do not wait for each other until the last sum.
// The result does not depend on the threads. Its last bits can depend on the other tokens of the batch: an op with few experts rounds in another way.

#if defined(GGML_MOE_RELU)

namespace {

using moe_relu::in_x;
using moe_relu::hidden;

constexpr int    N_ROWS    = 8;       // input rows per call of the kernels
constexpr int    SPLIT_TOKENS = 16;   // the threads share the blocks of the experts in an op with at most so many tokens
constexpr size_t SPLIT_CHUNKS = 48;   // and with less chunks

struct pair  { int32_t e; int32_t t; float w; };              // expert, token, weight
struct chunk { int32_t i; int32_t first; int32_t n; };        // some pairs of the expert experts[i]

// memory that only grows
template <typename T>
struct buffer {
    T *    data = nullptr;
    size_t size = 0;

    void reserve(size_t n) {
        if (n > size) {
            ggml_cpu_aligned_delete(data);
            size = n + n/4;
            data = (T *) ggml_cpu_aligned_new(64, GGML_PAD(size*sizeof(T), 64));
            GGML_ASSERT(data != nullptr);
        }
    }
    ~buffer() { ggml_cpu_aligned_delete(data); }
};

// Sums of multiples of 2^-32 below 2^21 are exact in 64 bits, so their order does not matter: each thread has a sum of its own, and the threads add them as they come.
inline __m256d to_grid(__m256d v, __m256d k) {
    const __m256d big = _mm256_set1_pd(0x1.8p20);
    return _mm256_sub_pd(_mm256_fmadd_pd(v, k, big), big);
}

// sum += w*v, each product as a multiple of 2^-32
inline void add_exact(double * sum, const float * v, float w, int64_t n) {
    const __m256d k = _mm256_set1_pd(w);
    for (int64_t i = 0; i < n; i += 8) {
        const __m256 f = _mm256_loadu_ps(v + i);
        const __m256d a = to_grid(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), k);
        const __m256d b = to_grid(_mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)), k);
        _mm256_store_pd(sum + i,     _mm256_add_pd(_mm256_load_pd(sum + i),     a));
        _mm256_store_pd(sum + i + 4, _mm256_add_pd(_mm256_load_pd(sum + i + 4), b));
    }
}

inline void add_sums(double * sum, const double * v, int64_t n) {
    for (int64_t i = 0; i < n; i += 4) {
        _mm256_store_pd(sum + i, _mm256_add_pd(_mm256_load_pd(sum + i), _mm256_load_pd(v + i)));
    }
}

inline void add_scaled(float * y, const float * v, float w, int64_t n) {
    const __m256 k = _mm256_set1_ps(w);
    for (int64_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(k, _mm256_loadu_ps(v + i), _mm256_loadu_ps(y + i)));
    }
}

} // namespace

struct ggml_cpu_moe_relu_work {
    // the list of an op, made by the first thread that comes
    std::vector<pair>    pairs;       // sorted by expert, then by token
    std::vector<int32_t> experts;     // ascending
    std::vector<int32_t> first_e;     // [experts + 1] the first pair of an expert
    std::vector<int32_t> n_rows;      // the pairs of an expert
    std::vector<chunk>   chunks;      // the experts that have their data come first
    std::vector<int32_t> first_t;     // [n_tokens + 1] the pairs of a token in pairs_t, the experts ascending
    std::vector<int32_t> pairs_t;
    std::vector<std::atomic<int32_t>> left; // units left of each expert
    bool    split   = false;          // a unit is a block of a chunk, else it is a chunk
    int64_t n_units = 0;

    buffer<in_x>   x;                 // [n_embd/256] per token
    buffer<float>  out;               // [n_embd] per pair, not with split
    buffer<double> sums;              // [n_embd, n_tokens] per thread, with split

    // the sums of a thread that found nobody to add them to
    struct alignas(64) sum_info { int64_t n_units = 0; };
    std::vector<sum_info>            sum_of;      // per thread
    alignas(64) std::atomic<int32_t> waiting{-1}; // the thread

    alignas(64) std::atomic<int64_t> list_taken{0};
    std::atomic<int64_t>             list_done{0};
    alignas(64) std::atomic<int64_t> next_x{0};
    alignas(64) std::atomic<int64_t> done_x{0};
    alignas(64) std::atomic<int64_t> next_u{0};
    alignas(64) std::atomic<int64_t> next_s{0};
    alignas(64) std::atomic<int>     n_exit{0};

    ggml_cpu_moe_side_t side = nullptr; // called by the first thread before it takes work
    void * side_data = nullptr;

    static void wait(const std::atomic<int64_t> & done, int64_t n) {
        while (done.load(std::memory_order_acquire) < n) {
            _mm_pause();
        }
    }

    // takes up to n_max of n units
    static bool take(std::atomic<int64_t> & next, int64_t n, int nth, int64_t n_max, int64_t & i0, int64_t & i1) {
        i0 = next.load(std::memory_order_relaxed);
        do {
            if (i0 >= n) {
                return false;
            }
            i1 = i0 + std::clamp<int64_t>((n - i0)/(4*nth), 1, n_max);
        } while (!next.compare_exchange_weak(i0, i1, std::memory_order_relaxed));
        return true;
    }

    // the last thread that leaves resets the counters
    void leave(int nth) {
        if (n_exit.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            list_done  = 0;
            list_taken = 0;
            next_x = 0;
            done_x = 0;
            next_u = 0;
            next_s = 0;
            n_exit.store(0, std::memory_order_release);
        }
    }
};

struct ggml_cpu_moe_relu {
    ggml_cpu_moe_relu_params p;
    ggml_cpu_moe_relu_work * work;

    moe_relu::up_rows_t      up_rows;
    moe_relu::down_columns_t down_columns;
    size_t  row_up;      // bytes per row of up
    int     n_blocks;    // of 256 hidden units
    int64_t size_block;  // bytes of down per block
    int64_t size_scales; // that every hidden row of a block needs

    struct data {
        std::atomic<const uint8_t *> up{nullptr}; // set after down
        const uint8_t * down = nullptr;
    };
    std::vector<data> experts;

    bool has(int32_t e) const {
        return experts[e].up.load(std::memory_order_acquire) != nullptr;
    }

    // waits for the data of an expert
    const uint8_t * get(int32_t e, const uint8_t *& down) const {
        const uint8_t * up;
        for (int i = 0; (up = experts[e].up.load(std::memory_order_acquire)) == nullptr; ++i) {
            if (i < 4096) {
                _mm_pause();
            } else {
                std::this_thread::yield(); // the thread that reads it may need this core
            }
        }
        down = experts[e].down;
        return up;
    }

    // the blocks [b0, b1) of hidden units of an expert, for n input rows, added to out[0 .. n - 1]
    void compute(const uint8_t * up, const uint8_t * down, int b0, int b1, int n, const in_x * const * x, float * const * out) const {
        alignas(32) float y[N_ROWS][QK_K];
        hidden h[N_ROWS];
        float *        py[N_ROWS];
        const hidden * ph[N_ROWS];
        for (int i = 0; i < N_ROWS; ++i) {
            py[i] = y[i];
            ph[i] = &h[i];
        }
        for (int b = b0; b < b1; ++b) {
            moe_relu::prefetch(down + b*size_block, size_scales);
            for (int i0 = 0; i0 < n; i0 += N_ROWS) {
                const int nr = std::min(n - i0, N_ROWS);
                up_rows((const char *) up + b*QK_K*row_up, p.n_embd, QK_K, nr, x + i0, py);
                for (int i = 0; i < nr; ++i) {
                    moe_relu::make_hidden(y[i], p.limit, h[i]);
                }
                down_columns(down, p.n_embd, b, b + 1, nr, ph, out + i0);
            }
        }
    }
};

ggml_cpu_moe_relu_work * ggml_cpu_moe_relu_work_new(void) {
    return new ggml_cpu_moe_relu_work;
}

void ggml_cpu_moe_relu_work_free(ggml_cpu_moe_relu_work * work) {
    delete work;
}

void ggml_cpu_moe_relu_work_set_side(ggml_cpu_moe_relu_work * work, ggml_cpu_moe_side_t side, void * data) {
    work->side      = side;
    work->side_data = data;
}

bool ggml_cpu_moe_relu_supported(ggml_type type_up, ggml_type type_down, int64_t n_embd, int64_t n_ff) {
    moe_relu::form f;
    return moe_relu::get_up_rows(type_up) != nullptr && moe_relu::get_form(type_down, f) &&
        n_embd % QK_K == 0 && n_embd <= moe_relu::max_rows && n_ff % QK_K == 0;
}

ggml_cpu_moe_relu * ggml_cpu_moe_relu_new(const ggml_cpu_moe_relu_params * params, ggml_cpu_moe_relu_work * work) {
    if (!ggml_cpu_moe_relu_supported(params->type_up, params->type_down, params->n_embd, params->n_ff)) {
        return nullptr;
    }
    auto * l = new ggml_cpu_moe_relu;
    l->p            = *params;
    l->work         = work;
    l->up_rows      = moe_relu::get_up_rows(params->type_up);
    l->down_columns = moe_relu::get_down_columns(params->type_down);
    l->row_up       = ggml_row_size(params->type_up, params->n_embd);
    l->n_blocks     = (int) (params->n_ff/QK_K);
    moe_relu::form f = {};
    moe_relu::get_form(params->type_down, f);
    l->size_block   = f.block(params->n_embd);
    l->size_scales  = f.groups(params->n_embd);
    l->experts      = std::vector<ggml_cpu_moe_relu::data>(params->n_expert);
    return l;
}

void ggml_cpu_moe_relu_free(ggml_cpu_moe_relu * l) {
    delete l;
}

void ggml_cpu_moe_relu_set(ggml_cpu_moe_relu * l, int32_t expert, const void * up, const void * down) {
    auto & d = l->experts[expert];
    if (up != nullptr) {
        d.down = (const uint8_t *) down;
    }
    d.up.store((const uint8_t *) up, std::memory_order_release);
}

bool ggml_cpu_moe_relu_has(const ggml_cpu_moe_relu * l, int32_t expert) {
    return l->has(expert);
}

void ggml_cpu_moe_relu_to_columns(ggml_type type, const void * rows, void * columns, int64_t n_rows, int64_t n, int64_t first, int64_t last) {
    uint8_t * dst = (uint8_t *) columns;
    switch (type) {
        case GGML_TYPE_IQ2_XXS: moe_relu::to_columns<GGML_TYPE_IQ2_XXS>(rows, dst, n_rows, n, first, last); break;
        case GGML_TYPE_IQ2_XS:  moe_relu::to_columns<GGML_TYPE_IQ2_XS >(rows, dst, n_rows, n, first, last); break;
        case GGML_TYPE_IQ2_S:   moe_relu::to_columns<GGML_TYPE_IQ2_S  >(rows, dst, n_rows, n, first, last); break;
        case GGML_TYPE_IQ3_XXS: moe_relu::to_columns<GGML_TYPE_IQ3_XXS>(rows, dst, n_rows, n, first, last); break;
        case GGML_TYPE_IQ3_S:   moe_relu::to_columns<GGML_TYPE_IQ3_S  >(rows, dst, n_rows, n, first, last); break;
        default: GGML_ABORT("no columns for type %s", ggml_type_name(type));
    }
}

void ggml_cpu_moe_relu_to_rows(ggml_type type, const void * columns, void * rows, int64_t n_rows, int64_t n, int64_t first, int64_t last) {
    const uint8_t * src = (const uint8_t *) columns;
    switch (type) {
        case GGML_TYPE_IQ2_XXS: moe_relu::to_rows<GGML_TYPE_IQ2_XXS>(src, rows, n_rows, n, first, last); break;
        case GGML_TYPE_IQ2_XS:  moe_relu::to_rows<GGML_TYPE_IQ2_XS >(src, rows, n_rows, n, first, last); break;
        case GGML_TYPE_IQ2_S:   moe_relu::to_rows<GGML_TYPE_IQ2_S  >(src, rows, n_rows, n, first, last); break;
        case GGML_TYPE_IQ3_XXS: moe_relu::to_rows<GGML_TYPE_IQ3_XXS>(src, rows, n_rows, n, first, last); break;
        case GGML_TYPE_IQ3_S:   moe_relu::to_rows<GGML_TYPE_IQ3_S  >(src, rows, n_rows, n, first, last); break;
        default: GGML_ABORT("no columns for type %s", ggml_type_name(type));
    }
}

static void moe_relu_make_list(const ggml_cpu_moe_relu & l, const ggml_tensor * dst, int nth) {
    ggml_cpu_moe_relu_work & w = *l.work;
    const ggml_tensor * ids     = dst->src[1];
    const ggml_tensor * weights = dst->src[2];
    const ggml_tensor * map     = dst->src[3];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    const auto expert_of = [&](int64_t i) {
        const int32_t e = ((const int32_t *) ids->data)[i];
        return map != nullptr ? ((const int32_t *) map->data)[e] : e;
    };
    w.pairs.clear();
    if (n_used*n_tokens <= 256) {
        for (int64_t i = 0; i < n_used*n_tokens; ++i) {
            const int32_t e = expert_of(i);
            if (e >= 0) {
                w.pairs.push_back({ e, (int32_t) (i/n_used), ((const float *) weights->data)[i] });
            }
        }
        std::sort(w.pairs.begin(), w.pairs.end(), [](const pair & a, const pair & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
    } else {
        // counting sort, the tokens of an expert stay in order
        std::vector<int32_t> pos(l.p.n_expert + 1, 0);
        for (int64_t i = 0; i < n_used*n_tokens; ++i) {
            const int32_t e = expert_of(i);
            if (e >= 0) {
                pos[e + 1]++;
            }
        }
        for (int32_t e = 0; e < l.p.n_expert; ++e) {
            pos[e + 1] += pos[e];
        }
        w.pairs.resize(pos[l.p.n_expert]);
        for (int64_t i = 0; i < n_used*n_tokens; ++i) {
            const int32_t e = expert_of(i);
            if (e >= 0) {
                w.pairs[pos[e]++] = { e, (int32_t) (i/n_used), ((const float *) weights->data)[i] };
            }
        }
    }
    const int32_t n_pairs = (int32_t) w.pairs.size();

    w.experts.clear();
    w.first_e.clear();
    w.first_t.assign(n_tokens + 1, 0);
    for (int32_t i = 0; i < n_pairs; ++i) {
        if (i == 0 || w.pairs[i].e != w.pairs[i - 1].e) {
            w.experts.push_back(w.pairs[i].e);
            w.first_e.push_back(i);
        }
        w.first_t[w.pairs[i].t + 1]++;
    }
    w.first_e.push_back(n_pairs);
    for (int64_t t = 0; t < n_tokens; ++t) {
        w.first_t[t + 1] += w.first_t[t];
    }
    w.pairs_t.resize(n_pairs);
    for (int32_t i = 0; i < n_pairs; ++i) {
        w.pairs_t[w.first_t[w.pairs[i].t]++] = i;
    }
    for (int64_t t = n_tokens; t > 0; --t) {
        w.first_t[t] = w.first_t[t - 1];
    }
    w.first_t[0] = 0;

    const int32_t n_exp = (int32_t) w.experts.size();
    if (l.p.use != nullptr && n_exp > 0) {
        w.n_rows.resize(n_exp);
        for (int32_t i = 0; i < n_exp; ++i) {
            w.n_rows[i] = w.first_e[i + 1] - w.first_e[i];
        }
        l.p.use(l.p.data, w.experts.data(), w.n_rows.data(), n_exp, (int) n_tokens);
    }

    // few experts: the threads share the blocks of each, else each thread takes whole experts
    const auto make_chunks = [&](int32_t n_max) {
        w.chunks.clear();
        for (int32_t i = 0; i < n_exp; ++i) {
            for (int32_t p = w.first_e[i]; p < w.first_e[i + 1]; p += n_max) {
                w.chunks.push_back({ i, p, std::min(w.first_e[i + 1] - p, n_max) });
            }
        }
    };
    make_chunks(N_ROWS);
    w.split = w.chunks.size() < SPLIT_CHUNKS && n_tokens <= SPLIT_TOKENS;
    if (!w.split) {
        make_chunks(std::clamp(n_pairs/(6*nth)/N_ROWS, 1, 4)*N_ROWS);
    }
    w.n_units = w.split ? w.chunks.size()*l.n_blocks : w.chunks.size();

    // the experts that are not in memory yet come last, in the order in which use() got them
    const auto mid = std::stable_partition(w.chunks.begin(), w.chunks.end(), [&](const chunk & c) { return l.has(w.experts[c.i]); });
    if (!w.split) {
        std::stable_sort(w.chunks.begin(), mid, [](const chunk & a, const chunk & b) { return a.n > b.n; });
    }

    if (w.left.size() < (size_t) n_exp) {
        w.left = std::vector<std::atomic<int32_t>>(l.p.n_expert);
    }
    for (int32_t i = 0; i < n_exp; ++i) {
        w.left[i].store(0, std::memory_order_relaxed);
    }
    for (const chunk & c : w.chunks) {
        w.left[c.i].fetch_add(w.split ? l.n_blocks : 1, std::memory_order_relaxed);
    }

    w.x.reserve(n_tokens*(l.p.n_embd/QK_K));
    if (w.split) {
        w.sums.reserve((size_t) nth*n_tokens*l.p.n_embd);
        w.sum_of.resize(std::max(w.sum_of.size(), (size_t) nth));
    } else {
        w.out.reserve((size_t) n_pairs*l.p.n_embd);
    }
}

void ggml_cpu_moe_relu_compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & l = *(const ggml_cpu_moe_relu *) userdata;
    ggml_cpu_moe_relu_work & w = *l.work;

    if (ith == 0 && w.side != nullptr) {
        w.side(w.side_data);
    }

    const ggml_tensor * x       = dst->src[0]; // F32 [n_embd, n_tokens]
    const ggml_tensor * ids     = dst->src[1]; // I32 [n_used, n_tokens]
    const ggml_tensor * weights = dst->src[2]; // F32 [1, n_used, n_tokens]

    const int64_t n_embd   = l.p.n_embd;
    const int64_t n_tokens = ids->ne[1];
    const int64_t nx       = n_embd/QK_K;

    if (w.list_taken.fetch_add(1, std::memory_order_relaxed) == 0) {
        GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(weights) && ggml_is_contiguous(dst));
        GGML_ASSERT(x->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
        GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == n_tokens && dst->ne[0] == n_embd && dst->ne[1] == n_tokens && ggml_nelements(weights) == ggml_nelements(ids));
        moe_relu_make_list(l, dst, nth);
        if (w.split && w.n_units == 0) {
            memset(dst->data, 0, ggml_nbytes(dst));
        }
        w.list_done.store(1, std::memory_order_release);
    }
    w.wait(w.list_done, 1);

    for (int64_t t0, t1; w.take(w.next_x, n_tokens, nth, 16, t0, t1); ) {
        for (int64_t t = t0; t < t1; ++t) {
            moe_relu::convert_in((const float *) x->data + t*n_embd, w.x.data + t*nx, n_embd);
        }
        w.done_x.fetch_add(t1 - t0, std::memory_order_release);
    }
    w.wait(w.done_x, n_tokens);

    const int     n_blocks = l.n_blocks;
    const int64_t n_sum    = n_tokens*n_embd;
    double *      sum      = w.split ? w.sums.data + ith*n_sum : nullptr;
    int64_t       n_added  = 0; // units in sum
    for (int64_t u0, u1; w.take(w.next_u, w.n_units, nth, w.split ? 4 : 1, u0, u1); ) {
        for (int64_t u = u0; u < u1; ) {
            const chunk & c = w.chunks[w.split ? u/n_blocks : u];
            const int     b0 = w.split ? (int) (u%n_blocks) : 0;
            const int     b1 = w.split ? (int) std::min<int64_t>(n_blocks, b0 + u1 - u) : n_blocks;
            const int32_t e  = w.experts[c.i];
            const uint8_t * down;
            const uint8_t * up = l.get(e, down);

            const in_x * px[4*N_ROWS];
            float *      po[4*N_ROWS];
            for (int i = 0; i < c.n; ++i) {
                px[i] = w.x.data + w.pairs[c.first + i].t*nx;
            }
            if (w.split) {
                alignas(32) float y[N_ROWS*moe_relu::max_rows];
                for (int i = 0; i < c.n; ++i) {
                    po[i] = y + i*n_embd;
                }
                if (n_added == 0) {
                    memset(sum, 0, n_sum*sizeof(double));
                }
                for (int b = b0; b < b1; ++b) {
                    memset(y, 0, c.n*n_embd*sizeof(float));
                    l.compute(up, down, b, b + 1, c.n, px, po);
                    for (int i = 0; i < c.n; ++i) {
                        const pair & p = w.pairs[c.first + i];
                        add_exact(sum + p.t*n_embd, po[i], p.w, n_embd);
                    }
                }
                n_added += b1 - b0;
            } else {
                for (int i = 0; i < c.n; ++i) {
                    po[i] = w.out.data + (int64_t) (c.first + i)*n_embd;
                    memset(po[i], 0, n_embd*sizeof(float));
                }
                l.compute(up, down, 0, n_blocks, c.n, px, po);
            }

            const int n = w.split ? b1 - b0 : 1;
            if (w.left[c.i].fetch_sub(n, std::memory_order_acq_rel) == n && l.p.done != nullptr) {
                l.p.done(l.p.data, e);
            }
            u += n;
        }
    }

    if (w.split) {
        // the thread that has all units writes the result. The others leave their sums to the next one that comes
        while (n_added > 0 && n_added < w.n_units) {
            const int32_t other = w.waiting.exchange(-1, std::memory_order_acquire);
            if (other >= 0) {
                add_sums(sum, w.sums.data + other*n_sum, n_sum);
                n_added += w.sum_of[other].n_units;
                continue;
            }
            w.sum_of[ith].n_units = n_added;
            int32_t none = -1;
            if (w.waiting.compare_exchange_strong(none, ith, std::memory_order_release, std::memory_order_relaxed)) {
                n_added = 0;
            }
        }
        if (n_added > 0) {
            for (int64_t i = 0; i < n_sum; i += 8) {
                const __m128 lo = _mm256_cvtpd_ps(_mm256_load_pd(sum + i));
                const __m128 hi = _mm256_cvtpd_ps(_mm256_load_pd(sum + i + 4));
                _mm256_storeu_ps((float *) dst->data + i, _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
            }
        }
    } else {
        // the sum of the experts of each token, all threads need the units of the others
        for (int32_t i = 0; i < (int32_t) w.experts.size(); ++i) {
            while (w.left[i].load(std::memory_order_acquire) > 0) {
                _mm_pause();
            }
        }
        for (int64_t t0, t1; w.take(w.next_s, n_tokens, nth, 16, t0, t1); ) {
            for (int64_t t = t0; t < t1; ++t) {
                float * y = (float *) dst->data + t*n_embd;
                memset(y, 0, n_embd*sizeof(float));
                for (int32_t i = w.first_t[t]; i < w.first_t[t + 1]; ++i) {
                    const int32_t p = w.pairs_t[i];
                    add_scaled(y, w.out.data + (int64_t) p*n_embd, w.pairs[p].w, n_embd);
                }
            }
        }
    }
    w.leave(nth);
}

#else

ggml_cpu_moe_relu_work * ggml_cpu_moe_relu_work_new(void) { return nullptr; }
void ggml_cpu_moe_relu_work_free(ggml_cpu_moe_relu_work *) {}
void ggml_cpu_moe_relu_work_set_side(ggml_cpu_moe_relu_work *, ggml_cpu_moe_side_t, void *) {}
bool ggml_cpu_moe_relu_supported(ggml_type, ggml_type, int64_t, int64_t) { return false; }
ggml_cpu_moe_relu * ggml_cpu_moe_relu_new(const ggml_cpu_moe_relu_params *, ggml_cpu_moe_relu_work *) { return nullptr; }
void ggml_cpu_moe_relu_free(ggml_cpu_moe_relu *) {}
void ggml_cpu_moe_relu_set(ggml_cpu_moe_relu *, int32_t, const void *, const void *) {}
bool ggml_cpu_moe_relu_has(const ggml_cpu_moe_relu *, int32_t) { return false; }
void ggml_cpu_moe_relu_to_columns(ggml_type, const void *, void *, int64_t, int64_t, int64_t, int64_t) { GGML_ABORT("not supported"); }
void ggml_cpu_moe_relu_to_rows(ggml_type, const void *, void *, int64_t, int64_t, int64_t, int64_t) { GGML_ABORT("not supported"); }
void ggml_cpu_moe_relu_compute(ggml_tensor *, int, int, void *) { GGML_ABORT("not supported"); }

#endif

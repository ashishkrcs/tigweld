#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "vec.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void relax() { _mm_pause(); }
#elif defined(__aarch64__) && !defined(_MSC_VER)
static inline void relax() { __asm__ volatile("yield" ::: "memory"); }
#else
static inline void relax() {}
#endif

struct ggml_cpu_moe_state {
    // the steps wait for their work, not for all the threads, so a thread can come late
    alignas(64) std::atomic<int64_t> next_x{0}; // the next input row to convert
    alignas(64) std::atomic<int64_t> done_x{0};
    alignas(64) std::atomic<int64_t> next_e{0}; // the next row of the gate and up projections of all experts
    alignas(64) std::atomic<int64_t> done_e{0}; // experts that have the input of their down projection
    alignas(64) std::atomic<int64_t> next_d{0}; // the next row of the down projections
    alignas(64) std::atomic<int>     n_exit{0};

    std::vector<std::atomic<int64_t>> done_rows; // [max_pairs] rows done of each expert
    std::vector<char>  x;                        // the input rows in the type of the dot product
    std::vector<float> gate, up;                 // [n_ff] per pair of expert and token
    std::vector<char>  mid;                      // the inputs of the down projection in the type of the dot product

    ggml_cpu_moe_side_t side = nullptr;          // called by the first thread before it takes work
    void * side_data = nullptr;

    static void wait(const std::atomic<int64_t> & done, int64_t n) {
        while (done.load(std::memory_order_acquire) < n) {
            relax();
        }
    }

    // takes rows [i0, i1) of n, large parts first, that do not cross a multiple of align
    static bool take(std::atomic<int64_t> & next, int64_t n, int64_t align, int64_t n_min, int nth, int64_t & i0, int64_t & i1) {
        i0 = next.load(std::memory_order_relaxed);
        do {
            if (i0 >= n) {
                return false;
            }
            const int64_t part = GGML_PAD(std::max(n_min, (n - i0)/(3*nth)), n_min);
            i1 = std::min({ n, i0 + part, (i0/align + 1)*align });
        } while (!next.compare_exchange_weak(i0, i1, std::memory_order_relaxed));
        return true;
    }

    // the last thread that leaves resets the counters
    void leave(int nth) {
        if (n_exit.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            next_x = 0;
            done_x = 0;
            next_e = 0;
            done_e = 0;
            next_d = 0;
            for (auto & d : done_rows) {
                d.store(0, std::memory_order_relaxed);
            }
            n_exit.store(0, std::memory_order_release);
        }
    }
};

static constexpr int ggml_cpu_moe_max_pairs = 256;

ggml_cpu_moe_state * ggml_cpu_moe_state_new(int64_t n_embd, int64_t n_ff) {
    auto * st = new ggml_cpu_moe_state;
    // the types of the dot products are not larger than F32
    st->done_rows = std::vector<std::atomic<int64_t>>(ggml_cpu_moe_max_pairs);
    st->x   .resize(ggml_cpu_moe_max_pairs*(n_embd*sizeof(float) + 64) + 64);
    st->mid .resize(ggml_cpu_moe_max_pairs*(n_ff*sizeof(float)   + 64) + 64);
    st->gate.resize(ggml_cpu_moe_max_pairs*n_ff);
    st->up  .resize(ggml_cpu_moe_max_pairs*n_ff);
    return st;
}

void ggml_cpu_moe_state_set_side(ggml_cpu_moe_state * state, ggml_cpu_moe_side_t side, void * data) {
    state->side      = side;
    state->side_data = data;
}


void ggml_cpu_moe_state_free(ggml_cpu_moe_state * state) {
    delete state;
}

bool ggml_cpu_moe_experts_supported(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    for (const ggml_tensor * w : { gate, up, down }) {
        const auto * t = ggml_get_type_traits_cpu(w->type);
        if (t->vec_dot == nullptr || w->ne[3] != 1 || w->nb[1] != ggml_row_size(w->type, w->ne[0])) {
            return false;
        }
        const auto * d = ggml_get_type_traits_cpu(t->vec_dot_type);
        if (d->from_float == nullptr || w->ne[0] % ggml_blck_size(t->vec_dot_type) != 0) {
            return false;
        }
    }
    return ggml_get_type_traits_cpu(gate->type)->vec_dot_type == ggml_get_type_traits_cpu(up->type)->vec_dot_type &&
        ggml_are_same_shape(gate, up) && gate->ne[1] == down->ne[0] && gate->ne[0] == down->ne[1];
}

void ggml_cpu_moe_experts(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto & st = *(ggml_cpu_moe_state *) userdata;

    if (ith == 0 && st.side != nullptr) {
        st.side(st.side_data);
    }

    const ggml_tensor * x       = dst->src[0]; // F32 [n_embd, n_tokens]
    const ggml_tensor * ids     = dst->src[1]; // I32 [n_used, n_tokens]
    const ggml_tensor * map     = dst->src[2]; // I32 [1, n_expert]
    const ggml_tensor * weights = dst->src[3]; // F32 [1, n_used, n_tokens]
    const ggml_tensor * gate    = dst->src[4];
    const ggml_tensor * up      = dst->src[5];
    const ggml_tensor * down    = dst->src[6];

    const int64_t n_embd   = gate->ne[0];
    const int64_t n_ff     = gate->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(weights) && ggml_is_contiguous(dst));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    // the tokens of each expert, every thread makes the same list
    static constexpr int max_pairs = ggml_cpu_moe_max_pairs;
    GGML_ASSERT(n_used*n_tokens <= max_pairs);
    struct pair { int32_t e; int32_t t; float w; };
    pair    pairs[max_pairs];
    int32_t first[max_pairs + 1]; // the first pair of each expert
    int     n_pairs = 0;
    int     n_exp   = 0;
    for (int64_t i = 0; i < n_used*n_tokens; ++i) {
        const int32_t e = ((const int32_t *) map->data)[((const int32_t *) ids->data)[i]];
        if (e >= 0) {
            pairs[n_pairs++] = { e, (int32_t) (i/n_used), ((const float *) weights->data)[i] };
        }
    }
    if (n_pairs == 0) {
        if (ith == 0) {
            memset(dst->data, 0, ggml_nbytes(dst));
        }
        st.leave(nth);
        return;
    }
    std::sort(pairs, pairs + n_pairs, [](const pair & a, const pair & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
    for (int i = 0; i < n_pairs; ++i) {
        if (i == 0 || pairs[i].e != pairs[i - 1].e) {
            first[n_exp++] = i;
        }
    }
    first[n_exp] = n_pairs;

    const auto * tg = ggml_get_type_traits_cpu(gate->type);
    const auto * tu = ggml_get_type_traits_cpu(up->type);
    const auto * td = ggml_get_type_traits_cpu(down->type);
    const auto to_x   = ggml_get_type_traits_cpu(tg->vec_dot_type)->from_float;
    const auto to_mid = ggml_get_type_traits_cpu(td->vec_dot_type)->from_float;

    const size_t size_x   = GGML_PAD(ggml_row_size(tg->vec_dot_type, n_embd), 64);
    const size_t size_mid = GGML_PAD(ggml_row_size(td->vec_dot_type, n_ff),   64);

    char * xq   = (char *) GGML_PAD((uintptr_t) st.x.data(),   64);
    char * midq = (char *) GGML_PAD((uintptr_t) st.mid.data(), 64);

    for (int64_t t; (t = st.next_x.fetch_add(1, std::memory_order_relaxed)) < n_tokens; ) {
        to_x((const float *) ((const char *) x->data + t*n_embd*sizeof(float)), xq + t*size_x, n_embd);
        st.done_x.fetch_add(1, std::memory_order_release);
    }
    st.wait(st.done_x, n_tokens);

    // the rows of the gate and up projections of all experts
    for (int64_t i0, i1; st.take(st.next_e, n_exp*n_ff, n_ff, 8, nth, i0, i1); ) {
        const int     ie = (int) (i0/n_ff);
        const int64_t r0 = i0 - ie*n_ff;
        const int64_t r1 = i1 - ie*n_ff;
        const char * wg = (const char *) gate->data + pairs[first[ie]].e*gate->nb[2];
        const char * wu = (const char *) up->data   + pairs[first[ie]].e*up->nb[2];
        for (int64_t r = r0; r < r1; ++r) {
            for (int p = first[ie]; p < first[ie + 1]; ++p) {
                const char * xp = xq + pairs[p].t*size_x;
                tg->vec_dot(n_embd, &st.gate[p*n_ff + r], 0, wg + r*gate->nb[1], 0, xp, 0, 1);
                tu->vec_dot(n_embd, &st.up  [p*n_ff + r], 0, wu + r*up->nb[1],   0, xp, 0, 1);
            }
        }
        // the last part of an expert: its activation
        if (st.done_rows[ie].fetch_add(r1 - r0, std::memory_order_acq_rel) + r1 - r0 == n_ff) {
            for (int p = first[ie]; p < first[ie + 1]; ++p) {
                float * g = &st.gate[p*n_ff];
                ggml_vec_swiglu_f32(n_ff, g, g, &st.up[p*n_ff]);
                to_mid(g, midq + p*size_mid, n_ff);
            }
            st.done_e.fetch_add(1, std::memory_order_release);
        }
    }
    st.wait(st.done_e, n_exp);

    // the rows of the down projections, all experts together
    for (int64_t i0, i1; st.take(st.next_d, n_embd, n_embd, 16, nth, i0, i1); ) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            memset((float *) dst->data + t*n_embd + i0, 0, (i1 - i0)*sizeof(float));
        }
        for (int ie = 0; ie < n_exp; ++ie) {
            const char * wd = (const char *) down->data + pairs[first[ie]].e*down->nb[2];
            for (int64_t r = i0; r < i1; ++r) {
                for (int p = first[ie]; p < first[ie + 1]; ++p) {
                    float v;
                    td->vec_dot(n_ff, &v, 0, wd + r*down->nb[1], 0, midq + p*size_mid, 0, 1);
                    ((float *) dst->data)[pairs[p].t*n_embd + r] += pairs[p].w*v;
                }
            }
        }
    }
    st.leave(nth);
}

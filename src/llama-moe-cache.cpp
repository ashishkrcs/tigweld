#include "llama-moe-cache.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-backend-first.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

struct ggml_cgraph * ggml_backend_sched_next_host_graph(void); // in ggml-backend.cpp, for copy callbacks

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot, -1 if the slot has no memory now (see drop)
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t n_active = 0;         // slots that have memory

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    int32_t step   = 0;    // larger ubatches count the uses in steps of this many tokens, 0: a ubatch of any size is one use
    bool    sorted = true; // the lists are in the order of the last use

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token
    std::vector<int32_t>  n_rows;     // [n_expert] tokens of the current plan() that select expert e, only with costs

    // times to choose the misses that the CPU computes in a ubatch of more than a few tokens, in us
    struct costs {
        float upload; // of an expert to the device
        float read;   // of an expert from the RAM by the CPU
        float row;    // of a token and an expert on the CPU
        float device; // of a token and its experts on the device
    };

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        reset_slots(n_slots);
    }

    // empty all slots, keep the use statistics of the experts
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots) {
        this->n_slots = n_slots;
        this->empty   = n_slots;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
        n_active = n_slots;
    }

    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
    }

    // slot s loses its memory, its expert is no longer cached but keeps its use statistics
    // returns false if the slot was empty
    bool drop(int32_t s) {
        const int32_t key = key_of[s];
        if (key >= 0) {
            slot_map[key_layer(key)][key_expert(key)] = empty;
            key_of[s] = -1;
            n_filled--;
        }
        unlink(s);
        list_of[s] = -1;
        n_active--;
        return key >= 0;
    }

    // a dropped slot has memory again: empty, the next victim
    void add(int32_t s) {
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0]    = s;
        list_of[s] = 0;
        n_active++;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        unlink(s);

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // count the uses of a larger ubatch as if its tokens came in steps, the clock does not move
    void use_steps(int32_t il, const int32_t * ids, int64_t n_tokens, int32_t n_used) {
        const int64_t first = clock[il];
        for (int64_t it = 0; it < n_tokens; ++it) {
            clock[il] = first + it/step*step;
            for (int32_t k = 0; k < n_used; ++k) {
                const int32_t e = ids[it*n_used + k];
                GGML_ASSERT(e >= 0 && e < n_expert);
                if (const int32_t key = make_key(il, e); last_use[key] != clock[il]) {
                    use(il, key);
                }
            }
        }
        clock[il] = first;
        sorted    = false;
    }

    // the lists in the order of the last use again, unused slots stay first
    void sort_lists() {
        std::vector<std::pair<int64_t, int32_t>> order; // -age, slot
        order.reserve(n_filled);
        for (int32_t s = 0; s < n_slots; ++s) {
            if (list_of[s] >= 0 && key_of[s] >= 0) {
                order.push_back({ last_use[key_of[s]] - clock[key_layer(key_of[s])], s });
            }
        }
        std::sort(order.begin(), order.end());
        for (const auto & [_, s] : order) {
            move(s, crf[key_of[s]] >= 1.0f ? class_of(key_of[s]) : 0);
        }
        sorted = true;
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // the victim for an upload ahead of its use, after the plan() of layer il whose experts the device may still read: -1 if none
    // keep(layer, expert) protects more experts
    template <typename F>
    int32_t victim_ahead(int32_t il, F && keep) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                if (is_selected(il, key) || keep(key_layer(key), key_expert(key))) {
                    continue;
                }
                const double score = std::ldexp((double) (clock[key_layer(key)] - last_use[key]), -c);
                if (score > res_score) {
                    res       = s;
                    res_score = score;
                }
                break;
            }
        }
        return res;
    }

    // slot s gets expert e of layer il, which was not cached
    void put(int32_t s, int32_t il, int32_t e) {
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        } else {
            n_filled++;
        }
        const int32_t key = make_key(il, e);
        key_of[s]       = key;
        slot_map[il][e] = s;
        move(s, crf[key] >= 1.0f ? class_of(key) : 0);
    }

    // slot s is the next victim
    void demote(int32_t s) {
        unlink(s);
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0]    = s;
        list_of[s] = 0;
    }

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    // cpu_rest, for a pool: then the CPU gets the misses that do not fit
    // with costs, for a pool: the CPU gets the misses with the fewest tokens, as many as it computes while the device gets and computes the others
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu, bool cpu_rest, const costs * cost,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        const bool tight = uniq.size() > (size_t) n_active;
        if (tight && !cpu_rest) {
            return false;
        }

        int32_t * slots = slot_map[il];

        const bool steps = step > 0 && n_tokens > 2*step;
        if (steps) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            use_steps(il, ids, n_tokens, n_used);
        } else if (!sorted) {
            sort_lists();
        }

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            if (!steps) {
                use(il, key);
            }
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        if (cost != nullptr) {
            n_rows.assign(n_expert, 0);
            for (size_t i = 0; i < n_ids; ++i) {
                n_rows[ids[i]]++;
            }
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) { return n_rows[a] != n_rows[b] ? n_rows[a] < n_rows[b] : a < b; });
            size_t n_c = 0;
            float t_cpu = 0.0f;
            float best  = misses.size()*cost->upload + n_tokens*cost->device;
            for (size_t i = 0; i < misses.size(); ++i) {
                t_cpu += std::max(cost->read, n_rows[misses[i]]*cost->row);
                const float t = std::max(t_cpu, (misses.size() - i - 1)*cost->upload + n_tokens*cost->device);
                if (t <= best) {
                    best = t;
                    n_c  = i + 1;
                }
            }
            for (size_t i = 0; i < n_c; ++i) {
                slots[misses[i]] = n_slots;
                cpu.push_back({ misses[i], n_slots });
            }
            misses.erase(misses.begin(), misses.begin() + n_c);
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = cost == nullptr ? std::min(n_cpu(misses.size()), misses.size()) : 0;
        if (tight) {
            // the hits keep their slots
            n_c = std::max(n_c, misses.size() - std::min(misses.size(), n_active - n_hit));
        }
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero && tight) {
                    z = 0; // a pool has no zero slots, the device skips the expert
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// copy of the graph of t in ctx: the tensors in map are replaced, the host weights are kept, nullptr if the graph has any other leaf
static ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    const auto it = map.find(t);
    if (it != map.end()) {
        return it->second;
    }
    if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
        return llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    }

    // the sources first: the nodes of the copy are allocated in the order of the context
    ggml_tensor * src[GGML_MAX_SRC] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr && (src[j] = llama_moe_cache_copy_graph(ctx, t->src[j], map)) == nullptr) {
            return nullptr;
        }
    }
    ggml_tensor * view_src = nullptr;
    if (t->view_src != nullptr && (view_src = llama_moe_cache_copy_graph(ctx, t->view_src, map)) == nullptr) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    memcpy(res->nb, t->nb, sizeof(t->nb));
    memcpy(res->op_params, t->op_params, sizeof(t->op_params));
    res->op        = t->op;
    res->flags     = t->flags;
    res->view_src  = view_src;
    res->view_offs = t->view_offs;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        res->src[j] = src[j];
    }
    ggml_set_name(res, t->name);
    map[t] = res;
    return res;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // the group that a device caches in its compute buffer
    struct borrowed {
        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t buf      = nullptr;
        const void *          data     = nullptr;
        size_t                buf_size = 0;

        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t n_bytes = 0;
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_fixed = 0; // slots that always have memory
        moe_cache_lru lru;

        // a pool of the elastic cache (see init_pools): a slot holds all the tensors of an expert, slot s is at base + pos[s]*stride
        size_t stride = 0;            // 0 if the group is not a pool
        double share  = 0.0;          // of the memory for slots, relative to the other pools
        ggml_tensor * own = nullptr;  // memory of the first n_fixed slots
        uint8_t * base = nullptr;
        std::vector<int32_t> pos;     // [n_slots]

        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        bool host_sum = false;              // the graphs with a CPU part compute it with build_host_sum
        ggml_tensor host[3] = {};           // gate, up and down experts of the host sum, copies because the graph can be freed
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;

        // in a pool, slot_map has the positions of the slots, -1 for the experts that the device does not compute
        std::vector<int32_t> slots;         // [n_expert] slot map of the LRU
        std::vector<ggml_tensor *> cached;  // the tensors that the graphs read, one per expert tensor
    };

    // device memory of another owner, the cache keeps experts in the part that the owner does not use
    struct region {
        const void * owner;           // nullptr for the compute buffer
        ggml_tensor * tensor;         // of the owner, nullptr for the compute buffer
        uint8_t * base;
        size_t    size;
        size_t    row;                // bytes per row of the owner
        size_t    mark;               // the owner uses the bytes up to here
        bool      lent  = false;      // the bytes after the mark may not be zero
        int32_t   ig    = -1;         // the pool with its slots
        int32_t   first = 0;          // the slots are in the order of their addresses
        int32_t   n     = 0;
        size_t    used  = SIZE_MAX;   // the mark that the owner wants, see ab
    };

    // TIGWELD_MOE_CACHE_ELASTIC, see init_pools
    struct {
        int32_t level = 0;
        bool    draft = false;           // the draft context reads its layers from the cache, see init_pools
        int32_t max_pos = 0;             // positions of a pool
        ggml_context_ptr ctx;            // layer::cached
        std::vector<region> regions;     // of the other owners
        std::vector<region> compute;     // parts of the compute buffer
        ggml_gallocr_graph_range buf = {}; // the compute buffer of the parts, no base if unknown
        size_t  used_prev = 0;           // most that the small ubatches use of it, before and after the last change of buckets
        size_t  used_cur  = 0;
        int64_t n_small   = 0;
        bool    placed     = false;      // the regions have their slots
        bool    poison     = false;      // TIGWELD_MOE_CACHE_ELASTIC_POISON=1: fill the lent memory with NaNs, for tests
        int64_t n_place    = 0;
        int64_t n_drop     = 0;          // experts dropped because the owner needed the memory
        int32_t max_active = 0;

        size_t used_small() const { return std::max(used_prev, used_cur); }
    } el;

    // TIGWELD_SPARE_MIB=<at most>: more regions in memory that is free on the device now, each with a buffer of its own
    // they go back to the device before an image is encoded or when the device gets short of memory, their slots get memory again later
    struct spare_part {
        region r;
        ggml_backend_buffer_ptr buf;      // nullptr while the slots have no memory
        bool   dead = false;              // the device gave memory that the slots cannot reach
    };
    struct {
        size_t  size  = 0;                // of all the parts, 0 if off
        size_t  chunk = 56ull*1024*1024;  // TIGWELD_SPARE_CHUNK_MIB: of one part
        size_t  keep  = 200ull*1024*1024; // TIGWELD_SPARE_KEEP_MIB: memory that stays free
        int64_t next  = 0;                // the small ubatch that tries again
        std::vector<spare_part> parts;
        int32_t n_take = 0;
        int32_t n_back = 0;
        int64_t n_look = 0;               // questions for the free memory, and their time
        int64_t t_look = 0;
    } spare;

    struct guess {
        float   score;
        int32_t e;
    };

    // TIGWELD_MOE_CACHE_NEXT=<gguf>: a linear map from the expert input of a layer predicts the router of the next layer
    // the predicted experts that are not cached are uploaded on a stream of their own while the device goes on, see ahead_upload
    struct {
        ggml_context_ptr         ctx;
        ggml_backend_buffer_ptr  buf;
        std::vector<ggml_tensor *>      map;  // [n_layer] [n_embd, n_expert], the map from the layer to the next one, or nullptr
        std::vector<std::vector<float>> bias; // [n_layer] [n_expert]
        ggml_backend_ptr         backend;
        ggml_backend_event_ptr   event;
        int32_t k      = 12; // experts per token
        int32_t budget = 4;  // uploads per layer

        std::vector<float> pred;          // [n_expert*n_tokens] of the layer that runs
        std::vector<float> logits;        // [n_expert*n_tokens] of the router of the layer that runs, for memory
        int32_t il       = -1;            // the layer of pred, -1 if none
        int32_t n_tokens = 0;
        int32_t next     = -1;            // the layer that experts are for
        std::vector<guess>   top, todo;   // of predict
        std::vector<int32_t> experts;
        std::vector<uint8_t> likely;      // [n_expert]
        bool pending = false;             // the device may not have finished the uploads

        size_t n_up   = 0;
        size_t n_used = 0;
    } ahead;

    // TIGWELD_LATE_FILL=1: the CPU computes all misses of a small ubatch, those that enter the cache are uploaded on the second stream next to it
    struct late_fills {
        static constexpr int n_events = 128;
        bool    enabled = false;
        bool    at_next = false;          // TIGWELD_LATE_FILL=2: the uploads start with the next lookup, else with the host sum, which needs the RAM and the thread
        bool    keep    = false;          // TIGWELD_LATE_FILL=3: the uploads of the main context wait in kept until the CPU has nothing to do
        bool    all     = false;          // TIGWELD_LATE_FILL=4: also those for a pool with empty slots
        bool    cold    = false;          // the pool of todo had empty slots
        bool    pending = false;          // the device may not have finished the uploads
        int32_t il      = -1;             // the layer of todo
        std::vector<moe_cache_lru::fill> todo;
        uint64_t n      = 0;              // batches of uploads
        uint64_t waited = 0;              // the stream of the graphs waits for the batches up to this one
        std::vector<std::vector<uint64_t>> batch; // [n_group][n_slots] the batch that wrote the slot
        ggml_backend_event_ptr events[n_events];  // of the last batches, the older ones are done

        // the CPU part of a graph reads the RAM as fast as it can, and uploads next to it make it slower
        // so they start when the device computes the end of a graph or a draft. What is left goes with the lookups of the next graph of the main context
        struct item {
            int32_t il;
            moe_cache_lru::fill f;
        };
        std::vector<item> kept;           // in the order of the layers, those of this graph after those of the one before
        std::vector<moe_cache_lru::fill> next; // of late_go
        int32_t n_main   = 12;            // TIGWELD_LATE_PART=<n_main>,<n_draft>,<n_lookup>: uploads after a graph of the main context, after one of a draft and before a lookup
        int32_t n_draft  = 9;
        int32_t n_lookup = 1;
        int32_t il_last  = -1;            // the last lookup of the main context
        size_t  n_old    = 0;             // the first ones in kept, of the graph before
        size_t  n_kept   = 0;
        size_t  n_rest   = 0;             // uploads that went with the next graph
        size_t  n_lost  = 0;              // the slot was gone before the upload
    } late;

    // TIGWELD_L3_READ: the predicted experts that are not cached are read into the L3 cache while the device computes the next layer up to its experts
    // the members are used by a thread of the host sum until the job is done
    struct {
        int32_t n_per_domain = 0;         // threads per L3 cache
        int32_t il_job = -1;              // the layer of the job, only for the main thread, -1 if none
        int32_t il = 0;                   // the layer whose input made the prediction
        int32_t n_tokens = 0;
        int32_t n_slots  = 0;
        std::vector<float>   pred;
        std::vector<int32_t> slots;
        std::vector<guess>   top, todo;
        std::vector<uint8_t> likely;

        // TIGWELD_NEXT_MEMORY=<n>: the errors of the predictions at the last n tokens correct the next ones
        std::unique_ptr<ggml_cpu_moe_next, void (*)(ggml_cpu_moe_next *)> memory{ nullptr, ggml_cpu_moe_next_free };
        std::vector<float>   logits;      // of the router of layer il
        std::vector<uint8_t> cached;      // [n_expert]
        int32_t il_predicted = -1;        // the last layer with a prediction, its router has not run
        std::vector<int32_t> n_rows;      // of predict, [n_expert] the tokens that select each expert
        std::vector<int32_t> cached_too;  // read too, for balance

        size_t n_cpu  = 0;                // experts computed on the CPU after a prediction
        size_t n_seen = 0;                // of these, predicted
        size_t n_job  = 0;
    } reading;

    // TIGWELD_L3_FIRST=<file>: the experts that the first layer most likely selects for each token, no layer before it predicts them
    // int32 n_vocab, k, then [n_vocab][k] x (uint8 expert, int8 margin*8), best first
    struct {
        int32_t n_vocab = 0;
        int32_t k       = 0;
        std::vector<uint8_t> data;
    } first;

    // TIGWELD_HOST_AB=<variant>,<variant>,...:<n>[:<first>]: takes the next variant after every n small ubatches, to compare them in one process
    // a variant is a value of TIGWELD_HOST_FAST, then m if it uses the memory of the predictions and f if it reads ahead for the first and the last layer
    // prints the ms from the start of each of these ubatches to the start of the next one
    struct host_ab {
        struct variant {
            int  mode;
            bool memory;
            bool first;
        };
        std::vector<variant> variants;
        int64_t n_block = 1;
        int64_t offset  = 0;
        int64_t n       = 0;
        int64_t t_last  = 0;
        int     cur     = -1;
        std::vector<float> times; // since the last change

        host_ab() {
            const char * env = getenv("TIGWELD_HOST_AB");
            for (const char * p = env; p != nullptr && *p >= '0' && *p <= '9'; ) {
                variant v = { *p++ - '0', false, false };
                for (; *p == 'm' || *p == 'f'; ++p) {
                    (*p == 'm' ? v.memory : v.first) = true;
                }
                variants.push_back(v);
                if (*p == ',') {
                    p++;
                } else {
                    long long a = 1;
                    long long b = 0;
                    sscanf(p, ":%lld:%lld", &a, &b);
                    n_block = std::max(1ll, a);
                    offset  = std::max(0ll, b);
                    break;
                }
            }
        }

        const variant * now() const { return cur < 0 ? nullptr : &variants[cur]; }
        bool memory() const { return cur < 0 || now()->memory; }
        bool first()  const { return cur < 0 || now()->first; }
    } hab;

    void host_ab_next(uint32_t n_tokens) {
        if (hab.variants.empty() || n_tokens < 2 || n_tokens > max_ahead) {
            return;
        }
        const int64_t t = ggml_time_us();
        if (hab.n > 0) {
            hab.times.push_back((t - hab.t_last)/1e3f);
        }
        hab.t_last = t;
        const int i = (int) ((hab.n++/hab.n_block + hab.offset) % hab.variants.size());
        if (i == hab.cur) {
            return;
        }
        if (!hab.times.empty()) {
            std::string line;
            for (const float v : hab.times) {
                line += format(" %.2f", v);
            }
            fprintf(stderr, "[host-ab] %d:%s\n", hab.cur, line.c_str());
            hab.times.clear();
        }
        hab.cur = i;
        if (host_sum_state) {
            ggml_cpu_moe_state_set_mode(host_sum_state.get(), hab.now()->mode);
        }
    }

    // TIGWELD_BALANCE=1 or <device>,<pair>,<cpu>,<expert>,<row>,<read>: the CPU also computes cached experts of a small ubatch while that makes the layer shorter
    // times in us: the device needs device + pair*rows, the CPU cpu + expert + row*rows for each of its experts, and read more if the expert is not in the L3 cache
    struct {
        bool  on     = false;
        float device = 90.0f;
        float pair   = 3.0f;
        float cpu    = 32.0f;             // with a margin of 20 for the noise
        float expert = 33.0f;
        float row    = 2.5f;
        float read   = 15.0f;
        std::vector<int32_t> n_rows;      // [n_expert]
        std::vector<int32_t> experts;     // cached, but computed on the CPU in this graph
        size_t n         = 0;
        size_t n_experts = 0;
    } balance;

    // TIGWELD_PROMPT_STATS=<n>: larger ubatches count the uses of their experts in steps of 4 tokens, as the steps of a generation do
    // of a streamed ubatch only the last n tokens count, the device copies their experts to the host
    struct {
        int32_t n_max = 0;                // tokens per layer in buf
        ggml_backend_buffer_ptr buf;
        std::vector<int32_t> n;           // [stream.items] tokens of the last streamed ubatch in buf
        std::vector<int64_t> n_new;       // [stream.items] tokens of all the streamed ubatches since the last count
    } prompt;

    // TIGWELD_AB=<file>: each prompt reads its settings from the file, to compare them in one process
    // "<LEND_ALL> <SPARE> <LATE_FILL> <CPU share> <BALANCE> <PROMPT_STATS>", the switches of the process must be on for the parts that are compared
    struct {
        const char * path  = getenv("TIGWELD_AB");
        std::string  line;
        bool         lend  = true;
        bool         spare = true;
        bool         stats = true;
    } ab;

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // TIGWELD_MID_BATCH=<n>: the pools also serve ubatches of up to n tokens, the CPU computes the experts of few tokens (see moe_cache_lru::plan)
    // the CUDA backend reads the same variable: it does not offload the experts of these ubatches, for the layers that are not in a pool
    static int64_t max_lookup() {
        static const int64_t res = [] {
            const char * env = getenv("TIGWELD_MID_BATCH");
            return env != nullptr ? std::clamp<int64_t>(atoi(env), max_batch, 2048) : max_batch;
        }();
        return res;
    }

    static const moe_cache_lru::costs & mid_costs() {
        static const moe_cache_lru::costs res = [] {
            const auto get = [](const char * name, float def) {
                const char * env = getenv(name);
                return env != nullptr ? (float) atof(env) : def;
            };
            return moe_cache_lru::costs { get("TIGWELD_MID_UPLOAD", 112.0f), get("TIGWELD_MID_READ", 65.0f), get("TIGWELD_MID_ROW", 7.0f), get("TIGWELD_MID_DEVICE", 8.0f) };
        }();
        return res;
    }

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    // tokens per ubatch that upload experts ahead of their use
    static constexpr int64_t max_ahead = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    // of the host sums of all layers, which never run at the same time (see build_host_sum)
    std::unique_ptr<ggml_cpu_moe_state, void (*)(ggml_cpu_moe_state *)> host_sum_state{ nullptr, ggml_cpu_moe_state_free };
    int64_t host_sum_dims[2] = {}; // n_embd, n_ff

    std::vector<int32_t> ids;

    // pinned memory for the ids of small ubatches
    struct small_reads {
        static constexpr size_t size = 64*1024;
        ggml_backend_buffer_ptr buf;
        ggml_backend_event_ptr  event; // after the reads
        bool tried = false;
    } small;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // the CPU share of the lookups within the graph: the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;
            int32_t il       = -1;
            int64_t n_tokens = 0;
            int64_t n_in     = 0;
            size_t  expert_bytes = 0; // of one expert of the layer, all its matrices
            const int32_t * host_ids = nullptr; // the arguments of the call in the host memory
            const int32_t * selected = nullptr;
            const float   * input    = nullptr;
        };

        // TIGWELD_MOE_CACHE_PREFETCH=k: after the result of a layer is in the host memory, the part lets the device go on,
        // predicts the next layer's experts as the top k of its router for the input of this layer, and loads the rows of these experts
        // that each thread computes in the next layer into the caches of its CPU, until the device calls the host again
        struct prefetch {
            int32_t k = 0; // 0: off
            void * (*release)(void)   = nullptr; // see ggml_backend_cuda_host_call_release
            bool   (*waiting)(void *) = nullptr;
            ggml_context_ptr           ctx;
            ggml_backend_buffer_ptr    buf;
            std::vector<ggml_tensor *> router; // [n_layer] Q8_0 copy of the router of the layers that are predicted, else nullptr
            void *  handle    = nullptr;       // of the call that runs, if it was released and the thread may hold it
            int64_t t_release = 0;
            std::atomic<size_t> touched{0};
            // the experts predicted for the next call, for the stats
            int32_t il       = -1;
            int64_t n_tokens = 0;
            std::vector<int32_t> experts;
        } pf;

        // TIGWELD_MOE_CACHE_HOST_STATS=1: timing of the calls, printed every 4096 calls
        struct timing {
            int64_t n       = 0;
            int64_t n_gap   = 0;
            double  cpu_us  = 0.0; // from the start of serve() until the device goes on
            double  gap_us  = 0.0; // from the previous call until this one
            double  experts = 0.0;
            double  bytes   = 0.0;
            double  touched = 0.0;
            int64_t n_pred  = 0;   // calls with a prediction
            double  pred    = 0.0; // predicted experts
            double  hit_cpu = 0.0; // predicted experts among the misses on the CPU
            double  n_cpu   = 0.0;
            double  hit_sel = 0.0; // predicted experts among the selected ones
            double  n_sel   = 0.0;
        };
        bool    stats   = false;
        int64_t n_calls = 0;
        int64_t t_done  = 0; // when the device went on after the last call
        std::array<timing, max_in_graph> timings; // by tokens

        // TIGWELD_MOE_CACHE_HOST_DUMP=path: the selected experts, the misses on the CPU and the input of each call, for a study of predictors
        FILE * dump = nullptr;

        bool    ok = false;
        int32_t id = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        size_t    size       = 0;
        size_t    off_result = 0;

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
    } hp;

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // TIGWELD_STREAM=1: the large ubatches read all the experts of a layer from a ring in the own memory of the pools
    // the next layers go there on the queue of the uploads ahead while the device computes, so the device does not wait for them
    // the experts have the layout of the model there, so the matmuls are the same as with the copies of the scheduler
    struct expert_stream {
        struct item {
            int32_t il;
            int32_t first; // of its parts
            std::vector<ggml_tensor *> experts; // in the ring, as layer::experts
            ggml_tensor * map;                  // the slot map: each expert is at its own index
            ggml_backend_event_ptr uploaded;
        };
        // a tensor of an item
        struct part {
            int32_t item;
            size_t  offs;
            size_t  size;
            int32_t after; // the last of the earlier items that use the same memory, -1 if there is none
        };
        std::vector<item> items; // in the order of the layers
        std::vector<part> parts; // in the order of the uploads
        std::vector<int32_t> item_of; // [n_layer] -1 if the layer has none
        std::unordered_map<const ggml_tensor *, int32_t> of_map;

        ggml_context_ptr ctx;
        ggml_context_ptr ctx_host;
        ggml_backend_buffer_ptr buf_host;
        ggml_backend_event_ptr computed;

        size_t  size   = 0;     // of the ring
        bool    active = false; // the ring has streamed experts, its slots are dropped
        bool    pending = false;
        int32_t next   = 0;     // the first part that is not uploaded in this ubatch
        int32_t last   = -1;    // the last item that this ubatch used
        std::vector<std::pair<int32_t, int32_t>> dropped; // group, slot

        size_t n_ubatch = 0;
        size_t bytes_up = 0;
    } stream;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<llama_moe_cache_scales> scale_banks;
        };

        borrow_input(impl * cache) : cache(cache), devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // the borrowed groups do not change after the first llama_context::sched_reserve
        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        std::vector<device_banks> devs;
    };

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches

    int32_t n_layer_main = 0; // without the nextn layers

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            n_layer_main((int32_t) model.hparams.n_layer()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // the largest ubatch that no device offloads from the host experts
        borrow_n_tokens = (uint32_t) max_batch;
        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
        struct physical_owner {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            std::vector<llama_moe_cache_scales> scales;
        };
        std::unordered_map<const ggml_tensor *, std::vector<physical_owner>> phys_owners;

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }

            auto & owners = phys_owners[experts[0]];
            const auto it_owner = std::find_if(owners.begin(), owners.end(), [&](const physical_owner & owner) {
                return owner.id == id && owner.experts == experts && owner.scales == scales;
            });
            if (it_owner != owners.end()) {
                layers[il].phys_il = it_owner->il;
                continue;
            }

            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }

            layers[il].phys_il = (int32_t) il;
            owners.push_back({ (int32_t) il, id, experts, scales });
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) +
                    (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
                it->host_bytes += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        const bool has_duplicates = std::any_of(layers.begin(), layers.end(), [&](const layer & l) { return l.phys_il >= 0 && l.phys_il != (int32_t) (&l - layers.data()); });

        // the CPU share reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, the CPU share of the misses is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            if (g.stride > 0) {
                return GGML_PAD(g.stride*n_slots, alignment);
            }
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * env = getenv("TIGWELD_BALANCE"); env != nullptr && atof(env) > 0) {
            auto & b = balance;
            b.on = true;
            if (strchr(env, ',') != nullptr) {
                sscanf(env, "%f,%f,%f,%f,%f,%f", &b.device, &b.pair, &b.cpu, &b.expert, &b.row, &b.read);
            }
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with Hadamard-folded experts,
        // and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const char * env_verify   = getenv("TIGWELD_MOE_CACHE_VERIFY");
        vf.every = env_verify != nullptr ? atoi(env_verify) : 0;
        bool in_graph = trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        // TIGWELD_MOE_CACHE_ELASTIC=1: pools of slots, 2: also slots in the compute buffer, 3: also slots in the KV cache
        if (const char * env = getenv("TIGWELD_MOE_CACHE_ELASTIC"); env != nullptr && atoi(env) > 0) {
            const char * why = has_duplicates || !model.hdmd.rot.empty() ? "the layers share or rotate their experts" : init_pools();
            if (why != nullptr) {
                LLAMA_LOG_WARN("%s: TIGWELD_MOE_CACHE_ELASTIC is ignored: %s\n", __func__, why);
            } else {
                in_graph = false;
                el.level = atoi(env);
                const char * env_poison = getenv("TIGWELD_MOE_CACHE_ELASTIC_POISON");
                el.poison = env_poison != nullptr && atoi(env_poison) != 0;
                if (const char * env_spare = getenv("TIGWELD_SPARE_MIB"); env_spare != nullptr && el.level >= 2 && !no_alloc) {
                    spare.size = (size_t) std::max(0, atoi(env_spare))*1024*1024;
                }
                if (const char * env_keep = getenv("TIGWELD_SPARE_KEEP_MIB")) {
                    spare.keep = (size_t) std::max(0, atoi(env_keep))*1024*1024;
                }
                if (const char * env_chunk = getenv("TIGWELD_SPARE_CHUNK_MIB")) {
                    spare.chunk = (size_t) std::max(2, atoi(env_chunk))*1024*1024;
                }
            }
        }

        // TIGWELD_MOE_CACHE_MIN_SLOTS=1: a host group whose share is less than n_expert_used slots gets that many first,
        // the rest of the device budget is split among the other groups, so no host layer is left out of the cache
        const char * env_min_slots = getenv("TIGWELD_MOE_CACHE_MIN_SLOTS");
        const bool min_slots = env_min_slots != nullptr && atoi(env_min_slots) != 0;
        std::vector<double> dev_budget(devices.size(), 0.0);
        std::vector<size_t> dev_host(devices.size(), 0);
        std::vector<char>   forced(groups.size(), 0);
        for (size_t id = 0; id < devices.size(); ++id) {
            dev_budget[id] = split_sum > 0.0 ? (double) size*devices[id].split/split_sum : 0.0;
            dev_host[id]   = devices[id].host_bytes;
        }
        if (min_slots) {
            const std::vector<double> share = dev_budget;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                const size_t  need = alloc_size(g, n_expert_used);
                if (g.stride == 0 && g.host && g.host_bytes > 0 && (double) need > share[g.id]*g.host_bytes/devices[g.id].host_bytes) {
                    forced[ig] = 1;
                    LLAMA_LOG_INFO("%s: MoE cache min slots for %zu layers, %.2f MiB\n", __func__, g.layers.size(), need/1024.0/1024.0);
                    dev_budget[g.id] = std::max(0.0, dev_budget[g.id] - (double) need);
                    dev_host[g.id]  -= g.host_bytes;
                }
            }
        }

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        const double share_sum = std::accumulate(groups.begin(), groups.end(), 0.0, [](double sum, const group & g) { return sum + g.share; });
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = forced[ig] ? alloc_size(g, n_expert_used) : g.stride > 0 ? (size_t) (dev_budget[g.id]*g.share/share_sum) :
                dev_host[g.id] > 0 ? (size_t) (dev_budget[g.id]*g.host_bytes/dev_host[g.id]) : 0;
            const int32_t max_slots = g.layers.size()*n_expert;
            // TIGWELD_POOL_MIN_SLOTS=<n>: a pool gets at least n slots, also if that is more than its part of the budget
            if (const char * env = getenv("TIGWELD_POOL_MIN_SLOTS"); env != nullptr && g.stride > 0) {
                g.n_slots = std::min(max_slots, std::max(0, atoi(env)));
            }
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.n_fixed = g.n_slots;
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            if (const char * env = getenv("TIGWELD_PROMPT_STATS"); g.stride > 0 && env != nullptr && atoi(env) > 0) {
                g.lru.step = 4;
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            if (g.stride > 0) {
                g.own = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, g.n_slots*g.stride);
                ggml_format_name(g.own, "moe_cache.%zu", ig);
            }
            for (size_t ip = 0; ip < g.ref.size() && g.stride == 0; ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size() && g.stride > 0; ++ip) {
                    // not a view: one tensor over all the slots, wherever they are
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * cached  = ggml_new_tensor_3d(el.ctx.get(), w->type, w->ne[0], w->ne[1], el.max_pos);
                    cached->nb[2] = g.stride;
                    cached->nb[3] = g.stride*el.max_pos;
                    ggml_format_name(cached, "moe_cache.%s", w->name);
                    l.cached.push_back(cached);
                    set_binding(w, { g.id, il, (int32_t) ip, cached, {} });
                }
                for (size_t ip = 0; ip < l.experts.size() && g.stride == 0; ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (const group & g : groups) {
                set_unit_input_scales(g);
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        if (g.stride > 0) {
                            layers[il].slots.resize(layers[il].slot_map->ne[1]);
                            slots = layers[il].slots.data();
                        }
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }
        for (group & g : groups) {
            if (g.stride > 0 && g.n_slots > 0) {
                bind_pool(g, no_alloc);
            }
        }

        // with a CPU share, the device leaves misses to the host part
        if (in_graph && n_zero > 0) {
            in_graph = init_host_part(no_alloc);
            if (in_graph && !no_alloc) {
                init_host_extras(model);
            }
        }

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
                layers[il].ig            = layers[pil].ig;
                layers[il].slot_map      = layers[pil].slot_map;
                layers[il].slot_map_cpu  = layers[pil].slot_map_cpu;
                layers[il].cpu_map       = layers[pil].cpu_map;
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0 || !g.host) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // the fill within the graph reads the data of the host experts
            if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            init_dev((int32_t) ig, no_alloc);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (const char * env = getenv("TIGWELD_STREAM"); env != nullptr && atoi(env) != 0) {
            if (const char * why = el.level > 0 ? init_stream(no_alloc) : "it needs TIGWELD_MOE_CACHE_ELASTIC") {
                stream.items.clear();
                stream.parts.clear();
                stream.item_of.clear();
                LLAMA_LOG_WARN("%s: TIGWELD_STREAM is ignored: %s\n", __func__, why);
            }
        }

        if (const char * path = getenv("TIGWELD_MOE_CACHE_NEXT"); path != nullptr && *path != '\0' && el.level > 0 && !no_alloc && std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            init_ahead(path);
        }
    }

    // the elastic cache
    //
    // MUL_MAT_ID reads expert id at data + id*nb[2] and skips an id of -1, so the slots of a cache can be anywhere in the device memory
    // a pool has slots of one size for layers of different layouts: first its own memory, then the regions of other owners
    // an owner sets a mark before it writes to its memory: the slots up to the mark are dropped, the ones after it are in use

    // the positive numbers of a list in the environment, empty if there is none
    static std::vector<float> env_floats(const char * name) {
        std::vector<float> res;
        const char * env = getenv(name);
        for (char * end = nullptr; env != nullptr && *env != '\0'; env = *end == ',' ? end + 1 : end) {
            const float x = strtof(env, &end);
            if (end == env || !(x > 0.0f)) {
                throw std::runtime_error(format("%s: not a list of positive numbers", name));
            }
            res.push_back(x);
        }
        return res;
    }

    // replaces the groups by pools, returns the reason if the model or the device does not allow it
    const char * init_pools() {
        if (devices.size() != 1 || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend))), "CUDA") != 0) {
            return "it needs one CUDA device";
        }

        struct layout {
            size_t size;       // of an expert
            size_t blocks;     // common multiple of the block sizes of its tensors
            size_t block_min;
            const group * g;
            int32_t n_layers;  // without the layers of draft models, which the main graph does not compute
        };
        std::vector<layout> layouts;
        std::vector<layout> layouts_draft; // only for draft models
        for (const group & g : groups) {
            if (!g.host || g.n_scalar > 0 || g.ref[0]->ne[2] != groups[0].ref[0]->ne[2]) {
                return "the experts are not in host memory, have scales or differ in number";
            }
            layout l = { 0, 4, SIZE_MAX, &g, 0 }; // the kernels read blocks of 4*n bytes as 32-bit values
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                // without padding of the rows, no kernel reads past the end of an expert
                if (g.scale_rows[ip][0] > 0 || g.scale_rows[ip][1] > 0 || t->ne[0] % 512 != 0 || !ggml_is_contiguous(t)) {
                    return "the experts have scales or rows that need padding";
                }
                l.size     += GGML_PAD(t->nb[2], 4);
                l.blocks    = std::lcm(l.blocks, t->nb[0]);
                l.block_min = std::min(l.block_min, t->nb[0]);
            }
            l.n_layers = (int32_t) std::count_if(g.layers.begin(), g.layers.end(), [&](int32_t il) { return il < n_layer_main; });
            (l.n_layers > 0 ? layouts : layouts_draft).push_back(l);
        }
        std::sort(layouts.begin(), layouts.end(), [](const layout & a, const layout & b) { return a.size < b.size; });

        // layouts [0, n0) in the first pool, [n0, n1) in the second one, the larger ones are not cached
        // the hit rate grows about with the square root of the cached part of the experts, so compare the cached bytes per root of the slot bytes
        auto stride_of = [&](size_t i0, size_t i1) {
            size_t blocks = 1;
            for (size_t i = i0; i < i1; ++i) {
                blocks = std::lcm(blocks, layouts[i].blocks);
            }
            return i1 > i0 ? (layouts[i1 - 1].size + blocks - 1)/blocks*blocks : 0;
        };
        double best = 0.0;
        size_t best_n0 = 0;
        size_t best_n1 = 0;
        for (size_t n1 = 1; n1 <= layouts.size(); ++n1) {
            for (size_t n0 = 0; n0 < n1; ++n0) {
                double bytes  = 0.0;
                double weight = 0.0;
                for (size_t i = 0; i < n1; ++i) {
                    bytes  += (double) layouts[i].n_layers*layouts[i].size;
                    weight += (double) layouts[i].n_layers*(i < n0 ? stride_of(0, n0) : stride_of(n0, n1));
                }
                const double score = bytes/std::sqrt(weight);
                if (score > best) {
                    best    = score;
                    best_n0 = n0;
                    best_n1 = n1;
                }
            }
        }
        if (best_n1 == 0) {
            return "no layers";
        }

        // TIGWELD_MOE_CACHE_REST=1: one more pool for the layers that are left out, also for those of the draft model
        const char * env_rest = getenv("TIGWELD_MOE_CACHE_REST");
        el.draft = env_rest != nullptr && atoi(env_rest) != 0;
        size_t n_end = best_n1;
        if (el.draft) {
            layouts.insert(layouts.end(), layouts_draft.begin(), layouts_draft.end());
            std::sort(layouts.begin() + best_n1, layouts.end(), [](const layout & a, const layout & b) { return a.size < b.size; });
            n_end = layouts.size();
        }

        // TIGWELD_POOL_WEIGHTS=<w>,<w>,..: a pool with a higher weight caches more of its experts
        const std::vector<float> weights = env_floats("TIGWELD_POOL_WEIGHTS");

        const int64_t n_expert = groups[0].ref[0]->ne[2];
        size_t n_tensors   = 0;
        size_t host_bytes  = 0;
        size_t max_pos     = 65536;
        size_t dev_free    = 0;
        size_t dev_total   = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(devices[0].backend), &dev_free, &dev_total);
        std::vector<group> pools;
        for (const auto & [i0, i1] : { std::make_pair((size_t) 0, best_n0), std::make_pair(best_n0, best_n1), std::make_pair(best_n1, n_end) }) {
            if (i0 == i1) {
                continue;
            }
            group & pool = pools.emplace_back();
            pool.id     = 0;
            pool.ref    = layouts[i0].g->ref;
            pool.stride = stride_of(i0, i1);
            for (size_t i = i0; i < i1; ++i) {
                for (int32_t il : layouts[i].g->layers) {
                    if (il < n_layer_main || i0 >= best_n1) {
                        pool.layers.push_back(il);
                        n_tensors += layouts[i].g->ref.size();
                    }
                }
                // the kernels compute the offset of an expert in blocks as an int32
                max_pos = std::min(max_pos, (size_t) INT32_MAX/(pool.stride/layouts[i].block_min));
            }
            // MUL_MAT_ID of more than a few tokens takes time for each position, so only those in reach: the device memory on both sides, twice
            max_pos = std::min(max_pos, std::max<size_t>(1024, 4*dev_total/pool.stride));
            std::sort(pool.layers.begin(), pool.layers.end());
            pool.host_bytes = pool.layers.size()*n_expert*pool.stride;
            host_bytes     += pool.host_bytes;
            pool.share      = pool.host_bytes*(pools.size() <= weights.size() ? weights[pools.size() - 1] : 1.0f);
            LLAMA_LOG_INFO("llama_moe_cache: elastic: pool of %zu layers, slots of %zu bytes\n", pool.layers.size(), pool.stride);
        }
        groups = std::move(pools);
        devices[0].host_bytes = host_bytes;
        el.max_pos = (int32_t) max_pos;
        el.ctx     = init_ctx(n_tensors);
        return nullptr;
    }

    // the first slots are in the own memory, in the middle of the positions, so that the other regions can be before or after it
    void bind_pool(group & g, bool no_alloc) {
        const int32_t first = no_alloc ? 0 : (int32_t) std::min<size_t>(el.max_pos/2, (uintptr_t) g.own->data/g.stride);
        GGML_ASSERT(first + g.n_fixed <= el.max_pos);
        g.base = no_alloc ? nullptr : (uint8_t *) g.own->data - first*g.stride;
        g.pos.resize(g.n_fixed);
        for (int32_t s = 0; s < g.n_fixed; ++s) {
            g.pos[s] = first + s;
        }
        for (int32_t il : g.layers) {
            size_t offs = 0;
            for (size_t ip = 0; ip < layers[il].cached.size(); ++ip) {
                ggml_tensor * cached = layers[il].cached[ip];
                cached->buffer = devices[g.id].buf.get();
                cached->data   = no_alloc ? nullptr : g.base + offs;
                offs += GGML_PAD(layers[il].experts[ip]->nb[2], 4);
            }
            GGML_ASSERT(offs <= g.stride);
        }
    }

    void init_first(const char * path) {
        FILE * f = ggml_fopen(path, "rb");
        int32_t head[2] = { 0, 0 };
        bool ok = f != nullptr && fread(head, sizeof(int32_t), 2, f) == 2 && head[0] > 0 && head[0] <= (1 << 24) && head[1] > 0 && head[1] <= 256;
        if (ok) {
            first.data.resize((size_t) 2*head[0]*head[1]);
            ok = fread(first.data.data(), 1, first.data.size(), f) == first.data.size();
            for (size_t i = 0; ok && i < first.data.size(); i += 2) {
                ok = first.data[i] < layers[0].slots.size();
            }
        }
        if (f != nullptr) {
            fclose(f);
        }
        if (!ok) {
            LLAMA_LOG_WARN("llama_moe_cache: cannot use %s, the experts of the first layer are not read ahead\n", path);
            first.data.clear();
            return;
        }
        first.n_vocab = head[0];
        first.k       = head[1];
        LLAMA_LOG_INFO("llama_moe_cache: the first %d experts of each token are read ahead for the first layer\n", first.k);
    }

    void init_ahead(const char * path) {
        gguf_init_params gp = { false, nullptr };
        ggml_context * ctx_file = nullptr;
        gp.ctx = &ctx_file;
        gguf_context_ptr gguf(gguf_init_from_file(path, gp));
        ggml_context_ptr file(ctx_file);
        if (!gguf) {
            LLAMA_LOG_WARN("llama_moe_cache: cannot read %s, TIGWELD_LATE_FILL and TIGWELD_L3_READ are off too\n", path);
            return;
        }
        const ggml_init_params ip = { ggml_tensor_overhead()*(layers.size() + 1), nullptr, true };
        ahead.ctx.reset(ggml_init(ip));
        ahead.map.assign(layers.size(), nullptr);
        ahead.bias.resize(layers.size());
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> todo;
        for (size_t il = 0; il + 1 < layers.size() && (int32_t) il + 1 < n_layer_main; ++il) {
            ggml_tensor * w = ggml_get_tensor(file.get(), format("moe_next.%zu.weight", il).c_str());
            ggml_tensor * b = ggml_get_tensor(file.get(), format("moe_next.%zu.bias",   il).c_str());
            if (w == nullptr || b == nullptr || layers[il].ig < 0 || layers[il + 1].ig < 0) {
                continue;
            }
            const int64_t n_embd   = layers[il].experts[0]->ne[0];
            const int64_t n_expert = layers[il + 1].slots.size();
            if (w->ne[0] != n_embd || w->ne[1] != n_expert || b->type != GGML_TYPE_F32 || ggml_nelements(b) != n_expert) {
                LLAMA_LOG_WARN("llama_moe_cache: %s does not fit the model, no uploads ahead, TIGWELD_LATE_FILL and TIGWELD_L3_READ are off too\n", path);
                ahead.map.clear();
                return;
            }
            ahead.map[il] = ggml_new_tensor_2d(ahead.ctx.get(), w->type, n_embd, n_expert);
            ggml_format_name(ahead.map[il], "moe_cache.next-%zu", il);
            ahead.bias[il].assign((const float *) b->data, (const float *) b->data + n_expert);
            todo.emplace_back(ahead.map[il], w);
        }
        ahead.buf.reset(todo.empty() ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(ahead.ctx.get(), devices[0].buft));
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        if (ahead.buf && !ahead.backend) {
            ahead.backend.reset(ggml_backend_dev_init(dev, nullptr));
        }
        ahead.event.reset(ahead.backend ? ggml_backend_event_new(dev) : nullptr);
        if (!ahead.event) {
            LLAMA_LOG_WARN("llama_moe_cache: no uploads ahead\n");
            ahead.map.clear();
            return;
        }
        ggml_backend_buffer_set_usage(ahead.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [t, w] : todo) {
            ggml_backend_tensor_set(t, w->data, 0, ggml_nbytes(w));
        }
        if (const char * env = getenv("TIGWELD_MOE_CACHE_NEXT_K")) {
            ahead.k = std::max(1, std::min(64, atoi(env)));
        }
        if (const char * env = getenv("TIGWELD_MOE_CACHE_NEXT_N")) {
            ahead.budget = std::max(0, std::min(32, atoi(env)));
        }
        if (const char * env = getenv("TIGWELD_LATE_FILL")) {
            late.enabled = atoi(env) != 0;
            late.at_next = atoi(env) == 2;
            late.keep    = atoi(env) == 3 || atoi(env) == 4;
            late.all     = atoi(env) == 4;
            if (const char * part = getenv("TIGWELD_LATE_PART")) {
                sscanf(part, "%d,%d,%d", &late.n_main, &late.n_draft, &late.n_lookup);
            }
            for (auto & e : late.events) {
                e.reset(late.enabled ? ggml_backend_event_new(dev) : nullptr);
                late.enabled = late.enabled && e != nullptr;
            }
            late.batch.resize(groups.size());
        }
        if (const char * env = getenv("TIGWELD_L3_READ")) {
            reading.n_per_domain = std::max(0, std::min(4, atoi(env)));
        }
        if (const char * env = getenv("TIGWELD_NEXT_MEMORY"); env != nullptr && atoi(env) > 0 && reading.n_per_domain > 0) {
            size_t n_expert = 0;
            for (const auto & b : ahead.bias) {
                n_expert = std::max(n_expert, b.size());
            }
            if (std::all_of(ahead.bias.begin(), ahead.bias.end(), [&](const auto & b) { return b.empty() || b.size() == n_expert; })) {
                reading.memory.reset(ggml_cpu_moe_next_new((int) layers.size(), (int) n_expert, n_expert_used, std::min(atoi(env), 4096)));
            }
        }
        if (const char * env = getenv("TIGWELD_L3_FIRST"); env != nullptr && *env != '\0' && reading.n_per_domain > 0) {
            init_first(env);
        }
        LLAMA_LOG_INFO("llama_moe_cache: the experts of %zu layers are uploaded ahead, up to %d per layer from the top %d of each token, %.1f MiB of maps\n",
            todo.size(), ahead.budget, ahead.k, ggml_backend_buffer_get_size(ahead.buf.get())/1024.0/1024.0);
    }

    // the places of the layers in the ring, returns the reason if the ring is too small or the tensors do not allow it
    const char * init_stream(bool no_alloc) {
        ggml_backend_dev_t dev  = ggml_backend_get_device(devices[0].backend);
        const size_t alignment  = ggml_backend_buft_get_alignment(devices[0].buft);

        // the own memory of the pools is in one buffer, one pool after the other
        uint8_t * base = nullptr;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            stream.size += ggml_nbytes(g.own);
            if (!no_alloc && (base == nullptr || (uint8_t *) g.own->data < base)) {
                base = (uint8_t *) g.own->data;
            }
        }

        // TIGWELD_RING=1: each tensor has a place of its own, else the tensors of a layer are in one piece
        static const bool by_tensor = getenv("TIGWELD_RING") != nullptr && atoi(getenv("TIGWELD_RING")) != 0;

        const auto find_after = [&](size_t offs, size_t size) {
            int32_t after = -1;
            for (const auto & p : stream.parts) {
                if (p.offs < offs + size && offs < p.offs + p.size) {
                    after = std::max(after, p.item);
                }
            }
            return after;
        };
        // the place whose memory is free first, SIZE_MAX if there is none
        const auto find_offs = [&](int32_t item, size_t size) {
            size_t  best       = SIZE_MAX;
            int32_t best_after = item;
            const auto check = [&](size_t offs) {
                if (offs + size > stream.size) {
                    return;
                }
                const int32_t after = find_after(offs, size);
                if (after < best_after || (after == best_after && after < item && offs < best)) {
                    best       = offs;
                    best_after = after;
                }
            };
            check(0);
            check((stream.size - size)/alignment*alignment);
            for (const auto & p : stream.parts) {
                check(p.offs);
                check(p.offs + p.size);
                if (p.offs >= size) {
                    check(p.offs - size);
                }
            }
            return best;
        };

        size_t offs = 0;
        size_t n_tensors = 0;
        stream.item_of.assign(layers.size(), -1);
        for (int32_t il = 0; il < n_layer_main && il < (int32_t) layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || groups[l.ig].stride == 0 || groups[l.ig].n_slots == 0) {
                continue;
            }
            expert_stream::item it = {};
            it.il    = il;
            it.first = (int32_t) stream.parts.size();
            size_t size = 0;
            for (const ggml_tensor * w : l.experts) {
                if (ggml_backend_buft_get_alloc_size(devices[0].buft, w) != ggml_nbytes(w)) {
                    return "the experts need padding";
                }
                size += GGML_PAD(ggml_nbytes(w), alignment);
            }
            if (size > stream.size) {
                return "the cache is smaller than a layer";
            }
            if (offs + size > stream.size) {
                offs = 0;
            }
            const int32_t i = (int32_t) stream.items.size();
            for (const ggml_tensor * w : l.experts) {
                expert_stream::part p = {};
                p.item = i;
                p.size = GGML_PAD(ggml_nbytes(w), alignment);
                p.offs = by_tensor ? find_offs(i, p.size) : offs;
                if (p.offs == SIZE_MAX) {
                    return "the tensors of a layer do not fit in the cache";
                }
                p.after = find_after(p.offs, p.size);
                offs   += p.size;
                stream.parts.push_back(p);
            }
            if (!by_tensor) {
                int32_t after = -1;
                for (size_t j = it.first; j < stream.parts.size(); ++j) {
                    after = std::max(after, stream.parts[j].after);
                }
                for (size_t j = it.first; j < stream.parts.size(); ++j) {
                    stream.parts[j].after = after;
                }
            }
            n_tensors += l.experts.size();
            stream.item_of[il] = i;
            stream.items.push_back(std::move(it));
        }
        if (stream.items.empty()) {
            return "no layer is in a pool";
        }

        stream.ctx      = init_ctx(n_tensors);
        stream.ctx_host = init_ctx(stream.items.size());
        int32_t n_serial = 0;
        for (size_t i = 0; i < stream.items.size(); ++i) {
            auto & it = stream.items[i];
            bool serial = false;
            for (const ggml_tensor * w : layers[it.il].experts) {
                const auto & p = stream.parts[it.first + it.experts.size()];
                ggml_tensor * t = ggml_new_tensor(stream.ctx.get(), w->type, GGML_MAX_DIMS, w->ne);
                ggml_format_name(t, "moe_stream.%s", w->name);
                t->buffer = devices[0].buf.get();
                t->data   = no_alloc ? nullptr : base + p.offs;
                it.experts.push_back(t);
                serial = serial || (i > 0 && p.after == (int32_t) i - 1);
            }
            it.map = ggml_new_tensor_2d(stream.ctx_host.get(), GGML_TYPE_I32, 1, layers[it.il].experts[0]->ne[2]);
            ggml_format_name(it.map, "moe_stream.slot_map-%d", it.il);
            stream.of_map[it.map] = (int32_t) i;
            n_serial += serial;
        }
        stream.buf_host = llama_memory_bufs::alloc_buf(stream.ctx_host.get(), ggml_backend_cpu_buffer_type(), no_alloc, "MoE stream slot maps");
        ggml_backend_buffer_set_usage(stream.buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (no_alloc) {
            return nullptr;
        }

        for (auto & it : stream.items) {
            for (int32_t e = 0; e < (int32_t) it.map->ne[1]; ++e) {
                ((int32_t *) it.map->data)[e] = e;
            }
            it.uploaded.reset(ggml_backend_event_new(dev));
            if (it.uploaded == nullptr) {
                return "no events";
            }
        }
        stream.computed.reset(ggml_backend_event_new(dev));
        if (!ahead.backend) {
            ahead.backend.reset(ggml_backend_dev_init(dev, nullptr));
        }
        if (stream.computed == nullptr || ahead.backend == nullptr) {
            return "no second queue";
        }
        size_t n_unpinned = 0;
        for (const auto & it : stream.items) {
            for (const ggml_tensor * w : layers[it.il].experts) {
                n_unpinned += !pins.has(w) && ggml_backend_buffer_get_type(w->buffer) != ggml_backend_dev_host_buffer_type(dev);
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: ubatches of more than %d tokens stream the experts of %zu layers through %.2f MiB, %d layers wait for the one before, %zu tensors are not pinned\n",
            (int) max_lookup(), stream.items.size(), stream.size/1024.0/1024.0, n_serial, n_unpinned);

        if (const char * env = getenv("TIGWELD_PROMPT_STATS"); env != nullptr && atoi(env) > 0) {
            const int32_t n = std::min(atoi(env), 4096);
            prompt.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), stream.items.size()*n*n_expert_used*sizeof(int32_t)));
            if (prompt.buf) {
                prompt.n_max = n;
                prompt.n.assign(stream.items.size(), 0);
                prompt.n_new.assign(stream.items.size(), 0);
            }
        }
        return nullptr;
    }

    // true if the graph of an ubatch of n_tokens tokens reads the experts of layer il from the ring
    bool streams(int32_t il, int64_t n_tokens) const {
        return n_tokens > max_lookup() && il >= 0 && il < (int32_t) stream.item_of.size() && stream.item_of[il] >= 0;
    }

    // the next ubatch streams from item k on
    void stream_start(int32_t k) {
        if (!stream.active) {
            ahead_finish();
            const uint8_t * lo = (const uint8_t *) stream.items[0].experts[0]->data;
            const uint8_t * hi = lo + stream.size;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                for (int32_t s = 0; s < (g.n_slots > 0 ? g.n_fixed : 0); ++s) {
                    const uint8_t * p = g.base + g.pos[s]*g.stride;
                    if (p < hi && p + g.stride > lo && g.lru.list_of[s] >= 0) {
                        g.lru.drop(s);
                        stream.dropped.push_back({ (int32_t) ig, s });
                    }
                }
            }
            stream.active = true;
        }
        stream.next = stream.items[k].first;
        stream.last = k - 1;
        stream.n_ubatch++;
    }

    // the slots get their memory back
    void stream_end() {
        if (!stream.active) {
            return;
        }
        ggml_backend_synchronize(devices[0].backend);
        ahead_finish();
        // the first slots are the next victims
        for (size_t i = stream.dropped.size(); i-- > 0;) {
            groups[stream.dropped[i].first].lru.add(stream.dropped[i].second);
        }
        stream.dropped.clear();
        stream.active = false;
        prompt_count();
    }

    // the selected experts of the last tokens of item k, read by prompt_count() when the device is done
    void prompt_read(ggml_backend_t backend, int32_t k, const ggml_tensor * dst, ggml_cgraph * graph) {
        const ggml_tensor * sel = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && sel == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                sel = node->src[1];
            }
        }
        if (sel == nullptr || !ggml_is_contiguous(sel) || prompt.buf == nullptr) {
            return;
        }
        const size_t  size     = n_expert_used*sizeof(int32_t); // of a token
        const int64_t n_tokens = ggml_nelements(sel)/n_expert_used;
        const int32_t n        = (int32_t) std::min<int64_t>(n_tokens, prompt.n_max);
        prompt.n[k]      = n;
        prompt.n_new[k] += n_tokens;
        if (n > 0) {
            ggml_backend_tensor_get_async(backend, sel, (uint8_t *) ggml_backend_buffer_get_base(prompt.buf.get()) + k*prompt.n_max*size, (n_tokens - n)*size, n*size);
        }
    }

    // the device is done with the streamed ubatches
    void prompt_count() {
        for (size_t k = 0; k < prompt.n.size(); ++k) {
            if (prompt.n_new[k] == 0) {
                continue;
            }
            const int32_t il  = stream.items[k].il;
            const int32_t pil = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
            const int32_t * sel = (const int32_t *) ggml_backend_buffer_get_base(prompt.buf.get()) + k*prompt.n_max*n_expert_used;
            auto & lru = groups[layers[il].ig].lru;
            lru.clock[pil] += prompt.n_new[k] - prompt.n[k];
            lru.use_steps(pil, sel, prompt.n[k], n_expert_used);
            lru.clock[pil] += prompt.n[k];
            prompt.n[k]     = 0;
            prompt.n_new[k] = 0;
        }
    }

    // upload the tensors that have a free place once the device is done with the work that it has now: all the items before k
    // main: the queue of the graph, a draft model has its own
    void stream_upload(ggml_backend_t main, int32_t k) {
        ggml_backend_t side = ahead.backend.get();
        bool waited = false;
        for (; stream.next < (int32_t) stream.parts.size(); ++stream.next) {
            const auto & p  = stream.parts[stream.next];
            const auto & it = stream.items[p.item];
            if (p.item > k && p.after >= k) {
                break;
            }
            if (!waited) {
                ggml_backend_event_record(stream.computed.get(), main);
                ggml_backend_event_wait(side, stream.computed.get());
                waited = true;
            }
            // whole tensors: hundreds of small copies per layer take longer than the bytes that the cached experts would save
            const size_t ip = stream.next - it.first;
            const ggml_tensor * w = layers[it.il].experts[ip];
            ggml_backend_tensor_set_async(side, it.experts[ip], w->data, 0, ggml_nbytes(w));
            stream.bytes_up += ggml_nbytes(w);
            if (ip + 1 == it.experts.size()) {
                ggml_backend_event_record(it.uploaded.get(), side);
            }
            stream.pending = true;
        }
    }

    // item k is the next one that the graph computes
    void stream_use(ggml_backend_t main, int32_t k) {
        if (stream.active && k == stream.last) {
            // the next part of the ubatch reads the same layer: only the use of a later item can overwrite it
            ggml_backend_event_wait(main, stream.items[k].uploaded.get());
            return;
        }
        if (!stream.active || k <= stream.last) {
            stream_start(k);
        }
        stream.last = k;
        stream_upload(main, k);
        ggml_backend_event_wait(main, stream.items[k].uploaded.get());
    }

    // the uploads ahead write slots next to the graph: wait for them before a slot loses its memory
    void ahead_finish() {
        // a graph failed before its fills: their slots do not have the experts
        for (const auto & f : late.todo) {
            auto & lru = groups[layers[late.il].ig].lru;
            if (lru.list_of[f.slot] >= 0) {
                lru.drop(f.slot);
                lru.add(f.slot);
            }
        }
        late.todo.clear();
        for (const auto & k : late.kept) {
            if (late_valid(k)) {
                auto & lru = groups[layers[k.il].ig].lru;
                lru.drop(k.f.slot);
                lru.add(k.f.slot);
                late.n_lost++;
            }
        }
        late.kept.clear();
        late.n_old = 0;
        if (ahead.pending || late.pending || stream.pending) {
            ggml_backend_synchronize(ahead.backend.get());
            ahead.pending  = false;
            late.pending   = false;
            late.waited    = late.n;
            stream.pending = false;
        }
        ahead.il = -1;
    }

    // the experts that are not cached among the top ahead.k of each token, best first, by the margin to the last expert that the token would select
    void predict(const float * pred, const std::vector<float> & bias, int32_t n_tokens, const int32_t * slots, int32_t n_slots,
            std::vector<guess> & top, std::vector<guess> & todo, std::vector<uint8_t> & likely, std::vector<int32_t> * n_rows = nullptr) const {
        const int32_t n_expert = (int32_t) bias.size();
        const int32_t n_used   = n_expert_used;
        const int32_t k        = std::min(n_expert, std::max(ahead.k, n_used + 1));
        top.resize(n_expert);
        todo.clear();
        likely.assign(n_expert, 0);
        if (n_rows != nullptr) {
            n_rows->assign(n_expert, 0);
        }
        for (int32_t it = 0; it < n_tokens; ++it) {
            const float * y = pred + (size_t) it*n_expert;
            for (int32_t e = 0; e < n_expert; ++e) {
                top[e] = { y[e] + bias[e], e };
            }
            std::partial_sort(top.begin(), top.begin() + k, top.end(), [](const guess & a, const guess & b) { return a.score > b.score; });
            const float cut = 0.5f*(top[n_used - 1].score + top[n_used].score);
            for (int32_t i = 0; i < ahead.k && i < k; ++i) {
                const int32_t e = top[i].e;
                likely[e] = 1;
                if (n_rows != nullptr && i < n_used) {
                    (*n_rows)[e]++;
                }
                if (slots[e] < n_slots) {
                    continue;
                }
                const auto it_e = std::find_if(todo.begin(), todo.end(), [&](const guess & c) { return c.e == e; });
                if (it_e == todo.end()) {
                    todo.push_back({ top[i].score - cut, e });
                } else {
                    it_e->score = std::max(it_e->score, top[i].score - cut);
                }
            }
        }
        std::sort(todo.begin(), todo.end(), [](const guess & a, const guess & b) { return a.score != b.score ? a.score > b.score : a.e < b.e; });
    }

    // the cached experts that the CPU takes from the device, those that save the most for the time of the CPU first
    // n_rows: the rows that use each expert, on_cpu(e): the CPU has it already, in_l3(e): it was read ahead
    template <typename A, typename B>
    void balance_pick(const std::vector<int32_t> & n_rows, A && on_cpu, B && in_l3, std::vector<int32_t> & res) const {
        const auto & b = balance;
        const auto t_expert = [&](int32_t e) { return b.expert + b.row*n_rows[e] + (in_l3(e) ? 0.0f : b.read); };
        float t_dev = b.device;
        float t_cpu = b.cpu;
        res.clear();
        for (int32_t e = 0; e < (int32_t) n_rows.size(); ++e) {
            if (n_rows[e] == 0) {
                continue;
            }
            if (on_cpu(e)) {
                t_cpu += t_expert(e);
            } else {
                t_dev += b.pair*n_rows[e];
                res.push_back(e);
            }
        }
        std::sort(res.begin(), res.end(), [&](int32_t x, int32_t y) {
            const float vx = n_rows[x]*t_expert(y);
            const float vy = n_rows[y]*t_expert(x);
            return vx != vy ? vx > vy : x < y;
        });
        size_t n = 0;
        while (n < res.size() && t_cpu + t_expert(res[n]) <= t_dev - b.pair*n_rows[res[n]]) {
            t_cpu += t_expert(res[n]);
            t_dev -= b.pair*n_rows[res[n]];
            n++;
        }
        res.resize(n);
    }

    // the uploads of the last plan
    void late_upload() {
        if (!late.todo.empty()) {
            late_send(late.il, late.todo);
            late.todo.clear();
        }
    }

    // one batch of uploads
    void late_send(int32_t il, const std::vector<moe_cache_lru::fill> & fills) {
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        auto & batch = late.batch[l.ig];
        batch.resize(g.n_slots, 0);
        late.n++;
        for (const auto & f : fills) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_backend_tensor_set_async(ahead.backend.get(), l.cached[ip], (const uint8_t *) w->data + f.expert*w->nb[2], g.pos[f.slot]*g.stride, w->nb[2]);
            }
            batch[f.slot] = late.n;
        }
        ggml_backend_event_t event = late.events[late.n % late.n_events].get();
        if (late.n > (uint64_t) late.n_events) {
            ggml_backend_event_synchronize(event);
        }
        ggml_backend_event_record(event, ahead.backend.get());
        late.pending = true;
    }

    // the expert of a kept fill still has its slot
    bool late_valid(const late_fills::item & k) const {
        const layer & l   = layers[k.il];
        const auto  & lru = groups[l.ig].lru;
        return lru.key_of[k.f.slot] == lru.make_key(l.phys_il >= 0 ? l.phys_il : k.il, k.f.expert);
    }

    // the uploads of the last plan wait, those of a draft do not: the next draft can need them
    // while a pool gets its first experts there are too many of them
    void late_keep() {
        if (!late.keep || (late.cold && !late.all) || late.il >= n_layer_main) {
            late_upload();
            return;
        }
        for (const auto & f : late.todo) {
            late.kept.push_back({ late.il, f });
        }
        late.n_kept += late.todo.size();
        late.todo.clear();
    }

    // up to n of the kept uploads, the next graph needs the first layers first
    void late_go(size_t n) {
        size_t i = 0;
        while (i < late.kept.size() && n > 0) {
            const int32_t il = late.kept[i].il;
            late.next.clear();
            for (; i < late.kept.size() && late.kept[i].il == il && n > 0; ++i) {
                if (late_valid(late.kept[i])) {
                    late.next.push_back(late.kept[i].f);
                    n--;
                } else {
                    late.n_lost++;
                }
            }
            if (!late.next.empty()) {
                late_send(il, late.next);
            }
        }
        late.kept.erase(late.kept.begin(), late.kept.begin() + i);
        late.n_old -= std::min(late.n_old, i);
    }

    // before the lookup of layer il
    void late_lookup(int32_t il) {
        late_keep();
        if (late.keep && il < n_layer_main) {
            if (il <= late.il_last) { // a new graph
                late.n_old   = late.kept.size();
                late.n_rest += late.n_old;
                std::stable_sort(late.kept.begin(), late.kept.end(), [](const late_fills::item & a, const late_fills::item & b) { return a.il < b.il; });
            }
            late.il_last = il;
            // this graph reads the slots of its layers soon
            size_t n = 0;
            while (n < late.n_old && ((int32_t) n < late.n_lookup || late.kept[n].il <= il + 2)) {
                n++;
            }
            late_go(n);
        }
    }

    // runs on the main thread when a host sum starts
    void host_sum_side() {
        if (!late.at_next || late.il + 1 >= n_layer_main) { // no lookup follows the last layer
            late_keep();
        }
        ahead_upload();
    }

    // the graph waits for the uploads to the slots that it reads or that fills write
    void late_wait(ggml_backend_t backend, const layer & l, bool has_fills) {
        if (!late.pending) {
            return;
        }
        const group & g = groups[l.ig];
        const auto & batch = late.batch[l.ig];
        uint64_t last = has_fills ? late.n : 0;
        for (int32_t e : g.lru.uniq) {
            const int32_t s = l.slots[e];
            if (s < (int32_t) batch.size()) {
                last = std::max(last, batch[s]);
            }
        }
        if (last > late.waited) {
            if (last + late.n_events > late.n) {
                ggml_backend_event_wait(backend, late.events[last % late.n_events].get());
            }
            late.waited = last;
        }
    }

    // the router of layer reading.il has run: the errors of the prediction for it go to the memory, then the best guesses for the next layer
    int predict_memory(int32_t * experts, int n_max) {
        auto & r = reading;
        const auto & bias = ahead.bias[r.il];
        learn_memory(r.il, r.logits);
        r.cached.resize(bias.size());
        for (size_t e = 0; e < bias.size(); ++e) {
            r.cached[e] = r.slots[e] < r.n_slots;
        }
        const int n = ggml_cpu_moe_next_predict(r.memory.get(), r.il + 1, r.pred.data(), bias.data(), r.n_tokens, r.cached.data(), experts, std::min(n_max, 16));
        r.il_predicted = r.il + 1;
        r.todo.clear();
        for (int i = 0; i < n; ++i) {
            r.todo.push_back({ 0.0f, experts[i] });
        }
        return n;
    }

    void learn_memory(int32_t il, const std::vector<float> & logits) {
        if (!logits.empty() && reading.il_predicted == il) {
            ggml_cpu_moe_next_learn(reading.memory.get(), il, logits.data(), (int) (logits.size()/layers[il].slots.size()));
        }
        reading.il_predicted = -1;
    }

    // the threads of the host sum read the predicted experts of the next layer into the L3 cache
    void read_ahead(int32_t il) {
        auto & r = reading;
        const int32_t in = il + 1;
        if (r.n_per_domain == 0 || in >= (int32_t) layers.size() || !layers[in].host_sum || !ggml_cpu_moe_state_can_read(host_sum_state.get())) {
            return;
        }
        const layer & l = layers[in];
        r.pred     = ahead.pred;
        r.slots    = l.slots;
        r.n_slots  = groups[l.ig].n_slots;
        r.n_tokens = ahead.n_tokens;
        r.il       = il;
        r.il_job   = il;
        r.cached.clear();
        r.n_job++;
        r.logits.swap(ahead.logits);
        ahead.logits.clear();
        const ggml_cpu_moe_read_job job = { { l.host[0], l.host[1], l.host[2] }, [](void * data, int32_t * experts, int n_max) {
            auto & self = *(impl *) data;
            auto & r    = self.reading;
            if (r.memory && self.hab.memory()) {
                return self.predict_memory(experts, n_max);
            }
            self.predict(r.pred.data(), self.ahead.bias[r.il], r.n_tokens, r.slots.data(), r.n_slots, r.top, r.todo, r.likely, self.balance.on ? &r.n_rows : nullptr);
            r.cached_too.clear();
            if (self.balance.on) {
                self.balance_pick(r.n_rows, [&](int32_t e) { return r.slots[e] >= r.n_slots; }, [](int32_t) { return true; }, r.cached_too);
                // before the experts that no token selects by the prediction
                auto it = std::find_if(r.todo.begin(), r.todo.end(), [](const guess & c) { return c.score <= 0.0f; });
                for (int32_t e : r.cached_too) {
                    it = r.todo.insert(it, { 0.0f, e }) + 1;
                }
            }
            const int n = std::min((int) r.todo.size(), n_max);
            for (int i = 0; i < n; ++i) {
                experts[i] = r.todo[i].e;
            }
            return n;
        }, this };
        ggml_cpu_moe_state_read(host_sum_state.get(), &job);
    }

    // a small ubatch starts: wakes the threads of the host sum, they read the experts of the first layer while the device computes what comes before them
    void read_first(const int32_t * tokens, uint32_t n_tokens) {
        auto & r = reading;
        if (!host_sum_state || n_tokens == 0 || n_tokens > max_ahead || first.data.empty() || !hab.first()) {
            return;
        }
        ggml_cpu_moe_state_wake(host_sum_state.get());
        const layer & l = layers[0];
        if (tokens == nullptr || l.ig < 0 || !l.host_sum || !ggml_cpu_moe_state_can_read(host_sum_state.get())) {
            return;
        }
        r.todo.clear();
        for (uint32_t it = 0; it < n_tokens; ++it) {
            if (tokens[it] < 0 || tokens[it] >= first.n_vocab) {
                continue;
            }
            const uint8_t * p = &first.data[(size_t) 2*tokens[it]*first.k];
            for (int32_t i = 0; i < first.k; ++i) {
                const guess c = { (int8_t) p[2*i + 1]/8.0f, p[2*i] };
                if (l.slots[c.e] < groups[l.ig].n_slots) {
                    continue;
                }
                const auto it_e = std::find_if(r.todo.begin(), r.todo.end(), [&](const guess & b) { return b.e == c.e; });
                if (it_e == r.todo.end()) {
                    r.todo.push_back(c);
                } else {
                    it_e->score = std::max(it_e->score, c.score);
                }
            }
        }
        std::sort(r.todo.begin(), r.todo.end(), [](const guess & a, const guess & b) { return a.score != b.score ? a.score > b.score : a.e < b.e; });
        const ggml_cpu_moe_read_job job = { { l.host[0], l.host[1], l.host[2] }, [](void * data, int32_t * experts, int n_max) {
            const auto & todo = ((impl *) data)->reading.todo;
            const int n = std::min((int) todo.size(), n_max);
            for (int i = 0; i < n; ++i) {
                experts[i] = todo[i].e;
            }
            return n;
        }, this };
        if (ggml_cpu_moe_state_read(host_sum_state.get(), &job)) {
            ggml_cpu_moe_state_start_read(host_sum_state.get());
        }
    }

    // uploads the experts that ahead.pred predicts for the next layer
    // called after the plan of layer ahead.il, while the device computes its experts: it can still read their slots
    void ahead_upload() {
        const int32_t il = ahead.il;
        if (il < 0) {
            return;
        }
        ahead.il = -1;
        if (ahead.budget == 0) {
            return;
        }
        const int32_t in = il + 1;
        layer & l = layers[in];
        group & g = groups[l.ig];
        predict(ahead.pred.data(), ahead.bias[il], ahead.n_tokens, l.slots.data(), g.n_slots, ahead.top, ahead.todo, ahead.likely);
        const auto & todo = ahead.todo;

        ahead.next = in;
        ahead.experts.clear();
        for (size_t i = 0; i < todo.size() && (int32_t) i < ahead.budget; ++i) {
            // the experts of the plan are those of layer il only if it is in the same group, else no slot of the group is in use
            const int32_t s = g.lru.victim_ahead(layers[il].ig == l.ig ? il : -1, [&](int32_t layer, int32_t e) { return layer == in && ahead.likely[e]; });
            if (s < 0) {
                break;
            }
            g.lru.put(s, in, todo[i].e);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_backend_tensor_set_async(ahead.backend.get(), l.cached[ip], (const uint8_t *) w->data + todo[i].e*w->nb[2], g.pos[s]*g.stride, w->nb[2]);
            }
            ahead.experts.push_back(todo[i].e);
        }
        if (!ahead.experts.empty()) {
            ggml_backend_event_record(ahead.event.get(), ahead.backend.get());
            ahead.pending = true;
            ahead.n_up += ahead.experts.size();
        }
    }

    // give the regions their slots, all the slots are empty after this
    void elastic_place() {
        stream_end();
        ahead_finish();
        ggml_backend_synchronize(devices[0].backend);

        double weight = 0.0;
        for (const group & g : groups) {
            weight += g.share;
        }
        std::vector<double> bytes(groups.size(), 0.0);

        std::vector<std::vector<region *>> of(groups.size());
        auto give = [&](region & r, size_t ig) {
            r.ig    = (int32_t) ig;
            r.n     = 0;
            bytes[ig] += (double) r.size;
            of[ig].push_back(&r);
        };

        // the part of the compute buffer that the small ubatches do not use is split among the pools
        el.compute.clear();
        if (el.level >= 2 && el.buf.base != nullptr) {
            size_t offs = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const size_t rest = el.buf.size - std::min(el.buf.size, el.used_small());
                const size_t end  = ig + 1 == groups.size() ? el.buf.size : offs + (ig == 0 ? el.buf.size - rest : 0) + (size_t) (rest*(groups[ig].share/weight));
                el.compute.push_back({ nullptr, nullptr, (uint8_t *) el.buf.base + offs, end - offs, 1, end - offs });
                offs = end;
            }
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].n_fixed > 0) {
                    give(el.compute[ig], ig);
                }
            }
            std::fill(bytes.begin(), bytes.end(), 0.0);
        }

        // the others go to the pool with the least memory for its experts
        auto least = [&]() {
            size_t ib = groups.size();
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].n_fixed > 0 && (ib == groups.size() || bytes[ig]/groups[ig].share < bytes[ib]/groups[ib].share)) {
                    ib = ig;
                }
            }
            return ib;
        };
        for (region & r : el.regions) {
            give(r, least());
        }
        spare_release();
        spare.parts.clear();
        spare.next = 0;
        for (size_t size = spare.chunk; size <= spare.size; size += spare.chunk) {
            const size_t ig = least();
            spare_part p;
            // one slot less than fits, the memory can start anywhere
            p.r = { &spare, nullptr, nullptr, spare.chunk, 1, spare.chunk, false, (int32_t) ig, 0, (int32_t) (spare.chunk/groups[ig].stride) - 1 };
            bytes[ig] += (double) spare.chunk;
            spare.parts.push_back(std::move(p));
        }

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_fixed == 0) {
                continue;
            }
            g.pos.resize(g.n_fixed);
            for (region * r : of[ig]) {
                const int64_t offs = r->base - g.base;
                const int64_t p0   = offs <= 0 ? 0 : (offs + (int64_t) g.stride - 1)/(int64_t) g.stride;
                const int64_t p1   = std::min<int64_t>(el.max_pos, (offs + (int64_t) r->size)/(int64_t) g.stride);
                r->first = (int32_t) g.pos.size();
                r->n     = (int32_t) std::max<int64_t>(0, p1 - p0);
                if (r->n == 0) {
                    LLAMA_LOG_WARN("llama_moe_cache: elastic: %.2f MiB of device memory are too small or too far away for slots\n", r->size/1024.0/1024.0);
                }
                for (int64_t p = p0; p < p1; ++p) {
                    g.pos.push_back((int32_t) p);
                }
            }
            const int32_t s_spare = (int32_t) g.pos.size();
            for (spare_part & p : spare.parts) {
                if (p.r.ig == (int32_t) ig) {
                    p.r.first = (int32_t) g.pos.size();
                    g.pos.resize(g.pos.size() + p.r.n);
                }
            }
            g.n_slots = (int32_t) g.pos.size();
            g.lru.reset_slots(g.n_slots);
            for (int32_t il : g.layers) {
                std::fill(layers[il].slots.begin(), layers[il].slots.end(), g.lru.empty);
            }
            int32_t n_used = 0;
            for (region * r : of[ig]) {
                for (int32_t s = r->first; s < r->first + r->n && g.base + g.pos[s]*g.stride < r->base + r->mark; ++s) {
                    g.lru.drop(s);
                    n_used++;
                }
                if (r->tensor != nullptr) {
                    r->lent = true;
                    if (el.poison && r->mark < r->size) {
                        ggml_backend_tensor_memset(r->tensor, 0xff, r->mark, r->size - r->mark);
                    }
                }
            }
            for (int32_t s = s_spare; s < g.n_slots; ++s) {
                g.lru.drop(s);
            }
            LLAMA_LOG_INFO("llama_moe_cache: elastic: %zu layers: %d own slots, %d in the memory of others, %d of them in use by their owner, %d in spare memory\n",
                g.layers.size(), g.n_fixed, s_spare - g.n_fixed, n_used, g.n_slots - s_spare);
        }
        el.placed = true;
        el.n_place++;
        elastic_count();
    }

    size_t dev_free() {
        const int64_t t_us = ggml_time_us();
        size_t res   = 0;
        size_t total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(devices[0].backend), &res, &total);
        spare.n_look++;
        spare.t_look += ggml_time_us() - t_us;
        return res;
    }

    // the slots of the spare regions get memory while the device has enough of it
    void spare_take() {
        if (spare.parts.empty() || el.n_small < spare.next) {
            return;
        }
        spare.next = el.n_small + 256;
        for (spare_part & p : spare.parts) {
            if (p.buf || p.dead) {
                continue;
            }
            if (dev_free() < p.r.size + spare.keep) {
                break;
            }
            p.buf.reset(ggml_backend_buft_alloc_buffer(devices[0].buft, p.r.size));
            if (!p.buf) {
                break;
            }
            group & g = groups[p.r.ig];
            p.r.base = (uint8_t *) ggml_backend_buffer_get_base(p.buf.get());
            const int64_t offs = p.r.base - g.base;
            const int64_t p0   = (offs + (int64_t) g.stride - 1)/(int64_t) g.stride;
            if (offs < 0 || p0 + p.r.n > el.max_pos) {
                p.buf.reset();
                p.dead = true;
                continue;
            }
            for (int32_t i = 0; i < p.r.n; ++i) {
                g.pos[p.r.first + i] = (int32_t) p0 + i;
            }
            elastic_mark(p.r, 0);
            spare.n_take++;
        }
    }

    bool spare_active() const {
        return std::any_of(spare.parts.begin(), spare.parts.end(), [](const spare_part & p) { return p.buf != nullptr; });
    }

    // gives the memory back until the device has min_free bytes. No graph may be running that reads the experts
    void spare_release(size_t min_free = SIZE_MAX) {
        bool synced = false;
        for (size_t i = spare.parts.size(); i-- > 0;) {
            spare_part & p = spare.parts[i];
            if (!p.buf) {
                continue;
            }
            if (min_free != SIZE_MAX && dev_free() >= min_free) {
                break;
            }
            if (!synced) {
                ahead_finish();
                ggml_backend_synchronize(devices[0].backend);
                synced = true;
            }
            elastic_mark(p.r, p.r.size);
            p.buf.reset();
            spare.n_back++;
        }
    }

    void elastic_count() {
        int32_t n = 0;
        for (const group & g : groups) {
            n += g.n_slots > 0 ? g.lru.n_active : 0;
        }
        el.max_active = std::max(el.max_active, n);
    }

    // the owner of r uses mark bytes from now on, call it before the owner writes them
    // the backend must be synchronized if the mark goes up
    void elastic_mark(region & r, size_t mark) {
        mark = std::min(mark, r.size);
        const size_t old = r.mark;
        r.mark = mark;
        if (mark == old) {
            return;
        }
        if (r.n > 0) {
            group & g = groups[r.ig];
            // the slots in use are the last ones
            for (int32_t s = r.first + r.n - 1; s >= r.first; --s) {
                const bool above = g.base + g.pos[s]*g.stride >= r.base + mark;
                const bool in_use = g.lru.list_of[s] >= 0;
                if (above && !in_use) {
                    g.lru.add(s);
                } else if (!above && in_use) {
                    el.n_drop += g.lru.drop(s);
                } else if (!above && !in_use) {
                    break;
                }
            }
        }
        if (r.tensor != nullptr && r.lent) {
            // the owner may read rows that it did not write, and experts can be NaN as rows
            if (mark > old) {
                ggml_backend_tensor_memset(r.tensor, 0, old, mark - old);
            } else if (el.poison) {
                ggml_backend_tensor_memset(r.tensor, 0xff, mark, old - mark);
            }
        }
    }

    // the K/V of the main context comes first
    bool region_on(const region & r) const {
        return ab.lend || r.owner == el.regions[0].owner;
    }

    void ab_read() {
        if (ab.path == nullptr) {
            return;
        }
        std::ifstream file(ab.path);
        std::string line;
        int lend, use_spare, fill, bal, stats;
        float share;
        if (!std::getline(file, line) || line == ab.line || sscanf(line.c_str(), "%d %d %d %f %d %d", &lend, &use_spare, &fill, &share, &bal, &stats) != 6) {
            return;
        }
        LLAMA_LOG_INFO("llama_moe_cache: settings %s\n", line.c_str());
        ab.line = line;
        ahead_finish();
        ggml_backend_synchronize(devices[0].backend);

        ab.lend  = lend != 0;
        ab.spare = use_spare != 0;
        ab.stats = stats != 0;
        for (region & r : el.regions) {
            elastic_mark(r, region_on(r) ? r.used : r.size);
        }
        if (!ab.spare) {
            spare_release();
        }
        spare.next = 0;
        for (group & g : groups) {
            g.lru.step = ab.stats ? std::abs(g.lru.step) : -std::abs(g.lru.step);
        }
        late.at_next = fill == 2;
        late.keep    = fill == 3 || fill == 4;
        late.all     = fill == 4;
        cpu_share_q  = (uint32_t) std::lround(share*65536.0f);
        balance.on   = bal != 0;
    }

    void elastic_add(const void * owner, ggml_tensor * t) {
        if (el.level < 3 || t == nullptr || t->data == nullptr || ggml_backend_buffer_get_type(t->buffer) != devices[0].buft) {
            return;
        }
        GGML_ASSERT(ggml_is_contiguous(t));
        el.regions.push_back({ owner, t, (uint8_t *) t->data, ggml_nbytes(t), t->nb[1], ggml_nbytes(t) });
        el.placed = false;
    }

    void elastic_remove(const void * owner) {
        ahead_finish();
        ggml_backend_synchronize(devices[0].backend);
        for (region & r : el.regions) {
            if (r.owner == owner) {
                r.tensor = nullptr; // nobody reads the rows again
                elastic_mark(r, r.size);
            }
        }
        const size_t n = el.regions.size();
        el.regions.erase(std::remove_if(el.regions.begin(), el.regions.end(), [&](const region & r) { return r.owner == owner; }), el.regions.end());
        el.placed = el.placed && el.regions.size() == n;
    }

    void elastic_use(const void * owner, uint32_t n_rows, bool shrink) {
        if (!late.keep) {
            ahead_finish();
        }
        bool synced = false;
        for (region & r : el.regions) {
            if (r.owner != owner) {
                continue;
            }
            const size_t mark = std::min(r.size, n_rows*r.row);
            const size_t used = std::min(r.size, r.used);
            // rows come and go in small steps, so a lower mark waits until it is worth it
            if (mark == used || (mark < used && (!shrink || used - mark < 1024*r.row))) {
                continue;
            }
            r.used = mark;
            if (!region_on(r)) {
                continue;
            }
            if (!synced) {
                ahead_finish();
                ggml_backend_synchronize(devices[0].backend);
                synced = true;
            }
            elastic_mark(r, mark);
        }
        elastic_count();
    }

    // streams: the graph reads its experts from the ring
    void elastic_compute(const ggml_gallocr_graph_range * range, bool small, bool streams) {
        if (!streams) {
            stream_end();
        }
        if (!late.keep || streams) {
            ahead_finish();
        }
        if (el.level < 2) {
            return;
        }
        // the buffer may go away, or it is a new one without the experts
        if (range == nullptr || range->gen != el.buf.gen) {
            ahead_finish();
            ggml_backend_synchronize(devices[0].backend);
            for (region & r : el.compute) {
                elastic_mark(r, r.size);
            }
        }
        if (range == nullptr) {
            spare_release(); // the next buffer can be larger
            spare.next = el.n_small + 1;
            return;
        }
        if (range->base != el.buf.base || range->size != el.buf.size) {
            el.placed = false;
        }
        el.buf = *range;
        if (small) {
            // the most of the last 64 to 128 small ubatches
            if (el.n_small++ % 64 == 0) {
                el.used_prev = el.used_cur;
                el.used_cur  = 0;
            }
            el.used_cur = std::max(el.used_cur, range->used);
        }
        if (!el.placed) {
            elastic_place();
        }
        // the temporary memory of the ops can grow, and other programs need some too
        if ((!small || el.n_small % 64 == 0) && spare_active()) {
            spare_release(3*spare.keep/4);
        }
        if (small && ab.spare) {
            spare_take();
        }
        const size_t used = std::max(el.used_small(), range->used);
        for (region & r : el.compute) {
            const size_t offs = r.base - (uint8_t *) el.buf.base;
            const size_t mark = std::min(r.size, used - std::min(used, offs));
            if (mark > r.mark) {
                ahead_finish();
                ggml_backend_synchronize(devices[0].backend);
            }
            elastic_mark(r, mark);
        }
        elastic_count();
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // the same device in the scheduler of a graph, the context of a draft model has its own backends
    ggml_backend_t backend(const llm_graph_context & g, int32_t il) const {
        ggml_backend_t res = backend(il);
        ggml_backend_t other = nullptr;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(g.sched, i);
            if (b == res) {
                return res;
            }
            if (other == nullptr && ggml_backend_get_device(b) == ggml_backend_get_device(res)) {
                other = b;
            }
        }
        return other != nullptr ? other : res;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    // LLAMA_MOE_CACHE_TRACE_BATCH=1: also a record per batch: i32 -1, 0 for the main context or 1 for a draft, n = 2 + 2*n_tokens, the time (i64, us), the tokens, the positions
    void write_trace_batch(bool draft, int32_t n_tokens, const int32_t * tokens, const int32_t * pos) {
        const int32_t rec[3] = { -1, draft ? 1 : 0, 2 + 2*n_tokens };
        const int64_t t_us   = ggml_time_us();
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(&t_us, sizeof(t_us), 1, trace);
        const std::vector<int32_t> none(tokens == nullptr ? n_tokens : 0, -1);
        fwrite(tokens != nullptr ? tokens : none.data(), sizeof(int32_t), n_tokens, trace);
        fwrite(pos, sizeof(int32_t), n_tokens, trace);
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        if (reading.n_job > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu reads of predicted experts into the L3 cache, %.2f MiB each, %.1f%% of the experts of the CPU were predicted\n", reading.n_job,
                ggml_cpu_moe_state_bytes_read(host_sum_state.get())/1024.0/1024.0/reading.n_job, 100.0*reading.n_seen/std::max<size_t>(1, reading.n_cpu));
        }
        host_sum_state.reset(); // its threads use this
        ahead_finish();
        // the device is done after the downloads, also with the calls of serve()
        for (group & g : groups) {
            download(g);
        }
        hp.backend.reset();
        if (hp.threadpool != nullptr) {
            hp.threadpool_free(hp.threadpool);
        }
        if (hp.stats) {
            print_host_stats();
        }
        if (hp.dump != nullptr) {
            fclose(hp.dump);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // share: once the cache is full, the device leaves the CPU share of the misses to the host as moe_cache_lru::plan does: they get zero slots,
    //        are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay, g.dev.carry };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, share ? 8 : 7, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        if (share) {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
        }
        return res;
    }

    // the device copies the misses left to the host, the selected experts and the input of the experts to the host memory, then calls serve() for p
    // the result is the number of experts of host_ids, a node that takes it follows the return of serve()
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, const host_part::part * p) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        return res;
    }

    // experts plus the rows of the experts of host_ids that serve() left in the host memory, in place
    // the other arguments of the call are passed along, so that they are not overwritten before serve() has them
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    // the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
    bool init_host_part(bool no_alloc) {
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            if (id >= 0 && g.id != id) {
                return false;
            }
            id = g.id;
        }
        if (id < 0) {
            return false;
        }
        ggml_backend_t backend = devices[id].backend;
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (buft_host == nullptr || cpu_reg == nullptr) {
            return false;
        }
        hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
        hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
        hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
        hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
        if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
            return false;
        }

        int64_t n_in  = 0;
        int64_t n_out = 0;
        for (const layer & l : layers) {
            if (l.ig >= 0) {
                n_in  = std::max(n_in,  l.experts.front()->ne[0]);
                n_out = std::max(n_out, l.experts.back()->ne[1]);
            }
        }

        // the count, then from byte 64 on the misses left to the host, the selected experts and the input of a layer, then the result
        const size_t size_ids = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
        hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64);
        hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

        if (!no_alloc) {
            hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
            hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
            if (!hp.buf || !hp.backend) {
                hp.buf.reset();
                hp.backend.reset();
                return false;
            }
            hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
            memset(hp.base, 0, hp.size);
            hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
        }

        // the device must run the two ops with this host memory
        ggml_init_params params = {
            /*.mem_size   =*/ 8*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
        ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
        ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
        ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr) : nullptr;
        if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input))) {
            hp.buf_cpu.reset();
            hp.buf.reset();
            hp.backend.reset();
            hp.base = nullptr;
            return false;
        }

        hp.parts.resize(layers.size()*max_in_graph);
        hp.scratch.resize(max_in_graph);
        hp.id = id;
        hp.ok = true;
        return true;
    }

    // the stats, the dump and the prefetch of the host part, see host_part::prefetch
    void init_host_extras(const llama_model & model) {
        const char * env_stats = getenv("TIGWELD_MOE_CACHE_HOST_STATS");
        hp.stats = env_stats != nullptr && atoi(env_stats) != 0;
        if (const char * path = getenv("TIGWELD_MOE_CACHE_HOST_DUMP"); path != nullptr && *path != '\0') {
            hp.dump = fopen(path, "wb");
            if (hp.dump == nullptr) {
                LLAMA_LOG_WARN("%s: failed to open %s, no dump of the host part\n", __func__, path);
            }
        }

        const char * env_pf = getenv("TIGWELD_MOE_CACHE_PREFETCH");
        const int32_t k = env_pf != nullptr ? std::clamp(atoi(env_pf), 0, 32) : 0;
        if (k == 0) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[hp.id].backend));
        hp.pf.release = (void * (*)(void))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_call_release");
        hp.pf.waiting = (bool   (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_call_waiting");
        if (hp.pf.release == nullptr || hp.pf.waiting == nullptr) {
            LLAMA_LOG_WARN("%s: the device backend cannot release a host call, no prefetch\n", __func__);
            return;
        }

        // a layer is predicted if it and the layer before it have a host part
        std::vector<int32_t> predicted;
        for (int32_t il = 1; il < n_layer_main && il < (int32_t) layers.size(); ++il) {
            const ggml_tensor * r = model.layers[il].ffn_gate_inp;
            if (layers[il].ig >= 0 && layers[il - 1].ig >= 0 && r != nullptr && ggml_n_dims(r) == 2 && r->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0 &&
                    r->ne[0] == layers[il - 1].experts.front()->ne[0] && r->ne[1] == layers[il].experts.front()->ne[2] &&
                    (r->type == GGML_TYPE_F32 || r->type == GGML_TYPE_F16 || r->type == GGML_TYPE_BF16)) {
                predicted.push_back(il);
            }
        }
        if (predicted.empty()) {
            LLAMA_LOG_WARN("%s: no layer can be predicted, no prefetch\n", __func__);
            return;
        }

        hp.pf.ctx = init_ctx(predicted.size());
        hp.pf.router.assign(layers.size(), nullptr);
        for (int32_t il : predicted) {
            const ggml_tensor * r = model.layers[il].ffn_gate_inp;
            hp.pf.router[il] = ggml_new_tensor_2d(hp.pf.ctx.get(), GGML_TYPE_Q8_0, r->ne[0], r->ne[1]);
            ggml_format_name(hp.pf.router[il], "moe_cache.router.%d", il);
        }
        hp.pf.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(hp.pf.ctx.get(), ggml_backend_cpu_buffer_type()));
        if (!hp.pf.buf) {
            LLAMA_LOG_WARN("%s: failed to allocate the routers, no prefetch\n", __func__);
            hp.pf.router.clear();
            return;
        }
        std::vector<uint8_t> raw;
        std::vector<float>   f32;
        std::vector<uint8_t> q8;
        for (int32_t il : predicted) {
            const ggml_tensor * r = model.layers[il].ffn_gate_inp;
            raw.resize(ggml_nbytes(r));
            ggml_backend_tensor_get(r, raw.data(), 0, raw.size());
            f32.resize(ggml_nelements(r));
            if (r->type == GGML_TYPE_F32) {
                memcpy(f32.data(), raw.data(), raw.size());
            } else {
                ggml_get_type_traits(r->type)->to_float(raw.data(), f32.data(), ggml_nelements(r));
            }
            q8.resize(ggml_nbytes(hp.pf.router[il]));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), q8.data(), 0, r->ne[1], r->ne[0], nullptr);
            ggml_backend_tensor_set(hp.pf.router[il], q8.data(), 0, q8.size());
        }
        hp.pf.k = k;
        LLAMA_LOG_INFO("%s: prefetch: %zu layers are predicted from the layer before them, top %d experts per token\n", __func__, predicted.size(), k);
    }

    // the threads of the context for a graph of n_tokens tokens, as llama_context::graph_compute picks them
    static int32_t host_threads(const llama_cparams & cparams, int64_t n_tokens) {
        return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
    }

    // true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
    // with all the CPUs in use by the threads of the context, that thread would slow them down a lot
    static bool host_threads_spare(const llama_cparams & cparams, int64_t n_tokens) {
        return host_threads(cparams, n_tokens) + 2 <= (int32_t) std::thread::hardware_concurrency();
    }

    // the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
    // its inputs are the arguments of the call in the host memory, and its result is where the device reads it
    // nullptr if the chain reads a tensor that is not in host memory
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            llama_moe_cache_build_experts_t build, void * user_data) {
        const int64_t n_tokens = selected->ne[1];
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
        auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
        if (res) {
            return res->graph != nullptr ? res.get() : nullptr;
        }
        res = std::make_unique<host_part::part>();

        // placeholders for the arguments, in the order of build_host_call
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_sel   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_input = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
        ggml_tensor * t_res   = build(t_input, t_sel, t_ids, false, user_data);

        // the nodes of the chain
        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_res };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t == nullptr || !seen.insert(t).second) {
                continue;
            }
            stack.push_back(t->view_src);
            stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
        }
        // with a prefetch, four more nodes
        const size_t n_nodes = seen.size() + 4 + 4;

        ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx = ctx_ptr.get();
        if (ctx == nullptr) {
            return nullptr;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
        size_t offset = 64;
        for (ggml_tensor * t : { t_ids, t_sel, t_input }) {
            ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
            if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            offset += GGML_PAD(ggml_nbytes(arg), 64);
            map[t] = arg;
        }

        ggml_tensor * out = llama_moe_cache_copy_graph(ctx, t_res, map);
        if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) || ggml_nrows(out) != ggml_nelements(selected) ||
                hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(graph, out);

        // the prefetch of the next layer runs after the result, once the device goes on
        // it uses a copy of the input: the device writes the arguments of the next call to the same memory
        if (hp.pf.k > 0 && il + 1 < (int32_t) hp.pf.router.size() && hp.pf.router[il + 1] != nullptr) {
            ggml_tensor * x = ggml_dup(ctx, map[t_input]);
            ggml_tensor * deps[] = { out, x };
            ggml_tensor * release = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, deps, 2, prefetch_release, 1, this);
            ggml_build_forward_expand(graph, release);
            ggml_tensor * logits = ggml_mul_mat(ctx, hp.pf.router[il + 1], x);
            ggml_tensor * args[] = { logits, release };
            ggml_build_forward_expand(graph, ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, prefetch_touch, GGML_N_TASKS_MAX, res.get()));
        }

        // the other nodes share the scratch memory of the parts for this number of tokens
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data == nullptr && t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
        ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
        if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
            ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
            own.reset(ggml_backend_buft_alloc_buffer(buft, size));
            buf = own.get();
            if (buf == nullptr) {
                return nullptr;
            }
        }
        size_t used = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data != nullptr) {
                continue;
            }
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
            } else {
                if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                used += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }

        res->cache    = this;
        res->ctx      = std::move(ctx_ptr);
        res->n_ids    = ggml_nelements(selected);
        res->n_result = ggml_nelements(out);
        res->il       = il;
        res->n_tokens = n_tokens;
        res->n_in     = input->ne[0];
        for (const ggml_tensor * w : layers[il].experts) {
            res->expert_bytes += w->nb[2];
        }
        res->host_ids = (const int32_t *) map[t_ids]->data;
        res->selected = (const int32_t *) map[t_sel]->data;
        res->input    = (const float *)   map[t_input]->data;
        res->graph    = graph;
        return res.get();
    }

    // the first node of a prefetch, on the first thread
    static void prefetch_release(ggml_tensor * dst, int ith, int nth, void * user) {
        GGML_UNUSED_VARS(dst, nth);
        if (ith == 0) {
            impl * cache = (impl *) user;
            cache->hp.pf.handle    = cache->hp.pf.release();
            cache->hp.pf.t_release = ggml_time_us();
        }
    }

    // the last node of a prefetch, on all threads: logits of the next layer's router [n_expert, 1, n_tokens], then the release
    static void prefetch_touch(ggml_tensor * dst, int ith, int nth, void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->touch_next(*p, dst->src[0], ith, nth);
    }

    void touch_next(const host_part::part & p, const ggml_tensor * logits, int ith, int nth) {
        auto & pf = hp.pf;
        void * handle = pf.handle;
        if (handle == nullptr) {
            return;
        }
        // the next layer reads the host experts in this graph only if its part for these tokens is built
        const int32_t nl = p.il + 1;
        const auto & next = hp.parts[nl*max_in_graph + p.n_tokens - 1];
        if (!next || next->graph == nullptr) {
            return;
        }

        // the top k of each token, the first choices of all tokens first: each thread gets the same list
        const int64_t n_expert = logits->ne[0];
        const int64_t n_tok    = ggml_nrows(logits);
        const int32_t k        = std::min<int32_t>(pf.k, (int32_t) n_expert);
        GGML_ASSERT(n_tok <= max_in_graph && n_expert <= 1024);
        int32_t top[max_in_graph][32];
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * l = (const float *) ((const char *) logits->data + t*logits->nb[1]);
            int32_t idx[1024];
            for (int32_t e = 0; e < n_expert; ++e) {
                idx[e] = e;
            }
            std::partial_sort(idx, idx + k, idx + n_expert, [l](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
            std::copy(idx, idx + k, top[t]);
        }
        int32_t list[max_in_graph*32];
        int32_t n_list = 0;
        for (int32_t r = 0; r < k; ++r) {
            for (int64_t t = 0; t < n_tok; ++t) {
                if (std::find(list, list + n_list, top[t][r]) == list + n_list) {
                    list[n_list++] = top[t][r];
                }
            }
        }
        if (ith == 0 && hp.stats) {
            pf.il       = nl;
            pf.n_tokens = p.n_tokens;
            pf.experts.assign(list, list + n_list);
        }

        // the rows of each matrix that this thread computes in the next layer, with the static split of the CPU MUL_MAT_ID
        // one load per cache line, so that the TLB misses are taken now too, until the device waits for a call or after 2 ms
        constexpr int64_t max_us = 2000;
        size_t  done = 0;
        uint8_t acc  = 0;
        auto touch = [&](const ggml_tensor * w, int32_t e) {
            const int64_t nr  = w->ne[1];
            const int64_t dr  = (nr + nth - 1)/nth;
            const int64_t ir0 = std::min<int64_t>(dr*ith, nr);
            const int64_t ir1 = std::min<int64_t>(ir0 + dr, nr);
            const uint8_t * data = (const uint8_t *) w->data + e*w->nb[2] + ir0*w->nb[1];
            const size_t    n    = (ir1 - ir0)*w->nb[1];
            for (size_t off = 0; off < n; off += 64) {
                if (off % 4096 == 0 && (pf.waiting(handle) || (off % 65536 == 0 && ggml_time_us() - pf.t_release > max_us))) {
                    return false;
                }
                acc += data[off];
            }
            done += n;
            return true;
        };
        bool go = true;
        for (int32_t i = 0; i < n_list && go; ++i) {
            for (const ggml_tensor * w : layers[nl].experts) {
                go = go && touch(w, list[i]);
            }
        }
        pf.touched.fetch_add(done, std::memory_order_relaxed);
        // keep the loads
        volatile uint8_t sink = acc;
        GGML_UNUSED(sink);
    }

    // called by the device backend for a build_host_call
    static void serve_fn(void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->serve(*p);
    }

    void serve(const host_part::part & p) {
        const int64_t t0 = hp.stats ? ggml_time_us() : 0;
        hp.pf.handle    = nullptr;
        hp.pf.t_release = 0;
        hp.pf.touched.store(0, std::memory_order_relaxed);

        int32_t count;
        memcpy(&count, hp.base, sizeof(count));
        if (count == 0) {
            // the arguments are not in the host memory
            hp.pf.il = -1;
            if (hp.stats) {
                host_stats_call(p, t0, 0);
            }
            return;
        }

        // the misses, each counts once
        const int32_t * host_ids = (const int32_t *) (hp.base + 64);
        size_t n_miss = 0;
        for (int64_t i = 0; i < p.n_ids; ++i) {
            n_miss += host_ids[i] >= 0 && std::find(host_ids, host_ids + i, host_ids[i]) == host_ids + i;
        }
        hp.n_cpu.fetch_add(n_miss);

        if (hp.dump != nullptr) {
            const int32_t head[4] = { p.il, (int32_t) p.n_tokens, (int32_t) (p.n_ids/p.n_tokens), (int32_t) p.n_in };
            fwrite(head, sizeof(int32_t), 4, hp.dump);
            fwrite(p.selected, sizeof(int32_t), p.n_ids, hp.dump);
            fwrite(p.host_ids, sizeof(int32_t), p.n_ids, hp.dump);
            fwrite(p.input, sizeof(float), p.n_tokens*head[3], hp.dump);
        }
        if (hp.stats) {
            host_stats_recall(p);
        }
        hp.pf.il = -1;

        const int32_t n_threads = hp.n_threads_next.load();
        if (n_threads != hp.n_threads) {
            if (n_threads > hp.n_threads_tp) {
                ggml_threadpool_t old = hp.threadpool;
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
                hp.threadpool   = hp.threadpool_new(&tpp);
                hp.n_threads_tp = n_threads;
                hp.set_threadpool(hp.backend.get(), hp.threadpool);
                if (old != nullptr) {
                    hp.threadpool_free(old);
                }
            }
            hp.set_n_threads(hp.backend.get(), n_threads);
            hp.n_threads = n_threads;
        }

        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
            // the device adds the result in any case
            if (!hp.failed.exchange(true)) {
                LLAMA_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
            }
            float * result = (float *) (hp.base + hp.off_result);
            std::fill(result, result + p.n_result, NAN);
        }

        if (hp.stats) {
            host_stats_call(p, t0, n_miss);
        }
    }

    // the prediction for this call against its experts, before the call predicts the next one
    void host_stats_recall(const host_part::part & p) {
        const auto & pf = hp.pf;
        if (pf.il != p.il || pf.n_tokens != p.n_tokens || pf.experts.empty()) {
            return;
        }
        auto & st = hp.timings[p.n_tokens - 1];
        auto count = [&](const int32_t * ids, double & hit, double & n) {
            for (int64_t i = 0; i < p.n_ids; ++i) {
                if (ids[i] >= 0 && std::find(ids, ids + i, ids[i]) == ids + i) {
                    n   += 1.0;
                    hit += std::find(pf.experts.begin(), pf.experts.end(), ids[i]) != pf.experts.end();
                }
            }
        };
        st.n_pred += 1;
        st.pred   += pf.experts.size();
        count(p.host_ids, st.hit_cpu, st.n_cpu);
        count(p.selected, st.hit_sel, st.n_sel);
    }

    void host_stats_call(const host_part::part & p, int64_t t0, size_t n_miss) {
        const int64_t t1 = hp.pf.t_release > 0 ? hp.pf.t_release : ggml_time_us();
        auto & st = hp.timings[p.n_tokens - 1];
        st.n       += 1;
        st.cpu_us  += t1 - t0;
        st.experts += n_miss;
        st.bytes   += n_miss*p.expert_bytes;
        st.touched += hp.pf.touched.load(std::memory_order_relaxed);
        // the gap is the device's time between two calls of a graph
        if (hp.t_done > 0 && t0 - hp.t_done < 5000) {
            st.n_gap  += 1;
            st.gap_us += t0 - hp.t_done;
        }
        hp.t_done = t1;
        if (++hp.n_calls % 4096 == 0) {
            print_host_stats();
        }
    }

    void print_host_stats() {
        for (size_t i = 0; i < hp.timings.size(); ++i) {
            auto & st = hp.timings[i];
            if (st.n == 0) {
                continue;
            }
            fprintf(stderr, "[ft-moe] host rows=%zu calls=%" PRId64 " cpu=%.1f us gap=%.1f us experts=%.2f MB=%.2f GB/s=%.2f",
                i + 1, st.n, st.cpu_us/st.n, st.n_gap > 0 ? st.gap_us/st.n_gap : 0.0, st.experts/st.n, st.bytes/st.n/1e6,
                st.cpu_us > 0.0 ? st.bytes/st.cpu_us/1e3 : 0.0);
            if (hp.pf.k > 0) {
                fprintf(stderr, " | pf calls=%" PRId64 " pred=%.1f recall_cpu=%.3f recall_sel=%.3f touched_MB=%.2f",
                    st.n_pred, st.n_pred > 0 ? st.pred/st.n_pred : 0.0, st.n_cpu > 0.0 ? st.hit_cpu/st.n_cpu : 0.0,
                    st.n_sel > 0.0 ? st.hit_sel/st.n_sel : 0.0, st.touched/st.n/1e6);
            }
            fprintf(stderr, "\n");
            st = {};
        }
        if (el.level > 0) {
            for (const group & g : groups) {
                fprintf(stderr, "[ft-moe] elastic slots=%d active=%d filled=%d dropped=%" PRId64 " compute=%.1f of %.1f MiB\n",
                    g.n_slots, g.lru.n_active, g.lru.n_filled, el.n_drop, el.used_small()/1024.0/1024.0, el.buf.size/1024.0/1024.0);
            }
        }
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors) {
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr res(ggml_init(params));
        if (!res) {
            throw std::runtime_error("failed to create the MoE cache context");
        }
        return res;
    }

    // the state of group ig on the device, if the device can look up and fill the group within the graph
    void init_dev(int32_t ig, bool no_alloc) {
        group & g = groups[ig];
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_layer  = layers.size();
        const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
        ggml_context * ctx = (g.dev.ctx = init_ctx(7)).get();
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
        for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
            ggml_format_name(t, "moe_cache.%d.%s", ig, name);
        }
        if (hp.ok) {
            g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer);
            ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
        }
        if (!supports_in_graph(g)) {
            g.dev = {};
            return;
        }
        device & d = devices[g.id];
        g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
        g.dev.ok  = true;
        if (no_alloc) {
            d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
        } else {
            ggml_backend_buffer_clear(g.dev.buf.get(), 0);
            d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
            const std::vector<float> tables = moe_cache_lru::device_tables();
            ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
        }
        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
        int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(max_in_graph, borrow_n_tokens) : max_in_graph;
        if (g.n_slots < n_expert) {
            n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
        }
        LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s\n", __func__, g.layers.size(), (int) n_max,
            g.dev.carry != nullptr ? ", the CPU computes its share of the misses while the graph runs if the threads leave 2 CPUs free" : "");
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 5;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                // experts either sit in a pinned host buffer, or in mmap'd memory pinned here at load
                if ((ggml_backend_buffer_get_type(w->buffer) != buft_host && !pins.has(w)) ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
            if (g.dev.carry != nullptr) {
                std::vector<int32_t> carry(layers.size(), 0);
                for (int32_t il : g.layers) {
                    carry[il] = (int32_t) layers[il].cpu_acc;
                }
                ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            }

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(layers.size());
            ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            for (int32_t il : g.layers) {
                layers[il].cpu_acc = (uint32_t) carry[il];
            }
        }

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;

        // the device counts the misses that it copied, the host part the others
        const size_t n_cpu = hp.n_cpu.exchange(0);
        stats_small.misses += n_cpu;
        stats_small.cpu    += n_cpu;

        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool spare = false; // host_threads_spare when the graph was built
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.n_tokens_ubatch;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) &&
            (grp.dev.carry == nullptr || host_threads_spare(g.cparams, n_tokens));
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        const int64_t n_max = groups[l.ig].stride > 0 ? max_lookup() : max_batch;
        // TIGWELD_SMALL_POOL=1: a pool with fewer own slots than the ubatch can select experts is used too, the CPU computes the misses that do not fit
        static const bool small_pool = getenv("TIGWELD_SMALL_POOL") && atoi(getenv("TIGWELD_SMALL_POOL")) != 0;
        const bool rest_on_cpu = small_pool && cpu_part && groups[l.ig].stride > 0 && n_tokens <= max_batch;
        if ((n_tokens == 0 && host) || n_tokens > n_max || (std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_fixed && !rest_on_cpu)) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        if (offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il, int64_t n_tokens) const {
        const binding * pb = find_binding(w, il);
        if (pb != nullptr && streams(il, n_tokens)) {
            return stream.items[stream.item_of[il]].experts[pb->ip];
        }
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];
        // the large ubatches overwrite the borrowed banks
        if (is_borrowed(layers[b.il].ig)) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        ahead_finish();

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (g.stride == 0 && e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.stride > 0 ? b.cached : g.banks[b.ip];
        const size_t offs  = g.stride > 0 ? g.pos[slots[e]]*g.stride : slots[e]*bank->nb[2];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], w->nb[2], offs);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // the host sum of the layer starts before the device computes its experts, if its inputs are here
    bool start_host_sum(const layer & l) {
        ggml_cgraph * next = ggml_backend_sched_next_host_graph();
        for (int i = 0; next != nullptr && i < ggml_graph_n_nodes(next); ++i) {
            ggml_tensor * node = ggml_graph_node(next, i);
            if (node->op == GGML_OP_CUSTOM && node->src[2] != nullptr && node->src[2]->data == l.cpu_map->data) {
                // no node of the split computes them
                const bool ready = std::all_of(node->src, node->src + 4, [](const ggml_tensor * t) { return (t->view_src ? t->view_src : t)->op == GGML_OP_NONE && t->data != nullptr; });
                return ready && ggml_cpu_moe_state_start(host_sum_state.get(), node);
            }
        }
        return false;
    }

    // TIGWELD_SHEXP_GAP=1: the number of nodes before the lookup of the slots that the device can compute while the host plans, 0 if they have no matmul
    // graph_optimize of the backend puts them there
    static int count_first(ggml_cgraph * graph, int i_lookup) {
        static const bool enabled = getenv("TIGWELD_SHEXP_GAP") != nullptr && atoi(getenv("TIGWELD_SHEXP_GAP")) != 0;
        bool work = false;
        for (int i = 0; i < i_lookup && enabled; ++i) {
            const ggml_op op = ggml_graph_node(graph, i)->op;
            if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_GET_ROWS) {
                return 0;
            }
            work = work || op == GGML_OP_MUL_MAT;
        }
        return work ? i_lookup : 0;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        if (const auto it = stream.of_map.find(src); it != stream.of_map.end()) {
            GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(devices[0].backend));
            stream_use(backend, it->second);
            if (prompt.n_max > 0 && ab.stats) {
                prompt_read(backend, it->second, dst, graph);
            }
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        // the slots are in use again, also in a graph that started without elastic_compute
        stream_end();

        // the device computes up to this lookup now, the CPU waits for it
        late_lookup(il);

        // the contexts that share the cache wait for each other before each batch, see llama_context::sched_sync_family
        GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(devices[g.id].backend));
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        int n_first = 0;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup  = node;
                n_first = count_first(graph, i);
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        // small reads go to pinned memory, a copy to other memory is slower
        const ggml_tensor * pred = lookup->src[2];
        const ggml_tensor * logits = lookup->src[3];
        const size_t size_sel    = ggml_nbytes(sel);
        const size_t size_pred   = pred   ? ggml_nbytes(pred)   : 0;
        const size_t size_logits = logits ? ggml_nbytes(logits) : 0;
        if (!small.tried) {
            small.tried = true;
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            small.buf.reset(buft_host ? ggml_backend_buft_alloc_buffer(buft_host, small.size) : nullptr);
        }
        uint8_t * pinned = small.buf && size_sel + size_pred + size_logits <= small.size ? (uint8_t *) ggml_backend_buffer_get_base(small.buf.get()) : nullptr;

        // a kernel of the last graph can write them to pinned memory itself
        const auto get = [&](const ggml_tensor * t, void * data, size_t size) {
            if (pinned != nullptr && ggml_backend_tensor_get_early(backend, t, data, size)) {
                return true;
            }
            ggml_backend_tensor_get_async(backend, t, data, 0, size);
            return false;
        };

        ids.resize(ggml_nelements(sel));
        bool early = get(sel, pinned ? (void *) pinned : ids.data(), size_sel);
        ahead.il = -1;
        if (pred != nullptr) {
            ahead.pred.resize(ggml_nelements(pred));
            early = get(pred, pinned ? (void *) (pinned + size_sel) : ahead.pred.data(), size_pred) && early;
            ahead.il       = il;
            ahead.n_tokens = (int32_t) pred->ne[1];
        }
        ahead.logits.resize(size_logits/sizeof(float));
        if (logits != nullptr) {
            ggml_backend_tensor_get_async(backend, logits, pinned ? (void *) (pinned + size_sel + size_pred) : ahead.logits.data(), 0, size_logits);
        }
        if (n_first > 0 && !early && !small.event) {
            small.event.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
        }
        if (n_first > 0 && (early || small.event)) {
            if (!early) {
                ggml_backend_event_record(small.event.get(), backend);
            }
            if (ggml_backend_graph_compute_first(backend, graph, n_first) != GGML_STATUS_SUCCESS) {
                GGML_ABORT("failed to compute the first nodes of the experts of layer %d", il);
            }
            if (!early) {
                ggml_backend_event_synchronize(small.event.get());
            }
        } else if (!early) {
            ggml_backend_synchronize(backend);
        }
        ggml_backend_wait_early(backend);
        if (host_sum_state) {
            ggml_cpu_moe_state_stop_read(host_sum_state.get());
        }
        if (pinned != nullptr) {
            memcpy(ids.data(), pinned, size_sel);
            if (pred != nullptr) {
                memcpy(ahead.pred.data(), pinned + size_sel, size_pred);
            }
            if (logits != nullptr) {
                memcpy(ahead.logits.data(), pinned + size_sel + size_pred, size_logits);
            }
        }
        if (ahead.pending) {
            // the graph goes on after the uploads for this layer
            ggml_backend_event_wait(backend, ahead.event.get());
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }
        if (vf.every > 0 && g.host && ++vf.n_lookup % vf.every == 0) {
            late_go(SIZE_MAX);
            if (ahead.pending || late.pending) {
                ggml_backend_synchronize(ahead.backend.get());
            }
            verify(g);
        }

        late.cold = g.lru.n_filled < g.lru.n_active;

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_active ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const moe_cache_lru::costs * cost = has_cpu && g.stride > 0 && n_tokens > max_batch ? &mid_costs() : nullptr;
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, has_cpu && g.stride > 0, cost, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (ahead.next == il) {
            for (int32_t e : ahead.experts) {
                if (g.lru.seen[e] == g.lru.seen_gen) {
                    ahead.n_used++;
                } else if (l.slots[e] < g.n_slots) {
                    g.lru.demote(l.slots[e]);
                }
            }
        }
        ahead.next = -1;
        const bool was_read = reading.il_job >= 0 && reading.il_job == il - 1 && ggml_cpu_moe_state_can_read(host_sum_state.get());
        if (was_read) {
            for (const auto & f : cpu) {
                reading.n_cpu++;
                reading.n_seen += std::any_of(reading.todo.begin(), reading.todo.end(), [&](const guess & c) { return c.e == f.expert; });
            }
        }
        reading.il_job = -1;
        balance.experts.clear();
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
            if (late.enabled && l.host_sum && g.stride > 0 && n_tokens <= max_ahead) {
                late_wait(backend, l, false);
                late.il   = il;
                late.todo = fills;
                fills.clear();
                for (const auto & f : late.todo) {
                    cpu_map[f.expert] = f.expert;
                    l.cpu_experts.push_back(f.expert);
                }
            }
            if (balance.on && l.host_sum && g.stride > 0 && n_tokens <= max_ahead && il < n_layer_main) {
                balance.n_rows.assign(l.slots.size(), 0);
                for (int32_t e : ids) {
                    balance.n_rows[e]++;
                }
                balance_pick(balance.n_rows, [&](int32_t e) { return cpu_map[e] >= 0; },
                    [&](int32_t e) { return cpu_map[e] >= 0 || (was_read && std::find(reading.cached_too.begin(), reading.cached_too.end(), e) != reading.cached_too.end()); }, balance.experts);
                for (int32_t e : balance.experts) {
                    cpu_map[e] = e;
                    l.cpu_experts.push_back(e);
                }
                balance.n++;
                balance.n_experts += balance.experts.size();
            }
            if (host_sum_state && l.host_sum && !start_host_sum(l)) {
                ggml_cpu_moe_state_want(host_sum_state.get(), &l.host[0], &l.host[1], &l.host[2], l.cpu_experts.data(), (int) l.cpu_experts.size());
            }
        }
        if (late.todo.empty()) {
            late_wait(backend, l, !fills.empty());
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            if (g.stride > 0) {
                for (const auto & f : fills) {
                    const uint8_t * src = (const uint8_t *) w->data + f.expert*w->nb[2];
                    if (reader && !pins.has(w)) {
                        uploads.push_back({ l.cached[ip], g.pos[f.slot]*g.stride, src, w->nb[2] });
                    } else {
                        ggml_backend_tensor_set_async(backend, l.cached[ip], src, g.pos[f.slot]*g.stride, w->nb[2]);
                    }
                    bytes += w->nb[2];
                }
                continue;
            }
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size() + late.todo.size();
        st.cpu    += cpu.size() + late.todo.size();
        st.bytes  += bytes;
        for (const ggml_tensor * w : l.experts) {
            st.bytes += late.todo.size()*w->nb[2];
        }

        if (g.stride > 0) {
            int32_t * map = (int32_t *) l.slot_map->data;
            for (size_t e = 0; e < l.slots.size(); ++e) {
                map[e] = l.slots[e] < g.n_slots ? g.pos[l.slots[e]] : -1;
            }
            for (const auto & f : late.todo) {
                map[f.expert] = -1;
            }
            for (int32_t e : balance.experts) {
                map[e] = -1;
            }
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (ahead.il >= 0) {
            read_ahead(il);
        } else if (!ahead.logits.empty() && host_sum_state && ggml_cpu_moe_state_can_read(host_sum_state.get())) {
            learn_memory(il, ahead.logits); // the last layer
        }
        // else the host sum of the layer starts them, the uploads after the scheduler has launched the experts of the device
        if (!(has_cpu && l.host_sum)) {
            if (host_sum_state) {
                ggml_cpu_moe_state_start_read(host_sum_state.get());
            }
            ahead_upload();
        }

        return true;
    }

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    // the devices that cache host experts, if their compute buffer has no size limit
    // with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;
        if (el.level > 0) {
            return res;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
                continue;
            }
            if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
                LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n", __func__, ggml_backend_buft_name(devices[id].buft));
                continue;
            }
            res.push_back(devices[id].backend);
        }
        return res;
    }

    // zero and unfilled slots keep a unit input scale: activations are divided by it
    static void set_unit_input_scales(const group & g) {
        for (const auto & banks : g.scale_banks) {
            if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
            }
        }
    }

    // point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
    void reset_layers(group & g, const std::vector<int32_t> & ils) {
        for (int32_t il : ils) {
            layer & l = layers[il];
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
            g.lru.slot_map[il] = slots;
            if (l.cpu_map != nullptr) {
                int32_t * cpu_map = (int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    cpu_map[e] = -1;
                }
            }
            l.cpu_experts.clear();
            l.cpu_acc = 0;
        }
    }

    // empty the slots of group g
    void reset_group(group & g) {
        g.lru.reset_slots(g.n_slots);
        reset_layers(g, g.layers);
    }

    // move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
    // as many layers move as keep the share of cached experts of both groups about the same
    // plan_only: only the size of the experts that would move is set
    void borrow_create(int32_t id, size_t size, bool plan_only) {
        const char * name = ggml_backend_buft_name(devices[id].buft);
        // layers that share their experts (inkling2_loop, metis16) cannot be split
        auto shared = [&](const group & g) {
            return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
            });
        };
        // experts outside host memory need the regular cache for every ubatch
        int32_t igs = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }
        if (igs < 0) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
            return;
        }
        group & gs = groups[igs];

        // the main graph does not use the nextn layers
        const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
        const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

        // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
        size_t slot_bytes = 0;
        for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
            slot_bytes += gs.ref[ip]->nb[2] + (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
        }
        const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
        if (n_layers - n_keep < 1) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
            return;
        }
        const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
        const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
        // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
        const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
        if (n_fit < n_min || n_move < 1) {
            // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
            const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                    size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
            return;
        }
        const int32_t n_slots = std::min(n_fit, n_move*n_expert);
        devices[id].borrow.n_bytes = n_slots*slot_bytes;
        if (plan_only) {
            return;
        }

        group gb;
        gb.id         = id;
        gb.ref        = gs.ref;
        gb.scale_rows = gs.scale_rows;
        gb.n_slots    = n_slots;
        gb.n_fixed    = n_slots;
        // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
        for (auto it = gs.layers.rbegin(); it != gs.layers.rend() && (int32_t) gb.layers.size() < n_move; ++it) {
            if (*it < n_layer_main) {
                gb.layers.insert(gb.layers.begin(), *it);
            }
        }
        gs.layers.erase(std::remove_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) {
            return std::find(gb.layers.begin(), gb.layers.end(), il) != gb.layers.end();
        }), gs.layers.end());
        // nothing is cached yet, else an eviction in the source could write the slot map of a moved layer (see plan)
        GGML_ASSERT(gs.lru.n_filled == 0 && !gs.dev.dev_newer);
        gb.lru.init(layers.size(), n_expert, gb.n_slots);

        const int32_t ib = (int32_t) groups.size();
        groups.push_back(std::move(gb));
        // the moved layers keep their bindings, get_experts gives them the banks of each graph
        for (int32_t il : groups[ib].layers) {
            layers[il].ig = ib;
        }
        // looped layers follow the layer that owns their experts
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
                layers[il].ig = ib;
            }
        }
        reset_layers(groups[ib], groups[ib].layers);
        devices[id].borrow.ig = ib;
        LLAMA_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
            name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
        // like the source, the moved layers are looked up within the graph, with their own state on the device
        // the device memory estimate (-fit) does not borrow, so without room for that state they are looked up on the host
        if (groups[igs].dev.ok) {
            try {
                init_dev(ib, false);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: %s: %s, the moved layers are looked up on the host\n", __func__, name, e.what());
                groups[ib].dev = {};
            }
        }
    }

    // once per context, before any graph is computed: the context does not create its scheduler again (see llama_context::sched_new)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only) {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it == devices.end()) {
            return;
        }
        const int32_t id = (int32_t) (it - devices.begin());
        GGML_ASSERT(devices[id].borrow.ig < 0);
        borrow_create(id, size, plan_only);
    }

    size_t borrow_size(ggml_backend_dev_t dev) const {
        size_t res = 0;
        for (const device & d : devices) {
            if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
                res += d.borrow.n_bytes;
            }
        }
        return res;
    }

    bool borrow_active() const {
        return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
    }

    // the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
    // as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
    void build_borrow(const llm_graph_context & g, bool decoder) {
        borrow_build = nullptr;
        if (!borrow_active()) {
            return;
        }
        auto inp = std::make_unique<borrow_input>(this);
        const bool small = decoder && !g.cparams.training && g.ubatch.n_tokens > 0 && g.ubatch.n_tokens <= borrow_n_tokens;
        for (size_t id = 0; id < devices.size() && small; ++id) {
            const int32_t ig = devices[id].borrow.ig;
            if (ig < 0) {
                continue;
            }
            const group & gb = groups[ig];
            ggml_backend_t backend = devices[id].backend;
            auto add = [&](ggml_tensor * t) {
                ggml_set_output(t);
                ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
                ggml_build_forward_expand(g.gf, t);
                return t;
            };
            const int64_t n_total = gb.n_slots + n_zero + 1;
            for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
                const ggml_tensor * t = gb.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                inp->devs[id].banks.push_back(add(bank));
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const int64_t rows = gb.scale_rows[ip][k];
                    if (rows > 0) {
                        scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                        ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        add(scale_banks[k]);
                    }
                }
                inp->devs[id].scale_banks.push_back(scale_banks);
            }
        }
        borrow_build = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
    }

    // before each compute: a graph without the banks of a device overwrites them, a graph with them may have to fill them again
    void borrow_prepare(const borrow_input & inp) {
        borrow_build = nullptr;
        for (size_t id = 0; id < devices.size(); ++id) {
            borrowed & b = devices[id].borrow;
            if (b.ig < 0) {
                continue;
            }
            const auto & db = inp.devs[id];
            if (db.banks.empty()) {
                b.buf = nullptr;
                continue;
            }
            group & g = groups[b.ig];
            const ggml_tensor * first = db.banks[0];
            GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

            // copy() uploads the misses to the banks of this graph
            g.banks       = db.banks;
            g.scale_banks = db.scale_banks;
            if (first->buffer == b.buf && first->data == b.data && ggml_backend_buffer_get_size(first->buffer) == b.buf_size) {
                continue;
            }
            // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
            const bool moved = b.buf != nullptr;

            // the previous graph may still be writing there
            ggml_backend_synchronize(devices[id].backend);

            // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
                for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                    if (scale_bank != nullptr) {
                        ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                    }
                }
            }
            set_unit_input_scales(g);
            // the use statistics of the experts stay (see reset_slots), so get those of the device first
            download(g);
            reset_group(g);
            // the next lookup within the graph uploads the empty slots (see upload)
            g.dev.host_newer = true;

            b.buf      = first->buffer;
            b.data     = first->data;
            b.buf_size = ggml_backend_buffer_get_size(first->buffer);
            devices[id].n_fill++;

            const size_t offset = (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);
            LLAMA_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu\n", __func__, ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset);
            if (moved && !borrow_warned) {
                LLAMA_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), offset);
                borrow_warned = true;
            }
        }
    }

    // TIGWELD_MOE_CACHE_VERIFY=n: every n lookups of the host in a group, compare all its slots on the device with the host experts
    // the slots of the experts computed on the CPU must be zero
    struct {
        int64_t every = 0;
        int64_t n_lookup = 0;
        int64_t n_slot   = 0;
        int64_t n_zero   = 0;
        int64_t n_bad    = 0;
        std::vector<uint8_t> data;
    } vf;

    // the backend must be synchronized, after the uploads of the last lookup
    void verify(const group & g) {
        for (int32_t slot = 0; slot < g.n_slots && g.stride > 0; ++slot) {
            const int32_t key = g.lru.key_of[slot];
            if (key < 0) {
                continue;
            }
            const layer & l = layers[g.lru.key_layer(key)];
            const int32_t e = g.lru.key_expert(key);
            bool ok = l.slots[e] == slot && g.lru.list_of[slot] >= 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                vf.data.resize(w->nb[2]);
                ggml_backend_tensor_get(l.cached[ip], vf.data.data(), g.pos[slot]*g.stride, w->nb[2]);
                ok = ok && memcmp(vf.data.data(), (const uint8_t *) w->data + e*w->nb[2], w->nb[2]) == 0;
            }
            vf.n_slot++;
            if (!ok && vf.n_bad++ < 20) {
                LLAMA_LOG_ERROR("%s: slot %d of %d, key %d differs from the host\n", __func__, slot, g.n_slots, key);
            }
        }
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            const ggml_tensor * bank = g.banks[ip];
            const size_t size = bank->nb[2];
            vf.data.resize(ggml_nbytes(bank));
            ggml_backend_tensor_get(bank, vf.data.data(), 0, vf.data.size());
            for (int32_t slot = 0; slot < bank->ne[2]; ++slot) {
                const uint8_t * p = vf.data.data() + slot*size;
                const int32_t key = slot < g.n_slots ? g.lru.key_of[slot] : -1;
                bool ok = true;
                if (key >= 0) {
                    const int32_t il = g.lru.key_layer(key);
                    const int32_t e  = g.lru.key_expert(key);
                    const ggml_tensor * w = layers[il].experts[ip];
                    ok = g.lru.slot_map[il][e] == slot && memcmp(p, (const uint8_t *) w->data + e*w->nb[2], size) == 0;
                    vf.n_slot++;
                } else if (slot >= g.n_slots) {
                    ok = std::all_of(p, p + size, [](uint8_t x) { return x == 0; });
                    vf.n_zero++;
                }
                if (!ok && vf.n_bad++ < 20) {
                    LLAMA_LOG_ERROR("%s: slot %d of %d, tensor %zu, key %d differs from the host\n", __func__, slot, g.n_slots, ip, key);
                }
            }
        }
    }

    void log_stats() const {
        if (el.n_place > 0) {
            if (spare.n_take > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: elastic: took free memory %d times, %.0f MiB each, gave it back %d times, asked %lld times for its size, %.0f us each\n",
                    spare.n_take, spare.chunk/1024.0/1024.0, spare.n_back, (long long) spare.n_look, (double) spare.t_look/spare.n_look);
            }
            LLAMA_LOG_INFO("llama_moe_cache: elastic: up to %d slots in use, %lld experts dropped for other owners, placed %lld times, small ubatches use %.2f of %.2f MiB of the compute buffer\n",
                el.max_active, (long long) el.n_drop, (long long) el.n_place, el.used_small()/1024.0/1024.0, el.buf.size/1024.0/1024.0);
        }
        if (vf.every > 0) {
            LLAMA_LOG_WARN("llama_moe_cache: verify: %lld slots compared, %lld zero slots, %lld bad\n", (long long) vf.n_slot, (long long) vf.n_zero, (long long) vf.n_bad);
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (late.n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %llu batches of uploads next to the graphs\n", (unsigned long long) late.n);
        }
        if (late.n_kept > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu uploads waited for the end of a graph, %.1f%% of them for the next graph, %zu lost their slot before\n", late.n_kept, 100.0*late.n_rest/late.n_kept, late.n_lost);
        }
        if (balance.n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: the CPU also computed %.2f cached experts per layer\n", (double) balance.n_experts/balance.n);
        }
        if (ahead.n_up > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu experts uploaded ahead, %.1f%% of them used by the next layer\n", ahead.n_up, 100.0*ahead.n_used/ahead.n_up);
        }
        log("ubatch  > 8", stats_large);
        if (stream.n_ubatch > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: streamed the experts of %zu ubatches, %.2f MiB per ubatch\n", stream.n_ubatch, stream.bytes_up/1024.0/1024.0/stream.n_ubatch);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        for (const device & d : devices) {
            if (d.borrow.ig >= 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times\n", ggml_backend_buft_name(d.buft),
                    groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il, int64_t n_tokens) const {
    return pimpl->get_experts(w, il, n_tokens);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->spare = impl::host_threads_spare(g.cparams, g.n_tokens_ubatch);
        g.res->add_input(std::move(input));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    // the last layer can have fewer tokens than the ubatch
    const bool stream = pimpl->streams(il, g.n_tokens_ubatch);

    ggml_tensor * cpu_map  = cpu_part && !stream ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = stream ? pimpl->stream.items[pimpl->stream.item_of[il]].map :
        pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il, g.n_tokens_ubatch);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the layers that can have a CPU part leave the CPU share of their misses to the host, as with a slot map
        const bool share = cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr;
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.n_tokens_ubatch));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(g, il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il, g.n_tokens_ubatch), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(g, il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(g, il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }
        if (share) {
            res.host_ids = plane(assign, 4);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    if (layer.next != nullptr) {
        // read by the copy callback, as a source of the lookup it stays allocated until then
        ggml_build_forward_expand(g.gf, layer.next);
        slots->src[2] = layer.next;
    }
    if (pimpl->reading.memory && pimpl->hab.memory() && layer.logits != nullptr && il > 0 && il <= (int32_t) pimpl->ahead.map.size() && pimpl->ahead.map[il - 1] != nullptr &&
            selected_experts->ne[1] <= impl::max_ahead && layer.logits->type == GGML_TYPE_F32 && ggml_is_contiguous(layer.logits)) {
        slots->src[3] = layer.logits;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(g, il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il, g.n_tokens_ubatch));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il, g.n_tokens_ubatch));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    llama_moe_cache_lookup res;
    res.il      = il;
    res.slots   = ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]);
    res.cpu_ids = cpu_ids;
    res.cpu_map = cpu_map;
    res.sel     = ggml_reshape_2d(ctx0, ids, selected_experts->ne[0], selected_experts->ne[1]);

    return res;
}

ggml_tensor * llama_moe_cache::build_next(const llm_graph_context & g, ggml_tensor * cur, int32_t il) const {
    const auto & map = pimpl->ahead.map;
    if (il < 0 || il >= (int32_t) map.size() || map[il] == nullptr || cur->ne[1] > impl::max_ahead || cur->ne[1] != g.ubatch.n_tokens || (pimpl->ahead.budget == 0 && pimpl->reading.n_per_domain == 0)) {
        return nullptr;
    }
    if (!pimpl->hab.first() && std::all_of(map.begin() + il + 1, map.end(), [](const ggml_tensor * t) { return t == nullptr; })) {
        return nullptr; // the last map
    }
    ggml_tensor * res = ggml_mul_mat(g.ctx0, map[il], cur);
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(g, il));
    g.cb(res, "ffn_moe_next", il);
    return res;
}

ggml_tensor * llama_moe_cache::build_host_sum(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * weights, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) const {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_HOST_SUM");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!enabled || lookup.cpu_map == nullptr || !g.loras->empty()) {
        return nullptr;
    }
    if (lookup.sel->ne[1] > impl::max_lookup() || lookup.sel->ne[0] > pimpl->n_expert_used) {
        return nullptr;
    }
    for (const ggml_tensor * w : { gate, up, down }) {
        if (g.get_weight_scale(w) != nullptr || g.get_input_scale(w) != nullptr || g.hdmd != nullptr) {
            return nullptr;
        }
    }
    if (!ggml_cpu_moe_experts_supported(gate, up, down)) {
        return nullptr;
    }
    if (!pimpl->host_sum_state) {
        pimpl->host_sum_dims[0] = gate->ne[0];
        pimpl->host_sum_dims[1] = gate->ne[1];
        pimpl->host_sum_state.reset(ggml_cpu_moe_state_new(gate->ne[0], gate->ne[1], impl::max_lookup(), impl::max_lookup()*pimpl->n_expert_used));
        ggml_cpu_moe_state_set_side(pimpl->host_sum_state.get(), [](void * data) { ((impl *) data)->host_sum_side(); }, pimpl.get());
        auto & r = pimpl->reading;
        if (r.n_per_domain > 0 && !ggml_cpu_moe_state_init_read(pimpl->host_sum_state.get(), r.n_per_domain)) {
            LLAMA_LOG_WARN("llama_moe_cache: the L3 caches are not known, no experts are read into them\n");
            r.n_per_domain = 0;
        }
        if (pimpl->hab.now() != nullptr) {
            ggml_cpu_moe_state_set_mode(pimpl->host_sum_state.get(), pimpl->hab.now()->mode);
        }
    }
    if (pimpl->host_sum_dims[0] != gate->ne[0] || pimpl->host_sum_dims[1] != gate->ne[1]) {
        return nullptr;
    }
    auto & l = pimpl->layers[lookup.il];
    l.host_sum = true;
    l.host[0]  = *gate;
    l.host[1]  = *up;
    l.host[2]  = *down;
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(g.ctx0, cur);
    }
    if (!ggml_is_contiguous(weights)) {
        weights = ggml_cont(g.ctx0, weights);
    }

    ggml_tensor * args[] = { cur, lookup.sel, lookup.cpu_map, weights, gate, up, down };
    const int n_tasks = ggml_cpu_moe_state_n_tasks(pimpl->host_sum_state.get(), gate, up, lookup.sel->ne[0], lookup.sel->ne[1]);
    ggml_tensor * res = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, cur->ne[0], lookup.sel->ne[1], 1, 1, args, 7, ggml_cpu_moe_experts, n_tasks, pimpl->host_sum_state.get());
    g.cb(res, "ffn_moe_host_sum", lookup.il);

    return res;
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket = nullptr;
    ggml_tensor * input  = nullptr;
    ggml_tensor * sel    = nullptr;
    if (lookup.host_ids != nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);

        // no part for a graph that is only measured
        const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, build, user_data) : nullptr;
        if (part != nullptr || pimpl->hp.base == nullptr) {
            ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, part);
            ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(g, lookup.il));
            g.cb(ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, ticket);
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (ticket != nullptr) {
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(g, lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        if (g.moe_side != nullptr) {
            ggml_build_forward_expand(g.gf, g.moe_side);
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::graph_end() {
    ggml_cpu_moe_unpin_thread();
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::max_batch;
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    return n_tokens;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void llama_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    pimpl->borrow(backend, size, plan_only);
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool llama_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

void llama_moe_cache::borrow_invalidate() {
    for (auto & d : pimpl->devices) {
        d.borrow.buf = nullptr;
    }
}

void llama_moe_cache::build_borrow(const llm_graph_context & g, bool decoder) const {
    pimpl->build_borrow(g, decoder);
}

bool llama_moe_cache::elastic_draft() const {
    return pimpl->el.level > 0 && pimpl->el.draft;
}

int32_t llama_moe_cache::elastic() const {
    return pimpl->el.level;
}

bool llama_moe_cache::elastic_small(uint32_t n_tokens) {
    return n_tokens <= (uint32_t) impl::max_batch;
}

uint32_t llama_moe_cache::elastic_max_tokens() const {
    return (uint32_t) (pimpl->el.level > 0 ? impl::max_lookup() : impl::max_batch);
}

void llama_moe_cache::elastic_add(const void * owner, ggml_tensor * t) {
    pimpl->elastic_add(owner, t);
}

void llama_moe_cache::elastic_remove(const void * owner) {
    pimpl->elastic_remove(owner);
}

void llama_moe_cache::graph_launched(bool draft) {
    if (pimpl->late.keep) {
        pimpl->late_keep();
        pimpl->late_go(draft ? pimpl->late.n_draft : pimpl->late.n_main);
    }
}

void llama_moe_cache::trace_batch(bool draft, int32_t n_tokens, const int32_t * tokens, const int32_t * pos) {
    static const bool enabled = getenv("LLAMA_MOE_CACHE_TRACE_BATCH") != nullptr && atoi(getenv("LLAMA_MOE_CACHE_TRACE_BATCH")) != 0;
    if (enabled && pimpl->trace != nullptr) {
        pimpl->write_trace_batch(draft, n_tokens, tokens, pos);
    }
}

bool llama_moe_cache::spare_active() const {
    return pimpl->spare_active();
}

void llama_moe_cache::spare_release() {
    pimpl->spare_release();
    pimpl->spare.next = pimpl->el.n_small + 1;
}

void llama_moe_cache::elastic_use(const void * owner, uint32_t n_rows, bool shrink) {
    pimpl->elastic_use(owner, n_rows, shrink);
}

void llama_moe_cache::elastic_compute(const ggml_gallocr_graph_range * range, uint32_t n_tokens) {
    if (range != nullptr && n_tokens > impl::max_ahead) {
        pimpl->ab_read();
    }
    pimpl->elastic_compute(range, elastic_small(n_tokens), !pimpl->stream.items.empty() && n_tokens > impl::max_lookup());
}

void llama_moe_cache::stream_begin(uint32_t n_tokens) {
    if (!pimpl->stream.items.empty() && n_tokens > impl::max_lookup()) {
        if (pimpl->stream.active) {
            // copy() does not wait for the device, so the copies of the ubatch before can still read the inputs that are written next
            ggml_backend_synchronize(pimpl->devices[0].backend);
        }
        pimpl->stream_start(0);
        pimpl->stream_upload(pimpl->devices[0].backend, 0);
    }
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    llama_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}

void llama_moe_cache::read_first(const int32_t * tokens, uint32_t n_tokens) {
    pimpl->read_first(tokens, n_tokens);
}

void llama_moe_cache::host_ab_next(uint32_t n_tokens) {
    pimpl->host_ab_next(n_tokens);
}

int llama_moe_cache::host_ab() const {
    return pimpl->hab.cur;
}

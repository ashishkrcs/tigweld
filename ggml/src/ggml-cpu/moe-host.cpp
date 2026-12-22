#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "vec.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void relax() { _mm_pause(); }
#elif defined(__aarch64__) && !defined(_MSC_VER)
static inline void relax() { __asm__ volatile("yield" ::: "memory"); }
#else
static inline void relax() {}
#endif

// the cores grouped by the L3 cache that they share
struct cpu_domains {
    static constexpr int max_domains = 16;

    struct core {
        int l3;
        int cpu[2]; // the hardware threads, the second one is -1 without SMT
    };
    std::vector<core> cores; // sorted by l3
    int n_domains = 1;

    static int read_int(const char * fmt, int cpu) {
        char path[128];
        snprintf(path, sizeof(path), fmt, cpu);
        FILE * f = fopen(path, "r");
        int v = -1;
        if (f != nullptr) {
            if (fscanf(f, "%d", &v) != 1) {
                v = -1;
            }
            fclose(f);
        }
        return v;
    }

    cpu_domains() {
#if defined(__linux__)
        std::vector<int> ids;
        for (int cpu = 0; cpu < (int) std::thread::hardware_concurrency(); ++cpu) {
            const int l3    = read_int("/sys/devices/system/cpu/cpu%d/cache/index3/id", cpu);
            const int first = read_int("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu); // the list starts with the first thread
            if (l3 < 0 || first < 0) {
                cores.clear();
                return;
            }
            if (first == cpu) {
                cores.push_back({ l3, { cpu, -1 } });
            } else {
                for (auto & c : cores) {
                    if (c.cpu[0] == first) {
                        c.cpu[1] = cpu;
                    }
                }
            }
            if (std::find(ids.begin(), ids.end(), l3) == ids.end()) {
                ids.push_back(l3);
            }
        }
        std::stable_sort(cores.begin(), cores.end(), [](const core & a, const core & b) { return a.l3 < b.l3; });
        std::sort(ids.begin(), ids.end());
        for (auto & c : cores) {
            c.l3 = (int) (std::find(ids.begin(), ids.end(), c.l3) - ids.begin());
        }
        if (ids.size() > max_domains || cores.size() % ids.size() != 0) {
            cores.clear();
            return;
        }
        n_domains = (int) ids.size();
#endif
    }

    static void pin(const core & c, bool second) {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(second && c.cpu[1] >= 0 ? c.cpu[1] : c.cpu[0], &set);
        if (!second && c.cpu[1] >= 0) {
            CPU_SET(c.cpu[1], &set);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
        GGML_UNUSED(c);
        GGML_UNUSED(second);
#endif
    }
};

// the core that the op pinned this thread to, and the CPUs it could use before
struct thread_place {
    int core = -1;
#if defined(__linux__)
    cpu_set_t before;
    void save() {
        if (core < 0 && pthread_getaffinity_np(pthread_self(), sizeof(before), &before) != 0) {
            CPU_ZERO(&before);
        }
    }
    void restore() {
        if (core >= 0 && CPU_COUNT(&before) > 0) {
            pthread_setaffinity_np(pthread_self(), sizeof(before), &before);
        }
        core = -1;
    }
#else
    void save() {}
    void restore() { core = -1; }
#endif
};

static thread_local thread_place this_thread_place;

// threads that read experts into the L3 cache of the cores that will compute them, while the other threads wait for the device
struct expert_reader {
    const cpu_domains & dom;
    const int n_per_domain;

    ggml_cpu_moe_read_job job = {};
    std::vector<int32_t> experts;
    int n_experts = 0;

    alignas(64) std::atomic<uint32_t> gen{0};      // the current job
    alignas(64) std::atomic<uint32_t> chosen{0};   // the last job that has its experts
    alignas(64) std::atomic<uint32_t> started{0};  // the last job that may read
    alignas(64) std::atomic<uint32_t> stopped{0};  // the last job that must stop
    alignas(64) std::atomic<int>      busy{0};
    std::atomic<bool>    quit{false};
    std::atomic<int>     sleepers{0};
    std::atomic<int64_t> n_bytes{0};
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<std::thread> threads;

    expert_reader(const cpu_domains & dom, int n_per_domain) : dom(dom), n_per_domain(n_per_domain) {
        experts.resize(1024);
        for (int i = 0; i < dom.n_domains*n_per_domain; ++i) {
            threads.emplace_back([this, i] { run(i); });
        }
    }

    ~expert_reader() {
        stop();
        {
            std::lock_guard<std::mutex> lock(mtx);
            quit = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void stop() {
        stopped.store(gen.load(std::memory_order_relaxed), std::memory_order_release);
    }

    void start() {
        started.store(gen.load(std::memory_order_relaxed), std::memory_order_release);
    }

    // false if the threads still leave the last job
    bool submit(const ggml_cpu_moe_read_job & next) {
        if (busy.load(std::memory_order_acquire) != 0) {
            return false;
        }
        job = next;
        busy.store((int) threads.size(), std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lock(mtx); }
            cv.notify_all();
        }
        return true;
    }

    bool is_stopped(uint32_t g) const {
        return (int32_t) (stopped.load(std::memory_order_acquire) - g) >= 0;
    }

    // one load per cache line
    bool read(const char * p, size_t size, uint32_t g) {
        static constexpr size_t part = 4096;
        for (size_t i = 0; i < size; i += part) {
            if (is_stopped(g)) {
                return false;
            }
            const size_t end = std::min(size, i + part);
            for (size_t j = i; j < end; j += 64) {
                (void) *(const volatile char *) (p + j);
            }
        }
        n_bytes.fetch_add(size, std::memory_order_relaxed);
        return true;
    }

    void run(int id) {
        const int d = id/n_per_domain;
        const int k = id%n_per_domain;
        const int per_domain = (int) dom.cores.size()/dom.n_domains;
        // the last cores of the domain first, the first thread of the graph has more to do
        cpu_domains::pin(dom.cores[d*per_domain + per_domain - 1 - k%per_domain], true);

        uint32_t seen = 0;
        while (true) {
            // the next job comes within a layer during generation, else sleep
            const int64_t t0 = ggml_time_us();
            for (int i = 0; gen.load(std::memory_order_acquire) == seen; ++i) {
                relax();
                if (i % 256 == 255 && ggml_time_us() - t0 > 2000) {
                    std::unique_lock<std::mutex> lock(mtx);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lock, [&] { return quit || gen.load(std::memory_order_seq_cst) != seen; });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    if (quit) {
                        return;
                    }
                }
                if (quit) {
                    return;
                }
            }
            const uint32_t g = seen + 1;
            seen = g;
            if (id == 0 && !is_stopped(g)) {
                n_experts = job.choose(job.data, experts.data(), (int) experts.size());
                chosen.store(g, std::memory_order_release);
            }
            bool go = true;
            const int64_t t1 = ggml_time_us();
            for (int i = 0; go && (chosen.load(std::memory_order_acquire) != g || (int32_t) (started.load(std::memory_order_acquire) - g) < 0); ++i) {
                relax();
                go = !is_stopped(g) && (i % 256 != 255 || ggml_time_us() - t1 < 5000);
            }
            if (go) {
                for (int i = 0; i < n_experts && go; ++i) {
                    for (const ggml_tensor & w : job.experts) {
                        const int64_t n  = w.ne[1]/dom.n_domains; // rows of the domain
                        const int64_t r0 = d*n + n*k/n_per_domain;
                        const int64_t r1 = d*n + n*(k + 1)/n_per_domain;
                        go = go && read((const char *) w.data + experts[i]*w.nb[2] + r0*w.nb[1], (r1 - r0)*w.nb[1], g);
                    }
                }
            }
            busy.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

struct ggml_cpu_moe_state {
    struct pair { int32_t e; int32_t t; float w; }; // expert, token, weight

    int64_t max_tokens = 0;
    int64_t max_pairs  = 0;

    // the pairs of an op with many of them, made by the first thread that comes
    std::vector<pair>    pairs;
    std::vector<int32_t> first;
    int n_pairs = 0;
    int n_exp   = 0;
    alignas(64) std::atomic<int64_t> list_taken{0};
    std::atomic<int64_t>             list_done{0};

    // the steps wait for their work, not for all the threads, so a thread can come late
    alignas(64) std::atomic<int64_t> next_x{0}; // the next input row to convert
    alignas(64) std::atomic<int64_t> done_x{0};
    struct alignas(64) counter {
        std::atomic<int64_t> next{0};
    };
    counter next_e[cpu_domains::max_domains];   // per L3 cache: the next row of the gate and up projections of all experts
    counter next_d[cpu_domains::max_domains];   // and of the down projections
    alignas(64) std::atomic<int64_t> done_e{0}; // experts that have the input of their down projection
    alignas(64) std::atomic<int>     n_exit{0};

    std::vector<std::atomic<int64_t>> done_rows; // [max_pairs] rows done of each expert
    std::vector<char>  x;                        // the input rows in the type of the dot product
    std::vector<float> gate, up;                 // [n_ff] per pair of expert and token
    std::vector<char>  mid;                      // the inputs of the down projection in the type of the dot product

    ggml_cpu_moe_side_t side = nullptr;          // called by the first thread before it takes work
    void * side_data = nullptr;

    cpu_domains dom;
    std::unique_ptr<expert_reader> reader;
    bool read_early = getenv("TIGWELD_L3_EARLY") != nullptr; // read next to the op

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
    void leave(int nth, int n_exp) {
        if (n_exit.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            next_x = 0;
            done_x = 0;
            done_e = 0;
            list_taken = 0;
            list_done  = 0;
            for (int d = 0; d < cpu_domains::max_domains; ++d) {
                next_e[d].next.store(0, std::memory_order_relaxed);
                next_d[d].next.store(0, std::memory_order_relaxed);
            }
            for (int i = 0; i < n_exp; ++i) {
                done_rows[i].store(0, std::memory_order_relaxed);
            }
            n_exit.store(0, std::memory_order_release);
            // the memory is idle now
            if (reader && !read_early) {
                reader->start();
            }
        }
    }
};

// up to this number of pairs each thread makes the list of its own on the stack
static constexpr int ggml_cpu_moe_few_pairs = 256;

ggml_cpu_moe_state * ggml_cpu_moe_state_new(int64_t n_embd, int64_t n_ff, int64_t max_tokens, int64_t max_pairs) {
    auto * st = new ggml_cpu_moe_state;
    st->max_tokens = max_tokens;
    st->max_pairs  = max_pairs;
    // the types of the dot products are not larger than F32
    st->done_rows = std::vector<std::atomic<int64_t>>(max_pairs);
    st->x   .resize(max_tokens*(n_embd*sizeof(float) + 64) + 64);
    st->mid .resize(max_pairs*(n_ff*sizeof(float)    + 64) + 64);
    st->gate.resize(max_pairs*n_ff);
    st->up  .resize(max_pairs*n_ff);
    if (max_pairs > ggml_cpu_moe_few_pairs) {
        st->pairs.resize(max_pairs);
        st->first.resize(max_pairs + 1);
    }
    return st;
}

bool ggml_cpu_moe_state_init_read(ggml_cpu_moe_state * state, int n_per_domain) {
    if (n_per_domain <= 0 || state->dom.cores.empty()) {
        return false;
    }
    state->reader = std::make_unique<expert_reader>(state->dom, n_per_domain);
    return true;
}

bool ggml_cpu_moe_state_read(ggml_cpu_moe_state * state, const ggml_cpu_moe_read_job * job) {
    if (!state->reader || !state->reader->submit(*job)) {
        return false;
    }
    if (state->read_early) {
        state->reader->start();
    }
    return true;
}

bool ggml_cpu_moe_state_can_read(const ggml_cpu_moe_state * state) {
    return state->reader && state->reader->busy.load(std::memory_order_acquire) == 0;
}

void ggml_cpu_moe_state_stop_read(ggml_cpu_moe_state * state) {
    if (state->reader) {
        state->reader->stop();
    }
}

void ggml_cpu_moe_state_start_read(ggml_cpu_moe_state * state) {
    if (state->reader) {
        state->reader->start();
    }
}

int64_t ggml_cpu_moe_state_bytes_read(const ggml_cpu_moe_state * state) {
    return state->reader ? state->reader->n_bytes.load() : 0;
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

void ggml_cpu_moe_unpin_thread(void) {
    this_thread_place.restore();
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

    // with a reader, each thread computes the rows in the L3 cache of its core first
    int n_dom = 1;
    int dom   = 0;
    if (st.reader && nth == (int) st.dom.cores.size() && n_embd % (16*st.dom.n_domains) == 0 && n_ff % (8*st.dom.n_domains) == 0) {
        n_dom = st.dom.n_domains;
        dom   = st.dom.cores[ith].l3;
        thread_place & tp = this_thread_place;
        if (tp.core != ith) {
            tp.save();
            tp.core = ith;
            cpu_domains::pin(st.dom.cores[ith], false);
        }
    }
    const int nth_dom = nth/n_dom;
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(weights) && ggml_is_contiguous(dst));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    // the tokens of each expert
    using pair = ggml_cpu_moe_state::pair;
    const int64_t n_ids = n_used*n_tokens;
    GGML_ASSERT(n_ids <= st.max_pairs && n_tokens <= st.max_tokens);
    const auto expert_of = [&](int64_t i) { return ((const int32_t *) map->data)[((const int32_t *) ids->data)[i]]; };

    pair    pairs_few[ggml_cpu_moe_few_pairs];
    int32_t first_few[ggml_cpu_moe_few_pairs + 1]; // the first pair of each expert
    const pair    * pairs = pairs_few;
    const int32_t * first = first_few;
    int n_pairs = 0;
    int n_exp   = 0;
    if (n_ids <= ggml_cpu_moe_few_pairs) {
        // every thread makes the same list
        for (int64_t i = 0; i < n_ids; ++i) {
            const int32_t e = expert_of(i);
            if (e >= 0) {
                pairs_few[n_pairs++] = { e, (int32_t) (i/n_used), ((const float *) weights->data)[i] };
            }
        }
        std::sort(pairs_few, pairs_few + n_pairs, [](const pair & a, const pair & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
        for (int i = 0; i < n_pairs; ++i) {
            if (i == 0 || pairs_few[i].e != pairs_few[i - 1].e) {
                first_few[n_exp++] = i;
            }
        }
        first_few[n_exp] = n_pairs;
    } else {
        if (st.list_taken.fetch_add(1, std::memory_order_relaxed) == 0) {
            // counting sort, the tokens of an expert stay in order
            const int64_t n_expert = ggml_nelements(map);
            std::vector<int32_t> pos(n_expert + 1, 0);
            for (int64_t i = 0; i < n_ids; ++i) {
                const int32_t e = expert_of(i);
                if (e >= 0) {
                    pos[e + 1]++;
                }
            }
            st.n_exp = 0;
            for (int64_t e = 0; e < n_expert; ++e) {
                if (pos[e + 1] > 0) {
                    st.first[st.n_exp++] = pos[e];
                }
                pos[e + 1] += pos[e];
            }
            st.n_pairs = pos[n_expert];
            st.first[st.n_exp] = st.n_pairs;
            for (int64_t i = 0; i < n_ids; ++i) {
                const int32_t e = expert_of(i);
                if (e >= 0) {
                    st.pairs[pos[e]++] = { e, (int32_t) (i/n_used), ((const float *) weights->data)[i] };
                }
            }
            st.list_done.store(1, std::memory_order_release);
        }
        st.wait(st.list_done, 1);
        pairs   = st.pairs.data();
        first   = st.first.data();
        n_pairs = st.n_pairs;
        n_exp   = st.n_exp;
    }
    if (n_pairs == 0) {
        if (ith == 0) {
            memset(dst->data, 0, ggml_nbytes(dst));
        }
        st.leave(nth, 0);
        return;
    }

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

    // the rows of the gate and up projections of all experts, then those of the other domains
    const int64_t n_rows_e = n_ff/n_dom;
    for (int k = 0; k < n_dom; ++k) {
        const int d = (dom + k)%n_dom;
        for (int64_t i0, i1; st.take(st.next_e[d].next, n_exp*n_rows_e, n_rows_e, 8, nth_dom, i0, i1); ) {
            const int     ie = (int) (i0/n_rows_e);
            const int64_t r0 = d*n_rows_e + i0 - ie*n_rows_e;
            const int64_t r1 = d*n_rows_e + i1 - ie*n_rows_e;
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
    }
    st.wait(st.done_e, n_exp);

    // the rows of the down projections, all experts together
    const int64_t n_rows_d = n_embd/n_dom;
    for (int k = 0; k < n_dom; ++k) {
        const int d = (dom + k)%n_dom;
        for (int64_t i0, i1; st.take(st.next_d[d].next, n_rows_d, n_rows_d, 16, nth_dom, i0, i1); ) {
            const int64_t r0 = d*n_rows_d + i0;
            const int64_t r1 = d*n_rows_d + i1;
            for (int64_t t = 0; t < n_tokens; ++t) {
                memset((float *) dst->data + t*n_embd + r0, 0, (r1 - r0)*sizeof(float));
            }
            for (int ie = 0; ie < n_exp; ++ie) {
                const char * wd = (const char *) down->data + pairs[first[ie]].e*down->nb[2];
                for (int64_t r = r0; r < r1; ++r) {
                    for (int p = first[ie]; p < first[ie + 1]; ++p) {
                        float v;
                        td->vec_dot(n_ff, &v, 0, wd + r*down->nb[1], 0, midq + p*size_mid, 0, 1);
                        ((float *) dst->data)[pairs[p].t*n_embd + r] += pairs[p].w*v;
                    }
                }
            }
        }
    }
    st.leave(nth, n_exp);
}

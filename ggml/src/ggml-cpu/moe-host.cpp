#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "vec.h"
#include "moe-host-x86.h"
#include "moe-next.h"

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

static inline int64_t time_ns() {
#if defined(__linux__)
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec*1000000000 + ts.tv_nsec;
#else
    return ggml_time_us()*1000;
#endif
}

// TIGWELD_HOST_LOG=<file>: times and experts of each op and of the reads before it, for a replay
// TIGWELD_HOST_LOG_X=1: also the input rows
struct moe_log {
    static constexpr int max_threads = 32;
    FILE * f = nullptr;
    bool   x = false;
    int64_t t_stop = 0;                    // the device has the experts of the layer
    struct alignas(64) reader { int64_t t0 = 0, t1 = 0, bytes = 0; } readers[max_threads];
    struct alignas(64) thread { int64_t t[6] = {}; } threads[max_threads];
    std::vector<reader>  last;             // the reads of the last job that was stopped
    std::vector<int32_t> last_experts;
    uint32_t             last_gen = 0;

    moe_log() {
        if (const char * path = getenv("TIGWELD_HOST_LOG"); path != nullptr && *path != '\0') {
            f = fopen(path, "wb");
            if (f != nullptr) {
                setvbuf(f, nullptr, _IOFBF, 1 << 20);
            }
            const char * env = getenv("TIGWELD_HOST_LOG_X");
            x = env != nullptr && atoi(env) != 0;
        }
    }
    ~moe_log() {
        if (f != nullptr) {
            fclose(f);
        }
    }
};

struct moe_counter {
    alignas(64) std::atomic<int64_t> next{0};
};

struct moe_pair { int32_t e; int32_t t; float w; }; // expert, token, weight

// the work of an op with few pairs, in the same order for each L3 cache: the threads take units from the front, the readers go ahead of them
// first the experts that the L3 caches have, then the others, each time the gate and up rows of all experts, then their down rows
struct moe_order {
    static constexpr int max_experts = 256;
    static constexpr int n_unit      = 16; // units per L3 cache in the gate and up rows of an expert, and in its down rows

    struct unit {
        int  k;    // the place of the expert
        bool down;
        int  i;    // 0 to n_unit - 1
    };

    ggml_tensor w[3]; // gate, up and down projections of all experts
    int32_t expert[max_experts];
    int n        = 0;
    int n_cached = 0;

    int size() const { return 2*n_unit*n; }
    int first_read() const { return 2*n_unit*n_cached; }
    // the end of the gate and up rows of an expert
    int end_gate_up(int k) const { return k < n_cached ? (k + 1)*n_unit : first_read() + (k - n_cached + 1)*n_unit; }

    unit at(int u) const {
        const int  base = u < first_read() ? 0 : first_read();
        const int  k0   = u < first_read() ? 0 : n_cached;
        const int  m    = u < first_read() ? n_cached : n - n_cached;
        const bool down = u - base >= m*n_unit;
        const int  v    = u - base - (down ? m*n_unit : 0);
        return { k0 + v/n_unit, down, v%n_unit };
    }
};

// threads that read experts into the L3 cache of the cores that will compute them, while the other threads wait for the device
struct expert_reader {
    const cpu_domains & dom;
    const int n_per_domain;

    ggml_cpu_moe_read_job job = {};
    std::vector<int32_t> experts;
    int n_experts = 0;
    moe_log & log;

    alignas(64) std::atomic<uint32_t> gen{0};      // the current job
    alignas(64) std::atomic<uint32_t> chosen{0};   // the last job that has its experts
    alignas(64) std::atomic<uint32_t> started{0};  // the last job that may read
    alignas(64) std::atomic<uint32_t> stopped{0};  // the last job that must stop
    alignas(64) std::atomic<int>      busy{0};
    std::atomic<bool>    quit{false};
    std::atomic<int>     sleepers{0};
    std::atomic<uint32_t> alarm{0};                // the threads that sleep wake up when it changes
    std::atomic<int64_t> n_bytes{0};
    int n_read[cpu_domains::max_domains] = {};     // the experts of the last job that are read completely

    // the experts of the next op, they come before the experts of the job
    moe_order   order;
    moe_counter * next = nullptr;                  // the next unit of each L3 cache
    bool        ordered = false;                   // for the next op
    alignas(64) std::atomic<uint32_t> want_gen{0};
    alignas(64) std::atomic<uint32_t> want_done{0}; // the op of this order has ended
    alignas(64) std::atomic<int>      want_busy{0};

    // or all threads help with the op: k is the number of the thread in the L3 cache d, those from n_per_domain on do nothing else
    void (*help)(void * data, int d, int k) = nullptr;
    void * help_data = nullptr;
    int    n_help    = 0;                          // more threads per L3 cache for that
    bool   alone     = false;                      // the graph has no other thread on these cores

    std::mutex mtx;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    std::vector<std::thread> helpers;

    expert_reader(const cpu_domains & dom, int n_per_domain, moe_log & log, int n_help, bool alone, void (*help)(void *, int, int), void * help_data) :
            dom(dom), n_per_domain(n_per_domain), log(log), help(help), help_data(help_data), n_help(n_help), alone(alone) {
        experts.resize(1024);
        for (int i = 0; i < dom.n_domains*n_per_domain; ++i) {
            threads.emplace_back([this, i] { run(i); });
        }
        const int per_domain = (int) dom.cores.size()/dom.n_domains;
        for (int d = 0; d < dom.n_domains; ++d) {
            for (int k = n_per_domain; k < n_per_domain + n_help && k < per_domain; ++k) {
                // the first core belongs to the thread that also feeds the device
                if (d > 0 || k < per_domain - 1) {
                    helpers.emplace_back([this, d, k] { run_help(d, k); });
                }
            }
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
        for (auto & t : helpers) {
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
        for (int d = 0; d < dom.n_domains; ++d) {
            n_read[d] = 0;
        }
        busy.store((int) threads.size(), std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        wake();
        return true;
    }

    void wake() {
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lock(mtx); }
            cv.notify_all();
        }
    }

    void ring() {
        alarm.fetch_add(1, std::memory_order_seq_cst);
        wake();
    }

    // the experts of the next op, after stop() and before submit() of the job for the layer after it
    void want(const ggml_tensor * const w[3], const int32_t * list, int n) {
        while (busy.load(std::memory_order_acquire) != 0 || want_busy.load(std::memory_order_acquire) != 0) {
            relax();
        }
        ordered = n > 0 && n <= moe_order::max_experts;
        if (!ordered) {
            return;
        }
        for (int i = 0; i < 3; ++i) {
            order.w[i] = *w[i];
        }
        std::copy(list, list + n, order.expert);
        std::sort(order.expert, order.expert + n);
        order.n = n;
        cached_first(order);
        if (order.n_cached < n) {
            want_busy.store((int) threads.size(), std::memory_order_relaxed);
            want_gen.fetch_add(1, std::memory_order_seq_cst);
            wake();
        }
    }

    // the experts that all L3 caches have from the last job come first
    void cached_first(moe_order & o) {
        int n_all = n_experts;
        for (int d = 0; d < dom.n_domains; ++d) {
            n_all     = std::min(n_all, n_read[d]);
            n_read[d] = 0;
        }
        const auto end = experts.begin() + n_all;
        o.n_cached = (int) (std::stable_partition(o.expert, o.expert + o.n, [&](int32_t e) { return std::find(experts.begin(), end, e) != end; }) - o.expert);
    }

    // all threads call help
    void call_help() {
        want_gen.fetch_add(1, std::memory_order_seq_cst);
        wake();
    }

    // the first thread: makes the list of a new job
    void choose() {
        const uint32_t g = gen.load(std::memory_order_acquire);
        if (chosen.load(std::memory_order_relaxed) != g && !is_stopped(g)) {
            n_experts = job.choose(job.data, experts.data(), (int) experts.size());
            chosen.store(g, std::memory_order_release);
        }
    }

    // the op has ended
    void end_order() {
        want_done.store(want_gen.load(std::memory_order_relaxed), std::memory_order_release);
        ordered = false;
    }

    // the rows of a unit
    static void rows_of(const ggml_tensor & w, int n_domains, int d, int i0, int i1, int64_t & r0, int64_t & r1) {
        const int64_t n = w.ne[1]/n_domains;
        r0 = d*n + n*i0/moe_order::n_unit;
        r1 = d*n + n*i1/moe_order::n_unit;
    }

    // reads the experts of the op that no L3 cache has, ahead of the threads that compute them
    void read_wanted(int id, uint32_t g) {
        const int d = id/n_per_domain;
        const int k = id%n_per_domain;
        const auto ended = [&] { return (int32_t) (want_done.load(std::memory_order_acquire) - g) >= 0; };
        for (int u = order.first_read(); u < order.size(); ++u) {
            if (ended()) {
                return;
            }
            u = std::max(u, (int) std::min<int64_t>(next[d].next.load(std::memory_order_relaxed), order.size()));
            if (u >= order.size()) {
                return;
            }
            if (u%n_per_domain != k) {
                continue;
            }
            const moe_order::unit t = order.at(u);
            for (int i = t.down ? 2 : 0; i < (t.down ? 3 : 2); ++i) {
                const ggml_tensor & w = order.w[i];
                int64_t r0, r1;
                rows_of(w, dom.n_domains, d, t.i, t.i + 1, r0, r1);
                const char * p = (const char *) w.data + order.expert[t.k]*w.nb[2];
                for (size_t j = r0*w.nb[1]; j < r1*w.nb[1]; j += 64) {
                    (void) *(const volatile char *) (p + j);
                }
            }
        }
    }

    bool wanted(int id, uint32_t & seen) {
        if (want_gen.load(std::memory_order_acquire) == seen) {
            return false;
        }
        seen++;
        if (help != nullptr) {
            help(help_data, id/n_per_domain, id%n_per_domain);
            return true;
        }
        read_wanted(id, seen);
        want_busy.fetch_sub(1, std::memory_order_acq_rel);
        return true;
    }

    void run_help(int d, int k) {
        const int per_domain = (int) dom.cores.size()/dom.n_domains;
        cpu_domains::pin(dom.cores[d*per_domain + per_domain - 1 - k], !alone);
        uint32_t seen = 0;
        while (true) {
            int64_t  t0   = ggml_time_us();
            uint32_t rung = alarm.load(std::memory_order_acquire);
            for (int i = 0; want_gen.load(std::memory_order_acquire) == seen; ++i) {
                if (quit) {
                    return;
                }
                relax();
                if (i % 256 == 255 && ggml_time_us() - t0 > 2000) {
                    std::unique_lock<std::mutex> lock(mtx);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lock, [&] { return quit || alarm.load(std::memory_order_seq_cst) != rung || want_gen.load(std::memory_order_seq_cst) != seen; });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    t0   = ggml_time_us();
                    rung = alarm.load(std::memory_order_acquire);
                }
            }
            seen = want_gen.load(std::memory_order_acquire);
            help(help_data, d, k);
        }
    }

    // keeps the last job for the log
    void keep_last() {
        while (busy.load(std::memory_order_acquire) != 0) {
            relax();
        }
        const uint32_t g = gen.load(std::memory_order_relaxed);
        const bool any = g != log.last_gen && chosen.load(std::memory_order_relaxed) == g;
        log.last_gen = g;
        log.last.assign(log.readers, log.readers + (any ? threads.size() : 0));
        log.last_experts.assign(experts.begin(), experts.begin() + (any ? n_experts : 0));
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
        cpu_domains::pin(dom.cores[d*per_domain + per_domain - 1 - k%per_domain], !alone);

        uint32_t seen = 0;
        uint32_t seen_want = 0;
        while (true) {
            if (wanted(id, seen_want)) {
                continue;
            }
            // the next job comes within a layer during generation, else sleep
            int64_t  t0   = ggml_time_us();
            uint32_t rung = alarm.load(std::memory_order_acquire);
            for (int i = 0; gen.load(std::memory_order_acquire) == seen && want_gen.load(std::memory_order_acquire) == seen_want; ++i) {
                relax();
                if (i % 256 == 255 && ggml_time_us() - t0 > 2000) {
                    std::unique_lock<std::mutex> lock(mtx);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lock, [&] { return quit || alarm.load(std::memory_order_seq_cst) != rung || gen.load(std::memory_order_seq_cst) != seen || want_gen.load(std::memory_order_seq_cst) != seen_want; });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    if (quit) {
                        return;
                    }
                    t0   = ggml_time_us();
                    rung = alarm.load(std::memory_order_acquire);
                }
                if (quit) {
                    return;
                }
            }
            if (want_gen.load(std::memory_order_acquire) != seen_want || gen.load(std::memory_order_acquire) == seen) {
                continue;
            }
            const uint32_t g = seen + 1;
            seen = g;
            if (id == 0) {
                choose();
            }
            bool go = true;
            const int64_t t1 = ggml_time_us();
            for (int i = 0; go && (chosen.load(std::memory_order_acquire) != g || (int32_t) (started.load(std::memory_order_acquire) - g) < 0); ++i) {
                wanted(id, seen_want);
                relax();
                go = !is_stopped(g) && (i % 256 != 255 || ggml_time_us() - t1 < 5000);
            }
            if (log.f != nullptr) {
                log.readers[id] = { go ? time_ns() : 0, 0, 0 };
            }
            if (go) {
                for (int i = 0; i < n_experts && go; ++i) {
                    for (const ggml_tensor & w : job.experts) {
                        const int64_t n  = w.ne[1]/dom.n_domains; // rows of the domain
                        const int64_t r0 = d*n + n*k/n_per_domain;
                        const int64_t r1 = d*n + n*(k + 1)/n_per_domain;
                        go = go && read((const char *) w.data + experts[i]*w.nb[2] + r0*w.nb[1], (r1 - r0)*w.nb[1], g);
                        log.readers[id].bytes += go ? (r1 - r0)*w.nb[1] : 0;
                    }
                    if (k == 0) {
                        n_read[d] += go;
                    }
                }
            }
            if (log.f != nullptr) {
                log.readers[id].t1 = time_ns();
            }
            busy.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

#if defined(GGML_MOE_HOST_FAST)
// TIGWELD_HOST_FAST=3: the work of an op with few pairs, for the threads of the op and for helpers that can start before them
// TIGWELD_HOST_FAST=4: the op has one thread, the helpers use all the other cores
struct moe_team {
    using block_x = moe_x86::block_x;
    static constexpr int max_pairs = 256;
    static constexpr int max_rows  = 64; // tokens
    enum { CLOSED, MAKING, OPEN, NO_FIT };

    expert_reader & reader;
    const int     n_dom;
    const int     nth_dom;    // threads per L3 cache
    const bool    read_early; // the readers go on with the next layer, else they help
    const int64_t n_embd;
    const int64_t n_ff;

    std::vector<block_x> x, mid;
    std::vector<float>   gate, up, out;

    // the op, written by one thread while the others cannot take work
    const ggml_tensor * dst = nullptr;
    moe_order order;
    moe_pair  pairs[max_pairs]; // sorted by expert
    int       n_pairs  = 0;
    int       n_tokens = 0;
    int32_t   first [moe_order::max_experts]; // the first pair of each expert of the order
    int32_t   n_rows[moe_order::max_experts];
    int64_t   t_open = 0;
    int64_t   t_done = 0;

    alignas(64) std::atomic<int> phase{CLOSED};
    alignas(64) std::atomic<int> users{0};   // helpers
    alignas(64) std::atomic<int> next_x{0};
    alignas(64) std::atomic<int> done_x{0};
    alignas(64) std::atomic<int> done{0};    // parts of the result
    moe_counter next_u[cpu_domains::max_domains]; // per L3 cache: the next unit of the order
    struct alignas(64) counter { std::atomic<int> n{0}; };
    counter rows  [moe_order::max_experts]; // rows of the gate and up projections that are done
    counter ready [moe_order::max_experts]; // the expert has the input of its down projection
    std::atomic<int> summed[cpu_domains::max_domains*moe_order::n_unit] = {}; // the experts that are done, for each part of the result

    moe_team(expert_reader & reader, int nth, bool read_early, int64_t n_embd, int64_t n_ff, int64_t max_tokens) :
            reader(reader), n_dom(reader.dom.n_domains), nth_dom(nth/reader.dom.n_domains), read_early(read_early), n_embd(n_embd), n_ff(n_ff) {
        x   .resize(std::min<int64_t>(max_tokens, max_rows)*n_embd/QK_K);
        mid .resize(max_pairs*n_ff/QK_K);
        gate.resize(max_pairs*n_ff);
        up  .resize(max_pairs*n_ff);
        out .resize(max_pairs*n_embd);
    }

    int n_parts() const { return n_dom*moe_order::n_unit; }

    static bool fits(int64_t n_used, int64_t n_tokens) { return n_used*n_tokens <= max_pairs && n_tokens <= max_rows; }

    // the types without a fast kernel use the dot product of the library, its input rows are not larger than block_x
    static void convert(ggml_type type, const float * x, block_x * y, int64_t n) {
        if (moe_x86::get_rows(type) != nullptr) {
            moe_x86::convert(x, y, n);
        } else {
            ggml_get_type_traits_cpu(ggml_get_type_traits_cpu(type)->vec_dot_type)->from_float(x, y, n);
        }
    }

    static void dot(const ggml_tensor & w, int32_t e, int64_t r0, int64_t r1, int nr, const block_x * const * in, float * const * res) {
        const char * p = (const char *) w.data + e*w.nb[2] + r0*w.nb[1];
        if (const auto fn = moe_x86::get_rows(w.type); fn != nullptr) {
            fn(w.ne[0], p, r1 - r0, nr, in, res);
            return;
        }
        const auto vec_dot = ggml_get_type_traits_cpu(w.type)->vec_dot;
        for (int64_t r = 0; r < r1 - r0; ++r, p += w.nb[1]) {
            for (int i = 0; i < nr; ++i) {
                vec_dot((int) w.ne[0], res[i] + r, 0, p, 0, in[i], 0, 1);
            }
        }
    }

    // false if the op does not fit. before_job: the readers have finished the job for this op and do not have the next one yet
    bool prepare(ggml_tensor * op, bool before_job) {
        const ggml_tensor * ids     = op->src[1];
        const ggml_tensor * map     = op->src[2];
        const ggml_tensor * weights = op->src[3];
        for (int i = 0; i < 3; ++i) {
            order.w[i] = *op->src[4 + i];
        }
        dst = op;
        const int64_t n_used = ids->ne[0];
        const int64_t n_ids  = n_used*ids->ne[1];
        if (order.w[0].type != order.w[1].type || !fits(n_used, ids->ne[1]) || ids->ne[1]*n_embd > (int64_t) x.size()*QK_K || order.w[0].ne[0] != n_embd || order.w[0].ne[1] != n_ff) {
            return false;
        }
        n_tokens = (int) ids->ne[1];
        n_pairs  = 0;
        for (int64_t i = 0; i < n_ids; ++i) {
            const int32_t e = ((const int32_t *) map->data)[((const int32_t *) ids->data)[i]];
            if (e >= 0) {
                pairs[n_pairs++] = { e, (int32_t) (i/n_used), ((const float *) weights->data)[i] };
            }
        }
        std::sort(pairs, pairs + n_pairs, [](const moe_pair & a, const moe_pair & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
        order.n        = 0;
        order.n_cached = 0;
        for (int i = 0; i < n_pairs; ++i) {
            if (i == 0 || pairs[i].e != pairs[i - 1].e) {
                if (order.n == moe_order::max_experts) {
                    return false;
                }
                order.expert[order.n++] = pairs[i].e;
            }
        }
        if (before_job) {
            reader.cached_first(order);
        }
        for (int k = 0; k < order.n; ++k) {
            const moe_pair * p = std::lower_bound(pairs, pairs + n_pairs, order.expert[k], [](const moe_pair & a, int32_t e) { return a.e < e; });
            first[k]  = (int32_t) (p - pairs);
            n_rows[k] = 1;
            while (first[k] + n_rows[k] < n_pairs && p[n_rows[k]].e == p->e) {
                n_rows[k]++;
            }
        }
        if (n_pairs == 0) {
            memset(op->data, 0, ggml_nbytes(op));
            done.store(n_parts(), std::memory_order_relaxed);
        }
        t_open = time_ns();
        return true;
    }

    void open() {
        phase.store(OPEN, std::memory_order_seq_cst);
        if (n_pairs > 0) {
            reader.call_help();
        }
    }

    // no thread of the op is here any more
    void close() {
        phase.store(CLOSED, std::memory_order_seq_cst);
        while (users.load(std::memory_order_seq_cst) != 0) {
            relax();
        }
        next_x.store(0, std::memory_order_relaxed);
        done_x.store(0, std::memory_order_relaxed);
        done  .store(0, std::memory_order_relaxed);
        for (int d = 0; d < n_dom; ++d) {
            next_u[d].next.store(0, std::memory_order_relaxed);
        }
        for (int k = 0; k < order.n; ++k) {
            rows [k].n.store(0, std::memory_order_relaxed);
            ready[k].n.store(0, std::memory_order_relaxed);
        }
        for (auto & n : summed) {
            n.store(0, std::memory_order_relaxed);
        }
    }

    // units [u0, u1) of the L3 cache d before unit end
    bool take(int d, int end, int & u0, int & u1) {
        auto & next = next_u[d].next;
        int64_t u = next.load(std::memory_order_relaxed);
        do {
            if (u >= end) {
                return false;
            }
            const int part = std::min(std::max(1, (order.size() - (int) u)/(3*nth_dom)), 4);
            u0 = (int) u;
            u1 = std::min(u0 + part, (u0/moe_order::n_unit + 1)*moe_order::n_unit);
        } while (!next.compare_exchange_weak(u, u1, std::memory_order_relaxed));
        return true;
    }

    void compute(int d, int u0, int u1) {
        const moe_order::unit t = order.at(u0);
        const int       k  = t.k;
        const int       nr = n_rows[k];
        const int32_t   e  = order.expert[k];
        const moe_pair * p = pairs + first[k];
        const block_x * in[max_rows];
        float * res[max_rows];
        int64_t r0, r1;
        if (!t.down) {
            expert_reader::rows_of(order.w[0], n_dom, d, t.i, t.i + u1 - u0, r0, r1);
            for (int i = 0; i < nr; ++i) {
                in[i] = &x[p[i].t*(n_embd/QK_K)];
            }
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < nr; ++i) {
                    res[i] = (j == 0 ? gate : up).data() + (first[k] + i)*n_ff + r0;
                }
                dot(order.w[j], e, r0, r1, nr, in, res);
            }
            // the last part of an expert: its activation
            if (rows[k].n.fetch_add((int) (r1 - r0), std::memory_order_acq_rel) + r1 - r0 == n_ff) {
                for (int i = first[k]; i < first[k] + nr; ++i) {
                    float * g = &gate[i*n_ff];
                    ggml_vec_swiglu_f32((int) n_ff, g, g, &up[i*n_ff]);
                    convert(order.w[2].type, g, &mid[i*(n_ff/QK_K)], n_ff);
                }
                ready[k].n.store(1, std::memory_order_release);
            }
            return;
        }
        // help the other L3 caches with the rows that are missing: they come earlier in the order
        while (ready[k].n.load(std::memory_order_acquire) == 0) {
            bool any = false;
            for (int j = 1; j < n_dom && !any; ++j) {
                int v0, v1;
                if (take((d + j)%n_dom, order.end_gate_up(k), v0, v1)) {
                    compute((d + j)%n_dom, v0, v1);
                    any = true;
                }
            }
            if (!any) {
                relax();
            }
        }
        const ggml_tensor & w = order.w[2];
        expert_reader::rows_of(w, n_dom, d, t.i, t.i + u1 - u0, r0, r1);
        for (int i = 0; i < nr; ++i) {
            in[i]  = &mid[(first[k] + i)*(n_ff/QK_K)];
            res[i] = &out[(first[k] + i)*n_embd + r0];
        }
        dot(w, e, r0, r1, nr, in, res);
        // the last expert for a part of the rows: the sum, in the order of the pairs
        for (int i = t.i; i < t.i + u1 - u0; ++i) {
            if (summed[d*moe_order::n_unit + i].fetch_add(1, std::memory_order_acq_rel) + 1 == order.n) {
                expert_reader::rows_of(w, n_dom, d, i, i + 1, r0, r1);
                for (int it = 0; it < n_tokens; ++it) {
                    memset((float *) dst->data + it*n_embd + r0, 0, (r1 - r0)*sizeof(float));
                }
                for (int j = 0; j < n_pairs; ++j) {
                    float       * y = (float *) dst->data + pairs[j].t*n_embd;
                    const float * v = &out[j*n_embd];
                    const float   f = pairs[j].w;
                    for (int64_t r = r0; r < r1; ++r) {
                        y[r] += f*v[r];
                    }
                }
                if (done.load(std::memory_order_relaxed) == n_parts() - 1) {
                    t_done = time_ns();
                }
                if (done.fetch_add(1, std::memory_order_acq_rel) == n_parts() - 1 && !read_early) {
                    reader.start(); // the memory is idle now
                }
            }
        }
    }

    void run(int dom, bool chooser) {
        for (int t; (t = next_x.fetch_add(1, std::memory_order_relaxed)) < n_tokens; ) {
            convert(order.w[0].type, (const float *) dst->src[0]->data + t*n_embd, &x[t*(n_embd/QK_K)], n_embd);
            done_x.fetch_add(1, std::memory_order_release);
        }
        while (done_x.load(std::memory_order_acquire) < n_tokens) {
            relax();
        }
        for (int j = 0; j < n_dom; ++j) {
            const int d = (dom + j)%n_dom;
            for (int u0, u1; take(d, order.size(), u0, u1); ) {
                compute(d, u0, u1);
                if (chooser) {
                    reader.choose();
                }
            }
        }
    }

    // helpers can still compute the last units
    void wait() const {
        while (done.load(std::memory_order_acquire) < n_parts()) {
            relax();
        }
    }

    // reads the experts that no L3 cache has, ahead of the threads that compute them
    void read(int d, int k, int n) {
        for (int u = order.first_read(); u < order.size(); ++u) {
            u = std::max(u, (int) std::min<int64_t>(next_u[d].next.load(std::memory_order_relaxed), order.size()));
            if (u >= order.size()) {
                return;
            }
            if (u%n != k) {
                continue;
            }
            const moe_order::unit t = order.at(u);
            for (int i = t.down ? 2 : 0; i < (t.down ? 3 : 2); ++i) {
                const ggml_tensor & w = order.w[i];
                int64_t r0, r1;
                expert_reader::rows_of(w, n_dom, d, t.i, t.i + 1, r0, r1);
                const char * p = (const char *) w.data + order.expert[t.k]*w.nb[2];
                for (size_t j = r0*w.nb[1]; j < r1*w.nb[1]; j += 64) {
                    (void) *(const volatile char *) (p + j);
                }
            }
        }
    }

    // a helper: thread k of the L3 cache d
    void help(int d, int k) {
        users.fetch_add(1, std::memory_order_seq_cst);
        if (phase.load(std::memory_order_seq_cst) == OPEN) {
            const int n = reader.n_per_domain;
            if (k < n) {
                read(d, k, n);
            }
            if (k >= n || !read_early) {
                run(d, d == 0 && k == 0);
            }
        }
        users.fetch_sub(1, std::memory_order_release);
    }
};
#endif

struct ggml_cpu_moe_state {
    using pair = moe_pair;

    int64_t n_embd     = 0;
    int64_t n_ff       = 0;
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
    moe_counter next_e[cpu_domains::max_domains]; // per L3 cache: the next row of the gate and up projections of all experts
    moe_counter next_d[cpu_domains::max_domains]; // and of the down projections
    alignas(64) std::atomic<int64_t> done_e{0}; // experts that have the input of their down projection
    alignas(64) std::atomic<int>     n_exit{0};

    std::vector<std::atomic<int64_t>> done_rows; // [max_pairs] rows done of each expert
    std::vector<char>  x;                        // the input rows in the type of the dot product
    std::vector<float> gate, up;                 // [n_ff] per pair of expert and token
    std::vector<char>  mid;                      // the inputs of the down projection in the type of the dot product

    ggml_cpu_moe_side_t side = nullptr;          // called by the first thread before it takes work
    void * side_data = nullptr;

    moe_log log;
    cpu_domains dom;
    std::unique_ptr<expert_reader> reader;
#if defined(GGML_MOE_HOST_FAST)
    std::unique_ptr<moe_team> team; // the reader stops its threads before the team goes
#endif
    bool read_early = getenv("TIGWELD_L3_EARLY") != nullptr; // read next to the op

    // TIGWELD_HOST_FAST: see moe_team for 3 and 4, 1: other dot products, 2: and the experts that no L3 cache has are read while the threads compute the others
    int fast = 0;
    moe_counter next_u[cpu_domains::max_domains];                                          // per L3 cache: the next unit of the order
    std::atomic<int> ready[moe_order::max_experts] = {};                                   // the expert has the input of its down projection
    std::atomic<int> done_u[cpu_domains::max_domains*moe_order::n_unit] = {};              // the experts that are done, for each part of the rows of the result
    std::vector<float> out;                                                                // [n_embd] per pair, for few pairs

    ~ggml_cpu_moe_state() {
        reader.reset();
    }

    // each L3 cache gets its part of the rows
    bool by_domain(const ggml_tensor * gate) const {
        return gate->ne[0] % (16*dom.n_domains) == 0 && gate->ne[1] % (8*dom.n_domains) == 0;
    }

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

    void write_log(const ggml_tensor * dst, const pair * pairs, int n_pairs, int nth) {
        const char * p = strrchr(dst->name, '-');
        const ggml_tensor * x = dst->src[0];
        const int32_t head[8] = { 0x4d4f4531, p != nullptr ? atoi(p + 1) : -1, (int32_t) x->ne[1], n_pairs, nth, (int32_t) log.last.size(), (int32_t) log.last_experts.size(), log.x };
        fwrite(head, sizeof(head), 1, log.f);
        fwrite(&log.t_stop, sizeof(int64_t), 1, log.f);
        for (int i = 0; i < nth; ++i) {
            fwrite(log.threads[i].t, sizeof(int64_t), 5, log.f);
        }
        for (const auto & r : log.last) {
            fwrite(&r, sizeof(int64_t), 3, log.f);
        }
        fwrite(pairs, sizeof(pair), n_pairs, log.f);
        fwrite(log.last_experts.data(), sizeof(int32_t), log.last_experts.size(), log.f);
        log.last.clear();
        log.last_experts.clear();
        if (log.x) {
            fwrite(x->data, 1, ggml_nbytes(x), log.f);
        }
    }

    // the last thread that leaves resets the counters
    void leave(int nth, int n_exp, const ggml_tensor * dst, const pair * pairs, int n_pairs) {
        if (n_exit.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            if (log.f != nullptr && n_pairs <= 256) {
                write_log(dst, pairs, n_pairs, nth);
            }
            next_x = 0;
            done_x = 0;
            done_e = 0;
            list_taken = 0;
            list_done  = 0;
            if (reader) {
                reader->end_order();
            }
#if defined(GGML_MOE_HOST_FAST)
            if (team) {
                team->close();
            }
#endif
            for (int d = 0; d < cpu_domains::max_domains; ++d) {
                next_e[d].next.store(0, std::memory_order_relaxed);
                next_d[d].next.store(0, std::memory_order_relaxed);
                next_u[d].next.store(0, std::memory_order_relaxed);
            }
            for (int i = 0; i < n_exp; ++i) {
                done_rows[i].store(0, std::memory_order_relaxed);
            }
            for (int i = 0; i < std::min(n_exp, moe_order::max_experts); ++i) {
                ready[i].store(0, std::memory_order_relaxed);
            }
            for (auto & n : done_u) {
                n.store(0, std::memory_order_relaxed);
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
    st->n_embd     = n_embd;
    st->n_ff       = n_ff;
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
#if defined(GGML_MOE_HOST_FAST)
    const char * fast = getenv("TIGWELD_HOST_FAST");
    st->fast = fast ? atoi(fast) : 0;
    if (st->fast == 2) {
        st->out.resize(ggml_cpu_moe_few_pairs*n_embd);
    }
#endif
    return st;
}

bool ggml_cpu_moe_state_init_read(ggml_cpu_moe_state * state, int n_per_domain) {
    if (n_per_domain <= 0 || state->dom.cores.empty()) {
        return false;
    }
    void (*help)(void *, int, int) = nullptr;
    int n_help = 0;
#if defined(GGML_MOE_HOST_FAST)
    if (state->fast >= 3 && state->dom.n_domains > 1 && state->n_embd % QK_K == 0 && state->n_ff % QK_K == 0) {
        const char * env = getenv("TIGWELD_HOST_HELP");
        n_help = state->fast >= 4 ? (int) state->dom.cores.size() : env ? std::max(0, atoi(env)) : 0;
        help   = [](void * data, int d, int k) { ((ggml_cpu_moe_state *) data)->team->help(d, k); };
    }
#endif
    state->reader = std::make_unique<expert_reader>(state->dom, n_per_domain, state->log, n_help, help != nullptr && state->fast >= 4, help, state);
    state->reader->next = state->next_u;
#if defined(GGML_MOE_HOST_FAST)
    if (help != nullptr) {
        state->team = std::make_unique<moe_team>(*state->reader, (int) state->dom.cores.size(), state->read_early, state->n_embd, state->n_ff, state->max_tokens);
    }
#endif
    return true;
}

bool ggml_cpu_moe_state_read(ggml_cpu_moe_state * state, const ggml_cpu_moe_read_job * job) {
    if (!state->reader || !state->reader->submit(*job)) {
        return false;
    }
    bool start = state->read_early;
#if defined(GGML_MOE_HOST_FAST)
    start = start || (state->team && state->team->phase.load() == moe_team::OPEN && state->team->done.load() == state->team->n_parts());
#endif
    if (start) {
        state->reader->start();
    }
    return true;
}

bool ggml_cpu_moe_state_can_read(const ggml_cpu_moe_state * state) {
    return state->reader && state->reader->busy.load(std::memory_order_acquire) == 0;
}

void ggml_cpu_moe_state_stop_read(ggml_cpu_moe_state * state) {
    if (state->log.f != nullptr) {
        state->log.t_stop = time_ns();
    }
    if (state->reader) {
        state->reader->stop();
        if (state->log.f != nullptr) {
            state->reader->keep_last();
        }
    }
#if defined(GGML_MOE_HOST_FAST)
    // an op that started early but did not run
    if (state->team && state->team->phase.load(std::memory_order_relaxed) != moe_team::CLOSED) {
        state->team->close();
    }
#endif
}

int ggml_cpu_moe_state_n_tasks(const ggml_cpu_moe_state * state, const ggml_tensor * gate, const ggml_tensor * up, int64_t n_used, int64_t n_tokens) {
#if defined(GGML_MOE_HOST_FAST)
    if (state->team && state->fast >= 4 && state->by_domain(gate) && gate->type == up->type && moe_team::fits(n_used, n_tokens)) {
        return 1;
    }
#endif
    GGML_UNUSED(state);
    GGML_UNUSED(gate);
    GGML_UNUSED(up);
    GGML_UNUSED(n_used);
    GGML_UNUSED(n_tokens);
    return GGML_N_TASKS_MAX;
}

bool ggml_cpu_moe_state_start(ggml_cpu_moe_state * state, ggml_tensor * op) {
#if defined(GGML_MOE_HOST_FAST)
    if (state->team) {
        auto & team = *state->team;
        while (state->reader->busy.load(std::memory_order_acquire) != 0) {
            relax();
        }
        team.phase.store(moe_team::MAKING, std::memory_order_relaxed);
        if (team.prepare(op, true)) {
            team.open();
            return true;
        }
        team.phase.store(moe_team::CLOSED, std::memory_order_release);
    }
#endif
    GGML_UNUSED(state);
    GGML_UNUSED(op);
    return false;
}

void ggml_cpu_moe_state_wake(ggml_cpu_moe_state * state) {
    if (state->reader) {
        state->reader->ring();
    }
}

void ggml_cpu_moe_state_want(ggml_cpu_moe_state * state, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, const int32_t * experts, int n) {
    if (state->reader && state->fast == 2) {
        const ggml_tensor * w[3] = { gate, up, down };
        state->reader->want(w, experts, n);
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

#if defined(GGML_MOE_HOST_FAST)
// an op with few pairs: each expert goes on without waiting for the others
struct moe_few {
    using block_x = moe_x86::block_x;
    using pair    = ggml_cpu_moe_state::pair;
    static constexpr int max_rows = 64; // tokens

    ggml_cpu_moe_state & st;
    ggml_tensor * dst;
    const ggml_tensor * gate;
    const ggml_tensor * up;
    const ggml_tensor * down;
    const pair * pairs;
    int n_pairs;
    int n_dom;
    int nth_dom;
    const block_x * x;
    block_x * mid;

    moe_order order;
    int32_t first[moe_order::max_experts + 1];  // the first pair of each expert of the order
    int32_t n_rows[moe_order::max_experts];
    moe_x86::rows_fn fn_in, fn_out;

    // units [u0, u1) of the L3 cache d before unit end
    bool take(int d, int end, int & u0, int & u1) {
        auto & next = st.next_u[d].next;
        int64_t u = next.load(std::memory_order_relaxed);
        do {
            if (u >= end) {
                return false;
            }
            const int part = std::min(std::max(1, (order.size() - (int) u)/(3*nth_dom)), 4);
            u0 = (int) u;
            u1 = std::min(u0 + part, (u0/moe_order::n_unit + 1)*moe_order::n_unit);
        } while (!next.compare_exchange_weak(u, u1, std::memory_order_relaxed));
        return true;
    }

    void compute(int d, int u0, int u1) {
        const moe_order::unit t = order.at(u0);
        const int     k  = t.k;
        const int     nr = n_rows[k];
        const int64_t n_embd = gate->ne[0];
        const int64_t n_ff   = gate->ne[1];
        const block_x * in[max_rows];
        float * out[max_rows];
        int64_t r0, r1;
        if (!t.down) {
            expert_reader::rows_of(*gate, n_dom, d, t.i, t.i + u1 - u0, r0, r1);
            for (int i = 0; i < nr; ++i) {
                in[i] = x + pairs[first[k] + i].t*(n_embd/QK_K);
            }
            for (const ggml_tensor * w : { gate, up }) {
                for (int i = 0; i < nr; ++i) {
                    out[i] = (w == gate ? st.gate : st.up).data() + (first[k] + i)*n_ff + r0;
                }
                fn_in(n_embd, (const char *) w->data + order.expert[k]*w->nb[2] + r0*w->nb[1], r1 - r0, nr, in, out);
            }
            // the last part of an expert: its activation
            if (st.done_rows[k].fetch_add(r1 - r0, std::memory_order_acq_rel) + r1 - r0 == n_ff) {
                for (int p = first[k]; p < first[k] + nr; ++p) {
                    float * g = &st.gate[p*n_ff];
                    ggml_vec_swiglu_f32(n_ff, g, g, &st.up[p*n_ff]);
                    moe_x86::convert(g, mid + p*(n_ff/QK_K), n_ff);
                }
                st.ready[k].store(1, std::memory_order_release);
            }
            return;
        }
        // help the other L3 caches with the rows that are missing: they come earlier in the order
        while (st.ready[k].load(std::memory_order_acquire) == 0) {
            bool any = false;
            for (int j = 1; j < n_dom && !any; ++j) {
                int v0, v1;
                if (take((d + j)%n_dom, order.end_gate_up(k), v0, v1)) {
                    compute((d + j)%n_dom, v0, v1);
                    any = true;
                }
            }
            if (!any) {
                relax();
            }
        }
        expert_reader::rows_of(*down, n_dom, d, t.i, t.i + u1 - u0, r0, r1);
        for (int i = 0; i < nr; ++i) {
            in[i]  = mid + (first[k] + i)*(n_ff/QK_K);
            out[i] = &st.out[(first[k] + i)*n_embd + r0];
        }
        fn_out(n_ff, (const char *) down->data + order.expert[k]*down->nb[2] + r0*down->nb[1], r1 - r0, nr, in, out);
        // the last expert for a part of the rows: the sum, in the order of the pairs
        for (int i = t.i; i < t.i + u1 - u0; ++i) {
            if (st.done_u[d*moe_order::n_unit + i].fetch_add(1, std::memory_order_acq_rel) + 1 == order.n) {
                expert_reader::rows_of(*down, n_dom, d, i, i + 1, r0, r1);
                for (int64_t it = 0; it < dst->ne[1]; ++it) {
                    memset((float *) dst->data + it*n_embd + r0, 0, (r1 - r0)*sizeof(float));
                }
                for (int p = 0; p < n_pairs; ++p) {
                    float       * y = (float *) dst->data + pairs[p].t*n_embd;
                    const float * v = &st.out[p*n_embd];
                    const float   w = pairs[p].w;
                    for (int64_t r = r0; r < r1; ++r) {
                        y[r] += w*v[r];
                    }
                }
            }
        }
    }

    void run(int dom) {
        for (int j = 0; j < n_dom; ++j) {
            const int d = (dom + j)%n_dom;
            for (int u0, u1; take(d, order.size(), u0, u1); ) {
                compute(d, u0, u1);
            }
        }
    }
};
#endif

void ggml_cpu_moe_experts(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto & st = *(ggml_cpu_moe_state *) userdata;

    int64_t t_none[5];
    int64_t * tl = st.log.f != nullptr && ith < moe_log::max_threads ? st.log.threads[ith].t : t_none;
    const auto mark = [&](int i) {
        if (tl != t_none) {
            tl[i] = time_ns();
        }
    };
    mark(0);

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
    bool in_team = false;
#if defined(GGML_MOE_HOST_FAST)
    in_team = st.team && st.dom.n_domains > 1 && (nth == (int) st.dom.cores.size() || (nth == 1 && st.fast >= 4));
#endif
    if (st.reader && (nth == (int) st.dom.cores.size() || in_team) && st.by_domain(gate)) {
        n_dom = st.dom.n_domains;
        dom   = st.dom.cores[ith].l3;
        thread_place & tp = this_thread_place;
        if (tp.core != ith) {
            tp.save();
            tp.core = ith;
            cpu_domains::pin(st.dom.cores[ith], false);
        }
    }
    const int nth_dom = std::max(1, nth/n_dom);
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(weights) && ggml_is_contiguous(dst));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

#if defined(GGML_MOE_HOST_FAST)
    if (in_team && n_dom > 1) {
        auto & team = *st.team;
        int phase = team.phase.load(std::memory_order_acquire);
        if (phase == moe_team::CLOSED && team.phase.compare_exchange_strong(phase, moe_team::MAKING, std::memory_order_acq_rel)) {
            if (team.prepare(dst, false)) {
                team.open();
            } else {
                team.phase.store(moe_team::NO_FIT, std::memory_order_release);
            }
        }
        while ((phase = team.phase.load(std::memory_order_acquire)) == moe_team::MAKING) {
            relax();
        }
        if (phase == moe_team::OPEN) {
            GGML_ASSERT(team.dst == dst);
            if (tl != t_none) {
                tl[1] = team.t_open;
            }
            team.run(dom, false);
            mark(2);
            team.wait();
            if (tl != t_none) {
                tl[3] = team.t_done;
            }
            mark(4);
            st.leave(nth, 0, dst, team.pairs, team.n_pairs);
            return;
        }
    }
#endif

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
        st.leave(nth, 0, dst, pairs, 0);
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

    bool fast = false;
#if defined(GGML_MOE_HOST_FAST)
    const auto fn_in  = st.fast > 0 && gate->type == up->type ? moe_x86::get_rows(gate->type) : nullptr;
    const auto fn_out = fn_in ? moe_x86::get_rows(down->type) : nullptr;
    fast = fn_out != nullptr;
    const auto * xf   = (const moe_x86::block_x *) xq;
    auto       * midf = (moe_x86::block_x *) midq;
#endif

    for (int64_t t; (t = st.next_x.fetch_add(1, std::memory_order_relaxed)) < n_tokens; ) {
        const float * xt = (const float *) ((const char *) x->data + t*n_embd*sizeof(float));
#if defined(GGML_MOE_HOST_FAST)
        if (fast) {
            moe_x86::convert(xt, (moe_x86::block_x *) xq + t*(n_embd/QK_K), n_embd);
        }
#endif
        if (!fast) {
            to_x(xt, xq + t*size_x, n_embd);
        }
        st.done_x.fetch_add(1, std::memory_order_release);
    }
    st.wait(st.done_x, n_tokens);
    mark(1);

#if defined(GGML_MOE_HOST_FAST)
    if (fast && st.fast == 2 && n_dom > 1 && n_ids <= ggml_cpu_moe_few_pairs && n_exp <= moe_order::max_experts && n_tokens <= moe_few::max_rows) {
        moe_few f = { st, dst, gate, up, down, pairs, n_pairs, n_dom, nth_dom, xf, midf, {}, {}, {}, fn_in, fn_out };
        // the order that the readers have, else the order of the experts
        const moe_order & o = st.reader->order;
        bool same = st.reader->ordered && o.n == n_exp && o.w[0].data == gate->data;
        for (int k = 0; k < n_exp && same; ++k) {
            const pair * p = std::lower_bound(pairs, pairs + n_pairs, o.expert[k], [](const pair & a, int32_t e) { return a.e < e; });
            same = p != pairs + n_pairs && p->e == o.expert[k];
            f.first[k] = (int32_t) (p - pairs);
        }
        f.order.n        = n_exp;
        f.order.n_cached = same ? o.n_cached : 0;
        for (int k = 0; k < n_exp; ++k) {
            f.first[k]        = same ? f.first[k] : first[k];
            f.order.expert[k] = pairs[f.first[k]].e;
            f.n_rows[k]       = 1;
            while (f.first[k] + f.n_rows[k] < n_pairs && pairs[f.first[k] + f.n_rows[k]].e == f.order.expert[k]) {
                f.n_rows[k]++;
            }
        }
        mark(2);
        f.run(dom);
        mark(3);
        mark(4);
        st.leave(nth, n_exp, dst, pairs, n_pairs);
        return;
    }
#endif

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
#if defined(GGML_MOE_HOST_FAST)
            if (fast) {
                for (int p = first[ie]; p < first[ie + 1]; p += 16) {
                    const int nr = std::min(first[ie + 1] - p, 16);
                    const moe_x86::block_x * in[16];
                    float * out[2][16];
                    for (int i = 0; i < nr; ++i) {
                        in[i]     = xf + pairs[p + i].t*(n_embd/QK_K);
                        out[0][i] = &st.gate[(p + i)*n_ff + r0];
                        out[1][i] = &st.up  [(p + i)*n_ff + r0];
                    }
                    fn_in(n_embd, wg + r0*gate->nb[1], r1 - r0, nr, in, out[0]);
                    fn_in(n_embd, wu + r0*up->nb[1],   r1 - r0, nr, in, out[1]);
                }
            }
#endif
            for (int64_t r = r0; r < r1 && !fast; ++r) {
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
#if defined(GGML_MOE_HOST_FAST)
                    if (fast) {
                        moe_x86::convert(g, midf + p*(n_ff/QK_K), n_ff);
                        continue;
                    }
#endif
                    to_mid(g, midq + p*size_mid, n_ff);
                }
                st.done_e.fetch_add(1, std::memory_order_release);
            }
        }
    }
    mark(2);
    st.wait(st.done_e, n_exp);
    mark(3);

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
#if defined(GGML_MOE_HOST_FAST)
                if (fast) {
                    for (int64_t r = r0; r < r1; r += 32) {
                        const int64_t n = std::min<int64_t>(r1 - r, 32);
                        for (int p = first[ie]; p < first[ie + 1]; p += 16) {
                            const int nr = std::min(first[ie + 1] - p, 16);
                            const moe_x86::block_x * in[16];
                            float   v[16][32];
                            float * out[16];
                            for (int i = 0; i < nr; ++i) {
                                in[i]  = midf + (p + i)*(n_ff/QK_K);
                                out[i] = v[i];
                            }
                            fn_out(n_ff, wd + r*down->nb[1], n, nr, in, out);
                            for (int i = 0; i < nr; ++i) {
                                float * y = (float *) dst->data + pairs[p + i].t*n_embd + r;
                                for (int64_t j = 0; j < n; ++j) {
                                    y[j] += pairs[p + i].w*v[i][j];
                                }
                            }
                        }
                    }
                    continue;
                }
#endif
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
    mark(4);
    st.leave(nth, n_exp, dst, pairs, n_pairs);
}

ggml_cpu_moe_next * ggml_cpu_moe_next_new(int n_layer, int n_expert, int n_used, int n_tokens) {
    return new ggml_cpu_moe_next(n_layer, n_expert, n_used, n_tokens);
}

void ggml_cpu_moe_next_free(ggml_cpu_moe_next * next) {
    delete next;
}

int ggml_cpu_moe_next_predict(ggml_cpu_moe_next * next, int il, const float * logits, const float * offset, int n_rows, const uint8_t * skip, int32_t * best, int n_best) {
    return next->predict(il, logits, offset, n_rows, skip, best, n_best);
}

void ggml_cpu_moe_next_learn(ggml_cpu_moe_next * next, int il, const float * logits, int n_rows) {
    next->learn(il, logits, n_rows);
}

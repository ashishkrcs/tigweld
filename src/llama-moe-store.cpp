#include "llama-moe-store.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_DONTNEED_LOCKED
#define MADV_DONTNEED_LOCKED 24
#endif
#endif

static int64_t env_int(const char * name, int64_t def) {
    const char * env = getenv(name);
    return env != nullptr && *env != '\0' ? atoll(env) : def;
}

struct llama_moe_store::impl {
    static constexpr size_t page     = 4096; // of the reads without page cache
    static constexpr double infinity = std::numeric_limits<double>::infinity();

    enum expert_state : uint8_t {
        ON_DISK,
        WANTED,  // in a queue
        LOADING, // not all of its data is there
        IN_RAM,
        LEAVING, // its memory goes back to the system
    };

    struct expert {
        expert_state state    = ON_DISK;
        bool         urgent   = false;     // an op waits for it
        bool         device   = false;     // the device has it too
        bool         in_order = false;     // it has an entry in order
        bool         in_twice = false;     // the same for twice
        int8_t       n_parts  = 0;         // LOADING: matrices that are not there
        int32_t      n_users  = 0;         // ops and copies that need the data now
        double       key      = -infinity; // log2 of the uses, each counts half after the half-life, plus the time of the last use in half-lives
    };

    // the matrices of all experts of a layer in the model file
    struct matrix {
        ggml_type type;
        int64_t   n_rows;
        int64_t   n;      // weights per row
        size_t    offs;   // of expert 0
        size_t    size;   // of an expert, whole pages
        int       fd;

        size_t skew() const { return offs % page; } // the same for all experts
        size_t size_read() const { return GGML_PAD(skew() + size, page); }
    };

    struct layer {
        impl *  store = nullptr;
        int32_t il    = -1;
        matrix  up;
        matrix  down;
        ggml_cpu_moe_relu * op = nullptr;

        // each expert has its own addresses, but memory only while it is here: the pages with the up matrix, then the down matrix by columns
        size_t    size_expert = 0;
        double    log_size    = 0.0; // log2
        uint8_t * mem         = nullptr;
        std::vector<expert> experts;
        double    time        = 0.0; // in half-lives
        bool      counted     = false; // count() is in use

        uint8_t * up_of  (int32_t e) const { return mem + e*size_expert + up.skew(); }
        uint8_t * down_of(int32_t e) const { return mem + e*size_expert + up.size_read(); }

        // log2 of the uses per byte, plus a time that is the same for all layers. It only grows
        double value(int32_t e) const { return experts[e].key - log_size; }
    };

    enum part_kind {
        PART_UP,         // from the file to the memory of the expert
        PART_DOWN,
        PART_COPY_UP,    // from the memory of the expert to a stage
        PART_COPY_DOWN,
        PART_READ_UP,    // from the file to a stage
        PART_READ_DOWN,
        PART_LEAVE,
    };

    struct request { int32_t l; int32_t e; };
    struct part    { int32_t l; int32_t e; part_kind kind; uint8_t * stage; std::atomic<int32_t> * left; };
    struct entry {
        double  value;
        int32_t l;
        int32_t e;
        bool operator<(const entry & o) const { return value > o.value; } // the least value is on top
    };

    std::vector<layer>   layers;
    std::vector<int32_t> layer_of; // [n_layer] index in layers, or -1
    std::map<std::string, std::pair<int, size_t>> files; // descriptor and size
    ggml_cpu_moe_relu_work * work = nullptr;

    size_t      budget     = 0;
    size_t      budget_max = 0;
    size_t      keep       = 0;
    size_t      used       = 0;
    int32_t     n_twice    = 0; // experts that are here and on the device
    int32_t     max_twice  = 256;
    bool        locked     = false;
    double      half_life  = 1024.0;
    std::string path_heat;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<request> urgent;       // experts that an op waits for, in the order in which it takes them
    std::deque<request> later;        // experts for free memory
    std::deque<part>    copies;       // experts for the device, kind is not set
    std::deque<part>    parts;        // work that can start
    std::deque<part>    leaving;
    std::priority_queue<entry> order; // the experts in memory, with the value that they had when they came or when it was looked at last
    std::vector<request> twice;       // the experts that are on the device too, and some that are not any more
    std::vector<int32_t> n_uses;      // of count()
    bool quit = false;
    std::vector<std::thread> threads;

    struct {
        int64_t n_op     = 0;
        int64_t n_use    = 0; // experts of the ops
        int64_t n_read   = 0; // of them, not in memory
        int64_t n_later  = 0; // experts that came without an op
        int64_t n_copy   = 0; // for the device
        int64_t n_direct = 0; // of them, from the file
        int64_t n_leave  = 0;
        int64_t bytes    = 0;
        int64_t t_wait   = 0; // from the start of an op to its last expert
        int64_t t_start  = 0; // of the op that waits
        int32_t n_wait   = 0; // experts that it waits for
        size_t  budget   = SIZE_MAX; // the least
    } stats;

    ~impl() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            quit = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        if (stats.n_op > 0) {
            LLAMA_LOG_INFO("llama_moe_store: %" PRId64 " ops, %.2f experts per op, %.3f of them not in memory, %.2f ms per op until they were, %.1f GiB read, %" PRId64 " experts left\n",
                stats.n_op, (double) stats.n_use/stats.n_op, (double) stats.n_read/stats.n_op, stats.t_wait*1e-3/stats.n_op, stats.bytes/1024.0/1024.0/1024.0, stats.n_leave);
            LLAMA_LOG_INFO("llama_moe_store: %" PRId64 " experts read before an op needed them, %" PRId64 " copied for the device, %" PRId64 " of them from the file, %.1f to %.1f GiB of memory\n",
                stats.n_later, stats.n_copy, stats.n_direct, std::min(budget, stats.budget)/1024.0/1024.0/1024.0, budget_max/1024.0/1024.0/1024.0);
            save_heat();
        }
        for (auto & l : layers) {
            ggml_cpu_moe_relu_free(l.op);
#if defined(__linux__)
            if (l.mem != nullptr) {
                munmap(l.mem, l.experts.size()*l.size_expert);
            }
#endif
        }
        ggml_cpu_moe_relu_work_free(work);
#if defined(__linux__)
        for (auto & f : files) {
            close(f.second.first);
        }
#endif
    }

#if defined(__linux__)
    bool init(const llama_model & model, size_t size) {
        const auto mappings = model.get_mappings();

        // where the data of a tensor is in its file
        const auto find = [&](const ggml_tensor * t, matrix & m) {
            for (const auto & map : mappings) {
                const uint8_t * p = (const uint8_t *) t->data;
                const uint8_t * a = (const uint8_t *) map.addr;
                if (p < a || p + ggml_nbytes(t) > a + map.size) {
                    continue;
                }
                auto it = files.find(map.path);
                if (it == files.end()) {
                    const int fd = open(map.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("%s: no direct I/O for %s\n", __func__, map.path.c_str());
                        return false;
                    }
                    it = files.emplace(map.path, std::make_pair(fd, map.size)).first;
                }
                m = { t->type, t->ne[1], t->ne[0], (size_t) (p - a), t->nb[2], it->second.first };
                return m.size % page == 0 && ggml_is_contiguous(t);
            }
            return false;
        };

        layer_of.assign(model.layers.size(), -1);
        size_t total = 0;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & ml = model.layers[il];
            const ggml_tensor * up   = ml.ffn_up_exps;
            const ggml_tensor * down = ml.ffn_down_exps;
            if (up == nullptr || down == nullptr) {
                continue;
            }
            layer l;
            if (ml.ffn_gate_exps != nullptr || ml.ffn_gate_up_exps != nullptr || !ggml_cpu_moe_relu_supported(up->type, down->type, up->ne[0], up->ne[1]) || !find(up, l.up) || !find(down, l.down)) {
                LLAMA_LOG_WARN("%s: layer %zu is not in the store (%s, %s)\n", __func__, il, ggml_type_name(up->type), ggml_type_name(down->type));
                continue;
            }
            l.store       = this;
            l.il          = (int32_t) il;
            l.size_expert = l.up.size_read() + GGML_PAD(l.down.size, page);
            l.log_size    = std::log2((double) l.size_expert);
            l.experts.resize(up->ne[2]);
            void * p = mmap(nullptr, l.experts.size()*l.size_expert, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED) {
                LLAMA_LOG_WARN("%s: no addresses for layer %zu\n", __func__, il);
                return false;
            }
            // experts are about as large as a huge page and start anywhere in it: a huge page also takes the memory of experts that are not loaded
            madvise(p, l.experts.size()*l.size_expert, MADV_NOHUGEPAGE);
            l.mem  = (uint8_t *) p;
            total += l.experts.size()*l.size_expert;
            layer_of[il] = (int32_t) layers.size();
            layers.push_back(std::move(l));
        }
        if (layers.empty()) {
            return false;
        }
        budget_max = std::min(size, total);
        budget     = budget_max;
        keep       = (size_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_KEEP_MIB", 0))*1024*1024;
        max_twice  = (int32_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_TWICE", 256));

        if (env_int("TIGWELD_MOE_STORE_LOCK", 0) != 0) {
            locked = true;
            for (const auto & l : layers) {
                locked = locked && mlock2(l.mem, l.experts.size()*l.size_expert, MLOCK_ONFAULT) == 0;
            }
            if (!locked) {
                LLAMA_LOG_WARN("%s: the memory cannot be locked: %s\n", __func__, strerror(errno));
                for (const auto & l : layers) {
                    munlock(l.mem, l.experts.size()*l.size_expert);
                }
            }
        }

        // the op of a layer keeps the address of the layer
        work = ggml_cpu_moe_relu_work_new();
        for (auto & l : layers) {
            ggml_cpu_moe_relu_params params = {};
            params.type_up   = l.up.type;
            params.type_down = l.down.type;
            params.n_embd    = l.up.n;
            params.n_ff      = l.up.n_rows;
            params.n_expert  = (int32_t) l.experts.size();
            params.limit     = model.hparams.relu_clamp;
            params.use       = [](void * data, const int32_t * experts, const int32_t * n_rows, int n, int n_tokens) { auto * l = (layer *) data; l->store->use(*l, experts, n_rows, n, n_tokens); };
            params.done      = [](void * data, int32_t e) { auto * l = (layer *) data; l->store->done(*l, e); };
            params.data      = &l;
            l.op = ggml_cpu_moe_relu_new(&params, work);
            GGML_ASSERT(l.op != nullptr);
        }

        half_life = std::max<double>(1.0, env_int("TIGWELD_MOE_STORE_HALF_LIFE", 1024));
        if (const char * env = getenv("TIGWELD_MOE_STORE_HEAT")) {
            path_heat = env;
        }
        const bool warm = load_heat();
        LLAMA_LOG_INFO("%s: %.1f GiB of host memory for %.1f GiB of experts in %zu layers%s\n", __func__,
            budget/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0, layers.size(), warm ? ", filled with the most used ones" : "");

        const int64_t n_threads = std::clamp<int64_t>(env_int("TIGWELD_MOE_STORE_THREADS", 4), 1, 16);
        for (int64_t i = 0; i < n_threads; ++i) {
            threads.emplace_back([this, i] { run(i == 0 && keep > 0); });
        }
        return true;
    }

    static void read(const matrix & m, int32_t e, uint8_t * dst) {
        const size_t offs   = m.offs + e*m.size - m.skew();
        const size_t size   = m.size_read();
        const size_t n_need = m.skew() + m.size;
        for (size_t done = 0; done < n_need; ) {
            const ssize_t n = pread(m.fd, dst + done, size - done, (off_t) (offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0 || (n % page != 0 && done + n < n_need)) {
                GGML_ABORT("the experts cannot be read from the model file: %s", n < 0 ? strerror(errno) : "it is too short");
            }
            done += n;
        }
    }

    // looks: this thread looks at the free memory of the system from time to time
    void run(bool looks) {
        size_t size = 0;
        for (const layer & l : layers) {
            size = std::max(size, l.down.size_read());
        }
        std::unique_ptr<uint8_t, void (*)(void *)> rows((uint8_t *) aligned_alloc(page, size), free);
        GGML_ASSERT(rows);

        using clock = std::chrono::steady_clock;
        clock::time_point t_look = clock::now();

        std::unique_lock<std::mutex> lock(mtx);
        while (true) {
            if (looks) {
                if (clock::now() >= t_look) {
                    lock.unlock();
                    const size_t avail = llama_get_memory_available();
                    lock.lock();
                    t_look = clock::now() + std::chrono::milliseconds(250);
                    resize(avail);
                }
                if (!cv.wait_until(lock, t_look, [this] { return quit || find_part(); })) {
                    continue;
                }
            } else {
                cv.wait(lock, [this] { return quit || find_part(); });
            }
            if (quit) {
                return;
            }
            auto & queue = !parts.empty() && leaving.size() <= 4 ? parts : leaving;
            const part p = queue.front();
            queue.pop_front();
            const layer & l = layers[p.l];

            lock.unlock();
            switch (p.kind) {
                case PART_UP:
                    read(l.up, p.e, l.up_of(p.e) - l.up.skew());
                    break;
                case PART_DOWN:
                    read(l.down, p.e, rows.get());
                    ggml_cpu_moe_relu_to_columns(l.down.type, rows.get() + l.down.skew(), l.down_of(p.e), l.down.n_rows, l.down.n);
                    break;
                case PART_COPY_UP:
                    memcpy(p.stage + l.up.skew(), l.up_of(p.e), l.up.size);
                    break;
                case PART_COPY_DOWN:
                    ggml_cpu_moe_relu_to_rows(l.down.type, l.down_of(p.e), p.stage + l.up.size_read() + l.down.skew(), l.down.n_rows, l.down.n);
                    break;
                case PART_READ_UP:
                    read(l.up, p.e, p.stage);
                    break;
                case PART_READ_DOWN:
                    read(l.down, p.e, p.stage + l.up.size_read());
                    break;
                case PART_LEAVE:
                    madvise(l.mem + p.e*l.size_expert, l.size_expert, locked ? MADV_DONTNEED_LOCKED : MADV_DONTNEED);
                    break;
            }
            lock.lock();
            finish(p);
        }
    }
#else
    bool init(const llama_model &, size_t) {
        LLAMA_LOG_WARN("%s: only for Linux\n", __func__);
        return false;
    }
#endif

    void finish(const part & p) {
        layer  & l = layers[p.l];
        expert & x = l.experts[p.e];
        switch (p.kind) {
            case PART_LEAVE:
                x.state = ON_DISK;
                if (x.urgent) {
                    x.state = WANTED;
                    urgent.push_front({ p.l, p.e });
                    cv.notify_one();
                }
                return;
            case PART_READ_UP:
            case PART_READ_DOWN:
                stats.bytes += p.kind == PART_READ_UP ? l.up.size : l.down.size;
                [[fallthrough]];
            case PART_COPY_UP:
            case PART_COPY_DOWN:
                if (p.left->load(std::memory_order_relaxed) == 1) {
                    x.n_users--;
                }
                p.left->fetch_sub(1, std::memory_order_release); // the stage can have another expert after the last one
                return;
            case PART_UP:
            case PART_DOWN:
                break;
        }
        stats.bytes += p.kind == PART_UP ? l.up.size : l.down.size;
        if (--x.n_parts > 0) {
            return;
        }
        x.state = IN_RAM;
        ggml_cpu_moe_relu_set(l.op, p.e, l.up_of(p.e), l.down_of(p.e));
        if (!x.in_order) {
            x.in_order = true;
            order.push({ l.value(p.e), p.l, p.e });
        }
        if (x.device) {
            add_twice(p.l, p.e);
        }
        if (x.urgent) {
            x.urgent = false;
            if (--stats.n_wait == 0) {
                stats.t_wait += ggml_time_us() - stats.t_start;
                cv.notify_all(); // the reads that no op waits for go on
            }
        }
        if (!copies.empty()) {
            cv.notify_one();
        }
    }

    void add_twice(int32_t il, int32_t e) {
        expert & x = layers[il].experts[e];
        n_twice++;
        if (!x.in_twice) {
            x.in_twice = true;
            twice.push_back({ il, e });
        }
    }

    void leave(int32_t il, int32_t e) {
        layer  & l = layers[il];
        expert & x = l.experts[e];
        ggml_cpu_moe_relu_set(l.op, e, nullptr, nullptr);
        x.state  = LEAVING;
        n_twice -= x.device;
        used    -= l.size_expert;
        leaving.push_back({ il, e, PART_LEAVE, nullptr, nullptr });
        stats.n_leave++;
    }

    // the device has these experts too: the most used one stays there for the longest time, so its copy here is of no use
    bool leave_twice() {
        size_t best = SIZE_MAX;
        size_t n    = 0;
        for (const request r : twice) {
            expert & x = layers[r.l].experts[r.e];
            if (x.state != IN_RAM || !x.device) {
                x.in_twice = false;
                continue;
            }
            twice[n] = r;
            if (x.n_users == 0 && (best == SIZE_MAX || x.key > layers[twice[best].l].experts[twice[best].e].key)) {
                best = n;
            }
            n++;
        }
        twice.resize(n);
        if (best == SIZE_MAX) {
            return false;
        }
        leave(twice[best].l, twice[best].e);
        return true;
    }

    // the least used expert leaves if its value is less than limit
    bool leave_least(double limit) {
        std::vector<entry> busy;
        bool found = false;
        while (!found && !order.empty() && order.top().value < limit) {
            entry t = order.top();
            order.pop();
            layer  & l = layers[t.l];
            expert & x = l.experts[t.e];
            x.in_order = false;
            if (x.state != IN_RAM) {
                continue;
            }
            if (l.value(t.e) > t.value) {
                x.in_order = true;
                order.push({ l.value(t.e), t.l, t.e });
            } else if (x.n_users > 0) {
                busy.push_back(t);
            } else {
                leave(t.l, t.e);
                found = true;
            }
        }
        for (const entry & t : busy) {
            layers[t.l].experts[t.e].in_order = true;
            order.push(t);
        }
        return found;
    }

    // sends experts away until there is room for size more bytes, those with a value from limit on stay
    bool make_room(size_t size, double limit) {
        while (used + size > budget) {
            if (!(n_twice > max_twice && leave_twice()) && !leave_least(limit)) {
                return false;
            }
        }
        return true;
    }

    // the system has avail bytes of free memory
    void resize(size_t avail) {
        const size_t least = std::min<size_t>(budget_max, 1024ull*1024*1024);
        const size_t most  = std::clamp(used + avail > keep ? used + avail - keep : 0, least, budget_max);
        // not up in small steps
        if (most < budget || most == budget_max || most > budget + 256ull*1024*1024) {
            budget = most;
        }
        stats.budget = std::min(stats.budget, budget);
        make_room(0, infinity);
    }

    // starts the next read of a queue
    bool start_read(std::deque<request> & queue) {
        while (!queue.empty()) {
            const request r = queue.front();
            layer  & l = layers[r.l];
            expert & x = l.experts[r.e];
            if (x.state != WANTED || (&queue == &later && x.urgent)) {
                queue.pop_front(); // it is in the other queue or comes already
                continue;
            }
            if (!make_room(l.size_expert, x.urgent ? infinity : l.value(r.e))) {
                if (x.urgent) {
                    return false; // an op uses all of the memory, done() comes soon
                }
                x.state = ON_DISK;
                queue.pop_front();
                continue;
            }
            queue.pop_front();
            used     += l.size_expert;
            x.state   = LOADING;
            x.n_parts = 2;
            stats.n_later += !x.urgent;
            parts.push_back({ r.l, r.e, PART_UP,   nullptr, nullptr });
            parts.push_back({ r.l, r.e, PART_DOWN, nullptr, nullptr });
            return true;
        }
        return false;
    }

    // starts the next copy for the device whose expert is here or does not come
    bool start_copy() {
        for (auto it = copies.begin(); it != copies.end(); ++it) {
            const expert & x = layers[it->l].experts[it->e];
            if (x.state == WANTED || x.state == LOADING) {
                continue;
            }
            const bool here = x.state == IN_RAM;
            stats.n_copy++;
            stats.n_direct += !here;
            parts.push_back({ it->l, it->e, here ? PART_COPY_UP   : PART_READ_UP,   it->stage, it->left });
            parts.push_back({ it->l, it->e, here ? PART_COPY_DOWN : PART_READ_DOWN, it->stage, it->left });
            copies.erase(it);
            return true;
        }
        return false;
    }

    // true if there is work for a thread
    bool find_part() {
        if (!parts.empty()) {
            return true;
        }
        // the reads that an op waits for have the drive for themselves
        if (start_read(urgent) || start_copy() || (stats.n_wait == 0 && start_read(later))) {
            cv.notify_one();
            return true;
        }
        return !leaving.empty();
    }

    // n_tokens more tokens for a layer, returns what one use of them counts now: they are spread over the tokens, so the first ones count less
    double add_time(layer & l, int64_t n_tokens) const {
        const double dt = n_tokens/half_life;
        l.time += dt;
        return n_tokens > 0 ? (1.0 - std::exp2(-dt))/(dt*std::log(2.0)) : 0.0;
    }

    static void add_uses(const layer & l, expert & x, double uses) {
        x.key = std::log2(std::exp2(x.key - l.time) + uses) + l.time;
    }

    // an op starts: its experts stay in memory until done()
    void use(layer & l, const int32_t * experts, const int32_t * n_rows, int n, int n_tokens) {
        std::lock_guard<std::mutex> lock(mtx);
        if (!l.counted) {
            const double scale = add_time(l, n_tokens);
            for (int i = 0; i < n; ++i) {
                add_uses(l, l.experts[experts[i]], n_rows[i]*scale);
            }
        }
        stats.n_op++;
        stats.n_use += n;
        int32_t n_wait = 0;
        for (int i = 0; i < n; ++i) {
            expert & x = l.experts[experts[i]];
            x.n_users++;
            if (x.state == IN_RAM) {
                continue;
            }
            if (!x.urgent) {
                x.urgent = true;
                n_wait++;
            }
            if (x.state == ON_DISK || x.state == WANTED) {
                x.state = WANTED;
                urgent.push_back({ (int32_t) (&l - layers.data()), experts[i] });
            }
        }
        if (n_wait > 0) {
            if (stats.n_wait == 0) {
                stats.t_start = ggml_time_us();
            }
            stats.n_wait += n_wait;
            stats.n_read += n_wait;
            cv.notify_all();
        }
    }

    // an op does not need the expert any more
    void done(layer & l, int32_t e) {
        std::lock_guard<std::mutex> lock(mtx);
        if (--l.experts[e].n_users == 0 && !urgent.empty()) {
            cv.notify_one(); // a thread may wait for room
        }
    }

    void count(layer & l, const int32_t * ids, size_t n_ids, int64_t n_tokens) {
        std::lock_guard<std::mutex> lock(mtx);
        l.counted = true;
        n_uses.assign(l.experts.size(), 0);
        for (size_t i = 0; i < n_ids; ++i) {
            n_uses[ids[i]]++;
        }
        const double scale = add_time(l, n_tokens);
        for (size_t e = 0; e < n_uses.size(); ++e) {
            if (n_uses[e] > 0) {
                add_uses(l, l.experts[e], n_uses[e]*scale);
            }
        }
    }

    void on_device(layer & l, int32_t e, bool there) {
        const int32_t il = (int32_t) (&l - layers.data());
        std::lock_guard<std::mutex> lock(mtx);
        expert & x = l.experts[e];
        if (x.device == there) {
            return;
        }
        x.device = there;
        if (x.state == IN_RAM && there) {
            add_twice(il, e);
        } else if (x.state == IN_RAM) {
            n_twice--;
        } else if (x.state == ON_DISK && !there && std::isfinite(x.key)) {
            x.state = WANTED;
            later.push_back({ il, e });
            cv.notify_one();
        }
    }

    void copy(layer & l, int32_t e, uint8_t * stage, std::atomic<int32_t> & left) {
        GGML_ASSERT((uintptr_t) stage % page == 0);
        std::lock_guard<std::mutex> lock(mtx);
        left.store(2, std::memory_order_relaxed);
        l.experts[e].n_users++;
        copies.push_back({ (int32_t) (&l - layers.data()), e, PART_COPY_UP, stage, &left });
        cv.notify_one();
    }

    void fill() {
        std::lock_guard<std::mutex> lock(mtx);
        std::vector<entry> list;
        for (size_t i = 0; i < layers.size(); ++i) {
            for (size_t e = 0; e < layers[i].experts.size(); ++e) {
                const expert & x = layers[i].experts[e];
                if (x.state == ON_DISK && !x.device && std::isfinite(x.key)) {
                    list.push_back({ layers[i].value((int32_t) e), (int32_t) i, (int32_t) e });
                }
            }
        }
        std::stable_sort(list.begin(), list.end(), [](const entry & a, const entry & b) { return a.value > b.value; });
        size_t size = used;
        for (const entry & t : list) {
            size += layers[t.l].size_expert;
            if (size > budget) {
                break;
            }
            layers[t.l].experts[t.e].state = WANTED;
            later.push_back({ t.l, t.e });
        }
        cv.notify_all();
    }

    // the file: a magic number, the numbers of layers and experts, then for each layer its index and the uses of its experts
    static constexpr uint32_t heat_magic = 0x54414548;

    bool load_heat() {
        if (path_heat.empty()) {
            return false;
        }
        FILE * f = fopen(path_heat.c_str(), "rb");
        if (f == nullptr) {
            return false;
        }
        // the file can have more layers than the model or fewer: a draft layer is not always loaded
        uint32_t head[3] = {};
        bool ok = fread(head, sizeof(head), 1, f) == 1 && head[0] == heat_magic && head[2] == layers[0].experts.size();
        std::vector<float> uses(ok ? head[2] : 0);
        size_t n_found = 0;
        for (size_t i = 0; ok && i < head[1]; ++i) {
            int32_t il = -1;
            ok = fread(&il, sizeof(il), 1, f) == 1 && fread(uses.data(), sizeof(float), uses.size(), f) == uses.size();
            if (!ok || il < 0 || il >= (int32_t) layer_of.size() || layer_of[il] < 0) {
                continue;
            }
            for (size_t e = 0; e < uses.size(); ++e) {
                layers[layer_of[il]].experts[e].key = std::log2(std::max(uses[e], 1e-30f));
            }
            n_found++;
        }
        ok = ok && n_found > 0;
        fclose(f);
        if (!ok) {
            LLAMA_LOG_WARN("%s: %s does not fit the model, it is not used\n", __func__, path_heat.c_str());
            for (auto & l : layers) {
                for (auto & x : l.experts) {
                    x.key = -infinity;
                }
            }
        }
        return ok;
    }

    void save_heat() const {
        if (path_heat.empty()) {
            return;
        }
        const std::string tmp = path_heat + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, tmp.c_str());
            return;
        }
        const uint32_t head[3] = { heat_magic, (uint32_t) layers.size(), (uint32_t) layers[0].experts.size() };
        bool ok = fwrite(head, sizeof(head), 1, f) == 1;
        std::vector<float> uses(head[2]);
        for (const auto & l : layers) {
            for (size_t e = 0; e < uses.size(); ++e) {
                uses[e] = (float) std::exp2(l.experts[e].key - l.time);
            }
            ok = ok && fwrite(&l.il, sizeof(l.il), 1, f) == 1 && fwrite(uses.data(), sizeof(float), uses.size(), f) == uses.size();
        }
        ok = fclose(f) == 0 && ok;
        if (!ok || rename(tmp.c_str(), path_heat.c_str()) != 0) {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path_heat.c_str());
        }
    }

    layer & get(int32_t il) {
        GGML_ASSERT(il >= 0 && il < (int32_t) layer_of.size() && layer_of[il] >= 0);
        return layers[layer_of[il]];
    }
};

llama_moe_store::llama_moe_store(std::unique_ptr<impl> pimpl) : pimpl(std::move(pimpl)) {}
llama_moe_store::~llama_moe_store() = default;

bool llama_moe_store::enabled() {
    return env_int("TIGWELD_MOE_STORE_MIB", 0) > 0;
}

std::unique_ptr<llama_moe_store> llama_moe_store::create(const llama_model & model) {
    if (!enabled() || model.no_alloc()) {
        return nullptr;
    }
    auto pimpl = std::make_unique<impl>();
    if (!pimpl->init(model, (size_t) env_int("TIGWELD_MOE_STORE_MIB", 0)*1024*1024)) {
        LLAMA_LOG_WARN("%s: no store for the experts of this model\n", __func__);
        return nullptr;
    }
    return std::unique_ptr<llama_moe_store>(new llama_moe_store(std::move(pimpl)));
}

bool llama_moe_store::has(int32_t il) const {
    return il >= 0 && il < (int32_t) pimpl->layer_of.size() && pimpl->layer_of[il] >= 0;
}

void llama_moe_store::fill() {
    pimpl->fill();
}

ggml_tensor * llama_moe_store::build_sum(ggml_context * ctx, int32_t il, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor * map) const {
    const auto cont = [&](ggml_tensor * t) { return ggml_is_contiguous(t) ? t : ggml_cont(ctx, t); };
    ggml_tensor * args[] = { cont(cur), cont(ids), cont(weights), map };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cur->ne[0], ids->ne[1], 1, 1, args, map != nullptr ? 4 : 3,
        ggml_cpu_moe_relu_compute, GGML_N_TASKS_MAX, pimpl->get(il).op);
}

void llama_moe_store::set_side(void (*side)(void * data), void * data) {
    ggml_cpu_moe_relu_work_set_side(pimpl->work, side, data);
}

void llama_moe_store::count(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens) {
    pimpl->count(pimpl->get(il), ids, n_ids, n_tokens);
}

std::vector<float> llama_moe_store::rates(int32_t il) const {
    const auto & l = pimpl->get(il);
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    std::vector<float> res;
    for (const auto & x : l.experts) {
        res.push_back((float) (std::exp2(x.key - l.time)*std::log(2.0)/pimpl->half_life));
    }
    return res;
}

void llama_moe_store::on_device(int32_t il, int32_t e, bool there) {
    pimpl->on_device(pimpl->get(il), e, there);
}

size_t llama_moe_store::stage_size(int32_t il) const {
    const auto & l = pimpl->get(il);
    return l.up.size_read() + l.down.size_read();
}

void llama_moe_store::copy(int32_t il, int32_t e, void * stage, std::atomic<int32_t> & left) {
    pimpl->copy(pimpl->get(il), e, (uint8_t *) stage, left);
}

const void * llama_moe_store::stage_up(int32_t il, const void * stage) const {
    return (const uint8_t *) stage + pimpl->get(il).up.skew();
}

const void * llama_moe_store::stage_down(int32_t il, const void * stage) const {
    const auto & l = pimpl->get(il);
    return (const uint8_t *) stage + l.up.size_read() + l.down.skew();
}

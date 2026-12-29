#include "llama-moe-store.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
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
#include <numeric>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#endif

static int64_t env_int(const char * name, int64_t def) {
    const char * env = getenv(name);
    return env != nullptr && *env != '\0' ? atoll(env) : def;
}

struct llama_moe_store::impl {
    typedef llama_moe_store::expert_copy expert_copy;

    static constexpr size_t page     = 4096; // of the reads without page cache
    static constexpr double infinity = std::numeric_limits<double>::infinity();

    enum expert_state : uint8_t {
        ON_DISK,
        WANTED,  // in a queue
        LOADING, // not all of its data is there
        IN_RAM,
    };

    struct expert {
        expert_state state    = ON_DISK;
        bool         urgent   = false;     // an op waits for it
        bool         device   = false;     // the device has it too
        bool         in_order = false;     // it has an entry in order
        bool         in_twice = false;     // the same for twice
        int8_t       n_parts  = 0;         // LOADING: matrices that are not there
        int32_t      n_users  = 0;         // ops and copies that need the data now
        int32_t      place    = -1;        // LOADING and IN_RAM: its memory in the pool
        bool         early    = false;     // it came before an op needed it
        float        rate     = 0.0f;      // uses per token, for the large ubatches
        float        chance   = 0.0f;      // that a large ubatch uses it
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
        int32_t   n_parts = 1; // the work for an expert is split, the drive is only fast when it has several reads to do

        size_t skew() const { return offs % page; } // the same for all experts
        size_t size_read() const { return GGML_PAD(skew() + size, page); }

        // part i of the pages that have the data
        size_t page_of(int32_t i) const {
            const size_t step = GGML_PAD((size_read() + n_parts - 1)/n_parts, page);
            return std::min(i*step, size_read());
        }
        // the same for the rows
        int64_t row_of(int32_t i) const {
            const int64_t step = GGML_PAD((n_rows + n_parts - 1)/n_parts, 32);
            return std::min(i*step, n_rows);
        }
        size_t size_row() const { return size/n_rows; }
    };

    struct pool;

    struct layer {
        impl *  store = nullptr;
        int32_t il    = -1;
        matrix  up;
        matrix  down;
        ggml_cpu_moe_relu * op = nullptr;

        // the memory of an expert: the pages with the up matrix, then the down matrix by columns
        pool *    mem         = nullptr;
        size_t    size_expert = 0;
        double    log_size    = 0.0; // log2
        std::vector<expert> experts;
        double    time        = 0.0; // in half-lives
        bool      counted     = false; // count() is in use
        std::vector<float> fast;       // uses per token of the last tokens and of many more, see half_lives
        std::vector<float> slow;
        std::vector<float> own;        // only of the small ubatches, empty without the third half-life

        uint8_t * up_of  (int32_t e) const { return mem->places[experts[e].place] + up.skew(); }
        uint8_t * down_of(int32_t e) const { return mem->places[experts[e].place] + up.size_read(); }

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
        PART_BACK_DOWN,  // from a stage to the memory of the expert, the up matrix is there
        PART_MOVE,       // from another place of the pool, i
    };

    struct request { int32_t l; int32_t e; };
    struct part    { int32_t l; int32_t e; part_kind kind; int32_t i; expert_copy * copy; };
    struct entry {
        double  value;
        int32_t l;
        int32_t e;
        bool operator<(const entry & o) const { return value > o.value; } // the least value is on top
    };

    // the memory for the experts of the layers whose experts have the same size, each place can have any of them
    struct chunk {
        uint8_t * mem     = nullptr; // nullptr if the system has it back
        size_t    size    = 0;
        int32_t   first   = 0;       // place
        int32_t   n       = 0;
        bool      pinned  = false;
        bool      leaving = false;   // gets no more experts
        bool      moves   = false;   // it goes to another pool, not to the system
    };
    struct pool {
        size_t size_expert = 0;
        std::vector<int32_t>   layers;
        std::vector<chunk>     chunks;
        std::vector<uint8_t *> places;
        std::vector<int32_t>   chunk_of; // [places]
        std::vector<request>   owner;    // [places], l is -1 for a free one
        std::vector<int32_t>   free;     // places
        std::priority_queue<entry> order; // the experts in memory, with the value that they had when they came or when it was looked at last
        std::vector<request>   twice;     // the experts that are on the device too, and some that are not any more
        int32_t n_twice   = 0; // experts that are here and on the device
        int32_t max_twice = 0;
        int32_t n_places  = 0; // of the chunks that are here
        int32_t n_held    = 0; // experts between hold() and release()
        int32_t n_experts = 0; // of all its layers
    };

    std::vector<layer>   layers;
    std::deque<pool>     pools;
    std::vector<int32_t> layer_of; // [n_layer] index in layers, or -1
    std::map<std::string, std::pair<int, size_t>> files; // descriptor and size
    ggml_cpu_moe_relu_work * work = nullptr;

    size_t      budget     = 0; // memory of the chunks
    size_t      budget_max = 0;
    size_t      size_chunk = 0;
    size_t      keep       = 0;
    size_t      more       = 0;     // that another owner needs on top of kept(), see give_back()
    size_t      reserve    = 0;     // of this owner: it takes no memory if less is free after that
    bool        at_end     = false; // resize() found no chunk that can leave
    bool        look_now   = false; // at the free memory of the system
    std::chrono::steady_clock::time_point t_grow; // the store does not take memory before
    int32_t     max_twice  = 256;
    bool        down_first = false;

    // TIGWELD_MOE_STORE_MOVE=1: all chunks have the same size, so they can go to the pool that needs them most, one at a time
    bool        use_move   = false;
    struct {
        pool *  from  = nullptr;
        pool *  to    = nullptr;
        int32_t chunk = -1; // of from
        int32_t n_now = 0;  // experts on the way to another place
        int64_t n     = 0;  // chunks that have moved
        int64_t n_exp = 0;  // experts that had to
    } move;
    bool        lock_mem   = false;
    bool      (*pin)  (void * mem, size_t size) = nullptr;
    void      (*unpin)(void * mem)              = nullptr;
    double      half_life  = 1024.0;
    // TIGWELD_MOE_STORE_HALF_LIVES=<n>,<n>[,<n>]: in tokens, an expert is worth the sum of its rates. For small ubatches
    float       half_lives[3] = { 0.0f, 0.0f, 0.0f };
    std::string path_heat;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<request> urgent;       // experts that an op waits for, in the order in which it takes them
    std::deque<request> later;        // experts for free memory
    std::deque<request> ahead;        // experts of the next layers of a large ubatch, their state does not show it

    // a large ubatch: all layers get their turn
    int32_t n_round      = 0; // its tokens, 0 if the last ubatch was a small one
    int32_t l_round      = 0; // the layer whose turn it is
    int32_t n_ahead      = 0; // layers
    int32_t min_round    = 512;
    float   least_chance = 0.2f;
    bool    use_last     = false; // TIGWELD_MOE_STORE_LAST
    int32_t n_after      = -1;    // the tokens of the prompt after this ubatch, -1: not known
    bool    last_round   = false; // no other large ubatch follows soon
    int32_t n_refill     = 0;     // TIGWELD_MOE_STORE_REFILL
    bool    after_large  = false; // the last ubatch was not a small one
    std::deque<part>    copies;       // experts for the device, kind is not set
    struct held { uint64_t batch; int32_t l; int32_t e; };
    std::deque<held>    holds;        // experts that the device reads until the batch of uploads is done
    struct arrival { uint64_t batch; int32_t l; int32_t e; expert_copy * copy; };
    std::deque<arrival> arrivals;     // experts that the device writes until the batch is done
    int32_t n_back = 0;               // parts of the experts that come from the device
    bool    polls  = false;           // a thread looks if they are there
    bool (*batch_done)(void * data, uint64_t batch) = nullptr;
    void * batch_data = nullptr;
    std::deque<part>    parts;        // work that can start
    std::vector<int32_t> n_uses;      // of count()
    bool quit = false;
    std::vector<std::thread> threads;

    // to pin memory and to give it back are calls that wait for the device, and in a graph the device can wait for the host: only between two graphs
    std::condition_variable cv_graph;
    int32_t n_graphs  = 0;
    bool    want_idle = false; // no graph starts
    bool    idle      = true;  // the device has done all graphs
    std::chrono::steady_clock::time_point t_graph; // the end of the last one

    // of the ops with up to 8 tokens and of the others
    struct op_stats {
        int64_t n_op     = 0;
        int64_t n_use    = 0; // experts of the ops
        int64_t n_read   = 0; // of them, not in memory
        int64_t n_waited = 0; // ops that waited for one or more
        int64_t t_wait   = 0; // from the start of an op to its last expert
    } op_stats[2];

    // times of all ops, only with TIGWELD_MOE_STORE_LOG
    struct op_time {
        int32_t il;
        int32_t n_tokens;
        int32_t n;
        int32_t n_wait;
        int64_t t_start;
        int32_t t_ready; // from the start to the last expert that came from the file
        int32_t t_end;   // to the end of the last expert
        int32_t n_rows;
    };
    std::string          path_log;
    std::vector<op_time> op_times;

    FILE * f_trace = nullptr;

    void trace(int32_t a, int32_t b, const int32_t * data, size_t n) {
        const int32_t head[3] = { a, b, (int32_t) n };
        fwrite(head, sizeof(head), 1, f_trace);
        fwrite(data, sizeof(int32_t), n, f_trace);
    }

    // TIGWELD_MOE_STORE_CHECK=1: at the end, the experts that came back from the device are compared with the file
    bool                 check = false;
    std::vector<request> came_back;

    struct {
        int64_t n_later  = 0; // experts that came without an op
        int64_t n_copy   = 0; // for the device
        int64_t n_direct = 0; // of them, from the file
        int64_t n_held   = 0; // of them, from the memory of the store
        int64_t n_back   = 0; // from the device
        int64_t n_leave  = 0;
        int64_t n_early  = 0; // experts that came for a layer whose turn was next
        int64_t n_early_used = 0;
        int64_t bytes    = 0;
        int64_t t_start  = 0; // of the op that waits
        int32_t n_wait   = 0; // experts that it waits for
        int32_t i_wait   = 0; // its op_stats
        size_t  budget   = SIZE_MAX; // the least
    } stats;

    ~impl() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            quit = true;
        }
        cv.notify_all();
        cv_graph.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        if (check) {
            check_back();
        }
        if (op_stats[0].n_op + op_stats[1].n_op > 0) {
            for (int i = 0; i < 2; ++i) {
                const auto & s = op_stats[i];
                if (s.n_op > 0) {
                    LLAMA_LOG_INFO("llama_moe_store: %s 8 tokens: %" PRId64 " ops, %.2f experts per op, %.3f of them not in memory, %.1f%% of the ops waited, %.3f ms per op\n",
                        i == 0 ? "up to" : "above", s.n_op, (double) s.n_use/s.n_op, (double) s.n_read/s.n_op, 100.0*s.n_waited/s.n_op, s.t_wait*1e-3/s.n_op);
                }
            }
            LLAMA_LOG_INFO("llama_moe_store: %.1f GiB read, %" PRId64 " experts left, %" PRId64 " read before an op needed them, %" PRId64 " for the device, %" PRId64 " of them from the file and %" PRId64 " without a copy, %" PRId64 " back from the device, %.1f to %.1f GiB of memory\n",
                stats.bytes/1024.0/1024.0/1024.0, stats.n_leave, stats.n_later, stats.n_copy, stats.n_direct, stats.n_held, stats.n_back, std::min(budget, stats.budget)/1024.0/1024.0/1024.0, budget_max/1024.0/1024.0/1024.0);
            if (move.n > 0) {
                LLAMA_LOG_INFO("llama_moe_store: %" PRId64 " chunks went to another pool, %" PRId64 " experts to another place\n", move.n, move.n_exp);
            }
            if (stats.n_early > 0) {
                LLAMA_LOG_INFO("llama_moe_store: %" PRId64 " experts read ahead for large ubatches, %" PRId64 " of them used\n", stats.n_early, stats.n_early_used);
            }
            save_heat();
            save_log();
        }
        for (auto & l : layers) {
            ggml_cpu_moe_relu_free(l.op);
        }
        for (auto & p : pools) {
            for (auto & c : p.chunks) {
                free_chunk(c);
            }
        }
        ggml_cpu_moe_relu_work_free(work);
        if (f_trace != nullptr) {
            fclose(f_trace);
        }
#if defined(__linux__)
        for (auto & f : files) {
            close(f.second.first);
        }
#endif
    }

#if defined(__linux__)
    bool init(const llama_model & model, size_t size) {
        const auto mappings = model.get_mappings();
        const int64_t size_part = std::max<int64_t>(64, env_int("TIGWELD_MOE_STORE_PART_KIB", 320))*1024;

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
                m.n_parts = (int32_t) std::clamp<int64_t>((m.size + size_part/2)/size_part, 1, 16);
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
            total += l.experts.size()*l.size_expert;
            layer_of[il] = (int32_t) layers.size();
            layers.push_back(std::move(l));
        }
        if (layers.empty()) {
            return false;
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            auto it = std::find_if(pools.begin(), pools.end(), [&](const pool & p) { return p.size_expert == layers[i].size_expert; });
            if (it == pools.end()) {
                pools.emplace_back();
                it = pools.end() - 1;
                it->size_expert = layers[i].size_expert;
            }
            it->layers.push_back((int32_t) i);
            layers[i].mem = &*it;
        }
        budget_max = std::min(size, total);
        size_chunk = (size_t) std::max<int64_t>(16, env_int("TIGWELD_MOE_STORE_CHUNK_MIB", 256))*1024*1024;
        keep       = (size_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_KEEP_MIB", 0))*1024*1024;
        max_twice  = (int32_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_TWICE", 256));
        down_first = env_int("TIGWELD_MOE_STORE_DOWN_FIRST", 0) != 0;
        use_move   = env_int("TIGWELD_MOE_STORE_MOVE", 0) != 0;
        for (pool & p : pools) {
            p.n_experts = (int32_t) (p.layers.size()*layers[0].experts.size());
        }
        if (const char * env = getenv("TIGWELD_MOE_STORE_LOG")) {
            path_log = env;
        }
        if (const char * env = getenv("TIGWELD_MOE_STORE_TRACE")) {
            f_trace = fopen(env, "wb");
        }

        lock_mem = env_int("TIGWELD_MOE_STORE_LOCK", 0) != 0;
        check    = env_int("TIGWELD_MOE_STORE_CHECK", 0) != 0;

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
        n_ahead   = (int32_t) std::clamp<int64_t>(env_int("TIGWELD_MOE_STORE_AHEAD", 0), 0, (int64_t) layers.size() - 1);
        min_round = (int32_t) std::max<int64_t>(9, env_int("TIGWELD_MOE_STORE_AHEAD_MIN", 512));
        if (const char * env = getenv("TIGWELD_MOE_STORE_AHEAD_CHANCE")) {
            least_chance = (float) atof(env);
        }
        if (const char * env = getenv("TIGWELD_MOE_STORE_HEAT")) {
            path_heat = env;
        }
        const bool warm = load_heat();
        if (const char * env = getenv("TIGWELD_MOE_STORE_HALF_LIVES")) {
            if (sscanf(env, "%f,%f,%f", &half_lives[0], &half_lives[1], &half_lives[2]) < 2 || half_lives[0] < 1.0f || half_lives[1] < 1.0f) {
                half_lives[0] = 0.0f;
            }
        }
        use_move = use_move && half_lives[0] > 0.0f;
        use_last = env_int("TIGWELD_MOE_STORE_LAST", 0) != 0;
        n_refill = (int32_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_REFILL", 0));
        for (auto & l : layers) {
            for (const expert & x : l.experts) {
                l.fast.push_back(rate_of(l, x));
            }
            l.slow = l.fast;
            if (half_lives[2] >= 1.0f) {
                l.own = l.fast;
            }
        }
        LLAMA_LOG_INFO("%s: %.1f GiB of host memory for %.1f GiB of experts in %zu layers%s\n", __func__,
            budget_max/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0, layers.size(), warm ? ", filled with the most used ones" : "");

        // the first thread can wait for the end of a graph when the store gets smaller, so another one has to read for it
        const int64_t n_threads = std::clamp<int64_t>(env_int("TIGWELD_MOE_STORE_THREADS", 8), keep > 0 ? 2 : 1, 32);
        for (int64_t i = 0; i < n_threads; ++i) {
            threads.emplace_back([this, i] { run(i == 0 && (keep > 0 || use_move)); });
        }
        return true;
    }

    // reads the bytes from first to last - 1 of the pages of an expert, first is the start of a page
    static void read(const matrix & m, int32_t e, size_t first, size_t last, uint8_t * dst) {
        last = std::min(last, m.skew() + m.size);
        if (first >= last) {
            return;
        }
        const size_t offs   = m.offs + e*m.size - m.skew() + first;
        const size_t size   = GGML_PAD(last, page) - first;
        const size_t n_need = last - first;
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

    void compare(const layer & l, int32_t e, const uint8_t * up, const uint8_t * down, std::vector<int32_t> & bad_up, std::vector<int32_t> & bad_down) const {
        const auto rows = [&](const matrix & m, const uint8_t * x, std::vector<int32_t> & bad) {
            std::unique_ptr<uint8_t, void (*)(void *)> file((uint8_t *) aligned_alloc(page, m.size_read()), ::free);
            read(m, e, 0, m.size_read(), file.get());
            bad.clear();
            for (int64_t r = 0; r < m.n_rows; ++r) {
                if (memcmp(file.get() + m.skew() + r*m.size_row(), x + r*m.size_row(), m.size_row()) != 0) {
                    bad.push_back((int32_t) r);
                }
            }
        };
        rows(l.up,   up,   bad_up);
        rows(l.down, down, bad_down);
    }

    void check_back() const {
        size_t n     = 0;
        size_t n_bad = 0;
        std::set<std::pair<int32_t, int32_t>> seen; // an expert can come back many times
        for (const request & r : came_back) {
            const layer  & l = layers[r.l];
            const expert & x = l.experts[r.e];
            if (x.state != IN_RAM || !seen.insert({ r.l, r.e }).second) {
                continue;
            }
            const size_t size = std::max(l.up.size_read(), l.down.size_read());
            std::unique_ptr<uint8_t, void (*)(void *)> file((uint8_t *) aligned_alloc(page, size), ::free);
            std::vector<uint8_t> cols(l.down.size);
            read(l.up, r.e, 0, l.up.size_read(), file.get());
            const bool up = memcmp(file.get() + l.up.skew(), l.up_of(r.e), l.up.size) == 0;
            read(l.down, r.e, 0, l.down.size_read(), file.get());
            ggml_cpu_moe_relu_to_columns(l.down.type, file.get() + l.down.skew(), cols.data(), l.down.n_rows, l.down.n, 0, l.down.n_rows);
            const bool down = memcmp(cols.data(), l.down_of(r.e), l.down.size) == 0;
            if (!up || !down) {
                LLAMA_LOG_WARN("llama_moe_store: layer %d expert %d is not the same as in the file:%s%s\n", l.il, r.e, up ? "" : " up", down ? "" : " down");
            }
            n++;
            n_bad += !up || !down;
        }
        LLAMA_LOG_WARN("llama_moe_store: %zu experts that came back from the device compared with the file, %zu of them bad\n", n, n_bad);
    }

    // looks: this thread looks at the free memory of the system from time to time
    void run(bool looks) {
        size_t size = 0;
        for (const layer & l : layers) {
            size = std::max(size, GGML_PAD(l.down.row_of(1)*l.down.size_row(), page) + 2*page);
        }
        std::unique_ptr<uint8_t, void (*)(void *)> rows((uint8_t *) aligned_alloc(page, size), ::free);
        GGML_ASSERT(rows);

        using clock = std::chrono::steady_clock;
        clock::time_point t_look = clock::now();

        std::unique_lock<std::mutex> lock(mtx);
        while (true) {
            if (looks && (look_now || clock::now() >= t_look)) {
                look_now = false;
                cv.notify_one(); // resize() can wait for a graph, so another thread takes the work that woke this one
                lock.unlock();
                const size_t avail = llama_get_memory_available();
                lock.lock();
                if (keep > 0) {
                    resize(lock, avail);
                }
                choose_move();
                t_look = clock::now() + std::chrono::milliseconds(250);
            }
            if (quit) {
                return;
            }
            if (!find_part()) {
                clock::time_point t = looks ? t_look : clock::time_point::max();
                const bool poll = !polls && (!arrivals.empty() || (!urgent.empty() && !holds.empty())); // for the device
                if (poll) {
                    t = std::min(t, clock::now() + std::chrono::microseconds(50));
                    polls = true;
                }
                if (t == clock::time_point::max()) {
                    cv.wait(lock);
                } else {
                    cv.wait_until(lock, t);
                }
                if (poll) {
                    polls = false;
                }
                continue;
            }
            const part p = parts.front();
            parts.pop_front();
            const layer & l = layers[p.l];
            if (!arrivals.empty() && !polls) {
                cv.notify_one(); // another thread looks for them
            }

            lock.unlock();
            switch (p.kind) {
                case PART_UP:
                    read(l.up, p.e, l.up.page_of(p.i), l.up.page_of(p.i + 1), l.up_of(p.e) - l.up.skew() + l.up.page_of(p.i));
                    break;
                case PART_DOWN: {
                    const int64_t first = l.down.row_of(p.i);
                    const int64_t last  = l.down.row_of(p.i + 1);
                    const size_t  offs  = l.down.skew() + first*l.down.size_row();
                    read(l.down, p.e, offs/page*page, l.down.skew() + last*l.down.size_row(), rows.get());
                    ggml_cpu_moe_relu_to_columns(l.down.type, rows.get() + offs % page, l.down_of(p.e), l.down.n_rows, l.down.n, first, last);
                } break;
                case PART_COPY_UP: {
                    const size_t first = l.up.page_of(p.i);
                    const size_t last  = l.up.page_of(p.i + 1);
                    memcpy(p.copy->stage + first, l.up_of(p.e) - l.up.skew() + first, last - first);
                } break;
                case PART_COPY_DOWN: {
                    const int64_t first = l.down.row_of(p.i);
                    ggml_cpu_moe_relu_to_rows(l.down.type, l.down_of(p.e), p.copy->stage + l.up.size_read() + l.down.skew() + first*l.down.size_row(),
                        l.down.n_rows, l.down.n, first, l.down.row_of(p.i + 1));
                } break;
                case PART_READ_UP:
                    read(l.up, p.e, l.up.page_of(p.i), l.up.page_of(p.i + 1), p.copy->stage + l.up.page_of(p.i));
                    break;
                case PART_READ_DOWN:
                    read(l.down, p.e, l.down.page_of(p.i), l.down.page_of(p.i + 1), p.copy->stage + l.up.size_read() + l.down.page_of(p.i));
                    break;
                case PART_BACK_DOWN: {
                    const int64_t first = l.down.row_of(p.i);
                    ggml_cpu_moe_relu_to_columns(l.down.type, (const uint8_t *) p.copy->down + first*l.down.size_row(), l.down_of(p.e), l.down.n_rows, l.down.n, first, l.down.row_of(p.i + 1));
                } break;
                case PART_MOVE:
                    memcpy(l.mem->places[l.experts[p.e].place], l.mem->places[p.i], l.size_expert);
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

    void compare(const layer &, int32_t, const uint8_t *, const uint8_t *, std::vector<int32_t> &, std::vector<int32_t> &) const {}
    void check_back() const {}
#endif

    void add_parts(const part & p, int32_t n) {
        for (int32_t i = 0; i < n; ++i) {
            parts.push_back(p);
            parts.back().i = i;
        }
    }

    void finish(const part & p) {
        layer  & l = layers[p.l];
        expert & x = l.experts[p.e];
        const auto size_pages = [&](const matrix & m) { return m.page_of(p.i + 1) - m.page_of(p.i); };
        switch (p.kind) {
            case PART_READ_UP:
            case PART_READ_DOWN:
                stats.bytes += size_pages(p.kind == PART_READ_UP ? l.up : l.down);
                [[fallthrough]];
            case PART_COPY_UP:
            case PART_COPY_DOWN:
                if (p.copy->left.load(std::memory_order_relaxed) == 1) {
                    drop_user(x);
                }
                p.copy->left.fetch_sub(1, std::memory_order_release); // the stage can have another expert after the last one
                return;
            case PART_BACK_DOWN:
                n_back--;
                p.copy->left.fetch_sub(1, std::memory_order_release);
                break;
            case PART_UP:
                stats.bytes += size_pages(l.up);
                break;
            case PART_DOWN:
                stats.bytes += (l.down.row_of(p.i + 1) - l.down.row_of(p.i))*l.down.size_row();
                break;
            case PART_MOVE:
                l.mem->owner[p.i].l = -1;
                move.n_now--;
                break;
        }
        if (--x.n_parts > 0) {
            return;
        }
        x.state = IN_RAM;
        ggml_cpu_moe_relu_set(l.op, p.e, l.up_of(p.e), l.down_of(p.e));
        if (!x.in_order) {
            x.in_order = true;
            l.mem->order.push({ l.value(p.e), p.l, p.e });
        }
        if (x.device) {
            add_twice(p.l, p.e);
        }
        if (x.urgent) {
            x.urgent = false;
            if (--stats.n_wait == 0) {
                op_stats[stats.i_wait].t_wait += ggml_time_us() - stats.t_start;
                if (!op_times.empty()) {
                    op_times.back().t_ready = (int32_t) (ggml_time_us() - op_times.back().t_start);
                }
                cv.notify_all(); // the reads that no op waits for go on
            }
        }
        if (!copies.empty()) {
            cv.notify_one();
        }
    }

    void add_twice(int32_t il, int32_t e) {
        expert & x = layers[il].experts[e];
        pool   & p = *layers[il].mem;
        p.n_twice++;
        if (!x.in_twice) {
            x.in_twice = true;
            p.twice.push_back({ il, e });
        }
    }

    void drop_user(expert & x) {
        if (--x.n_users == 0 && !urgent.empty()) {
            cv.notify_one(); // a thread may wait for a place
        }
    }

    // the place of the expert can have another one from now on
    void leave(int32_t il, int32_t e) {
        layer  & l = layers[il];
        expert & x = l.experts[e];
        pool   & p = *l.mem;
        ggml_cpu_moe_relu_set(l.op, e, nullptr, nullptr);
        x.state    = ON_DISK;
        p.n_twice -= x.device;
        p.owner[x.place].l = -1;
        if (!p.chunks[p.chunk_of[x.place]].leaving) {
            p.free.push_back(x.place);
        }
        x.place = -1;
        x.early = false;
        stats.n_leave++;
    }

    // the device has these experts too: the most used one stays there for the longest time, so its copy here is of no use
    bool leave_twice(pool & p) {
        size_t best = SIZE_MAX;
        size_t n    = 0;
        for (const request r : p.twice) {
            expert & x = layers[r.l].experts[r.e];
            if (x.state != IN_RAM || !x.device) {
                x.in_twice = false;
                continue;
            }
            p.twice[n] = r;
            if (x.n_users == 0 && (best == SIZE_MAX || x.key > layers[p.twice[best].l].experts[p.twice[best].e].key)) {
                best = n;
            }
            n++;
        }
        p.twice.resize(n);
        if (best == SIZE_MAX) {
            return false;
        }
        leave(p.twice[best].l, p.twice[best].e);
        return true;
    }

    // uses per token
    float rate_of(const layer & l, const expert & x) const {
        return (float) (std::exp2(x.key - l.time)*std::log(2.0)/half_life);
    }

    // what an expert is worth for small ubatches
    float sum_rates(int32_t il, int32_t e) const {
        const layer & l = layers[il];
        return l.fast[e] + l.slow[e] + (l.own.empty() ? 0.0f : l.own[e]);
    }

    void add_rates(layer & l, int64_t n_tokens) {
        if (half_lives[0] == 0.0f || n_tokens <= 0) {
            return;
        }
        const float keep_fast = std::exp2(-n_tokens/half_lives[0]);
        const float keep_slow = std::exp2(-n_tokens/half_lives[1]);
        const float add_fast  = (1.0f - keep_fast)/n_tokens;
        const float add_slow  = (1.0f - keep_slow)/n_tokens;
        for (size_t e = 0; e < l.fast.size(); ++e) {
            l.fast[e] = l.fast[e]*keep_fast + n_uses[e]*add_fast;
            l.slow[e] = l.slow[e]*keep_slow + n_uses[e]*add_slow;
        }
        if (!l.own.empty() && n_tokens <= 8) {
            const float keep_own = std::exp2(-n_tokens/half_lives[2]);
            const float add_own  = (1.0f - keep_own)/n_tokens;
            for (size_t e = 0; e < l.own.size(); ++e) {
                l.own[e] = l.own[e]*keep_own + n_uses[e]*add_own;
            }
        }
    }

    // the least used expert leaves if its value is less than limit
    bool leave_least(pool & p, double limit) {
        std::vector<entry> busy;
        bool found = false;
        while (!found && !p.order.empty() && p.order.top().value < limit) {
            entry t = p.order.top();
            p.order.pop();
            layer  & l = layers[t.l];
            expert & x = l.experts[t.e];
            x.in_order = false;
            if (x.state != IN_RAM) {
                continue;
            }
            if (l.value(t.e) > t.value) {
                x.in_order = true;
                p.order.push({ l.value(t.e), t.l, t.e });
            } else if (x.n_users > 0) {
                busy.push_back(t);
            } else {
                leave(t.l, t.e);
                found = true;
            }
        }
        for (const entry & t : busy) {
            layers[t.l].experts[t.e].in_order = true;
            p.order.push(t);
        }
        return found;
    }

    // for large ubatches: the chance that an expert is used, for the time that it waits for the next turn of its layer
    float worth(int32_t il, int32_t e) const {
        const int32_t d = il > l_round ? il - l_round : il - l_round + (int32_t) layers.size();
        return layers[il].experts[e].chance/(d + 3);
    }

    // for the last large ubatch of a prompt: the chance that the answer needs the expert soon, and for the layers whose turn comes that the ubatch does
    float worth_last(int32_t il, int32_t e) const {
        const layer & l = layers[il];
        const float rate = sum_rates(il, e)/(l.own.empty() ? 2 : 3);
        return 1.0f - std::exp(-700.0f*rate) + (il > l_round ? 0.7f*l.experts[e].chance : 0.0f);
    }

    template <typename F>
    bool leave_worst(pool & p, float limit, const F & value) {
        int32_t best = -1;
        for (int32_t i = 0; i < (int32_t) p.owner.size(); ++i) {
            const request r = p.owner[i];
            if (r.l < 0) {
                continue;
            }
            const expert & x = layers[r.l].experts[r.e];
            if (x.state != IN_RAM || x.n_users > 0) {
                continue;
            }
            const float v = value(r, x);
            if (v < limit) {
                limit = v;
                best  = i;
            }
        }
        if (best < 0) {
            return false;
        }
        leave(p.owner[best].l, p.owner[best].e);
        return true;
    }

    // sends experts away until there is a free place for this one. Those that are worth more stay, unless an op waits
    bool make_room(int32_t il, int32_t e, bool urgent) {
        layer & l = layers[il];
        pool  & p = *l.mem;
        if (p.free.empty()) {
            drop_holds();
        }
        while (p.free.empty()) {
            if (p.n_twice > p.max_twice && leave_twice(p)) {
                continue;
            }
            const bool left =
                n_round > 0 && last_round ? leave_worst(p, urgent ? INFINITY : worth_last(il, e), [&](const request & r, const expert & x) { return x.device ? 0.0f : worth_last(r.l, r.e); }) :
                n_round > 0               ? leave_worst(p, urgent ? INFINITY : worth(il, e),      [&](const request & r, const expert & x) { return x.device ? 0.0f : worth(r.l, r.e); }) :
                half_lives[0] > 0.0f      ? leave_worst(p, urgent ? INFINITY : sum_rates(il, e), [&](const request & r, const expert &) { return sum_rates(r.l, r.e); }) :
                                        leave_least(p, urgent ? infinity : l.value(e));
            if (!left) {
                return false;
            }
        }
        return true;
    }

    // ---- the memory of the pools

    // memory for the places of a chunk, false if the system has none
    bool alloc_chunk(chunk & c, bool pin_now) const {
#if defined(__linux__)
        void * p = mmap(nullptr, c.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            return false;
        }
        madvise(p, c.size, MADV_NOHUGEPAGE);
        if (madvise(p, c.size, MADV_POPULATE_WRITE) != 0) {
            for (size_t i = 0; i < c.size; i += page) {
                ((volatile uint8_t *) p)[i] = 0;
            }
        }
        if (lock_mem && mlock(p, c.size) != 0) {
            LLAMA_LOG_WARN("%s: the memory cannot be locked: %s\n", __func__, strerror(errno));
        }
        c.pinned = pin != nullptr && pin_now && pin(p, c.size);
        c.mem    = (uint8_t *) p;
        return true;
#else
        GGML_UNUSED(c);
        GGML_UNUSED(pin_now);
        return false;
#endif
    }

    void free_chunk(chunk & c) const {
#if defined(__linux__)
        if (c.mem != nullptr) {
            if (c.pinned) {
                unpin(c.mem);
            }
            munmap(c.mem, c.size);
        }
#endif
        c.mem    = nullptr;
        c.pinned = false;
    }

    // the memory of the chunk is there, its places are free
    void add_chunk(pool & p, chunk & c) {
        const int32_t i_chunk = (int32_t) (&c - p.chunks.data());
        c.leaving = false;
        for (int32_t i = c.n; i-- > 0; ) {
            p.places  [c.first + i]   = c.mem + i*p.size_expert;
            p.chunk_of[c.first + i]   = i_chunk;
            p.owner   [c.first + i].l = -1;
            p.free.push_back(c.first + i);
        }
        p.n_places += c.n;
        budget     += c.size;
    }

    // the most used experts that are neither here nor on the device, best first
    std::vector<entry> most_used(const std::vector<int32_t> & ls) const {
        std::vector<entry> list;
        for (int32_t i : ls) {
            for (size_t e = 0; e < layers[i].experts.size(); ++e) {
                const expert & x = layers[i].experts[e];
                if (x.state == ON_DISK && !x.device && std::isfinite(x.key)) {
                    list.push_back({ layers[i].value((int32_t) e), i, (int32_t) e });
                }
            }
        }
        std::stable_sort(list.begin(), list.end(), [](const entry & a, const entry & b) { return a.value > b.value; });
        return list;
    }

    // gives the memory to the pools, so that each has places for its part of the most used experts
    void make_pools(size_t size) {
        std::vector<int32_t> all(layers.size());
        for (size_t i = 0; i < all.size(); ++i) {
            all[i] = (int32_t) i;
        }
        std::vector<size_t> n(pools.size(), 0);
        std::vector<size_t> n_max(pools.size(), 0);
        for (size_t i = 0; i < pools.size(); ++i) {
            for (int32_t il : pools[i].layers) {
                n_max[i] += layers[il].experts.size();
            }
        }
        const auto index_of = [&](int32_t il) { size_t i = 0; while (&pools[i] != layers[il].mem) { i++; } return i; };
        // an op waits for its experts, so each pool has a few places, also if there is no memory for them
        const auto n_least = [&](size_t i) { return std::min<size_t>(n_max[i], 16); };
        size_t used = 0;
        for (size_t i = 0; i < pools.size(); ++i) {
            used += n_least(i)*pools[i].size_expert;
        }
        const auto add = [&](int32_t il) {
            const size_t i    = index_of(il);
            const size_t more = n[i] < n_least(i) ? 0 : pools[i].size_expert;
            if (n[i] == n_max[i] || (more > 0 && used + more > size)) {
                return false;
            }
            n[i]++;
            used += more;
            return true;
        };
        for (const entry & t : most_used(all)) {
            add(t.l);
        }
        for (bool more = true; more; ) { // no counts for the rest
            more = false;
            for (int32_t il : all) {
                more = add(il) || more;
            }
        }

        if (use_move) {
            whole_chunks(n, size);
        }

        std::vector<std::pair<pool *, size_t>> todo;
        for (size_t i = 0; i < pools.size(); ++i) {
            pool & p = pools[i];
            const size_t n_chunk = std::max<size_t>(1, size_chunk/p.size_expert);
            for (size_t first = 0; first < n[i]; first += n_chunk) {
                chunk c;
                c.first = (int32_t) first;
                c.n     = (int32_t) std::min(n_chunk, n[i] - first);
                c.size  = use_move ? size_chunk : c.n*p.size_expert;
                p.chunks.push_back(c);
                todo.push_back({ &p, p.chunks.size() - 1 });
            }
            p.places  .resize(n[i]);
            p.chunk_of.resize(n[i]);
            p.owner   .resize(n[i], { -1, -1 });
        }
        std::atomic<size_t> next{ 0 };
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t) {
            workers.emplace_back([&] {
                for (size_t i = next++; i < todo.size(); i = next++) {
                    alloc_chunk(todo[i].first->chunks[todo[i].second], true);
                }
            });
        }
        for (auto & t : workers) {
            t.join();
        }
        size_t n_pinned = 0;
        for (const auto & t : todo) {
            chunk & c = t.first->chunks[t.second];
            if (c.mem != nullptr) {
                add_chunk(*t.first, c);
                n_pinned += c.pinned;
            }
        }
        share_twice();
        if (pin != nullptr && n_pinned < todo.size()) {
            LLAMA_LOG_WARN("%s: the device can read %zu of %zu chunks\n", __func__, n_pinned, todo.size());
        }
    }

    void share_twice() {
        int64_t n_all = 0;
        for (const pool & p : pools) {
            n_all += p.n_places;
        }
        for (pool & p : pools) {
            p.max_twice = (int32_t) (max_twice*(int64_t) p.n_places/std::max<int64_t>(1, n_all));
        }
    }

    // sets size_chunk to a size near it that is almost a multiple of all sizes of an expert, and n to whole chunks
    void whole_chunks(std::vector<size_t> & n, size_t size) {
        double least = infinity;
        size_t best  = size_chunk;
        for (size_t s = size_chunk/4*3; s <= size_chunk/4*5; s += page) {
            double loss = 0.0;
            for (size_t i = 0; i < pools.size(); ++i) {
                loss += (double) (n[i]*pools[i].size_expert)*(s % pools[i].size_expert)/s;
            }
            if (loss < least) {
                least = loss;
                best  = s;
            }
        }
        size_chunk = best;
        const size_t n_chunks = size/size_chunk;
        std::vector<size_t> k(pools.size());
        size_t sum = 0;
        const auto places = [&](size_t i) { return size_chunk/pools[i].size_expert; };
        for (size_t i = 0; i < pools.size(); ++i) {
            k[i] = std::max<size_t>(1, n[i]/places(i));
            sum += k[i];
        }
        while (sum < n_chunks) {
            size_t most = pools.size();
            double rest = 0.0;
            for (size_t i = 0; i < pools.size(); ++i) {
                const double r = (double) n[i]/places(i) - k[i];
                if (k[i]*places(i) < (size_t) pools[i].n_experts && (most == pools.size() || r > rest)) {
                    most = i;
                    rest = r;
                }
            }
            if (most == pools.size()) {
                break;
            }
            k[most]++;
            sum++;
        }
        for (size_t i = 0; i < pools.size(); ++i) {
            n[i] = k[i]*places(i);
            // the threads read these without the lock, so they must not go to another address when the pool gets a chunk
            const size_t n_most = pools[i].n_experts/places(i) + 1;
            pools[i].chunks  .reserve(n_most);
            pools[i].places  .reserve(n_most*places(i));
            pools[i].chunk_of.reserve(n_most*places(i));
            pools[i].owner   .reserve(n_most*places(i));
        }
        LLAMA_LOG_INFO("%s: %zu chunks of %.2f MiB, %.2f%% of them is lost\n", __func__, sum, size_chunk/1024.0/1024.0, 100.0*least/std::max<double>(1.0, (double) sum*size_chunk));
    }

    // a chunk without memory for the pool, nullptr if it has places for all of its experts
    chunk * new_chunk(pool & p) {
        if (p.n_places >= p.n_experts) {
            return nullptr;
        }
        for (chunk & c : p.chunks) {
            if (c.mem == nullptr) {
                return &c;
            }
        }
        if (p.chunks.size() == p.chunks.capacity()) {
            return nullptr;
        }
        chunk c;
        c.first = (int32_t) p.places.size();
        c.n     = (int32_t) (size_chunk/p.size_expert);
        c.size  = size_chunk;
        p.places  .resize(c.first + c.n);
        p.chunk_of.resize(c.first + c.n);
        p.owner   .resize(c.first + c.n, { -1, -1 });
        p.chunks.push_back(c);
        return &p.chunks.back();
    }

    // the places of the pool when the chunks that leave are gone
    int32_t n_stay(const pool & p) const {
        int32_t n = p.n_places;
        for (const chunk & c : p.chunks) {
            n -= c.leaving && c.mem != nullptr ? c.n : 0;
        }
        return n;
    }

    // looks for a chunk whose experts are used less than the best ones that another pool misses
    void choose_move() {
        if (!use_move || budget == 0 || move.from != nullptr || n_round > 0 || after_large) {
            return;
        }
        const size_t n = pools.size();
        std::vector<double> loss(n, infinity);
        std::vector<double> gain(n, -infinity);
        std::vector<float>  v;
        for (size_t i = 0; i < n; ++i) {
            pool & p = pools[i];
            const size_t n_chunk = size_chunk/p.size_expert;
            v.clear();
            for (const request & r : p.owner) {
                if (r.l >= 0 && layers[r.l].experts[r.e].state == IN_RAM) {
                    v.push_back(value_here(r));
                }
            }
            const size_t n_need = n_chunk - std::min(n_chunk, p.free.size());
            if (n_stay(p) >= (int32_t) (2*n_chunk) && v.size() >= n_need) {
                std::partial_sort(v.begin(), v.begin() + n_need, v.end());
                loss[i] = std::accumulate(v.begin(), v.begin() + n_need, 0.0);
            }
            if (p.free.size() >= n_chunk/4 || p.n_places >= p.n_experts) {
                continue;
            }
            v.clear();
            for (int32_t il : p.layers) {
                const layer & l = layers[il];
                for (size_t e = 0; e < l.experts.size(); ++e) {
                    if ((l.experts[e].state == ON_DISK || l.experts[e].state == WANTED) && !l.experts[e].device) {
                        v.push_back(sum_rates(il, (int32_t) e));
                    }
                }
            }
            const size_t n_more = std::min(n_chunk, v.size());
            std::partial_sort(v.begin(), v.begin() + n_more, v.end(), std::greater<float>());
            gain[i] = std::accumulate(v.begin(), v.begin() + n_more, 0.0);
        }
        size_t from = n;
        size_t to   = n;
        double most = 0.0;
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = 0; b < n; ++b) {
                if (a != b && gain[b] > 1.2*loss[a] + 0.01 && gain[b] - loss[a] > most) {
                    most = gain[b] - loss[a];
                    from = a;
                    to   = b;
                }
            }
        }
        if (from == n) {
            return;
        }

        // the least used experts leave, the others of the chunk go to their places. The best chunk has the fewest others
        pool & p = pools[from];
        std::vector<std::pair<float, int32_t>> all;
        for (int32_t i = 0; i < (int32_t) p.owner.size(); ++i) {
            const request r = p.owner[i];
            if (r.l >= 0 && layers[r.l].experts[r.e].state == IN_RAM) {
                all.push_back({ value_here(r), i });
            }
        }
        const size_t n_chunk = size_chunk/p.size_expert;
        const size_t n_need  = std::min(all.size(), n_chunk - std::min(n_chunk, p.free.size()));
        std::partial_sort(all.begin(), all.begin() + n_need, all.end());
        std::vector<int32_t> n_stay(p.chunks.size(), 0);
        for (size_t i = n_need; i < all.size(); ++i) {
            n_stay[p.chunk_of[all[i].second]]++;
        }
        int32_t best = -1;
        for (int32_t i = 0; i < (int32_t) p.chunks.size(); ++i) {
            const chunk & c = p.chunks[i];
            if (c.mem != nullptr && !c.leaving && (best < 0 || n_stay[i] < n_stay[best])) {
                best = i;
            }
        }
        if (best < 0) {
            return;
        }
        p.chunks[best].leaving = true;
        p.chunks[best].moves   = true;
        p.free.erase(std::remove_if(p.free.begin(), p.free.end(), [&](int32_t k) { return p.chunk_of[k] == best; }), p.free.end());
        for (size_t i = 0; i < n_need; ++i) {
            const request r = p.owner[all[i].second];
            if (layers[r.l].experts[r.e].n_users == 0) {
                leave(r.l, r.e);
            }
        }
        move.from  = &p;
        move.to    = &pools[to];
        move.chunk = best;
        cv.notify_all();
    }

    // uses per token that need the expert in this memory
    float value_here(const request & r) const {
        return layers[r.l].experts[r.e].device ? 0.0f : sum_rates(r.l, r.e);
    }

    // an expert of the chunk goes to another place. When there is none left the chunk goes to its new pool
    bool start_move() {
        if (move.from == nullptr || move.n_now >= 2) {
            return false;
        }
        pool  & p = *move.from;
        chunk & c = p.chunks[move.chunk];
        bool empty = true;
        for (int32_t i = c.first; i < c.first + c.n; ++i) {
            if (p.owner[i].l < 0) {
                continue;
            }
            const request r = p.owner[i];
            layer  & l = layers[r.l];
            expert & x = l.experts[r.e];
            if (x.state != IN_RAM || x.n_users > 0) {
                empty = false; // later
                continue;
            }
            while (p.free.empty()) {
                if (!leave_worst(p, INFINITY, [&](const request & r, const expert &) { return value_here(r); })) {
                    return false;
                }
            }
            if (p.owner[i].l < 0) {
                continue;
            }
            ggml_cpu_moe_relu_set(l.op, r.e, nullptr, nullptr);
            p.n_twice -= x.device;
            take_place(r.l, r.e, 1);
            move.n_now++;
            move.n_exp++;
            if (check) {
                came_back.push_back(r);
            }
            parts.push_back({ r.l, r.e, PART_MOVE, i, nullptr });
            return true;
        }
        if (!empty) {
            return false;
        }
        chunk * d = new_chunk(*move.to);
        chunk & t = d != nullptr ? *d : c;
        const chunk old = c;
        p.n_places -= c.n;
        budget     -= c.size;
        c.mem     = nullptr;
        c.pinned  = false;
        c.leaving = false;
        c.moves   = false;
        t.mem     = old.mem;
        t.pinned  = old.pinned;
        add_chunk(d != nullptr ? *move.to : p, t);
        want_best(d != nullptr ? move.to->layers : p.layers, t.n);
        move.from = nullptr;
        move.n++;
        share_twice();
        return false;
    }

    // no graph runs or starts until end_idle(), false if the store ends
    bool begin_idle(std::unique_lock<std::mutex> & lock) {
        want_idle = true;
        // after the last graph nobody tells when the device is done
        while (!quit && (n_graphs > 0 || (!idle && std::chrono::steady_clock::now() < t_graph + std::chrono::seconds(1)))) {
            cv_graph.wait_for(lock, std::chrono::milliseconds(20));
        }
        if (quit) {
            end_idle();
        }
        return !quit;
    }

    void end_idle() {
        want_idle = false;
        cv_graph.notify_all();
    }

    // the last graph has ended, but nobody has told that the device is done
    bool waits_for_device() {
        std::lock_guard<std::mutex> lock(mtx);
        return want_idle && n_graphs == 0 && !idle;
    }

    void graph_begin() {
        std::unique_lock<std::mutex> lock(mtx);
        cv_graph.wait(lock, [this] { return !want_idle || quit; });
        n_graphs++;
        idle = false;
    }

    bool graph_end(bool done) {
        std::lock_guard<std::mutex> lock(mtx);
        if (done) {
            idle = n_graphs == 0;
        } else {
            n_graphs--;
            t_graph = std::chrono::steady_clock::now();
        }
        if (want_idle) {
            cv_graph.notify_all();
        }
        return want_idle && !idle;
    }

    // the uses per token and byte that the pool gets with the places of the chunk, or that it loses without them
    // n_less: places that the pool loses before
    double worth_of(const pool & p, const chunk & c, bool gets, size_t n_less = 0) const {
        std::vector<float> rates;
        size_t n = n_less + c.n;
        if (!gets) {
            n      -= std::min(n,      p.free.size());
            n_less -= std::min(n_less, p.free.size());
        }
        for (int32_t il : p.layers) {
            const layer & l = layers[il];
            for (size_t e = 0; e < l.experts.size(); ++e) {
                const expert & x = l.experts[e];
                if ((x.state == IN_RAM) == gets || (gets && x.device)) {
                    continue;
                }
                rates.push_back(x.device ? 0.0f : half_lives[0] > 0.0f ? sum_rates(il, (int32_t) e) : std::isfinite(x.key) ? rate_of(l, x) : 0.0f);
            }
        }
        n = std::min(n, rates.size());
        if (gets) {
            std::partial_sort(rates.begin(), rates.begin() + n, rates.end(), std::greater<float>());
        } else {
            std::partial_sort(rates.begin(), rates.begin() + n, rates.end());
        }
        double sum = 0.0;
        for (size_t i = n_less; i < n; ++i) {
            sum += rates[i];
        }
        return sum/c.size;
    }

    // bytes that give_back() can get, some experts stay in memory in any case
    size_t spare() const {
        return keep == 0 ? 0 : budget - std::min<size_t>(budget, 4096ull*1024*1024);
    }

    // free memory of the system: more than the reserve of the other owner, or it has to ask again each time
    size_t kept() const {
        return std::max<size_t>(keep, reserve == 0 ? 0 : reserve + 768ull*1024*1024);
    }

    // see llama_moe_store::give_back
    void give_back(size_t size, size_t n_reserve) {
        std::unique_lock<std::mutex> lock(mtx);
        const size_t avail = llama_get_memory_available();
        const size_t least = size + n_reserve;
        if (keep == 0 || layers.empty() || threads.empty() || avail + budget < least) {
            return;
        }
        reserve = n_reserve;
        const size_t goal  = std::max(least, std::min(std::max<size_t>(size + keep/2, least + 256ull*1024*1024), avail + spare())); // the rest of keep comes later
        const auto   t_end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        idle   = n_graphs == 0;
        more   = std::max(size, goal - std::min(goal, kept()));
        at_end = false;
        while (!quit && !at_end && std::chrono::steady_clock::now() < t_end) {
            lock.unlock();
            const bool ok = llama_get_memory_available() >= goal;
            lock.lock();
            if (ok) {
                break;
            }
            look_now = true;
            cv.notify_all();
            cv_graph.wait_for(lock, std::chrono::milliseconds(5));
        }
        more   = 0;
        t_grow = std::chrono::steady_clock::now() + std::chrono::seconds(2); // the owner takes its memory first
    }

    // the system has avail bytes of free memory
    void resize(std::unique_lock<std::mutex> & lock, size_t avail) {
        const size_t least = kept() + more;
        bool leaving = false;
        for (auto & p : pools) {
            for (auto & c : p.chunks) {
                leaving = leaving || (c.leaving && !c.moves && c.mem != nullptr);
            }
        }
        if (budget == 0) {
            return;
        }
        drop_holds();
        if (!leaving && avail < least) {
            // each time the last chunk of the pool that loses the least, as many as are missing at once: another program can take a lot of memory in a second
            struct last_chunk {
                size_t i      = 0; // + 1, 0: none
                size_t n_less = 0; // places that leave already
                double worth  = 0.0;
            };
            std::vector<last_chunk> lasts(pools.size());
            const auto find_last = [&](size_t k) {
                const pool & p = pools[k];
                last_chunk & t = lasts[k];
                t.i = p.chunks.size();
                while (t.i > 0 && (p.chunks[t.i - 1].mem == nullptr || p.chunks[t.i - 1].leaving)) {
                    t.i--;
                }
                if (t.i > 0 && n_stay(p) < p.chunks[t.i - 1].n + 64) {
                    t.i = 0;
                }
                if (t.i > 0) {
                    t.worth = worth_of(p, p.chunks[t.i - 1], false, t.n_less);
                }
            };
            for (size_t k = 0; k < pools.size(); ++k) {
                find_last(k);
            }
            size_t rest = budget;
            for (size_t missing = least - avail; missing > 0 && rest > 1024ull*1024*1024;) {
                size_t best = pools.size();
                for (size_t k = 0; k < pools.size(); ++k) {
                    if (lasts[k].i > 0 && (best == pools.size() || lasts[k].worth < lasts[best].worth)) {
                        best = k;
                    }
                }
                if (best == pools.size()) {
                    break;
                }
                pool & p = pools[best];
                const int32_t i = (int32_t) lasts[best].i - 1;
                chunk & c = p.chunks[i];
                c.leaving = true;
                leaving   = true;
                rest     -= std::min(rest, c.size);
                missing  -= std::min(missing, c.size);
                lasts[best].n_less += c.n;
                find_last(best);
            }
            at_end = !leaving;
            for (auto & p : pools) {
                p.free.erase(std::remove_if(p.free.begin(), p.free.end(), [&](int32_t k) { return p.chunks[p.chunk_of[k]].leaving; }), p.free.end());
            }
        }
        if (leaving) {
            std::vector<std::pair<pool *, chunk *>> gone;
            bool pinned = false;
            for (auto & p : pools) {
                for (auto & c : p.chunks) {
                    if (!c.leaving || c.moves || c.mem == nullptr) {
                        continue;
                    }
                    bool empty = true;
                    for (int32_t i = c.first; i < c.first + c.n; ++i) {
                        const request r = p.owner[i];
                        if (r.l < 0) {
                            continue;
                        }
                        expert & x = layers[r.l].experts[r.e];
                        if (x.state != IN_RAM || x.n_users > 0) {
                            empty = false;
                            continue;
                        }
                        leave(r.l, r.e);
                        if (!x.device && std::isfinite(x.key)) {
                            x.state = WANTED; // it comes back if it is used more than others
                            later.push_back(r);
                        }
                    }
                    if (empty) {
                        gone.push_back({ &p, &c });
                        pinned = pinned || c.pinned;
                    }
                }
            }
            if (pinned && !begin_idle(lock)) {
                return;
            }
            std::vector<chunk> olds;
            for (auto & g : gone) {
                chunk & c = *g.second;
                g.first->n_places -= c.n;
                budget            -= c.size;
                olds.push_back(c);
                c.mem    = nullptr;
                c.pinned = false;
            }
            stats.budget = std::min(stats.budget, budget);
            if (pinned) {
                lock.unlock();
                for (auto & c : olds) {
                    if (c.pinned) {
                        unpin(c.mem);
                        c.pinned = false;
                    }
                }
                lock.lock();
                end_idle();
            }
            lock.unlock();
            for (auto & c : olds) {
                free_chunk(c);
            }
            lock.lock();
            cv.notify_all();
            return;
        }
        if (avail < least + 4*size_chunk || move.from != nullptr || std::chrono::steady_clock::now() < t_grow) {
            return;
        }
        pool  * best   = nullptr;
        chunk * c_best = nullptr;
        double  most   = 0.0;
        for (auto & p : pools) {
            if (use_move && budget + size_chunk <= budget_max) {
                new_chunk(p);
            }
            const auto it = std::find_if(p.chunks.begin(), p.chunks.end(), [&](const chunk & c) { return c.mem == nullptr && budget + c.size <= budget_max; });
            const double v = it == p.chunks.end() ? 0.0 : worth_of(p, *it, true);
            if (it != p.chunks.end() && (best == nullptr || v > most)) {
                best   = &p;
                c_best = &*it;
                most   = v;
            }
        }
        if (best != nullptr) {
            chunk tmp = *c_best;
            lock.unlock();
            const bool ok = alloc_chunk(tmp, false);
            lock.lock();
            if (ok && pin != nullptr) {
                if (!begin_idle(lock)) {
                    free_chunk(tmp);
                    return;
                }
                lock.unlock();
                tmp.pinned = pin(tmp.mem, tmp.size);
                lock.lock();
                end_idle();
            }
            if (ok) {
                c_best->mem    = tmp.mem;
                c_best->pinned = tmp.pinned;
                add_chunk(*best, *c_best);
                want_most_used(best->layers, c_best->n);
            }
        }
    }

    void want_most_used(const std::vector<int32_t> & ls, size_t n) {
        for (const entry & t : most_used(ls)) {
            if (n-- == 0) {
                break;
            }
            layers[t.l].experts[t.e].state = WANTED;
            later.push_back({ t.l, t.e });
        }
        cv.notify_all();
    }

    // the expert gets a free place of the pool, its data comes in n_parts parts
    void take_place(int32_t il, int32_t e, int32_t n_parts) {
        layer  & l = layers[il];
        expert & x = l.experts[e];
        x.place = l.mem->free.back();
        l.mem->free.pop_back();
        l.mem->owner[x.place] = { il, e };
        x.state   = LOADING;
        x.n_parts = (int8_t) n_parts;
    }

    void load(int32_t il, int32_t e) {
        const layer & l = layers[il];
        take_place(il, e, l.up.n_parts + l.down.n_parts);
        if (down_first) {
            add_parts({ il, e, PART_DOWN, 0, nullptr }, l.down.n_parts);
        }
        add_parts({ il, e, PART_UP, 0, nullptr }, l.up.n_parts);
        if (!down_first) {
            add_parts({ il, e, PART_DOWN, 0, nullptr }, l.down.n_parts);
        }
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
            if (!make_room(r.l, r.e, x.urgent)) {
                if (x.urgent) {
                    return false; // an op or the device uses all of the memory, not for long
                }
                x.state = ON_DISK;
                queue.pop_front();
                continue;
            }
            queue.pop_front();
            stats.n_later += !x.urgent;
            load(r.l, r.e);
            return true;
        }
        return false;
    }

    // starts to read the next expert for a layer whose turn is soon
    bool start_ahead() {
        while (!ahead.empty()) {
            const request r = ahead.front();
            expert & x = layers[r.l].experts[r.e];
            ahead.pop_front();
            if (x.state == ON_DISK && !x.device && make_room(r.l, r.e, false)) {
                x.early = true;
                stats.n_early++;
                load(r.l, r.e);
                return true;
            }
        }
        return false;
    }

    // after the large ubatches of a prompt: the experts that the small ones use most come back
    void refill() {
        if (n_refill == 0 || half_lives[0] == 0.0f) {
            return;
        }
        for (const request & r : later) {
            expert & x = layers[r.l].experts[r.e];
            if (x.state == WANTED && !x.urgent) {
                x.state = ON_DISK;
            }
        }
        later.clear();
        std::vector<int32_t> all(layers.size());
        std::iota(all.begin(), all.end(), 0);
        want_best(all, n_refill);
    }

    // the experts that small ubatches use most and that are missing come in the background
    void want_best(const std::vector<int32_t> & ls, size_t n) {
        std::vector<entry> list;
        for (int32_t i : ls) {
            const layer & l = layers[i];
            for (size_t e = 0; e < l.experts.size(); ++e) {
                if (l.experts[e].state == ON_DISK && !l.experts[e].device) {
                    list.push_back({ sum_rates(i, (int32_t) e)/(double) l.size_expert, i, (int32_t) e });
                }
            }
        }
        n = std::min(n, list.size());
        std::partial_sort(list.begin(), list.begin() + n, list.end(), [](const entry & a, const entry & b) { return a.value > b.value; });
        for (size_t i = 0; i < n; ++i) {
            layers[list[i].l].experts[list[i].e].state = WANTED;
            later.push_back({ list[i].l, list[i].e });
        }
        cv.notify_all();
    }

    // it is the turn of a layer, all of its uses are counted
    void turn(layer & l, int64_t n_tokens) {
        const auto set_chance = [&](expert & x) { x.chance = 1.0f - std::exp(-x.rate*n_tokens); };
        ahead.clear();
        if (n_tokens > 8) {
            after_large = true;
        } else if (after_large) {
            after_large = false;
            refill();
        }
        if (n_tokens < min_round || n_ahead == 0) {
            n_round = 0;
            return;
        }
        if (n_round == 0) {
            for (auto & k : layers) {
                for (auto & x : k.experts) {
                    x.rate = rate_of(k, x);
                    set_chance(x);
                }
            }
        }
        n_round = (int32_t) n_tokens;
        l_round = (int32_t) (&l - layers.data());
        last_round = use_last && half_lives[0] > 0.0f && n_after >= 0 && n_after < min_round;
        const float keep_rate = (float) std::exp2(-n_tokens/2048.0);
        for (size_t e = 0; e < l.experts.size(); ++e) {
            expert & x = l.experts[e];
            x.rate = x.rate*keep_rate + n_uses[e]*(1.0f - keep_rate)/n_tokens;
            set_chance(x);
        }
        for (int32_t i = 1; i <= n_ahead; ++i) {
            if (last_round && l_round + i >= (int32_t) layers.size()) {
                break;
            }
            const int32_t il    = (l_round + i) % (int32_t) layers.size();
            const size_t  first = ahead.size();
            for (size_t e = 0; e < layers[il].experts.size(); ++e) {
                const expert & x = layers[il].experts[e];
                if (x.state == ON_DISK && !x.device && x.chance > least_chance) {
                    ahead.push_back({ il, (int32_t) e });
                }
            }
            std::sort(ahead.begin() + first, ahead.end(), [&](const request & a, const request & b) { return layers[il].experts[a.e].chance > layers[il].experts[b.e].chance; });
        }
        cv.notify_all();
    }

    // starts the next copy for the device whose expert is here or does not come
    bool start_copy() {
        for (auto it = copies.begin(); it != copies.end(); ) {
            const layer & l = layers[it->l];
            expert      & x = layers[it->l].experts[it->e];
            if (x.state == ON_DISK && batch_done != nullptr && !it->copy->stays && make_room(it->l, it->e, false)) {
                load(it->l, it->e); // it is used more than others that are here
                return true;
            }
            if (x.state == WANTED && !x.urgent) {
                // its queue can be long, and the device does not wait for ever
                if (make_room(it->l, it->e, false)) {
                    load(it->l, it->e);
                    return true;
                }
                x.state = ON_DISK;
            }
            if (x.state == WANTED || x.state == LOADING) {
                ++it;
                continue;
            }
            const part p = *it;
            it = copies.erase(it);
            if (hold(l, p.e, *p.copy)) {
                continue;
            }
            const bool here = x.state == IN_RAM;
            stats.n_copy++;
            stats.n_direct += !here;
            p.copy->held = false;
            p.copy->up   = p.copy->stage + l.up.skew();
            p.copy->down = p.copy->stage + l.up.size_read() + l.down.skew();
            p.copy->left.store(l.up.n_parts + l.down.n_parts, std::memory_order_relaxed);
            add_parts({ p.l, p.e, here ? PART_COPY_UP   : PART_READ_UP,   0, p.copy }, l.up.n_parts);
            add_parts({ p.l, p.e, here ? PART_COPY_DOWN : PART_READ_DOWN, 0, p.copy }, l.down.n_parts);
            return true;
        }
        return false;
    }

    // the device reads the expert from the memory of the store, if it can
    bool hold(const layer & l, int32_t e, expert_copy & c) {
        const expert & x = l.experts[e];
        pool         & p = *l.mem;
        if (x.state != IN_RAM || !p.chunks[p.chunk_of[x.place]].pinned) {
            return false;
        }
        if (p.n_held >= p.n_places/2) {
            return false; // release() can come after the op that needs the places, so the threads of the store copy this one
        }
        p.n_held++;
        stats.n_copy++;
        stats.n_held++;
        c.held = true;
        c.up   = l.up_of(e);
        c.down = l.down_of(e);
        c.left.store(0, std::memory_order_release);
        return true;
    }

    // the experts whose uploads are done can leave again
    void drop_holds() {
        while (!holds.empty() && batch_done(batch_data, holds.front().batch)) {
            drop_user(layers[holds.front().l].experts[holds.front().e]);
            holds.pop_front();
        }
    }

    // the experts from the device that are there
    void take_arrivals() {
        while (!arrivals.empty() && batch_done(batch_data, arrivals.front().batch)) {
            const arrival a = arrivals.front();
            arrivals.pop_front();
            add_parts({ a.l, a.e, PART_BACK_DOWN, 0, a.copy }, layers[a.l].down.n_parts);
            cv.notify_all();
        }
    }

    // true if there is work for a thread
    bool find_part() {
        take_arrivals();
        if (!parts.empty()) {
            return true;
        }
        // the reads that an op waits for have the drive for themselves
        if (start_read(urgent) || start_copy() || (stats.n_wait == 0 && (start_ahead() || start_move() || start_read(later)))) {
            cv.notify_all();
            return true;
        }
        return false;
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
        auto & s = op_stats[n_tokens <= 8 ? 0 : 1];
        s.n_op++;
        s.n_use += n;
        int32_t n_wait = 0;
        for (int i = 0; i < n; ++i) {
            expert & x = l.experts[experts[i]];
            x.n_users++;
            stats.n_early_used += x.early;
            x.early = false;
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
                stats.i_wait  = n_tokens <= 8 ? 0 : 1;
            }
            stats.n_wait += n_wait;
            s.n_waited++;
            s.n_read += n_wait;
            cv.notify_all();
        }
        if (!path_log.empty()) {
            int32_t sum = 0;
            for (int i = 0; i < n; ++i) {
                sum += n_rows[i];
            }
            op_times.push_back({ l.il, n_tokens, n, n_wait, ggml_time_us(), 0, 0, sum });
        }
    }

    // an op does not need the expert any more
    void done(layer & l, int32_t e) {
        std::lock_guard<std::mutex> lock(mtx);
        drop_user(l.experts[e]);
        if (!op_times.empty()) {
            op_times.back().t_end = (int32_t) (ggml_time_us() - op_times.back().t_start);
        }
    }

    void count(layer & l, const int32_t * ids, size_t n_ids, int64_t n_tokens) {
        std::lock_guard<std::mutex> lock(mtx);
        l.counted = true;
        if (f_trace != nullptr && n_ids > 0) {
            trace(l.il, (int32_t) n_tokens, ids, n_ids);
        }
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
        add_rates(l, n_tokens);
        if (n_ids > 0) {
            turn(l, n_tokens);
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
            l.mem->n_twice--;
        } else if (x.state == ON_DISK && !there && std::isfinite(x.key)) {
            x.state = WANTED;
            later.push_back({ il, e });
            cv.notify_one();
        }
    }

    void copy(layer & l, int32_t e, expert_copy & c) {
        GGML_ASSERT((uintptr_t) c.stage % page == 0);
        std::lock_guard<std::mutex> lock(mtx);
        l.experts[e].n_users++;
        if (hold(l, e, c)) {
            return;
        }
        c.left.store(1, std::memory_order_relaxed);
        copies.push_back({ (int32_t) (&l - layers.data()), e, PART_COPY_UP, 0, &c });
        cv.notify_one();
    }

    bool take_back(layer & l, int32_t e, expert_copy & c) {
        const int32_t il = (int32_t) (&l - layers.data());
        std::lock_guard<std::mutex> lock(mtx);
        expert & x = l.experts[e];
        pool   & p = *l.mem;
        if (!x.device) {
            return false;
        }
        x.device = false;
        if (x.state == IN_RAM) {
            p.n_twice--;
            return false;
        }
        if (x.state != ON_DISK || !std::isfinite(x.key) || !make_room(il, e, false)) {
            return false; // it comes from the file already, or the experts that are here are used more
        }
        if (!p.chunks[p.chunk_of[p.free.back()]].pinned) {
            x.state = WANTED;
            later.push_back({ il, e });
            cv.notify_one();
            return false;
        }
        take_place(il, e, l.down.n_parts);
        n_back += l.down.n_parts;
        stats.n_back++;
        if (check) {
            came_back.push_back({ il, e });
        }
        c.up   = l.up_of(e);
        c.down = c.stage;
        c.left.store(l.down.n_parts, std::memory_order_relaxed);
        return true;
    }

    void arrives(layer & l, int32_t e, expert_copy & c, uint64_t batch) {
        std::lock_guard<std::mutex> lock(mtx);
        arrivals.push_back({ batch, (int32_t) (&l - layers.data()), e, &c });
        cv.notify_one();
    }

    void end_device() {
        std::unique_lock<std::mutex> lock(mtx);
        for (const auto & h : holds) {
            drop_user(layers[h.l].experts[h.e]);
        }
        holds.clear();
        while (n_back > 0) { // the stages go away after this
            take_arrivals();
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            lock.lock();
        }
        batch_done = nullptr;
    }

    void release(layer & l, int32_t e, uint64_t batch) {
        std::lock_guard<std::mutex> lock(mtx);
        l.mem->n_held--;
        if (batch == 0) {
            drop_user(l.experts[e]);
            return;
        }
        if (holds.size() >= 4096) {
            drop_holds(); // nobody else does it if there is a place for each expert
        }
        holds.push_back({ batch, (int32_t) (&l - layers.data()), e });
    }

    void fill() {
        const size_t avail = llama_get_memory_available();
        std::lock_guard<std::mutex> lock(mtx);
        if (budget == 0) {
            const int64_t t_start = ggml_time_us();
            make_pools(keep > 0 ? std::min(budget_max, avail > keep ? avail - keep : 0) : budget_max);
            LLAMA_LOG_INFO("%s: %.1f GiB in %zu pools%s after %.2f s\n", __func__, budget/1024.0/1024.0/1024.0, pools.size(), pin != nullptr ? ", the device can read them," : "", (ggml_time_us() - t_start)*1e-6);
        }
        for (const pool & p : pools) {
            want_most_used(p.layers, p.free.size());
        }
        std::stable_sort(later.begin(), later.end(), [&](const request & a, const request & b) { return layers[a.l].value(a.e) > layers[b.l].value(b.e); });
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
                uses[e] = half_lives[0] > 0.0f ? (float) (l.slow[e]*half_life/std::log(2.0)) : (float) std::exp2(l.experts[e].key - l.time);
            }
            ok = ok && fwrite(&l.il, sizeof(l.il), 1, f) == 1 && fwrite(uses.data(), sizeof(float), uses.size(), f) == uses.size();
        }
        ok = fclose(f) == 0 && ok;
        if (!ok || rename(tmp.c_str(), path_heat.c_str()) != 0) {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path_heat.c_str());
        }
    }

    void save_log() const {
        FILE * f = path_log.empty() ? nullptr : fopen(path_log.c_str(), "w");
        if (f == nullptr) {
            return;
        }
        for (const auto & o : op_times) {
            fprintf(f, "%d %d %d %d %" PRId64 " %d %d %d\n", o.il, o.n_tokens, o.n, o.n_wait, o.t_start, o.t_ready, o.t_end, o.n_rows);
        }
        fclose(f);
    }

    layer & get(int32_t il) {
        GGML_ASSERT(il >= 0 && il < (int32_t) layer_of.size() && layer_of[il] >= 0);
        return layers[layer_of[il]];
    }
};

llama_moe_store::llama_moe_store(std::unique_ptr<impl> pimpl) : pimpl(std::move(pimpl)) {}
llama_moe_store::~llama_moe_store() = default;

size_t llama_moe_store::max_size() {
    return (size_t) std::max<int64_t>(0, env_int("TIGWELD_MOE_STORE_MIB", 0))*1024*1024;
}

bool llama_moe_store::enabled() {
    return max_size() > 0;
}

std::unique_ptr<llama_moe_store> llama_moe_store::create(const llama_model & model) {
    if (!enabled() || model.no_alloc()) {
        return nullptr;
    }
    auto pimpl = std::make_unique<impl>();
    if (!pimpl->init(model, max_size())) {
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

void llama_moe_store::set_tokens_after(int32_t n) {
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    pimpl->n_after = n;
}

void llama_moe_store::trace(int32_t type, const int32_t * tokens, size_t n) const {
    if (pimpl->f_trace != nullptr && tokens != nullptr) {
        std::lock_guard<std::mutex> lock(pimpl->mtx);
        pimpl->trace(-1, type, tokens, n);
    }
}

bool llama_moe_store::waits_for_device() const {
    return pimpl->waits_for_device();
}

void llama_moe_store::graph_begin() {
    pimpl->graph_begin();
}

bool llama_moe_store::graph_end(bool done) {
    return pimpl->graph_end(done);
}

void llama_moe_store::give_back(size_t size, size_t reserve) {
    pimpl->give_back(size, reserve);
}

size_t llama_moe_store::spare() const {
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    return pimpl->spare();
}

void llama_moe_store::get_late(int64_t & n, int64_t & t) const {
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    n = pimpl->op_stats[0].n_read;
    t = pimpl->op_stats[0].t_wait;
}

std::vector<float> llama_moe_store::rates(int32_t il) const {
    const auto & l = pimpl->get(il);
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    std::vector<float> res;
    for (const auto & x : l.experts) {
        res.push_back(pimpl->rate_of(l, x));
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

void llama_moe_store::copy(int32_t il, int32_t e, expert_copy & c) {
    pimpl->copy(pimpl->get(il), e, c);
}

void llama_moe_store::release(int32_t il, int32_t e, uint64_t batch) {
    pimpl->release(pimpl->get(il), e, batch);
}

void llama_moe_store::set_device(const device_functions & f) {
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    pimpl->pin        = f.pin;
    pimpl->unpin      = f.unpin;
    pimpl->batch_done = f.batch_done;
    pimpl->batch_data = f.data;
}

void llama_moe_store::end_device() {
    pimpl->end_device();
}

bool llama_moe_store::take_back(int32_t il, int32_t e, expert_copy & c) {
    return pimpl->take_back(pimpl->get(il), e, c);
}

void llama_moe_store::compare(int32_t il, int32_t e, const void * up, const void * down, std::vector<int32_t> & bad_up, std::vector<int32_t> & bad_down) const {
    pimpl->compare(pimpl->get(il), e, (const uint8_t *) up, (const uint8_t *) down, bad_up, bad_down);
}

void llama_moe_store::arrives(int32_t il, int32_t e, expert_copy & c, uint64_t batch) {
    pimpl->arrives(pimpl->get(il), e, c, batch);
}

std::vector<uint8_t> llama_moe_store::in_memory(int32_t il) const {
    const auto & l = pimpl->get(il);
    std::lock_guard<std::mutex> lock(pimpl->mtx);
    std::vector<uint8_t> res;
    for (const auto & x : l.experts) {
        res.push_back(x.state == impl::IN_RAM);
    }
    return res;
}

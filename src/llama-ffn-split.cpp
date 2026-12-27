#include "llama-ffn-split.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>

// the device computes larger batches with uploaded weights, see GGML_OP_OFFLOAD_MIN_BATCH
static constexpr int64_t MAX_CPU_TOKENS = 31;

// neurons are moved in steps of this size, the device keeps at least MIN_DEV: its fast kernels need some rows
static constexpr int64_t STEP    = 512;
static constexpr int64_t MIN_DEV = 2048;
static constexpr int64_t MIN_EXT = 4096; // also of the device part in a layer with an extra part

static constexpr int RING_SLOTS  = 2;
static constexpr int RING_LEVELS = 17; // rings for 0, 6.25, .. 100% of the cells

namespace {

template <typename F>
void parallel_for(int n, F f) {
    std::atomic<int> next{0};
    const auto run = [&] {
        for (int i; (i = next.fetch_add(1)) < n;) {
            f(i);
        }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < std::min(n, (int) std::thread::hardware_concurrency()/2); ++i) {
        threads.emplace_back(run);
    }
    run();
    for (auto & t : threads) {
        t.join();
    }
}

// "5" or "4:2,5:3,8:1": numbers with their weights. The sum of the weights is 1 after this
std::vector<std::pair<double, double>> get_weighted(const char * name) {
    std::vector<std::pair<double, double>> res;
    double sum = 0.0;
    for (const char * s = getenv(name); s != nullptr && *s != 0;) {
        const char * end = strchr(s, ',');
        const char * w   = strchr(s, ':');
        res.push_back({ atof(s), w != nullptr && (end == nullptr || w < end) ? atof(w + 1) : 1.0 });
        if (!(res.back().first >= 0.0) || !(res.back().second >= 0.0)) {
            throw std::runtime_error(format("%s is not valid", name));
        }
        sum += res.back().second;
        s = end != nullptr ? end + 1 : nullptr;
    }
    if (!res.empty() && sum <= 0.0) {
        throw std::runtime_error(format("%s is not valid", name));
    }
    for (auto & x : res) {
        x.second /= sum;
    }
    return res;
}

// finds the layout with the shortest step for a few tokens, the times are from an RTX 2070 (PCIe 3.0) and a Ryzen 3900X
struct planner {
    static constexpr int MAX_ROWS = 8;
    static constexpr int VERSION  = 1; // of the search, for the plans in a file

    // the times for a number of tokens
    struct times {
        std::vector<double> dev; // of n steps on the device, ns
        double cpu = 0.0;        // of a step on the CPU, ns
    };
    struct layer {
        times  t[MAX_ROWS];
        double size; // bytes of a step on the device
        bool   swa;
    };
    // in steps
    struct layout {
        std::vector<int> dev;
        std::vector<int> ring;
        std::vector<int> extra;
        std::vector<int> region;
    };

    static constexpr double SPEED_PCIE = 12.8;
    static constexpr double SHARED     = 0.85;   // the speed of the CPU while the device reads the host memory
    static constexpr double T_ATTN     = 0.34e6; // ns, with the copy to the host
    static constexpr double T_CELL     = 6.5;    // per cell of a layer without SWA
    static constexpr double T_BACK     = 0.035e6;
    static constexpr double T_REST     = 9.6e6;  // of a step, after the last layer

    int n_steps = 0;
    int n_slots = 0;
    bool ring   = false;
    double budget  = 0.0;
    double n_cells = 0.0;
    double min_slot = 0.0;
    std::vector<layer>  layers;
    std::vector<double> regions;
    std::vector<bool>   shrinks; // with the cells in use
    double weights[MAX_ROWS] = {}; // how often a step has this number of tokens
    std::vector<std::pair<double, double>> fills = {{ 0.0, 0.5 }, { 0.5, 0.5 }}; // the part of the cells in use, and how often

    // the times of 1..8 tokens relative to 5
    static double scale_wave(int rows) {
        static const double v[MAX_ROWS] = { 0.60, 0.657, 0.775, 0.851, 1.0, 1.052, 1.128, 1.190 };
        return v[rows - 1];
    }
    static double scale_cols(int rows) {
        static const double v[MAX_ROWS] = { 0.59, 0.646, 0.762, 0.821, 1.0, 1.053, 1.120, 1.172 };
        return v[rows - 1];
    }
    static double scale_cpu(int rows) {
        static const double v[MAX_ROWS] = { 0.83, 0.850, 0.900, 0.950, 1.0, 1.150, 1.290, 1.460 };
        return v[rows - 1];
    }
    static double scale_attn(int rows) {
        static const double v[MAX_ROWS] = { 0.90, 0.907, 0.907, 0.918, 1.0, 1.040, 1.085, 1.133 };
        return v[rows - 1];
    }

    // gate and up: the device has 36 units, each one takes 64 rows at a time, so the time grows in steps of 36*64 rows
    static double time_wave(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_0:    return 17.1e3;
            case GGML_TYPE_IQ1_S:   return 19.7e3;
            case GGML_TYPE_IQ1_M:   return 21.3e3;
            case GGML_TYPE_IQ2_XXS: return 22.7e3;
            case GGML_TYPE_IQ2_XS:  return 23.5e3;
            case GGML_TYPE_IQ2_S:   return 24.2e3;
            case GGML_TYPE_IQ3_XXS: return 24.7e3;
            case GGML_TYPE_IQ3_S:   return 25.5e3;
            case GGML_TYPE_Q2_K:    return 27.0e3;
            default:                return 27.9e3;
        }
    }

    // down: for 64 columns
    static double time_cols(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_0:    return 0.40e3;
            case GGML_TYPE_IQ1_S:   return 0.49e3;
            case GGML_TYPE_IQ1_M:   return 0.53e3;
            case GGML_TYPE_IQ2_XXS: return 0.62e3;
            case GGML_TYPE_IQ2_XS:  return 0.67e3;
            case GGML_TYPE_IQ2_S:   return 0.70e3;
            case GGML_TYPE_IQ3_XXS: return 0.74e3;
            case GGML_TYPE_IQ3_S:   return 0.76e3;
            case GGML_TYPE_Q2_K:    return 0.70e3;
            default:                return 0.90e3;
        }
    }

    static double time_parts(ggml_type gate, ggml_type up, ggml_type down, int n, int rows) {
        const int blocks = (int) (n*STEP/64);
        return n == 0 ? 0.0 : 43e3 + (blocks + 35)/36*(time_wave(gate) + time_wave(up))*scale_wave(rows) + blocks*time_cols(down)*scale_cols(rows);
    }

    // of the packed weights, GB/s
    static double speed_cpu(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_K: return 36.0;
            case GGML_TYPE_Q3_K: return 44.0;
            default:             return 53.0;
        }
    }

    double slot(const layout & p) const {
        double res = min_slot;
        for (size_t i = 0; i < layers.size(); ++i) {
            res = std::max(res, p.ring[i]*layers[i].size);
        }
        return res;
    }

    double memory(const layout & p) const {
        double res = n_slots*slot(p);
        for (size_t i = 0; i < layers.size(); ++i) {
            res += p.dev[i]*layers[i].size;
        }
        return res;
    }

    // what is left of the extra part
    int extra(const layout & p, int i, double fill) const {
        if (p.extra[i] == 0) {
            return 0;
        }
        const int r = p.region[i];
        const int n = std::min(p.extra[i], (int) (regions[r]*(shrinks[r] ? 1.0 - fill : 1.0)/layers[i].size));
        return n*STEP < MIN_EXT ? 0 : n;
    }

    // the time of a step, fill: the part of the regions that is in use
    double time(const layout & p, double fill, int rows) const {
        const double t_attn = T_ATTN*scale_attn(rows);
        const int n_layer = (int) layers.size();
        thread_local std::vector<int>    users;
        thread_local std::vector<double> loaded;
        thread_local std::vector<std::pair<double, double>> copies;
        users.clear();
        for (int i = 0; i < n_layer; ++i) {
            if (p.ring[i] > 0) {
                users.push_back(i);
            }
        }
        const int n_users = (int) users.size();
        loaded.assign(n_users, 0.0);
        copies.clear();
        size_t first_copy = 0;
        double t = 0.0;
        double res = 0.0;
        // the second step starts with the slots that the first one filled
        for (int pass = 0; pass < 2; ++pass) {
            const double t_begin = t;
            int k = 0;
            for (int i = 0; i < n_layer; ++i) {
                const layer & l = layers[i];
                const times & lt = l.t[rows - 1];
                const int n_extra  = extra(p, i, fill);
                const double start = t + t_attn + (l.swa ? 0.0 : fill*n_cells*T_CELL);
                double t_dev = start + lt.dev[p.dev[i]] + lt.dev[n_extra];
                if (p.ring[i] > 0) {
                    t_dev = std::max(t_dev, loaded[k]) + lt.dev[p.ring[i]];
                    const int next = (k + n_slots) % n_users;
                    const double begin = std::max(t_dev, copies.empty() ? 0.0 : copies.back().second);
                    loaded[next] = begin + p.ring[users[next]]*layers[users[next]].size/SPEED_PCIE;
                    copies.push_back({ begin, loaded[next] });
                    k++;
                }
                const int n_cpu = n_steps - p.dev[i] - p.ring[i] - n_extra;
                double t_cpu = start;
                if (n_cpu > 0) {
                    double work = n_cpu*lt.cpu;
                    while (first_copy < copies.size() && copies[first_copy].second <= start) {
                        first_copy++;
                    }
                    for (size_t c = first_copy; c < copies.size() && work > 0.0; ++c) {
                        const double begin = std::max(t_cpu, copies[c].first);
                        if (work <= begin - t_cpu) {
                            break;
                        }
                        work -= begin - t_cpu;
                        const double part = std::min(work, (copies[c].second - begin)*SHARED);
                        t_cpu = begin + part/SHARED;
                        work -= part;
                    }
                    t_cpu += work + T_BACK;
                }
                t = std::max(t_dev, t_cpu);
            }
            t += T_REST;
            res = t - t_begin;
        }
        return res;
    }

    // the mean over the numbers of tokens
    double time(const layout & p, double fill) const {
        double res = 0.0;
        for (int i = 0; i < MAX_ROWS; ++i) {
            if (weights[i] > 0.0) {
                res += weights[i]*time(p, fill, i + 1);
            }
        }
        return res;
    }

    bool valid(const layout & p, int i) const {
        const int dev = p.dev[i], ring_ = p.ring[i], extra = p.extra[i];
        if (dev == n_steps) {
            return ring_ == 0 && extra == 0;
        }
        return dev*STEP >= MIN_DEV && dev + ring_ + extra < n_steps &&
            (ring_ == 0 || (ring && ring_*STEP >= MIN_EXT)) &&
            (p.region[i] < 0 ? extra == 0 : extra == 0 || (extra*STEP >= MIN_EXT && dev*STEP >= MIN_EXT && extra*layers[i].size <= regions[p.region[i]]));
    }

    bool valid_ring(const layout & p, int i, double fill, double max_slot) const {
        const int n = p.ring[i];
        return n == 0 || (ring && n*STEP >= MIN_EXT && n*layers[i].size <= max_slot && p.dev[i] + n + extra(p, i, fill) < n_steps);
    }

    double cost(const layout & p) const {
        if (regions.empty()) {
            return time(p, 0.0);
        }
        double res = 0.0;
        for (const auto & x : fills) {
            res += x.second*time(p, x.first);
        }
        return res;
    }

    // the best of some searches, always with the same result
    layout find() const {
        constexpr int N = 12;
        std::vector<layout> res(N);
        parallel_for(N, [&](int i) { res[i] = find(2*i + 1); });
        return *std::min_element(res.begin(), res.end(), [&](const layout & a, const layout & b) { return cost(a) < cost(b); });
    }

    // simulated annealing
    layout find(uint64_t seed) const {
        const int n_layer = (int) layers.size();
        layout p;
        p.dev   .assign(n_layer, 0);
        p.ring  .assign(n_layer, 0);
        p.extra .assign(n_layer, 0);
        p.region.assign(n_layer, -1);
        for (size_t i = 0; i < std::min<size_t>(regions.size(), n_layer); ++i) {
            p.region[i*n_layer/std::min<size_t>(regions.size(), n_layer)] = (int) i;
        }
        p.dev.assign(n_layer, (int) (MIN_DEV/STEP));
        for (int i = 0; i < n_layer; ++i) {
            layout q = p;
            q.dev[i] = (int) (MIN_EXT/STEP);
            if (memory(q) <= budget) {
                p = q;
            }
        }
        for (int i = 0; i < n_layer; ++i) {
            if (p.region[i] >= 0) {
                layout q = p;
                q.extra[i] = std::min(n_steps - q.dev[i] - 1, (int) (regions[p.region[i]]/layers[i].size));
                if (valid(q, i)) {
                    p = q;
                }
            }
        }
        for (bool more = true; more;) {
            more = false;
            for (int i = 0; i < n_layer; ++i) {
                layout q = p;
                q.dev[i]++;
                if (valid(q, i) && memory(q) <= budget) {
                    p = q;
                    more = true;
                }
            }
        }

        uint64_t state = seed;
        const auto rnd = [&](int n) {
            state = state*6364136223846793005ull + 1442695040888963407ull;
            return (int) ((state >> 33) % n);
        };
        layout best = p;
        double cost_p    = cost(p);
        double cost_best = cost_p;
        constexpr int N = 200000;
        layout q = p;
        for (int it = 0; it < N; ++it) {
            const double temp = 0.6e6*std::pow(0.004, (double) it/N);
            const int i = rnd(n_layer);
            const int j = rnd(n_layer);
            switch (rnd(5)) {
                case 0: {
                    const int n = 1 + rnd(3);
                    q.dev[i] += n;
                    q.dev[j] -= n;
                } break;
                case 1: {
                    std::swap(q.dev[i],    q.dev[j]);
                    std::swap(q.extra[i],  q.extra[j]);
                    std::swap(q.region[i], q.region[j]);
                    for (int x : { i, j }) {
                        if (q.region[x] >= 0) {
                            q.extra[x] = std::min(q.extra[x], (int) (regions[q.region[x]]/layers[x].size));
                        }
                    }
                } break;
                case 2: {
                    const int n = 1 + rnd(2);
                    q.ring[i] += rnd(2) ? n : -n;
                    if (q.ring[i]*STEP < MIN_EXT) {
                        q.ring[i] = p.ring[i] > 0 ? 0 : (int) (MIN_EXT/STEP);
                    }
                } break;
                case 3: {
                    q.dev[i] += rnd(2) ? 1 : -1;
                } break;
                case 4: {
                    if (q.region[i] >= 0) {
                        q.extra[i] += rnd(5) - 2;
                        if (q.extra[i]*STEP < MIN_EXT) {
                            q.extra[i] = p.extra[i] > 0 ? 0 : (int) (MIN_EXT/STEP);
                        }
                    } else {
                        std::swap(q.ring[i], q.ring[j]);
                    }
                } break;
            }
            bool ok = valid(q, i) && valid(q, j) && memory(q) <= budget;
            if (ok) {
                const double c = cost(q);
                ok = c < cost_p || std::exp((cost_p - c)/temp)*1e6 > rnd(1000000);
                if (ok) {
                    cost_p = c;
                }
            }
            for (int x : { i, j }) {
                layout & from = ok ? q : p;
                layout & to   = ok ? p : q;
                to.dev[x]    = from.dev[x];
                to.ring[x]   = from.ring[x];
                to.extra[x]  = from.extra[x];
                to.region[x] = from.region[x];
            }
            if (ok && cost_p < cost_best) {
                cost_best = cost_p;
                best      = p;
            }
        }
        return best;
    }

    // the part of the cells in use for ring i of n
    static double get_fill(size_t i, size_t n) {
        return n > 1 ? (double) i/(n - 1) : 0.0;
    }

    // of all that a search depends on
    uint64_t hash() const {
        uint64_t res = 14695981039346656037ull;
        const auto add = [&](std::initializer_list<double> values) {
            for (double x : values) {
                uint8_t bytes[sizeof(x)];
                memcpy(bytes, &x, sizeof(x));
                for (uint8_t b : bytes) {
                    res = (res ^ b)*1099511628211ull;
                }
            }
        };
        add({ (double) VERSION, (double) RING_LEVELS, (double) STEP, (double) MIN_DEV, (double) MIN_EXT, SPEED_PCIE, SHARED, T_ATTN, T_CELL, T_BACK, T_REST });
        add({ (double) n_steps, (double) n_slots, (double) ring, budget, n_cells, min_slot });
        for (const layer & l : layers) {
            add({ l.size, (double) l.swa });
            for (const times & t : l.t) {
                add({ t.cpu });
                for (double x : t.dev) {
                    add({ x });
                }
            }
        }
        for (int i = 0; i < MAX_ROWS; ++i) {
            add({ weights[i], scale_attn(i + 1) });
        }
        for (size_t i = 0; i < regions.size(); ++i) {
            add({ regions[i], (double) shrinks[i] });
        }
        for (const auto & x : fills) {
            add({ x.first, x.second });
        }
        return res;
    }

    // a file has the plans of some inputs: "plan <hash> <layers> <rings>", then a line for each layer: dev extra region ring..
    std::vector<layout> read(const std::string & path, size_t n_rings) const {
        std::ifstream file(path);
        const std::string head = format("plan %016llx %zu %zu", (unsigned long long) hash(), layers.size(), n_rings);
        for (std::string line; std::getline(file, line);) {
            if (line != head) {
                continue;
            }
            layout p;
            std::vector<std::vector<int>> rings(n_rings);
            for (size_t i = 0; i < layers.size(); ++i) {
                for (auto * v : { &p.dev, &p.extra, &p.region }) {
                    file >> v->emplace_back();
                }
                for (auto & v : rings) {
                    file >> v.emplace_back();
                }
            }
            p.ring.assign(layers.size(), 0);
            bool ok = !file.fail();
            std::set<int> used;
            for (int i = 0; ok && i < (int) layers.size(); ++i) {
                ok = p.region[i] < (int) regions.size() && valid(p, i) && (p.region[i] < 0 || used.insert(p.region[i]).second);
            }
            std::vector<layout> res(n_rings, p);
            for (size_t k = 0; ok && k < n_rings; ++k) {
                res[k].ring = rings[k];
                ok = memory(res[k]) <= budget;
                for (int i = 0; ok && i < (int) layers.size(); ++i) {
                    ok = valid_ring(res[k], i, get_fill(k, n_rings), budget);
                }
            }
            if (ok) {
                return res;
            }
            LLAMA_LOG_WARN("%s: a plan in %s is not valid\n", __func__, path.c_str());
        }
        return {};
    }

    void write(const std::string & path, const std::vector<layout> & plan) const {
        std::ofstream file(path, std::ios::app);
        file << format("plan %016llx %zu %zu\n", (unsigned long long) hash(), layers.size(), plan.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            file << plan[0].dev[i] << " " << plan[0].extra[i] << " " << plan[0].region[i];
            for (const layout & q : plan) {
                file << " " << q.ring[i];
            }
            file << "\n";
        }
        file.flush();
        if (!file) {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path.c_str());
        }
    }

    // the best layout with n rings, for no cells in use to all of them
    std::vector<layout> find_all(size_t n_rings) const {
        const layout p = find();
        std::vector<layout> res(n_rings, p);
        if (ring) {
            parallel_for((int) n_rings, [&](int i) { res[i].ring = find_ring(p, get_fill(i, n_rings)); });
        }
        return res;
    }

    // the best ring for a fill, the rest stays
    std::vector<int> find_ring(layout p, double fill) const {
        const int    n_layer  = (int) layers.size();
        const double max_slot = slot(p);
        std::vector<int> best = p.ring;
        double cost_p    = time(p, fill);
        double cost_best = cost_p;
        uint64_t state = 1;
        const auto rnd = [&](int n) {
            state = state*6364136223846793005ull + 1442695040888963407ull;
            return (int) ((state >> 33) % n);
        };
        constexpr int N = 300000;
        for (int it = 0; it < N; ++it) {
            const double temp = 0.6e6*std::pow(0.004, (double) it/N);
            const int i = rnd(n_layer);
            const int j = rnd(n_layer);
            const int old_i = p.ring[i];
            const int old_j = p.ring[j];
            if (rnd(2)) {
                p.ring[i] += (1 + rnd(2))*(rnd(2) ? 1 : -1);
                if (p.ring[i]*STEP < MIN_EXT) {
                    p.ring[i] = old_i > 0 ? 0 : (int) (MIN_EXT/STEP);
                }
            } else {
                std::swap(p.ring[i], p.ring[j]);
            }
            if (valid_ring(p, i, fill, max_slot) && valid_ring(p, j, fill, max_slot)) {
                const double c = time(p, fill);
                if (c < cost_p || std::exp((cost_p - c)/temp)*1e6 > rnd(1000000)) {
                    cost_p = c;
                    if (c < cost_best) {
                        cost_best = c;
                        best      = p.ring;
                    }
                    continue;
                }
            }
            p.ring[i] = old_i;
            p.ring[j] = old_j;
        }
        return best;
    }
};

} // namespace

std::unique_ptr<llama_ffn_split> llama_ffn_split::create(const llama_model & model) {
    const char * env = getenv("TIGWELD_FFN_CPU_MIB");
    if (env == nullptr || atof(env) <= 0) {
        return nullptr;
    }
    std::unique_ptr<llama_ffn_split> res(new llama_ffn_split(model, atof(env)*1024*1024));
    const char * env_lend = getenv("TIGWELD_FFN_LEND");
    if (env_lend == nullptr || atoi(env_lend) <= 0) {
        res->load({});
    }
    return res;
}

llama_ffn_split::llama_ffn_split(const llama_model & model, double target) : model(model), target(target) {
    const int n_layer = (int) model.hparams.n_layer();
    n_ff = model.layers[0].ffn_gate->ne[1];
    work.reset(ggml_cpu_ffn_work_new());
    layers.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                throw std::runtime_error(format("%s: the FFN weights of layer %d are not in host memory", __func__, il));
            }
            if (!ggml_cpu_ffn_supported(t->type)) {
                throw std::runtime_error(format("%s: type %s is not supported", __func__, ggml_type_name(t->type)));
            }
            layers[il].step_bytes += ggml_row_size(t->type, t->ne[0]*t->ne[1]/n_ff*STEP);
        }
        if (l.ffn_gate->ne[1] != n_ff || l.ffn_down->ne[0] != n_ff || n_ff % STEP != 0) {
            throw std::runtime_error(format("%s: the FFN of layer %d has another size", __func__, il));
        }
    }
}

void llama_ffn_split::make(part & p, ggml_context * ctx, int il, int64_t n, const char * suffix) const {
    const auto & l = model.layers[il];
    p.gate = ggml_new_tensor_2d(ctx, l.ffn_gate->type, l.ffn_gate->ne[0], n);
    p.up   = ggml_new_tensor_2d(ctx, l.ffn_up  ->type, l.ffn_up  ->ne[0], n);
    p.down = ggml_new_tensor_2d(ctx, l.ffn_down->type, n, l.ffn_down->ne[1]);
    ggml_format_name(p.gate, "%s.%s", l.ffn_gate->name, suffix);
    ggml_format_name(p.up,   "%s.%s", l.ffn_up  ->name, suffix);
    ggml_format_name(p.down, "%s.%s", l.ffn_down->name, suffix);
}

static void copy_rows(void * dst, const ggml_tensor * t, const char * data, size_t stride) {
    if (stride == t->nb[1]) {
        memcpy(dst, data, ggml_nbytes(t));
        return;
    }
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        memcpy((char *) dst + i*t->nb[1], data + i*stride, t->nb[1]);
    }
}

// the neurons from first on
void llama_ffn_split::pack(const part & p, int il, int64_t first, const std::function<void(ggml_tensor * t, const char * data, size_t stride)> & set) const {
    const auto & l = model.layers[il];
    const auto & r = layers[il];
    // the pages of the file may be gone, the pinned memory has the neurons after dev
    const char * gate = r.pinned[0] ? r.pinned[0] - r.n_dev*l.ffn_gate->nb[1] : (const char *) l.ffn_gate->data;
    const char * up   = r.pinned[1] ? r.pinned[1] - r.n_dev*l.ffn_up  ->nb[1] : (const char *) l.ffn_up  ->data;
    const char * down = r.pinned[2] ? r.pinned[2]                             : (const char *) l.ffn_down->data;
    const size_t row  = r.pinned[2] ? r.large.down->nb[1]                     : l.ffn_down->nb[1];
    down += ggml_row_size(l.ffn_down->type, r.pinned[2] ? first - r.n_dev : first);
    set(p.gate, gate + first*l.ffn_gate->nb[1], l.ffn_gate->nb[1]);
    set(p.up,   up   + first*l.ffn_up  ->nb[1], l.ffn_up  ->nb[1]);
    set(p.down, down, row);
}

void llama_ffn_split::upload(const part & p, int il, int64_t first) const {
    const bool pinned = layers[il].pinned[2] != nullptr;
    pack(p, il, first, [&](ggml_tensor * t, const char * data, size_t stride) {
        if (stride == t->nb[1]) {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        } else if (pinned) {
            ggml_backend_tensor_set_2d(t, data, 0, t->nb[1], t->ne[1], t->nb[1], stride);
        } else {
            std::vector<char> tmp(ggml_nbytes(t));
            copy_rows(tmp.data(), t, data, stride);
            ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
        }
    });
}

void llama_ffn_split::load_ring() {
    if (rings.empty()) {
        return;
    }
    const auto down_size = [&](int il, int64_t n) {
        const ggml_tensor * t = model.layers[il].ffn_down;
        return GGML_PAD(ggml_row_size(t->type, n)*t->ne[1], 128);
    };
    size_t max_down = 0;
    size_t total    = 0;
    for (const auto & n_ring : rings) {
        size_t size = 0;
        for (int il = 0; il < (int) layers.size(); ++il) {
            slot  = std::max(slot, n_ring[il]/STEP*layers[il].step_bytes + 3*128);
            size += down_size(il, n_ring[il]);
        }
        max_down = std::max(max_down, size);
    }
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        if (!l.cpu) {
            continue;
        }
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        l.ctx_large.reset(ggml_init(params));
        make(l.large, l.ctx_large.get(), il, n_ff - l.n_dev, "large");
        for (const ggml_tensor * t : { l.large.gate, l.large.up, l.large.down }) {
            slot   = std::max(slot, ggml_nbytes(t));
            total += GGML_PAD(ggml_nbytes(t), 128);
        }
    }
    slot = GGML_PAD(slot, 4096);

    ggml_backend_dev_t dev = model.dev_layer(0);
    buf_ring = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), slot*RING_SLOTS);
    bufs.emplace_back(buf_ring);
    buf_host = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), total + max_down);
    bufs.emplace_back(buf_host);
    if (buf_ring == nullptr || buf_host == nullptr) {
        throw std::runtime_error(format("%s: no memory for the ring", __func__));
    }
    ggml_backend_buffer_set_usage(buf_ring, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    char * host = (char *) ggml_backend_buffer_get_base(buf_host);
    int n = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        if (!l.cpu) {
            continue;
        }
        std::vector<const char *> pinned;
        pack(l.large, il, l.n_dev, [&](ggml_tensor * t, const char * data, size_t stride) {
            ggml_backend_tensor_alloc(buf_ring, t, (char *) ggml_backend_buffer_get_base(buf_ring) + n++ % RING_SLOTS*slot);
            copy_rows(host, t, data, stride);
            pinned.push_back(host);
            host += GGML_PAD(ggml_nbytes(t), 128);
        });
        std::copy(pinned.begin(), pinned.end(), l.pinned);
    }
    host_down = host;
    LLAMA_LOG_INFO("%s: %.0f MiB of pinned memory, slots of %.1f MiB\n", __func__, (total + max_down)/1024.0/1024.0, slot/1024.0/1024.0);
    set_ring(0);
}

// set_extra must follow for all layers
void llama_ffn_split::set_ring(int id) {
    const int64_t t_start = ggml_time_us();
    ring_id = id;
    ring.reset(); // waits for its copies
    ring = { iface->init(model.dev_layer(0), RING_SLOTS), iface->free };

    char * host = host_down;
    size_t total = 0;
    int n_small = 0;
    int n_large = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        l.n_ring = rings[id][il];
        l.ring   = {};
        l.ctx_ring.reset();
        if (!l.cpu) {
            continue;
        }
        ggml_tensor * large[] = { l.large.gate, l.large.up, l.large.down };
        for (int i = 0; i < 3; ++i) {
            // only the batches with outputs have the last layer, so the first one is loaded before it
            iface->add(ring.get(), il + 1 < (int) layers.size() ? 1 : 2, n_large++ % RING_SLOTS, &large[i], (const void * const *) &l.pinned[i], 1);
        }
        if (l.n_ring == 0) {
            continue;
        }
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        l.ctx_ring.reset(ggml_init(params));
        make(l.ring, l.ctx_ring.get(), il, l.n_ring, "ring");
        const int i_slot = n_small++ % RING_SLOTS;
        size_t offs = i_slot*slot;
        ggml_tensor * ts [] = { l.ring.gate, l.ring.up, l.ring.down };
        const void  * src[] = { l.pinned[0], l.pinned[1], host };
        for (ggml_tensor * t : ts) {
            ggml_backend_tensor_alloc(buf_ring, t, (char *) ggml_backend_buffer_get_base(buf_ring) + offs);
            offs  += GGML_PAD(ggml_nbytes(t), 128);
            total += ggml_nbytes(t);
        }
        // the rows of gate and up are in place
        pack(l.ring, il, l.n_dev, [&](ggml_tensor * t, const char * data, size_t stride) {
            if (t == l.ring.down) {
                copy_rows(host, t, data, stride);
            }
        });
        host += GGML_PAD(ggml_nbytes(l.ring.down), 128);
        iface->add(ring.get(), 0, i_slot, ts, src, 3);
    }
    LLAMA_LOG_INFO("%s: ring %d: %d layers, %.0f MiB per step (%.0f ms)\n", __func__, id, n_small, total/1024.0/1024.0, (ggml_time_us() - t_start)/1e3);
}

void llama_ffn_split::load(const std::vector<region> & regions_all) {
    // TIGWELD_FFN_RING=1
    const char * env_ring = getenv("TIGWELD_FFN_RING");
    if (env_ring != nullptr && atoi(env_ring) > 0) {
        ggml_backend_dev_t dev = model.dev_layer(0);
        iface = (const ggml_backend_cuda_ring_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_ring_i");
        for (int il = 1; il < (int) layers.size(); ++il) {
            if (model.dev_layer(il) != dev) {
                iface = nullptr;
            }
        }
        if (iface == nullptr) {
            LLAMA_LOG_WARN("%s: no ring of weights on this device\n", __func__);
        }
    }

    // without the ring the large batches read the extra parts, so these cannot be in memory that a large batch writes to
    std::vector<region> regions;
    std::copy_if(regions_all.begin(), regions_all.end(), std::back_inserter(regions), [&](const region & r) { return r.row > 0 || iface != nullptr; });
    const char * env_tail = getenv("TIGWELD_FFN_TAIL_MIB");
    if (env_tail != nullptr && atoi(env_tail) > 0 && !regions.empty() && iface != nullptr) {
        const size_t size = (size_t) atoi(env_tail)*1024*1024;
        const int    n    = std::max<int>(1, (int) std::lround(size/(40.0*1024*1024)));
        ggml_init_params params = { n*ggml_tensor_overhead(), nullptr, true };
        ctx_tail.reset(ggml_init(params));
        for (int i = 0; i < n; ++i) {
            tail.push_back({ ggml_new_tensor_1d(ctx_tail.get(), GGML_TYPE_I8, size/n/4096*4096), 0 });
            tail_size += ggml_nbytes(tail.back().tensor);
        }
        regions.insert(regions.end(), tail.begin(), tail.end());
    }
    for (const region & r : regions) {
        any_tail = any_tail || r.row == 0;
    }

    planner pl;
    pl.n_steps = (int) (n_ff/STEP);
    pl.n_slots = RING_SLOTS;
    double size_all = 0.0;
    // TIGWELD_FFN_ROWS: the numbers of tokens per step to plan for, with their weights
    auto rows = get_weighted("TIGWELD_FFN_ROWS");
    if (rows.empty()) {
        rows = {{ 5, 1.0 }};
    }
    for (const auto & x : rows) {
        if (x.first < 1 || x.first > planner::MAX_ROWS) {
            throw std::runtime_error("TIGWELD_FFN_ROWS is not valid");
        }
        pl.weights[(int) x.first - 1] += x.second;
    }
    // TIGWELD_FFN_CPU_SPEED: in percent of the CPU that the times are from
    const char * env_speed = getenv("TIGWELD_FFN_CPU_SPEED");
    const double speed = env_speed != nullptr && atof(env_speed) > 0 ? atof(env_speed)/100.0 : 1.0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        planner::layer pl_l = {};
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            for (int k = 0; k < planner::MAX_ROWS; ++k) {
                pl_l.t[k].cpu += ggml_cpu_ffn_bytes(t->type, t->ne[0]*t->ne[1]/n_ff*STEP)/planner::speed_cpu(t->type)*planner::scale_cpu(k + 1)/speed;
            }
        }
        for (int k = 0; k < planner::MAX_ROWS; ++k) {
            for (int n = 0; n <= pl.n_steps; ++n) {
                pl_l.t[k].dev.push_back(planner::time_parts(l.ffn_gate->type, l.ffn_up->type, l.ffn_down->type, n, k + 1));
            }
        }
        pl_l.size = layers[il].step_bytes;
        pl_l.swa  = model.hparams.is_swa(il);
        pl.layers.push_back(pl_l);
        size_all += pl_l.size*pl.n_steps;
    }
    pl.budget = size_all - target;
    for (const region & r : regions) {
        pl.regions.push_back((double) ggml_nbytes(r.tensor));
        pl.shrinks.push_back(r.row > 0);
        if (r.row > 0) {
            n_cells = ggml_nbytes(r.tensor)/r.row;
        }
    }
    pl.n_cells = n_cells;
    pl.ring    = iface != nullptr;
    // TIGWELD_FFN_CELLS: the numbers of K/V cells in use to plan for, with their weights
    if (auto cells = get_weighted("TIGWELD_FFN_CELLS"); !cells.empty() && n_cells > 0) {
        for (auto & x : cells) {
            x.first = std::min(1.0, x.first/n_cells);
        }
        pl.fills = std::move(cells);
    }

    if (pl.ring) {
        for (const auto & l : model.layers) {
            for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
                pl.min_slot = std::max(pl.min_slot, (double) ggml_nbytes(t));
            }
        }
    }

    if (pl.n_slots*pl.min_slot + size_all/pl.n_steps*(MIN_DEV/STEP) > pl.budget) {
        throw std::runtime_error("TIGWELD_FFN_CPU_MIB is too large");
    }

    const int64_t t_start = ggml_time_us();
    // TIGWELD_FFN_PLAN=<file>: keeps the plans, a search takes some seconds
    const char * env_plan = getenv("TIGWELD_FFN_PLAN");
    const size_t n_rings = regions.empty() ? 1 : RING_LEVELS;
    std::vector<planner::layout> levels;
    if (env_plan != nullptr) {
        levels = pl.read(env_plan, n_rings);
    }
    const bool known = !levels.empty();
    if (!known) {
        levels = pl.find_all(n_rings);
        if (env_plan != nullptr) {
            pl.write(env_plan, levels);
        }
    }
    const planner::layout & p = levels[0]; // only the rings differ
    if (pl.ring) {
        for (const auto & q : levels) {
            rings.emplace_back();
            for (int n : q.ring) {
                rings.back().push_back(n*STEP);
            }
        }
    }
    std::string info;
    for (size_t i = 0; i < levels.size(); ++i) {
        info += format(" %.1f", pl.time(levels[i], planner::get_fill(i, n_rings))/1e6);
    }
    LLAMA_LOG_INFO("%s: planned%s ms per step, from an empty to a full context (%s, %.1f s)\n", __func__, info.c_str(), known ? env_plan : "new", (ggml_time_us() - t_start)/1e6);
    info.clear();
    for (int k = 1; k <= planner::MAX_ROWS; ++k) {
        info += format(" %.1f", pl.time(levels[0], 0.0, k)/1e6);
    }
    LLAMA_LOG_INFO("%s: 1 to %d tokens:%s ms\n", __func__, planner::MAX_ROWS, info.c_str());

    // one buffer per device: each buffer can waste some memory at its end
    std::map<ggml_backend_dev_t, ggml_context *> dev_ctxs;
    for (int il = 0; il < (int) layers.size(); ++il) {
        ggml_context *& ctx = dev_ctxs[model.dev_layer(il)];
        if (ctx == nullptr) {
            ggml_init_params params = { 3*layers.size()*ggml_tensor_overhead(), nullptr, true };
            ctxs.emplace_back(ggml_init(params));
            ctx = ctxs.back().get();
        }
        layers[il].n_dev = p.dev[il]*STEP;
        make(layers[il].dev, ctx, il, layers[il].n_dev, "dev");
    }
    for (const auto & [dev, ctx] : dev_ctxs) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
        if (buf == nullptr) {
            throw std::runtime_error(format("%s: no memory for the FFN weights on %s", __func__, ggml_backend_dev_name(dev)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);
    }

    size_t size_file   = 0;
    size_t size_packed = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        auto & r = layers[il];
        if (p.extra[il] > 0) {
            r.reg       = regions[p.region[il]];
            r.max_extra = p.extra[il]*STEP;
        }
        const int64_t n_cpu = n_ff - r.n_dev;
        upload(r.dev, il, 0);

        if (n_cpu > 0) {
            r.cpu.reset(ggml_cpu_ffn_new(l.ffn_gate, l.ffn_up, l.ffn_down, r.n_dev, n_cpu, work.get()));
            if (!r.cpu) {
                throw std::runtime_error(format("%s: no memory for the packed FFN of layer %d", __func__, il));
            }
            size_file   += n_cpu/STEP*r.step_bytes;
            size_packed += ggml_cpu_ffn_size(r.cpu.get());
        }
        LLAMA_LOG_DEBUG("%s: layer %2d: %5d of %5d neurons on the CPU, up to %5d of them in free K/V cells\n", __func__, il, (int) n_cpu, (int) n_ff, (int) r.max_extra);
    }
    load_ring();
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (layers[il].cpu) {
            set_extra(il, 0);
        }
    }
    // the order in which the CPU runs them, for TIGWELD_FFN_AHEAD
    ggml_cpu_ffn * last = nullptr;
    for (int pass = 0; pass < 2; ++pass) {
        for (auto & l : layers) {
            if (l.cpu) {
                if (last != nullptr) {
                    ggml_cpu_ffn_set_next(last, l.cpu.get());
                }
                last = l.cpu.get();
            }
        }
    }
    ready = true;
    LLAMA_LOG_INFO("%s: %.0f MiB of FFN weights on the CPU, %.0f MiB packed\n", __func__, size_file/1024.0/1024.0, size_packed/1024.0/1024.0);
}

void llama_ffn_split::lend(const std::vector<region> & regions, std::function<void()> sync) {
    GGML_ASSERT(!ready);
    this->sync = std::move(sync);

    load(regions);
}

void llama_ffn_split::set_extra(int il, int64_t n) {
    const auto & l = model.layers[il];
    layer & r = layers[il];
    const int64_t first  = r.n_dev + r.n_ring + n; // of the CPU
    GGML_ASSERT(first < n_ff);

    r.n_extra = n;
    r.extra = {};
    r.ctx_extra.reset();
    if (n > 0) {
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        r.ctx_extra.reset(ggml_init(params));
        make(r.extra, r.ctx_extra.get(), il, n, "extra");
        size_t offs = r.start;
        for (ggml_tensor * t : { r.extra.gate, r.extra.up, r.extra.down }) {
            if (r.reg.row == 0) {
                // the memory can change until the next graph, see use_tail
                t->buffer = r.reg.tensor->buffer;
                t->data   = (char *) r.reg.tensor->data + offs;
            } else {
                ggml_backend_tensor_alloc(r.reg.tensor->buffer, t, (char *) r.reg.tensor->data + offs);
            }
            offs += GGML_PAD(ggml_nbytes(t), 128);
        }
        if (r.reg.row == 0) {
            tail_dirty = true;
        } else {
            upload(r.extra, il, r.n_dev + r.n_ring);
        }
    }

    ggml_cpu_ffn_skip(r.cpu.get(), r.n_ring + n);
    if (r.large.gate != nullptr) {
        return;
    }
    // no copies: the pages of a mapped file stay free for others
    ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
    r.ctx_host.reset(ggml_init(params));
    const auto rows = [&](ggml_tensor * t) {
        ggml_tensor * v = ggml_view_2d(r.ctx_host.get(), t, t->ne[0], n_ff - first, t->nb[1], first*t->nb[1]);
        ggml_format_name(v, "%s.host", t->name);
        ggml_backend_view_init(v);
        return v;
    };
    r.host.gate = rows(l.ffn_gate);
    r.host.up   = rows(l.ffn_up);
    r.host.down = l.ffn_down;
}

void llama_ffn_split::use(uint32_t n_used, bool shrink) {
    bool synced = false;
    bool moved  = false;
    // the largest number is for a reserve, not for a chat
    if (rings.size() > 1 && n_used != UINT32_MAX) {
        const int n  = (int) rings.size() - 1;
        const int id = std::min(n, (int) std::lround((double) n_used/n_cells*n));
        if (id > ring_id || (shrink && id < ring_id)) {
            sync();
            synced = true;
            moved  = true;
            set_ring(id);
            for (int il = 0; il < (int) layers.size(); ++il) {
                if (layers[il].cpu && layers[il].max_extra == 0) {
                    set_extra(il, 0);
                }
            }
        }
    }
    size_t total = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        layer & r = layers[il];
        if (r.max_extra == 0) {
            continue;
        }
        const size_t size = ggml_nbytes(r.reg.tensor);
        const size_t used = std::min<uint64_t>(size, GGML_PAD((uint64_t) n_used*r.reg.row, 128)) + 3*128;
        int64_t n = std::min<int64_t>(r.max_extra, used < size ? (size - used)/r.step_bytes*STEP : 0);
        n = std::min(n, n_ff - r.n_dev - r.n_ring - STEP); // the CPU keeps some, so there is one kind of graph
        if (!shrink || r.reg.tensor->buffer == nullptr) {
            n = std::min(n, r.n_extra);
        }
        if (n < MIN_EXT) {
            n = 0;
        }
        if (n != r.n_extra || moved) {
            if (!synced) {
                sync();
                synced = true;
            }
            const size_t old_start = r.n_extra > 0 ? r.start : size;
            r.start = n > 0 ? (size - n/STEP*r.step_bytes - 3*128)/128*128 : size;
            if (r.start > old_start && r.reg.row > 0) {
                // cells must not hold NaN values, also if the mask hides them
                ggml_backend_tensor_memset(r.reg.tensor, 0, old_start, r.start - old_start);
            }
            set_extra(il, n);
        }
        total += r.n_extra/STEP*r.step_bytes;
    }
    if (synced) {
        LLAMA_LOG_INFO("%s: %u cells in use, %.0f MiB of FFN weights in the free cells\n", __func__, n_used, total/1024.0/1024.0);
    }
}

bool llama_ffn_split::use_tail(const ggml_gallocr_graph_range * range, int64_t n_tokens, bool dirty, const std::function<void()> & sync) {
    if (range == nullptr) {
        tail_dirty = true;
        return true;
    }
    const bool small = n_tokens > 0 && n_tokens <= MAX_CPU_TOKENS;
    tail_dirty = tail_dirty || dirty;
    if (tail_base != nullptr) {
        place_tail(*range);
    } else if (tail_size > 0 && small && (range->size >= range->used + tail_size + 128 || ++n_tail_wait > 64)) {
        // the first graphs can have a smaller buffer
        limit_tail(*range, n_tokens);
        place_tail(*range);
    }
    if (tail_base != nullptr && (char *) range->base + range->used > tail_base) {
        if (small) {
            LLAMA_LOG_ERROR("%s: a batch of %d tokens needs %.1f of the %.1f MiB of the compute buffer, the FFN weights need %.1f MiB\n", __func__,
                    (int) n_tokens, range->used/1024.0/1024.0, range->size/1024.0/1024.0, tail_size/1024.0/1024.0);
            this->sync();
            for (int il = 0; il < (int) layers.size(); ++il) {
                if (layers[il].n_extra > 0 && in_tail(layers[il])) {
                    set_extra(il, 0);
                }
            }
            limit_tail(*range, n_tokens);
            for (const region & t : tail) {
                t.tensor->buffer = nullptr;
            }
            tail_base = nullptr;
            return false;
        }
        tail_dirty = true;
    }
    if (!small || !tail_dirty) {
        return true;
    }
    const int64_t t_start = ggml_time_us();
    sync();
    for (int il = 0; il < (int) layers.size(); ++il) {
        const layer & l = layers[il];
        if (l.n_extra > 0 && l.reg.row == 0) {
            upload(l.extra, il, l.n_dev + l.n_ring);
        }
    }
    tail_dirty = false;
    LLAMA_LOG_DEBUG("%s: load %d of the weights in the memory of the large batches: %.1f ms\n", __func__, (int) ++n_tail_load, (ggml_time_us() - t_start)/1e3);
    return true;
}

bool llama_ffn_split::in_tail(const layer & l) const {
    return std::any_of(tail.begin(), tail.end(), [&](const region & t) { return t.tensor == l.reg.tensor; });
}

// the results of a small graph are in front of the weights: keep room for the largest one, this one can have fewer tokens
void llama_ffn_split::limit_tail(const ggml_gallocr_graph_range & range, int64_t n_tokens) {
    int64_t n_extra = 0;
    for (const layer & l : layers) {
        if (in_tail(l)) {
            n_extra = std::max(n_extra, l.max_extra);
        }
    }
    // this graph does not have the neurons in the tail yet: gate, up and their product
    const size_t need = (range.used/n_tokens + 3*sizeof(float)*n_extra)*MAX_CPU_TOKENS + 1024*1024;
    const size_t left = range.size - std::min(range.size, need);
    if (tail_size <= left) {
        return;
    }
    LLAMA_LOG_WARN("%s: %.1f of the %.1f MiB of the compute buffer are for batches of up to %d tokens, so only %.1f of %.1f MiB are for FFN weights\n", __func__,
            need/1024.0/1024.0, range.size/1024.0/1024.0, (int) MAX_CPU_TOKENS, left/1024.0/1024.0, tail_size/1024.0/1024.0);
    for (const region & t : tail) {
        const size_t size = ggml_nbytes(t.tensor);
        const size_t cut  = tail_size > left ? std::min(size, GGML_PAD(tail_size - left, 4096)) : 0;
        t.tensor->ne[0] = size - cut;
        t.tensor->nb[1] = t.tensor->nb[2] = t.tensor->nb[3] = size - cut;
        tail_size -= cut;
    }
}

void llama_ffn_split::place_tail(const ggml_gallocr_graph_range & range) {
    char * base = (char *) range.base + (range.size - std::min(range.size, tail_size))/128*128;
    if (base == tail_base && range.gen == tail_gen) {
        return;
    }
    size_t offs = 0;
    for (const region & t : tail) {
        t.tensor->buffer = range.buffer;
        t.tensor->data   = base + offs;
        offs += ggml_nbytes(t.tensor);
    }
    for (layer & l : layers) {
        if (l.n_extra > 0 && in_tail(l)) {
            size_t pos = l.start;
            for (ggml_tensor * t : { l.extra.gate, l.extra.up, l.extra.down }) {
                t->buffer = range.buffer;
                t->data   = (char *) l.reg.tensor->data + pos;
                pos += GGML_PAD(ggml_nbytes(t), 128);
            }
        }
    }
    LLAMA_LOG_INFO("%s: %.0f of the %.0f MiB of the compute buffer are for FFN weights\n", __func__, tail_size/1024.0/1024.0, range.size/1024.0/1024.0);
    tail_base  = base;
    tail_gen   = range.gen;
    tail_dirty = true;
}

void llama_ffn_split::detach() {
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (layers[il].max_extra > 0) {
            set_extra(il, 0);
            layers[il].max_extra = 0;
            layers[il].reg = {};
        }
    }
}

ggml_tensor * llama_ffn_split::build(const llm_graph_context & g, ggml_tensor * cur, int il) const {
    const layer & l = layers[il];

    const auto act = [&](const part & p) {
        ggml_tensor * up = ggml_mul_mat(g.ctx0, p.up, cur);
        g.cb(up, "ffn_up", il);
        ggml_tensor * gate = ggml_mul_mat(g.ctx0, p.gate, cur);
        g.cb(gate, "ffn_gate", il);
        ggml_tensor * res = ggml_swiglu_split(g.ctx0, gate, up);
        g.cb(res, "ffn_swiglu", il);
        // the order of the graph: gate, up
        ggml_build_forward_expand(g.gf, gate);
        ggml_build_forward_expand(g.gf, res);
        return std::make_pair(gate, res);
    };
    const auto down = [&](ggml_tensor * w, ggml_tensor * x) {
        ggml_tensor * res = ggml_mul_mat(g.ctx0, w, x);
        g.cb(res, "ffn_down", il);
        ggml_build_forward_expand(g.gf, res);
        return res;
    };

    ggml_build_forward_expand(g.gf, cur);
    // not cur->ne[1]: the last layer has only the rows of the outputs, but a large batch can write to the memory of the extra part
    if (g.n_tokens > MAX_CPU_TOKENS && l.cpu) {
        if (l.large.gate != nullptr) {
            // the part of the device comes second, so large.down has time to load
            ggml_tensor * x   = act(l.large).second;
            ggml_tensor * res = down(l.dev.down, act(l.dev).second);
            return ggml_add(g.ctx0, res, down(l.large.down, x));
        }
        // the columns of a part of ffn_down are not contiguous in the file, so upload all of it
        ggml_tensor * x = act(l.dev).second;
        if (l.n_extra > 0) {
            x = ggml_concat(g.ctx0, x, act(l.extra).second, 0);
        }
        return down(l.host.down, ggml_concat(g.ctx0, x, act(l.host).second, 0));
    }

    auto [first, x] = act(l.dev);
    ggml_tensor * res = down(l.dev.down, x);
    if (!l.cpu) {
        return res;
    }
    if (l.n_extra > 0) {
        res = ggml_add(g.ctx0, res, down(l.extra.down, act(l.extra).second));
        ggml_build_forward_expand(g.gf, res);
    }
    if (l.n_ring > 0) {
        res = ggml_add(g.ctx0, res, down(l.ring.down, act(l.ring).second));
        ggml_build_forward_expand(g.gf, res);
    }

    // the CPU split reads only the results of the split before this one, so it does not wait for the FFN of the device
    first->flags |= GGML_TENSOR_FLAG_SPLIT;
    ggml_tensor * args[] = { cur };
    ggml_tensor * other = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 1, ggml_cpu_ffn_compute, GGML_N_TASKS_MAX, l.cpu.get());
    g.cb(other, "ffn_cpu", il);
    ggml_backend_sched_set_tensor_backend(g.sched, other, g.backend_cpu);
    ggml_build_forward_expand(g.gf, other);
    return ggml_add(g.ctx0, res, other);
}

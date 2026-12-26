#include "llama-ffn-split.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// the device computes larger batches with uploaded weights, see GGML_OP_OFFLOAD_MIN_BATCH
static constexpr int64_t MAX_CPU_TOKENS = 31;

// neurons are moved in steps of this size, the device keeps at least MIN_DEV: its fast kernels need some rows
static constexpr int64_t STEP    = 512;
static constexpr int64_t MIN_DEV = 2048;
static constexpr int64_t MIN_EXT = 4096; // also of the device part in a layer with an extra part

static constexpr int RING_SLOTS  = 2;
static constexpr int RING_LEVELS = 5; // rings for 0, 25, .. 100% of the cells

namespace {

// finds the layout with the shortest step for a few tokens, the times are from an RTX 2070 (PCIe 3.0) and a Ryzen 3900X
struct planner {
    struct layer {
        double file[3];  // bytes of a step of gate, up and down
        double speed[3]; // of the device, GB/s
        double packed;   // bytes on the CPU
        double size;     // bytes on the device
        bool   swa;
    };
    // in steps
    struct layout {
        std::vector<int> dev;
        std::vector<int> ring;
        std::vector<int> extra;
        std::vector<int> region;
    };

    static constexpr double SPEED_CPU  = 60.0;
    static constexpr double SPEED_PCIE = 12.8;
    static constexpr double SHARED     = 0.83;   // the speed of the CPU while the device reads the host memory
    static constexpr double T_ATTN     = 0.47e6; // ns
    static constexpr double T_CELL     = 6.5;    // per cell of a layer without SWA
    static constexpr double T_START    = 0.05e6;
    static constexpr double T_MATMUL   = 0.012e6;
    static constexpr double T_REST     = 8.0e6;  // of a step, after the last layer

    int n_steps = 0;
    int n_slots = 0;
    bool ring   = false;
    double budget  = 0.0;
    double n_cells = 0.0;
    double min_slot = 0.0;
    std::vector<layer>  layers;
    std::vector<double> regions;

    static double speed_dev(ggml_type type) {
        switch (type) {
            case GGML_TYPE_IQ1_S:   return 145.0;
            case GGML_TYPE_IQ1_M:   return 150.0;
            case GGML_TYPE_IQ2_XXS: return 156.0;
            case GGML_TYPE_IQ2_XS:  return 166.0;
            case GGML_TYPE_IQ2_S:   return 177.0;
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:   return 206.0;
            case GGML_TYPE_Q2_0:    return 260.0;
            case GGML_TYPE_Q3_K:    return 200.0;
            default:                return 167.0;
        }
    }

    double time_dev(const layer & l, int n) const {
        double t = n > 0 ? T_MATMUL : 0.0;
        for (int i = 0; i < 3 && n > 0; ++i) {
            t += T_MATMUL + l.file[i]*n/l.speed[i];
        }
        return t;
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
        const int n = std::min(p.extra[i], (int) (regions[p.region[i]]*(1.0 - fill)/layers[i].size));
        return n*STEP < MIN_EXT ? 0 : n;
    }

    // the time of a step, fill: the part of the regions that is in use
    double time(const layout & p, double fill) const {
        const int n_layer = (int) layers.size();
        std::vector<int> users;
        for (int i = 0; i < n_layer; ++i) {
            if (p.ring[i] > 0) {
                users.push_back(i);
            }
        }
        const int n_users = (int) users.size();
        std::vector<double> loaded(n_users, 0.0);
        std::vector<std::pair<double, double>> copies;
        copies.reserve(2*n_users + 1);
        size_t first_copy = 0;
        double t = 0.0;
        double res = 0.0;
        // the second step starts with the slots that the first one filled
        for (int pass = 0; pass < 2; ++pass) {
            const double t_begin = t;
            int k = 0;
            for (int i = 0; i < n_layer; ++i) {
                const layer & l = layers[i];
                const int n_extra  = extra(p, i, fill);
                const double start = t + T_ATTN + T_START + (l.swa ? 0.0 : fill*n_cells*T_CELL);
                double t_dev = start + time_dev(l, p.dev[i]) + time_dev(l, n_extra);
                if (p.ring[i] > 0) {
                    t_dev = std::max(t_dev, loaded[k]) + time_dev(l, p.ring[i]);
                    const int next = (k + n_slots) % n_users;
                    const double begin = std::max(t_dev, copies.empty() ? 0.0 : copies.back().second);
                    loaded[next] = begin + p.ring[users[next]]*layers[users[next]].size/SPEED_PCIE;
                    copies.push_back({ begin, loaded[next] });
                    k++;
                }
                const int n_cpu = n_steps - p.dev[i] - p.ring[i] - n_extra;
                double t_cpu = start;
                if (n_cpu > 0) {
                    double work = n_cpu*l.packed/SPEED_CPU;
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
                    t_cpu += work + T_START;
                }
                t = std::max(t_dev, t_cpu);
            }
            t += T_REST;
            res = t - t_begin;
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

    // a chat that is short, and one that fills half of the regions
    double cost(const layout & p) const {
        return regions.empty() ? time(p, 0.0) : 0.5*(time(p, 0.0) + time(p, 0.5));
    }

    // simulated annealing, always with the same result
    layout find() const {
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
        if (memory(p) > budget) {
            throw std::runtime_error("TIGWELD_FFN_CPU_MIB is too large");
        }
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

        uint64_t state = 1;
        const auto rnd = [&](int n) {
            state = state*6364136223846793005ull + 1442695040888963407ull;
            return (int) ((state >> 33) % n);
        };
        layout best = p;
        double cost_p    = cost(p);
        double cost_best = cost_p;
        constexpr int N = 1000000;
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

    // the best ring for a fill, the rest stays
    std::vector<int> find_ring(layout p, double fill) const {
        const int    n_layer  = (int) layers.size();
        const double max_slot = slot(p);
        const auto fits = [&](const layout & q, int i) {
            const int n = q.ring[i];
            return n == 0 || (n*STEP >= MIN_EXT && n*layers[i].size <= max_slot && q.dev[i] + n + extra(q, i, fill) < n_steps);
        };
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
            if (fits(p, i) && fits(p, j)) {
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

// the neurons from first on
void llama_ffn_split::pack(const part & p, int il, int64_t first, const std::function<void(ggml_tensor * t, const void * data)> & set) const {
    const auto & l = model.layers[il];
    const auto & r = layers[il];
    // the pages of the file may be gone
    const char * gate = r.pinned[0] ? r.pinned[0] - r.n_dev*l.ffn_gate->nb[1] : (const char *) l.ffn_gate->data;
    const char * up   = r.pinned[1] ? r.pinned[1] - r.n_dev*l.ffn_up  ->nb[1] : (const char *) l.ffn_up  ->data;
    const char * all  = r.pinned[2] ? r.pinned[2]                             : (const char *) l.ffn_down->data;
    set(p.gate, gate + first*l.ffn_gate->nb[1]);
    set(p.up,   up   + first*l.ffn_up  ->nb[1]);
    std::vector<char> tmp(ggml_nbytes(p.down));
    for (int64_t i = 0; i < p.down->ne[1]; ++i) {
        memcpy(tmp.data() + i*p.down->nb[1], all + i*l.ffn_down->nb[1] + ggml_row_size(l.ffn_down->type, first), p.down->nb[1]);
    }
    set(p.down, tmp.data());
}

void llama_ffn_split::upload(const part & p, int il, int64_t first) const {
    pack(p, il, first, [](ggml_tensor * t, const void * data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); });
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
        const auto & m = model.layers[il];
        ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        l.ctx_large.reset(ggml_init(params));
        make(l.large, l.ctx_large.get(), il, n_ff - l.n_dev, "large");
        l.large.down = ggml_new_tensor_2d(l.ctx_large.get(), m.ffn_down->type, n_ff, m.ffn_down->ne[1]);
        ggml_format_name(l.large.down, "%s.large", m.ffn_down->name);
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
        const auto & m = model.layers[il];
        const char * src[] = {
            (const char *) m.ffn_gate->data + l.n_dev*m.ffn_gate->nb[1],
            (const char *) m.ffn_up  ->data + l.n_dev*m.ffn_up  ->nb[1],
            (const char *) m.ffn_down->data,
        };
        ggml_tensor * ts[] = { l.large.gate, l.large.up, l.large.down };
        for (int i = 0; i < 3; ++i) {
            ggml_backend_tensor_alloc(buf_ring, ts[i], (char *) ggml_backend_buffer_get_base(buf_ring) + n++ % RING_SLOTS*slot);
            memcpy(host, src[i], ggml_nbytes(ts[i]));
            l.pinned[i] = host;
            host += GGML_PAD(ggml_nbytes(ts[i]), 128);
        }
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
            iface->add(ring.get(), 1, n_large++ % RING_SLOTS, &large[i], (const void * const *) &l.pinned[i], 1);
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
        pack(l.ring, il, l.n_dev, [&](ggml_tensor * t, const void * data) {
            if (t == l.ring.down) {
                memcpy(host, data, ggml_nbytes(t));
            }
        });
        host += GGML_PAD(ggml_nbytes(l.ring.down), 128);
        iface->add(ring.get(), 0, i_slot, ts, src, 3);
    }
    LLAMA_LOG_INFO("%s: ring %d: %d layers, %.0f MiB per step (%.0f ms)\n", __func__, id, n_small, total/1024.0/1024.0, (ggml_time_us() - t_start)/1e3);
}

void llama_ffn_split::load(const std::vector<region> & regions) {
    planner pl;
    pl.n_steps = (int) (n_ff/STEP);
    pl.n_slots = RING_SLOTS;
    pl.budget  = -target;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        planner::layer pl_l = {};
        int i = 0;
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            const int64_t n = t->ne[0]*t->ne[1]/n_ff*STEP;
            pl_l.file [i]  = ggml_row_size(t->type, n);
            pl_l.speed[i]  = planner::speed_dev(t->type);
            pl_l.packed   += ggml_cpu_ffn_bytes(t->type, n);
            i++;
        }
        pl_l.size = layers[il].step_bytes;
        pl_l.swa  = model.hparams.is_swa(il);
        pl.layers.push_back(pl_l);
        pl.budget += pl_l.size*pl.n_steps;
    }
    for (const region & r : regions) {
        pl.regions.push_back((double) ggml_nbytes(r.tensor));
        n_cells = ggml_nbytes(r.tensor)/r.row;
    }
    pl.n_cells = n_cells;
    // TIGWELD_FFN_RING=1
    const char * env = getenv("TIGWELD_FFN_RING");
    if (env != nullptr && atoi(env) > 0) {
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
    pl.ring = iface != nullptr;

    if (pl.ring) {
        for (const auto & l : model.layers) {
            for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
                pl.min_slot = std::max(pl.min_slot, (double) ggml_nbytes(t));
            }
        }
    }

    const int64_t t_start = ggml_time_us();
    const planner::layout p = pl.find();
    const int n_levels = regions.empty() ? 1 : RING_LEVELS;
    std::string info;
    for (int i = 0; i < n_levels; ++i) {
        const double fill = n_levels > 1 ? (double) i/(n_levels - 1) : 0.0;
        planner::layout q = p;
        if (pl.ring) {
            q.ring = pl.find_ring(p, fill);
            rings.emplace_back();
            for (int n : q.ring) {
                rings.back().push_back(n*STEP);
            }
        }
        info += format(" %.1f", pl.time(q, fill)/1e6);
    }
    LLAMA_LOG_INFO("%s: planned%s ms per step, from an empty to a full context (%.1f s)\n", __func__, info.c_str(), (ggml_time_us() - t_start)/1e6);

    size_t size_file   = 0;
    size_t size_packed = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        auto & r = layers[il];
        r.n_dev = p.dev[il]*STEP;
        if (p.extra[il] > 0) {
            r.reg       = regions[p.region[il]];
            r.max_extra = p.extra[il]*STEP;
        }
        const int64_t n_cpu = n_ff - r.n_dev;

        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        ctxs.emplace_back(ggml_init(params));
        make(r.dev, ctxs.back().get(), il, r.n_dev, "dev");
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctxs.back().get(), ggml_backend_dev_buffer_type(model.dev_layer(il)));
        if (buf == nullptr) {
            throw std::runtime_error(format("%s: no memory for the FFN of layer %d", __func__, il));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);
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
            ggml_backend_tensor_alloc(r.reg.tensor->buffer, t, (char *) r.reg.tensor->data + offs);
            offs += GGML_PAD(ggml_nbytes(t), 128);
        }
        upload(r.extra, il, r.n_dev + r.n_ring);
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
        if (!shrink) {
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
            if (r.start > old_start) {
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
    if (cur->ne[1] > MAX_CPU_TOKENS && l.cpu) {
        // the columns of a part of ffn_down are not contiguous in the file, so upload all of it
        ggml_tensor * x = act(l.dev).second;
        if (l.large.gate != nullptr) {
            return down(l.large.down, ggml_concat(g.ctx0, x, act(l.large).second, 0));
        }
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

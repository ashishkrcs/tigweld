#include "llama-ffn-split.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// the device computes larger batches with uploaded weights, see GGML_OP_OFFLOAD_MIN_BATCH
static constexpr int64_t MAX_CPU_TOKENS = 31;

// neurons are moved in steps of this size, the device keeps none or at least MIN_DEV: its fast kernels need some rows
static constexpr int64_t STEP    = 512;
static constexpr int64_t MIN_DEV = 2048;
static constexpr int64_t MIN_EXT = 4096; // also of the device part in a layer with an extra part

// GB/s of the device with file bytes and of the CPU with packed bytes, only their ratio matters
static constexpr double SPEED_DEV = 170.0;
static constexpr double SPEED_CPU = 48.0;

std::unique_ptr<llama_ffn_split> llama_ffn_split::create(const llama_model & model) {
    const char * env = getenv("TIGWELD_FFN_CPU_MIB");
    if (env == nullptr || atof(env) <= 0) {
        return nullptr;
    }
    std::unique_ptr<llama_ffn_split> res(new llama_ffn_split(model, atof(env)*1024*1024));
    const char * env_lend = getenv("TIGWELD_FFN_LEND");
    if (env_lend == nullptr || atoi(env_lend) <= 0) {
        res->load(res->plan(res->target));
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

std::vector<int> llama_ffn_split::plan(double size) const {
    const int n_layer = (int) layers.size();
    std::vector<double> size_cpu(n_layer); // of a step
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            size_cpu[il] += ggml_cpu_ffn_bytes(t->type, t->ne[0]*t->ne[1]/n_ff*STEP);
        }
    }

    // take the steps that cost the least time per byte: at first the CPU works while the device does
    const int n_steps = (int) (n_ff/STEP);
    const int max_steps = (int) ((n_ff - MIN_DEV)/STEP);
    std::vector<int> steps(n_layer, 0);
    const auto time = [&](int il, int n) {
        return std::max(layers[il].step_bytes*(n_steps - n)/SPEED_DEV, size_cpu[il]*n/SPEED_CPU);
    };
    double moved = 0;
    while (moved < size) {
        int best = -1;
        double best_cost = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (steps[il] < max_steps) {
                const double cost = (time(il, steps[il] + 1) - time(il, steps[il]))/layers[il].step_bytes;
                if (best < 0 || cost < best_cost) {
                    best      = il;
                    best_cost = cost;
                }
            }
        }
        if (best < 0) {
            break;
        }
        steps[best]++;
        moved += layers[best].step_bytes;
    }
    return steps;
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
void llama_ffn_split::upload(const part & p, int il, int64_t first) const {
    const auto & l = model.layers[il];
    ggml_backend_tensor_set(p.gate, (const char *) l.ffn_gate->data + first*l.ffn_gate->nb[1], 0, ggml_nbytes(p.gate));
    ggml_backend_tensor_set(p.up,   (const char *) l.ffn_up  ->data + first*l.ffn_up  ->nb[1], 0, ggml_nbytes(p.up));
    std::vector<char> tmp(ggml_nbytes(p.down));
    for (int64_t i = 0; i < p.down->ne[1]; ++i) {
        memcpy(tmp.data() + i*p.down->nb[1], (const char *) l.ffn_down->data + i*l.ffn_down->nb[1] + ggml_row_size(l.ffn_down->type, first), p.down->nb[1]);
    }
    ggml_backend_tensor_set(p.down, tmp.data(), 0, tmp.size());
}

void llama_ffn_split::load(const std::vector<int> & steps) {
    size_t size_file   = 0;
    size_t size_packed = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        auto & r = layers[il];
        const int64_t n_cpu = steps[il]*STEP;
        r.n_dev = n_ff - n_cpu;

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
            set_extra(il, 0);
            size_file   += steps[il]*r.step_bytes;
            size_packed += ggml_cpu_ffn_size(r.cpu.get());
        }
        LLAMA_LOG_DEBUG("%s: layer %2d: %5d of %5d neurons on the CPU, up to %5d of them in free K/V cells\n", __func__, il, (int) n_cpu, (int) n_ff, (int) r.max_extra);
    }
    ready = true;
    LLAMA_LOG_INFO("%s: %.0f MiB of FFN weights on the CPU, %.0f MiB packed\n", __func__, size_file/1024.0/1024.0, size_packed/1024.0/1024.0);
}

void llama_ffn_split::lend(const std::vector<region> & regions, std::function<void()> sync) {
    GGML_ASSERT(!ready);
    this->sync = std::move(sync);

    // the best plan for a short chat, then the layers with the most on the device give some of it to the regions
    double size_free = 0;
    for (const region & r : regions) {
        size_free += ggml_nbytes(r.tensor);
    }
    const int n_layer = (int) layers.size();
    std::vector<int> steps;
    for (double size = std::max(0.0, target - size_free); ; size += 16*1024*1024) {
        steps = plan(size);
        std::vector<int> order(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            order[il] = il;
            layers[il].reg       = {};
            layers[il].max_extra = 0;
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return (n_ff/STEP - steps[a])*layers[a].step_bytes > (n_ff/STEP - steps[b])*layers[b].step_bytes;
        });
        for (size_t i = 0; i < regions.size() && i < order.size(); ++i) {
            layer & l = layers[order[i]];
            const int64_t n = std::min<int64_t>(ggml_nbytes(regions[i].tensor)/l.step_bytes, (n_ff - MIN_EXT)/STEP - steps[order[i]]);
            if (n*STEP >= MIN_EXT) {
                l.reg       = regions[i];
                l.max_extra = n*STEP;
                steps[order[i]] += (int) n;
            }
        }
        double total = 0;
        for (int il = 0; il < n_layer; ++il) {
            total += steps[il]*(double) layers[il].step_bytes;
        }
        if (total >= target || size > target) {
            break;
        }
    }
    load(steps);
}

void llama_ffn_split::set_extra(int il, int64_t n) {
    const auto & l = model.layers[il];
    layer & r = layers[il];
    const int64_t n_host = n_ff - r.n_dev - n;
    GGML_ASSERT(n_host >= 0);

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
        upload(r.extra, il, r.n_dev);
    }

    // no copies: the pages of a mapped file stay free for others
    ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
    r.ctx_host.reset(ggml_init(params));
    const auto rows = [&](ggml_tensor * t) {
        ggml_tensor * v = ggml_view_2d(r.ctx_host.get(), t, t->ne[0], n_host, t->nb[1], (n_ff - n_host)*t->nb[1]);
        ggml_format_name(v, "%s.host", t->name);
        ggml_backend_view_init(v);
        return v;
    };
    r.host = {};
    if (n_host > 0) {
        r.host.gate = rows(l.ffn_gate);
        r.host.up   = rows(l.ffn_up);
        r.host.down = l.ffn_down;
        ggml_cpu_ffn_skip(r.cpu.get(), n);
    }
}

void llama_ffn_split::use(uint32_t n_cells, bool shrink) {
    bool synced = false;
    size_t total = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        layer & r = layers[il];
        if (r.max_extra == 0) {
            continue;
        }
        const size_t size = ggml_nbytes(r.reg.tensor);
        const size_t used = std::min<uint64_t>(size, GGML_PAD((uint64_t) n_cells*r.reg.row, 128)) + 3*128;
        int64_t n = std::min<int64_t>(r.max_extra, used < size ? (size - used)/r.step_bytes*STEP : 0);
        if (n == n_ff - r.n_dev && n > 0) {
            n -= STEP; // the CPU keeps some, so there is one kind of graph
        }
        if (!shrink) {
            n = std::min(n, r.n_extra);
        }
        if (n < MIN_EXT) {
            n = 0;
        }
        if (n != r.n_extra) {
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
        LLAMA_LOG_INFO("%s: %u cells in use, %.0f MiB of FFN weights in the free cells\n", __func__, n_cells, total/1024.0/1024.0);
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

    // the CPU split reads only the results of the split before this one, so it does not wait for the FFN of the device
    first->flags |= GGML_TENSOR_FLAG_SPLIT;
    ggml_tensor * args[] = { cur };
    ggml_tensor * other = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 1, ggml_cpu_ffn_compute, GGML_N_TASKS_MAX, l.cpu.get());
    g.cb(other, "ffn_cpu", il);
    ggml_backend_sched_set_tensor_backend(g.sched, other, g.backend_cpu);
    ggml_build_forward_expand(g.gf, other);
    return ggml_add(g.ctx0, res, other);
}

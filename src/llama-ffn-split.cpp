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

// GB/s of the device with file bytes and of the CPU with packed bytes, only their ratio matters
static constexpr double SPEED_DEV = 170.0;
static constexpr double SPEED_CPU = 48.0;

std::unique_ptr<llama_ffn_split> llama_ffn_split::create(const llama_model & model) {
    const char * env = getenv("TIGWELD_FFN_CPU_MIB");
    if (env == nullptr || atof(env) <= 0) {
        return nullptr;
    }
    const double target = atof(env)*1024*1024;
    const int n_layer = (int) model.hparams.n_layer();
    const int64_t n_ff = model.layers[0].ffn_gate->ne[1];

    std::vector<double> size_dev(n_layer); // of a step
    std::vector<double> size_cpu(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                throw std::runtime_error(format("%s: the FFN weights of layer %d are not in host memory", __func__, il));
            }
            if (!ggml_cpu_ffn_supported(t->type)) {
                throw std::runtime_error(format("%s: type %s is not supported", __func__, ggml_type_name(t->type)));
            }
            const int64_t n = t->ne[0]*t->ne[1]/n_ff*STEP;
            size_dev[il] += (double) ggml_row_size(t->type, n);
            size_cpu[il] += ggml_cpu_ffn_bytes(t->type, n);
        }
        if (l.ffn_gate->ne[1] != n_ff || l.ffn_down->ne[0] != n_ff || n_ff % STEP != 0) {
            throw std::runtime_error(format("%s: the FFN of layer %d has another size", __func__, il));
        }
    }

    // take the steps that cost the least time per byte: at first the CPU works while the device does
    const int n_steps = (int) (n_ff/STEP);
    const int max_steps = (int) ((n_ff - MIN_DEV)/STEP);
    std::vector<int> steps(n_layer, 0);
    const auto time = [&](int il, int n) {
        return std::max(size_dev[il]*(n_steps - n)/SPEED_DEV, size_cpu[il]*n/SPEED_CPU);
    };
    double moved = 0;
    while (moved < target) {
        int best = -1;
        double best_cost = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (steps[il] < max_steps) {
                const double cost = (time(il, steps[il] + 1) - time(il, steps[il]))/size_dev[il];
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
        moved += size_dev[best];
    }

    std::unique_ptr<llama_ffn_split> res(new llama_ffn_split());
    res->work.reset(ggml_cpu_ffn_work_new());
    res->layers.resize(n_layer);

    size_t size_packed = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto & r = res->layers[il];
        const int64_t n_cpu = steps[il]*STEP;
        const int64_t n_dev = n_ff - n_cpu;
        ggml_backend_dev_t dev = model.dev_layer(il);
        ggml_backend_buffer_type_t buft_dev  = ggml_backend_dev_buffer_type(dev);
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);

        const auto make = [&](part & p, ggml_backend_buffer_type_t buft, int64_t first, int64_t n, const char * suffix) {
            ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(params);
            res->ctxs.emplace_back(ctx);
            p.gate = ggml_new_tensor_2d(ctx, l.ffn_gate->type, l.ffn_gate->ne[0], n);
            p.up   = ggml_new_tensor_2d(ctx, l.ffn_up  ->type, l.ffn_up  ->ne[0], n);
            p.down = ggml_new_tensor_2d(ctx, l.ffn_down->type, n, l.ffn_down->ne[1]);
            ggml_format_name(p.gate, "%s.%s", l.ffn_gate->name, suffix);
            ggml_format_name(p.up,   "%s.%s", l.ffn_up  ->name, suffix);
            ggml_format_name(p.down, "%s.%s", l.ffn_down->name, suffix);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (buf == nullptr) {
                throw std::runtime_error(format("%s: no memory for the FFN of layer %d", __func__, il));
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            res->bufs.emplace_back(buf);
            ggml_backend_tensor_set(p.gate, (const char *) l.ffn_gate->data + first*l.ffn_gate->nb[1], 0, ggml_nbytes(p.gate));
            ggml_backend_tensor_set(p.up,   (const char *) l.ffn_up  ->data + first*l.ffn_up  ->nb[1], 0, ggml_nbytes(p.up));
            std::vector<char> tmp(ggml_nbytes(p.down));
            for (int64_t i = 0; i < p.down->ne[1]; ++i) {
                memcpy(tmp.data() + i*p.down->nb[1], (const char *) l.ffn_down->data + i*l.ffn_down->nb[1] + ggml_row_size(l.ffn_down->type, first), p.down->nb[1]);
            }
            ggml_backend_tensor_set(p.down, tmp.data(), 0, tmp.size());
        };
        make(r.dev, buft_dev, 0, n_dev, "dev");
        if (n_cpu > 0) {
            make(r.host, buft_host ? buft_host : ggml_backend_cpu_buffer_type(), n_dev, n_cpu, "host");
            r.cpu.reset(ggml_cpu_ffn_new(l.ffn_gate, l.ffn_up, l.ffn_down, n_dev, n_cpu, res->work.get()));
            if (!r.cpu) {
                throw std::runtime_error(format("%s: no memory for the packed FFN of layer %d", __func__, il));
            }
            size_packed += ggml_cpu_ffn_size(r.cpu.get());
        }
        LLAMA_LOG_DEBUG("%s: layer %2d: %5d of %5d neurons on the CPU\n", __func__, il, (int) n_cpu, (int) n_ff);
    }
    LLAMA_LOG_INFO("%s: %.0f MiB of FFN weights on the CPU, %.0f MiB packed\n", __func__, moved/1024/1024, size_packed/1024.0/1024.0);

    return res;
}

ggml_tensor * llama_ffn_split::build(const llm_graph_context & g, ggml_tensor * cur, int il) const {
    const layer & l = layers[il];

    const auto ffn = [&](const part & p) {
        ggml_tensor * up = ggml_mul_mat(g.ctx0, p.up, cur);
        g.cb(up, "ffn_up", il);
        ggml_tensor * gate = ggml_mul_mat(g.ctx0, p.gate, cur);
        g.cb(gate, "ffn_gate", il);
        ggml_tensor * res = ggml_swiglu_split(g.ctx0, gate, up);
        g.cb(res, "ffn_swiglu", il);
        res = ggml_mul_mat(g.ctx0, p.down, res);
        g.cb(res, "ffn_down", il);
        // the order of the graph: gate, up
        ggml_build_forward_expand(g.gf, gate);
        ggml_build_forward_expand(g.gf, res);
        return std::make_pair(gate, res);
    };

    ggml_build_forward_expand(g.gf, cur);
    auto [first, res] = ffn(l.dev);
    if (!l.cpu) {
        return res;
    }

    ggml_tensor * other;
    if (cur->ne[1] <= MAX_CPU_TOKENS) {
        // the CPU split reads only the results of the split before this one, so it does not wait for the FFN of the device
        first->flags |= GGML_TENSOR_FLAG_SPLIT;
        ggml_tensor * args[] = { cur };
        other = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 1, ggml_cpu_ffn_compute, GGML_N_TASKS_MAX, l.cpu.get());
        g.cb(other, "ffn_cpu", il);
        ggml_backend_sched_set_tensor_backend(g.sched, other, g.backend_cpu);
        ggml_build_forward_expand(g.gf, other);
    } else {
        other = ffn(l.host).second;
    }
    return ggml_add(g.ctx0, res, other);
}

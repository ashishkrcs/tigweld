#pragma once

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <functional>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// splits the neurons of the SwiGLU FFNs between the device of the layer and the CPU, which compute at the same time
// TIGWELD_FFN_CPU_MIB: the size of the weights that the device does not hold. All FFN weights must be in host memory (-ot "ffn_(gate|up|down)\.weight=CPU")
// TIGWELD_FFN_LEND=1: some of these weights are on the device too, in the memory of the free K/V cells
class llama_ffn_split {
public:
    // memory of a K or V tensor: the first row bytes per cell are in use, the rest is free
    struct region {
        ggml_tensor * tensor;
        size_t        row;
    };

    // nullptr if it is off
    static std::unique_ptr<llama_ffn_split> create(const llama_model & model);

    // true until lend is called: the weights are not loaded yet
    bool wants_regions() const { return !ready; }

    // the owner calls use before the first n cells are used, and detach before the regions are freed
    // sync: called before the weights on the device change, the device must be done with all graphs, and they must be built again
    void lend  (const std::vector<region> & regions, std::function<void()> sync);
    void use   (uint32_t n, bool shrink);
    void detach();

    ggml_tensor * build(const llm_graph_context & g, ggml_tensor * cur, int il) const;

private:
    // the neurons of a layer: dev | extra | host. The CPU has extra and host
    struct part {
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        ggml_tensor * down = nullptr;
    };
    struct layer {
        part dev;
        part extra; // in the memory of a region
        part host;  // rows of the model file and all of ffn_down, for the batches that the device computes with uploaded weights
        std::unique_ptr<ggml_cpu_ffn, void (*)(ggml_cpu_ffn *)> cpu{ nullptr, ggml_cpu_ffn_free };
        int64_t n_dev   = 0;
        int64_t n_extra = 0;
        int64_t max_extra = 0;
        size_t  step_bytes = 0; // of STEP neurons
        region  reg = {};
        size_t  start = 0; // of the weights in the region
        ggml_context_ptr ctx_extra;
        ggml_context_ptr ctx_host;
    };

    llama_ffn_split(const llama_model & model, double target);

    std::vector<int> plan(double target) const; // steps on the CPU per layer
    void load     (const std::vector<int> & steps);
    void make     (part & p, ggml_context * ctx, int il, int64_t n, const char * suffix) const;
    void upload   (const part & p, int il, int64_t first) const;
    void set_extra(int il, int64_t n);

    const llama_model & model;
    const double target;
    int64_t n_ff = 0;
    bool ready = false;

    std::function<void()> sync;
    std::unique_ptr<ggml_cpu_ffn_work, void (*)(ggml_cpu_ffn_work *)> work{ nullptr, ggml_cpu_ffn_work_free };
    std::vector<layer> layers;
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
};

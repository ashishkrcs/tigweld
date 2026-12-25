#pragma once

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// splits the neurons of the SwiGLU FFNs between the device of the layer and the CPU, which compute at the same time
// TIGWELD_FFN_CPU_MIB: the size of the weights that the device does not hold. All FFN weights must be in host memory (-ot "ffn_(gate|up|down)\.weight=CPU")
class llama_ffn_split {
public:
    // nullptr if it is off
    static std::unique_ptr<llama_ffn_split> create(const llama_model & model);

    ggml_tensor * build(const llm_graph_context & g, ggml_tensor * cur, int il) const;

private:
    struct part {
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        ggml_tensor * down = nullptr;
    };
    struct layer {
        part dev;  // the first neurons
        part host; // the others and all of ffn_down in the model file, for the batches that the device computes with uploaded weights
        std::unique_ptr<ggml_cpu_ffn, void (*)(ggml_cpu_ffn *)> cpu{ nullptr, ggml_cpu_ffn_free };
    };

    std::unique_ptr<ggml_cpu_ffn_work, void (*)(ggml_cpu_ffn_work *)> work{ nullptr, ggml_cpu_ffn_work_free };
    std::vector<layer> layers;
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
};

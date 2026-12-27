#pragma once

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <functional>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// splits the neurons of the SwiGLU FFNs between the device of the layer and the CPU, which compute at the same time
// TIGWELD_FFN_CPU_MIB: the size of the weights that the device does not hold. All FFN weights must be in host memory (-ot "ffn_(gate|up|down)\.weight=CPU")
// TIGWELD_FFN_LEND=1: some of these weights are on the device too, in the memory of the free K/V cells
// TIGWELD_FFN_TAIL_MIB: up to this size of these weights is at the end of the compute buffer, which only the large batches need. They are copied again after such a batch
// TIGWELD_FFN_RING=1: some of these weights are copied to the device in each step, into two slots, while the CPU works
class llama_ffn_split {
public:
    // memory of a K or V tensor: the first row bytes per cell are in use, the rest is free
    // row = 0: memory that only the large batches need: a part of the end of the compute buffer or of the layer inputs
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

    // for a graph that is allocated and not computed yet, also of a context that shares the compute buffer
    // range: its part of the compute buffer, nullptr: another graph can have used all of it
    // n_tokens: 0 if the graph does not read the weights
    // dirty: it writes to the other regions with row = 0
    // sync: called before the weights are copied
    // returns false if the graph cannot run because its results would be over the weights. There is more room for the next one
    bool has_tail() const { return any_tail; }
    bool use_tail(const ggml_gallocr_graph_range * range, int64_t n_tokens, bool dirty, const std::function<void()> & sync);

    ggml_tensor * build(const llm_graph_context & g, ggml_tensor * cur, int il) const;

private:
    // the neurons of a layer: dev | ring | extra | host. The CPU has all but dev and skips ring and extra
    struct part {
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        ggml_tensor * down = nullptr;
    };
    struct layer {
        part dev;
        part extra; // in the memory of a region
        part ring;  // in a slot of the ring
        part large; // for the batches that the device computes: all neurons after dev, in the slots of the ring
        part host;  // the same in the model file, if there is no ring
        const char * pinned[3] = {}; // the data of large
        std::unique_ptr<ggml_cpu_ffn, void (*)(ggml_cpu_ffn *)> cpu{ nullptr, ggml_cpu_ffn_free };
        int64_t n_dev   = 0;
        int64_t n_extra = 0;
        int64_t max_extra = 0;
        int64_t n_ring    = 0;
        size_t  step_bytes = 0; // of STEP neurons
        region  reg = {};
        size_t  start = 0; // of the weights in the region
        ggml_context_ptr ctx_ring;
        ggml_context_ptr ctx_large;
        ggml_context_ptr ctx_extra;
        ggml_context_ptr ctx_host;
    };

    llama_ffn_split(const llama_model & model, double target);

    void load     (const std::vector<region> & regions);
    void make     (part & p, ggml_context * ctx, int il, int64_t n, const char * suffix) const;
    // set: the rows of data are stride bytes apart
    void pack     (const part & p, int il, int64_t first, const std::function<void(ggml_tensor * t, const char * data, size_t stride)> & set) const;
    void upload   (const part & p, int il, int64_t first) const;
    void load_ring();
    void set_ring (int id);
    void set_extra(int il, int64_t n);
    bool in_tail   (const layer & l) const;
    void limit_tail(const ggml_gallocr_graph_range & range, int64_t n_tokens);
    void place_tail(const ggml_gallocr_graph_range & range);

    const llama_model & model;
    const double target;
    int64_t n_ff = 0;
    bool ready = false;

    std::function<void()> sync;
    std::unique_ptr<ggml_cpu_ffn_work, void (*)(ggml_cpu_ffn_work *)> work{ nullptr, ggml_cpu_ffn_work_free };
    std::vector<layer> layers;
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    // the neurons in the ring per layer. The first one is for a short chat, the last one for one that needs all cells
    std::vector<std::vector<int64_t>> rings;
    int      ring_id = -1;
    uint32_t n_cells = 0;

    ggml_context_ptr    ctx_tail;
    std::vector<region> tail;
    bool     any_tail    = false; // there are regions with row = 0
    size_t   tail_size   = 0;     // of the part in the compute buffer
    uint64_t tail_gen    = 0;
    char *   tail_base   = nullptr; // nullptr until the compute buffer is known
    bool     tail_dirty  = false;
    int64_t  n_tail_load = 0;
    int64_t  n_tail_wait = 0;     // small graphs before the tail was placed

    size_t   slot    = 0;
    ggml_backend_buffer_t buf_ring = nullptr;
    ggml_backend_buffer_t buf_host = nullptr;
    char * host_down = nullptr; // the columns of ffn_down that are in the ring
    const ggml_backend_cuda_ring_i * iface = nullptr;
    std::unique_ptr<ggml_backend_cuda_ring, void (*)(ggml_backend_cuda_ring *)> ring{ nullptr, nullptr };
};

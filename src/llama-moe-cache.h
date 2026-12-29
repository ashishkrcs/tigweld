#pragma once

#include "ggml-backend.h"
#include "ggml-backend-first.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llama_moe_store;
struct llama_moe_uses;
struct llm_graph_context;
struct llama_test_moe_cache_borrow_info;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
    ggml_tensor * next = nullptr;    // from build_next
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // the map that cpu_ids is read from and the selected experts [n_expert_used, n_tokens], for build_host_sum
    ggml_tensor * cpu_map = nullptr;
    ggml_tensor * sel     = nullptr;

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    ggml_tensor * host_ids = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of MoE layers in CPU memory (host or other CPU buffers) in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
// with a CPU share it then also calls the host from within the graph for the misses it leaves to the CPU, which are computed while the device computes the others
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the CPU part of the graphs and the uploads take the experts from the store from now on, which lives longer than the cache
    // the cache gets the most used experts now. Returns false if the cache cannot use it
    bool set_store(llama_moe_store * store);

    // true if some experts are in a CPU buffer that is not host memory: they can only be read from the cache
    static bool required(const llama_model & model);

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    // for borrowed layers, the banks of the graph being built, nullptr if it has none
    // n_tokens: of the ubatch, the large ones can read the experts from another place
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il, int64_t n_tokens) const;

    // the experts of w in the caches of all devices
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;

    // a matmul that reads the cached experts of w runs on the device of the cache
    // unlike weights, the banks in a compute buffer do not keep the matmul on their device
    void set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 0. the predicted router of the next layer from the expert input of this one, for llama_moe_cache_layer: [n_expert, n_tokens], or nullptr
    ggml_tensor * build_next(const llm_graph_context & g, ggml_tensor * cur, int32_t il) const;

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // the weighted sum of the misses computed from the host experts, in one op: [n_embd, n_tokens]
    // the caller then builds the other experts without cpu_ids and adds it to their sum
    // nullptr if the lookup has no such misses or if the op does not support the experts
    ggml_tensor * build_host_sum(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * weights, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) const;

    // TIGWELD_MOE_SCRATCH_MIB: the experts that the device gets while the host sum runs, a second pass after it computes them
    // their slots [n_expert_used, n_tokens], -1 for the other experts, or nullptr if there is no second pass
    ggml_tensor * build_scratch(const llm_graph_context & g, const llama_moe_cache_lookup & lookup) const;

    // true if the second pass comes before the host sum in the graph
    bool scratch_first() const;

    // after the computation of each graph, ok: it had no error. False if the device did not get all experts in time, then the results are wrong
    bool scratch_done(bool ok);

    // before the graph of a larger ubatch starts, not for the graphs of a draft model
    void scratch_begin(uint32_t n_tokens);

    // the experts of w that these slots are for
    ggml_tensor * get_scratch(const ggml_tensor * w, int32_t il) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // ggml_backend_sched want callback, no effect if src is not a slot map
    void want(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph);

    // ggml_backend_sched record callback, returns false if src is not a slot map
    bool record(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_record_stage stage);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    // the thread that computed a graph can use all CPUs again
    static void graph_end();

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // borrowing: each device caches its last layers in the part of its compute buffer that only the large ubatches use
    // the graphs of small ubatches have the banks as their first tensors, the large ubatches overwrite them

    // the largest ubatch that copies no host experts to a device, 0 if none
    uint32_t borrow_n_tokens() const;

    // the same for one device of a model, before a cache exists: 0 also if the device cannot lend its compute buffer (see borrow_backends)
    static uint32_t borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev);

    // the devices that can lend their compute buffer
    std::vector<ggml_backend_t> borrow_backends() const;

    // borrow up to size bytes of the compute buffer of the device, once per context
    // plan_only: nothing moves to the compute buffer, borrow_size gives what would (for a model that is loaded without allocations)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only = false);
    bool borrow_active() const;

    // size of the experts that the compute buffer of a device holds, nullptr for all the devices
    size_t borrow_size(ggml_backend_dev_t dev) const;

    // the banks must be filled again, e.g. a graph without them used the compute buffer
    void borrow_invalidate();

    // add the banks to the graph of a small ubatch (decoder: not an encoder graph)
    void build_borrow(const llm_graph_context & g, bool decoder) const;

    llama_test_moe_cache_borrow_info borrow_info(ggml_backend_dev_t dev) const;

    // elastic (TIGWELD_MOE_CACHE_ELASTIC): the cache also keeps experts in device memory that its owner does not use now
    // an owner tells how much it is about to use before it writes there, the experts in that part are dropped

    int32_t elastic() const; // 0: off, 1: only the own memory, 2: also the compute buffer, 3: also the KV cache

    // the context of a draft model that shares the compute buffer reads its experts from this cache
    bool elastic_draft() const;

    // the experts can stay in the compute buffer while a graph of n_tokens tokens runs
    static bool elastic_small(uint32_t n_tokens);

    // the largest ubatch that reads its experts from the pools, and from the host experts on the CPU
    uint32_t elastic_max_tokens() const;

    // ubatches up to this size get a plan of their own in the compute buffer, the experts in the rest of it stay
    uint32_t elastic_mid_plan() const;

    // a tensor of the owner: fixed bytes that are always in use, then row bytes per cell. The owner uses all of it until the first elastic_use
    // the cache gets only memory of the first size bytes
    void elastic_add(const void * owner, ggml_tensor * t, size_t fixed, size_t row, size_t size);

    // the tensors of the owner are about to be freed
    void elastic_remove(const void * owner);

    // the owner uses the first n_rows rows of its tensors, shrink: it does not need the data of the rows after them
    void elastic_use(const void * owner, uint32_t n_rows, bool shrink);

    // give the free device memory back that the cache took for more experts (see TIGWELD_SPARE_MIB), a later small ubatch takes it again
    bool spare_active() const;
    void spare_release();

    // no request is there, see llama_moe_idle
    void idle();

    // between two graphs: waits until the experts that are on their way to the device are there
    void finish_uploads();

    // memory of the device that has no data until the next graph, nullptr if there is none. No graph may be running
    void * lend(ggml_backend_dev_t dev, size_t & size);

    // see llama_get_moe_uses
    bool get_uses(llama_moe_uses & uses) const;

    // the compute buffer for a graph of n_tokens tokens that is about to run, nullptr before the buffer can be allocated again
    // draft: the graph runs on the queue of the draft context
    void elastic_compute(const ggml_gallocr_graph_range * range, uint32_t n_tokens, bool draft);

    // upload the first layers for the graph of an ubatch of n_tokens tokens that starts now, if it streams its experts (see TIGWELD_STREAM)
    void stream_begin(uint32_t n_tokens);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

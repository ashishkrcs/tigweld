#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"
#include "ggml-split-head.h"

#include <array>
#include <future>
#include <map>
#include <set>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_ffn_split;
class llama_moe_cache;
struct llama_moe_store;
class llama_kv_cache;
class llama_kv_slots;
class llama_draft_vocab;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // K and V of long sequences in host memory, nullptr if there is no such store
    llama_kv_slots * get_kv_slots() const;

    // see llama_state_seq_grow_size and llama_state_grow_spare
    size_t kv_size_grow(uint32_t n_tokens) const;
    size_t ram_spare() const;

    // before K and V take size bytes of host memory: the experts in host memory make room for them. false if there is not enough
    bool make_ram_room(size_t size);

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);
    const struct llama_token_logit * get_logits_top_ith(int32_t i, int32_t k, size_t & n);
    const struct llama_token_logit * get_logits_min_p_ith(int32_t i, float p, size_t & n);

    void prefetch_tokens(const llama_token * tokens, int32_t n_prev, int32_t n_tokens);

    // see llama_set_tokens_after
    void set_tokens_after(int32_t n_tokens);

    // see llama_moe_idle
    void moe_cache_idle();

    // see llama_release_spare_memory and llama_lend_device_memory
    void   moe_cache_release_spare();
    void * lend_memory(ggml_backend_dev_t dev, size_t & size);

    bool moe_cache_uses(struct llama_moe_uses & uses) const;

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // again: the same ubatch once more, the memory context is applied already
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                              bool   again = false);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos pos_end = -1);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags, llama_pos pos_end = -1);
    void   state_seq_wait();
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    size_t state_seq_write(llama_seq_id seq_id, llama_state_write_callback fn, void * user_data);
    size_t state_seq_read (llama_seq_id seq_id, llama_state_read_callback  fn, void * user_data);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span, ggml_backend_sched_t sched_res);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();
    std::vector<ggml_tensor *> layer_inp_dev_lend();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    // sched: the scheduler the graph is allocated in, nullptr for the main one
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t sched = nullptr);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    struct gf_res_arena;

    // the arena of the graphs with the topology of params, see gf_res_arena
    gf_res_arena & get_gf_res_prev(const llm_graph_params & params);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched) const;

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // the MoE cache that keeps experts in the compute buffer of this context, nullptr if none (see llama_moe_cache::elastic)
    llama_moe_cache * moe_cache_elastic() const;

    // the FFN weights at the end of the compute buffer that this context uses, nullptr if there are none
    llama_ffn_split * ffn_split_tail() const;

    // the cache that the graphs of this context read, for a draft context it can be that of the parent
    llama_moe_cache * moe_cache_graph() const;

    // the store with the experts of the model, a draft context uses the one of the parent
    llama_moe_store * moe_store_graph() const;

    // the MoE cache that keeps experts in the free cells of kv_caches_lent(), nullptr if none
    llama_moe_cache * moe_cache_lent() const;
    std::vector<llama_kv_cache *> kv_caches_lent() const;

    // the main scheduler wrote or allocated the compute buffer without a call of llama_moe_cache::elastic_compute
    void moe_cache_elastic_drop();

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    static void sched_want_experts(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    static bool sched_record_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_record_stage stage, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled

    // the experts in host memory, if they do not all fit there, nullptr if off. The cache uses it, so it goes last
    std::unique_ptr<llama_moe_store> moe_store;
    llama_moe_cache_ptr moe_cache;

    std::shared_ptr<llama_draft_vocab> draft_vocab; // of a draft context, also of its parent if the output matrix is split; nullptr if none
    std::future<void> prefetching; // see llama_prefetch_tokens

    // the threads that read the rows of single tokens, only with TIGWELD_PLE_DRAFTS
    struct rows_reader;
    std::unique_ptr<rows_reader> reader;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // see llama_get_logits_top_ith
    struct logits_top_data {
        static constexpr int MAX_ROWS = 8;
        static constexpr int CAP      = 2048; // entries per row, unused ones have id -1

        using fn_t = bool (*)(ggml_backend_t backend, const ggml_tensor * t, int k, float cut, int cap, void * out);

        int                     k   = -1;   // -1: not initialized, 0: not used
        float                   cut = 0.0f; // TIGWELD_DEVICE_MIN_P: the entries are all logits within this distance of the best one, k is 0 then
        fn_t                    fn = nullptr;
        ggml_backend_buffer_ptr buf;

        int64_t n_rows = 0;     // rows of the last decode
        bool    read   = false; // the entries were used, so nobody needs the full logits after the next graph
        bool    full   = false; // the full logits are in host memory

        // the full logits that are still on the device
        ggml_backend_t backend = nullptr;
        ggml_tensor  * t       = nullptr;

        // the output matrix is split, see ggml-split-head.h: the device never has the full logits, the CPU makes them from the states
        ggml_backend_split_head_t split_fn = nullptr;
        bool      split  = false;   // the entries of the last decode are from split_fn
        int       k_last = 0;       // k of these entries
        int       k_next = 0;       // the largest k that was asked for since then
        int32_t * n_cand = nullptr;
        float   * states = nullptr; // [MAX_ROWS][n_embd]
    } logits_top;

    void logits_top_init(ggml_backend_t backend);
    bool logits_top_start(ggml_backend_t backend, ggml_tensor * t, int64_t n_rows); // false: copy the full logits
    void logits_top_fetch();   // get the full logits if they are not in host memory yet
    void logits_top_release(); // before the memory of the device is used for something else

    // t: logits of the tokens in draft_vocab, x: the states; false: use logits_split_full
    bool logits_split_start(ggml_backend_t backend, const ggml_tensor * t, const ggml_tensor * x, int64_t n_rows);
    void logits_split_full (const float * x, int64_t n_rows, float * out);
    void logits_split_check(int64_t row, int32_t k, const llama_token_logit * top, size_t n);

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    bool tail_checked = false; // the next graph is known to ffn_split_tail

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;

    // copies of LLAMA_STATE_SEQ_FLAGS_ASYNC that may still run
    std::set<ggml_backend_t>                         state_backends;
    std::map<ggml_backend_t, ggml_backend_event_ptr> state_events;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // The arenas of the most recently used graph topologies (llm_graph_params::allow_reuse), up to gf_res_max of them.
    // Each one keeps its graph and, through the graph, its CUDA graphs. When all are taken, the least recently used
    // arena takes the new topology. An arena for ubatches smaller than n_ubatch also gets its own scheduler, which
    // shares the compute buffers of the main one, so alternating ubatch shapes (speculative decoding, several
    // sequences) keep their graphs allocated and reuse them instead of rebuilding and re-splitting them at every
    // change. Full ubatches (prefill) use the main scheduler.
    struct gf_res_arena {
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;             // created on first use, kept when the arena takes a new topology
        bool                   on_main   = false; // the last graph of res was allocated in the main scheduler
        bool                   allocated = false; // res is allocated in that scheduler
        bool                   plan_large = false; // the last plan of sched was for a graph too large for the MoE cache
        ggml_gallocr_graph_range range = {};      // the part of the compute buffer of the GPU that it uses, no base if unknown
        uint64_t               last_used = 0;
    };
    std::vector<gf_res_arena> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    uint32_t gf_res_max  = 2;
    uint64_t gf_res_tick = 0;

    // the arenas get their own schedulers, false when the main scheduler pipelines consecutive ubatches over several
    // devices, or when its compute buffers cannot keep the graphs of several schedulers (-sm tensor: a reset of the meta
    // buffers frees the state of their tensors)
    bool gf_res_scheds = false;

    // the last plan of the main scheduler was for a graph too large for the MoE cache
    bool sched_plan_large = false;

    // the graph allocated in the main scheduler
    llm_graph_result * gf_res_prev_active = nullptr;

    // the graph built last, see samplers_have_inputs
    llm_graph_result * gf_res_last_built = nullptr;

    // forget which graphs are allocated, after the graph results were reset
    void gf_res_invalidate();

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // TIGWELD_FFN_INP_LAYERS: made before layer_inp_dev, which then goes here. Small batches write only the first rows, the others are for FFN weights
    ggml_context_ptr        ctx_layer_inp_lent;
    ggml_backend_buffer_ptr buf_layer_inp_lent;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    bool ffn_split_lent = false; // the FFN split has weights in the memory of this context

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

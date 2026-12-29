#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// whether the sampler is a lazy grammar that waits for its trigger: it accepts tokens but does not change the candidates
LLAMA_API bool llama_sampler_grammar_is_waiting(const struct llama_sampler * smpl);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// a state without the rows of K and V, for a sequence whose rows leave or come back with the functions below
#define LLAMA_STATE_SEQ_FLAGS_NO_ROWS 4

// for getting a state: the device copies the tensor data after the work that it has, dst must not be read or freed before llama_state_seq_wait()
// the next decode can start before that, it does not change the copy
#define LLAMA_STATE_SEQ_FLAGS_ASYNC 8

LLAMA_API void llama_state_seq_wait(struct llama_context * ctx);

// TIGWELD_KV_SLOTS: K and V of a long sequence are in host memory, they can leave the context and come back without a copy
struct llama_parked_rows;

// bytes of the K and V of the first n_tokens tokens in host memory (-1: all of them), 0 if this sequence cannot be parked
LLAMA_API size_t llama_state_seq_park_size(struct llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens);

// K and V of the sequence leave the context, get the state without rows before. the first n_keep tokens are copied and stay
// the caller has to remove the tokens after them from the memory. nullptr: not possible, nothing has changed
LLAMA_API llama_parked_rows * llama_state_seq_park(struct llama_context * ctx, llama_seq_id seq_id, int32_t n_keep);

// K and V come back in place of those of the context, set the state without rows after it. rows is empty then, free it
// false: K and V of both sequences are lost
LLAMA_API bool llama_state_seq_unpark(struct llama_context * ctx, llama_seq_id seq_id, llama_parked_rows * rows);

LLAMA_API void llama_parked_rows_free(llama_parked_rows * rows);

// to write the rows to a file and to read them again: the number of tokens, and the memory of part i (nullptr: there are no more parts)
LLAMA_API uint32_t llama_parked_rows_n_tokens(const llama_parked_rows * rows);
LLAMA_API void *   llama_parked_rows_part(const llama_parked_rows * rows, size_t i, size_t * size);

// memory for the rows of n_tokens tokens, with the same parts as the rows that left this context. nullptr: not possible
LLAMA_API llama_parked_rows * llama_parked_rows_init(struct llama_context * ctx, llama_seq_id seq_id, uint32_t n_tokens);

// bytes of host memory that K and V of a sequence with n_tokens tokens need on top of what they have now, 0 if they do not grow in host memory
LLAMA_API size_t llama_state_seq_grow_size(struct llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens);

// RAM that K and V of all contexts can take now
LLAMA_API size_t llama_state_grow_room();

// more RAM that the context makes free when its K and V need it: it reads the experts from the model file again
LLAMA_API size_t llama_state_grow_spare(struct llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// like llama_state_seq_get_size_ext() and llama_state_seq_get_data_ext(), for the state as it was before the token at pos_end
// only for a KV cache. With SWA the cells before pos_end can be gone, see llama_memory_seq_pos_min()
LLAMA_API size_t llama_state_seq_get_size_until(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_end, llama_state_seq_flags flags);
LLAMA_API size_t llama_state_seq_get_data_until(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos pos_end, llama_state_seq_flags flags);

// the bytes of llama_state_seq_get_data() and llama_state_seq_set_data() in order and in pieces: a file can get a long state without a copy of it in RAM
// a callback returns false to stop. result: the number of bytes, 0 if it failed. The sequence is empty after a failed read
typedef bool (*llama_state_write_callback)(const void * data, size_t size, void * user_data);
typedef bool (*llama_state_read_callback) (      void * data, size_t size, void * user_data);

LLAMA_API size_t llama_state_seq_write(struct llama_context * ctx, llama_seq_id seq_id, llama_state_write_callback write, void * user_data);
LLAMA_API size_t llama_state_seq_read (struct llama_context * ctx, llama_seq_id seq_id, llama_state_read_callback  read,  void * user_data);

// TIGWELD_PLE_AHEAD=1: start to read the rows of a lazy token table for a batch that comes later, does not wait for the reads
// tokens holds n_prev tokens before the batch and the n_tokens tokens of the batch
LLAMA_API void llama_prefetch_tokens(struct llama_context * ctx, const llama_token * tokens, int32_t n_prev, int32_t n_tokens);

// TIGWELD_MOE_STORE_LAST=1: tells the store of the experts how many tokens of the prompts come after the next batch
LLAMA_API void llama_set_tokens_after(struct llama_context * ctx, int32_t n_tokens);

// there is no request now: with TIGWELD_MOE_LENT_ONLY=1 the experts that are only in lent device memory go back to the RAM, so the next prompt does not wait for them
LLAMA_API void llama_moe_idle(struct llama_context * ctx);

// TIGWELD_SPARE_MIB: the MoE caches of all contexts give back the device memory that they only borrowed, call it before a large allocation
// no context may compute at the same time
LLAMA_API void llama_release_spare_memory();

// memory of the device that no context needs before its next llama_decode(), NULL if there is none. For the buffer of another model, see ggml_backend_dev_lend()
// size: how much is wanted, then how much it is, which can be less or more
// no context may compute at the same time
LLAMA_API void * llama_lend_device_memory(ggml_backend_dev_t dev, size_t * size);

// the routed experts that the batches of up to 8 tokens have used since the start
struct llama_moe_uses {
    int64_t n_device; // on the device
    int64_t n_host;   // computed by the CPU
    int64_t n_late;   // of these, not in host memory when their turn came
    int64_t t_late;   // us from the start of the ops with late experts to the last of them
};

// false if the experts do not come from a store (see TIGWELD_MOE_STORE_MIB)
LLAMA_API bool llama_get_moe_uses(const struct llama_context * ctx, struct llama_moe_uses * uses);

// TIGWELD_DEVICE_TOP_K=n: small batches get their largest logits from the device, the full logits stay there until llama_get_logits*() asks for them
struct llama_token_logit {
    llama_token id;
    float       logit;
};

// at least the k largest logits of output i, in no order; nullptr if they are not available, use llama_get_logits_ith() then
// call it before any other context decodes
LLAMA_API const llama_token_logit * llama_get_logits_top_ith(struct llama_context * ctx, int32_t i, int32_t k, size_t * n);

// TIGWELD_DEVICE_MIN_P=p: the same for all logits whose probability is at least p times the largest one
LLAMA_API const llama_token_logit * llama_get_logits_min_p_ith(struct llama_context * ctx, int32_t i, float p, size_t * n);

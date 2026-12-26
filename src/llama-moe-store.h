#pragma once

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// the routed experts of a model in host memory when they do not all fit there: the experts that are used most stay in memory,
// the others are read from the model file when an op needs them. Only for experts without a gate (see ggml_cpu_moe_relu)
//
// TIGWELD_MOE_STORE_MIB=<n>:       memory for the experts of all layers, the store is off without it
// TIGWELD_MOE_STORE_KEEP_MIB=<n>:  memory of the system that stays available, the store gets smaller when there is less, 0 (off) by default
// TIGWELD_MOE_STORE_THREADS=<n>:   threads that read, 4 by default
// TIGWELD_MOE_STORE_HALF_LIFE=<n>: tokens after which a use counts half, 1024 by default
// TIGWELD_MOE_STORE_HEAT=<file>:   how often the experts were used: read at the start, to fill the memory, and written at the end
// TIGWELD_MOE_STORE_TWICE=<n>:     experts that can be in the memory of the device and in host memory, 256 by default
// TIGWELD_MOE_STORE_LOCK=1:        the memory cannot go to the swap
struct llama_moe_store {
    // true if the experts of a model that is loaded now shall not be loaded, because a store reads them
    static bool enabled();

    // nullptr if it is off or cannot serve the model
    static std::unique_ptr<llama_moe_store> create(const llama_model & model);

    ~llama_moe_store();

    bool has(int32_t il) const;

    // reads the most used experts that are not on the device into the free memory, does not wait for them
    void fill();

    // the weighted sum of the selected experts of a layer, computed by the CPU: F32 [n_embd, n_tokens]
    // cur: F32 [n_embd, n_tokens], ids: I32 [n_used, n_tokens], weights: F32 [1, n_used, n_tokens], map: nullptr or I32 [1, n_expert] with -1 for the experts to skip
    ggml_tensor * build_sum(ggml_context * ctx, int32_t il, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor * map) const;

    // the rest is for a cache on a device that computes some of the experts (see llama_moe_cache::set_store)

    // the first thread of each op calls side(data) before it computes
    void set_side(void (*side)(void * data), void * data);

    // the selected experts of n_tokens tokens. After the first call for a layer its ops do not count their experts any more
    void count(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens);

    // the uses per token of each expert
    std::vector<float> rates(int32_t il) const;

    // the device has the expert from now on or lost it. Host memory needs only the experts that the device does not have
    void on_device(int32_t il, int32_t e, bool there);

    // a thread of the store writes an expert to stage as it is in the model file: stage_size() bytes, page aligned
    // left is 0 when all of it is there, before that the store uses both
    size_t       stage_size(int32_t il) const;
    void         copy(int32_t il, int32_t e, void * stage, std::atomic<int32_t> & left);
    const void * stage_up  (int32_t il, const void * stage) const;
    const void * stage_down(int32_t il, const void * stage) const;

    struct impl;

private:
    explicit llama_moe_store(std::unique_ptr<impl> pimpl);
    std::unique_ptr<impl> pimpl;
};

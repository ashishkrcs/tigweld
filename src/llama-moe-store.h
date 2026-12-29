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
// TIGWELD_MOE_STORE_KEEP_MIB=<n>:  memory of the system that stays available, the store gives memory back when there is less, 0 (off) by default
// TIGWELD_MOE_STORE_CHUNK_MIB=<n>: it gets and gives back memory in chunks of this size, 256 by default
// TIGWELD_MOE_STORE_MOVE=1:        the experts of a chunk have the same size. A chunk can go to the experts of another size when these are used more, all chunks get one size near CHUNK_MIB
// TIGWELD_MOE_STORE_THREADS=<n>:   threads that read, 8 by default
// TIGWELD_MOE_STORE_PART_KIB=<n>:  size of a read, 320 by default
// TIGWELD_MOE_STORE_HALF_LIFE=<n>: tokens after which a use counts half, 1024 by default
// TIGWELD_MOE_STORE_AHEAD=<n>:     large ubatches use the layers in turn: the experts of the next n layers that the ubatch may use come from the file before
//                                       it is their turn, those whose next turn is far away leave, 0 (off) by default
// TIGWELD_MOE_STORE_AHEAD_MIN=<n>: tokens of a large ubatch, 512 by default
// TIGWELD_MOE_STORE_AHEAD_CHANCE=<x>: an expert comes early if the chance that the ubatch uses it is more than this, 0.2 by default
// TIGWELD_MOE_STORE_LAST=1:        the last large ubatch of a prompt does not take the memory of the experts that the answer needs, see llama_set_tokens_after()
// TIGWELD_MOE_STORE_REFILL=<n>:    after the large ubatches of a prompt the n most used experts that are missing come back, 0 (off) by default
// TIGWELD_MOE_STORE_HEAT=<file>:   how often the experts were used: read at the start, to fill the memory, and written at the end
// TIGWELD_MOE_STORE_TWICE=<n>:     experts that can be in the memory of the device and in host memory, 256 by default
// TIGWELD_MOE_STORE_DOWN_FIRST=1:  reads the down matrix before the up matrix, it has to be converted after the read
// TIGWELD_MOE_STORE_LOCK=1:        the memory cannot go to the swap
// TIGWELD_MOE_STORE_CHECK=1:       for tests: compares the experts that came back from the device with the file at the end
// TIGWELD_MOE_STORE_TRACE=<file>:  the tokens and the selected experts of each ubatch, I32: -1, type of graph, n, tokens; layer, tokens, n, experts
// TIGWELD_MOE_STORE_LOG=<file>:    a line for each op: layer, tokens, experts, those not in memory, start (us), time to the last of these and to the end of the op, rows
struct llama_moe_store {
    // true if the experts of a model that is loaded now shall not be loaded, because a store reads them
    static bool enabled();

    // the most memory that a store can have
    static size_t max_size();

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

    // the tokens of the prompt that come after the next ubatch, -1 if that is not known
    void set_tokens_after(int32_t n);

    // for TIGWELD_MOE_STORE_TRACE
    void trace(int32_t type, const int32_t * tokens, size_t n) const;

    // around the computation of each graph. The store pins memory and gives it back only between two graphs: these calls wait for the device
    // graph_end(false): true if the store waits until the device has done the graph too, then graph_end(true) follows
    // waits_for_device(): the same before a graph, for the one that has ended before
    bool waits_for_device() const;
    void graph_begin();
    bool graph_end(bool done);

    // host memory for another owner, only with TIGWELD_MOE_STORE_KEEP_MIB. The store gives memory back until the system has more than size + reserve bytes, or until it has nothing more to give
    // the device must be done with all graphs, and no graph may start before the end of the call
    void give_back(size_t size, size_t reserve);
    size_t spare() const; // bytes that it can give back in any case

    // of the ops with up to 8 tokens: the experts that were not in memory, and the time (us) from the start of these ops to the last of them
    void get_late(int64_t & n, int64_t & t) const;

    // the uses per token of each expert
    std::vector<float> rates(int32_t il) const;

    // the device has the expert from now on or lost it. Host memory needs only the experts that the device does not have
    void on_device(int32_t il, int32_t e, bool there);

    // true for the experts that are in host memory now
    std::vector<uint8_t> in_memory(int32_t il) const;

    // before fill(): the device reads the memory of the store after pin(). batch_done: true if the device has done a batch of uploads, called by the threads of the store
    struct device_functions {
        bool (*pin)  (void * mem, size_t size) = nullptr;
        void (*unpin)(void * mem)              = nullptr;
        bool (*batch_done)(void * data, uint64_t batch) = nullptr;
        void * data = nullptr;
    };
    void set_device(const device_functions & f);
    void end_device(); // all uploads are done and there are no more

    // an expert on its way to the device. The store uses all of it from copy() until left is 0
    struct expert_copy {
        std::atomic<int32_t> left{ 0 };
        uint8_t *    stage = nullptr; // stage_size() bytes, page aligned
        const void * up    = nullptr; // in the stage, as in the model file
        const void * down  = nullptr;
        bool         stays = false;   // the device keeps it, so it does not come into the memory of the store if it is not there
        bool         held  = false;   // after set_device(): both are in the memory of the store until release(), down is by columns, see ggml_cpu_moe_relu_to_columns
    };
    size_t stage_size(int32_t il) const;
    void   copy   (int32_t il, int32_t e, expert_copy & c);
    void   release(int32_t il, int32_t e, uint64_t batch); // the device does not need it any more after this batch of uploads, 0: now

    // the way back: the device loses the expert. True if the store wants its weights from the device, which then writes them to c.up and c.down as they are
    // in the model file and calls arrives(). The store needs the stage until left is 0
    bool take_back(int32_t il, int32_t e, expert_copy & c);
    void arrives  (int32_t il, int32_t e, expert_copy & c, uint64_t batch); // they are there after this batch of the device

    // for tests: the rows of up and down that are not the same as in the model file
    void compare(int32_t il, int32_t e, const void * up, const void * down, std::vector<int32_t> & bad_up, std::vector<int32_t> & bad_down) const;

    struct impl;

private:
    explicit llama_moe_store(std::unique_ptr<impl> pimpl);
    std::unique_ptr<impl> pimpl;
};

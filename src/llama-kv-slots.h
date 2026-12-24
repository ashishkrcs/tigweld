#pragma once

#include "llama-memory.h"

#include <cstdint>
#include <functional>
#include <map>
#include <utility>
#include <vector>

// K and V of a long sequence in host memory, with a small store on the device for the rows that a sparse attention reads
//
// For one sequence with token i in cell i and an attention that reads listed blocks of kpool cells (see ggml_internal_qsa_rows).
// A large ubatch reads most of the cells: all of them are on the device then, cell c in row c of the tensors.
// A few tokens read a small part of the cells. With them the device only uses the first n_rows() rows of its tensors:
//   rows [0, kpool*n_cache):  the blocks that were read last, slot s has the rows from kpool*s on
//   the n_ring rows after it: the last cells of the sequence, cell c is in row kpool*n_cache + c % n_ring
// The rest of the device memory is free for another user, see llama_kv_cache::lend_cells.
//
// The op ggml_internal_kv_slots turns lists of cells into lists of rows. It reads the missing blocks from host memory, each takes the place of
// the block that was not used for the longest time. It also writes the rows of the new tokens to host memory, so all cells are there.
class llama_kv_slots {
public:
    struct layer {
        ggml_tensor * dev [2] = {}; // K and V on the device [n_embd, n_cells]
        ggml_tensor * host[2] = {}; // the same in host memory
        ggml_tensor * tab     = nullptr; // I32 on the device, see tab_reset
    };

    static constexpr uint32_t n_tokens_max = 8;
    static constexpr uint32_t n_tab_head   = 16;

    // dev: K and V of each layer. buft_host: memory that the device can read
    llama_kv_slots(const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & dev, uint32_t kpool, uint32_t n_cache, uint32_t n_ring,
            ggml_backend_buffer_type_t buft_host, bool no_alloc);

    uint32_t n_rows()  const { return kpool*n_cache + n_ring; }
    uint32_t n_cells() const { return n_size; }

    // waits until the device is done with the tensors
    void set_sync(std::function<void()> fn) { sync = std::move(fn); }

    // use(n): the next graphs use the first n rows of the tensors on the device, the memory of the others can go to another user
    using use_rows_cb = std::function<void(uint32_t n)>;

    // before the graph of an ubatch that writes the cells [c0, c1). n_all: the rows to use if all cells must be on the device
    // returns true if the graph must work on the slots
    bool prepare(uint32_t c0, uint32_t c1, uint32_t n_all, const use_rows_cb & use);

    // the cells from n on are gone
    void cut(uint32_t n);

    // before n cells are written into the tensors of target(): returns true if they go to host memory
    bool restore(uint32_t n);

    // the tensors that have all the cells
    ggml_tensor * all_cells(size_t il, int kv) const { return on_device ? layers[il].dev[kv] : layers[il].host[kv]; }

    // the current graphs work on the slots
    bool active() const { return in_slots; }

    uint32_t row_new(uint32_t cell) const { return kpool*n_cache + cell % n_ring; }

    // rows: I32 [n_res, n_tokens], first n_top blocks of kpool cells each, then single cells that are in the ring. returns the same lists with the rows of the store
    // cells: I32 [n_tokens], the cells of the tokens
    ggml_tensor * build_rows(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * cells, uint32_t n_top, size_t il) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const { return bufs.memory_breakdown(); }

private:
    const uint32_t kpool;
    const uint32_t n_cache;
    const uint32_t n_ring;
    uint32_t       n_size = 0;

    std::vector<layer> layers;
    llama_memory_bufs  bufs;

    std::function<void()> sync;

    bool     on_device  = true;  // the device has all cells in their rows
    bool     in_slots   = false; // the device has the store
    uint32_t n_host     = 0;     // the first cells that are also in host memory
    uint32_t ring_begin = 0;     // the first cell that a graph finds in the ring

    void copy(bool to_host, uint32_t from, uint32_t to) const;
    void ring_fill(uint32_t from, uint32_t to) const;

    // the table of a layer: the step, 3 counters, ring_begin (the op moves it in the same way), then from n_tab_head on
    // the slot of each block (-1: none), the block of each slot (-1: none) and the step of its last use
    // n: the first blocks that are in the slots with the same number
    void tab_reset(uint32_t n) const;

    // TIGWELD_KV_SLOTS_LOG=1: the counters of the tables
    void log(const char * what, uint32_t n, int64_t t_start_us) const;
};

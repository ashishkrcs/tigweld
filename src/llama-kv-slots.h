#pragma once

#include "llama-memory.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

// K and V of a long sequence in host memory, with only the rows on the device that a sparse attention reads
//
// For one sequence with token i in cell i and an attention that reads listed blocks of kpool cells (see ggml_internal_qsa_rows).
// A layer has n_rows() rows of K and V on the device. An ubatch uses them in one of these ways:
//   MODE_ROWS:  a short sequence. cell c is in row c, the host memory is not used
//   MODE_STORE: a few tokens, they read a small part of the cells. the rows of the layer are
//                 [0, kpool*n_cache):        the blocks that were read last, slot s has the rows from kpool*s on
//                 the n_ring rows after it:  the last cells of the sequence, cell c is in row kpool*n_cache + c % n_ring
//               the op ggml_internal_kv_slots turns the lists of cells into lists of rows. it reads the missing blocks from host memory,
//               each takes the place of the block that was not used for the longest time
//   MODE_STAGE: many tokens, they can read most of the cells. the attention works on the stage: K and V with one row per cell, all layers use it in turn.
//               the op ggml_internal_kv_stage reads the listed blocks of a layer from host memory
// The two ops also write the rows of the new tokens to host memory and to the ring, so all cells are in host memory and the store stays valid.
// Rows of the device memory that a mode does not need are free for another user, see llama_kv_cache::lend_cells and set_stage_use.
// The host memory grows and shrinks with the sequence if the backend can do it.
class llama_kv_slots {
public:
    enum mode {
        MODE_ROWS,
        MODE_STORE,
        MODE_STAGE,
    };

    struct layer {
        ggml_tensor * dev [2] = {}; // K and V on the device [n_embd, n_rows]
        ggml_tensor * host[2] = {}; // K and V in host memory [n_embd, n_cells]
        ggml_tensor * tab     = nullptr; // I32 on the device, see tab_reset
    };

    struct stage {
        explicit stage(bool no_alloc) : bufs(no_alloc) {}

        ggml_tensor *     kv[2] = {};      // K and V on the device [n_embd, n_cells]
        ggml_tensor *     work  = nullptr; // I32 [n_work_head + n_blocks] for the op
        uint32_t          n_use = 0;       // the rows that no other user has
        llama_memory_bufs bufs;
    };

    static constexpr uint32_t n_tokens_max = 8;
    static constexpr uint32_t n_tab_head   = 16;
    static constexpr uint32_t n_work_head  = 16;

    // dev: K and V of each layer. buft_host: memory that the device can read
    llama_kv_slots(const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & dev, uint32_t kpool, uint32_t n_cache, uint32_t n_ring, uint32_t n_cells,
            ggml_backend_buffer_type_t buft_host, bool no_alloc);

    uint32_t n_rows()  const { return kpool*n_cache + n_ring; }
    uint32_t n_cells() const { return n_size; }

    // before the first ubatch. other: the stage of a cache that never computes at the same time, it is used here too if it has the same rows
    void stage_init(const std::shared_ptr<stage> & other);
    const std::shared_ptr<stage> & get_stage() const { return st; }
    bool get_stage_own() const { return st_own; } // the stage was made here

    // use(n): the next graphs use the first n rows of the tensors on the device, the memory of the others can go to another user
    using use_rows_cb = std::function<void(uint32_t n)>;

    void set_stage_use(use_rows_cb fn) { stage_use = std::move(fn); }

    // waits until the device is done with the tensors
    void set_sync(std::function<void()> fn) { sync = std::move(fn); }

    // before the graph of an ubatch that writes the cells [c0, c1). n_pad: the rows to use in MODE_ROWS if there are as many
    // false: no host memory
    bool prepare(uint32_t c0, uint32_t c1, uint32_t n_pad, const use_rows_cb & use);

    // the mode of the last ubatch
    mode get_mode() const { return cur; }

    // the cells that host memory has after the last ubatch, 0 in MODE_ROWS
    uint32_t get_n_host() const { return n_host; }

    // the cells from n on are gone
    void cut(uint32_t n);

    // before n cells are written into the tensors of all_cells(), false: no host memory
    // rows = false: nothing is written, unpark has brought the rows
    bool restore(uint32_t n, bool rows = true);

    // K and V of a sequence that has left the store
    struct parked {
        ggml_backend_buffer_ptr buf;         // host memory with the layout of the store
        uint32_t                n_cells = 0;
        uint32_t                n_mem   = 0; // the cells that have memory

        std::vector<std::pair<size_t, size_t>> parts; // offset and size of the rows of all cells, K and V of each layer

        bool (*range_use)(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool use) = nullptr;

        // the memory of a part, it has no address before. nullptr: not possible
        void * get_part(size_t i) const;
    };

    // bytes of n cells in host memory
    size_t size_cells(uint32_t n) const;

    // bytes of host memory that n cells need on top of what the store has now
    size_t size_grow(uint32_t n) const;

    // RAM that growing stores can take now, ram_min() bytes stay for the system: this memory cannot be swapped out
    static size_t ram_room();
    static size_t ram_min(); // TIGWELD_KV_RAM_MIN_MIB, default 512

    // the rows can leave the store without a copy: they are in host memory that can move
    bool can_park() const { return range_move != nullptr && !on_device && n_host > 0; }

    // the rows of all cells leave, the first n_keep cells are copied and stay. nullptr: no memory, nothing has changed
    std::unique_ptr<parked> park(uint32_t n_keep);

    // memory for the rows of n cells, the caller fills the parts and then unpark brings them into the store. nullptr: no memory
    std::unique_ptr<parked> make_parked(uint32_t n) const;

    // the rows come back, those in the store are lost. false: no address, the store is empty then
    bool unpark(parked & p);

    // all_cells() has the tensors on the device
    bool get_on_device() const { return on_device; }

    // the tensors that have all the cells
    ggml_tensor * all_cells(size_t il, int kv) const { return on_device ? layers[il].dev[kv] : layers[il].host[kv]; }

    // the tensors that the graph of the current mode writes to and reads from
    ggml_tensor * graph_rows(size_t il, int kv) const { return cur == MODE_STAGE ? st->kv[kv] : layers[il].dev[kv]; }

    // the row in graph_rows() of a new token
    uint32_t row_new(uint32_t cell) const { return cur == MODE_STORE ? row_ring(cell) : cell; }

    // rows: I32 [n_res, n_lists], first blocks of kpool cells, then single cells, -1: none. cells: I32 [n_tokens], the cells of the tokens
    // MODE_STORE: n_top blocks per list. returns the same lists with the rows of the store
    // MODE_STAGE: returns the lists as they are, the stage has their cells
    // the rows of the tokens must be in graph_rows() before
    ggml_tensor * build_rows(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * cells, uint32_t n_top, size_t il) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    // MODE_ROWS for a sequence of n cells. one that gets a bit shorter stays in host memory. the store always needs more cells than the ring has
    bool fits_rows(uint32_t n) const { return n + (on_device ? 0 : std::min(n_ring/2, kpool*n_cache)) <= n_rows(); }

    const uint32_t kpool;
    const uint32_t n_cache;
    const uint32_t n_ring;
    const uint32_t n_size; // cells

    std::vector<layer>     layers;
    llama_memory_bufs      bufs;
    std::shared_ptr<stage> st;
    bool                   st_own = false;

    ggml_backend_buffer_type_t buft_dev;

    std::function<void()> sync;
    use_rows_cb           stage_use;

    mode     cur        = MODE_ROWS;
    bool     on_device  = true;       // cell c is in row c of the layers, else all cells are in host memory
    uint32_t n_host     = 0;          // the first cells that are in host memory
    bool     store_ok   = false;      // the store has the blocks of its tables and the last cells
    uint32_t n_store    = 0;          // the blocks of the tables with cells below it are right
    uint32_t ring_begin = 0;          // the first cell that a graph finds in the ring

    // the host memory of the first n_mem cells is there, see set_mem. without range_use it is there from the start
    using range_alloc_t = ggml_backend_buffer_t (*)(size_t size);
    using range_use_t   = bool (*)(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool use);
    using range_move_t  = void (*)(ggml_backend_buffer_t dst, ggml_backend_buffer_t src);

    range_alloc_t range_alloc = nullptr;
    range_use_t   range_use   = nullptr;
    range_move_t  range_move  = nullptr;
    uint32_t      n_mem       = 0;
    uint32_t      n_back      = 0; // the cells that unpark has brought, for restore

    ggml_backend_buffer_t buf_host() const { return layers[0].host[0]->buffer; }

    void set_parts(parked & p) const;

    // the offset of a tensor in the host memory
    static size_t host_offset(const ggml_tensor * t) { return (const char *) t->data - (const char *) ggml_backend_buffer_get_base(t->buffer); }

    // the first n cells need host memory, false: there is not enough
    bool set_mem(uint32_t n);

    uint32_t row_ring(uint32_t cell) const { return kpool*n_cache + cell % n_ring; }

    void use_stage(uint32_t n);

    void copy(bool to_host, uint32_t from, uint32_t to) const;
    void ring_fill(uint32_t from, uint32_t to) const;

    // the table of a layer: the step, 3 counters, ring_begin (the ops move it in the same way), then from n_tab_head on
    // the slot of each block (-1: none), the block of each slot (-1: none) and the step of its last use
    // in_place: the first n blocks are in the slots with the same number, else the blocks from n on leave the store
    void tab_reset(uint32_t n, bool in_place) const;

    // TIGWELD_KV_SLOTS_LOG=1: the counters of the tables
    void log(const char * what, uint32_t n, int64_t t_start_us) const;
};

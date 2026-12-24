#pragma once

#include "llama-memory-hybrid.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* for the packed layout, see kpool_pack */
                 uint32_t   n_ubatch = 0);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    bool get_can_shift() const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // true when the layout also keeps the graph inputs of its pools (TIGWELD_KPOOL_LISTS)
    bool kpool_keep_lists() const;

    // TIGWELD_KPOOL_PACK=1: another layout of the indexer cache, for one sequence in order mode that changes only at its end.
    // A raw key is read only by the ubatch that completes its pool, so the K tensor of a layer holds a ring of raw keys,
    // some pooled keys for the padded entries of a graph, then one pooled key per pool of the sequence
    // the rest of the tensor is free for others, see llama_kv_cache::lend_cells
    struct kpool_pack {
        uint32_t n_ring = 0; // rows [raw key | zeros], the row of a cell is cell % n_ring. 0: the layout is off
        uint32_t n_pad  = 0; // pooled keys of no pool, each padded entry of a graph writes its own

        // the cells with a valid raw key in the ring
        uint32_t raw_begin = 0;
        uint32_t raw_end   = 0;

        // TIGWELD_QSA_ONE=1: one op scores the pooled keys in place and lists the cells of the best pools (ggml_internal_qsa_rows)
        // it finds the visible pools from the cell of a token, so no input and no node has the length of the sequence
        bool one = false;

        // TIGWELD_QSA_SCAN=1: in a long sequence a few tokens find the best pools with a copy of the pooled keys that has fewer bits.
        // the op makes the copy, and makes it again for the pools that changed since its last run
        uint32_t scan_min  = 0; // pools from which on it is used, 0: no copy
        uint32_t scan_from = 0; // the first cell that changed
        std::map<int32_t, ggml_tensor *> scan_copy; // for each layer
    };

    // use the layout if it is possible, once and before the first use
    void kpool_pack_init(uint32_t n_ubatch, bool no_alloc);

    const kpool_pack & kpool_pack_get() const { return pack; }

    // the ubatch writes the raw keys of the cells [c0, c1)
    void kpool_pack_apply(uint32_t c0, uint32_t c1);

    // the number of the first pools that did not change since the last call, for a graph that runs the op with the copy
    uint32_t kpool_scan_next();

    // the marks of the last batch context: they are as large as the cache, a new batch must not clear them
    struct kpool_marks {
        std::vector<uint32_t> is_new;
        std::vector<uint32_t> rep_gen;
        uint32_t generation = 0;
    };

    kpool_marks kpool_marks_last;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    kpool_pack        pack;
    llama_memory_bufs pack_bufs;

    void kpool_scan_init();
    void kpool_scan_changed(uint32_t cell) { pack.scan_from = std::min(pack.scan_from, cell); }

    // the number of cells that are left after the removal of [p0, p1), false if cells after the removed ones stay
    bool kpool_pack_cut(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t & n_left) const;

    // true if the ring has the raw keys of the open pool of a sequence with n_cells cells
    bool kpool_pack_has_open(uint32_t n_cells) const;

    // an open pool without raw keys is an error, but a draft context can go on: one pooled key is wrong, that costs drafts and no text
    bool kpool_pack_can_lose() const;

    // true if the ubatches go to the end of the sequence, cell by cell
    bool kpool_pack_fits(const llama_kv_cache::slot_info_vec_t & sinfos) const;

    // the pooled keys and the last raw keys, after the state of the indexer cache
    void kpool_pack_write(llama_io_write_i & io, llama_state_seq_flags flags) const;
    void kpool_pack_read (llama_io_read_i  & io, llama_state_seq_flags flags, const llama_kv_cache::slot_info_vec_t & sinfos);

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<llama_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        // the per-token rows of a ubatch, nullptr if they go to the cache with cpy_k
        ggml_tensor * scatter_rows(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;
        // all pooled keys, the one of pool p is in row kpool_pack::n_pad + p with kpool_pack
        ggml_tensor * all_pooled() const { return pooled; }

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, const llama_memory_hybrid_idx & mem);

        ggml_context * ctx;
        ggml_tensor  * rows = nullptr; // only with kpool_pack
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // the rows of the per-token part for the tokens of the ubatch
    void set_input_kpool_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

    // with kpool_pack::one, cells (I32 [n_tokens]): the cell of each token, then the result of kpool_scan_next() if it has one more value
    const llama_memory_hybrid_idx::kpool_pack & kpool_pack_get() const { return mem->kpool_pack_get(); }
    void set_input_kpool_one(ggml_tensor * cells, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
                             const llama_ubatch * ubatch) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see llama_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // the inputs of set_input_kpool from a walk over all pools, or from the lists of the layout
    void set_input_kpool_walk(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                              ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                              const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const;
    void set_input_kpool_lists(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                               ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                               const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};

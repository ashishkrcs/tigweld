#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

// the index keys stay at 8 bits when K and V have 4
static ggml_type kpool_type(ggml_type type_k) {
    return type_k == GGML_TYPE_NVFP4 ? GGML_TYPE_Q8_0 : type_k;
}

// the layout of the K tensors of the indexer cache with TIGWELD_KPOOL_PACK=1, see kpool_pack
struct kpool_pack_layout {
    uint32_t n_ring  = 0; // 0: no such layout
    uint32_t n_pad   = 0;
    size_t   row_key = 0; // bytes of a key
    size_t   fixed   = 0; // bytes before the first pooled key
    uint32_t n_rows  = 0; // rows of 2 keys for all of it

    kpool_pack_layout(const llama_hparams & hparams, ggml_type type_k, uint32_t kv_size, uint32_t n_seq_max, uint32_t n_ubatch) {
        static const bool on = [] {
            const char * env = getenv("TIGWELD_KPOOL_PACK");
            return env != nullptr && atoi(env) != 0;
        }();
        const uint32_t kpool = hparams.indexer_kpool;
        if (!on || kpool == 0 || !hparams.indexer_kpool_by_order || hparams.indexer_kpool_row != 2 || n_seq_max != 1 || n_ubatch == 0) {
            return;
        }
        row_key = ggml_row_size(type_k, hparams.indexer_head_size);
        if (ggml_row_size(type_k, 2*hparams.indexer_head_size) != 2*row_key || row_key % kpool != 0 || kv_size % kpool != 0) {
            return;
        }
        // the rows before a ubatch are the open pool, more of them let the end of the sequence move back
        const uint32_t n_raw = GGML_PAD(n_ubatch + 256, 256);
        n_pad  = GGML_PAD(n_ubatch/kpool + 1, 64);
        fixed  = 2*row_key*n_raw + n_pad*row_key;
        n_rows = GGML_PAD(n_raw + (n_pad + kv_size/kpool + 1)/2, 64);
        if (n_rows > kv_size) {
            LLAMA_LOG_WARN("%s: the context is too small for the packed index keys\n", __func__);
            n_rows = 0;
            return;
        }
        n_ring = n_raw;
    }
};

static int env_int(const char * name, int def) {
    const char * env = getenv(name);
    return env != nullptr ? atoi(env) : def;
}

// TIGWELD_KV_RING: the number of the last cells that the K/V store has besides its blocks
static uint32_t kv_slots_ring() {
    return GGML_PAD(env_int("TIGWELD_KV_RING", 1024), 256);
}

// TIGWELD_KV_SLOTS=<blocks per layer>: K and V of long sequences are in host memory, see llama_kv_slots
// returns the rows of K and V per layer on the device, 0: one per cell
static uint32_t kv_slots_rows(const llama_hparams & hparams, ggml_type type_k, ggml_type type_v, bool v_trans, uint32_t kv_size, uint32_t n_seq_max, uint32_t n_ubatch) {
    const int n_env = env_int("TIGWELD_KV_SLOTS", 0);
    // the graphs have lists of blocks only with TIGWELD_QSA_ONE=1, which needs the packed index keys
    if (n_env <= 0 || env_int("TIGWELD_QSA_ONE", 0) == 0 || v_trans || kpool_pack_layout(hparams, kpool_type(type_k), kv_size, n_seq_max, n_ubatch).n_ring == 0) {
        return 0;
    }
    // the CUDA kernels copy words of 16 bytes and know blocks of 4 cells
    const uint32_t kpool = hparams.indexer_kpool;
    if (kpool != 4 || ggml_row_size(type_k, hparams.n_embd_k_gqa_max()) % 16 != 0 || ggml_row_size(type_v, hparams.n_embd_v_gqa_max()) % 16 != 0) {
        LLAMA_LOG_WARN("%s: the rows of K and V do not fit the kernels, no store\n", __func__);
        return 0;
    }
    // each token can read other blocks. a CUDA kernel has a list of all blocks in its shared memory
    const uint32_t n_blocks = std::max<uint32_t>(std::min(n_env, 12288), llama_kv_slots::n_tokens_max*hparams.indexer_top_k/kpool);
    const uint32_t n_rows   = kpool*n_blocks + kv_slots_ring();
    return n_rows < kv_size ? n_rows : 0;
}

// TIGWELD_KV_DEVICE_CELLS=<n>: K and V of long sequences are in host memory too, see llama_kv_pages
// only for one sequence and for an attention that reads listed cells, with one row per cell in each tensor
static std::shared_ptr<llama_kv_pages> make_pages(const llama_model & model, bool no_alloc, bool v_trans, bool offload, llama_swa_type swa_type, uint32_t kv_size, uint32_t n_seq_max,
        const std::function<bool(int32_t)> & filter_attn, const std::function<bool(int32_t)> & filter_idx) {
    const auto & hparams = model.hparams;
    if (no_alloc || v_trans || !offload || n_seq_max != 1 || swa_type != LLAMA_SWA_TYPE_NONE || filter_idx == nullptr || hparams.indexer_kpool != 0 || env_int("TIGWELD_INDEXER_LISTS", 0) == 0) {
        return nullptr;
    }
    ggml_backend_dev_t dev = nullptr;
    for (int32_t il = 0; il < (int32_t) hparams.n_layer_all; ++il) {
        if (!(filter_attn ? filter_attn(il) : !hparams.is_recr(il)) && !filter_idx(il)) {
            continue;
        }
        if (dev != nullptr && dev != model.dev_layer(il)) {
            LLAMA_LOG_WARN("%s: K and V are on more than one device, all cells stay there\n", __func__);
            return nullptr;
        }
        dev = model.dev_layer(il);
    }
    return dev != nullptr ? llama_kv_pages::create(dev, kv_size) : nullptr;
}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx,
                 uint32_t   n_ubatch) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr,
        filter_idx == nullptr ? 0 : kv_slots_rows(model.hparams, type_k, type_v, v_trans, kv_size, n_seq_max, n_ubatch),
        make_pages(model, no_alloc, v_trans, offload, swa_type, kv_size, n_seq_max, filter_attn, filter_idx)),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, kpool_type(type_k), type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", false, kpool_pack_layout(hparams_idx, kpool_type(type_k), kv_size, n_seq_max, n_ubatch).n_rows, 0,
            get_mem_attn()->get_pages());
    }()),
    pack_bufs(no_alloc) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        if (pack.n_ring > 0 && !kpool_pack_fits(heads_attn)) {
            LLAMA_LOG_ERROR("%s: the packed index keys need the cells in the order of the sequence\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
        pack.raw_begin = pack.raw_end = 0;
        kpool_scan_changed(0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t n_left = 0;
    if (pack.n_ring > 0) {
        if (!kpool_pack_cut(seq_id, p0, p1, n_left) || (!kpool_pack_has_open(n_left) && !kpool_pack_can_lose())) {
            LLAMA_LOG_ERROR("%s: cannot remove [%d, %d), the ring has the raw index keys of the cells [%u, %u)\n", __func__, p0, p1, pack.raw_begin, pack.raw_end);
            return false;
        }
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    if (pack.n_ring > 0) {
        pack.raw_end   = std::min(pack.raw_end,   n_left);
        pack.raw_begin = std::min(pack.raw_begin, pack.raw_end);
        kpool_scan_changed(n_left);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

bool llama_memory_hybrid_idx::get_can_shift() const {
    // the pooled keys are rotated, and the raw keys to make them again are gone
    return pack.n_ring == 0 && llama_memory_hybrid::get_can_shift();
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_ASSERT((pack.n_ring == 0 || shift == 0) && "the packed index keys cannot shift");

    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_ASSERT((pack.n_ring == 0 || d == 1) && "the packed index keys cannot shift");

    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
        for (const auto & buft_size : pack_bufs.memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
    if (pack.n_ring > 0) {
        kpool_pack_write(io, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }
        if (pack.n_ring > 0) {
            kpool_pack_read(io, flags, sinfos_attn);
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
        pack.raw_begin = pack.raw_end = 0;
        kpool_scan_changed(0);
    }
}

//
// the packed layout, see kpool_pack
//

void llama_memory_hybrid_idx::kpool_pack_init(uint32_t n_ubatch, bool no_alloc) {
    // the constructor has made the tensors for the layouts, see kpool_pack_layout and kv_slots_rows
    auto * attn = get_mem_attn();
    const uint32_t n_rows_kv = attn->get_layer_ids().empty() ? attn->get_size() : attn->get_k_storage(attn->get_layer_ids()[0])->ne[1];
    const bool     store     = n_rows_kv < attn->get_size();

    if (!mem_idx || mem_idx->get_layer_ids().empty()) {
        GGML_ASSERT(!store);
        return;
    }
    const ggml_tensor * k  = mem_idx->get_k_storage(mem_idx->get_layer_ids()[0]);
    const uint32_t kpool   = get_kpool();
    const uint32_t size    = mem_idx->get_size();
    const kpool_pack_layout lay(hparams_idx, k->type, size, mem_idx->get_n_seq_max(), n_ubatch);
    if (lay.n_ring == 0) {
        GGML_ASSERT(!store);
        return;
    }
    GGML_ASSERT(mem_idx->get_n_stream() == 1 && k->ne[1] == (int64_t) lay.n_rows && k->nb[1] == 2*lay.row_key);

    pack.n_ring = lay.n_ring;
    pack.n_pad  = lay.n_pad;
    mem_idx->set_k_layout(lay.fixed, lay.row_key/kpool);

    LLAMA_LOG_WARN("%s: TIGWELD_KPOOL_PACK = 1: %u raw index keys, %u + %u pooled keys, %.2f MiB per layer\n", __func__,
            pack.n_ring, pack.n_pad, size/kpool, ggml_nbytes(k)/1024.0/1024.0);

    if (env_int("TIGWELD_QSA_ONE", 0) != 0) {
        pack.one = true;
        mem_idx->set_full_views();
        attn->set_full_views();
        LLAMA_LOG_WARN("%s: TIGWELD_QSA_ONE = 1\n", __func__);
        kpool_scan_init();
    }
    if (store) {
        GGML_ASSERT(pack.one);
        const uint32_t n_last = kv_slots_ring();
        attn->slots_init(kpool, (n_rows_kv - n_last)/kpool, n_last, no_alloc);
    }
}

void llama_memory_hybrid_idx::kpool_scan_init() {
    // for shorter sequences the op with the keys themselves is as fast
    const uint32_t n_min  = std::max(1, env_int("TIGWELD_QSA_SCAN_MIN", 16384));
    const uint32_t n_pool = mem_idx->get_size()/get_kpool();
    if (env_int("TIGWELD_QSA_SCAN", 0) == 0 || get_kpool() != 4 || n_pool <= n_min) {
        return;
    }
    // the bytes of the CUDA kernel, see qs_copy_size: a head, then groups of 128 keys
    const size_t head  = 256 + 32768;
    const size_t group = 8832;
    const size_t fixed = head + group;
    const size_t row   = 18; // per cell, a bit more than the 17.25 of the groups

    const auto & ids = mem_idx->get_layer_ids();
    ggml_init_params params = { ids.size()*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    for (const uint32_t il : ids) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, fixed + row*mem_idx->get_size());
        ggml_format_name(t, "cache_idx_scan_l%d", il);
        pack.scan_copy[il] = t;
        mem_idx->lend_also(t, fixed, row);
    }
    const ggml_tensor * t = pack.scan_copy.begin()->second;
    pack_bufs.emplace(std::move(ctx), ggml_backend_buffer_get_type(mem_idx->get_k_storage(ids[0])->buffer), "indexer scan");
    pack.scan_min = n_min;

    LLAMA_LOG_WARN("%s: TIGWELD_QSA_SCAN = 1: a 4-bit copy of the pooled keys from %u pools on, %.2f MiB per layer\n", __func__, n_min, ggml_nbytes(t)/1024.0/1024.0);
}

uint32_t llama_memory_hybrid_idx::kpool_scan_next() {
    const uint32_t res = std::min(pack.scan_from, mem_idx->get_size())/get_kpool();
    pack.scan_from = UINT32_MAX;
    return res;
}

bool llama_memory_hybrid_idx::kpool_pack_has_open(uint32_t n_cells) const {
    const uint32_t n_open = n_cells % get_kpool();
    return n_open == 0 || (n_cells - n_open >= pack.raw_begin && n_cells <= pack.raw_end);
}

bool llama_memory_hybrid_idx::kpool_pack_can_lose() const {
    return get_mem_recr()->is_empty();
}

void llama_memory_hybrid_idx::kpool_pack_apply(uint32_t c0, uint32_t c1) {
    GGML_ASSERT(c0 < c1 && c1 - c0 <= pack.n_ring);

    if (!kpool_pack_has_open(c0)) {
        GGML_ASSERT(kpool_pack_can_lose() && "the raw index keys of the open pool are gone");
        LLAMA_LOG_WARN("%s: the raw index keys before cell %u are gone, a pooled key of this draft context is wrong\n", __func__, c0);
    }

    const bool follows = c0 >= pack.raw_begin && c0 <= pack.raw_end;
    pack.raw_begin = std::max(follows ? pack.raw_begin : c0, c1 - std::min(c1, pack.n_ring));
    pack.raw_end   = c1;
    kpool_scan_changed(c0);
}

bool llama_memory_hybrid_idx::kpool_pack_cut(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t & n_left) const {
    const auto & cells = mem_idx->get_cells(0).seq_pos_get(0);

    n_left = (uint32_t) cells.size();
    if (seq_id > 0 || cells.empty()) {
        return true;
    }
    const auto first = cells.lower_bound(std::make_pair(std::max<llama_pos>(p0, 0), 0u));
    if (first == cells.end() || (p1 >= 0 && first->first >= p1)) {
        return true; // no cell in the range
    }
    if (p1 >= 0 && cells.back().first >= p1) {
        return false;
    }
    n_left = first->second;
    return true;
}

bool llama_memory_hybrid_idx::kpool_pack_fits(const llama_kv_cache::slot_info_vec_t & sinfos) const {
    uint32_t n = (uint32_t) mem_idx->get_cells(0).seq_pos_get(0).size();
    for (const auto & sinfo : sinfos) {
        if (sinfo.n_stream() != 1 || sinfo.size() > pack.n_ring) {
            return false;
        }
        for (const uint32_t c : sinfo.idxs[0]) {
            if (c != n++) {
                return false;
            }
        }
    }
    return true;
}

// calls f(row, n) for the rows of the ring with the cells [c0, c1)
template <typename F>
static void kpool_ring_runs(uint32_t n_ring, uint32_t c0, uint32_t c1, F f) {
    while (c0 < c1) {
        const uint32_t row = c0 % n_ring;
        const uint32_t n   = std::min(c1 - c0, n_ring - row);
        f(row, n);
        c0 += n;
    }
}

struct kpool_pack_state {
    uint32_t kpool;
    uint32_t n_cells;
    uint32_t n_pool;
    uint32_t n_raw;
};

void llama_memory_hybrid_idx::kpool_pack_write(llama_io_write_i & io, llama_state_seq_flags flags) const {
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;

    // a partial state goes back into a cache that still has its pooled keys, but the ring moves on
    kpool_pack_state st = { get_kpool(), 0, 0, 0 };
    if (!io.layout_only()) {
        st.n_cells = (uint32_t) mem_idx->get_cells(0).seq_pos_get(0).size();
        st.n_pool  = partial ? 0 : st.n_cells/st.kpool;
        st.n_raw   = std::min(st.n_cells - std::min(st.n_cells, pack.raw_begin), partial ? 16u : 64u);
    }
    io.write(&st, sizeof(st));

    for (const uint32_t il : mem_idx->get_layer_ids()) {
        ggml_tensor * k = mem_idx->get_k_storage(il);
        const size_t row     = k->nb[1];
        const size_t row_key = row/2;
        if (st.n_pool > 0) {
            io.write_tensor(k, pack.n_ring*row + pack.n_pad*row_key, st.n_pool*row_key);
        }
        kpool_ring_runs(pack.n_ring, st.n_cells - st.n_raw, st.n_cells, [&](uint32_t i, uint32_t n) {
            io.write_tensor(k, i*row, n*row);
        });
    }
}

void llama_memory_hybrid_idx::kpool_pack_read(llama_io_read_i & io, llama_state_seq_flags flags, const llama_kv_cache::slot_info_vec_t & sinfos) {
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;

    kpool_pack_state st;
    io.read(&st, sizeof(st));

    bool ok = st.kpool == get_kpool() && st.n_cells <= mem_idx->get_size() && st.n_raw <= std::min(st.n_cells, pack.n_ring);
    if (partial) {
        ok = ok && st.n_pool == 0;
    } else {
        // the restored cells must be the first ones, in the order of the sequence
        const bool empty = sinfos.empty() || sinfos[0].empty();
        ok = ok && st.n_pool == st.n_cells/std::max(1u, st.kpool) && st.n_cells == (empty ? 0 : (uint32_t) sinfos[0].size()) &&
            st.n_cells == mem_idx->get_cells(0).seq_pos_get(0).size() && (empty || (sinfos[0].is_contiguous() && sinfos[0].head() == 0));
    }
    if (!ok) {
        throw std::runtime_error("failed to restore the packed index keys");
    }

    for (const uint32_t il : mem_idx->get_layer_ids()) {
        ggml_tensor * k = mem_idx->get_k_storage(il);
        const size_t row     = k->nb[1];
        const size_t row_key = row/2;
        if (st.n_pool > 0) {
            io.read_tensor(k, pack.n_ring*row + pack.n_pad*row_key, st.n_pool*row_key);
        }
        kpool_ring_runs(pack.n_ring, st.n_cells - st.n_raw, st.n_cells, [&](uint32_t i, uint32_t n) {
            io.read_tensor(k, i*row, n*row);
        });
    }

    kpool_scan_changed(partial ? st.n_cells : 0);

    // a partial state of a cell that is still in the ring changes nothing
    if (!partial || st.n_cells - st.n_raw < pack.raw_begin || st.n_cells > pack.raw_end) {
        pack.raw_begin = st.n_cells - st.n_raw;
        pack.raw_end   = st.n_cells;
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // the graph inputs of the pools, only with kpool_keep_lists()
        std::vector<int32_t> reps;    // cell of the pooled key of each pool
        std::vector<int32_t> members; // the cells of each pool
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;

    // per cell, the pools that keep their pooled key there, only with kpool_keep_lists()
    std::vector<uint16_t> n_rep;

    // the lists follow sq.pools: drop the pools from n on
    void lists_cut(seq & sq, size_t n, uint32_t kpool) {
        for (size_t i = n; i < sq.reps.size(); ++i) {
            --n_rep[sq.reps[i]];
        }
        if (n < sq.reps.size()) {
            sq.reps.resize(n);
            sq.members.resize(n*kpool);
        }
    }

    void lists_append(seq & sq, uint32_t kpool) {
        for (size_t i = sq.reps.size(); i < sq.pools.size(); ++i) {
            const auto * cells = sq.cells.data() + sq.pools[i];
            for (uint32_t k = 0; k < kpool; ++k) {
                sq.members.push_back((int32_t) cells[k].second);
            }
            sq.reps.push_back((int32_t) cells[kpool - 1].second);
            ++n_rep[sq.reps.back()];
        }
    }
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    // the marked pools, only with kpool_keep_lists()
    struct new_pool {
        uint32_t     i; // index over the pools of all sequences
        llama_seq_id seq_id;
        uint32_t     k; // index in the sequence
    };
    std::vector<new_pool> new_pools;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// TIGWELD_KPOOL_LISTS=1: the cell lists of the pools grow with the layout, a graph does not walk over the whole
// context for its inputs. 2: also build the inputs the other way and compare.
// a path: on while this file exists, to measure both ways in one process
int kpool_lists_mode() {
    static const char * env = getenv("TIGWELD_KPOOL_LISTS");
    static const int mode = [] {
        const int res = env == nullptr ? 0 : env[0] == '/' ? 1 : atoi(env);
        if (res != 0) {
            LLAMA_LOG_WARN("TIGWELD_KPOOL_LISTS = %s\n", env);
        }
        return res;
    }();
    return mode;
}

bool kpool_lists_on() {
    static const char * env = getenv("TIGWELD_KPOOL_LISTS");
    std::error_code ec;
    return kpool_lists_mode() != 0 && (env[0] != '/' || std::filesystem::exists(env, ec));
}

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool, uint32_t kpool) {
    // with TIGWELD_KV_PAD the pools grow in the steps of the cells, else they would change the graph more often
    const uint32_t n_cells = llama_kv_cache::get_n_pad();
    const uint32_t n_pad   = n_cells > 256 && (kpool & (kpool - 1)) == 0 ? std::max<uint32_t>(64u, n_cells/kpool) : 64u;

    return GGML_PAD(n_pool + 1, n_pad);
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    const bool lists = kpool_keep_lists();
    if (lists && lay.n_rep.empty()) {
        lay.n_rep.resize(mem_idx->get_size(), 0);
    }

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
                if (lists) {
                    lay.lists_cut(sq, sq.pools.size(), kpool);
                }
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
            if (lists) {
                lay.lists_cut(sq, 0, kpool);
            }
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        if (lists) {
            lay.lists_append(sq, kpool);
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

// in order mode only, and with one stream the cell of a sequence is the cell of the cache
bool llama_memory_hybrid_idx::kpool_keep_lists() const {
    return kpool_lists_mode() != 0 && mem_idx && mem_idx->get_n_stream() == 1 && get_kpool() > 0 && get_kpool_by_order();
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? mem_idx->get_n_seq_max() : mem_idx->get_n_stream()));
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        st.n_pool_real = std::max(st.n_pool_real, mem->kpool_n_max());
        st.n_pool_ub   = st.n_pool_real;
        // with the packed layout a ubatch pools only the blocks that it completes, else also all blocks of a restored state
        st.n_new   = mem->kpool_pack_get().n_ring > 0 ? std::min(st.n_pool_real, mem->kpool_pack_get().n_pad) : st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() {
    if (mem == nullptr || !kpool_st || !mem->kpool_keep_lists()) {
        return;
    }

    auto & last = mem->kpool_marks_last;
    if (kpool_st->rep_gen.size() > last.rep_gen.size()) {
        std::swap(last.is_new,     kpool_st->is_new);
        std::swap(last.rep_gen,    kpool_st->rep_gen);
        std::swap(last.generation, kpool_st->generation);
    }
}

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res && ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
            if (mem->kpool_keep_lists() && kpool_lists_on()) {
                auto & last = mem->kpool_marks_last;
                std::swap(last.is_new,     kpool_st->is_new);
                std::swap(last.rep_gen,    kpool_st->rep_gen);
                std::swap(last.generation, kpool_st->generation);
            }
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, const llama_memory_hybrid_idx & mem) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const auto & pack = mem.kpool_pack_get();
    if (pack.n_ring > 0) {
        const int64_t n_pool = mem.get_mem_idx()->get_size()/mem.get_kpool();
        rows     = ggml_view_2d(ctx, k, k->ne[0], pack.n_ring, k->nb[1], 0);
        key_gate = ggml_view_2d(ctx, k, n_tok,    pack.n_ring, k->nb[1], 0);
        pooled   = ggml_view_2d(ctx, k, n_embd,   pack.n_pad + n_pool, ggml_row_size(k->type, n_embd), pack.n_ring*k->nb[1]);
        return;
    }

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_rows(ggml_tensor * values, ggml_tensor * idxs) const {
    if (rows == nullptr) {
        return nullptr;
    }
    // the same nodes as llama_kv_cache::cpy_k
    return ggml_set_rows(ctx, rows, ggml_view_2d(ctx, values, rows->ne[0], values->ne[2], values->nb[2], 0), idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd, *mem);
}

void llama_memory_hybrid_idx_context::set_input_kpool_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    get_idx()->set_input_k_idxs(dst, ubatch);

    if (const uint32_t n_ring = mem->kpool_pack_get().n_ring) {
        int64_t * rows = (int64_t *) dst->data;
        for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
            rows[i] %= n_ring;
        }
    }
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    const bool lists = mem->kpool_keep_lists();
    st.new_pools.clear();

    // the packed layout changes only at the end of the sequence, there the ubatch completes the pools again
    const bool packed = mem->kpool_pack_get().n_ring > 0;

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
            if (lists) {
                st.new_pools.push_back({ (uint32_t) (pool_start[s] + k), s, (uint32_t) k });
            }
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN || packed) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const uint32_t c = sinfo->idxs[i / n_tps][i % n_tps];
                const int64_t  r = kpool_rank(sq.cells, p, c);
                GGML_ASSERT(r >= 0 && (!packed || r == (int64_t) c));
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = mem->kpool_n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real, kpool) - 1, n_pool_max})});

    if (packed) {
        GGML_ASSERT(st.n_new_g <= mem->kpool_pack_get().n_pad);
        mem->kpool_pack_apply(sinfo->idxs[0].front(), sinfo->idxs[0].back() + 1);
    }

    // the order of the pools in the layout
    std::sort(st.new_pools.begin(), st.new_pools.end(), [](const auto & a, const auto & b) { return a.i < b.i; });
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub, mem->get_kpool());
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    // the lists have no interval form of the mask (TIGWELD_POOL_RANGE), only large batches use it
    if (!mem->kpool_keep_lists() || sel_mask != nullptr || (pool_mask != nullptr && pool_mask->type == GGML_TYPE_I32) || !kpool_lists_on()) {
        set_input_kpool_walk(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos);
        return;
    }

    set_input_kpool_lists(pool_cells, pool_idxs, pool_mask, tail_idxs, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos);
    if (kpool_lists_mode() < 2) {
        return;
    }

    // the check: both ways must write the same bytes
    std::vector<ggml_tensor *> inputs = { pool_cells, pool_idxs, pool_mask, tail_idxs, new_pool_idxs, new_pool_rep };
    if (new_pool_pos != nullptr) {
        inputs.push_back(new_pool_pos);
    }
    std::vector<std::vector<uint8_t>> res;
    for (const ggml_tensor * t : inputs) {
        const uint8_t * data = (const uint8_t *) t->data;
        res.emplace_back(data, data + ggml_nbytes(t));
    }
    set_input_kpool_walk(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos);
    for (size_t i = 0; i < inputs.size(); ++i) {
        GGML_ASSERT(memcmp(res[i].data(), inputs[i]->data, res[i].size()) == 0 && "the lists of the pools are wrong");
    }

    static std::atomic<uint64_t> n_checked = 0;
    const uint64_t n = ++n_checked;
    if ((n & (n - 1)) == 0) {
        LLAMA_LOG_WARN("%s: %llu graphs checked, %u pools\n", __func__, (unsigned long long) n, kpool_cur().n_pool_real);
    }
}

void llama_memory_hybrid_idx_context::set_input_kpool_lists(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    const auto * idx = mem->get_mem_idx();
    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t kpool    = mem->get_kpool();
    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    const uint32_t n_new_g  = st.n_new_g;
    const int32_t  sentinel = (int32_t) get_idx()->get_n_kv();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub, kpool));
    GGML_ASSERT(n_new == st.new_pools.size());
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g && new_pool_rep->ne[0] == (int64_t) n_new_g);
    for (const ggml_tensor * t : { pool_cells, pool_idxs, pool_mask, tail_idxs, new_pool_idxs, new_pool_rep }) {
        GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
    }

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * tidx  = (int32_t *) tail_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;

    // with the packed layout pool k has its pooled key in row n_pad + k, there is one sequence
    const auto & pack = mem->kpool_pack_get();

    // the pools of the ubatch's sequences, one sequence after the other
    std::vector<llama_seq_id> seqs(ubatch->seq_id_unq, ubatch->seq_id_unq + ubatch->n_seqs_unq);
    std::sort(seqs.begin(), seqs.end());

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;
    uint32_t n_ip = 0;
    for (const llama_seq_id s : seqs) {
        const auto & sq = lay.seqs[s];
        GGML_ASSERT(n_ip + sq.reps.size() < n_pool && sq.reps.size() == sq.pools.size());
        pool_start[s] = n_ip;
        if (pack.n_ring > 0) {
            std::iota(pcell + n_ip, pcell + n_ip + sq.reps.size(), (int32_t) pack.n_pad);
        } else {
            std::copy(sq.reps.begin(), sq.reps.end(), pcell + n_ip);
        }
        std::copy(sq.members.begin(), sq.members.end(), pidx  + (size_t) n_ip*kpool);
        n_ip += (uint32_t) sq.reps.size();
    }

    // the padded pools read a finite K row, a cell of this ubatch is written before any read
    uint32_t dummy_cell = 0;
    {
        const auto & cells = lay.seqs[ubatch->seq_id[0][0]].cells;
        const auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = it->second;
        std::fill(pcell + n_ip, pcell + n_pool, pack.n_ring > 0 ? 0 : (int32_t) dummy_cell);
        std::fill(pidx + (size_t) n_ip*kpool, pidx + (size_t) n_pool*kpool, sentinel);
    }

    for (uint32_t i = 0; i < n_new; ++i) {
        const auto & sq = lay.seqs[st.new_pools[i].seq_id];
        const size_t k  = st.new_pools[i].k;
        std::copy_n(sq.members.begin() + k*kpool, kpool, nidx + (size_t) i*kpool);
        nrep[i] = sq.reps[k];
        if (pack.n_ring > 0) {
            for (uint32_t m = 0; m < kpool; ++m) {
                nidx[(size_t) i*kpool + m] %= pack.n_ring;
            }
            nrep[i] = pack.n_pad + k;
        }
    }

    // the padded entries, see set_input_kpool_walk
    if (pack.n_ring > 0) {
        std::fill(nidx + (size_t) n_new*kpool, nidx + (size_t) n_new_g*kpool, (int32_t) (dummy_cell % pack.n_ring));
        std::iota(nrep + n_new, nrep + n_new_g, (int64_t) 0);
    }
    size_t pad_cell = 0;
    for (uint32_t i = n_new; i < n_new_g && pack.n_ring == 0; ++i, ++pad_cell) {
        while (pad_cell < lay.n_rep.size() && lay.n_rep[pad_cell] != 0) {
            ++pad_cell;
        }
        GGML_ASSERT(pad_cell < lay.n_rep.size());
        std::fill_n(nidx + (size_t) i*kpool, kpool, (int32_t) pad_cell);
        nrep[i] = (int64_t) pad_cell;
    }

    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer) && new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
        int32_t * npos = (int32_t *) new_pool_pos->data;
        std::fill(npos, npos + 4*(size_t) n_new_g, 0);
        for (uint32_t i = 0; i < n_new; ++i) {
            const llama_seq_id s = st.new_pools[i].seq_id;
            const auto & sq = lay.seqs[s];
            const auto & c  = sq.cells[sq.pools[st.new_pools[i].k]];
            const auto & e  = idx->get_cells(s).ext_get(c.second);
            npos[0*n_new_g + i] = c.first;
            npos[1*n_new_g + i] = e.y;
            npos[2*n_new_g + i] = e.x;
            npos[3*n_new_g + i] = c.first;
        }
    }

    // a token sees the pools and the tail up to its own rank in the sequence
    const auto &   sinfo = sinfos_kpool[i_cur];
    const uint32_t n_tps = (uint32_t) sinfo.size();

    auto fill_rows = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const auto & sq = lay.seqs[s];

            const int64_t rank = kpool_rank(sq.cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank >= 0);

            const uint32_t p0 = pool_start[s];
            const uint32_t p1 = p0 + std::min((uint32_t) sq.pools.size(), (uint32_t) ((rank + 1)/kpool));
            T * row = data + (size_t) i*n_pool;
            std::fill(row,      row + p0,     drop);
            std::fill(row + p0, row + p1,     keep);
            std::fill(row + p1, row + n_pool, drop);

            const uint32_t n_tail = (uint32_t) ((rank + 1) % kpool);
            for (uint32_t k = 0; k < kpool - 1; ++k) {
                tidx[(size_t) i*(kpool - 1) + k] = k < n_tail ? (int32_t) sq.cells[rank - k].second : sentinel;
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_rows((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_rows((float *) pool_mask->data);
    }
}

void llama_memory_hybrid_idx_context::set_input_kpool_one(ggml_tensor * cells, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
        const llama_ubatch * ubatch) const {
    const auto & pack = mem->kpool_pack_get();
    const auto & st   = kpool_cur();
    const auto & idxs = sinfos_kpool[i_cur].idxs[0];

    for (const ggml_tensor * t : { cells, new_pool_idxs, new_pool_rep, new_pool_pos }) {
        GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
    }
    const bool scan = cells->ne[0] == (int64_t) ubatch->n_tokens + 1;
    GGML_ASSERT(pack.one && idxs.size() == ubatch->n_tokens && (scan || cells->ne[0] == (int64_t) ubatch->n_tokens));

    std::copy(idxs.begin(), idxs.end(), (int32_t *) cells->data);
    if (scan) {
        ((int32_t *) cells->data)[idxs.size()] = (int32_t) mem->kpool_scan_next();
    }

    // the cells follow each other, pool p has the cells from kpool*p on: these are the pools that the ubatch completes
    const uint32_t kpool = mem->get_kpool();
    const uint32_t c0    = idxs.front();
    const uint32_t p0    = c0/kpool;
    const uint32_t n_new = (idxs.back() + 1)/kpool - p0;
    const uint32_t n_new_g = st.n_new_g;
    GGML_ASSERT(n_new == st.n_new);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g && new_pool_rep->ne[0] == (int64_t) n_new_g && new_pool_pos->ne[0] == 4*(int64_t) n_new_g);

    const auto & kv_cells = mem->get_mem_idx()->get_cells(0);

    int32_t * nidx = (int32_t *) new_pool_idxs->data;
    int64_t * nrep = (int64_t *) new_pool_rep->data;
    int32_t * npos = (int32_t *) new_pool_pos->data;
    for (uint32_t i = 0; i < n_new_g; ++i) {
        // the padded entries write rows of their own
        const bool     live  = i < n_new;
        const uint32_t first = live ? kpool*(p0 + i) : c0;
        for (uint32_t m = 0; m < kpool; ++m) {
            nidx[(size_t) i*kpool + m] = (first + (live ? m : 0)) % pack.n_ring;
        }
        nrep[i] = live ? pack.n_pad + p0 + i : i - n_new;

        // a pooled key is rotated to the M-RoPE position of its first member
        const llama_pos p = live ? kv_cells.pos_get(first) : 0;
        const auto      e = live ? kv_cells.ext_get(first) : llama_kv_cell_ext{};
        npos[0*n_new_g + i] = p;
        npos[1*n_new_g + i] = e.y;
        npos[2*n_new_g + i] = e.x;
        npos[3*n_new_g + i] = p;
    }
}

void llama_memory_hybrid_idx_context::set_input_kpool_walk(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(pool_mask == nullptr || ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub, kpool));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask == nullptr || (pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens));
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // with the packed layout pool k has its pooled key in row n_pad + k, there is one sequence
    const auto & pack = mem->kpool_pack_get();

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    const int64_t c = gcell(sq, sq.cells[j + k].second);
                    nidx[(size_t) i_new*kpool + k] = (int32_t) (pack.n_ring > 0 ? c % pack.n_ring : c);
                }
                nrep[i_new] = pack.n_ring > 0 ? pack.n_pad + (int64_t) pi : gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) (pack.n_ring > 0 ? pack.n_pad + (int64_t) pi : gcell(sq, rep));
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (pack.n_ring > 0) {
        // here they have rows of their own
        for (uint32_t i = n_new; i < n_new_g; ++i) {
            std::fill_n(nidx + (size_t) i*kpool, kpool, (int32_t) (dummy_cell % pack.n_ring));
            nrep[i] = i - n_new;
        }
    } else if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = pack.n_ring > 0 ? 0 : (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it: nv pools from p0 on
    const auto visible = [&](uint32_t i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];

        const uint32_t p0 = seq_pool_start[s];
        const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
        const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
            (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
        return std::make_pair(p0, nv);
    };
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const auto [p0, nv] = visible(i);
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask == nullptr) {
        GGML_ASSERT(gm == nullptr);
    } else if (pool_mask->type == GGML_TYPE_I32) {
        GGML_ASSERT(gm == nullptr);
        int32_t * range = (int32_t *) pool_mask->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto [p0, nv] = visible(i);
            range[2*i + 0] = (int32_t) p0;
            range[2*i + 1] = (int32_t) nv;
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

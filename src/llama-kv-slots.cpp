#include "llama-kv-slots.h"

#include "llama-ext.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

static ggml_context_ptr new_ctx(size_t n_tensors) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    GGML_ASSERT(ctx);
    return ctx;
}

llama_kv_slots::llama_kv_slots(const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & dev, uint32_t kpool, uint32_t n_cache, uint32_t n_ring, uint32_t n_cells,
        ggml_backend_buffer_type_t buft_host, bool no_alloc) :
    kpool(kpool), n_cache(n_cache), n_ring(n_ring), n_size(n_cells), bufs(no_alloc) {
    GGML_ASSERT(!dev.empty() && n_ring % kpool == 0 && n_ring >= 2*n_tokens_max && n_size % kpool == 0 && n_rows() < n_size);

    auto ctx_host = new_ctx(2*dev.size());
    auto ctx_tab  = new_ctx(dev.size());

    for (const auto & [k, v] : dev) {
        GGML_ASSERT(k != nullptr && v != nullptr);
        layer l;
        l.dev[0] = k;
        l.dev[1] = v;
        for (int i = 0; i < 2; ++i) {
            const ggml_tensor * t = l.dev[i];
            // the layers have the same rows, so they can share the stage
            GGML_ASSERT(t->ne[1] == n_rows() && t->ne[2] == 1 && t->nb[1] == ggml_row_size(t->type, t->ne[0]));
            GGML_ASSERT(layers.empty() || (t->type == layers[0].dev[i]->type && t->ne[0] == layers[0].dev[i]->ne[0]));
            l.host[i] = ggml_new_tensor_2d(ctx_host.get(), t->type, t->ne[0], n_size);
            ggml_format_name(l.host[i], "%s_host", t->name);
        }
        l.tab = ggml_new_tensor_1d(ctx_tab.get(), GGML_TYPE_I32, n_tab_head + n_size/kpool + 2*n_cache);
        ggml_format_name(l.tab, "%s_slots", k->name);
        layers.push_back(l);
    }

    // K and V of all layers are on one device
    buft_dev = no_alloc ? buft_host : ggml_backend_buffer_get_type(dev[0].first->buffer);
    for (const auto & l : layers) {
        GGML_ASSERT(no_alloc || (ggml_backend_buffer_get_type(l.dev[0]->buffer) == buft_dev && ggml_backend_buffer_get_type(l.dev[1]->buffer) == buft_dev));
    }

    // TIGWELD_KV_GROW=0: host memory for all cells from the start
    static const bool grow = getenv("TIGWELD_KV_GROW") == nullptr || atoi(getenv("TIGWELD_KV_GROW")) != 0;
    ggml_backend_dev_t dev_kv = no_alloc || !grow ? nullptr : ggml_backend_buft_get_device(buft_dev);
    if (dev_kv != nullptr) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev_kv);
        range_alloc = (range_alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_range_alloc");
        ggml_backend_buffer_ptr buf(range_alloc != nullptr ? range_alloc(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_host.get(), ggml_backend_cpu_buffer_type())) : nullptr);
        if (buf) {
            range_use  = (range_use_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_range_use");
            range_move = (range_move_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_range_move");
            ggml_tallocr talloc = ggml_tallocr_new(buf.get());
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                GGML_ASSERT(ggml_tallocr_alloc(&talloc, t) == GGML_STATUS_SUCCESS);
            }
            bufs.bufs.emplace_back(std::move(ctx_host), std::move(buf));
        }
    }
    if (range_use == nullptr) {
        bufs.emplace(std::move(ctx_host), buft_host, "kv slots host");
        n_mem = n_size;
    }
    bufs.emplace(std::move(ctx_tab), buft_dev, "kv slots");

    const double mib = layers.size()*(dev[0].first->nb[1] + dev[0].second->nb[1])/1024.0/1024.0;
    LLAMA_LOG_WARN("%s: %zu layers, %u blocks of %u cells and the last %u cells on the device, %.1f MiB in place of %.1f\n", __func__,
            layers.size(), n_cache, kpool, n_ring, mib*n_rows(), mib*n_size);
}

bool llama_kv_slots::set_mem(uint32_t n) {
    // some room stays, so a sequence that gets shorter and longer again does not work on its memory each time
    const uint32_t n_max = n == 0 ? 0 : std::min(n + std::max(n/4, 16384u), n_size);
    if (range_use == nullptr || (n <= n_mem && n_mem <= n_max)) {
        return true;
    }
    const bool     more  = n > n_mem;
    const uint32_t n_new = more ? std::min(GGML_PAD(n, 4096), n_size) : n_max;
    if (!more && sync) {
        sync();
    }
    if (more && ram_room() < size_cells(n_new - n_mem)) {
        LLAMA_LOG_ERROR("%s: not enough RAM for K and V of %u cells\n", __func__, n_new);
        return false;
    }
    for (const auto & l : layers) {
        for (const ggml_tensor * t : l.host) {
            const size_t offs = host_offset(t);
            if (more) {
                if (!range_use(t->buffer, offs + n_mem*t->nb[1], (n_new - n_mem)*t->nb[1], true)) {
                    LLAMA_LOG_ERROR("%s: no host memory for %u cells\n", __func__, n_new);
                    return false;
                }
            } else {
                range_use(t->buffer, offs + n_new*t->nb[1], (n_size - n_new)*t->nb[1], false);
            }
        }
    }
    n_mem = n_new;
    return true;
}

void llama_kv_slots::stage_init(const std::shared_ptr<stage> & other) {
    GGML_ASSERT(!st);
    const auto & dev = layers[0].dev;

    if (other && other->bufs.no_alloc == bufs.no_alloc) {
        bool same = true;
        for (int i = 0; i < 2; ++i) {
            const ggml_tensor * t = other->kv[i];
            same = same && t->type == dev[i]->type && t->ne[0] == dev[i]->ne[0] && t->ne[1] == n_size && (bufs.no_alloc || ggml_backend_buffer_get_type(t->buffer) == buft_dev);
        }
        if (same) {
            st = other;
            return;
        }
    }

    st     = std::make_shared<stage>(bufs.no_alloc);
    st_own = true;
    auto ctx = new_ctx(3);
    for (int i = 0; i < 2; ++i) {
        st->kv[i] = ggml_new_tensor_2d(ctx.get(), dev[i]->type, dev[i]->ne[0], n_size);
        ggml_format_name(st->kv[i], "cache_%s_stage", i == 0 ? "k" : "v");
    }
    st->work = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_work_head + n_size/kpool);
    ggml_set_name(st->work, "cache_stage_work");
    st->bufs.emplace(std::move(ctx), buft_dev, "kv stage");
    st->n_use = n_size;

    LLAMA_LOG_WARN("%s: a stage of %.1f MiB for the layers in turn\n", __func__, (ggml_nbytes(st->kv[0]) + ggml_nbytes(st->kv[1]))/1024.0/1024.0);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_slots::memory_breakdown() const {
    auto res = bufs.memory_breakdown();
    if (st_own) {
        for (const auto & [buft, size] : st->bufs.memory_breakdown()) {
            res[buft] += size;
        }
    }
    return res;
}

void llama_kv_slots::use_stage(uint32_t n) {
    if (stage_use && n != st->n_use) {
        stage_use(n);
        st->n_use = n;
    }
    // TIGWELD_KV_STAGE_POISON=1: a row that the op does not write gives NaN
    static const bool poison = getenv("TIGWELD_KV_STAGE_POISON") != nullptr && atoi(getenv("TIGWELD_KV_STAGE_POISON")) != 0;
    if (poison && n > 0) {
        if (sync) {
            sync();
        }
        for (ggml_tensor * t : st->kv) {
            ggml_backend_tensor_memset(t, 0xff, 0, n*t->nb[1]);
        }
    }
}

void llama_kv_slots::copy(bool to_host, uint32_t from, uint32_t to) const {
    if (from >= to) {
        return;
    }
    GGML_ASSERT(to <= n_rows());
    for (const auto & l : layers) {
        for (int i = 0; i < 2; ++i) {
            const size_t row  = l.dev[i]->nb[1];
            char *       host = (char *) l.host[i]->data + from*row;
            if (to_host) {
                ggml_backend_tensor_get(l.dev[i], host, from*row, (to - from)*row);
            } else {
                ggml_backend_tensor_set(l.dev[i], host, from*row, (to - from)*row);
            }
        }
    }
}

void llama_kv_slots::ring_fill(uint32_t from, uint32_t to) const {
    for (const auto & l : layers) {
        for (int i = 0; i < 2; ++i) {
            const size_t row = l.dev[i]->nb[1];
            for (uint32_t c = from; c < to; ) {
                const uint32_t n = std::min(to - c, n_ring - c % n_ring);
                ggml_backend_tensor_set(l.dev[i], (const char *) l.host[i]->data + c*row, row_ring(c)*row, n*row);
                c += n;
            }
        }
    }
}

void llama_kv_slots::tab_reset(uint32_t n, bool in_place) const {
    const uint32_t n_blocks = n_size/kpool;

    std::vector<int32_t> tab(n_tab_head + n_blocks + 2*n_cache);
    int32_t * slot_of  = tab.data() + n_tab_head;
    int32_t * block_of = slot_of + n_blocks;
    int32_t * last_use = block_of + n_cache;

    for (const auto & l : layers) {
        // the counters go on
        ggml_backend_tensor_get(l.tab, tab.data(), 0, in_place ? n_tab_head*sizeof(int32_t) : ggml_nbytes(l.tab));
        if (in_place) {
            tab[0] = 1;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                slot_of[b] = b < n ? (int32_t) b : -1;
            }
            for (uint32_t s = 0; s < n_cache; ++s) {
                block_of[s] = s < n ? (int32_t) s : -1;
                last_use[s] = 0;
            }
        } else {
            tab[0] = std::max(tab[0], 1); // a slot with last_use 0 is free in the first step
            for (uint32_t b = n; b < n_blocks; ++b) {
                slot_of[b] = -1;
            }
            for (uint32_t s = 0; s < n_cache; ++s) {
                if (block_of[s] >= (int32_t) n) {
                    block_of[s] = -1;
                    last_use[s] = 0;
                }
            }
        }
        tab[4] = ring_begin;
        ggml_backend_tensor_set(l.tab, tab.data(), 0, ggml_nbytes(l.tab));
    }
}

void llama_kv_slots::log(const char * what, uint32_t n, int64_t t_start_us) const {
    static const bool on = getenv("TIGWELD_KV_SLOTS_LOG") != nullptr && atoi(getenv("TIGWELD_KV_SLOTS_LOG")) != 0;
    if (!on) {
        return;
    }
    const double t_ms = (ggml_time_us() - t_start_us)/1000.0;
    int64_t sum[4] = {};
    for (const auto & l : layers) {
        int32_t head[4];
        ggml_backend_tensor_get(l.tab, head, 0, sizeof(head));
        for (int i = 0; i < 4; ++i) {
            sum[i] += head[i];
        }
    }
    LLAMA_LOG_WARN("%s: %u cells, to the %s in %.1f ms. so far %lld blocks in the lists, %lld of them in the ring, %lld copied\n", __func__, n, what, t_ms,
            (long long) sum[1], (long long) sum[2], (long long) sum[3]);
}

bool llama_kv_slots::prepare(uint32_t c0, uint32_t c1, uint32_t n_pad, const use_rows_cb & use) {
    GGML_ASSERT(c0 < c1 && c1 <= n_size && st);
    GGML_ASSERT((on_device || c0 <= n_host) && "the rows of older cells are missing");
    n_back = 0;

    if (fits_rows(c1)) {
        use_stage(0);
        use(std::min(n_pad, n_rows()));
        if (!on_device) {
            const int64_t t0 = ggml_time_us();
            if (sync) {
                sync();
            }
            copy(false, 0, c0);
            on_device = true;
            log("device", c0, t0);
        }
        // the new rows are only on the device
        n_host = 0;
        cur    = MODE_ROWS;
        return set_mem(0);
    }

    if (!set_mem(c1)) {
        return false;
    }

    const uint32_t first = GGML_PAD(c1 - n_ring, kpool);
    if (on_device || !store_ok) {
        const int64_t t0 = ggml_time_us();
        if (sync) {
            sync();
        }
        use(n_rows());
        ring_begin = first;
        // the table never has blocks of the ring: a cut to a cell of the ring keeps the table
        const uint32_t n_blocks = std::min(c0, first)/kpool;
        if (on_device) {
            copy(true, n_host, c0);
            tab_reset(std::min(n_blocks, n_cache), true);
        } else {
            tab_reset(std::min(n_blocks, n_store/kpool), false);
        }
        ring_fill(first, c0);
        on_device = false;
        store_ok  = true;
        n_store   = n_size;
        log("slots", c0, t0);
    }
    // cells that a cut removed were written over older ones, so the start of the ring never goes back
    ring_begin = std::max(ring_begin, first);
    n_host     = c1;

    cur = c1 - c0 <= n_tokens_max ? MODE_STORE : MODE_STAGE;
    use_stage(cur == MODE_STAGE ? c1 : 0);
    return true;
}

void llama_kv_slots::cut(uint32_t n) {
    n_host = std::min(n_host, n);
    if (n == 0) {
        on_device = true;
    }
    if (n < ring_begin) {
        // the last cells are not in the ring
        store_ok = false;
        n_store  = std::min(n_store, n);
    }
}

bool llama_kv_slots::restore(uint32_t n, bool rows) {
    if (!rows && n != n_back) {
        LLAMA_LOG_ERROR("%s: a state without rows for %u cells, the store has %u\n", __func__, n, n_back);
        return false;
    }
    if (sync) {
        sync();
    }
    on_device = rows && n <= n_rows();
    n_host    = on_device ? 0 : n;
    n_back    = 0;
    store_ok  = false;
    n_store   = 0;
    return set_mem(n_host);
}

size_t llama_kv_slots::size_cells(uint32_t n) const {
    return layers.size()*n*(layers[0].host[0]->nb[1] + layers[0].host[1]->nb[1]);
}

size_t llama_kv_slots::size_grow(uint32_t n) const {
    n = std::min(n, n_size);
    if (range_use == nullptr || n <= n_mem || fits_rows(n)) {
        return 0;
    }
    return size_cells(std::min(GGML_PAD(n, 4096), n_size) - n_mem);
}

size_t llama_kv_slots::ram_min() {
    static const size_t res = (getenv("TIGWELD_KV_RAM_MIN_MIB") != nullptr ? atoi(getenv("TIGWELD_KV_RAM_MIN_MIB")) : 512)*1024ull*1024ull;
    return res;
}

size_t llama_kv_slots::ram_room() {
    const size_t avail = llama_get_memory_available();
    return avail == 0 ? SIZE_MAX : avail - std::min(avail, ram_min());
}

std::unique_ptr<llama_kv_slots::parked> llama_kv_slots::park(uint32_t n_keep) {
    if (!can_park()) {
        return nullptr;
    }
    GGML_ASSERT(n_keep <= n_host);
    const int64_t t0 = ggml_time_us();

    auto res = std::make_unique<parked>();
    res->buf.reset(range_alloc(ggml_backend_buffer_get_size(buf_host())));
    if (!res->buf) {
        return nullptr;
    }
    if (sync) {
        sync();
    }
    range_move(res->buf.get(), buf_host());
    res->n_cells = n_host;
    res->n_mem   = n_mem;
    n_mem        = 0;
    set_parts(*res);

    if (n_keep > 0) {
        bool ok = set_mem(n_keep);
        for (const auto & l : layers) {
            for (const ggml_tensor * t : l.host) {
                const size_t offs = host_offset(t);
                const size_t size = n_keep*t->nb[1];
                ok = ok && range_use(res->buf.get(), offs, size, true);
                if (ok) {
                    memcpy(t->data, (const char *) ggml_backend_buffer_get_base(res->buf.get()) + offs, size);
                }
            }
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: no host memory for a copy of %u cells\n", __func__, n_keep);
            GGML_ASSERT(unpark(*res));
            return nullptr;
        }
    }
    LLAMA_LOG_INFO("%s: %u cells (%.1f MiB) left the store in %.1f ms, %u cells stay\n", __func__, res->n_cells, size_cells(res->n_cells)/1024.0/1024.0, (ggml_time_us() - t0)/1000.0, n_keep);
    cut(n_keep);
    return res;
}

void llama_kv_slots::set_parts(parked & p) const {
    p.range_use = range_use;
    p.parts.clear();
    for (const auto & l : layers) {
        for (const ggml_tensor * t : l.host) {
            p.parts.push_back({ host_offset(t), p.n_cells*t->nb[1] });
        }
    }
}

void * llama_kv_slots::parked::get_part(size_t i) const {
    const auto & [offs, size] = parts[i];
    return range_use(buf.get(), offs, size, true) ? (char *) ggml_backend_buffer_get_base(buf.get()) + offs : nullptr;
}

std::unique_ptr<llama_kv_slots::parked> llama_kv_slots::make_parked(uint32_t n) const {
    if (range_move == nullptr || n == 0 || n > n_size) {
        return nullptr;
    }
    auto res = std::make_unique<parked>();
    res->n_cells = n;
    res->n_mem   = std::min(GGML_PAD(n, 4096), n_size);
    if (ram_room() < size_cells(res->n_mem)) {
        LLAMA_LOG_WARN("%s: not enough RAM for K and V of %u cells\n", __func__, res->n_mem);
        return nullptr;
    }
    res->buf.reset(range_alloc(ggml_backend_buffer_get_size(buf_host())));
    if (!res->buf) {
        return nullptr;
    }
    for (const auto & l : layers) {
        for (const ggml_tensor * t : l.host) {
            if (!range_use(res->buf.get(), host_offset(t), res->n_mem*t->nb[1], true)) {
                return nullptr;
            }
        }
    }
    set_parts(*res);
    return res;
}

bool llama_kv_slots::unpark(parked & p) {
    GGML_ASSERT(range_move != nullptr && p.n_cells > 0);
    const int64_t t0 = ggml_time_us();
    if (sync) {
        sync();
    }
    range_use(buf_host(), 0, ggml_backend_buffer_get_size(buf_host()), false);
    range_move(buf_host(), p.buf.get());
    n_mem    = p.n_mem;
    n_host   = p.n_cells;
    n_back   = p.n_cells;
    store_ok = false;
    n_store  = 0;
    on_device = false;
    p = {};
    for (const auto & l : layers) {
        for (const ggml_tensor * t : l.host) {
            if (!range_use(t->buffer, host_offset(t), n_mem*t->nb[1], true)) {
                LLAMA_LOG_ERROR("%s: no address for %u cells\n", __func__, n_mem);
                range_use(buf_host(), 0, ggml_backend_buffer_get_size(buf_host()), false);
                n_mem = n_back = 0;
                cut(0);
                return false;
            }
        }
    }
    LLAMA_LOG_INFO("%s: %u cells came back in %.1f ms\n", __func__, n_host, (ggml_time_us() - t0)/1000.0);
    return true;
}

ggml_tensor * llama_kv_slots::build_rows(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * cells, uint32_t n_top, size_t il) const {
    const layer & l = layers[il];

    // the host pointers are parameters: the scheduler would copy a source to the device
    struct {
        int32_t      n_top, n_cache, n_ring, kpool;
        const void * host[2];
    } params = { (int32_t) n_top, (int32_t) n_cache, (int32_t) n_ring, (int32_t) kpool, { l.host[0]->data, l.host[1]->data } };
    static_assert(GGML_INTERNAL_OP_PARAMS*sizeof(int32_t) + sizeof(params) <= GGML_MAX_OP_PARAMS, "too many parameters");

    ggml_tensor * res = nullptr;
    if (cur == MODE_STORE) {
        ggml_tensor * args[] = { rows, cells, l.tab, l.dev[0], l.dev[1] };
        res = ggml_custom_4d(ctx, GGML_TYPE_I32, rows->ne[0], rows->ne[1], 1, 1, args, 5, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_kv_slots"));
    } else {
        GGML_ASSERT(cur == MODE_STAGE);
        ggml_tensor * args[] = { cells, l.tab, l.dev[0], l.dev[1], st->kv[0], st->kv[1], st->work };
        res = ggml_custom_inplace(ctx, rows, args, 7, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_kv_stage"));
    }
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &params, sizeof(params));
    return res;
}

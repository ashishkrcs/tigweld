#include "llama-kv-slots.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

llama_kv_slots::llama_kv_slots(const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & dev, uint32_t kpool, uint32_t n_cache, uint32_t n_ring,
        ggml_backend_buffer_type_t buft_host, bool no_alloc) :
    kpool(kpool), n_cache(n_cache), n_ring(n_ring), bufs(no_alloc) {
    GGML_ASSERT(!dev.empty() && n_ring % kpool == 0 && n_ring >= 2*n_tokens_max);

    n_size = dev[0].first->ne[1];
    GGML_ASSERT(n_size % kpool == 0 && n_rows() < n_size);

    const auto new_ctx = [&](size_t n_tensors) {
        ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        return ctx;
    };
    auto ctx_host = new_ctx(2*dev.size());
    auto ctx_tab  = new_ctx(dev.size());

    for (const auto & [k, v] : dev) {
        GGML_ASSERT(k != nullptr && v != nullptr);
        layer l;
        l.dev[0] = k;
        l.dev[1] = v;
        for (int i = 0; i < 2; ++i) {
            const ggml_tensor * t = l.dev[i];
            GGML_ASSERT(t->ne[1] == n_size && t->ne[2] == 1 && t->nb[1] == ggml_row_size(t->type, t->ne[0]));
            l.host[i] = ggml_new_tensor_2d(ctx_host.get(), t->type, t->ne[0], n_size);
            ggml_format_name(l.host[i], "%s_host", t->name);
        }
        l.tab = ggml_new_tensor_1d(ctx_tab.get(), GGML_TYPE_I32, n_tab_head + n_size/kpool + 2*n_cache);
        ggml_format_name(l.tab, "%s_slots", k->name);
        layers.push_back(l);
    }

    // K and V of all layers are on one device
    ggml_backend_buffer_type_t buft_dev = no_alloc ? buft_host : ggml_backend_buffer_get_type(dev[0].first->buffer);
    for (const auto & l : layers) {
        GGML_ASSERT(no_alloc || (ggml_backend_buffer_get_type(l.dev[0]->buffer) == buft_dev && ggml_backend_buffer_get_type(l.dev[1]->buffer) == buft_dev));
    }

    bufs.emplace(std::move(ctx_host), buft_host, "kv slots host");
    bufs.emplace(std::move(ctx_tab),  buft_dev,  "kv slots");

    LLAMA_LOG_WARN("%s: %zu layers, %u blocks of %u cells and the last %u cells on the device, %.1f MiB in place of %.1f\n", __func__,
            layers.size(), n_cache, kpool, n_ring, 2*layers.size()*dev[0].first->nb[1]*(n_rows()/1024.0/1024.0), 2*layers.size()*dev[0].first->nb[1]*(n_size/1024.0/1024.0));
}

void llama_kv_slots::copy(bool to_host, uint32_t from, uint32_t to) const {
    if (from >= to) {
        return;
    }
    for (const auto & l : layers) {
        for (int i = 0; i < 2; ++i) {
            const size_t row    = l.dev[i]->nb[1];
            char *       host   = (char *) l.host[i]->data + from*row;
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
                ggml_backend_tensor_set(l.dev[i], (const char *) l.host[i]->data + c*row, row_new(c)*row, n*row);
                c += n;
            }
        }
    }
}

void llama_kv_slots::tab_reset(uint32_t n) const {
    const uint32_t n_blocks = n_size/kpool;

    std::vector<int32_t> tab(n_tab_head + n_blocks + 2*n_cache, 0);
    int32_t * slot_of  = tab.data() + n_tab_head;
    int32_t * block_of = slot_of + n_blocks;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        slot_of[b] = b < n ? (int32_t) b : -1;
    }
    for (uint32_t s = 0; s < n_cache; ++s) {
        block_of[s] = s < n ? (int32_t) s : -1;
    }
    for (const auto & l : layers) {
        // the counters go on
        ggml_backend_tensor_get(l.tab, tab.data(), 0, n_tab_head*sizeof(int32_t));
        tab[0] = 1;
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

bool llama_kv_slots::prepare(uint32_t c0, uint32_t c1, uint32_t n_all, const use_rows_cb & use) {
    GGML_ASSERT(c0 < c1 && c1 <= n_size);

    // the first cells fit in the store without a table. a sequence that gets a bit shorter keeps the store
    const bool want = c1 - c0 <= n_tokens_max && c1 + (in_slots ? n_ring/2 : 0) > n_rows();

    if (want) {
        const uint32_t first = GGML_PAD(c1 - n_ring, kpool);
        if (!in_slots) {
            const int64_t t0 = ggml_time_us();
            if (sync) {
                sync();
            }
            uint32_t n_same = 0;
            if (on_device) {
                copy(true, n_host, c0);
                n_same = std::min(n_cache, c0/kpool);
            }
            use(n_rows());
            ring_begin = first;
            tab_reset(n_same);
            ring_fill(first, c0);
            in_slots  = true;
            on_device = false;
            log("slots", c0, t0);
        }
        // cells that a cut removed were written over older ones, so the start of the ring never goes back
        ring_begin = std::max(ring_begin, first);
        n_host     = c1;
        return true;
    }

    if (!on_device) {
        const int64_t t0 = ggml_time_us();
        if (sync) {
            sync();
        }
        use(n_all);
        copy(false, 0, c0);
        in_slots  = false;
        on_device = true;
        log("device", c0, t0);
    } else {
        use(n_all);
    }
    // the new rows are only on the device
    n_host = std::min(n_host, c0);
    return false;
}

void llama_kv_slots::cut(uint32_t n) {
    n_host = std::min(n_host, n);
    if (n == 0) {
        in_slots  = false;
        on_device = true;
    } else if (in_slots && n < ring_begin) {
        // the blocks of the removed cells are in the table, and the last cells are not in the ring
        in_slots = false;
    }
}

bool llama_kv_slots::restore(uint32_t n) {
    in_slots  = false;
    on_device = n <= n_rows();
    n_host    = on_device ? 0 : n;
    return !on_device;
}

ggml_tensor * llama_kv_slots::build_rows(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * cells, uint32_t n_top, size_t il) const {
    const layer & l = layers[il];

    // the host pointers are parameters: the scheduler would copy a source to the device
    struct {
        int32_t      n_top, n_cache, n_ring, kpool;
        const void * host[2];
    } params = { (int32_t) n_top, (int32_t) n_cache, (int32_t) n_ring, (int32_t) kpool, { l.host[0]->data, l.host[1]->data } };
    static_assert(GGML_INTERNAL_OP_PARAMS*sizeof(int32_t) + sizeof(params) <= GGML_MAX_OP_PARAMS, "too many parameters");

    ggml_tensor * args[] = { rows, cells, l.tab, l.dev[0], l.dev[1] };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, rows->ne[0], rows->ne[1], 1, 1, args, 5, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_kv_slots"));
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &params, sizeof(params));
    return res;
}

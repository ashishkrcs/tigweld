// llama_kv_pages with a stand-in for a device: the pages are memory of this process, and the use of a page without memory is a segfault
// a sequence grows and shrinks at random, the free cells have another user, and sometimes the host has no memory. All rows must keep their data
#include "../src/llama-kv-pages.h"

#include "llama.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static const size_t PAGE_SIZE_TEST = 16*1024; // a multiple of the pages of the system

//
// the device
//

struct fake_pool {
    size_t n_reserved = 0; // pages
    size_t n_device   = 0;
    size_t n_host     = 0;
};

struct fake_buffer {
    char * base;
    size_t size;
    std::vector<ggml_backend_page_place> place;
    std::shared_ptr<fake_pool> pool;
};

static size_t host_limit = SIZE_MAX; // pages
static std::function<bool(const char * page)> can_move;

static fake_buffer * fake_context(ggml_backend_buffer_t buffer) {
    return (fake_buffer *) buffer->context;
}

static void fake_set_memory(char * p, bool on) {
    void * res = mmap(p, PAGE_SIZE_TEST, on ? PROT_READ | PROT_WRITE : PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    assert(res == p);
}

static void fake_free_buffer(ggml_backend_buffer_t buffer) {
    fake_buffer * ctx = fake_context(buffer);
    for (ggml_backend_page_place p : ctx->place) {
        ctx->pool->n_device -= p == GGML_BACKEND_PAGE_DEVICE;
        ctx->pool->n_host   -= p == GGML_BACKEND_PAGE_HOST;
    }
    munmap(ctx->base, ctx->size);
    delete ctx;
}

static void * fake_get_base(ggml_backend_buffer_t buffer) {
    return fake_context(buffer)->base;
}

static void fake_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    fake_buffer * ctx = fake_context(buffer);
    for (size_t i = 0; i < ctx->place.size(); ++i) {
        if (ctx->place[i] != GGML_BACKEND_PAGE_NONE) {
            memset(ctx->base + i*PAGE_SIZE_TEST, value, PAGE_SIZE_TEST);
        }
    }
}

static ggml_backend_buffer_type fake_buft;
static ggml_backend_buffer_i    fake_buffer_iface;

static size_t fake_get_page_size(ggml_backend_dev_t) {
    return PAGE_SIZE_TEST;
}

static ggml_backend_buffer_t fake_alloc_buffer(ggml_backend_dev_t, size_t size, ggml_backend_buffer_t share) {
    size = GGML_PAD(size, PAGE_SIZE_TEST);
    fake_buffer * ctx = new fake_buffer;
    ctx->base = (char *) mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(ctx->base != MAP_FAILED);
    ctx->size = size;
    ctx->place.resize(size/PAGE_SIZE_TEST, GGML_BACKEND_PAGE_NONE);
    ctx->pool = share != nullptr ? fake_context(share)->pool : std::make_shared<fake_pool>();
    return ggml_backend_buffer_init(&fake_buft, fake_buffer_iface, ctx, size);
}

static bool fake_reserve(ggml_backend_buffer_t buffer, size_t n_pages) {
    fake_context(buffer)->pool->n_reserved += n_pages;
    return true;
}

static size_t fake_move(ggml_backend_buffer_t buffer, const ggml_backend_page_move * moves, size_t n_moves) {
    fake_buffer * ctx = fake_context(buffer);
    std::vector<char> data(PAGE_SIZE_TEST);
    for (size_t i = 0; i < n_moves; ++i) {
        ggml_backend_page_place & from = ctx->place.at(moves[i].page);
        const ggml_backend_page_place to = moves[i].place;
        assert(from != to);
        assert(can_move(ctx->base + moves[i].page*PAGE_SIZE_TEST));
        if (to == GGML_BACKEND_PAGE_DEVICE && ctx->pool->n_device == ctx->pool->n_reserved) {
            return i;
        }
        if (to == GGML_BACKEND_PAGE_HOST && ctx->pool->n_host >= host_limit) {
            return i;
        }
        char * page = ctx->base + moves[i].page*PAGE_SIZE_TEST;
        const bool keep = from != GGML_BACKEND_PAGE_NONE && to != GGML_BACKEND_PAGE_NONE;
        if (keep) {
            memcpy(data.data(), page, PAGE_SIZE_TEST);
        }
        fake_set_memory(page, to != GGML_BACKEND_PAGE_NONE);
        if (keep) {
            memcpy(page, data.data(), PAGE_SIZE_TEST);
        }
        ctx->pool->n_device += (to == GGML_BACKEND_PAGE_DEVICE) - (from == GGML_BACKEND_PAGE_DEVICE);
        ctx->pool->n_host   += (to == GGML_BACKEND_PAGE_HOST)   - (from == GGML_BACKEND_PAGE_HOST);
        from = to;
    }
    return n_moves;
}

static ggml_backend_page_place fake_get_place(ggml_backend_buffer_t buffer, uint32_t page) {
    return fake_context(buffer)->place.at(page);
}

static ggml_backend_pages_i fake_pages = {
    /* .get_page_size = */ fake_get_page_size,
    /* .alloc_buffer  = */ fake_alloc_buffer,
    /* .reserve       = */ fake_reserve,
    /* .move          = */ fake_move,
    /* .get_place     = */ fake_get_place,
};

static void * fake_get_proc_address(ggml_backend_reg_t, const char * name) {
    return strcmp(name, "ggml_backend_pages_i") == 0 ? &fake_pages : nullptr;
}

static void init_device(ggml_backend_reg & reg, ggml_backend_device & dev) {
    reg.api_version            = GGML_BACKEND_API_VERSION;
    reg.iface.get_proc_address = fake_get_proc_address;

    dev.reg            = &reg;
    dev.iface.get_name = [](ggml_backend_dev_t) { return "FAKE"; };

    fake_buft.device               = &dev;
    fake_buft.iface.get_name       = [](ggml_backend_buffer_type_t) { return "FAKE"; };
    fake_buft.iface.get_alignment  = [](ggml_backend_buffer_type_t) { return (size_t) 128; };
    fake_buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * t) { return ggml_nbytes(t) + 408; }; // with padding, like CUDA
    fake_buft.iface.is_host        = [](ggml_backend_buffer_type_t) { return false; };

    fake_buffer_iface.free_buffer   = fake_free_buffer;
    fake_buffer_iface.get_base      = fake_get_base;
    fake_buffer_iface.clear         = fake_clear;
    fake_buffer_iface.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t offset, size_t size) { memset((char *) t->data + offset, value, size); };
    fake_buffer_iface.set_tensor    = [](ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) { memcpy((char *) t->data + offset, data, size); };
    fake_buffer_iface.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) { memcpy(data, (const char *) t->data + offset, size); };
}

//
// the caches
//

static uint64_t mix(uint64_t a) {
    a ^= a >> 31;
    a *= 0x9E3779B97F4A7C15ull;
    return a ^ (a >> 29);
}

static void fill(char * p, size_t n, uint64_t key) {
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t v = mix(key + i);
        memcpy(p + i, &v, std::min<size_t>(8, n - i));
    }
}

static bool has(const char * p, size_t n, uint64_t key) {
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t v = mix(key + i);
        if (memcmp(p + i, &v, std::min<size_t>(8, n - i)) != 0) {
            return false;
        }
    }
    return true;
}

struct test_tensor {
    ggml_tensor * t;
    size_t        size_home;
    size_t        size_used; // the other user has the memory from here to size_home
    uint64_t      key_lent;
    std::vector<uint32_t> version; // of the data of each row

    char * data() const { return (char *) t->data; }
    size_t row()  const { return t->nb[1]; }

    bool lent_is_right() const { return has(data() + size_used, size_home - size_used, mix(key_lent)); }
};

struct test_cache {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    std::vector<test_tensor> tensors;
};

static uint64_t row_key(size_t cache, size_t tensor, uint32_t row, uint32_t version) {
    return mix(((uint64_t) cache << 60) + ((uint64_t) tensor << 52) + ((uint64_t) row << 24) + version*77777ull);
}

static void test(uint32_t seed, int n_ops, uint32_t n_size, uint32_t n_home) {
    std::mt19937 rng(seed);
    const auto rnd = [&](uint32_t n) { return (uint32_t) (rng() % n); };

    ggml_backend_reg    reg = {};
    ggml_backend_device dev = {};
    init_device(reg, dev);

    auto pages = llama_kv_pages::create(&dev, n_size);
    assert(pages != nullptr);
    assert(llama_kv_pages::create(&dev, n_home) == nullptr); // all cells fit

    const uint32_t n_layer = 1 + rnd(4);
    const uint32_t n_pad   = 64 << rnd(4);

    can_move = [](const char *) { return true; };

    // K and V, then the index keys
    test_cache caches[2];
    for (size_t c = 0; c < 2; ++c) {
        test_cache & cache = caches[c];
        cache.ctx.reset(ggml_init({ 64*ggml_tensor_overhead(), nullptr, true }));
        for (uint32_t i = 0; i < (c == 0 ? 2*n_layer : n_layer); ++i) {
            ggml_tensor * t = ggml_new_tensor_3d(cache.ctx.get(), GGML_TYPE_Q8_0, c == 0 ? 64 : 32, n_size, 1);
            cache.tensors.push_back({ t, 0, 0, 0, std::vector<uint32_t>(n_size, 0) });
        }
        cache.buf = pages->alloc(cache.ctx.get(), c == 1);
        assert(cache.buf != nullptr);
        for (test_tensor & x : cache.tensors) {
            x.size_home = pages->home_size(x.t);
            x.size_used = x.size_home;
            assert(x.size_home >= n_home*x.row() && x.size_home <= ggml_nbytes(x.t));
        }
    }
    const fake_pool & pool = *fake_context(caches[0].buf.get())->pool;
    assert(pool.n_device == pool.n_reserved && pool.n_host == 0);

    const auto check_lent = [&]() {
        for (const test_cache & cache : caches) {
            for (const test_tensor & x : cache.tensors) {
                assert(x.lent_is_right());
            }
        }
    };

    // not while another user has memory in it
    can_move = [&](const char * page) {
        for (const test_cache & cache : caches) {
            for (const test_tensor & x : cache.tensors) {
                if (x.size_used < x.size_home && page + PAGE_SIZE_TEST > x.data() + x.size_used && page < x.data() + x.size_home) {
                    return false;
                }
            }
        }
        return true;
    };

    for (test_cache & cache : caches) {
        pages->set_lent(&cache, [&](uint32_t n, bool shrink) {
            check_lent();
            for (test_tensor & x : cache.tensors) {
                const size_t size = std::min(x.size_home, n*x.row());
                if (size > x.size_used) {
                    memset(x.data() + x.size_used, 0, size - x.size_used);
                } else if (size == x.size_used || !shrink || x.size_used - size < 1024*x.row()) {
                    continue;
                }
                x.size_used = size;
                x.key_lent++;
                fill(x.data() + x.size_used, x.size_home - x.size_used, mix(x.key_lent));
            }
        });
    }

    bool   has_ram    = true;
    size_t size_asked = 0;
    pages->set_make_ram([&](size_t size) {
        assert(size > 0 && size % PAGE_SIZE_TEST == 0);
        size_asked = size;
        return has_ram;
    });

    uint32_t n_used   = 0;     // cells with data
    bool     in_order = true;  // no call has failed after a part of its moves
    size_t   n_long   = 0;
    size_t   n_failed = 0;
    size_t   n_home_again = 0;

    for (int op = 0; op < n_ops; ++op) {
        const bool was_long = pool.n_host > 0;

        if (rnd(50) == 0) {
            // see llama_kv_cache::clear
            for (test_cache & cache : caches) {
                for (test_tensor & x : cache.tensors) {
                    assert(x.lent_is_right());
                    x.size_used = x.size_home;
                }
            }
            pages->reset();
            for (test_cache & cache : caches) {
                ggml_backend_buffer_clear(cache.buf.get(), 0);
            }
            assert(pool.n_device == pool.n_reserved && pool.n_host == 0);
            n_used   = 0;
            in_order = true;
            continue;
        }

        if (rnd(4) == 0 || (!in_order && rnd(2) == 0)) {
            n_used = rnd(3) == 0 ? rnd(n_used + 1) : n_used - std::min(n_used, rnd(800));
        }
        const uint32_t n_new  = std::min(n_size, n_used + (rnd(20) == 0 ? rnd(9000) : rnd(600)));
        const uint32_t n      = std::min(n_size, (n_new/n_pad + 1)*n_pad);
        const bool     shrink = rnd(10) != 0;

        host_limit = rnd(was_long ? 8 : 3) == 0 ? pool.n_host + rnd(40) : SIZE_MAX;
        has_ram    = rnd(30) != 0;
        size_asked = 0;

        const size_t size_grow = pages->size_grow(n);
        const size_t size_host = pool.n_host*PAGE_SIZE_TEST;
        assert(n > n_home || size_grow == 0);

        const size_t first = rnd(2);
        const bool ok = pages->use(&caches[first], n, shrink) && pages->use(&caches[1 - first], n, shrink);

        assert(size_asked == size_grow);
        assert(pool.n_device <= pool.n_reserved);
        if (ok) {
            assert(pages->size_grow(n) == 0);
            assert(size_grow == 0 || pool.n_host*PAGE_SIZE_TEST == size_host + size_grow);
            in_order = in_order || size_grow > 0 || pool.n_host == 0;
            for (size_t c = 0; c < 2; ++c) {
                const fake_buffer * buf = fake_context(caches[c].buf.get());
                for (size_t i = 0; i < caches[c].tensors.size(); ++i) {
                    test_tensor & x = caches[c].tensors[i];
                    // all cells and a few behind them have memory, the index keys on the device, K and V with the oldest cells on the device
                    const size_t size = std::min(ggml_nbytes(x.t), (n + 256)*x.row());
                    bool on_host = false;
                    for (size_t offs = 0; offs < size; offs += PAGE_SIZE_TEST) {
                        const ggml_backend_page_place place = buf->place[(x.data() + offs - buf->base)/PAGE_SIZE_TEST];
                        assert(place != GGML_BACKEND_PAGE_NONE);
                        assert(place == GGML_BACKEND_PAGE_DEVICE || c == 0);
                        assert(place == GGML_BACKEND_PAGE_HOST || !on_host || !in_order);
                        on_host = on_host || place == GGML_BACKEND_PAGE_HOST;
                    }
                    assert(x.size_used >= std::min(x.size_home, n*x.row()));
                    for (uint32_t r = n_used; r < n_new; ++r) {
                        fill(x.data() + r*x.row(), x.row(), row_key(c, i, r, ++x.version[r]));
                    }
                }
            }
            n_used = n_new;
        } else {
            assert(!has_ram || host_limit != SIZE_MAX);
            in_order = false;
            n_failed++;
        }
        n_long       += pool.n_host > 0;
        n_home_again += was_long && pool.n_host == 0;

        for (size_t c = 0; c < 2; ++c) {
            for (size_t i = 0; i < caches[c].tensors.size(); ++i) {
                const test_tensor & x = caches[c].tensors[i];
                for (uint32_t r = 0; r < n_used; ++r) {
                    assert(has(x.data() + r*x.row(), x.row(), row_key(c, i, r, x.version[r])));
                }
            }
        }
        check_lent();
    }

    printf("seed %u: %u layers, %d calls, %zu with pages in host memory, %zu times home again, %zu without enough memory\n", seed, n_layer, n_ops, n_long, n_home_again, n_failed);
    assert(n_long > 0 && n_home_again > 0);
}

int main() {
    const uint32_t n_size = 20480;
    const uint32_t n_home = 6000;
    setenv("TIGWELD_KV_DEVICE_CELLS", std::to_string(n_home).c_str(), 1);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    for (uint32_t seed = 1; seed <= 4; ++seed) {
        test(seed, 200, n_size, n_home);
    }

    return 0;
}

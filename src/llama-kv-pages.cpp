#include "llama-kv-pages.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>

// rows after the last cell that have memory too, for kernels that read ahead
static constexpr uint32_t N_GUARD = 256;

// a sequence that gets shorter gives memory back when it is so many cells away from the point where it needs less
static constexpr uint32_t N_SLACK = 4096;

std::shared_ptr<llama_kv_pages> llama_kv_pages::create(ggml_backend_dev_t dev, uint32_t n_size) {
    static const int64_t n_env = getenv("TIGWELD_KV_DEVICE_CELLS") != nullptr ? atoll(getenv("TIGWELD_KV_DEVICE_CELLS")) : 0;
    if (n_env <= 0 || n_env >= (int64_t) n_size) {
        return nullptr;
    }
    const auto * iface = (const ggml_backend_pages_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_pages_i");
    if (iface == nullptr || iface->get_page_size(dev) == 0) {
        LLAMA_LOG_WARN("llama_kv_pages: %s cannot keep pages of a buffer in host memory, all %u cells are on the device\n", ggml_backend_dev_name(dev), n_size);
        return nullptr;
    }
    return std::shared_ptr<llama_kv_pages>(new llama_kv_pages(iface, dev, n_size, (uint32_t) n_env));
}

uint32_t llama_kv_pages::n_pages(const part & p, uint32_t n) const {
    return (uint32_t) std::min<size_t>(p.n_all, (((size_t) n + N_GUARD)*p.tensor->nb[1] + size_page - 1)/size_page);
}

ggml_backend_buffer_ptr llama_kv_pages::alloc(ggml_context * ctx, bool index) {
    const size_t n_old = parts.size();
    uint32_t n_all  = 0;
    uint32_t n_here = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            continue;
        }
        GGML_ASSERT(t->ne[1] == (int64_t) n_size && t->ne[2] == 1 && ggml_is_contiguous(t));
        part p = { t, nullptr, n_all, UINT32_MAX, 0, index, {} };
        p.n_all  = n_pages(p, n_size);
        p.n_home = n_pages(p, n_home);
        p.place.resize(p.n_all, GGML_BACKEND_PAGE_NONE);
        n_all  += p.n_all;
        n_here += p.n_home;
        parts.push_back(std::move(p));
    }

    if (index) {
        size_t n_index = 0;
        for (const part & p : parts) {
            n_index += p.index ? p.n_all : 1;
        }
        if (n_index > n_pool + n_here) {
            LLAMA_LOG_ERROR("llama_kv_pages: the index keys of %u cells do not fit in the memory for %u cells, see TIGWELD_KV_DEVICE_CELLS\n", n_size, n_home);
            parts.resize(n_old);
            return nullptr;
        }
    }

    ggml_backend_buffer_ptr buf(iface->alloc_buffer(dev, n_all*size_page, n_old == 0 ? nullptr : parts[0].buf));
    if (!buf || !iface->reserve(buf.get(), n_here)) {
        parts.resize(n_old);
        return nullptr;
    }
    n_pool += n_here;

    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    for (size_t i = n_old; i < parts.size(); ++i) {
        parts[i].buf = buf.get();
        ggml_backend_tensor_alloc(buf.get(), parts[i].tensor, base + parts[i].first*size_page);
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            ggml_backend_view_init(t);
        }
    }
    reset();

    LLAMA_LOG_INFO("llama_kv_pages: %s of %u cells: %.2f MiB on the device for the first %u\n", index ? "index keys" : "K and V", n_size, n_here*size_page/1024.0/1024.0, n_home);
    if (index) {
        LLAMA_LOG_INFO("llama_kv_pages: longer sequences need up to %.2f MiB of host memory\n", size_grow(n_size)/1024.0/1024.0);
    }
    return buf;
}

size_t llama_kv_pages::home_size(const ggml_tensor * t) const {
    for (const part & p : parts) {
        if (p.tensor == t) {
            return std::min(ggml_nbytes(t), p.n_home*size_page);
        }
    }
    return ggml_nbytes(t);
}

size_t llama_kv_pages::home_size(ggml_backend_buffer_t buf) const {
    size_t res = 0;
    for (const part & p : parts) {
        res += p.buf == buf ? p.n_home*size_page : 0;
    }
    return res;
}

void llama_kv_pages::set_lent(const void * cache, use_cells_cb use) {
    for (user & u : users) {
        if (u.cache == cache) {
            u.use = std::move(use);
            return;
        }
    }
    users.push_back({ cache, std::move(use) });
}

std::vector<uint32_t> llama_kv_pages::n_device(uint32_t n) const {
    int64_t rest   = n_pool;
    int64_t n_left = 0; // parts that share the rest
    for (const part & p : parts) {
        if (p.index) {
            rest -= n_pages(p, n);
        } else {
            n_left++;
        }
    }
    GGML_ASSERT(rest >= n_left);
    std::vector<uint32_t> res;
    for (const part & p : parts) {
        if (p.index) {
            res.push_back(n_pages(p, n));
        } else {
            res.push_back((uint32_t) std::min<int64_t>(n_pages(p, n), (rest + n_left - 1)/n_left));
            rest -= res.back();
            n_left--;
        }
    }
    return res;
}

uint32_t llama_kv_pages::n_host() const {
    uint32_t res = 0;
    for (const part & p : parts) {
        res += (uint32_t) std::count(p.place.begin(), p.place.end(), GGML_BACKEND_PAGE_HOST);
    }
    return res;
}

size_t llama_kv_pages::size_grow(uint32_t n) const {
    n = std::min(n, n_size);
    if (n <= n_home || n <= n_long) {
        return 0;
    }
    const std::vector<uint32_t> n_dev = n_device(n);
    size_t res = 0;
    for (size_t k = 0; k < parts.size(); ++k) {
        res += n_pages(parts[k], n) - n_dev[k];
    }
    return (res - std::min<size_t>(res, n_host()))*size_page;
}

bool llama_kv_pages::arrange(uint32_t n, bool home, uint32_t n_keep) {
    const std::vector<uint32_t> n_dev = home ? std::vector<uint32_t>() : n_device(n);

    // the order gives memory back before it takes memory
    enum { DROP, TO_HOST, TO_DEVICE, NEW_DEVICE, NEW_HOST, N_STEPS };
    for (int step = 0; step < N_STEPS; ++step) {
        for (size_t k0 = 0; k0 < parts.size(); ) {
            // the parts of a buffer are next to each other
            std::vector<ggml_backend_page_move>    moves;
            std::vector<ggml_backend_page_place *> places;
            size_t k = k0;
            for (; k < parts.size() && parts[k].buf == parts[k0].buf; ++k) {
                part & p = parts[k];
                const uint32_t n_there = home ? p.n_home : n_dev[k];
                const uint32_t n_used  = home ? p.n_home : n_pages(p, n);
                const uint32_t n_data  = n_keep == 0 ? 0 : n_pages(p, n_keep);
                for (uint32_t i = 0; i < p.n_all; ++i) {
                    const auto have = p.place[i];
                    const auto want = i < n_there ? GGML_BACKEND_PAGE_DEVICE : i < n_used ? GGML_BACKEND_PAGE_HOST : GGML_BACKEND_PAGE_NONE;
                    if (have == want) {
                        continue;
                    }
                    const int s =
                        have == GGML_BACKEND_PAGE_NONE ? (want == GGML_BACKEND_PAGE_DEVICE ? NEW_DEVICE : NEW_HOST) :
                        want == GGML_BACKEND_PAGE_NONE || i >= n_data ? DROP :
                        want == GGML_BACKEND_PAGE_HOST ? TO_HOST : TO_DEVICE;
                    if (s == step) {
                        moves.push_back({ p.first + i, step == DROP ? GGML_BACKEND_PAGE_NONE : want });
                        places.push_back(&p.place[i]);
                    }
                }
            }
            const size_t n_done = moves.empty() ? 0 : iface->move(parts[k0].buf, moves.data(), moves.size());
            for (size_t i = 0; i < n_done; ++i) {
                *places[i] = moves[i].place;
            }
            if (n_done < moves.size()) {
                return false;
            }
            k0 = k;
        }
    }
    return true;
}

bool llama_kv_pages::use(const void * cache, uint32_t n, bool shrink) {
    n = std::min(n, n_size);

    const auto lend = [&](uint32_t n_rows, bool less) {
        for (const user & u : users) {
            if (u.cache == cache) {
                u.use(n_rows, less);
            }
        }
    };

    if (n_long == 0 && n <= n_home) {
        lend(n, shrink);
        return true;
    }

    const int64_t t0 = ggml_time_us();
    if (n > n_long) {
        const bool leaves = n_long == 0;
        for (const user & u : users) {
            u.use(leaves ? UINT32_MAX : n, false); // pages at home can move from now on, so nobody else can have memory in them
        }
        const size_t size = size_grow(n);
        if (size > 0 && make_ram && !make_ram(size)) {
            LLAMA_LOG_ERROR("llama_kv_pages: no %.0f MiB of host memory for K and V of %u cells\n", size/1024.0/1024.0, n);
            return false;
        }
        n_long = std::max(n_long, n_home); // also after a failure all pages have memory that had it before
        if (!arrange(n, false, n)) {
            LLAMA_LOG_ERROR("llama_kv_pages: cannot get %.0f MiB of host memory for K and V of %u cells\n", size/1024.0/1024.0, n);
            return false;
        }
        n_long = n;
        if (leaves || size > 0) {
            LLAMA_LOG_INFO("llama_kv_pages: %u cells, %.0f MiB of K and V are in host memory, %.1f ms\n", n, n_host()*size_page/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
        }
    } else if (shrink && n + N_SLACK <= n_home) {
        GGML_ASSERT(arrange(0, true, n)); // the device has a page for each of them
        n_long = 0;
        LLAMA_LOG_INFO("llama_kv_pages: %u cells, all pages are on the device again, %.1f ms\n", n, (ggml_time_us() - t0)/1000.0);
        lend(n, shrink);
        return true;
    } else if (shrink && std::any_of(parts.begin(), parts.end(), [&](const part & p) { return p.index && n_pages(p, std::max(n, n_home) + N_SLACK) < n_pages(p, n_long); })) {
        n = std::max(n, n_home);
        GGML_ASSERT(arrange(n, false, n));
        n_long = n;
    }
    lend(n, false);
    return true;
}

void llama_kv_pages::reset() {
    GGML_ASSERT(arrange(0, true, 0));
    n_long = 0;
}

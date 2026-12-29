#pragma once

#include "ggml-backend-pages.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// K, V and index keys of a long sequence in the memory of the device and of the host, for graphs that read only the listed cells of K and V
//
// TIGWELD_KV_DEVICE_CELLS=<n>: the device has memory for n cells, the tensors have addresses for all of them (see ggml_backend_pages_i)
//   up to n cells all pages are at home: on the device, like in a cache with n cells
//   in a longer sequence the index keys stay on the device, because each token reads all of them. They get their memory from K and V:
//   the pages with the oldest cells stay there, the others go to the host, and the kernels read the few rows they need over the bus
class llama_kv_pages {
public:
    // for caches with n_size cells. nullptr if it is off, or if the device cannot do it
    static std::shared_ptr<llama_kv_pages> create(ggml_backend_dev_t dev, uint32_t n_size);

    // memory for the tensors of a cache with one row per cell, nullptr if there is not enough. index: the tensors stay on the device
    ggml_backend_buffer_ptr alloc(ggml_context * ctx, bool index);

    // the bytes of a tensor or a buffer that are on the device when the pages are at home
    size_t home_size(const ggml_tensor * t) const;
    size_t home_size(ggml_backend_buffer_t buf) const;

    // the free cells of a cache can have another user, see llama_kv_cache::lend_cells. It only gets memory of the pages at home
    using use_cells_cb = std::function<void(uint32_t n, bool shrink)>;
    void set_lent(const void * cache, use_cells_cb use);

    // before host memory is needed: true if the system has so many bytes for it
    void set_make_ram(std::function<bool(size_t size)> fn) { make_ram = std::move(fn); }

    // before the first n cells of the cache are read or written, shrink: the data of the other cells is not needed
    // false if there is not enough memory, the cells that were in use keep their data
    bool use(const void * cache, uint32_t n, bool shrink);

    // all pages go home, the data is lost
    void reset();

    // bytes of host memory that n cells need on top of what the pages have now
    size_t size_grow(uint32_t n) const;

private:
    struct part {
        ggml_tensor *         tensor;
        ggml_backend_buffer_t buf;
        uint32_t              first;  // page of the buffer
        uint32_t              n_all;  // pages for all cells
        uint32_t              n_home; // pages on the device at home
        bool                  index;
        std::vector<ggml_backend_page_place> place; // of each page
    };

    struct user {
        const void * cache;
        use_cells_cb use;
    };

    llama_kv_pages(const ggml_backend_pages_i * iface, ggml_backend_dev_t dev, uint32_t n_size, uint32_t n_home) :
        iface(iface), dev(dev), size_page(iface->get_page_size(dev)), n_size(n_size), n_home(n_home) {}

    uint32_t n_pages(const part & p, uint32_t n) const;

    // the pages of each part that are on the device in a sequence of n cells
    std::vector<uint32_t> n_device(uint32_t n) const;

    uint32_t n_host() const;

    // the pages go to their places for n cells, or home. The data of the first n_keep cells stays
    bool arrange(uint32_t n, bool home, uint32_t n_keep);

    const ggml_backend_pages_i * iface;
    const ggml_backend_dev_t     dev;
    const size_t                 size_page;

    const uint32_t n_size;
    const uint32_t n_home;     // cells
    uint32_t       n_pool = 0; // pages of the device
    uint32_t       n_long = 0; // 0: the pages are at home, else there is memory for so many cells

    std::vector<part> parts;
    std::vector<user> users;

    std::function<bool(size_t size)> make_ram;
};

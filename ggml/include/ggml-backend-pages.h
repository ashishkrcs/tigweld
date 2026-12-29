#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // A buffer of a device whose pages can also be in the memory of the host. All its addresses are there from the start, a page gets memory when somebody needs it
    // The kernels of the device can use both kinds of pages, and a page that moves keeps its address
    // A backend that can do this has these functions at the proc address "ggml_backend_pages_i"

    enum ggml_backend_page_place {
        GGML_BACKEND_PAGE_NONE, // no memory, nobody can read or write it
        GGML_BACKEND_PAGE_DEVICE,
        GGML_BACKEND_PAGE_HOST,
    };

    struct ggml_backend_page_move {
        uint32_t page;
        enum ggml_backend_page_place place;
    };

    struct ggml_backend_pages_i {
        // bytes of a page, 0 if the device has no such buffers
        size_t (*get_page_size)(ggml_backend_dev_t dev);

        // a buffer of the default type of the device, its pages have no memory
        // share: a buffer like this one, both use the same pages of the device. Can be NULL
        ggml_backend_buffer_t (*alloc_buffer)(ggml_backend_dev_t dev, size_t size, ggml_backend_buffer_t share);

        // n_pages more pages of the device for the buffer and those that share them, until the last of them is freed. false if there is not enough memory
        bool (*reserve)(ggml_backend_buffer_t buffer, size_t n_pages);

        // moves pages in the order of the list. A page keeps its data if it had memory, else it is filled with zeros
        // waits for the device, and nothing that uses the pages may start before the end of the call
        // returns the number of moves that are done, less than n_moves if no reserved page of the device is free or if the host has not enough memory
        size_t (*move)(ggml_backend_buffer_t buffer, const struct ggml_backend_page_move * moves, size_t n_moves);

        enum ggml_backend_page_place (*get_place)(ggml_backend_buffer_t buffer, uint32_t page);
    };

#ifdef  __cplusplus
}
#endif

#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "ggml-backend-pages.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

// the memory of a ggml_backend_pages_i buffer

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)

static constexpr size_t GGML_CUDA_PAGE_SIZE = 2ull << 20;

// pages of the device that some buffers share
struct ggml_cuda_page_pool {
    const int device;
    const int physical; // the id for the driver
    std::vector<CUmemGenericAllocationHandle> free;

    ggml_cuda_page_pool(const int device, const int physical) : device(device), physical(physical) {}

    ~ggml_cuda_page_pool() {
        for (const auto & handle : free) {
            CU_CHECK(cuMemRelease(handle));
        }
    }

    // 0 if there is not enough memory
    static CUmemGenericAllocationHandle make(const CUmemLocation location) {
        CUmemAllocationProp prop = {};
        prop.type     = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = location;
        CUmemGenericAllocationHandle handle = 0;
        return cuMemCreate(&handle, GGML_CUDA_PAGE_SIZE, &prop, 0) == CUDA_SUCCESS ? handle : 0;
    }

    bool reserve(const size_t n) {
        const size_t n_old = free.size();
        for (size_t i = 0; i < n; ++i) {
            const CUmemGenericAllocationHandle handle = make(location(GGML_BACKEND_PAGE_DEVICE));
            if (handle == 0) {
                for (; free.size() > n_old; free.pop_back()) {
                    CU_CHECK(cuMemRelease(free.back()));
                }
                return false;
            }
            free.push_back(handle);
        }
        return true;
    }

    CUmemLocation location(const ggml_backend_page_place place) const {
        CUmemLocation res = {};
        res.type = place == GGML_BACKEND_PAGE_HOST ? CU_MEM_LOCATION_TYPE_HOST_NUMA : CU_MEM_LOCATION_TYPE_DEVICE;
        res.id   = place == GGML_BACKEND_PAGE_HOST ? 0 : physical;
        return res;
    }
};

// each page is an allocation of its own: a part of an allocation cannot be unmapped
struct ggml_cuda_pages {
    struct page {
        CUmemGenericAllocationHandle handle = 0;
        ggml_backend_page_place place = GGML_BACKEND_PAGE_NONE;
    };

    const CUdeviceptr base;
    const CUdeviceptr window; // the addresses of one more page, for the new memory of a page that moves
    std::vector<page> pages;
    std::shared_ptr<ggml_cuda_page_pool> pool;

    ggml_cuda_pages(const CUdeviceptr base, const size_t n_pages, const CUdeviceptr window, std::shared_ptr<ggml_cuda_page_pool> pool) :
        base(base), window(window), pages(n_pages), pool(std::move(pool)) {}

    ~ggml_cuda_pages() {
        CUDA_CHECK(cudaDeviceSynchronize());
        for (size_t i = 0; i < pages.size(); ++i) {
            drop(i);
        }
    }

    CUdeviceptr address(const size_t i) const {
        return base + i*GGML_CUDA_PAGE_SIZE;
    }

    void map(const CUdeviceptr at, const page & p) const {
        CU_CHECK(cuMemMap(at, GGML_CUDA_PAGE_SIZE, 0, p.handle, 0));
        // the CPU has no access without an entry for the host
        CUmemAccessDesc access[2] = {};
        access[0].location = pool->location(GGML_BACKEND_PAGE_DEVICE);
        access[0].flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access[1].location = pool->location(GGML_BACKEND_PAGE_HOST);
        access[1].flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU_CHECK(cuMemSetAccess(at, GGML_CUDA_PAGE_SIZE, access, p.place == GGML_BACKEND_PAGE_HOST ? 2 : 1));
    }

    // the page loses its memory, the device must be done with it
    void drop(const size_t i) {
        page & p = pages[i];
        if (p.place == GGML_BACKEND_PAGE_NONE) {
            return;
        }
        CU_CHECK(cuMemUnmap(address(i), GGML_CUDA_PAGE_SIZE));
        if (p.place == GGML_BACKEND_PAGE_DEVICE) {
            pool->free.push_back(p.handle);
        } else {
            CU_CHECK(cuMemRelease(p.handle));
        }
        p = {};
    }

    size_t move(const ggml_backend_page_move * moves, const size_t n_moves) {
        bool synced = false;
        size_t n = 0;
        for (; n < n_moves; ++n) {
            const size_t i = moves[n].page;
            GGML_ASSERT(i < pages.size());
            page & p = pages[i];
            page   next;
            next.place = moves[n].place;
            if (next.place == p.place) {
                continue;
            }
            if (!synced && p.place != GGML_BACKEND_PAGE_NONE) {
                CUDA_CHECK(cudaDeviceSynchronize()); // cuMemUnmap may not wait
                synced = true;
            }
            if (next.place == GGML_BACKEND_PAGE_DEVICE) {
                if (pool->free.empty()) {
                    break;
                }
                next.handle = pool->free.back();
                pool->free.pop_back();
            } else if (next.place == GGML_BACKEND_PAGE_HOST) {
                next.handle = pool->make(pool->location(GGML_BACKEND_PAGE_HOST));
                if (next.handle == 0) {
                    break;
                }
            }
            if (next.place != GGML_BACKEND_PAGE_NONE && p.place != GGML_BACKEND_PAGE_NONE) {
                map(window, next);
                CUDA_CHECK(cudaMemcpyAsync((void *) window, (const void *) address(i), GGML_CUDA_PAGE_SIZE, cudaMemcpyDefault, cudaStreamPerThread));
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                CU_CHECK(cuMemUnmap(window, GGML_CUDA_PAGE_SIZE));
                drop(i);
                map(address(i), next);
            } else if (next.place != GGML_BACKEND_PAGE_NONE) {
                map(address(i), next);
                CUDA_CHECK(cudaMemsetAsync((void *) address(i), 0, GGML_CUDA_PAGE_SIZE, cudaStreamPerThread));
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            } else {
                drop(i);
            }
            p = next;
        }
        return n;
    }

    // Calls fn(offset, size) for the parts of a memory range that a copy or memset of the driver can take: pages of the device next to each other, or a page of the host.
    // The driver crashes when a copy has pages of both kinds. skip: leaves out the pages without memory
    template <typename F>
    void parts(const void * ptr, const size_t size, const bool skip, F && fn) const {
        const size_t offs = (CUdeviceptr) ptr - base;
        GGML_ASSERT((CUdeviceptr) ptr >= base && offs + size <= pages.size()*GGML_CUDA_PAGE_SIZE);
        for (size_t first = 0; first < size; ) {
            size_t i = (offs + first)/GGML_CUDA_PAGE_SIZE;
            const ggml_backend_page_place place = pages[i].place;
            do {
                ++i;
            } while (place != GGML_BACKEND_PAGE_HOST && i*GGML_CUDA_PAGE_SIZE < offs + size && pages[i].place == place);
            const size_t last = std::min(size, i*GGML_CUDA_PAGE_SIZE - offs);
            if (place != GGML_BACKEND_PAGE_NONE) {
                fn(first, last - first);
            } else {
                GGML_ASSERT(skip && "a page without memory");
            }
            first = last;
        }
    }
};

#else

struct ggml_cuda_pages {
    template <typename F>
    void parts(const void *, size_t, bool, F &&) const {}
};

#endif // defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)

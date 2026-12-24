#include "host-range.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(_WIN32)
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

struct ggml_cuda_host_range {
    static constexpr size_t part = 4ull << 20;

    CUdeviceptr base = 0;
    size_t      size = 0; // multiple of part

    std::vector<CUmemGenericAllocationHandle> parts; // 0: no memory

    ~ggml_cuda_host_range() {
        for (size_t i = 0; i < parts.size(); ++i) {
            drop(i);
        }
        if (base != 0) {
            cuMemAddressFree(base, size);
        }
    }

    bool make(size_t i) {
        CUmemAllocationProp prop = {};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = 0;

        // the CPU has no access without an entry for the host location
        CUmemAccessDesc access[2] = {};
        access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[0].location.id   = 0;
        access[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access[1].location      = prop.location;
        access[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        CUmemGenericAllocationHandle handle = 0;
        if (cuMemCreate(&handle, part, &prop, 0) != CUDA_SUCCESS) {
            return false;
        }
        if (cuMemMap(base + i*part, part, 0, handle, 0) != CUDA_SUCCESS) {
            cuMemRelease(handle);
            return false;
        }
        parts[i] = handle;
        if (cuMemSetAccess(base + i*part, part, access, 2) != CUDA_SUCCESS) {
            drop(i);
            return false;
        }
        return true;
    }

    void drop(size_t i) {
        if (parts[i] != 0) {
            cuMemUnmap(base + i*part, part);
            cuMemRelease(parts[i]);
            parts[i] = 0;
        }
    }
};

static ggml_cuda_host_range * get_range(ggml_backend_buffer_t buffer);

static void host_range_free_buffer(ggml_backend_buffer_t buffer) {
    delete get_range(buffer);
}

static void * host_range_get_base(ggml_backend_buffer_t buffer) {
    return (void *) get_range(buffer)->base;
}

static void host_range_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);
}

static void host_range_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
}

static void host_range_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}

// only the parts with memory
static void host_range_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * range = get_range(buffer);
    for (size_t i = 0; i < range->parts.size(); ++i) {
        if (range->parts[i] != 0) {
            memset((char *) range->base + i*range->part, value, range->part);
        }
    }
}

static const ggml_backend_buffer_i host_range_interface = {
    /* .free_buffer     = */ host_range_free_buffer,
    /* .get_base        = */ host_range_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ host_range_memset_tensor,
    /* .set_tensor      = */ host_range_set_tensor,
    /* .get_tensor      = */ host_range_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ host_range_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static ggml_cuda_host_range * get_range(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer->iface.free_buffer == host_range_free_buffer);
    return (ggml_cuda_host_range *) buffer->context;
}

ggml_backend_buffer_t ggml_backend_cuda_host_range_alloc(size_t size) {
    int       n_dev = 0;
    CUdevice  dev   = 0;
    int       have  = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev != 1 || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&have, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || have == 0) {
        return nullptr;
    }
    auto range = std::make_unique<ggml_cuda_host_range>();
    range->size = GGML_PAD(std::max<size_t>(size, 1), range->part);
    if (cuMemAddressReserve(&range->base, range->size, 0, 0, 0) != CUDA_SUCCESS) {
        range->base = 0;
        return nullptr;
    }
    range->parts.resize(range->size/range->part);

    // try it once, the attribute does not tell about the access of the CPU
    if (!range->make(0)) {
        return nullptr;
    }
    range->drop(0);

    const size_t size_all = range->size;
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_type(), host_range_interface, range.release(), size_all);
}

bool ggml_backend_cuda_host_range_use(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool use) {
    auto * range = get_range(buffer);
    GGML_ASSERT(offset + size <= range->size);
    if (size == 0) {
        return true;
    }
    const size_t part = range->part;
    if (use) {
        for (size_t i = offset/part; i <= (offset + size - 1)/part; ++i) {
            if (range->parts[i] == 0 && !range->make(i)) {
                return false;
            }
        }
    } else {
        for (size_t i = (offset + part - 1)/part; i < (offset + size)/part; ++i) {
            range->drop(i);
        }
    }
    return true;
}
#else
ggml_backend_buffer_t ggml_backend_cuda_host_range_alloc(size_t) {
    return nullptr;
}

bool ggml_backend_cuda_host_range_use(ggml_backend_buffer_t, size_t, size_t, bool) {
    return false;
}
#endif

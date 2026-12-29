#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// a ring of weights that are not on the device: they are copied from pinned host memory into a few slots, each one as soon as the one before it in its slot is used
// get it with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ring_i")
struct ggml_backend_cuda_ring;
// the data of a matrix: n_rows pieces of the same size that are stride bytes apart, or 1 piece
struct ggml_backend_cuda_ring_src {
    const void * data;
    size_t       stride;
    int64_t      n_rows;
};
struct ggml_backend_cuda_ring_i {
    struct ggml_backend_cuda_ring * (*init)(ggml_backend_dev_t dev, int n_slots);
    // in the order of their use. The weights of an entry are matrices of GGML_OP_MUL_MAT, the last one is used last
    // graphs of another kind have a chain of their own in the same slots
    void (*add) (struct ggml_backend_cuda_ring * ring, int chain, int slot, struct ggml_tensor * const * weights, const struct ggml_backend_cuda_ring_src * src, int n_weights);
    void (*free)(struct ggml_backend_cuda_ring * ring);
};

// weights in tiles: the same bits and the same size in another order, GGML_OP_MUL_MAT is faster with them for few columns. Such a tensor has GGML_TENSOR_FLAG_TILES
// get it with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tiles_i")
struct ggml_backend_cuda_tiles_i {
    int n_rows; // of a tile: the columns [a, b) of these rows are contiguous if a and b are multiples of 512
    // brings the weights into tiles where that is possible, returns the number of these tensors
    int  (*convert)(struct ggml_tensor ** tensors, int n);
    // false if there are no tiles for such a matrix, else the device can use them after this
    bool (*init)(ggml_backend_dev_t dev, enum ggml_type type, int64_t ncols, int64_t nrows);
    // on the host, the rows of src are stride bytes apart
    void (*pack)(enum ggml_type type, int64_t ncols, int64_t nrows, const void * src, size_t stride, void * dst);
};

// device memory that the driver takes back by itself when another program needs memory. The data stays right, the device then reads it over PCIe
// get it with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_loan_i")
struct ggml_backend_cuda_loan_i {
    // nullptr if the device cannot do this
    ggml_backend_buffer_type_t (*buffer_type)(ggml_backend_dev_t dev);
    // the bytes of the buffer that the device has. bring: it gets the rest back if there is enough free memory, a new buffer has no memory yet
    size_t (*fetch)(ggml_backend_buffer_t buffer, bool bring);
};

// device memory in pages that can have a second address, so memory that is free in many tensors can be one piece in another buffer
// get it with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pages_i")
struct ggml_backend_cuda_pages_i {
    size_t size; // of a page
    // each tensor of such a buffer starts at a page. nullptr if the device cannot do this
    ggml_backend_buffer_type_t (*buffer_type)(ggml_backend_dev_t dev);
    // a buffer with n_new pages of its own and then these pages of other buffers of this type, which can be freed first. nullptr if there is not enough memory
    ggml_backend_buffer_t (*join)(ggml_backend_dev_t dev, int64_t n_new, void * const * pages, int64_t n_pages);
    // copies n_rows rows of width bytes in the buffer. They can overlap if tmp, device memory for all of these bytes, is not nullptr
    void (*copy)(ggml_backend_buffer_t buffer, void * dst, size_t dst_stride, const void * src, size_t src_stride, size_t width, int64_t n_rows, void * tmp);
};

#ifdef  __cplusplus
}
#endif

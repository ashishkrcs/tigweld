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
struct ggml_backend_cuda_ring_i {
    struct ggml_backend_cuda_ring * (*init)(ggml_backend_dev_t dev, int n_slots);
    // in the order of their use. The weights of an entry are matrices of GGML_OP_MUL_MAT, the last one is used last
    // graphs of another kind have a chain of their own in the same slots
    void (*add) (struct ggml_backend_cuda_ring * ring, int chain, int slot, struct ggml_tensor * const * weights, const void * const * src, int n_weights);
    void (*free)(struct ggml_backend_cuda_ring * ring);
};

#ifdef  __cplusplus
}
#endif

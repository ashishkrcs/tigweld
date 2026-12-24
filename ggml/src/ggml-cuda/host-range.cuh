#pragma once

#include "ggml-backend.h"

// Host memory that the device can read and write, with one address for the CPU and the device. The range is only reserved, its parts get memory when they are used.
// nullptr: the driver cannot do it
ggml_backend_buffer_t ggml_backend_cuda_host_range_alloc(size_t size);

// use: all bytes of [offset, offset + size) have memory after it, false: out of memory
// else: the parts that are completely inside lose their memory, the device must not work with them
bool ggml_backend_cuda_host_range_use(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool use);

// all memory of src goes to dst with its data, dst has the same size and no memory. the device must not work with src
// it has no address in dst until ggml_backend_cuda_host_range_use asks for it
void ggml_backend_cuda_host_range_move(ggml_backend_buffer_t dst, ggml_backend_buffer_t src);

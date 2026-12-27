#pragma once

#include "common.cuh"

struct ggml_backend_cuda_ring_i;
const ggml_backend_cuda_ring_i * ggml_cuda_weight_ring_interface();

// true if src[0] of the node is in a slot of a ring
bool ggml_cuda_weight_ring_has(const ggml_tensor * node);

// a fused kernel reads the weights of several nodes at once, false if only the ones of this node are sure to be in a slot
bool ggml_cuda_weight_ring_can_fuse(const ggml_tensor * node);

// before and after the kernels of a node are in the stream
void ggml_cuda_weight_ring_begin(const ggml_tensor * node, cudaStream_t stream);
void ggml_cuda_weight_ring_end  (const ggml_tensor * node, cudaStream_t stream);

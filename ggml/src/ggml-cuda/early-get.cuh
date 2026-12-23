#pragma once

// TIGWELD_EARLY_GET=1: the router kernel (moe-router.cuh) writes its input and its results to pinned host memory itself and sets a flag there.
// The host has them before the graph ends, and no copies run behind the graph.
//
// A backend context has the wanted destinations and a flag in host memory, and the number of router runs in device memory.
// The host asks after the launch: it writes each destination with the number of the run in the upper 16 bits.
// A kernel that reads them too early finds an old number and does not make the copy. The flag has the number of the run and a bit for each copy
// that was made, the host makes the others itself.

#include <cstddef>
#include <cstdint>

enum ggml_cuda_early_item {
    GGML_CUDA_EARLY_X, // the input
    GGML_CUDA_EARLY_WEIGHTS,
    GGML_CUDA_EARLY_IDS,
    GGML_CUDA_EARLY_IDS_2, // for a second reader
    GGML_CUDA_EARLY_NEXT, // the scores for the next layer
    GGML_CUDA_EARLY_COUNT,
};

struct ggml_cuda_early_args {
    const uint64_t * want; // host memory, null: no copies
    uint32_t       * flag; // host memory, the number of the run << 8 | the copies that were made
    uint32_t       * runs; // device memory
};

// the router of a graph
struct ggml_cuda_early_router {
    bool         active = false;
    const void * src [GGML_CUDA_EARLY_COUNT] = {};
    size_t       size[GGML_CUDA_EARLY_COUNT] = {};
};

struct ggml_backend_cuda_context;

// at the launch of a router kernel: args.want stays null if it has to make no copies. In ggml-cuda.cu
void ggml_cuda_early_add(const ggml_backend_cuda_context & ctx, ggml_cuda_early_router router, ggml_cuda_early_args & args);

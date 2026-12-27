#pragma once

// The inner nodes of the fused kernels for the batches of a prompt can stay without memory of the compute buffer, see set_no_memory in ggml-backend-impl.h.
// Then a kernel must take them, there is no other way to compute them. No CUDA in here, so that tests can plan a graph without a card.

#include <cstddef>
#include <cstdlib>

// TIGWELD_NO_MEMORY=<MiB>: on, with this much memory for a part of the hidden units of the routed experts
static inline size_t ggml_cuda_no_memory_part() {
    static const size_t part = [] {
        const char * env = getenv("TIGWELD_NO_MEMORY");
        const int n = env != nullptr ? atoi(env) : 0;
        return n > 0 ? (size_t) n*1024*1024 : 0;
    }();
    return part;
}

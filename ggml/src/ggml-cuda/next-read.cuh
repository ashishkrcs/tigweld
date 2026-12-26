#pragma once

// The memory of the card has little to do while a kernel ends and the next one starts: the last blocks compute, the first ones wait for their first reads.
// A kernel that knows what the next one reads can ask for the start of it. Nobody waits for this data, it stays in the L2 until the next kernel reads it.

#include <cuda_runtime.h>

struct ggml_cuda_next_read {
    const char * data = nullptr;
    int          size = 0; // bytes
};

// host: what the kernel that is launched now can ask for, see ggml_cuda_next_read_set
ggml_cuda_next_read & ggml_cuda_next_read_now();

// thread rank of n threads asks for its part, an L2 line has 4 sectors of 32 bytes
static __device__ __forceinline__ void ggml_cuda_ask_next(const ggml_cuda_next_read & next, const int rank, const int n) {
    for (int i = rank; i < next.size/32; i += n) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(next.data + 32*(size_t) i));
    }
}

#pragma once

// Memory aligned to a cache line. Windows has no aligned_alloc, and memory of _aligned_malloc must not go to free

#include <cstddef>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif

static inline void * ggml_cpu_aligned_new(size_t align, size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size, align);
#else
    return aligned_alloc(align, size);
#endif
}

static inline void ggml_cpu_aligned_delete(void * ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

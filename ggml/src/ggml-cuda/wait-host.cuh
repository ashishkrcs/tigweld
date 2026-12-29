#pragma once

#include <cstdint>

// this thread waits until the host sets the flag in pinned memory, then it can read what the host wrote before the flag
// late: in pinned memory, set to 1 if the flag does not come
static __device__ __forceinline__ void ggml_cuda_wait_host(const uint32_t * flag, uint32_t * late) {
    const long long t0 = clock64();
    while (true) {
        uint32_t v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
        if (v != 0) {
            return;
        }
        // the display driver stops kernels that run for some seconds. After a late part the step is lost, so the next ones do not wait long
        const long long t = clock64() - t0;
        if (t > 2000000000ll || (t > 2000000ll && *(const volatile uint32_t *) late != 0)) {
            *(volatile uint32_t *) late = 1;
            return;
        }
    }
}

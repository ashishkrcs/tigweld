#pragma once

#include "common.cuh"

#include <cstdint>
#include <type_traits>

// 8 values of a Q8_0 row, from two aligned words. The rows start at a multiple of 8 bytes
template <typename T, int ne>
static __device__ __forceinline__ void q8_0_to_halves(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(std::is_same_v<T, half> && ne == 8, "bad type");
#ifdef FP16_AVAILABLE
    const block_q8_0 * x = (const block_q8_0 *) vx + i0/QK8_0;

    const uintptr_t at    = (uintptr_t) (x->qs + i0%QK8_0);
    const int       shift = 8*(int) (at & 7);
    const uint64_t  lo    = *(const uint64_t *) ( at      & ~(uintptr_t) 7);
    const uint64_t  hi    = *(const uint64_t *) ((at + 7) & ~(uintptr_t) 7);
    const uint64_t  q     = shift == 0 ? lo : lo >> shift | hi << (64 - shift);
    const half2     d     = __half2half2(x->d);
    const half2     start = __half2half2(half(1664.0f));

#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        // 1536 + 128 + value has all its bits in an FP16 number
        const uint32_t b = (uint32_t) (q >> 16*l);
        const uint32_t h = (((b & 0xffu) | (b & 0xff00u) << 8) ^ 0x00800080u) + 0x66006600u;
        half2 v;
        *(uint32_t *) &v = h;
        ((half2 *) dst)[l] = d*__hsub2(v, start);
    }
#else
    GGML_UNUSED_VARS(vx, dst, i0);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

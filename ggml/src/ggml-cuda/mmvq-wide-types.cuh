#pragma once

#include "common.cuh"
#include "common-math.cuh"

#include <cstdint>

// exact for |s| < 2^22
static __device__ __forceinline__ float wide_i2f(const int s) {
    return __int_as_float(s + 0x4B400000) - 12582912.0f;
}

static __device__ __forceinline__ float wide_half(const void * p) {
    return __half2float(__ushort_as_half(*(const uint16_t *) p));
}

// n ints at an address that is a multiple of 2
template <int n>
static __device__ __forceinline__ void wide_load(const char * p, uint32_t * v) {
    const bool half = (uintptr_t) p & 2;
    const uint32_t * q = (const uint32_t *) (p - (half ? 2 : 0));
    uint32_t w = q[0];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const uint32_t next = i < n - 1 || half ? q[i + 1] : 0;
        v[i] = __funnelshift_rc(w, next, half ? 16 : 0);
        w = next;
    }
}

// The K quants keep 4 values 32 apart in a byte, so a lane owns 8 bytes, that is 8 values of each of the 4 parts of 128 values. Each part has a scale of its own.
// scale: factors of the sums of the products, minus: factors of the sums of src1
template <ggml_type type> struct wide_k_type;

template <> struct wide_k_type<GGML_TYPE_Q3_K> {
    static constexpr int  bs = sizeof(block_q3_K);
    static constexpr bool has_minus = false;
    static __device__ __forceinline__ void load(const char * b, const int i, int (&v)[8], float (&scale)[4], float (&)[4]) {
        uint32_t hm[2];
        uint32_t q[2];
        uint32_t sc[3];
        wide_load<2>(b + offsetof(block_q3_K, hmask) + 8*(i%4), hm);
        wide_load<2>(b + offsetof(block_q3_K, qs)    + 8*i, q);
        wide_load<3>(b + offsetof(block_q3_K, scales), sc);
        const float d = wide_half(b + offsetof(block_q3_K, d));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                v[2*g + k] = (int) (((q[k] >> 2*g) & 0x03030303u) | (((~hm[k] >> (4*(i/4) + g)) & 0x01010101u)*0xFCu));
            }
            const int k  = 2*g + (i%4)/2; // of 8 scales
            const uint32_t lo = (sc[k/4] >> (8*(k%4) + 4*(i/4))) & 15;
            const uint32_t hi = (sc[2] >> (8*(k%4) + 2*(k/4) + 4*(i/4))) & 3;
            scale[g] = d*wide_i2f((int) (lo | hi << 4) - 32);
        }
    }
};

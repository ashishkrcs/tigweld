#pragma once

#include "common.cuh"
#include "common-reduce.cuh"

#include <cstdint>

// a part of a q8_1 row with the same bits as from quantize_q8_1: 4 values per lane, 8 lanes make block i/8. store: false for lanes that only take part in the shuffles
static __device__ __forceinline__ void q8_store4(block_q8_1 * y, const int64_t i, const float4 v, const bool store = true) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);

    const float d = amax / 127.0f;
    char4 q;
    q.x = amax == 0.0f ? 0 : roundf(v.x / d);
    q.y = amax == 0.0f ? 0 : roundf(v.y / d);
    q.z = amax == 0.0f ? 0 : roundf(v.z / d);
    q.w = amax == 0.0f ? 0 : roundf(v.w / d);
    const int sum = warp_reduce_sum<8>((int) q.x + q.y + q.z + q.w);
    if (!store) {
        return;
    }

    block_q8_1 & b = y[i / 8];
    ((char4 *) b.qs)[i % 8] = q;
    if (i % 8 == 0) {
        b.ds = make_half2(d, d * sum);
    }
}

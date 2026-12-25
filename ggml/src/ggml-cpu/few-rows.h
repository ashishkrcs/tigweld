#pragma once

#include "ggml.h"

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// a matrix times a few input rows with one decode of the weights for all of them
bool ggml_cpu_few_rows_supported(enum ggml_type type);

// rows [r0, r1) of w times nr rows of block_q8_K values: out[r*stride_out + i], stride_out in floats
void ggml_cpu_few_rows(enum ggml_type type, int64_t n, const char * w, size_t stride_w, int64_t r0, int64_t r1,
        const char * x, size_t stride_x, int nr, float * out, size_t stride_out);

#ifdef __cplusplus
}
#endif

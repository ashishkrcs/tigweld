#pragma once
#include "common-context.cuh"

// rows of t (F32, contiguous): writes each value that is at least a threshold as {index, value} to host memory, in no order
// the threshold is not above the k-th largest value of the row, so the k largest values are always there. With k = 0 it is the largest value minus cut
// out: pinned host memory, cap entries of 2x 4 bytes per row, the caller sets the unused ones; if all are used, some values can be missing
// async on the stream of the backend, false if it is not possible
bool ggml_backend_cuda_logits_top(ggml_backend_t backend, const ggml_tensor * t, int k, float cut, int cap, void * out);

#pragma once

#include "common-context.cuh"

// the grouped convolution over the tokens of a block that build_dflash2_conv makes, with two taps:
//   y[t] = (coeff[t][0] + base[0])*x[t] + (coeff[t][1] + base[1])*x[t - 1]   (+ residual[t])
// i is the REPEAT of the coefficients. Returns the number of nodes to skip after it, 0 if the nodes are something else
int ggml_cuda_try_fuse_group_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

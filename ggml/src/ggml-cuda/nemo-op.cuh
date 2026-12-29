#pragma once

#include "common-context.cuh"

#include "ggml-backend-impl.h"

// TIGWELD_NEMO_FUSE: the small ops between the matmuls of a NemoChonk block in a few kernels, see nemo.cuh.
// Bits: 1 recurrent layer, 2 residual streams, 4 activation of a dense FFN, 8 sum of the routed experts, 16 print what does not match, 32 also for the batches of a prompt, see nemo-pp.cuh,
// 64 all that the card does between two parts of the CPU as one kernel, see nemo-hand.cuh (needs TIGWELD_Q8_SHARE and a router in BF16).
// Each of these bits also makes the model builder put the nodes next to each other.
// TIGWELD_NEMO_AHEAD (2): tokens that the prompt kernel fetches ahead.

// returns the number of nodes to skip
int ggml_cuda_try_fuse_nemo(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// called from graph_optimize: what a kernel reads stays allocated until its last result
void ggml_cuda_nemo_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the results that a kernel for node i would also write as q8_1 rows, returns their number
int ggml_cuda_nemo_outputs(const ggml_cgraph * cgraph, int i, const ggml_tensor * (&outs)[2]);

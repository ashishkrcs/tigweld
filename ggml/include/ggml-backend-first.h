#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // Queues the first n nodes of a split while the host prepares an input weight that only the other nodes read
    // Only for the `graph` of a ggml_backend_sched_copy_callback: the scheduler computes the nodes that are left when the callback returns
    GGML_API enum ggml_status ggml_backend_graph_compute_first(ggml_backend_t backend, struct ggml_cgraph * graph, int n);

    // Like ggml_backend_tensor_get_async for a result of the graph that was launched last, but a kernel of this graph makes the copy
    // Returns false if this is not possible, then nothing was done. After true, the data must not be read before ggml_backend_wait_early
    GGML_API bool ggml_backend_tensor_get_early(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t size);
    // Waits for the copies above, the backend can still compute the end of the graph
    GGML_API void ggml_backend_wait_early(ggml_backend_t backend);

#ifdef  __cplusplus
}
#endif

#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // Queues the first n nodes of a split while the host prepares an input weight that only the other nodes read
    // Only for the `graph` of a ggml_backend_sched_copy_callback: the scheduler computes the nodes that are left when the callback returns
    GGML_API enum ggml_status ggml_backend_graph_compute_first(ggml_backend_t backend, struct ggml_cgraph * graph, int n);

#ifdef  __cplusplus
}
#endif

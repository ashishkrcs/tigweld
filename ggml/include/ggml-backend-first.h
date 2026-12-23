#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // Queues the first n nodes of a split while the host prepares an input weight that only the other nodes read
    // Only for the `graph` of a ggml_backend_sched_copy_callback: the scheduler computes the nodes that are left when the callback returns
    GGML_API enum ggml_status ggml_backend_graph_compute_first(ggml_backend_t backend, struct ggml_cgraph * graph, int n);

    // TIGWELD_ROUTER_HOST=1: a kernel can write its results to pinned host memory itself, then no copy has to run after the graph
    // want: before the launch, where a result of the next graph is needed. No effect if the backend cannot do it
    // got:  after the launch, true if the last graph writes the result there. It is complete when the graph is
    GGML_API void ggml_backend_graph_want(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t size);
    GGML_API bool ggml_backend_graph_got (ggml_backend_t backend, const struct ggml_tensor * tensor, const void * data, size_t size);

    // called before the launch of a split for each host weight that the copy callback will get for the next split, with the arguments of the copy callback
    typedef void (*ggml_backend_sched_want_callback)(ggml_backend_t backend, const struct ggml_tensor * src, const struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);
    GGML_API void ggml_backend_sched_set_want_callback(ggml_backend_sched_t sched, ggml_backend_sched_want_callback callback);

#ifdef  __cplusplus
}
#endif

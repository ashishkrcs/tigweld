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

    // TIGWELD_LOAN_MIB=<n>: n MiB of device memory that the driver takes back by itself when another program needs memory. The data stays right, but the device reads it slowly then
    // take: bytes [offs, offs + size) come to the device, returns their address, NULL if the backend has no such memory
    // give: all of it goes back and the data is lost. The device must be done with it
    GGML_API void * ggml_backend_loan_take(ggml_backend_t backend, size_t offs, size_t size);
    GGML_API void   ggml_backend_loan_give(ggml_backend_t backend);

    // Device memory whose owner does not need it for now: the next buffer of the default type that fits is made there, one at a time
    // NULL ends it, the buffer must be gone then. Returns false if the backend cannot do it
    GGML_API bool ggml_backend_dev_lend(ggml_backend_dev_t dev, void * base, size_t size);

    // TIGWELD_ONE_LAUNCH=1: all the work of a device for a graph is one launch, also if CPU splits run in between. The device waits for the host itself, at flags in pinned host memory
    // a backend that can do this has these functions at the proc address "ggml_backend_record_i"
    struct ggml_backend_record_i {
        // false if the graph cannot be recorded
        bool   (*supports)(ggml_backend_t backend, struct ggml_cgraph * graph);
        // what is queued on the backend between begin and end is recorded, it does not run. The host must not wait for the backend in between
        void   (*begin)   (ggml_backend_t backend);
        void   (*wait)    (ggml_backend_t backend, uint32_t * flag, uint32_t * late); // the device waits until the host sets the flag. After a second it sets `late` and goes on
        void   (*signal)  (ggml_backend_t backend, uint32_t * flag);                  // the device sets the flag, the host can then read all the results before it
        void * (*end)     (ggml_backend_t backend);
        void   (*launch)  (ggml_backend_t backend, void * record);
        void   (*free)    (void * record);
    };

    // the callback gets the host weights that the splits of the device read, with the arguments of the copy callback:
    //   CHECK:   false if the work for this split cannot be recorded
    //   READ:    in the record, queues the reads of the results that the host needs for this split
    //   QUEUE:   in the record, queues the copy of the weight, and what the copy callback does with the graph
    //   START:   before a launch, false if the record cannot be used now
    //   PREPARE: the data that the device reads for this split must be complete after this
    //   ARRIVED: the results of READ are there
    enum ggml_backend_sched_record_stage {
        GGML_BACKEND_SCHED_RECORD_CHECK,
        GGML_BACKEND_SCHED_RECORD_READ,
        GGML_BACKEND_SCHED_RECORD_QUEUE,
        GGML_BACKEND_SCHED_RECORD_START,
        GGML_BACKEND_SCHED_RECORD_PREPARE,
        GGML_BACKEND_SCHED_RECORD_ARRIVED,
    };
    typedef bool (*ggml_backend_sched_record_callback)(ggml_backend_t backend, const struct ggml_tensor * src, struct ggml_tensor * dst, struct ggml_cgraph * graph, enum ggml_backend_sched_record_stage stage, void * user_data);
    GGML_API void ggml_backend_sched_set_record_callback(ggml_backend_sched_t sched, ggml_backend_sched_record_callback callback);

    // for an op of a CPU split, on the thread that runs the scheduler: PREPARE for the splits after it now, while the other threads compute the op
    GGML_API void ggml_backend_sched_prepare_next(void);

    // called before the launch of a split for each host weight that the copy callback will get for the next split, with the arguments of the copy callback
    typedef void (*ggml_backend_sched_want_callback)(ggml_backend_t backend, const struct ggml_tensor * src, const struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);
    GGML_API void ggml_backend_sched_set_want_callback(ggml_backend_sched_t sched, ggml_backend_sched_want_callback callback);

#ifdef  __cplusplus
}
#endif

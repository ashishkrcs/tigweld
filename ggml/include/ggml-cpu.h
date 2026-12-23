#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // the compute plan that needs to be prepared for ggml_graph_compute()
    // since https://github.com/ggml-org/ggml/issues/287
    struct ggml_cplan {
        size_t    work_size; // size of work buffer, calculated by `ggml_graph_plan()`
        uint8_t * work_data; // work buffer, to be allocated by caller before calling to `ggml_graph_compute()`

        int n_threads;
        struct ggml_threadpool * threadpool;

        // abort ggml_graph_compute when true
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // use only reference implementations
        bool use_ref;
    };

    // numa strategies
    enum ggml_numa_strategy {
        GGML_NUMA_STRATEGY_DISABLED   = 0,
        GGML_NUMA_STRATEGY_DISTRIBUTE = 1,
        GGML_NUMA_STRATEGY_ISOLATE    = 2,
        GGML_NUMA_STRATEGY_NUMACTL    = 3,
        GGML_NUMA_STRATEGY_MIRROR     = 4,
        GGML_NUMA_STRATEGY_COUNT
    };

    GGML_BACKEND_API void    ggml_numa_init(enum ggml_numa_strategy numa); // call once for better performance on NUMA systems
    GGML_BACKEND_API bool    ggml_is_numa(void); // true if init detected that system has >1 NUMA node

    GGML_BACKEND_API struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value);
    GGML_BACKEND_API struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value);

    GGML_BACKEND_API struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value);
    GGML_BACKEND_API struct ggml_tensor * ggml_set_f32 (struct ggml_tensor * tensor, float value);

    GGML_BACKEND_API int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i);
    GGML_BACKEND_API void    ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value);

    GGML_BACKEND_API int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3);
    GGML_BACKEND_API void    ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value);

    GGML_BACKEND_API float   ggml_get_f32_1d(const struct ggml_tensor * tensor, int i);
    GGML_BACKEND_API void    ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value);

    GGML_BACKEND_API float   ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3);
    GGML_BACKEND_API void    ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value);

    GGML_BACKEND_API struct ggml_threadpool *      ggml_threadpool_new           (struct ggml_threadpool_params  * params);
    GGML_BACKEND_API void                          ggml_threadpool_free          (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API int                           ggml_threadpool_get_n_threads (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API void                          ggml_threadpool_pause         (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API void                          ggml_threadpool_resume        (struct ggml_threadpool * threadpool);

    // ggml_graph_plan() has to be called before ggml_graph_compute()
    // when plan.work_size > 0, caller must allocate memory for plan.work_data
    GGML_BACKEND_API struct ggml_cplan ggml_graph_plan(
                  const struct ggml_cgraph * cgraph,
                                       int   n_threads, /* = GGML_DEFAULT_N_THREADS */
                    struct ggml_threadpool * threadpool /* = NULL */ );
    GGML_BACKEND_API enum ggml_status  ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan);

    // same as ggml_graph_compute() but the work data is allocated as a part of the context
    // note: the drawback of this API is that you must have ensured that the context has enough memory for the work data
    GGML_BACKEND_API enum ggml_status  ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads);

    //
    // system info
    //

    // x86
    GGML_BACKEND_API int ggml_cpu_has_sse3       (void);
    GGML_BACKEND_API int ggml_cpu_has_ssse3      (void);
    GGML_BACKEND_API int ggml_cpu_has_avx        (void);
    GGML_BACKEND_API int ggml_cpu_has_avx_vnni   (void);
    GGML_BACKEND_API int ggml_cpu_has_avx2       (void);
    GGML_BACKEND_API int ggml_cpu_has_bmi2       (void);
    GGML_BACKEND_API int ggml_cpu_has_f16c       (void);
    GGML_BACKEND_API int ggml_cpu_has_fma        (void);
    GGML_BACKEND_API int ggml_cpu_has_avx512     (void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_vbmi(void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_vnni(void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_bf16(void);
    GGML_BACKEND_API int ggml_cpu_has_amx_int8   (void);
    // ARM
    GGML_BACKEND_API int ggml_cpu_has_neon       (void);
    GGML_BACKEND_API int ggml_cpu_has_arm_fma    (void);
    GGML_BACKEND_API int ggml_cpu_has_fp16_va    (void);
    GGML_BACKEND_API int ggml_cpu_has_dotprod    (void);
    GGML_BACKEND_API int ggml_cpu_has_matmul_int8(void);
    GGML_BACKEND_API int ggml_cpu_has_sve        (void);
    GGML_BACKEND_API int ggml_cpu_get_sve_cnt    (void);  // sve vector length in bytes
    GGML_BACKEND_API int ggml_cpu_has_sme        (void);
    GGML_BACKEND_API int ggml_cpu_has_sme2       (void);
    // other
    GGML_BACKEND_API int ggml_cpu_has_riscv_v    (void);
    GGML_BACKEND_API int ggml_cpu_get_rvv_vlen   (void);  // risc-v vector length in bytes
    GGML_BACKEND_API int ggml_cpu_has_vsx        (void);
    GGML_BACKEND_API int ggml_cpu_has_vxe        (void);
    GGML_BACKEND_API int ggml_cpu_has_wasm_simd  (void);
    GGML_BACKEND_API int ggml_cpu_has_llamafile  (void);

    // Internal types and functions exposed for tests and benchmarks

    typedef void (*ggml_vec_dot_t)  (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT x, size_t bx,
                                       const void * GGML_RESTRICT y, size_t by, int nrc);

    struct ggml_type_traits_cpu {
        ggml_from_float_t        from_float;
        ggml_vec_dot_t           vec_dot;
        enum ggml_type           vec_dot_type;
        int64_t                  nrows; // number of rows to process simultaneously
    };

    GGML_BACKEND_API const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type);

    GGML_BACKEND_API void ggml_cpu_init(void);

    // the weighted sum of the experts of a MoE layer that the CPU computes, as a ggml_custom_4d op with GGML_N_TASKS_MAX and a state of its own
    // dst: F32 [n_embd, n_tokens]
    // src: input F32 [n_embd, n_tokens], selected experts I32 [n_used, n_tokens], map I32 [1, n_expert] with -1 for the experts to skip,
    //      weights F32 [1, n_used, n_tokens], gate, up and down projections of all experts (SwiGLU)
    // n_tokens and n_used*n_tokens are at most max_tokens and max_pairs of the state
    struct ggml_cpu_moe_state;
    typedef void (*ggml_cpu_moe_side_t)(void * data);
    GGML_BACKEND_API struct ggml_cpu_moe_state * ggml_cpu_moe_state_new (int64_t n_embd, int64_t n_ff, int64_t max_tokens, int64_t max_pairs);
    GGML_BACKEND_API void                        ggml_cpu_moe_state_free(struct ggml_cpu_moe_state * state);
    // the first thread calls side in each op before it takes part, while the other threads compute
    GGML_BACKEND_API void                        ggml_cpu_moe_state_set_side(struct ggml_cpu_moe_state * state, ggml_cpu_moe_side_t side, void * data);
    // threads that read the experts of the next op into the L3 caches of the cores that will compute them, n_per_domain for each L3 cache
    // one of them calls choose, which returns the number of experts; they read once an op has ended (or start_read), until stop_read
    typedef int  (*ggml_cpu_moe_choose_t)(void * data, int32_t * experts, int n_max);
    struct ggml_cpu_moe_read_job {
        struct ggml_tensor experts[3]; // gate, up and down projections of all experts
        ggml_cpu_moe_choose_t choose;
        void * data;
    };
    GGML_BACKEND_API bool    ggml_cpu_moe_state_init_read (struct ggml_cpu_moe_state * state, int n_per_domain);
    GGML_BACKEND_API bool    ggml_cpu_moe_state_read      (struct ggml_cpu_moe_state * state, const struct ggml_cpu_moe_read_job * job);
    GGML_BACKEND_API bool    ggml_cpu_moe_state_can_read  (const struct ggml_cpu_moe_state * state); // no thread uses the last job
    GGML_BACKEND_API void    ggml_cpu_moe_state_start_read(struct ggml_cpu_moe_state * state);
    GGML_BACKEND_API void    ggml_cpu_moe_state_stop_read (struct ggml_cpu_moe_state * state);
    GGML_BACKEND_API int64_t ggml_cpu_moe_state_bytes_read(const struct ggml_cpu_moe_state * state);
    // the experts of the next op, after stop_read and before the job for the layer after it: the threads read those that they do not have yet
    GGML_BACKEND_API void    ggml_cpu_moe_state_want(struct ggml_cpu_moe_state * state, const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * down, const int32_t * experts, int n);
    // work comes soon: the threads that sleep wake up
    GGML_BACKEND_API void    ggml_cpu_moe_state_wake(struct ggml_cpu_moe_state * state);
    // or start the next op, its inputs are in host memory: the readers and helpers work on it until the threads of the graph come. false if it cannot start early
    GGML_BACKEND_API bool    ggml_cpu_moe_state_start(struct ggml_cpu_moe_state * state, struct ggml_tensor * op);
    // the number of tasks of the op: 1 if the threads of the state do the work
    GGML_BACKEND_API int     ggml_cpu_moe_state_n_tasks(const struct ggml_cpu_moe_state * state, const struct ggml_tensor * gate, const struct ggml_tensor * up, int64_t n_used, int64_t n_tokens);
    // another TIGWELD_HOST_FAST, not above the one of the start; between two graphs, the next graph must be a new one. for tests
    GGML_BACKEND_API void    ggml_cpu_moe_state_set_mode(struct ggml_cpu_moe_state * state, int mode);
    // a memory of the errors of predicted router logits, for better predictions. for one thread at a time
    struct ggml_cpu_moe_next;
    GGML_BACKEND_API struct ggml_cpu_moe_next * ggml_cpu_moe_next_new (int n_layer, int n_expert, int n_used, int n_tokens);
    GGML_BACKEND_API void                       ggml_cpu_moe_next_free(struct ggml_cpu_moe_next * next);
    // logits + offset: [n_rows][n_expert] the prediction for a layer. finds the n_best most likely experts with skip[e] == 0, best first, returns their number
    GGML_BACKEND_API int                        ggml_cpu_moe_next_predict(struct ggml_cpu_moe_next * next, int il, const float * logits, const float * offset, int n_rows, const uint8_t * skip, int32_t * best, int n_best);
    // logits: [n_rows][n_expert] of the router of the layer, for the tokens of the last prediction
    GGML_BACKEND_API void                       ggml_cpu_moe_next_learn  (struct ggml_cpu_moe_next * next, int il, const float * logits, int n_rows);
    // with readers the op pins its threads; the thread that computes graphs calls this after a graph, so that the threads it creates later are free
    GGML_BACKEND_API void    ggml_cpu_moe_unpin_thread(void);
    GGML_BACKEND_API bool ggml_cpu_moe_experts_supported(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * down);
    GGML_BACKEND_API void ggml_cpu_moe_experts(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    //
    // CPU backend
    //

    GGML_BACKEND_API ggml_backend_t ggml_backend_cpu_init(void);

    GGML_BACKEND_API bool ggml_backend_is_cpu                (ggml_backend_t backend);
    GGML_BACKEND_API void ggml_backend_cpu_set_n_threads     (ggml_backend_t backend_cpu, int n_threads);
    GGML_BACKEND_API void ggml_backend_cpu_set_threadpool    (ggml_backend_t backend_cpu, ggml_threadpool_t threadpool);
    GGML_BACKEND_API void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data);

    GGML_BACKEND_API void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref);

    GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cpu_reg(void);

    GGML_BACKEND_API void ggml_cpu_fp32_to_fp32(const float *,       float *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_i32 (const float *,     int32_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_fp16(const float *, ggml_fp16_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp16_to_fp32(const ggml_fp16_t *, float *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_bf16(const float *, ggml_bf16_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_bf16_to_fp32(const ggml_bf16_t *, float *, int64_t);

#ifdef __cplusplus
}
#endif

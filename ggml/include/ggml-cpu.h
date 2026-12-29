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
    // with readers the op pins its threads; the thread that computes graphs calls this after a graph, so that the threads it creates later are free
    GGML_BACKEND_API void    ggml_cpu_moe_unpin_thread(void);
    GGML_BACKEND_API bool ggml_cpu_moe_experts_supported(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * down);
    GGML_BACKEND_API void ggml_cpu_moe_experts(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    // the experts of a MoE layer without a gate, w*down(relu(c*tanh(up x/c))^2) summed for each token, as a ggml_custom_4d op with GGML_N_TASKS_MAX and a ggml_cpu_moe_relu as its data
    // dst: F32 [n_embd, n_tokens]
    // src: input F32 [n_embd, n_tokens], selected experts I32 [n_used, n_tokens], weights F32 [1, n_used, n_tokens], optional map I32 [1, n_expert] with -1 for the experts to skip
    // the down projections are by columns, in the same number of bytes: most hidden units are zero and their columns are not read
    // the result does not depend on the number of threads, its last bits can depend on the other tokens. The layers that share a work cannot run at the same time
    struct ggml_cpu_moe_relu;
    struct ggml_cpu_moe_relu_work;
    struct ggml_cpu_moe_relu_params {
        enum ggml_type type_up;
        enum ggml_type type_down;
        int64_t n_embd;
        int64_t n_ff;
        int32_t n_expert;
        float   limit; // c, 0 for no limit
        // optional: use gets the experts of an op, ascending, and how many of the n_tokens use each, before the op looks for their data
        // done comes for each when its data is not needed any more, from any thread
        void (*use) (void * data, const int32_t * experts, const int32_t * n_rows, int n, int n_tokens);
        void (*done)(void * data, int32_t expert);
        void * data;
    };
    GGML_BACKEND_API struct ggml_cpu_moe_relu_work * ggml_cpu_moe_relu_work_new     (void);
    GGML_BACKEND_API void                            ggml_cpu_moe_relu_work_free    (struct ggml_cpu_moe_relu_work * work);
    GGML_BACKEND_API void                            ggml_cpu_moe_relu_work_set_side(struct ggml_cpu_moe_relu_work * work, ggml_cpu_moe_side_t side, void * data); // see ggml_cpu_moe_state_set_side
    GGML_BACKEND_API bool ggml_cpu_moe_relu_supported(enum ggml_type type_up, enum ggml_type type_down, int64_t n_embd, int64_t n_ff);
    GGML_BACKEND_API struct ggml_cpu_moe_relu * ggml_cpu_moe_relu_new(const struct ggml_cpu_moe_relu_params * params, struct ggml_cpu_moe_relu_work * work); // NULL if not supported
    GGML_BACKEND_API void ggml_cpu_moe_relu_free(struct ggml_cpu_moe_relu * layer);
    // the data of an expert, up by rows and down by columns, or NULL. An op waits for the experts that have none
    GGML_BACKEND_API void ggml_cpu_moe_relu_set(struct ggml_cpu_moe_relu * layer, int32_t expert, const void * up, const void * down);
    GGML_BACKEND_API bool ggml_cpu_moe_relu_has(const struct ggml_cpu_moe_relu * layer, int32_t expert);
    // a down projection with n_rows rows of n weights, by rows as in the model file <-> by columns
    // rows: only those from first to last - 1, multiples of 32. columns: the whole matrix
    GGML_BACKEND_API void ggml_cpu_moe_relu_to_columns(enum ggml_type type, const void * rows, void * columns, int64_t n_rows, int64_t n, int64_t first, int64_t last);
    GGML_BACKEND_API void ggml_cpu_moe_relu_to_rows   (enum ggml_type type, const void * columns, void * rows, int64_t n_rows, int64_t n, int64_t first, int64_t last);
    GGML_BACKEND_API void ggml_cpu_moe_relu_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    // some neurons of a SwiGLU FFN (without bias), packed for the CPU and computed as a ggml_custom_4d op with GGML_N_TASKS_MAX and the ggml_cpu_ffn as its data
    // dst: F32 [n_embd, n_tokens], or BF16 with up to 8 tokens, src: input F32 or Q8_K [n_embd, n_tokens]
    // the data of the matrices must be in host memory, it is copied. first and n are multiples of 256. The FFNs that share a work cannot run at the same time
    struct ggml_cpu_ffn;
    struct ggml_cpu_ffn_work;
    GGML_BACKEND_API bool   ggml_cpu_ffn_supported(enum ggml_type type);
    GGML_BACKEND_API double ggml_cpu_ffn_bytes    (enum ggml_type type, int64_t n); // the packed size of n values
    GGML_BACKEND_API struct ggml_cpu_ffn_work * ggml_cpu_ffn_work_new (void);
    GGML_BACKEND_API void                       ggml_cpu_ffn_work_free(struct ggml_cpu_ffn_work * work);
    GGML_BACKEND_API size_t                     ggml_cpu_ffn_ahead    (const struct ggml_cpu_ffn_work * work); // TIGWELD_FFN_AHEAD: bytes that can be in the caches when an op starts
    GGML_BACKEND_API struct ggml_cpu_ffn * ggml_cpu_ffn_new(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * down,
        int64_t first, int64_t n, struct ggml_cpu_ffn_work * work);
    GGML_BACKEND_API void   ggml_cpu_ffn_free   (struct ggml_cpu_ffn * ffn);
    GGML_BACKEND_API size_t ggml_cpu_ffn_size   (const struct ggml_cpu_ffn * ffn);
    GGML_BACKEND_API void   ggml_cpu_ffn_skip   (struct ggml_cpu_ffn * ffn, int64_t n); // compute without the first n of its neurons
    GGML_BACKEND_API void   ggml_cpu_ffn_set_next(struct ggml_cpu_ffn * ffn, const struct ggml_cpu_ffn * next); // TIGWELD_FFN_AHEAD: read weights of next into the L3 caches after ffn
    GGML_BACKEND_API void   ggml_cpu_ffn_set_work(struct ggml_cpu_ffn * ffn, struct ggml_cpu_ffn_work * work);
    GGML_BACKEND_API void   ggml_cpu_ffn_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata);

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

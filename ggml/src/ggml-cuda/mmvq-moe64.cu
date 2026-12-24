#include "mmvq-moe64.cuh"
#include "common-launch.cuh"

template <ggml_type type, int ncols, bool fused, int nr>
static void moe64_launch(const mmvq_moe_args & args, const ggml_cuda_kernel_launch_params & launch_params) {
    switch (args.n_tokens) {
        case 1:  ggml_cuda_kernel_launch(mul_mat_vec_q_moe64<type, ncols, fused, 1, nr, float>, launch_params, args); break;
        case 2:  ggml_cuda_kernel_launch(mul_mat_vec_q_moe64<type, ncols, fused, 2, nr, float>, launch_params, args); break;
        case 3:
        case 4:  ggml_cuda_kernel_launch(mul_mat_vec_q_moe64<type, ncols, fused, 4, nr, float>, launch_params, args); break;
        default: ggml_cuda_kernel_launch(mul_mat_vec_q_moe64<type, ncols, fused, 4, nr, float, 2>, launch_params, args); break;
    }
}

void ggml_cuda_mul_mat_vec_q_moe64(const ggml_type type, const bool fused, const mmvq_moe_args & args, const int nsm, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(nsm), dim3(MMVQ_MOE_THREADS), 0, stream);
    if (type == GGML_TYPE_Q2_K) {
        if (fused) {
            moe64_launch<GGML_TYPE_Q2_K, 2048, true, 1>(args, launch_params);
        } else {
            moe64_launch<GGML_TYPE_Q2_K, 512, false, 2>(args, launch_params);
        }
    } else {
        GGML_ASSERT(type == GGML_TYPE_Q3_K);
        if (fused) {
            moe64_launch<GGML_TYPE_Q3_K, 2048, true, 1>(args, launch_params);
        } else {
            moe64_launch<GGML_TYPE_Q3_K, 512, false, 2>(args, launch_params);
        }
    }
}

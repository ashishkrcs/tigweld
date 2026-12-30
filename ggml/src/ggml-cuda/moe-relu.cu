#include "moe-relu.cuh"
#include "moe-relu-op.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"

#include <type_traits>

template <typename F>
static bool moe_relu_switch(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_IQ1_M:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ2_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        default:                return false;
    }
}

bool ggml_cuda_moe_relu_supported(
        const ggml_type type_up, const ggml_type type_down, const int64_t n_embd, const int64_t n_ff, const int64_t n_slots, const int64_t n_tokens) {
    const auto none = [](auto) {};
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return dev.cc == GGML_CUDA_CC_TURING && dev.nsm*MOE_RELU_ROWS >= MOE_RELU_EMBD && n_embd == MOE_RELU_EMBD && n_ff == MOE_RELU_FF &&
        n_tokens <= MOE_RELU_TOKENS && n_slots*n_tokens <= MOE_RELU_PAIRS && moe_relu_switch(type_up, none) && moe_relu_switch(type_down, none);
}

size_t ggml_cuda_moe_relu_scratch(const int64_t n_slots, const int64_t n_tokens) {
    return moe_relu_size_h(n_slots*n_tokens);
}

void ggml_cuda_moe_relu_launch(const ggml_cuda_moe_relu_params & p, void * scratch, cudaStream_t stream) {
    moe_relu_args a;
    a.up          = (const char *) p.up;
    a.down        = (const char *) p.down;
    a.x           = p.x;
    a.ids         = p.ids;
    a.w           = p.w;
    a.h           = (char *) scratch;
    a.dst         = p.dst;
    a.stride_up   = p.stride_up;
    a.stride_down = p.stride_down;
    a.stride_x    = p.stride_x;
    a.stride_ids  = p.stride_ids;
    a.stride_w    = p.stride_w;
    a.stride_dst  = p.stride_dst;
    a.n_slots     = p.n_slots;
    a.n_tokens    = p.n_tokens;
    a.clamp       = p.clamp;
    a.order_up    = moe_relu_order(p.type_up);
    a.order_down  = moe_relu_order(p.type_down);

    // the decoded weights of a block stay in registers if there are several tokens
    static constexpr int nwarps_one  = 12; // static: MSVC needs it for the lambdas below
    static constexpr int nwarps_many = 8;
    const int nblocks = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const ggml_cuda_kernel_launch_params one (dim3(nblocks, 1, 1), dim3(WARP_SIZE, nwarps_one,  1), 0, stream);
    const ggml_cuda_kernel_launch_params many(dim3(nblocks, 1, 1), dim3(WARP_SIZE, nwarps_many, 1), 0, stream);

    moe_relu_switch(p.type_up, [&](auto t) {
        if (p.n_tokens == 1) {
            ggml_cuda_kernel_launch(moe_relu_up<decltype(t)::value, true, nwarps_one>, one, a);
        } else {
            ggml_cuda_kernel_launch(moe_relu_up<decltype(t)::value, false, nwarps_many>, many, a);
        }
    });
    moe_relu_switch(p.type_down, [&](auto t) {
        if (p.n_tokens == 1) {
            ggml_cuda_kernel_launch(moe_relu_down<decltype(t)::value, true, nwarps_one>, one, a);
        } else {
            ggml_cuda_kernel_launch(moe_relu_down<decltype(t)::value, false, nwarps_many>, many, a);
        }
    });
}

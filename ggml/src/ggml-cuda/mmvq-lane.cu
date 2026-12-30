#include "mmvq-wide.cuh"
#include "mmvq-lane.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"

#include <algorithm>
#include <cstdlib>
#include <type_traits>

static bool lane_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static int lane_values(const int64_t ncols) {
    return ncols == 1 ? 256 : 128;
}

// chunks of a row for each warp: they leave a power of 2 of lanes that have a part of the row, enough for a sum of each column. 0: no such number
static int lane_chunks(const int64_t ncols_x, const int64_t ncols) {
    const int nparts = ncols_x/lane_values(ncols);
    for (const int n : {4, 3, 2, 1}) {
        const int nlanes = nparts/n;
        if (nparts % n == 0 && (nlanes & (nlanes - 1)) == 0 && nlanes <= WARP_SIZE && nlanes >= lane_pow2(ncols)) {
            return n;
        }
    }
    return 0;
}

// which kernel is faster on a RTX 2070: the general one reaches the memory bandwidth with one column of IQ4_XS,
// and the wide one is better for more columns and for short matrices with 3 bits
static bool lane_is_best(const ggml_type type, const int64_t ncols_x, const int64_t nrows, const int64_t ncols) {
    if (type == GGML_TYPE_IQ4_XS) {
        return ncols > 1;
    }
    if (ncols_x < 3072 || nrows >= 8192) {
        return ncols < 3 || ncols_x < 3072;
    }
    return ncols == 1 && (ncols_x != 3072 || (type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ3_XXS));
}

static bool lane_possible(
        const ggml_type type, const void * x, const int64_t ncols_x, const int64_t nrows, const int64_t ncols) {
    static const bool enabled = [] {
        const char * env = getenv("TIGWELD_MMVQ_WIDE");
        return env != nullptr && atoi(env) >= 2;
    }();
    if (!enabled || !lane_type_supported(type) || !ggml_cuda_few_kernels(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    return ncols <= 3 && ncols_x >= 1536 && ncols_x <= LANE_COLS && ncols_x % 512 == 0 && nrows >= 1024 && (uintptr_t) x % 16 == 0 &&
        lane_chunks(ncols_x, ncols) != 0;
}

bool ggml_cuda_mul_mat_vec_q_lane_supported(
        const ggml_type type, const void * x, const int64_t ncols_x, const int64_t nrows, const int64_t ncols) {
    return lane_possible(type, x, ncols_x, nrows, ncols) && lane_is_best(type, ncols_x, nrows, ncols);
}

bool ggml_cuda_mul_mat_vec_q_lane_try(
        const ggml_type type, const void * x, const void * y, float * dst, const int64_t ncols_x, const int64_t nrows, const int64_t ncols,
        const size_t row_size, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream, const int32_t * list) {
    // only the output matrix has a list of rows
    if (list != nullptr ? type != GGML_TYPE_IQ4_XS || ncols != 1 || !lane_possible(type, x, ncols_x, nrows, ncols) :
            !ggml_cuda_mul_mat_vec_q_lane_supported(type, x, ncols_x, nrows, ncols)) {
        return false;
    }
    const int nchunks = lane_chunks(ncols_x, ncols);
    const int nwarps  = ncols == 1 && nchunks == 4 ? 8 : 12;
    const int nlanes  = ncols_x/lane_values(ncols)/nchunks;
    const int nblocks = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nblocks, 1, 1), dim3(WARP_SIZE, nwarps, 1), 0, stream);

    const auto launch = [&](auto t, auto nc) {
        constexpr int n = decltype(nc)::value;
        const auto run = [&](auto listed, auto nw) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_lane<decltype(t)::value, n, n == 1 ? 256 : 128, decltype(nw)::value, 1, decltype(listed)::value>, params,
                (const char *) x, (const block_q8_1 *) y, dst, list, (int) nrows, nchunks, nlanes, (uint32_t) row_size, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
        };
        if constexpr (decltype(t)::value == GGML_TYPE_IQ4_XS && n == 1) {
            if (list != nullptr) {
                nwarps == 8 ? run(std::true_type{}, std::integral_constant<int, 8>{}) : run(std::true_type{}, std::integral_constant<int, 12>{});
                return true;
            }
        }
        if constexpr (n == 1) {
            if (nwarps == 8) {
                run(std::false_type{}, std::integral_constant<int, 8>{});
                return true;
            }
        }
        run(std::false_type{}, std::integral_constant<int, 12>{});
        return true;
    };
    const auto launch_nc = [&](auto t) {
        switch (ncols) {
            case 1:  return launch(t, std::integral_constant<int, 1>{});
            case 2:  return launch(t, std::integral_constant<int, 2>{});
            case 3:  return launch(t, std::integral_constant<int, 3>{});
            default: return false;
        }
    };
    switch (type) {
        case GGML_TYPE_IQ1_M:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
        case GGML_TYPE_IQ2_XXS: return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ3_XXS: return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ3_S:   return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        case GGML_TYPE_IQ4_XS:  return launch_nc(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
        default:                return false;
    }
}

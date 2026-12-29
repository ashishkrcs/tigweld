#include "mmvq-wide.cuh"
#include "mmvq-flow.cuh"
#include "mmvq-tiles.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "fusion.cuh"
#include "weight-ring.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>

static bool flow_type_supported(const ggml_type type) {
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

// 1: groups of matmuls and the single ones that are faster here than with the other kernels, 2: all
static int flow_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_MMVQ_FLOW");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

static bool flow_supported(const ggml_type type, const void * x, const int64_t ncols_x, const int64_t nrows, const int64_t ncols) {
    if (flow_mode() == 0 || !flow_type_supported(type) || ncols_x != FLOW_COLS || ncols > 3) {
        return false;
    }
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return device.cc == GGML_CUDA_CC_TURING && device.nsm <= FLOW_BLOCKS && nrows >= 1024 && nrows % FLOW_ROWS == 0 && nrows/FLOW_ROWS <= UINT16_MAX &&
        (uintptr_t) x % FLOW_ALIGN == 0;
}

// one matrix alone, measured with 4096 rows
static bool flow_is_best(const ggml_type type, const int64_t ncols) {
    switch (type) {
        case GGML_TYPE_IQ3_S:
            return ncols == 1;
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
            return ncols == 2;
        default:
            return false;
    }
}

struct flow_launch {
    // the blocks have about the same time with it, in bytes of a matrix
    static constexpr double START = 40000; // of a part

    flow_work work = {};
    int       n    = 0;
    int       npass[FLOW_MATRICES];
    size_t    size [FLOW_MATRICES]; // of a pass

    void add(const ggml_type type, const void * x, float * dst, const int64_t nrows, const int64_t stride_col_dst) {
        GGML_ASSERT(n < FLOW_MATRICES);
        work.matrix[n] = { (const char *) x, dst, (uint32_t) stride_col_dst, type };
        npass[n] = nrows/FLOW_ROWS;
        size [n] = FLOW_ROWS*ggml_row_size(type, FLOW_COLS);
        ++n;
    }

    // false if a block of the grid would need more than limit
    bool split(const int nblocks, const double limit) {
        int m = 0, pass = 0, np = 0;
        for (int ib = 0; ib < nblocks; ++ib) {
            work.first[ib] = np;
            for (double left = limit; m < n; ) {
                const int k = std::min(npass[m] - pass, (int) ((left - START)/size[m]));
                if (k <= 0) {
                    break;
                }
                work.part[np++] = { (uint16_t) m, (uint16_t) pass, (uint16_t) k };
                left -= START + k*size[m];
                pass += k;
                if (pass < npass[m]) {
                    break;
                }
                pass = 0;
                ++m;
            }
        }
        work.first[nblocks] = np;
        return m == n;
    }

    void run(const void * y, const int64_t stride_col_y, const int64_t ncols, cudaStream_t stream) {
        const int nblocks = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        work.y            = (const block_q8_1 *) y;
        work.stride_col_y = stride_col_y;

        double limit = (nblocks + n - 1)*START;
        for (int m = 0; m < n; ++m) {
            limit += (double) npass[m]*size[m];
        }
        limit /= nblocks;
        while (!split(nblocks, limit)) {
            limit *= 1.003;
        }

        const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nblocks, 1, 1), dim3(WARP_SIZE, FLOW_THREADS/WARP_SIZE, 1), 0, stream);
        switch (ncols) {
            case 1:  ggml_cuda_kernel_launch(mul_mat_vec_q_flow<1>, params, work); break;
            case 2:  ggml_cuda_kernel_launch(mul_mat_vec_q_flow<2>, params, work); break;
            case 3:  ggml_cuda_kernel_launch(mul_mat_vec_q_flow<3>, params, work); break;
            default: GGML_ABORT("fatal error");
        }
    }
};

bool ggml_cuda_mul_mat_vec_q_flow_try(
        const ggml_type type, const void * x, const void * y, float * dst, const int64_t ncols_x, const int64_t nrows, const int64_t ncols,
        const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    if (!flow_supported(type, x, ncols_x, nrows, ncols) || (flow_mode() < 2 && !flow_is_best(type, ncols))) {
        return false;
    }
    flow_launch launch;
    launch.add(type, x, dst, nrows, stride_col_dst);
    launch.run(y, stride_col_y, ncols, stream);
    return true;
}

static bool flow_node_supported(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->data == GGML_BACKEND_NO_MEMORY) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    return flow_supported(src0->type, src0->data, src0->ne[0], src0->ne[1], src1->ne[1]) && ggml_get_src_scale(node, 0) == nullptr &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_contiguous(src0) && !ggml_cuda_is_tiled(src0) && node->type == GGML_TYPE_F32 && node->nb[0] == sizeof(float) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && src1->nb[0] == ggml_type_size(src1->type) &&
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !ggml_cuda_weight_ring_has(node);
}

int ggml_cuda_try_fuse_mul_mat_flow(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * group[FLOW_MATRICES] = { cgraph->nodes[i] };
    if (!flow_node_supported(group[0])) {
        return 0;
    }
    const ggml_tensor * src1 = group[0]->src[1];
    int n    = 1;
    int last = i;
    for (int j = i + 1; j < cgraph->n_nodes && n < FLOW_MATRICES; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!flow_node_supported(t) || t->src[1] != src1 || std::any_of(group, group + n, [&](const ggml_tensor * o) { return ggml_cuda_tensors_overlap(o, t); })) {
            break;
        }
        group[n++] = t;
        last = j;
    }
    if (n == 1) {
        return 0;
    }

    ggml_cuda_pool_alloc<char> rows(ctx.pool());
    const void * y = ggml_cuda_convert_q8_1(ctx, src1, rows);
    flow_launch launch;
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * src0 = group[m]->src[0];
        ctx.weight_wait(src0);
        launch.add(src0->type, src0->data, (float *) group[m]->data, src0->ne[1], group[m]->nb[1]/sizeof(float));
    }
    launch.run(y, GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING)/QK8_1, src1->ne[1], ctx.stream());
    return last - i;
}

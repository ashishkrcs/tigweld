#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "logits-top.cuh"

// each warp has a part of the row
static constexpr int TOP_PARTS   = 256;
static constexpr int TOP_THREADS = 256;
static constexpr int TOP_BLOCKS  = TOP_PARTS*WARP_SIZE/TOP_THREADS;

static __global__ void logits_top_max(const float * x, float * part_max, const int n) {
    const int row  = blockIdx.y;
    const int part = blockIdx.x*(TOP_THREADS/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int size = (n + TOP_PARTS - 1)/TOP_PARTS;
    const int end  = min((part + 1)*size, n);
    x += (int64_t) row*n;

    float v = -INFINITY;
    for (int i = part*size + threadIdx.x%WARP_SIZE; i < end; i += WARP_SIZE) {
        v = fmaxf(v, x[i]);
    }
    v = warp_reduce_max(v);
    if (threadIdx.x%WARP_SIZE == 0) {
        part_max[row*TOP_PARTS + part] = v;
    }
}

// the k-th largest of the part maxima: k values of the row are not below it
// k = 0: the largest one minus cut
static __global__ void logits_top_threshold(const float * part_max, float * threshold, int * count, const int k, const float cut) {
    __shared__ float s[TOP_PARTS];
    const int row = blockIdx.x;
    const int i   = threadIdx.x;

    const float v = part_max[row*TOP_PARTS + i];
    s[i] = v;
    __syncthreads();

    int rank = 0;
    for (int j = 0; j < TOP_PARTS; ++j) {
        rank += s[j] > v || (s[j] == v && j < i);
    }
    if (rank == max(k - 1, 0)) {
        threshold[row] = k == 0 ? v - cut : v;
        count[row]     = 0;
    }
}

static __global__ void logits_top_select(const float * x, const float * threshold, int * count, int2 * out, const int n, const int cap) {
    const int row  = blockIdx.y;
    const int part = blockIdx.x*(TOP_THREADS/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int size = (n + TOP_PARTS - 1)/TOP_PARTS;
    const int end  = min((part + 1)*size, n);
    x += (int64_t) row*n;

    const float low = threshold[row];
    for (int i = part*size + threadIdx.x%WARP_SIZE; i < end; i += WARP_SIZE) {
        const float v = x[i];
        if (!(v < low)) { // also NaN, the caller looks for it
            const int j = atomicAdd(count + row, 1);
            if (j < cap) {
                out[(int64_t) row*cap + j] = make_int2(i, __float_as_int(v));
            }
        }
    }
}

bool ggml_backend_cuda_logits_top(ggml_backend_t backend, const ggml_tensor * t, int k, float cut, int cap, void * out) {
    if (!ggml_backend_is_cuda(backend) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_is_matrix(t) || k < (cut > 0.0f ? 0 : 1) || k > TOP_PARTS || t->ne[0] < TOP_PARTS*WARP_SIZE) {
        return false;
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, out) != cudaSuccess || attr.type != cudaMemoryTypeHost || attr.devicePointer != out) {
        return false;
    }

    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);

    const int n     = t->ne[0];
    const int nrows = t->ne[1];

    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), nrows*(TOP_PARTS + 2));
    float * part_max  = tmp.get();
    float * threshold = part_max + nrows*TOP_PARTS;
    int   * count     = (int *) (threshold + nrows);

    cudaStream_t stream = ctx.stream();
    logits_top_max      <<<dim3(TOP_BLOCKS, nrows), TOP_THREADS, 0, stream>>>((const float *) t->data, part_max, n);
    logits_top_threshold<<<nrows,                   TOP_PARTS,   0, stream>>>(part_max, threshold, count, k, cut);
    logits_top_select   <<<dim3(TOP_BLOCKS, nrows), TOP_THREADS, 0, stream>>>((const float *) t->data, threshold, count, (int2 *) out, n, cap);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

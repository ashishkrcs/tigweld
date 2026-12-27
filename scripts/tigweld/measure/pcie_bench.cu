// PCIe and GPU microbenchmarks: copy bandwidth and compute throughput
// Part 1: host<->device bandwidth (pageable vs pinned, sync vs async, ping-pong overlap).
// Part 2: device-to-device copy bandwidth.
// Part 3: compute throughput: FP32 SGEMM, FP16 HGEMM (tensor cores), INT8 IGEMM via cuBLAS.
// Usage: pcie_bench [part]   (part: 1, 2 or 3, without it all of them)
// Build: nvcc -O3 pcie_bench.cu -o pcie_bench -lcublas
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define CKC(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while (0)

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static int dev_attr(int attr) {
    int v = 0;
    CK(cudaDeviceGetAttribute(&v, (cudaDeviceAttr)attr, 0));
    return v;
}

static void dev_info() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int clock = dev_attr(cudaDevAttrClockRate);
    int memclock = dev_attr(cudaDevAttrMemoryClockRate);
    printf("GPU: %s  SMs=%d  clock=%d kHz  memClock=%d kHz  busWidth=%d bit\n",
           p.name, p.multiProcessorCount, clock, memclock, p.memoryBusWidth);
    double bw = 2.0 * memclock * 1e3 * (p.memoryBusWidth / 8.0) / 1e9;
    printf("theoretical DRAM BW: %.1f GB/s\n", bw);
    CK(cudaFree(0));
}

// ---------------- Part 1: PCIe ----------------
static void bench_pcie() {
    const size_t sizes[] = {4ull << 20, 64ull << 20, 256ull << 20};
    printf("\n== PCIe host<->device ==\n");
    for (size_t sz : sizes) {
        void *h_page = malloc(sz);
        memset(h_page, 1, sz);
        void *d;
        CK(cudaMalloc(&d, sz));
        CK(cudaDeviceSynchronize());

        double t0 = now_s();
        CK(cudaMemcpy(d, h_page, sz, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        double t_h2d_page = now_s() - t0;

        t0 = now_s();
        CK(cudaMemcpy(h_page, d, sz, cudaMemcpyDeviceToHost));
        CK(cudaDeviceSynchronize());
        double t_d2h_page = now_s() - t0;

        void *h_pin;
        CK(cudaMallocHost(&h_pin, sz));
        memset(h_pin, 1, sz);

        t0 = now_s();
        CK(cudaMemcpy(d, h_pin, sz, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        double t_h2d_pin = now_s() - t0;

        t0 = now_s();
        CK(cudaMemcpy(h_pin, d, sz, cudaMemcpyDeviceToHost));
        CK(cudaDeviceSynchronize());
        double t_d2h_pin = now_s() - t0;

        // pinned, async, both directions concurrently (full duplex check)
        cudaStream_t s1, s2;
        CK(cudaStreamCreate(&s1));
        CK(cudaStreamCreate(&s2));
        void *d2;
        CK(cudaMalloc(&d2, sz));
        int iters = 8;
        CK(cudaDeviceSynchronize());
        t0 = now_s();
        for (int i = 0; i < iters; i++) {
            CK(cudaMemcpyAsync(d, h_pin, sz, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(h_pin, d2, sz, cudaMemcpyDeviceToHost, s2));
        }
        CK(cudaStreamSynchronize(s1));
        CK(cudaStreamSynchronize(s2));
        double t_pingpong = (now_s() - t0) / iters;
        double pp = sz / t_pingpong / 1e9;

        printf("%6zu MiB  H2D page %6.2f | H2D pin %6.2f | D2H page %6.2f | D2H pin %6.2f | "
               "full-duplex pin %6.2f GB/s/dir\n",
               sz >> 20,
               sz / t_h2d_page / 1e9, sz / t_h2d_pin / 1e9,
               sz / t_d2h_page / 1e9, sz / t_d2h_pin / 1e9, pp);

        CK(cudaFree(d)); CK(cudaFree(d2)); CK(cudaFreeHost(h_pin)); free(h_page);
        CK(cudaStreamDestroy(s1)); CK(cudaStreamDestroy(s2));
    }
}

// ---------------- Part 2: D2D copy ----------------
static void bench_d2d() {
    printf("\n== device-to-device copy ==\n");
    size_t sz = 256ull << 20;
    void *a, *b;
    CK(cudaMalloc(&a, sz));
    CK(cudaMalloc(&b, sz));
    CK(cudaMemset(a, 1, sz));
    int iters = 20;
    CK(cudaDeviceSynchronize());
    double t0 = now_s();
    for (int i = 0; i < iters; i++) CK(cudaMemcpyAsync(b, a, sz, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    double dt = (now_s() - t0) / iters;
    printf("D2D copy: %.1f GB/s (DRAM traffic %.1f GB/s)\n", sz / dt / 1e9, 2.0 * sz / dt / 1e9);
    CK(cudaFree(a)); CK(cudaFree(b));
}

// ---------------- Part 3: compute ----------------
static void bench_compute() {
    printf("\n== compute throughput (cuBLAS GEMM, M=N=K=4096) ==\n");
    const int M = 4096, N = 4096, K = 4096;
    cublasHandle_t h;
    CKC(cublasCreate(&h));

    auto run = [&](cudaDataType inT, cublasComputeType_t cmpT, const char *name, int iters) {
        void *A, *B, *C;
        size_t es = (inT == CUDA_R_8I) ? 1 : ((inT == CUDA_R_16F) ? 2 : 4);
        // CUBLAS_COMPUTE_16F requires a half-precision output matrix
        cudaDataType outT = (inT != CUDA_R_8I && cmpT == CUBLAS_COMPUTE_16F) ? CUDA_R_16F : CUDA_R_32F;
        size_t ces = (outT == CUDA_R_16F) ? 2 : ((outT == CUDA_R_32I) ? 4 : 4);
        CK(cudaMalloc(&A, (size_t)M * K * es));
        CK(cudaMalloc(&B, (size_t)K * N * es));
        CK(cudaMalloc(&C, (size_t)M * N * ces));
        CK(cudaMemset(A, 1, (size_t)M * K * es));
        CK(cudaMemset(B, 1, (size_t)K * N * es));

        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        auto call = [&]() {
            if (inT == CUDA_R_8I) {
                int32_t ialpha = 1, ibeta = 0;
                st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &ialpha,
                                 A, CUDA_R_8I, M, B, CUDA_R_8I, K, &ibeta,
                                 C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            } else {
                st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                                 A, inT, M, B, inT, K, &beta,
                                 C, outT, N, cmpT, CUBLAS_GEMM_DEFAULT);
            }
            return st == CUBLAS_STATUS_SUCCESS;
        };
        if (!call()) {
            CK(cudaDeviceSynchronize());
            printf("%-18s SKIPPED (cuBLAS status %d)\n", name, (int) st);
            CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
            return;
        }
        CK(cudaDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < iters; i++) call();
        CK(cudaDeviceSynchronize());
        double dt = (now_s() - t0) / iters;
        double flops = 2.0 * M * N * K;
        printf("%-18s %8.2f ms  %7.1f GFLOP/s (%.2f TFLOP/s)\n", name, dt * 1e3,
               flops / dt / 1e9, flops / dt / 1e12);
        CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
    };

    run(CUDA_R_32F, CUBLAS_COMPUTE_32F, "FP32", 20);
    run(CUDA_R_16F, CUBLAS_COMPUTE_32F, "FP16 (fp32 acc)", 20);
    run(CUDA_R_16F, CUBLAS_COMPUTE_16F, "FP16 (fp16 acc)", 20);
    run(CUDA_R_8I, CUBLAS_COMPUTE_32I, "INT8 (int32 acc)", 20);
    cublasDestroy(h);
}

int main(int argc, char **argv) {
    dev_info();
    int part = argc > 1 ? atoi(argv[1]) : 0;
    if (part == 0 || part == 1) bench_pcie();
    if (part == 0 || part == 2) bench_d2d();
    if (part == 0 || part == 3) bench_compute();
    return 0;
}

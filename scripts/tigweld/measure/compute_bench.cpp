// CPU compute throughput: FP32 FMA and INT8 dot products.
// Measures GFLOP/s (FP32) and GiB/s weight-streaming for a matvec-like kernel, 1 thread and all.
// Usage: compute_bench [threads]
// Build: g++ -O3 -march=native -pthread compute_bench.cpp -o compute_bench
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <pthread.h>

static const int ROWS = 4096;
static const int COLS = 4096;

static float *Wf = nullptr;        // FP32 weights
static signed char *Wi = nullptr;  // INT8 weights
static float *x = nullptr, *y = nullptr;

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// FP32 matvec: y = W x, row-major W. Memory-bound for large W; measures both FMA and streaming.
static void matvec_f32(int tid, int nthreads) {
    int rows_per = ROWS / nthreads;
    int lo = tid * rows_per, hi = (tid == nthreads - 1) ? ROWS : lo + rows_per;
    for (int r = lo; r < hi; r++) {
        __m256 acc = _mm256_setzero_ps();
        const float *w = Wf + (size_t)r * COLS;
        for (int c = 0; c < COLS; c += 8) {
            __m256 wv = _mm256_load_ps(w + c);
            __m256 xv = _mm256_load_ps(x + c);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        float s[8];
        _mm256_store_ps(s, acc);
        y[r] = s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
    }
}

// INT8 matvec: dequant int8 weights x int8 activations -> int32. Uses vpmaddubsw-style path
// via _mm256_maddubs_epi16 then _mm256_madd_epi16. Measures INT8 dot throughput.
static void matvec_i8(int tid, int nthreads) {
    int rows_per = ROWS / nthreads;
    int lo = tid * rows_per, hi = (tid == nthreads - 1) ? ROWS : lo + rows_per;
    for (int r = lo; r < hi; r++) {
        __m256i acc32 = _mm256_setzero_si256();
        const signed char *w = Wi + (size_t)r * COLS;
        for (int c = 0; c < COLS; c += 64) {
            // load 64 bytes = 2 x 32-byte vectors
            __m256i w0 = _mm256_load_si256((const __m256i *)(w + c));
            __m256i w1 = _mm256_load_si256((const __m256i *)(w + c + 32));
            __m256i a0 = _mm256_load_si256((const __m256i *)(x + c));       // int8 act in x buffer
            __m256i a1 = _mm256_load_si256((const __m256i *)(x + c + 32));
            __m256i p0 = _mm256_maddubs_epi16(w0, a0); // u8*i8 -> i16 pairs
            __m256i p1 = _mm256_maddubs_epi16(w1, a1);
            __m256i s0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(1));
            __m256i s1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(1));
            acc32 = _mm256_add_epi32(acc32, _mm256_add_epi32(s0, s1));
        }
        int sum[8];
        _mm256_store_si256((__m256i *)sum, acc32);
        y[r] = (float)(sum[0] + sum[1] + sum[2] + sum[3] + sum[4] + sum[5] + sum[6] + sum[7]);
    }
}

struct Job { int nthreads; void (*fn)(int, int); };

static double run(void (*fn)(int, int), int nthreads, int iters) {
    std::vector<std::thread> th;
    double t0 = now_s();
    for (int i = 0; i < iters; i++) {
        th.clear();
        for (int t = 0; t < nthreads; t++) th.emplace_back([t, nthreads, fn]() { fn(t, nthreads); });
        for (auto &j : th) j.join();
    }
    double dt = (now_s() - t0) / iters;
    return dt;
}

int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 0; // 0 = all logical cpus
    if (nt == 0) nt = std::thread::hardware_concurrency();

    Wf = (float *)aligned_alloc(64, (size_t)ROWS * COLS * 4);
    Wi = (signed char *)aligned_alloc(64, (size_t)ROWS * COLS);
    x = (float *)aligned_alloc(64, (size_t)COLS * 4);
    y = (float *)aligned_alloc(64, (size_t)ROWS * 4);
    for (size_t i = 0; i < (size_t)ROWS * COLS; i++) { Wf[i] = (float)((i * 37 % 251) - 125) / 125.0f; Wi[i] = (signed char)(i * 37 % 251); }
    for (int i = 0; i < COLS; i++) x[i] = (float)((i * 53 % 199) - 99) / 99.0f;
    // int8 activations: reuse x buffer bytes (values in [-127,127] after cast)
    signed char *xi = (signed char *)x;
    for (int i = 0; i < COLS; i++) xi[i] = (signed char)((i * 53 % 199) - 99);

    printf("threads: %d  (matvec %dx%d, W = %d MiB fp32 / %d MiB int8)\n",
           nt, ROWS, COLS, ROWS * COLS * 4 / (1 << 20), ROWS * COLS / (1 << 20));

    double flops = 2.0 * ROWS * COLS;
    double bytes_f32 = (double)ROWS * COLS * 4;
    double bytes_i8 = (double)ROWS * COLS;

    // warmup
    matvec_f32(0, 1); matvec_i8(0, 1);

    double dt = run(matvec_f32, nt, 20);
    printf("FP32 matvec: %7.2f ms  %7.1f GFLOP/s  %6.1f GiB/s weight stream\n",
           dt * 1e3, flops / dt / 1e9, bytes_f32 / dt / (1ull << 30));

    dt = run(matvec_i8, nt, 20);
    printf("INT8 matvec: %7.2f ms  %7.1f GOPS   %6.1f GiB/s weight stream\n",
           dt * 1e3, flops / dt / 1e9, bytes_i8 / dt / (1ull << 30));

    // single-thread reference
    dt = run(matvec_f32, 1, 5);
    printf("FP32 1-thread: %7.1f GFLOP/s\n", flops / dt / 1e9);
    dt = run(matvec_i8, 1, 5);
    printf("INT8 1-thread: %7.1f GOPS\n", flops / dt / 1e9);
    return 0;
}

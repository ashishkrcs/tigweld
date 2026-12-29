// neurons of a SwiGLU FFN on the CPU: the result must be the product of the dequantized weights with an 8-bit input
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int64_t BLOCK = 256; // values with one input scale
static constexpr size_t  GUARD = 256; // bytes around the result

static std::mt19937 rng(1);

static float uniform(float a, float b) {
    return std::uniform_real_distribution<float>(a, b)(rng);
}

struct matrix {
    ggml_tensor * t;
    std::vector<char>  data;
    std::vector<float> values; // after the quantization
};

static matrix quantize(ggml_context * ctx, ggml_type type, int64_t ncols, int64_t nrows, const std::vector<float> & values) {
    const std::vector<float> weights(ncols, 1.0f);
    matrix m;
    m.t = ggml_new_tensor_2d(ctx, type, ncols, nrows);
    m.data.resize(ggml_nbytes(m.t));
    m.values.resize(ncols*nrows);
    ggml_quantize_chunk(type, values.data(), m.data.data(), 0, nrows, ncols, weights.data());
    for (int64_t i = 0; i < nrows; ++i) {
        ggml_get_type_traits(type)->to_float(m.data.data() + i*m.t->nb[1], m.values.data() + i*ncols, ncols);
    }
    m.t->data = m.data.data();
    return m;
}

// the usual rounding: the largest value of a block becomes 127
static void round_blocks(float * x, int64_t n) {
    for (int64_t i = 0; i < n; i += BLOCK) {
        float max = 0.0f;
        for (int64_t j = i; j < i + BLOCK; ++j) {
            max = std::max(max, std::fabs(x[j]));
        }
        for (int64_t j = i; j < i + BLOCK; ++j) {
            x[j] = max == 0.0f ? 0.0f : std::nearbyint(x[j]*127.0f/max)*max/127.0f;
        }
    }
}

struct ffn_case {
    matrix gate;
    matrix up;
    matrix down;
    int64_t n_embd;
    int64_t n_ff;
    int64_t first; // neurons [first, first + n) are on the CPU
    int64_t n;
};

static std::vector<float> expected(const ffn_case & c, int64_t skip, const float * input, bool rounded) {
    std::vector<float> x(input, input + c.n_embd);
    std::vector<float> h(c.n - skip);
    std::vector<float> res(c.n_embd);
    if (rounded) {
        round_blocks(x.data(), c.n_embd);
    }
    const int64_t first = c.first + skip;
    for (size_t i = 0; i < h.size(); ++i) {
        double gate = 0.0;
        double up   = 0.0;
        for (int64_t j = 0; j < c.n_embd; ++j) {
            gate += (double) c.gate.values[(first + i)*c.n_embd + j]*x[j];
            up   += (double) c.up.values  [(first + i)*c.n_embd + j]*x[j];
        }
        h[i] = (float) (gate/(1.0 + std::exp(-gate))*up);
    }
    if (rounded) {
        round_blocks(h.data(), h.size());
    }
    for (int64_t i = 0; i < c.n_embd; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < h.size(); ++j) {
            sum += (double) c.down.values[i*c.n_ff + first + j]*h[j];
        }
        res[i] = (float) sum;
    }
    return res;
}

static double error(const std::vector<float> & a, const float * b) {
    double diff = 0.0;
    double sum  = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        sum  += (double) a[i]*a[i];
    }
    return std::sqrt(diff/sum);
}

static std::vector<char> compute(ggml_context * ctx, ggml_cpu_ffn * ffn, ggml_tensor * input, ggml_type type, int n_threads, bool & outside) {
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, type, input->ne[0], input->ne[1]);
    const size_t size = ggml_nbytes(dst);
    std::vector<char> mem(size + 2*GUARD, 0x5a);
    dst->src[0] = input;
    dst->data   = mem.data() + GUARD;
    std::vector<std::thread> threads;
    for (int i = 0; i < n_threads; ++i) {
        threads.emplace_back([&, i] { ggml_cpu_ffn_compute(dst, i, n_threads, ffn); });
    }
    for (auto & t : threads) {
        t.join();
    }
    outside = false;
    for (size_t i = 0; i < GUARD; ++i) {
        outside |= mem[i] != 0x5a || mem[GUARD + size + i] != 0x5a;
    }
    return { mem.begin() + GUARD, mem.begin() + GUARD + size };
}

int main() {
    const ggml_type types[] = {
        GGML_TYPE_Q2_0, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    };
    const int n_types = sizeof(types)/sizeof(types[0]);
    if (!ggml_cpu_ffn_supported(types[0])) {
        printf("skipped: no AVX2\n");
        return 0;
    }
    ggml_cpu_init();
    ggml_context * ctx = ggml_init({ 16u << 20, nullptr, true });
    ggml_cpu_ffn_work * work = ggml_cpu_ffn_work_new();
    ggml_cpu_ffn_work * work2 = ggml_cpu_ffn_work_new();

    int n_checks = 0;
    int n_failed = 0;
    double worst[2] = { 0.0, 0.0 };
    const auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        if (!ok) {
            n_failed++;
            printf("FAILED: %s\n", what.c_str());
        }
    };

    for (int it = 0; it < n_types; ++it) {
        // other types for up and down, so that many pairs of types meet
        const ggml_type type_gate = types[it];
        const ggml_type type_up   = types[(it + it/2)%n_types];
        const ggml_type type_down = types[(3*it + 1)%n_types];
        for (ggml_type type : { type_gate, type_up, type_down }) {
            ggml_quantize_init(type);
        }
        // flat: all input values have nearly the same size, and some rows have the largest weights with the signs of the input. The sums are as large as they can be
        for (bool flat : { false, true }) {
            ffn_case c;
            c.n_embd = 512;
            c.n_ff   = 1536;
            c.first  = 512;
            c.n      = 1024;
            const int n_rows = 13;
            std::vector<float> x(n_rows*c.n_embd);
            std::normal_distribution<float> normal(0.0f, 1.0f);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = !flat ? (i%BLOCK == 7 ? 12.0f : normal(rng)) : i < (size_t) c.n_embd ? (rng()%2 ? 1.0f : -1.0f)*uniform(0.9f, 1.0f) : x[i - c.n_embd]*uniform(0.9f, 1.0f);
            }
            if (!flat) {
                std::fill(x.begin() + c.n_embd, x.begin() + c.n_embd + BLOCK, 0.0f);
            }
            std::vector<float> gate(c.n_embd*c.n_ff);
            std::vector<float> up  (c.n_embd*c.n_ff);
            std::vector<float> down(c.n_embd*c.n_ff);
            for (int64_t i = 0; i < c.n_ff; ++i) {
                for (int64_t j = 0; j < c.n_embd; ++j) {
                    const float sign = x[j] < 0.0f ? -1.0f : 1.0f;
                    gate[i*c.n_embd + j] = 0.02f*(flat && i%3 == 0 ? sign : normal(rng));
                    up  [i*c.n_embd + j] = 0.02f*(flat && i%3 != 1 ? (i%2 ? sign : -sign) : normal(rng))*(!flat && i%BLOCK == 11 ? 40.0f : 1.0f);
                    down[j*c.n_ff   + i] = 0.02f*(flat && j%4 == 0 ? (i%2 ? 1.0f : -1.0f) : normal(rng));
                }
            }
            c.gate = quantize(ctx, type_gate, c.n_embd, c.n_ff, gate);
            c.up   = quantize(ctx, type_up,   c.n_embd, c.n_ff, up);
            c.down = quantize(ctx, type_down, c.n_ff, c.n_embd, down);
            ggml_cpu_ffn * ffn = ggml_cpu_ffn_new(c.gate.t, c.up.t, c.down.t, c.first, c.n, work);
            ggml_cpu_ffn_set_next(ffn, ffn);

            // the last ones: from any number of skipped neurons to any other
            int n_skips = 0;
            for (int64_t skip : { 0, 256, 768, 512, 0, 768 }) {
                ggml_cpu_ffn_skip(ffn, skip);
                n_skips++;
                for (int rows = n_skips <= 2 ? 1 : 3; rows <= (n_skips <= 2 ? n_rows : 3); ++rows) {
                    const std::string what = std::string(ggml_type_name(type_gate)) + ", " + ggml_type_name(type_up) + ", " + ggml_type_name(type_down) + (flat ? ", flat" : "") + ", skip " + std::to_string(skip) + ", " + std::to_string(rows) + " rows";
                    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_embd, rows);
                    input->data = x.data();
                    bool outside = false;
                    const std::vector<char> res = compute(ctx, ffn, input, GGML_TYPE_F32, 1, outside);
                    check(!outside, what + ": wrote outside of the result");
                    for (int r = 0; r < rows; ++r) {
                        // a block with large sums has fewer steps than 127, so the expected values are not rounded
                        const double err = error(expected(c, skip, x.data() + r*c.n_embd, !flat), (const float *) res.data() + r*c.n_embd);
                        worst[flat] = std::max(worst[flat], err);
                        check(err < (flat ? 1e-2 : 2e-3), what + ": error " + std::to_string(err) + " in row " + std::to_string(r));
                    }
                    check(compute(ctx, ffn, input, GGML_TYPE_F32, 5, outside) == res && !outside, what + ": not the same with 5 threads");
                    if (rows <= 8) {
                        std::vector<ggml_bf16_t> want(c.n_embd*rows);
                        ggml_fp32_to_bf16_row((const float *) res.data(), want.data(), want.size());
                        const std::vector<char> bf16 = compute(ctx, ffn, input, GGML_TYPE_BF16, 3, outside);
                        check(!outside && memcmp(bf16.data(), want.data(), bf16.size()) == 0, what + ": not the same with a BF16 result");
                    }
                }
            }
            ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_embd, 3);
            input->data = x.data();
            bool outside = false;
            const std::vector<char> res = compute(ctx, ffn, input, GGML_TYPE_F32, 2, outside);
            for (ggml_cpu_ffn_work * w : { work2, work }) {
                ggml_cpu_ffn_set_work(ffn, w);
                check(compute(ctx, ffn, input, GGML_TYPE_F32, 4, outside) == res && !outside, std::string(ggml_type_name(type_gate)) + ": not the same with other work memory");
            }
            ggml_cpu_ffn_free(ffn);
            ggml_reset(ctx);
        }
    }
    ggml_cpu_ffn_work_free(work);
    ggml_cpu_ffn_work_free(work2);
    ggml_free(ctx);
    printf("%d checks, %d failed, largest error %.1e, flat %.1e\n", n_checks, n_failed, worst[0], worst[1]);
    return n_failed == 0 ? 0 : 1;
}

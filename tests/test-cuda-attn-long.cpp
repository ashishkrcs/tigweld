// attention over many K/V cells in Q4_0 with the number of visible cells of each token, against the sums in FP64
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_EMBD    = 128;
static constexpr int64_t N_HEAD    = 32;
static constexpr int64_t N_HEAD_KV = 2;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, true);
#endif
}

// as in the K/V cache: a row of the matrix is a cell with all heads. With more cells than rows of x, all rows but the first one are used again
struct kv_cells {
    ggml_tensor *      tensor;
    int64_t            n_rows;
    std::vector<char>  data;
    std::vector<float> values;

    kv_cells(ggml_context * ctx, int64_t n_cells, const std::vector<float> & x) : n_rows(x.size()/(N_EMBD*N_HEAD_KV)) {
        tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, N_EMBD*N_HEAD_KV, n_cells);
        const size_t size = tensor->nb[1];
        data.resize(n_cells*size);
        values.resize(x.size());
        ggml_quantize_chunk(tensor->type, x.data(), data.data(), 0, n_rows, N_EMBD*N_HEAD_KV, nullptr);
        ggml_get_type_traits(tensor->type)->to_float(data.data(), values.data(), values.size());
        for (int64_t i = n_rows; i < n_cells; ++i) {
            memcpy(data.data() + i*size, data.data() + (1 + (i - 1) % (n_rows - 1))*size, size);
        }
    }

    int64_t count(int64_t row, int64_t n_cells) const {
        return row >= n_cells ? 0 : row == 0 ? 1 : 1 + (n_cells - 1 - row)/(n_rows - 1);
    }

    ggml_tensor * heads(ggml_context * ctx) const {
        ggml_tensor * view = ggml_view_3d(ctx, tensor, N_EMBD, N_HEAD_KV, tensor->ne[1], ggml_row_size(tensor->type, N_EMBD), tensor->nb[1], 0);
        return ggml_permute(ctx, view, 0, 2, 1, 3);
    }
};

static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * Q, const kv_cells & K, const kv_cells & V, ggml_tensor * mask) {
    return ggml_flash_attn_ext(ctx, Q, K.heads(ctx), V.heads(ctx), mask, 1.0f/std::sqrt(float(N_EMBD)), 0.0f, 0.0f);
}

static bool has_kernel(ggml_backend_dev_t dev) {
    if (ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_tiles_i") == nullptr) {
        return false; // no CUDA device
    }
    ggml_init_params params = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    const std::vector<float> x(N_EMBD*N_HEAD_KV*256);
    const kv_cells K(ctx.get(), 256, x);
    const kv_cells V(ctx.get(), 256, x);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EMBD, 1, N_HEAD);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
    return ggml_backend_dev_supports_op(dev, attention(ctx.get(), q, K, V, mask));
}

static double error(const std::vector<float> & Q, const kv_cells & K, const kv_cells & V, const std::vector<int32_t> & lens, const std::vector<float> & out) {
    const int64_t n_tokens = lens.size();
    double err = 0.0;
    double ref = 0.0;
    std::vector<double> score;
    for (int64_t h = 0; h < N_HEAD; ++h) {
        const int64_t h_kv = h/(N_HEAD/N_HEAD_KV);
        for (int64_t j = 0; j < n_tokens; j += 1 + n_tokens/16) {
            const float * q = &Q[(h*n_tokens + j)*N_EMBD];
            const int64_t n_rows = std::min<int64_t>(lens[j], K.n_rows);
            score.assign(n_rows, 0.0);
            for (int64_t i = 0; i < n_rows; ++i) {
                const float * k = &K.values[(i*N_HEAD_KV + h_kv)*N_EMBD];
                for (int64_t d = 0; d < N_EMBD; ++d) {
                    score[i] += double(q[d])*k[d]/std::sqrt(double(N_EMBD));
                }
            }
            const double max = *std::max_element(score.begin(), score.end());
            double sum = 0.0;
            double y[N_EMBD] = {};
            for (int64_t i = 0; i < n_rows; ++i) {
                const double  p = std::exp(score[i] - max)*K.count(i, lens[j]);
                const float * v = &V.values[(i*N_HEAD_KV + h_kv)*N_EMBD];
                sum += p;
                for (int64_t d = 0; d < N_EMBD; ++d) {
                    y[d] += p*v[d];
                }
            }
            for (int64_t d = 0; d < N_EMBD; ++d) {
                const double diff = out[(j*N_HEAD + h)*N_EMBD + d] - y[d]/sum;
                err += diff*diff;
                ref += y[d]/sum*(y[d]/sum);
            }
        }
    }
    return err/ref;
}

int main() {
    set_env("TIGWELD_FATTN_Q4",   "2");
    set_env("TIGWELD_FATTN_LONG", "1");

    ggml_backend_load_all();
    ggml_backend_ptr backend;
    for (size_t i = 0; i < ggml_backend_dev_count() && !backend; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (has_kernel(dev)) {
            backend.reset(ggml_backend_dev_init(dev, nullptr));
        }
    }
    if (!backend) {
        printf("skipped: no device with this kernel\n");
        return 0;
    }

    // scores: random, larger from cell to cell, all weight on the first cells, even with a large V (sums near the limit of FP16), one strong cell before many weak ones
    enum { RANDOM, GROW, FIRST, EVEN, TAIL };
    struct test_case {
        int64_t n_cells;
        int64_t n_tokens;
        int64_t n_last; // cells that the last token sees
        int     scores;
        double  max_error = 1e-3;
    };
    // other kernels need a multiple of 256 cells
    std::vector<test_case> cases;
    for (const int64_t n_tokens : { 1, 2, 3, 4, 5, 6, 7, 8, 13, 100 }) {
        cases.push_back({ 1000, n_tokens,  990, RANDOM });
        cases.push_back({ 4100, n_tokens, 4100, RANDOM });
    }
    for (const int64_t n_tokens : { 2, 4, 6, 8 }) {
        cases.push_back({   256, n_tokens,  n_tokens, RANDOM });
        cases.push_back({ 20004, n_tokens,     19990, RANDOM });
        cases.push_back({ 20004, n_tokens,     20004, GROW   });
        cases.push_back({ 20004, n_tokens,     20004, FIRST  });
    }
    // more than one launch, and blocks that work on all cells
    cases.push_back({   700, 650,   700, RANDOM });
    cases.push_back({ 20000, 600, 20000, EVEN   });
    // the block with the strong cell loses a part of the weak ones, so a block must not have all of them
    cases.push_back({ 524288, 512, 524288, TAIL, 5e-3 });

    std::mt19937 rng(1234);
    std::normal_distribution<float> dist;
    int n_fail = 0;
    for (const auto & c : cases) {
        ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));

        std::vector<float> x(N_EMBD*N_HEAD_KV*std::min<int64_t>(c.n_cells, 32768));
        for (size_t i = 0; i < x.size(); ++i) {
            const int64_t cell = i/(N_EMBD*N_HEAD_KV);
            x[i] = c.scores == EVEN ? (cell < 8 ? 0.0f : 0.177f) : c.scores == TAIL ? (cell == 0 ? 1.256f : 0.0306f) :
                dist(rng)*(c.scores == GROW ? 0.05f + 3.0f*cell/c.n_cells : c.scores == FIRST ? (cell < 40 ? 6.0f : 0.05f) : 1.0f);
        }
        const kv_cells K(ctx.get(), c.n_cells, x);
        for (size_t i = 0; i < x.size(); ++i) {
            const float mean = c.scores == EVEN ? 40.0f : c.scores == TAIL && i >= size_t(N_EMBD*N_HEAD_KV) ? 1.0f : 0.0f;
            x[i] = mean + (c.scores == EVEN || c.scores == TAIL ? 0.3f : 1.0f)*dist(rng);
        }
        const kv_cells V(ctx.get(), c.n_cells, x);
        std::vector<float> Q(N_EMBD*c.n_tokens*N_HEAD);
        for (float & v : Q) {
            v = c.scores == EVEN || c.scores == TAIL ? 1.0f : 3.0f*dist(rng);
        }
        std::vector<int32_t> lens(c.n_tokens);
        for (int64_t j = 0; j < c.n_tokens; ++j) {
            lens[j] = c.n_last - c.n_tokens + 1 + j;
        }

        ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EMBD, c.n_tokens, N_HEAD);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, c.n_tokens);
        ggml_tensor * out  = attention(ctx.get(), q, K, V, mask);
        ggml_cgraph * gf   = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(K.tensor, K.data.data(), 0, K.data.size());
        ggml_backend_tensor_set(V.tensor, V.data.data(), 0, V.data.size());
        ggml_backend_tensor_set(q,    Q.data(),    0, ggml_nbytes(q));
        ggml_backend_tensor_set(mask, lens.data(), 0, ggml_nbytes(mask));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

        const double nmse = error(Q, K, V, lens, res);
        const bool   ok   = nmse < c.max_error; // false for NaN
        n_fail += !ok;
        printf("%-4s  %5d cells, %3d tokens, the last one sees %5d cells, scores %d: error %.2e\n", ok ? "OK" : "FAIL", int(c.n_cells), int(c.n_tokens), int(c.n_last), c.scores, nmse);
    }
    printf("%d failed\n", n_fail);
    return n_fail != 0;
}

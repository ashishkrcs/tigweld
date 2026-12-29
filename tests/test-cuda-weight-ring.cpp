// weights that are streamed through a ring must give the same results as weights on the device
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "../ggml/src/ggml-impl.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_EMBD  = 512;
static constexpr int64_t N_FF    = 1024;
static constexpr int     N_LAYER = 3;
static constexpr int     N_SLOTS = 2;

static constexpr ggml_type TYPE = GGML_TYPE_Q4_0;

struct ffn {
    ggml_tensor * t[3]; // gate, up, down
};

static std::vector<ffn> make_weights(ggml_context * ctx) {
    std::vector<ffn> res(N_LAYER);
    for (auto & l : res) {
        l.t[0] = ggml_new_tensor_2d(ctx, TYPE, N_EMBD, N_FF);
        l.t[1] = ggml_new_tensor_2d(ctx, TYPE, N_EMBD, N_FF);
        l.t[2] = ggml_new_tensor_2d(ctx, TYPE, N_FF, N_EMBD);
    }
    return res;
}

// n_first: the first nodes run once before the whole graph, as if an eval callback had ended it there
static std::vector<float> compute(ggml_backend_t backend, const std::vector<ffn> & layers, const std::vector<float> & input, int n_first = 0) {
    const int64_t n_cols = input.size()/N_EMBD;
    ggml_init_params params = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, n_cols);
    ggml_set_input(inp);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * cur = inp;
    for (const auto & l : layers) {
        ggml_tensor * gate = ggml_mul_mat(ctx.get(), l.t[0], cur);
        ggml_tensor * up   = ggml_mul_mat(ctx.get(), l.t[1], cur);
        ggml_build_forward_expand(gf, gate);
        ggml_build_forward_expand(gf, up);
        cur = ggml_mul_mat(ctx.get(), l.t[2], ggml_swiglu_split(ctx.get(), gate, up));
        cur = ggml_rms_norm(ctx.get(), cur, 1e-6f);
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_tensor_set(inp, input.data(), 0, ggml_nbytes(inp));
    if (n_first > 0) {
        ggml_cgraph first = *gf;
        first.n_nodes = n_first;
        first.uid     = 0;
        GGML_ASSERT(ggml_backend_graph_compute(backend, &first) == GGML_STATUS_SUCCESS);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(cur));
    ggml_backend_tensor_get(cur, res.data(), 0, ggml_nbytes(cur));
    return res;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err += (a[i] - b[i])*(a[i] - b[i]);
        sum += a[i]*a[i];
    }
    return err/sum;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    const ggml_backend_cuda_ring_i * iface = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && iface == nullptr; ++i) {
        dev   = ggml_backend_dev_get(i);
        iface = (const ggml_backend_cuda_ring_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_ring_i");
    }
    if (iface == nullptr) {
        printf("skipped: no CUDA device\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    ggml_init_params params = { ggml_tensor_overhead()*3*N_LAYER, nullptr, true };
    ggml_context_ptr ctx_ref (ggml_init(params));
    ggml_context_ptr ctx_ring(ggml_init(params));
    const auto ref = make_weights(ctx_ref.get());

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto random = [&](size_t n) {
        std::vector<float> res(n);
        for (float & v : res) {
            v = dist(rng);
        }
        return res;
    };

    // pinned memory with the data of all layers, then once more with a gap after each row
    const size_t size = GGML_PAD(ggml_row_size(TYPE, N_EMBD)*N_FF, 128);
    ggml_backend_buffer_ptr buf_host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), 3*size*3*N_LAYER));
    ggml_backend_buffer_ptr buf_ref (ggml_backend_alloc_ctx_tensors(ctx_ref.get(), backend.get()));
    char * host = (char *) ggml_backend_buffer_get_base(buf_host.get());
    char * gaps = host + size*3*N_LAYER;
    memset(gaps, 0xff, 2*size*3*N_LAYER);
    for (int i = 0; i < 3*N_LAYER; ++i) {
        ggml_tensor * t = ref[i/3].t[i % 3];
        const auto data = random(ggml_nelements(t));
        ggml_quantize_chunk(t->type, data.data(), host + i*size, 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, host + i*size, 0, ggml_nbytes(t));
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            memcpy(gaps + 2*(i*size + r*t->nb[1]), host + i*size + r*t->nb[1], t->nb[1]);
        }
    }

    int n_fail = 0;
    // the three matrices of a layer in a slot, or each one in a slot of its own
    for (const int i_case : { 0, 1, 2, 3 }) {
        const int  n_per_entry = i_case % 2 == 0 ? 3 : 1;
        const bool with_gaps   = i_case >= 2;
        ggml_reset(ctx_ring.get());
        const auto layers = make_weights(ctx_ring.get());
        const size_t slot = n_per_entry*size;
        ggml_backend_buffer_ptr buf_ring(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), slot*N_SLOTS));
        ggml_backend_buffer_set_usage(buf_ring.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_cuda_ring * ring = iface->init(dev, N_SLOTS);
        for (int i = 0; i < 3*N_LAYER; i += n_per_entry) {
            const int i_slot = i/n_per_entry % N_SLOTS;
            std::vector<ggml_tensor *> weights;
            std::vector<ggml_backend_cuda_ring_src> src;
            for (int j = 0; j < n_per_entry; ++j) {
                ggml_tensor * t = layers[i/3].t[(i + j) % 3];
                ggml_backend_tensor_alloc(buf_ring.get(), t, (char *) ggml_backend_buffer_get_base(buf_ring.get()) + i_slot*slot + j*size);
                weights.push_back(t);
                if (with_gaps) {
                    src.push_back({ gaps + 2*(i + j)*size, 2*t->nb[1], t->ne[1] });
                } else {
                    src.push_back({ host + (i + j)*size, 0, 1 });
                }
            }
            iface->add(ring, 0, i_slot, weights.data(), src.data(), n_per_entry);
        }
        for (const int n_cols : { 1, 2, 5, 40, 512, 1 }) {
            const auto input = random(N_EMBD*n_cols);
            // the end is between the weights of the second layer
            const double err = nmse(compute(backend.get(), ref, input), compute(backend.get(), layers, input, n_cols == 2 ? 6 : 0));
            const bool ok = err < 1e-6; // false for NaN too
            printf("%d matrices per entry%s, %3d columns: error %.1e %s\n", n_per_entry, with_gaps ? " with gaps" : "", n_cols, err, ok ? "ok" : "FAILED");
            fflush(stdout);
            n_fail += !ok;
        }
        ggml_backend_synchronize(backend.get());
        iface->free(ring);
    }
    printf("%d failed\n", n_fail);
    return n_fail > 0;
}

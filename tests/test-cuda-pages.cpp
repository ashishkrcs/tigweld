// pages of device memory with a second address: both addresses must give the same data, also after one of the buffers is freed
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;

static void check(const char * name, bool ok) {
    printf("%s: %s\n", name, ok ? "ok" : "FAILED");
    fflush(stdout);
    n_fail += !ok;
}

static ggml_tensor * make(ggml_context * ctx, size_t size) {
    return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size/sizeof(float));
}

// numbers whose sum is exact
static std::vector<float> random(std::mt19937 & rng, size_t n) {
    std::vector<float> res(n);
    for (float & v : res) {
        v = (float) (rng() % 4);
    }
    return res;
}

static std::vector<float> get(const ggml_tensor * t, size_t offs = 0, size_t n = 0) {
    std::vector<float> res(n > 0 ? n : ggml_nelements(t));
    ggml_backend_tensor_get(t, res.data(), offs*sizeof(float), res.size()*sizeof(float));
    return res;
}

static void set(ggml_tensor * t, const std::vector<float> & data, size_t offs = 0) {
    ggml_backend_tensor_set(t, data.data(), offs*sizeof(float), data.size()*sizeof(float));
}

static float sum(ggml_backend_t backend, ggml_tensor * t) {
    ggml_init_params params = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * res = ggml_sum(ctx.get(), t);
    ggml_build_forward_expand(gf, res);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    return get(res)[0];
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    const ggml_backend_cuda_pages_i * iface = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && iface == nullptr; ++i) {
        dev   = ggml_backend_dev_get(i);
        iface = (const ggml_backend_cuda_pages_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pages_i");
    }
    ggml_backend_buffer_type_t buft = iface != nullptr ? iface->buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        printf("skipped: no CUDA device with pages\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    std::mt19937 rng(1234);

    const size_t page = iface->size;
    const size_t n    = page/sizeof(float);

    ggml_init_params params = { ggml_tensor_overhead()*8, nullptr, true };

    // chat memory is no weight matrix: no padding for the rows, so nothing is wasted if the pages are full
    {
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 256, 1);
        t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 256, 9*page/ggml_nbytes(t));
        GGML_ASSERT(ggml_nbytes(t) == 9*page);
        check("no memory after the last row", ggml_backend_buft_get_alloc_size(buft, t) == 9*page);
    }

    for (const bool pool_first : { false, true }) {
        ggml_context_ptr ctx(ggml_init(params));
        // the last page of each tensor is not full
        ggml_tensor * a = make(ctx.get(), 5*page/2);
        ggml_tensor * b = make(ctx.get(), 5*page/2);
        ggml_backend_buffer_ptr cells(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        const char * base = (const char *) ggml_backend_buffer_get_base(cells.get());
        check("a tensor starts at a page", ((char *) a->data - base) % page == 0 && ((char *) b->data - base) % page == 0 && a->data != b->data);

        // two pages of its own, then the pages 2 and 1 of both tensors
        void * others[] = { (char *) a->data + 2*page, (char *) b->data + 2*page, (char *) a->data + page, (char *) b->data + page };
        ggml_backend_buffer_ptr pool(iface->join(dev, 2, others, 4));
        if (pool == nullptr) {
            check("join", false);
            break;
        }
        check("size", ggml_backend_buffer_get_size(pool.get()) == 6*page);
        ggml_tensor * p = make(ctx.get(), 6*page);
        GGML_ASSERT(ggml_backend_tensor_alloc(pool.get(), p, ggml_backend_buffer_get_base(pool.get())) == GGML_STATUS_SUCCESS);

        set(a, random(rng, 5*n/2));
        set(b, random(rng, 5*n/2));
        check("written by the tensors", get(p, 2*n, n/2) == get(a, 2*n, n/2) && get(p, 3*n, n/2) == get(b, 2*n, n/2) && get(p, 4*n, n) == get(a, n, n) && get(p, 5*n, n) == get(b, n, n));

        auto data = random(rng, 6*n);
        const auto a0 = get(a, 0, n);
        set(p, data);
        check("written by the pool", get(p) == data && get(a, 0, n) == a0 && get(b, n, n) == std::vector<float>(data.begin() + 5*n, data.end()));

        // whole numbers from 0 to 3, so also the sum in FP32 is exact
        const auto total = [&] {
            double res = 0.0;
            for (const float v : data) {
                res += v;
            }
            return res;
        };
        check("read by a kernel", sum(backend.get(), p) == total());

        // copies in the pool, compared with the same ones on the host
        ggml_backend_buffer_ptr tmp(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 6*page));
        char * dev_base = (char *) ggml_backend_buffer_get_base(pool.get());
        bool ok = true;
        for (int i = 0; i < 40; ++i) {
            const int64_t n_rows  = i % 4 == 0 ? 1 : 1 + rng() % 500;
            const size_t  width   = (1 + rng() % (2*page/n_rows/128))*128;
            const size_t  strides[2] = { width + (rng() % 3)*width/2/128*128, width + (rng() % 3)*width/2/128*128 };
            size_t offs[2];
            for (int k = 0; k < 2; ++k) {
                offs[k] = rng() % ((6*page - (n_rows - 1)*strides[k] - width)/128 + 1)*128;
            }
            if (i % 3 == 0) {
                offs[1] = std::min(offs[0] + 128, (size_t) (6*page - (n_rows - 1)*strides[1] - width)); // most of it overlaps
            }
            iface->copy(pool.get(), dev_base + offs[0], strides[0], dev_base + offs[1], strides[1], width, n_rows, ggml_backend_buffer_get_base(tmp.get()));
            const auto before = data;
            for (int64_t r = 0; r < n_rows; ++r) {
                memcpy((char *) data.data() + offs[0] + r*strides[0], (const char *) before.data() + offs[1] + r*strides[1], width);
            }
            ok = ok && get(p) == data;
        }
        check("copies", ok);

        const std::vector<float> left(data.begin() + 4*n, data.begin() + 5*n);
        if (pool_first) {
            pool.reset();
            check("the pool is freed first", get(a, n, n) == left);
        } else {
            cells.reset();
            check("the cells are freed first", get(p) == data && sum(backend.get(), p) == total());
        }
    }

    // not a page of such a buffer
    ggml_backend_buffer_ptr other(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), page));
    void * wrong = ggml_backend_buffer_get_base(other.get());
    ggml_backend_buffer_ptr none(iface->join(dev, 0, &wrong, 1));
    check("another kind of memory", none == nullptr);

    printf("%d failed\n", n_fail);
    return n_fail > 0;
}

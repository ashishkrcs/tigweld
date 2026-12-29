// device memory that the driver can take back: it must count as free memory, and the data must stay right
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <vector>

static constexpr size_t MIB = 1024*1024;

static int n_fail = 0;

static void check(const char * name, bool ok) {
    printf("%s: %s\n", name, ok ? "ok" : "FAILED");
    fflush(stdout);
    n_fail += !ok;
}

static float sum(ggml_backend_t backend, ggml_tensor * t) {
    ggml_init_params params = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * out = ggml_sum(ctx.get(), t);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    float res;
    ggml_backend_tensor_get(out, &res, 0, sizeof(res));
    return res;
}

static int64_t free_memory(ggml_backend_dev_t dev) {
    size_t free;
    size_t total;
    ggml_backend_dev_memory(dev, &free, &total);
    return (int64_t) free;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    const ggml_backend_cuda_loan_i * loan = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && buft == nullptr; ++i) {
        dev  = ggml_backend_dev_get(i);
        loan = (const ggml_backend_cuda_loan_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_loan_i");
        buft = loan != nullptr ? loan->buffer_type(dev) : nullptr;
    }
    if (buft == nullptr) {
        printf("no device with such memory, skipped\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    // the first graph takes memory for the backend
    ggml_init_params params = { ggml_tensor_overhead()*2, nullptr, true };
    ggml_context_ptr ctx_first(ggml_init(params));
    ggml_tensor * first = ggml_new_tensor_1d(ctx_first.get(), GGML_TYPE_F32, 64);
    ggml_backend_buffer_ptr buf_first(ggml_backend_alloc_ctx_tensors(ctx_first.get(), backend.get()));
    ggml_backend_buffer_clear(buf_first.get(), 0);
    check("sum of zeros", sum(backend.get(), first) == 0.0f);

    const size_t size = 112*MIB;
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, size/sizeof(float));
    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, size));
    ggml_backend_tensor_alloc(buf.get(), t, ggml_backend_buffer_get_base(buf.get()));
    check("a new buffer has no memory of the device", loan->fetch(buf.get(), false) == 0);
    const int64_t before = free_memory(dev);

    // the sum is exact
    std::vector<float> data(size/sizeof(float));
    float want = 0.0f;
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = i % 64 == 0 ? 1.0f + i/64 % 3 : 0.0f;
        want += data[i];
    }
    ggml_backend_tensor_set(t, data.data(), 0, size);
    if (loan->fetch(buf.get(), true) < size) {
        printf("not enough free memory, skipped\n");
        return n_fail > 0;
    }
    const int64_t after = free_memory(dev);
    printf("free: %d MiB before, %d MiB after\n", (int) (before/MIB), (int) (after/MIB));
    // other programs take and give some memory too
    check("this memory still counts as free", after > before - (int64_t) size/2);

    std::vector<float> res(data.size());
    ggml_backend_tensor_get(t, res.data(), 0, size);
    check("data", res == data && sum(backend.get(), t) == want);

    printf("%d failed\n", n_fail);
    return n_fail > 0;
}

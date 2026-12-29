#include "llama-ablate.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "gguf.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

std::unique_ptr<llama_ablate> llama_ablate::create(const llama_model & model) {
    const char * path = getenv("TIGWELD_ABLATE");
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }

    const int64_t n_embd  = model.hparams.n_embd;
    const int     n_layer = model.hparams.n_layer();

    ggml_context * ctx_file = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(path, { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_file }));
    ggml_context_ptr ctx_file_ptr(ctx_file);
    if (!gguf) {
        throw std::runtime_error(format("failed to read %s", path));
    }

    std::unique_ptr<llama_ablate> res(new llama_ablate);
    // FNV-1a
    const auto add_id = [&res](const void * data, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            res->id = (res->id ^ ((const uint8_t *) data)[i])*1099511628211ull;
        }
    };

    if (const char * env = getenv("TIGWELD_ABLATE_SCALE")) {
        res->scale = atof(env);
    }
    add_id(&res->scale, sizeof(res->scale));

    res->ctx.reset(ggml_init({ 2*n_layer*ggml_tensor_overhead(), nullptr, true }));
    for (int i = 0; i < 2*n_layer; ++i) {
        ggml_tensor * dir = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_format_name(dir, "blk.%d.%s", i/2, i % 2 ? "ablate_ffn" : "ablate_attn");
        res->dirs.push_back(dir);
    }

    res->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(res->ctx.get(), ggml_backend_dev_buffer_type(model.dev_layer(0))));
    if (!res->buf) {
        throw std::runtime_error("failed to allocate the directions");
    }
    ggml_backend_buffer_set_usage(res->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (int i = 0; i < 2*n_layer; ++i) {
        const std::string name = format("blk.%d.%s.weight.lora_b", i/2, i % 2 ? "ffn_down" : "attn_output");

        const ggml_tensor * src = ggml_get_tensor(ctx_file, name.c_str());
        if (src == nullptr || src->type != GGML_TYPE_F32 || ggml_nelements(src) != n_embd) {
            throw std::runtime_error(format("%s: %s is missing or is not an F32 vector with %d values", path, name.c_str(), (int) n_embd));
        }

        add_id(src->data, ggml_nbytes(src));

        std::vector<float> v((const float *) src->data, (const float *) src->data + n_embd);
        double sum = 0.0;
        for (float x : v) {
            sum += (double) x*x;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            throw std::runtime_error(format("%s: %s has no direction", path, name.c_str()));
        }
        for (float & x : v) {
            x /= std::sqrt(sum);
        }
        ggml_backend_tensor_set(res->dirs[i], v.data(), 0, ggml_nbytes(res->dirs[i]));
    }

    LLAMA_LOG_INFO("%s: %d directions from %s, scale %.2f\n", __func__, 2*n_layer, path, res->scale);

    return res;
}

ggml_tensor * llama_ablate::norm(ggml_context * ctx, ggml_tensor * cur, float eps, int il, bool ffn) const {
    return ggml_rms_norm_dir(ctx, cur, dirs[2*il + ffn], eps, scale);
}

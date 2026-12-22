#include "llama-draft-vocab.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

std::unique_ptr<llama_draft_vocab> llama_draft_vocab::create(const llama_model & model) {
    const char * path = getenv("TIGWELD_DRAFT_VOCAB");
    if (path == nullptr || path[0] == 0 || model.no_alloc()) {
        return nullptr;
    }
    const ggml_tensor * output = model.output;
    if (output == nullptr || output->buffer == nullptr || ggml_n_dims(output) > 2 || !ggml_is_contiguous(output)) {
        return nullptr;
    }

    const auto get = [](const char * name, size_t def) {
        const char * env = getenv(name);
        return env ? (size_t) std::max(0, atoi(env)) : def;
    };
    const size_t n_fixed = get("TIGWELD_DRAFT_VOCAB_N",    32768);
    const size_t n_seen  = get("TIGWELD_DRAFT_VOCAB_SEEN", 4096);
    const int64_t n_vocab = output->ne[1];

    std::unique_ptr<llama_draft_vocab> res(new llama_draft_vocab);
    res->has.resize(n_vocab, false);
    const auto add = [&](llama_token id) {
        if (id >= 0 && id < n_vocab && !res->has[id]) {
            res->has[id] = true;
            res->list.push_back(id);
        }
    };

    // the control tokens end a turn or a block
    for (llama_token id = 0; id < std::min<int64_t>(n_vocab, model.vocab.n_tokens()); ++id) {
        if (model.vocab.is_control(id) || model.vocab.is_user_defined(id) || model.vocab.is_eog(id)) {
            add(id);
        }
    }

    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        LLAMA_LOG_WARN("%s: cannot open %s, the drafts use the whole vocabulary\n", __func__, path);
        return nullptr;
    }
    int32_t id = 0;
    while (res->list.size() < n_fixed + n_seen && fread(&id, sizeof(id), 1, f) == 1) {
        add(id);
    }
    fclose(f);
    if (n_fixed == 0 || res->list.size() < n_fixed + n_seen || (int64_t) res->list.size() > n_vocab/2) {
        LLAMA_LOG_WARN("%s: %s has too few tokens or the list is too long, the drafts use the whole vocabulary\n", __func__, path);
        return nullptr;
    }
    res->n_fixed = n_fixed;

    ggml_init_params params = { ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true };
    res->ctx.reset(ggml_init(params));
    res->ids = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_I32, res->list.size());
    ggml_set_name(res->ids, "draft_vocab");
    res->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(res->ctx.get(), ggml_backend_buffer_get_type(output->buffer)));
    if (!res->buf) {
        LLAMA_LOG_WARN("%s: no memory for the list, the drafts use the whole vocabulary\n", __func__);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(res->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(res->ids, res->list.data(), 0, ggml_nbytes(res->ids));
    LLAMA_LOG_INFO("%s: the drafts use %zu of %d tokens, %zu of them follow the context\n", __func__, res->list.size(), (int) n_vocab, n_seen);

    return res;
}

void llama_draft_vocab::see(const llama_token * tokens, size_t n) {
    const size_t n_seen = list.size() - n_fixed;
    if (n_seen == 0) {
        return;
    }
    size_t first = list.size();
    size_t last  = 0;
    for (size_t i = 0; i < n; ++i) {
        const llama_token id = tokens[i];
        if (id < 0 || id >= (llama_token) has.size() || has[id]) {
            continue;
        }
        const size_t k = n_fixed + next;
        next = (next + 1)%n_seen;
        has[list[k]] = false;
        has[id]      = true;
        list[k]      = id;
        first = std::min(first, k);
        last  = std::max(last,  k + 1);
    }
    if (first < last) {
        ggml_backend_tensor_set(ids, list.data() + first, first*sizeof(llama_token), (last - first)*sizeof(llama_token));
    }
}

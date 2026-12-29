#include "llama-draft-vocab.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-split-head.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

std::shared_ptr<llama_draft_vocab> llama_draft_vocab::create(const llama_model & model, bool split) {
    const char * path = getenv("TIGWELD_DRAFT_VOCAB");
    if (path == nullptr || path[0] == 0 || model.no_alloc()) {
        return nullptr;
    }
    const ggml_tensor * output = model.output;
    if (output == nullptr || output->buffer == nullptr || ggml_n_dims(output) > 2 || !ggml_is_contiguous(output)) {
        return nullptr;
    }

    const char * path_dirs = getenv("TIGWELD_SPLIT_HEAD");
    if (split && (path_dirs == nullptr || path_dirs[0] == 0 || !ggml_backend_buffer_is_host(output->buffer) || model.dev_output() == nullptr ||
            output->ne[1] != model.vocab.n_tokens() ||
            !(output->ne[0] == GGML_SPLIT_HEAD_EMBD ? output->type == GGML_TYPE_Q6_K : output->ne[0] > GGML_SPLIT_HEAD_EMBD && output->ne[0]%512 == 0 && (output->type == GGML_TYPE_Q3_K || output->type == GGML_TYPE_IQ4_XS)))) {
        return nullptr;
    }

    const auto get = [](const char * name, size_t def) {
        const char * env = getenv(name);
        return env ? (size_t) std::max(0, atoi(env)) : def;
    };
    const size_t n_fixed = get("TIGWELD_DRAFT_VOCAB_N",    32768);
    const size_t n_seen  = get("TIGWELD_DRAFT_VOCAB_SEEN", 4096);
    const int64_t n_vocab = output->ne[1];

    std::shared_ptr<llama_draft_vocab> res(new llama_draft_vocab);
    res->output = output;
    res->has.resize((n_vocab + 31)/32);
    const auto add = [&](llama_token id) {
        if (id >= 0 && id < n_vocab && !res->in_list(id)) {
            res->has[id/32] |= 1u << (id%32);
            res->list.push_back(id);
        }
    };

    // the control tokens end a turn or a block, the reserved ones have no use
    for (llama_token id = 0; id < std::min<int64_t>(n_vocab, model.vocab.n_tokens()); ++id) {
        const char * text = model.vocab.token_get_text(id);
        if ((model.vocab.is_control(id) || model.vocab.is_user_defined(id) || model.vocab.is_eog(id)) && strstr(text, "<|reserved_") == nullptr && strstr(text, "<SPECIAL_") == nullptr) {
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

    ggml_backend_buffer_type_t buft = split ? ggml_backend_dev_buffer_type(model.dev_output()) : ggml_backend_buffer_get_type(output->buffer);

    ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true };
    res->ctx.reset(ggml_init(params));
    res->ids = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_I32, res->list.size());
    ggml_set_name(res->ids, "draft_vocab");
    if (split) {
        res->rows   = ggml_new_tensor_2d(res->ctx.get(), output->type, output->ne[0], res->list.size());
        res->listed = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_I32, res->has.size());
        ggml_set_name(res->rows,   "draft_vocab_rows");
        ggml_set_name(res->listed, "draft_vocab_listed");
    }
    res->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(res->ctx.get(), buft));
    if (!res->buf) {
        LLAMA_LOG_WARN("%s: no memory for the list, the drafts use the whole vocabulary\n", __func__);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(res->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (const char * env = getenv("TIGWELD_TILES"); env != nullptr && atoi(env) > 0 && split) {
        ggml_backend_dev_t dev = model.dev_output();
        res->tiles = (const ggml_backend_cuda_tiles_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_tiles_i");
        if (res->tiles != nullptr && !res->tiles->init(dev, res->rows->type, res->rows->ne[0], res->rows->ne[1])) {
            res->tiles = nullptr;
        }
        if (res->tiles != nullptr) {
            res->rows->flags |= GGML_TENSOR_FLAG_TILES;
        }
    }
    res->upload(0, res->list.size());
    if (split && !res->create_split(model, path_dirs, buft)) {
        return nullptr;
    }
    std::vector<char>().swap(res->staging); // the later uploads are short
    LLAMA_LOG_INFO("%s: the drafts use %zu of %d tokens, %zu of them follow the context\n", __func__, res->list.size(), (int) n_vocab, n_seen);

    return res;
}

bool llama_draft_vocab::create_split(const llama_model & model, const char * path_dirs, ggml_backend_buffer_type_t buft) {
    std::vector<float> dirs(GGML_SPLIT_HEAD_DIRS*output->ne[0]);
    FILE * f = fopen(path_dirs, "rb");
    const bool ok = f != nullptr && fread(dirs.data(), sizeof(float), dirs.size(), f) == dirs.size();
    if (f != nullptr) {
        fclose(f);
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: cannot read %s\n", __func__, path_dirs);
        return false;
    }

    const int64_t t_start_us = ggml_time_us();
    const int64_t n_vocab    = output->ne[1];
    const int64_t n_embd     = output->ne[0];
    const bool    wide       = n_embd > GGML_SPLIT_HEAD_EMBD;
    const llama_split_head_copy copy = wide ? llama_split_head_encode_wide(output->data, output->type, n_vocab, n_embd, dirs.data()) :
        llama_split_head_encode(output->data, output->type, n_vocab, dirs.data());

    ggml_init_params params = { 5*ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true };
    ctx_split.reset(ggml_init(params));
    std::vector<std::pair<ggml_tensor *, const void *>> tensors;
    const auto add = [&](const auto & data) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx_split.get(), GGML_TYPE_I8, data.size()*sizeof(data[0]));
        tensors.emplace_back(t, data.data());
        return t;
    };
    ggml_tensor * sign   = add(copy.sign);
    ggml_tensor * d      = add(copy.dirs);
    ggml_tensor * plane1 = add(copy.plane1);
    ggml_tensor * plane2 = wide ? nullptr : add(copy.plane2);
    ggml_tensor * row    = add(copy.row);
    buf_split.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_split.get(), buft));
    if (!buf_split) {
        LLAMA_LOG_WARN("%s: no memory for the coarse copy of the output matrix\n", __func__);
        return false;
    }
    ggml_backend_buffer_set_usage(buf_split.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & t : tensors) {
        ggml_backend_tensor_set(t.first, t.second, 0, ggml_nbytes(t.first));
    }

    split.n_embd  = n_embd;
    split.n_vocab = n_vocab;
    split.n_list  = list.size();
    split.rows    = output->data;
    split.type    = output->type;
    split.row_stride = output->nb[1];
    if (wide) {
        // the pages of the model file are not pinned
        split.row_stride = GGML_PAD(output->nb[1] + 1, 128);
        buf_rows.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(model.dev_output()), n_vocab*split.row_stride));
        if (!buf_rows) {
            LLAMA_LOG_WARN("%s: no memory for the rows of the output matrix\n", __func__);
            return false;
        }
        char * base = (char *) ggml_backend_buffer_get_base(buf_rows.get());
        for (int64_t i = 0; i < n_vocab; ++i) {
            memcpy(base + i*split.row_stride, (const char *) output->data + i*output->nb[1], output->nb[1]);
        }
        split.rows = base;
    }
    split.ids     = (const int32_t *)  ids->data;
    split.listed  = (const uint32_t *) listed->data;
    split.sign    = (const uint32_t *) sign->data;
    split.dirs    = (const float *)    d->data;
    split.plane1  = (const uint32_t *) plane1->data;
    split.plane2  = plane2 ? (const uint32_t *) plane2->data : nullptr;
    split.row     = (const ggml_split_head_row *) row->data;
    std::copy(std::begin(copy.dir_scale), std::end(copy.dir_scale), split.dir_scale);
    const auto get = [](const char * name, float def) {
        const char * env = getenv(name);
        return env ? (float) atof(env) : def;
    };
    // a row at the threshold is missed with a probability of 1e-9 or 3e-5
    split.margin  = get("TIGWELD_SPLIT_HEAD_MARGIN", wide ? 4.0f : 6.0f);
    split.cut     = get("TIGWELD_SPLIT_HEAD_CUT", 0.0f);
    // the output transforms of the graph
    split.scale   = model.arch == LLM_ARCH_MUSE_GLIMMER ? model.hparams.f_logit_scale : 0.0f;
    split.cap     = model.arch == LLM_ARCH_MUSE_GLIMMER ? model.hparams.f_final_logit_softcapping : 0.0f;

    LLAMA_LOG_INFO("%s: the output matrix stays in host memory (%.1f MiB), %.1f MiB on the device, made in %.1f s\n", __func__, ggml_nbytes(output)/1048576.0,
        (ggml_backend_buffer_get_size(buf.get()) + ggml_backend_buffer_get_size(buf_split.get()))/1048576.0, (ggml_time_us() - t_start_us)/1e6);
    return true;
}

void llama_draft_vocab::upload(size_t first, size_t last) {
    ggml_backend_tensor_set(ids, list.data() + first, first*sizeof(llama_token), (last - first)*sizeof(llama_token));
    if (rows) {
        if (tiles != nullptr) {
            first -= first%tiles->n_rows;
            last   = GGML_PAD(last, tiles->n_rows);
        }
        const size_t row_size = output->nb[1];
        staging.resize((last - first)*row_size);
        for (size_t i = first; i < last; ++i) {
            const char * src = split.rows ? (const char *) split.rows + list[i]*split.row_stride : (const char *) output->data + list[i]*row_size;
            memcpy(staging.data() + (i - first)*row_size, src, row_size);
        }
        if (tiles != nullptr) {
            staging_tiles.resize(staging.size());
            tiles->pack(rows->type, rows->ne[0], last - first, staging.data(), row_size, staging_tiles.data());
        }
        ggml_tensor bytes = *rows; // they are in the right order
        bytes.flags &= ~GGML_TENSOR_FLAG_TILES;
        ggml_backend_tensor_set(&bytes, tiles != nullptr ? staging_tiles.data() : staging.data(), first*row_size, staging.size());
        ggml_backend_tensor_set(listed, has.data(), 0, ggml_nbytes(listed));
    }
}

bool llama_draft_vocab::has_new(const llama_token * tokens, size_t n) const {
    return list.size() > n_fixed && std::any_of(tokens, tokens + n, [&](llama_token id) { return is_new(id); });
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
        if (!is_new(id)) {
            continue;
        }
        const size_t k = n_fixed + next;
        next = (next + 1)%n_seen;
        has[list[k]/32] &= ~(1u << (list[k]%32));
        has[id/32]      |= 1u << (id%32);
        list[k] = id;
        first = std::min(first, k);
        last  = std::max(last,  k + 1);
    }
    if (first < last) {
        upload(first, last);
    }
}

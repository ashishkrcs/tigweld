#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-store.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;
        const int flags_exps = llama_moe_store::enabled() ? TENSOR_READ_LAZY | TENSOR_LAZY_ANY_SIZE : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags | flags_exps);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags | flags_exps);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

// TIGWELD_NEMO_PART=<n>[,<m>]: the recurrent layers and the dense FFNs compute more tokens than n in parts, the attention more than m (default: the larger one of n and 1024). The compute buffer gets smaller
struct nemo_part_size {
    int64_t n = INT64_MAX;
    int64_t m = INT64_MAX;

    nemo_part_size() {
        const char * e = getenv("TIGWELD_NEMO_PART");
        if (e != nullptr && atoi(e) > 0) {
            const char * c = strchr(e, ',');
            n = std::max(atoi(e), 64);
            m = c != nullptr ? std::max(atoi(c + 1), 64) : std::max<int64_t>(n, 1024);
        }
    }
};

static const nemo_part_size & nemo_part() {
    static const nemo_part_size size;
    return size;
}

// fn(rows of x, first row): the result for a part of the rows goes over these rows
// each part has the one before it as a source, so x is free again after the last reader
template <typename F>
static ggml_tensor * nemo_parts(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, const int64_t n_max, F && fn) {
    const int64_t n_rows  = x->ne[1];
    const int64_t n_parts = (n_rows - 1)/n_max + 1;
    const int64_t n_part  = GGML_PAD((n_rows - 1)/n_parts + 1, 32);
    ggml_build_forward_expand(gf, x);
    for (int64_t t0 = 0, n = 0; t0 < n_rows; t0 += n) {
        n = n_rows - t0 < n_part + 32 ? n_rows - t0 : n_part; // no part with only a few rows
        auto * res = fn(ggml_view_2d(ctx, x, x->ne[0], n, x->nb[1], t0*x->nb[1]), t0);
        x = ggml_set_2d_inplace(ctx, x, res, x->nb[1], t0*x->nb[1]);
        ggml_build_forward_expand(gf, x);
    }
    return x;
}

uint32_t llama_model_nemochonk::graph_nodes_parts(uint32_t n_ubatch) const {
    const int64_t n_more = n_ubatch > 0 ? (n_ubatch - 1)/std::min(nemo_part().n, nemo_part().m) : 0;
    return 128*n_more*hparams.n_layer();
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp, ids) : build_trunk(inp);
    if (crop_before_nextn(ids) && x->ne[1] == n_tokens) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = draft ? build_draft_head(model.output, x) : build_output_head(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

// TIGWELD_NEMO_FUSE: the nodes that one kernel of the CUDA backend can take stand next to each other (ggml-cuda/nemo-match.h)
static bool nemo_fuse() {
    static const bool fuse = getenv("TIGWELD_NEMO_FUSE") != nullptr && atoi(getenv("TIGWELD_NEMO_FUSE")) != 0;
    return fuse;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    // TIGWELD_NO_MEMORY: the streams of a prompt batch stay in one place, the kernel that mixes them needs no other memory (ggml-cuda/no-memory.h)
    static const bool no_memory = getenv("TIGWELD_NO_MEMORY") != nullptr && atoi(getenv("TIGWELD_NO_MEMORY")) > 0;
    const bool in_place = nemo_fuse() && no_memory && n_tokens >= 32;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        auto * mixed   = build_lora_mm(mix, streams);
        auto * written = build_lora_mm(w, u);
        auto * next = nemo_fuse() ? ggml_add(ctx0, written, mixed) : ggml_add(ctx0, mixed, written);
        // all readers of the old streams are in the graph
        streams = in_place ? ggml_cpy(ctx0, next, streams) : next;
    };

    // TIGWELD_MOE_FIRST=0: the routed experts of a block after its mixer, as in the publisher's code
    static const bool moe_first = getenv("TIGWELD_MOE_FIRST") == nullptr || atoi(getenv("TIGWELD_MOE_FIRST")) != 0;

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        if (nemo_fuse()) {
            if (shortcut) {
                ggml_build_forward_expand(gf, shortcut);
            }
            ggml_build_forward_expand(gf, cur);
        }
        auto mix = [&] {
            ggml_build_forward_expand(gf, cur);
            if (hparams.is_recr(il)) {
                cur = build_gdp(inp->get_recr(), cur, il);
            } else {
                cur = build_mqa(inp, cur, il);
            }
            if (nemo_fuse()) {
                ggml_build_forward_expand(gf, cur);
            }
            write(l.hc_attn_mix, l.hc_attn_write, cur);
        };
        if (!shortcut || !moe_first) {
            mix();
        }
        if (l.ffn_norm) {
            if (shortcut) {
                // the routed experts do not depend on the mixer: their part of the host can run while the device computes the mixer
                cur = build_moe([&] {
                    if (moe_first) {
                        mix();
                    }
                    return read(l.hc_ffn_read, l.ffn_norm, il);
                }, shortcut, il);
            } else {
                cur = build_dense(read(l.hc_ffn_read, l.ffn_norm, il), il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_dense(ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto ffn = [&](ggml_tensor * x) {
        return build_ffn(x,
                l.ffn_up,   nullptr,
                nullptr,    nullptr,
                l.ffn_down, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    };
    if (n_tokens <= nemo_part().n) {
        return ffn(x);
    }
    return nemo_parts(ctx0, gf, x, nemo_part().n, [&](ggml_tensor * x_part, int64_t) { return ffn(x_part); });
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);

    // TIGWELD_SPEC_MERGE=1 (common/speculative.cpp): the K/V and the keys of the indexer are written, only the output rows go on
    static const bool merge = getenv("TIGWELD_SPEC_MERGE") != nullptr && atoi(getenv("TIGWELD_SPEC_MERGE")) != 0;
    if (merge && n_outputs < n_tokens && crop_before_nextn(ids)) {
        // a prompt has no output rows here: no search and no attention for it
        const bool lens = inp->get_attn()->self_attn_mask.raw->type == GGML_TYPE_I32;
        cur = build_mqa(inp, cur, il, lens ? ids : nullptr);
        cur = lens ? cur : ggml_get_rows(ctx0, cur, ids);
        x   = ggml_get_rows(ctx0, x, ids);
    } else {
        cur = build_mqa(inp, cur, il);
    }

    auto * residual = ggml_add(ctx0, x, cur);
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe([&] { return cur; }, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, ggml_tensor * ids) {
    const auto & l = model.layers[il];
    auto * attn = inp->get_attn();
    const float scale = 1.0f/sqrtf(n_embd_head_k);

    const auto query = [&](ggml_tensor * x) {
        return ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, x->ne[1]);
    };
    auto * x_q  = ids ? ggml_get_rows(ctx0, x, ids) : x;
    auto * mask = ids ? ggml_get_rows(ctx0, attn->self_attn_mask.raw, ids) : attn->self_attn_mask.raw;
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    build_indexer_keys(inp, x, il);

    const int64_t n_q = x_q->ne[1];
    if (mask->type != GGML_TYPE_I32 || (n_q > 0 && n_q <= nemo_part().m)) {
        auto * found = build_indexer_mask(inp, x_q, mask, il);
        return build_attn(attn, l.wo, nullptr, query(x_q), k, v, nullptr, nullptr, nullptr, scale, il, found, hparams.indexer_top_k);
    }

    // the rows of all tokens are in the memory before the first part reads it
    build_attn(attn, nullptr, nullptr, nullptr, k, v, nullptr, nullptr, nullptr, scale, il);

    return nemo_parts(ctx0, gf, x_q, nemo_part().m, [&](ggml_tensor * x_part, const int64_t t0) {
        auto * found = build_indexer_mask(inp, x_part, ggml_view_2d(ctx0, mask, 1, x_part->ne[1], mask->nb[1], t0*mask->nb[1]), il);
        GGML_ASSERT(found != nullptr);
        return build_attn(attn, l.wo, nullptr, query(x_part), nullptr, nullptr, nullptr, nullptr, nullptr, scale, il, found, hparams.indexer_top_k);
    });
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(const std::function<ggml_tensor * ()> & shared, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    ggml_tensor * x = nullptr;
    auto build_shared = [&] {
        x = build_ffn(shared(),
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        ggml_build_forward_expand(gf, x);
    };
    moe_side = build_shared;
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    moe_side = nullptr;
    if (x == nullptr) {
        ggml_build_forward_expand(gf, latent);
        build_shared();
    }
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    return ggml_add(ctx0, x, build_lora_mm(l.ffn_latent_up, latent));
}

void llama_model_nemochonk::graph::build_indexer_keys(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, hparams.indexer_head_size, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, inp->get_attn()->get_k_idxs(), il));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, ggml_tensor * mask, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = x->ne[1] / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    if (mask->type == GGML_TYPE_I32) {
        auto * lists = ggml_lightning_indexer_lists(ctx0, q, keys, weights, mask, hparams.indexer_top_k);
        cb(lists, "indexer_lists", il);
        return lists;
    }
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    if (n_tokens <= nemo_part().n || ubatch.n_seqs > 1) {
        return build_lora_mm(l.wo, build_gdp_part(inp, x, nullptr, il));
    }

    if (inp_rs_cont == nullptr) {
        inp_rs_cont = build_rs_inp_cont(inp);
    }
    // the results of a part go over its gates
    auto * out = nemo_parts(ctx0, gf, build_lora_mm(l.wg, x), nemo_part().n, [&](ggml_tensor * gate_part, const int64_t t0) {
        auto * x_part = ggml_view_2d(ctx0, x, x->ne[0], gate_part->ne[1], x->nb[1], t0*x->nb[1]);
        return build_gdp_part(t0 == 0 ? inp : inp_rs_cont, x_part, gate_part, il);
    });
    return build_lora_mm(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp_part(llm_graph_input_rs * inp, ggml_tensor * x, ggml_tensor * gate, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t s = ubatch.n_seqs;
    const int64_t n = x->ne[1];
    const int64_t t = n/s;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n);

    ggml_tensor * mm[4];
    mm[0] = build_lora_mm(l.wq, x);
    mm[1] = build_lora_mm(l.wk, x);
    mm[2] = build_lora_mm(l.wv, x);
    mm[3] = gate != nullptr ? gate : build_lora_mm(l.wg, x);
    ggml_tensor * gates[2] = { build_lora_mm(l.ssm_alpha, x), build_lora_mm(l.ssm_beta, x) };
    auto * states = inp->mctx->get_s_l(il);
    ggml_tensor * state = nullptr;
    if (nemo_fuse()) {
        for (auto * t : mm) {
            ggml_build_forward_expand(gf, t);
        }
        if (n > 4) {
            // the kernel for a few tokens has these two in it, the ones for a prompt read the results
            for (auto * t : gates) {
                ggml_build_forward_expand(gf, t);
            }
        }
        state = build_rs(inp, states, hparams.n_embd_s(), s); // a new sequence clears it here
    }

    auto * qkv = ggml_concat(ctx0, mm[0], mm[1], 0);
    qkv = ggml_concat(ctx0, qkv, mm[2], 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, gates[1]);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, gates[0], l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    state = ggml_reshape_4d(ctx0, state != nullptr ? state : build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, mm[3]));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n), hparams.f_norm_rms_eps);
    return ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n), l.ssm_norm);
}

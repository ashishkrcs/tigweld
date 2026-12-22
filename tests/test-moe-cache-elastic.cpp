// the elastic MoE cache against a cache that holds all the experts
// with a CPU share of 0 every expert is computed on the device, so the logits must be bit-identical
// the cache must have slots for all the experts of a layer in each pool, else the CPU computes some of them
// the reference is the regular cache (0) or an elastic one with only its own memory (1)
// CUDA picks the tile width of a matmul by the rows per slot and the width changes the rounding, so with the regular cache the small ubatches have up to 4 tokens
// usage: test-moe-cache-elastic <model.gguf> [reference] [cache KiB] [cpu share] [n_ctx] [n_ubatch] [seed] [draft]
// the model needs recurrent or full attention layers and experts whose rows are a multiple of 512

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct op {
    enum kind { DECODE, SAVE, RESTORE, CLEAR, DRAFT } k;
    uint32_t n;
};

// prompts of several sizes with generation in between, going back to a saved state, and a cleared context
static std::vector<op> make_ops(uint32_t n_ctx, uint32_t n_ubatch, uint32_t seed, uint32_t n_small) {
    std::mt19937 rng(seed);
    std::vector<op> ops;
    uint32_t pos   = 0;
    uint32_t saved = 0;
    auto decode = [&](uint32_t n) {
        n = std::min(n, n_ctx - 40 - pos);
        // the last ubatch
        const uint32_t n_last = n%n_ubatch;
        if (n_last > n_small && n_last <= 32) {
            n -= n_last - n_small;
        }
        if (n > 0) {
            ops.push_back({ op::DECODE, n });
            pos += n;
        }
    };
    auto generate = [&](int steps) {
        for (int i = 0; i < steps; ++i) {
            decode(rng()%8 == 0 ? 1 + rng()%n_small : 1 + rng()%4);
            if (rng()%4 == 0) {
                ops.push_back({ op::DRAFT, 1 });
            }
        }
    };
    auto restore = [&]() {
        ops.push_back({ op::RESTORE, 0 });
        pos = saved;
    };
    for (int round = 0; round < 2; ++round) {
        decode(n_ubatch + n_ubatch/3);
        generate(60);
        for (int i = 0; i < 3; ++i) {
            decode(33 + rng()%(2*n_ubatch));
            generate(40);
        }
        decode(n_ctx/4);
        ops.push_back({ op::SAVE, 0 });
        saved = pos;
        generate(40);
        decode(n_ctx); // fill the context
        restore();
        generate(60);
        ops.push_back({ op::CLEAR, 0 });
        pos = 0;
        // a short context, then a state that needs more cells
        decode(100);
        generate(60);
        restore();
        generate(40);
        ops.push_back({ op::CLEAR, 0 });
        pos = 0;
    }
    return ops;
}

struct run_params {
    int      ref;
    size_t   cache_size;
    float    cpu_share;
    uint32_t n_ctx;
    uint32_t n_ubatch;
    uint32_t seed;
    bool     draft;
};

// mode 0: the reference, 1 to 3: TIGWELD_MOE_CACHE_ELASTIC, 4: 3 with NaNs in the free cells
static bool run(llama_model * model, const run_params & p, const std::vector<op> & ops, int mode, std::vector<float> & out, std::vector<std::pair<size_t, size_t>> * op_of = nullptr) {
    setenv("TIGWELD_MOE_CACHE_ELASTIC",        std::to_string(mode == 0 ? p.ref : std::min(mode, 3)).c_str(), 1);
    setenv("TIGWELD_MOE_CACHE_ELASTIC_POISON", mode == 4 ? "1" : "0", 1);
    out.clear();

    llama_context_params cp = llama_context_default_params();
    cp.n_threads           = 4;
    cp.n_threads_batch     = 4;
    cp.n_ctx               = p.n_ctx;
    cp.n_batch             = p.n_ctx;
    cp.n_ubatch            = p.n_ubatch;
    cp.type_k              = GGML_TYPE_Q8_0;
    cp.type_v              = GGML_TYPE_Q8_0;
    cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified          = true;
    cp.moe_cache_size      = mode == 0 ? (size_t) 1 << 30 : p.cache_size;
    cp.moe_cache_cpu_share = mode == 0 ? 0.0f : p.cpu_share;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return false;
    }

    // a context that computes in the compute buffer of the first one, as a draft model does
    llama_context_ptr draft;
    if (p.draft) {
        llama_context_params cd = cp;
        cd.n_ctx          = 256;
        cd.n_batch        = 64;
        cd.n_ubatch       = 64;
        cd.moe_cache_size = 0;
        cd.ctx_other      = ctx.get();
        draft.reset(llama_init_from_model(model, cd));
        if (!draft) {
            fprintf(stderr, "failed to create the draft context\n");
            return false;
        }
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 rng(p.seed);
    std::vector<uint8_t> state;
    uint32_t pos       = 0;
    uint32_t pos_saved = 0;
    uint32_t pos_draft = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
        const op & o = ops[i];
        if (op_of != nullptr) {
            op_of->push_back({ i, out.size() });
        }
        switch (o.k) {
            case op::DECODE: {
                common_batch batch(ctx.get());
                for (uint32_t j = 0; j < o.n; ++j) {
                    batch.add(rng()%n_vocab, pos + j, 0, j + 1 == o.n || o.n <= 4);
                }
                if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    fprintf(stderr, "op %zu: failed to decode %u tokens at %u\n", i, o.n, pos);
                    return false;
                }
                for (uint32_t j = o.n <= 4 ? 0 : o.n - 1; j < o.n; ++j) {
                    const float * l = llama_get_logits_ith(ctx.get(), j);
                    out.insert(out.end(), l, l + n_vocab);
                }
                pos += o.n;
            } break;
            case op::SAVE: {
                state.resize(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE));
                const size_t n = llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);
                state.resize(n);
                pos_saved = pos;
            } break;
            case op::RESTORE: {
                llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
                if (llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) != state.size()) {
                    fprintf(stderr, "op %zu: failed to restore the state\n", i);
                    return false;
                }
                pos = pos_saved;
            } break;
            case op::CLEAR: {
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                pos = 0;
            } break;
            case op::DRAFT: {
                if (!draft) {
                    break;
                }
                if (pos_draft + 48 > 256) {
                    llama_memory_clear(llama_get_memory(draft.get()), false);
                    pos_draft = 0;
                }
                const uint32_t n = pos_draft == 0 ? 48 : 1;
                common_batch batch(draft.get());
                for (uint32_t j = 0; j < n; ++j) {
                    batch.add((pos_draft + j)%n_vocab, pos_draft + j, 0, j + 1 == n);
                }
                if (llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    fprintf(stderr, "op %zu: failed to decode a draft\n", i);
                    return false;
                }
                const float * l = llama_get_logits_ith(draft.get(), n - 1);
                out.insert(out.end(), l, l + n_vocab);
                pos_draft += n;
            } break;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [reference] [cache KiB] [cpu share] [n_ctx] [n_ubatch] [seed] [draft]\n", argv[0]);
        return 1;
    }
    run_params p = {};
    p.ref        = argc > 2 ? atoi(argv[2]) : 0;
    p.cache_size = (size_t) (argc > 3 ? atoi(argv[3]) : 28672)*1024;
    p.cpu_share  = argc > 4 ? (float) atof(argv[4]) : 0.0f;
    p.n_ctx      = argc > 5 ? atoi(argv[5]) : 8192;
    p.n_ubatch   = argc > 6 ? atoi(argv[6]) : 256;
    p.seed       = argc > 7 ? atoi(argv[7]) : 1;
    p.draft      = argc > 8 && atoi(argv[8]) != 0;

    setenv("LLAMA_MOE_CACHE_IN_GRAPH", "0", 1);
    setenv("TIGWELD_MOE_CACHE_BORROW",   "0", 1);

    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (getenv("LLAMA_TEST_VERBOSE") || level == GGML_LOG_LEVEL_ERROR || strstr(text, "llama_moe_cache:") || strstr(text, "MoE cache")) {
            fputs(text, stderr);
        }
    }, nullptr);

    llama_model_params mp = llama_model_default_params();
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    mp.n_gpu_layers          = 99;
    mp.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) {
        return 1;
    }

    const std::vector<op> ops = make_ops(p.n_ctx, p.n_ubatch, p.seed, p.ref == 0 ? 4 : 32);

    std::vector<float> ref;
    std::vector<std::pair<size_t, size_t>> op_of; // op, its first logit
    if (!run(model.get(), p, ops, 0, ref, &op_of)) {
        return 1;
    }

    // LLAMA_TEST_LOGITS=<file>: compare the reference with that of another run, or write the file if it does not exist
    if (const char * path = getenv("LLAMA_TEST_LOGITS")) {
        std::vector<float> other(ref.size());
        if (FILE * f = fopen(path, "rb")) {
            const size_t n = fread(other.data(), sizeof(float), other.size(), f);
            fclose(f);
            GGML_ASSERT(n == other.size());
            size_t n_diff = 0;
            double err    = 0.0;
            double norm   = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                n_diff += memcmp(&other[i], &ref[i], sizeof(float)) != 0;
                err    += (double) (ref[i] - other[i])*(ref[i] - other[i]);
                norm   += (double) other[i]*other[i];
            }
            printf("%s: %zu logits, %zu differ, NMSE %.3e\n", path, ref.size(), n_diff, err/norm);
        } else if (FILE * f = fopen(path, "wb")) {
            fwrite(ref.data(), sizeof(float), ref.size(), f);
            fclose(f);
        }
    }

    // mode 0 is the reference again: it must be reproducible
    int n_fail = 0;
    const char * modes_env = getenv("LLAMA_TEST_MODES");
    const std::string modes = modes_env != nullptr ? modes_env : "01234";
    for (char mode : modes) {
        std::vector<float> out;
        if (!run(model.get(), p, ops, mode - '0', out)) {
            return 1;
        }
        size_t n_diff = 0;
        size_t first  = 0;
        double err    = 0.0;
        double norm   = 0.0;
        GGML_ASSERT(out.size() == ref.size());
        for (size_t i = 0; i < out.size(); ++i) {
            if (memcmp(&out[i], &ref[i], sizeof(float)) != 0) {
                first = n_diff++ == 0 ? i : first;
            }
            err  += (double) (out[i] - ref[i])*(out[i] - ref[i]);
            norm += (double) ref[i]*ref[i];
        }
        const double nmse = err/norm;
        size_t n_diff_draft = 0;
        for (size_t k = 0; k < op_of.size(); ++k) {
            const size_t i1 = k + 1 < op_of.size() ? op_of[k + 1].second : out.size();
            for (size_t i = op_of[k].second; ops[op_of[k].first].k == op::DRAFT && i < i1; ++i) {
                n_diff_draft += memcmp(&out[i], &ref[i], sizeof(float)) != 0;
            }
        }
        // with TIGWELD_MOE_CACHE_REST the elastic cache computes the draft experts on the device, the regular one leaves them on the CPU
        const char * rest = getenv("TIGWELD_MOE_CACHE_REST");
        const bool   draft_moves = p.ref == 0 && mode != '0' && rest != nullptr && atoi(rest) != 0;
        const bool   ok = p.cpu_share == 0.0f && !draft_moves ? n_diff == 0 : nmse <= 1e-4 && (p.cpu_share != 0.0f || n_diff == n_diff_draft);
        n_fail += !ok;
        printf("mode %c: %zu logits, %zu differ (first %zu, %zu in draft ops), NMSE %.3e: %s\n", mode, out.size(), n_diff, first, n_diff_draft, nmse, ok ? "OK" : "FAIL");
        // the first ops with a difference: kind, tokens
        int n_shown = 0;
        for (size_t k = 0; k < op_of.size() && n_diff > 0 && n_shown < 10; ++k) {
            const size_t i0 = op_of[k].second;
            const size_t i1 = k + 1 < op_of.size() ? op_of[k + 1].second : out.size();
            if (i1 > i0 && memcmp(&out[i0], &ref[i0], (i1 - i0)*sizeof(float)) != 0) {
                printf("  op %zu: kind %d, %u tokens\n", op_of[k].first, (int) ops[op_of[k].first].k, ops[op_of[k].first].n);
                n_shown++;
            }
        }
        fflush(stdout);
    }
    return n_fail > 0;
}

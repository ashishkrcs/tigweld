#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <array>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    // nothing is accepted after a drafted end-of-generation token. a tiny q makes sure that each draft token is accepted
    llama_token eog = LLAMA_TOKEN_NULL;
    for (llama_token id = 0; id < n_vocab && eog == LLAMA_TOKEN_NULL; ++id) {
        eog = llama_vocab_is_eog(vocab, id) ? id : eog;
    }
    if (eog == LLAMA_TOKEN_NULL) {
        LOG("no end-of-generation token in the vocab, skip that test\n");
    } else {
        std::vector<llama_token_data> q_tiny = q;
        for (auto & td : q_tiny) {
            td.p = 1e-30f;
        }
        const llama_token other = eog == 0 ? 1 : 0;
        const auto accept = [&](const llama_tokens & draft) {
            const std::vector<std::vector<llama_token_data>> draft_q(draft.size(), q_tiny);
            const std::vector<int> idxs(draft.size() + 1, -1);
            return common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);
        };
        const auto mid  = accept({ other, eog, other });
        const auto last = accept({ other, other, eog });
        if (mid != llama_tokens { other, eog }) {
            LOG_ERR("%zu tokens for a draft with an end-of-generation token in the middle, expected 2\n", mid.size());
            return 1;
        }
        if (last.size() != 4 || last[2] != eog) {
            LOG_ERR("%zu tokens for a draft with an end-of-generation token at the end, expected 4\n", last.size());
            return 1;
        }
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error + 3.0f / n_trials; // some hits of a rare token are not an error

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

// A lazy grammar can start inside a block of drafts: the tokens up to its trigger follow the target, the ones after it the grammar.
// Compares the joint distribution of the first three tokens with the one of sampling token by token.
static int test_lazy_grammar(common_params & params, int n_trials) {
    constexpr int N_CAND = 4;
    constexpr int N_OUT  = 3;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    common_batch batch = common_batch_get_one(ctx, { 1, 2, 3, 1, 2 });
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.top_k    = N_CAND;
    sampling.temp     = 1.0f;

    // the first two candidates with letters are the trigger and the text after it
    std::vector<llama_token_data> p;
    std::vector<std::string>      text;
    {
        common_sampler_ptr smpl(common_sampler_init(model, sampling));
        common_sampler_sample(smpl.get(), ctx, -1);
        const auto * cur_p = common_sampler_get_candidates(smpl.get(), true);
        p.assign(cur_p->data, cur_p->data + cur_p->size);
        for (const auto & e : p) {
            const std::string piece = common_token_to_piece(ctx, e.id);
            if (!piece.empty() && piece.find_first_not_of(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == std::string::npos) {
                text.push_back(piece);
            }
        }
    }
    if (text.size() < 2) {
        LOG("no usable text in the vocab, skip the test with a lazy grammar\n");
        return 0;
    }

    sampling.grammar          = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, "root ::= \"" + text[0] + "\" \"" + text[1] + "\"+" };
    sampling.grammar_lazy     = true;
    sampling.grammar_triggers = { { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, text[0] } };

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::map<llama_tokens, std::array<int, 2>> count;
    size_t n_accepted = 0;
    for (int trial = 0; trial < 2*n_trials; ++trial) {
        sampling.seed = trial;
        common_sampler_ptr smpl(common_sampler_init(model, sampling));

        const bool block = trial % 2 == 1;
        llama_tokens out;
        while (out.size() < N_OUT) {
            if (!block) {
                out.push_back(common_sampler_sample(smpl.get(), ctx, -1));
                common_sampler_accept(smpl.get(), out.back(), true);
                continue;
            }
            llama_tokens draft;
            std::vector<std::vector<llama_token_data>> draft_q;
            for (int i = 0; i < N_OUT; ++i) {
                auto & q = draft_q.emplace_back(p);
                float sum = 0.0f;
                for (auto & e : q) {
                    e.p  = 0.05f + uni(rng);
                    sum += e.p;
                }
                float u = uni(rng);
                llama_token id = q.back().id;
                for (auto & e : q) {
                    e.p /= sum;
                    if (u >= 0.0f && u < e.p) {
                        id = e.id;
                    }
                    u -= e.p;
                }
                draft.push_back(id);
            }
            const auto res = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx, std::vector<int>(draft.size() + 1, -1), draft, draft_q, false);
            n_accepted += res.size();
            out.insert(out.end(), res.begin(), res.end());
        }
        out.resize(N_OUT);
        count[out][block]++;
    }

    double chi2 = 0.0;
    int    dof  = -1;
    std::array<int, 2> rare = {};
    const auto add = [&](const std::array<int, 2> & n) {
        if (n[0] + n[1] > 0) {
            chi2 += (double) (n[0] - n[1])*(n[0] - n[1])/(n[0] + n[1]);
            dof++;
        }
    };
    for (const auto & [out, n] : count) {
        if (n[0] + n[1] < 10) {
            rare[0] += n[0];
            rare[1] += n[1];
        } else {
            add(n);
        }
    }
    add(rare);
    const double z = (chi2 - dof)/std::sqrt(2.0*dof);
    LOG("lazy grammar: chi2 %.1f with %d degrees of freedom (%.1f sigma), %.3f tokens per trial\n", chi2, dof, z, (double) n_accepted/n_trials);
    return z < 5.0 ? 0 : 1;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials) | test_lazy_grammar(params, 4*parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}

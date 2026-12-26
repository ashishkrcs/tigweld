#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#undef NDEBUG
#include <cassert>

static constexpr int N_VOCAB = 3;
static constexpr int N_DRAFT = 3;
static constexpr int N_OUT   = N_DRAFT + 1;

typedef std::vector<llama_token_data> dist;

// depends on the last two tokens and the position
static dist make_dist(const llama_tokens & prefix, uint32_t seed, double sharp) {
    uint32_t h = seed + 31*prefix.size();
    for (size_t i = prefix.size() > 2 ? prefix.size() - 2 : 0; i < prefix.size(); ++i) {
        h = h*7919 + 17*prefix[i] + 1;
    }
    std::mt19937 rng(h);
    dist res;
    double sum = 0.0;
    for (int i = 0; i < N_VOCAB; ++i) {
        const double p = std::exp(sharp*(rng()/4294967296.0));
        res.push_back({ i, 0.0f, (float) p });
        sum += p;
    }
    // a token without probability
    if (rng() % 3 == 0) {
        const int i = rng() % N_VOCAB;
        sum -= res[i].p;
        res[i].p = 0.0f;
    }
    for (auto & e : res) {
        e.p = (float) (e.p/sum);
    }
    return res;
}

static llama_token draw(const dist & d, std::mt19937 & rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    llama_token res = LLAMA_TOKEN_NULL;
    for (const auto & e : d) {
        if (e.p > 0.0f && (res == LLAMA_TOKEN_NULL || u > 0.0)) {
            res = e.id;
        }
        u -= e.p;
    }
    return res;
}

int main() {
    constexpr int N = 400000;

    for (uint32_t seed = 1; seed <= 6; ++seed) {
        std::mt19937 rng(seed);
        const auto target = [&](const llama_tokens & x) { return make_dist(x, 100*seed,     3.0); };
        const auto drafts = [&](const llama_tokens & x) { return seed == 6 ? target(x) : make_dist(x, 100*seed + 50, 2.0); };

        std::map<llama_tokens, int> count;
        double n_block = 0.0;
        double n_token = 0.0;
        for (int it = 0; it < N; ++it) {
            llama_tokens x;
            std::vector<dist> p;
            std::vector<dist> q;
            double alive = 1.0;
            for (int i = 0; i < N_DRAFT; ++i) {
                p.push_back(target(x));
                q.push_back(drafts(x));
                x.push_back(draw(q.back(), rng));
                alive   *= std::min(1.0, (double) p[i][x[i]].p/q[i][x[i]].p);
                n_token += alive;
            }
            p.push_back(target(x));
            const auto res = common_block_verify(p, q, x, rng);
            n_block += res.n_accepted;

            llama_tokens out(x.begin(), x.begin() + res.n_accepted);
            assert(res.id != LLAMA_TOKEN_NULL);
            out.push_back(res.id);
            while (out.size() < N_OUT) {
                out.push_back(draw(target(out), rng));
            }
            count[out]++;
        }

        // the joint distribution of the output against the target
        double chi2 = 0.0;
        int    dof  = -1;
        int    n_seq = 1;
        for (int i = 0; i < N_OUT; ++i) {
            n_seq *= N_VOCAB;
        }
        for (int s = 0; s < n_seq; ++s) {
            llama_tokens out;
            double prob = 1.0;
            for (int i = 0, r = s; i < N_OUT; ++i, r /= N_VOCAB) {
                prob *= target(out)[r % N_VOCAB].p;
                out.push_back(r % N_VOCAB);
            }
            const auto it = count.find(out);
            const int  n  = it == count.end() ? 0 : it->second;
            if (prob <= 0.0) {
                assert(n == 0);
                continue;
            }
            chi2 += (n - N*prob)*(n - N*prob)/(N*prob);
            dof++;
        }
        const double z = (chi2 - dof)/std::sqrt(2.0*dof);
        printf("seed %u: chi2 %.1f with %d degrees of freedom (%.1f sigma), accepted %.4f per block, %.4f per token\n", seed, chi2, dof, z, n_block/N, n_token/N);
        assert(z < 5.0);
        assert(n_block >= n_token*0.995);
    }
    return 0;
}

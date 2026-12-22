// common_top_k must give the entries of a full sort

#include "sampling.h"

#include "ggml.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(1);

    std::vector<llama_token_data> res;

    for (int32_t n : { 1, 19, 20, 21, 63, 64, 65, 200, 4096, 248320 }) {
        for (int32_t k : { 1, 2, 20, 64, 128 }) {
            for (int mode = 0; mode < 5; ++mode) {
                std::normal_distribution<float> dist(0.0f, 3.0f);
                std::vector<float> logits(n);
                for (int32_t i = 0; i < n; ++i) {
                    switch (mode) {
                        case 0: logits[i] = dist(rng); break;
                        case 1: logits[i] = std::round(dist(rng)); break; // many equal values
                        case 2: logits[i] = (float) i; break;             // every entry is a new best
                        case 3: logits[i] = -(float) i; break;
                        case 4: logits[i] = i % 7 ? -INFINITY : dist(rng); break;
                    }
                }

                std::vector<llama_token_data> ref(n);
                for (int32_t i = 0; i < n; ++i) {
                    ref[i] = { i, logits[i], 0.0f };
                }
                std::stable_sort(ref.begin(), ref.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
                ref.resize(std::min(n, k));

                common_top_k(logits.data(), n, k, res);

                assert(res.size() == ref.size());
                for (size_t i = 0; i < ref.size(); ++i) {
                    assert(res[i].id == ref[i].id && res[i].logit == ref[i].logit);
                }
            }
        }
    }

    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> logits(248320);
    for (auto & x : logits) {
        x = dist(rng);
    }

    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < 200; ++i) {
        common_top_k(logits.data(), (int32_t) logits.size(), 20, res);
    }
    printf("OK, %.1f us for 20 of %zu\n", (ggml_time_us() - t0)/200.0, logits.size());

    return 0;
}

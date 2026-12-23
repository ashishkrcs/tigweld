#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// which experts will a layer select: the predicted router logits plus the errors that the prediction made at the last tokens,
// most of all at the tokens with a similar prediction
struct ggml_cpu_moe_next {
    static constexpr int   n_dim    = 64;      // of a key: the prediction, folded with random signs
    static constexpr int   max_best = 32;
    static constexpr float key_one  = 8192.0f; // the length of a key
    static constexpr float err_one  = 32.0f;   // the scale of the errors
    static constexpr float half     = 16.0f;   // half-life of the mean error, in tokens

    struct layer {
        std::vector<int16_t> keys;   // [n_max][n_dim]
        std::vector<int8_t>  errors; // [n_max][n_expert]
        std::vector<float>   mean;   // [n_dim] of the folded predictions
        std::vector<float>   sum;    // [n_expert] of the errors, with decay
        float   weight = 0.0f;       // of the sum
        int64_t n_seen = 0;
        // the last prediction, until the router of the layer has run
        std::vector<int16_t> new_keys; // [n_rows][n_dim]
        std::vector<float>   new_base; // [n_rows][n_expert] with the mean error, a token selects the experts above 0
        std::vector<float>   new_mean; // [n_expert] the mean error in it
        int n_new = 0;
    };

    struct top {
        float   v[max_best] = {};
        int32_t i[max_best] = {};
        int     n = 0;
    };

    const int n_expert;
    const int n_used;
    const int n_max; // tokens in the memory of a layer

    std::vector<layer>   layers;
    std::vector<float>   sign;  // [n_expert]
    std::vector<float>   out;   // [n_expert]
    std::vector<float>   score; // [n_expert]
    std::vector<int32_t> dots;  // [n_max]

    ggml_cpu_moe_next(int n_layer, int n_expert, int n_used, int n_max) : n_expert(n_expert), n_used(n_used), n_max(n_max),
            layers(n_layer), sign(n_expert), out(n_expert), score(n_expert), dots(n_max) {
        for (int e = 0; e < n_expert; ++e) {
            sign[e] = ((uint32_t) e*2654435769u >> 31) != 0 ? 1.0f : -1.0f;
        }
        for (layer & l : layers) {
            l.keys.assign((size_t) n_max*n_dim, 0);
            l.errors.assign((size_t) n_max*n_expert, 0);
            l.mean.assign(n_dim, 0.0f);
            l.sum.assign(n_expert, 0.0f);
            l.new_mean.assign(n_expert, 0.0f);
        }
    }

    // the k largest values, largest first
    static void find_top(const float * x, int n, int k, top & t) {
        t.n = 0;
        const auto put = [&](float v, int i) {
            int j = t.n < k ? t.n++ : k - 1;
            for (; j > 0 && t.v[j - 1] < v; --j) {
                t.v[j] = t.v[j - 1];
                t.i[j] = t.i[j - 1];
            }
            t.v[j] = v;
            t.i[j] = i;
        };
        int i = 0;
        for (; i < n && t.n < k; ++i) {
            put(x[i], i);
        }
#if defined(__AVX2__)
        for (; i + 8 <= n; i += 8) {
            int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(t.v[k - 1]), _CMP_GT_OQ));
            for (; m != 0; m &= m - 1) {
                const int j = i + __builtin_ctz(m);
                if (x[j] > t.v[k - 1]) {
                    put(x[j], j);
                }
            }
        }
#endif
        for (; i < n; ++i) {
            if (x[i] > t.v[k - 1]) {
                put(x[i], i);
            }
        }
    }

    // the middle between the last expert that a token selects and the next one
    float cut(const float * logits) const {
        top t;
        find_top(logits, n_expert, n_used + 1, t);
        return 0.5f*(t.v[n_used - 1] + t.v[n_used]);
    }

    // logits + offset: [n_rows][n_expert] the prediction for the layer. the result is the n_best most likely experts with skip[e] == 0, best first
    int predict(int il, const float * logits, const float * offset, int n_rows, const uint8_t * skip, int32_t * best, int n_best) {
        layer & l = layers[il];
        l.n_new = n_rows;
        l.new_keys.resize((size_t) n_rows*n_dim);
        l.new_base.resize((size_t) n_rows*n_expert);
        const float mean_scale = 1.0f/(l.weight + 8.0f);
        for (int e = 0; e < n_expert; ++e) {
            l.new_mean[e] = l.sum[e]*mean_scale;
            score[e]      = -INFINITY;
        }
        for (int ir = 0; ir < n_rows; ++ir) {
            const float * y    = logits + (size_t) ir*n_expert;
            float       * base = &l.new_base[(size_t) ir*n_expert];
            int16_t     * key  = &l.new_keys[(size_t) ir*n_dim];
            for (int e = 0; e < n_expert; ++e) {
                out[e] = y[e] + offset[e];
            }

            float fold[n_dim] = { 0.0f };
            for (int e0 = 0; e0 < n_expert; e0 += n_dim) {
                for (int i = 0; i < std::min(n_dim, n_expert - e0); ++i) {
                    fold[i] += out[e0 + i]*sign[e0 + i];
                }
            }
            const float rate = 1.0f/std::min<int64_t>(l.n_seen + ir + 1, 1024);
            float len = 1e-9f;
            for (int i = 0; i < n_dim; ++i) {
                l.mean[i] += rate*(fold[i] - l.mean[i]);
                fold[i]   -= l.mean[i];
                len       += fold[i]*fold[i];
            }
            const float to_key = key_one/std::sqrt(len);
            for (int i = 0; i < n_dim; ++i) {
                key[i] = (int16_t) (fold[i]*to_key);
            }

            const float c = cut(out.data());
            for (int e = 0; e < n_expert; ++e) {
                base[e] = out[e] - c + l.new_mean[e];
                out[e]  = base[e];
            }

            const int n = (int) std::min<int64_t>(l.n_seen, n_max);
            int32_t dot_max = 0;
            for (int j = 0; j < n; ++j) {
                const int16_t * k = &l.keys[(size_t) j*n_dim];
                int32_t d = 0;
                for (int i = 0; i < n_dim; ++i) {
                    d += (int32_t) k[i]*key[i];
                }
                dots[j] = d;
                dot_max = std::max(dot_max, d);
            }
            // the weight of a token is the 16th power of the cosine, the tokens with less than a tenth of the largest weight are left out
            const int32_t dot_min = std::max(1, (int32_t) (dot_max*0.866f));
            const auto weight = [](int32_t d) {
                float w = d*(1.0f/(key_one*key_one));
                w *= w;
                w *= w;
                w *= w;
                return w*w;
            };
            float total = 0.03f;
            for (int j = 0; j < n; ++j) {
                total += dots[j] >= dot_min ? weight(dots[j]) : 0.0f;
            }
            for (int j = 0; j < n; ++j) {
                if (dots[j] >= dot_min) {
                    const float    w   = weight(dots[j])/(total*err_one);
                    const int8_t * err = &l.errors[(size_t) j*n_expert];
                    for (int e = 0; e < n_expert; ++e) {
                        out[e] += w*err[e];
                    }
                }
            }
            for (int e = 0; e < n_expert; ++e) {
                score[e] = std::max(score[e], out[e]);
            }
        }
        for (int e = 0; e < n_expert; ++e) {
            score[e] = skip[e] != 0 ? -INFINITY : score[e];
        }
        top t;
        find_top(score.data(), n_expert, std::min(n_best, max_best), t);
        int n = 0;
        for (; n < t.n && t.v[n] > -INFINITY; ++n) {
            best[n] = t.i[n];
        }
        return n;
    }

    // logits: [n_rows][n_expert] of the router of the layer, for the tokens of the last prediction
    void learn(int il, const float * logits, int n_rows) {
        layer & l = layers[il];
        if (l.n_new != n_rows) {
            return;
        }
        l.n_new = 0;
        const float decay = std::exp2(-1.0f/half);
        for (int ir = 0; ir < n_rows; ++ir) {
            const float * y    = logits + (size_t) ir*n_expert;
            const float * base = &l.new_base[(size_t) ir*n_expert];
            const float   c    = cut(y);
            const size_t  j    = l.n_seen++ % n_max;
            int8_t      * err  = &l.errors[j*n_expert];
            std::copy_n(&l.new_keys[(size_t) ir*n_dim], n_dim, &l.keys[j*n_dim]);
            for (int e = 0; e < n_expert; ++e) {
                const float d = y[e] - c - base[e];
                err[e]   = (int8_t) std::max(-127.0f, std::min(127.0f, d*err_one));
                l.sum[e] = l.sum[e]*decay + d + l.new_mean[e];
            }
            l.weight = l.weight*decay + 1.0f;
        }
    }
};

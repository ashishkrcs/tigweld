#include "llama-split-head.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>

static constexpr int N_EMBD = GGML_SPLIT_HEAD_EMBD;
static constexpr int N_DIRS = GGML_SPLIT_HEAD_DIRS;

static void rotate(const std::vector<uint32_t> & sign, float * x) {
    for (int i = 0; i < N_EMBD; ++i) {
        x[i] = sign[i/32] >> (i%32) & 1 ? -x[i] : x[i];
    }
    for (int h = 1; h < N_EMBD; h *= 2) {
        for (int i = 0; i < N_EMBD; i += 2*h) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float scale = 1.0f/sqrtf(N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) {
        x[i] *= scale;
    }
}

template <typename F>
static void split_rows(int64_t n_vocab, const F & encode) {
    const int n_threads = std::max(1u, std::thread::hardware_concurrency()/2);
    std::vector<std::thread> threads;
    for (int t = 1; t < n_threads; ++t) {
        threads.emplace_back(encode, n_vocab*t/n_threads, n_vocab*(t + 1)/n_threads);
    }
    encode(0, n_vocab/n_threads);
    for (auto & t : threads) {
        t.join();
    }
}

// shares: [n_vocab][N_DIRS] in units of g1
static void scale_shares(llama_split_head_copy & res, const std::vector<float> & shares, int64_t n_vocab, int64_t n_embd) {
    for (int k = 0; k < N_DIRS; ++k) {
        float top = 0.0f;
        for (int64_t i = 0; i < n_vocab; ++i) {
            top = std::max(top, fabsf(shares[i*N_DIRS + k]));
        }
        const float scale = top > 0.0f ? top/127.0f : 1.0f;
        for (int64_t i = 0; i < n_vocab; ++i) {
            res.row[i].dir[k] = (int8_t) lroundf(shares[i*N_DIRS + k]/scale);
        }
        res.dir_scale[k] = scale;
        for (int j = 0; j < n_embd; ++j) {
            res.dirs[k*n_embd + j] *= scale;
        }
    }
}

llama_split_head_copy llama_split_head_encode(const void * rows, ggml_type type, int64_t n_vocab, const float * dirs) {
    constexpr int n_words = N_EMBD/32;

    llama_split_head_copy res;
    res.sign.resize(n_words);
    std::mt19937 rng(1);
    for (uint32_t & w : res.sign) {
        w = rng();
    }
    res.dirs.assign(dirs, dirs + N_DIRS*N_EMBD);
    for (int k = 0; k < N_DIRS; ++k) {
        rotate(res.sign, &res.dirs[k*N_EMBD]);
    }
    res.plane1.resize(n_vocab*n_words);
    res.plane2.resize(n_vocab*n_words);
    res.row   .resize(n_vocab);

    const auto   to_float = ggml_get_type_traits(type)->to_float;
    const size_t row_size = ggml_row_size(type, N_EMBD);

    std::vector<float> shares(n_vocab*N_DIRS); // in units of g1

    const auto encode = [&](const int64_t i0, const int64_t i1) {
        std::vector<float> x(N_EMBD);
        for (int64_t i = i0; i < i1; ++i) {
            to_float((const char *) rows + i*row_size, x.data(), N_EMBD);
            rotate(res.sign, x.data());
            float * share = &shares[i*N_DIRS];
            for (int k = 0; k < N_DIRS; ++k) {
                const float * d = &res.dirs[k*N_EMBD];
                float sum = 0.0f;
                for (int j = 0; j < N_EMBD; ++j) {
                    sum += d[j]*x[j];
                }
                share[k] = sum;
            }
            for (int k = 0; k < N_DIRS; ++k) {
                const float * d = &res.dirs[k*N_EMBD];
                const float   s = share[k];
                for (int j = 0; j < N_EMBD; ++j) {
                    x[j] -= s*d[j];
                }
            }
            double xx = 0.0;
            for (int j = 0; j < N_EMBD; ++j) {
                xx += (double) x[j]*x[j];
            }
            // the values are close to a normal distribution, this is half the step of its best quantizer with 2 bits
            const float big = 2.0f*0.498f*(float) sqrt(xx/N_EMBD);

            double x1 = 0.0;
            double x2 = 0.0;
            double n2 = 0.0;
            for (int w = 0; w < n_words; ++w) {
                uint32_t p1 = 0;
                uint32_t p2 = 0;
                for (int j = 0; j < 32; ++j) {
                    const float v     = x[32*w + j];
                    const bool  pos   = v >= 0.0f;
                    const bool  large = fabsf(v) > big;
                    const int   bit   = j%4*8 + j/4;
                    p1 |= (uint32_t) pos            << bit;
                    p2 |= (uint32_t) (pos == large) << bit;
                    x1 += fabsf(v);
                    x2 += fabsf(v)*(large ? 3.0f : 1.0f);
                    n2 += large ? 9.0f : 1.0f;
                }
                res.plane1[i*n_words + w] = p1;
                res.plane2[i*n_words + w] = p2;
            }
            // the scale that makes the error orthogonal to the row
            ggml_split_head_row & r = res.row[i];
            const double g1 = x1 > 0.0 ? xx/x1 : 1.0;
            const double g2 = x2 > 0.0 ? xx/x2 : 1.0;
            r.g1 = g1;
            r.g2 = g2;
            r.e1 = sqrt(std::max(0.0, g1*g1*N_EMBD - xx)/N_EMBD);
            r.e2 = sqrt(std::max(0.0, g2*g2*n2     - xx)/N_EMBD);
            for (int k = 0; k < N_DIRS; ++k) {
                share[k] /= r.g1;
            }
        }
    };

    split_rows(n_vocab, encode);

    scale_shares(res, shares, n_vocab, N_EMBD);

    return res;
}

llama_split_head_copy llama_split_head_encode_wide(const void * rows, ggml_type type, int64_t n_vocab, int64_t n_embd, const float * dirs) {
    const int64_t n_words = n_embd/32;
    const int64_t n_part  = n_embd/512;

    llama_split_head_copy res;
    res.sign.resize(n_words);
    std::mt19937 rng(1);
    for (uint32_t & w : res.sign) {
        w = rng();
    }
    res.dirs.assign(dirs, dirs + N_DIRS*n_embd);
    res.plane1.resize(n_vocab*n_words);
    res.row   .resize(n_vocab);

    const auto   to_float = ggml_get_type_traits(type)->to_float;
    const size_t row_size = ggml_row_size(type, n_embd);

    std::vector<float> shares(n_vocab*N_DIRS);

    split_rows(n_vocab, [&](const int64_t i0, const int64_t i1) {
        std::vector<float> x(n_embd);
        std::vector<float> r(n_embd);
        for (int64_t i = i0; i < i1; ++i) {
            to_float((const char *) rows + i*row_size, x.data(), n_embd);
            float * share = &shares[i*N_DIRS];
            for (int k = 0; k < N_DIRS; ++k) {
                const float * d = &dirs[k*n_embd];
                float sum = 0.0f;
                for (int64_t j = 0; j < n_embd; ++j) {
                    sum += d[j]*x[j];
                }
                share[k] = sum;
            }
            for (int k = 0; k < N_DIRS; ++k) {
                const float * d = &dirs[k*n_embd];
                for (int64_t j = 0; j < n_embd; ++j) {
                    x[j] -= share[k]*d[j];
                }
            }
            for (int64_t j = 0; j < n_embd; ++j) {
                const int64_t p = j%n_part*512 + j/n_part;
                r[p] = res.sign[p/32] >> (p%32) & 1 ? -x[j] : x[j];
            }
            for (int64_t p = 0; p < n_part; ++p) {
                float * v = &r[p*512];
                for (int h = 1; h < 512; h *= 2) {
                    for (int a = 0; a < 512; a += 2*h) {
                        for (int j = a; j < a + h; ++j) {
                            const float v0 = v[j];
                            const float v1 = v[j + h];
                            v[j]     = v0 + v1;
                            v[j + h] = v0 - v1;
                        }
                    }
                }
            }
            double xx = 0.0;
            double x1 = 0.0;
            const float scale = 1.0f/sqrtf(512.0f);
            for (int64_t w = 0; w < n_words; ++w) {
                uint32_t p1 = 0;
                for (int j = 0; j < 32; ++j) {
                    const float v = r[32*w + j]*scale;
                    p1 |= (uint32_t) (v >= 0.0f) << (j%4*8 + j/4);
                    xx += (double) v*v;
                    x1 += fabsf(v);
                }
                res.plane1[i*n_words + w] = p1;
            }
            ggml_split_head_row & out = res.row[i];
            const double g1 = x1 > 0.0 ? xx/x1 : 1.0;
            out.g1 = g1;
            out.g2 = 0.0f;
            out.e1 = sqrt(std::max(0.0, g1*g1*n_embd - xx)/n_embd);
            out.e2 = 0.0f;
            for (int k = 0; k < N_DIRS; ++k) {
                share[k] /= out.g1;
            }
        }
    });
    scale_shares(res, shares, n_vocab, n_embd);

    return res;
}

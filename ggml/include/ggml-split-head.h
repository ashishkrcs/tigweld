#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// The logits of a few states when the output matrix is in pinned host memory. The device has the exact rows of a short list of tokens and a coarse copy of all rows.
// The k-th best token of the list is a threshold. The coarse copy shows which other tokens can be above it, only their exact rows are read from the host.

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_SPLIT_HEAD_EMBD 2048
#define GGML_SPLIT_HEAD_DIRS 16
#define GGML_SPLIT_HEAD_ROWS 8     // max. number of states
#define GGML_SPLIT_HEAD_CAND 65536 // max. number of exact rows that are read from the host

// Row w of the matrix is about g1*(sum of dir[k]*dirs[k] + sum of +-1 per value) in the rotated space, with both planes g1*(sum of dir[k]*dirs[k]) + g2*(+-1 or +-3 per value).
// The error in the logit is close to a normal distribution, sigma is e1 or e2 times the length of the rest of the state.
struct ggml_split_head_row {
    float  g1;
    float  e1;
    float  g2;
    float  e2;
    int8_t dir[GGML_SPLIT_HEAD_DIRS];
};

struct ggml_split_head {
    int64_t n_embd; // GGML_SPLIT_HEAD_EMBD, or a larger multiple of 512: then there is only plane1, see below
    int64_t n_vocab;
    int64_t n_list;

    const void * rows;       // all exact rows, pinned host memory. Q6_K [n_vocab], or Q3_K or IQ4_XS for a larger n_embd
    int64_t      row_stride; // in bytes
    int32_t      type;       // of the rows

    // device memory
    const int32_t  * ids;    // [n_list] tokens with an exact row on the device
    const uint32_t * listed; // [(n_vocab + 31)/32] a bit for each token of the list
    const uint32_t * sign;   // [n_embd/32] the rotation: a set bit changes the sign of the value, then a Hadamard transform
    const float    * dirs;   // [GGML_SPLIT_HEAD_DIRS][n_embd] orthogonal directions in the rotated space times their scale
    const uint32_t * plane1; // [n_vocab][n_embd/32] bit j%4*8 + j/4 is set for a positive value j of 32
    const uint32_t * plane2; // [n_vocab][n_embd/32] set if the value is 3 or -1
    const struct ggml_split_head_row * row; // [n_vocab]

    float dir_scale[GGML_SPLIT_HEAD_DIRS];
    float margin; // in sigma

    // logit = cap*tanh(scale*value/cap). 0: no scale, no cap
    float scale;
    float cap;
    float cut; // tokens whose logit is not within cut of the best one can be missing. 0: off
               // with k = 0 all tokens within cut of the best one are there
};

// The layout for a larger n_embd: dirs are not rotated. Value i of the rest goes to the place (i%n)*512 + i/n with n = n_embd/512, then the signs change,
// and each part of 512 values gets a Hadamard transform of its own. A row has 1 bit per value, all rows that can be above the threshold are read from the host.

struct ggml_split_head_logit {
    int32_t id;
    float   logit;
};

// logits: F32 [n_list, n], x: F32 [n_embd, n] the states
// out: pinned host memory [n][cap], gets at least the k best logits of each state in no order, the caller sets the unused ids to -1
// k = 0: gets all logits within head->cut of the best one, if there are less than cap
// n_cand: pinned host memory, the number of rows that were read from the host. The result is only valid if it is not above GGML_SPLIT_HEAD_CAND
// async on the stream of the backend, false if it is not possible
typedef bool (*ggml_backend_split_head_t)(ggml_backend_t backend, const struct ggml_split_head * head, const struct ggml_tensor * logits, const struct ggml_tensor * x,
        int k, int cap, struct ggml_split_head_logit * out, int32_t * n_cand);

#ifdef __cplusplus
}
#endif

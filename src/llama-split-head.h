#pragma once

#include "ggml-split-head.h"

#include <cstdint>
#include <vector>

// the coarse copy of the rows of an output matrix, see ggml-split-head.h
struct llama_split_head_copy {
    std::vector<uint32_t>            sign;
    std::vector<float>               dirs;
    std::vector<uint32_t>            plane1;
    std::vector<uint32_t>            plane2;
    std::vector<ggml_split_head_row> row;
    float                            dir_scale[GGML_SPLIT_HEAD_DIRS];
};

// rows: [n_vocab] rows of GGML_SPLIT_HEAD_EMBD values
// dirs: [GGML_SPLIT_HEAD_DIRS][GGML_SPLIT_HEAD_EMBD] orthogonal directions of length 1, the ones with the most energy of the states
llama_split_head_copy llama_split_head_encode(const void * rows, ggml_type type, int64_t n_vocab, const float * dirs);

// the same for a larger n_embd that is a multiple of 512, plane2 stays empty
llama_split_head_copy llama_split_head_encode_wide(const void * rows, ggml_type type, int64_t n_vocab, int64_t n_embd, const float * dirs);

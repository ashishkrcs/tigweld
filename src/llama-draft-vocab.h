#pragma once

#include "llama.h"

#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-split-head.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// a list of token ids for the head of a draft context, so that a draft reads only their rows of the output matrix
// the target model checks each draft token, so a token that is missing costs a draft but does not change the output
// TIGWELD_DRAFT_VOCAB:      file with i32 token ids, the most used ones first
// TIGWELD_DRAFT_VOCAB_N:    number of tokens that stay in the list
// TIGWELD_DRAFT_VOCAB_SEEN: number of tokens that are replaced by the ones that the context reads
//
// TIGWELD_SPLIT_HEAD: file with the directions for llama_split_head_encode
// the output matrix can stay in host memory then (-ot "^output\.weight$=CPU"), the target context also uses the list, see ggml-split-head.h
// TIGWELD_SPLIT_HEAD_MARGIN: in sigma, 6 or 4 (n_embd > 2048, 1 bit per value)
// TIGWELD_SPLIT_HEAD_CUT:    tokens can be missing if their logit is this much below the best one, 0 (off)
class llama_draft_vocab {
public:
    // nullptr if there is no list or the output matrix cannot be read by rows
    // split: only for an output matrix in host memory, with the coarse copy of its rows on the device
    static std::shared_ptr<llama_draft_vocab> create(const llama_model & model, bool split);

    bool has_new(const llama_token * tokens, size_t n) const;

    // add tokens and write the changes to the device, no graph of the contexts may run
    void see(const llama_token * tokens, size_t n);

    ggml_tensor * get_ids()  const { return ids; }  // I32 [n]
    ggml_tensor * get_rows() const { return rows; } // [n_embd, n], nullptr if the output matrix is on the device

    const ggml_split_head & get_split() const { return split; }

    const std::vector<llama_token> & get_list() const { return list; }

private:
    bool create_split(const llama_model & model, const char * path_dirs, ggml_backend_buffer_type_t buft);

    const ggml_tensor *     output = nullptr;
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_context_ptr        ctx_split;
    ggml_backend_buffer_ptr buf_split;
    ggml_tensor *           ids    = nullptr;
    ggml_tensor *           rows   = nullptr;
    ggml_tensor *           listed = nullptr; // I32, a bit per token
    ggml_split_head         split  = {};
    ggml_backend_buffer_ptr buf_rows;         // pinned copy of the output matrix

    const ggml_backend_cuda_tiles_i * tiles = nullptr; // rows is in tiles, see TIGWELD_TILES

    std::vector<llama_token> list;
    std::vector<uint32_t>    has;    // a bit per token of the vocabulary
    std::vector<char>        staging;
    std::vector<char>        staging_tiles;
    size_t n_fixed = 0;
    size_t next    = 0;              // the entry that the next new token replaces

    bool in_list(llama_token id) const { return has[id/32] >> (id%32) & 1; }
    bool is_new (llama_token id) const { return id >= 0 && id < output->ne[1] && !in_list(id); }
    void upload(size_t first, size_t last);
};

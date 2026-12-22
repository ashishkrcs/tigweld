#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// a list of token ids for the head of a draft context, so that a draft reads only their rows of the output matrix
// the target model checks each draft token, so a token that is missing costs a draft but does not change the output
// TIGWELD_DRAFT_VOCAB:      file with i32 token ids, the most used ones first
// TIGWELD_DRAFT_VOCAB_N:    number of tokens that stay in the list
// TIGWELD_DRAFT_VOCAB_SEEN: number of tokens that are replaced by the ones that the context reads
class llama_draft_vocab {
public:
    // nullptr if there is no list or the output matrix cannot be read by rows
    static std::unique_ptr<llama_draft_vocab> create(const llama_model & model);

    // add tokens and write the changes to the device, no graph of the context may run
    void see(const llama_token * tokens, size_t n);

    ggml_tensor * get_ids() const { return ids; } // I32 [n]

private:
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           ids = nullptr;

    std::vector<llama_token> list;
    std::vector<bool>        has;    // per token of the vocabulary
    size_t n_fixed = 0;
    size_t next    = 0;              // the entry that the next new token replaces
};

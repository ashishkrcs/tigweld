#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// takes one direction out of each attention and FFN output, inside the norm that follows it
// same result as a rank 1 LoRA of the form -v*(v^T W) on the output matrices, but there is no extra matmul
// TIGWELD_ABLATE:       GGUF file with blk.N.{attn_output,ffn_down}.weight.lora_b, only the directions are read
// TIGWELD_ABLATE_SCALE: 1 takes all of it out (default)
class llama_ablate {
public:
    // nullptr if it is off
    static std::unique_ptr<llama_ablate> create(const llama_model & model);

    ggml_tensor * norm(ggml_context * ctx, ggml_tensor * cur, float eps, int il, bool ffn) const;

    // of the directions and the scale: K and V that were made with others are not for this model
    uint64_t get_id() const { return id; }

private:
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    std::vector<ggml_tensor *> dirs; // attention and FFN of each layer

    float    scale = 1.0f;
    uint64_t id    = 14695981039346656037ull;
};

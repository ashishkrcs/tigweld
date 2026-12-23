#pragma once

// Checks of tensors for the matchers of the fused kernels

#include "ggml.h"

#include <array>
#include <cstdint>

static inline bool is_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

// t is a view of all the data of src
static inline bool is_view_of(const ggml_tensor * t, const ggml_tensor * src) {
    return t == src || (t->view_src == src && t->view_offs == 0 && ggml_nelements(t) == ggml_nelements(src) && ggml_is_contiguous(t) && t->type == src->type);
}

// t has the values of src from value offs on, with this shape and these strides (in values)
static inline bool is_part_of(const ggml_tensor * t, const ggml_tensor * src, const int64_t offs, const std::array<int64_t, 4> & ne, const std::array<int64_t, 3> & stride) {
    const auto root = [](const ggml_tensor * v) { return v->view_src != nullptr ? v->view_src : v; };
    if (!is_f32(t) || root(t) != root(src) || t->view_offs != src->view_offs + offs*sizeof(float)) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (t->ne[d] != ne[d] || (d > 0 && ne[d] > 1 && t->nb[d] != stride[d - 1]*sizeof(float))) {
            return false;
        }
    }
    return true;
}

static inline bool is_i32(const ggml_tensor * t, const int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_I32 && t->nb[0] == sizeof(int32_t) && t->ne[0] == n && ggml_nelements(t) == n;
}

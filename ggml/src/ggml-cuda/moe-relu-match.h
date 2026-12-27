#pragma once

// Finds the nodes of the experts of a MoE layer that one operation can compute. No CUDA in here, so that tests can use it without a card.

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-moe-rows.h"
#include "no-memory.h"

#include <algorithm>
#include <vector>

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static inline bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// the experts without a gate: up, relu(c*tanh(x/c))^2 or relu(x)^2, down and the weighted sum
struct ggml_cuda_moe_relu_match {
    const ggml_tensor * up;
    ggml_tensor *       act;   // the last node of the activation
    const ggml_tensor * down;
    float               clamp; // c, or 0
    int                 node_count;
    ggml_cuda_moe_weighted_reduction_match sum;
};

// no checks of the data pointers: the ids of up and down can be two tensors with the same shape
static inline bool ggml_cuda_match_moe_relu(const ggml_cgraph * cgraph, const int i, ggml_cuda_moe_relu_match & m) {
    m.up = cgraph->nodes[i];
    if (m.up->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    ggml_op ops[31];
    int n = 0;
    const auto next = [&](const ggml_op op) -> ggml_tensor * {
        const ggml_tensor * prev = cgraph->nodes[i + n];
        if (i + n + 1 >= cgraph->n_nodes) {
            return nullptr;
        }
        ggml_tensor * node = cgraph->nodes[i + n + 1];
        if (node->op != op || (op == GGML_OP_MUL_MAT_ID ? node->src[1] : node->src[0]) != prev) {
            return nullptr;
        }
        ops[++n] = op;
        return node;
    };
    ops[0] = GGML_OP_MUL_MAT_ID;

    m.clamp = 0.0f;
    if (const ggml_tensor * scale = next(GGML_OP_SCALE)) {
        const ggml_tensor * tanh  = next(GGML_OP_UNARY);
        const ggml_tensor * back  = tanh != nullptr && ggml_get_unary_op(tanh) == GGML_UNARY_OP_TANH ? next(GGML_OP_SCALE) : nullptr;
        if (back == nullptr || ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(back, 1) != 0.0f) {
            return false;
        }
        m.clamp = ggml_get_op_params_f32(back, 0);
        if (!(m.clamp > 0.0f) || ggml_get_op_params_f32(scale, 0) != 1.0f/m.clamp) {
            return false;
        }
    }
    const ggml_tensor * relu = next(GGML_OP_UNARY);
    if (relu == nullptr || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) {
        return false;
    }
    m.act = next(GGML_OP_SQR);
    if (m.act == nullptr) {
        return false;
    }
    m.down = next(GGML_OP_MUL_MAT_ID);
    if (m.down == nullptr || i + n + 1 >= cgraph->n_nodes) {
        return false;
    }
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + n + 1, m.sum) || m.sum.experts != m.down || m.sum.expert_scale != nullptr) {
        return false;
    }
    if (n + 1 + m.sum.node_count > 31) {
        return false;
    }
    for (int k = 0; k < m.sum.node_count; ++k) {
        ops[n + 1 + k] = cgraph->nodes[i + n + 1 + k]->op;
    }
    n += 1 + m.sum.node_count;
    m.node_count = n;
    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return false;
    }

    const ggml_tensor * m_up   = m.up->src[0];
    const ggml_tensor * m_down = m.down->src[0];
    const ggml_tensor * x      = m.up->src[1];
    const ggml_tensor * ids    = m.up->src[2];
    const ggml_tensor * dst    = m.sum.dst;
    const bool same_ids = m.down->src[2] == ids || (ggml_are_same_shape(m.down->src[2], ids) && ggml_are_same_stride(m.down->src[2], ids));
    if (!same_ids || ggml_get_src_scale(m.up, 0) || ggml_get_src_scale(m.down, 0) || m.up->type != GGML_TYPE_F32 || m.down->type != GGML_TYPE_F32 ||
            x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[1] != 1 || x->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const auto dense_rows = [](const ggml_tensor * t) {
        return t->nb[0] == ggml_type_size(t->type) && t->nb[1] == ggml_row_size(t->type, t->ne[0]) && t->nb[2] >= t->ne[1]*t->nb[1] && t->ne[3] == 1;
    };
    return dense_rows(m_up) && dense_rows(m_down) && m_down->ne[0] == m_up->ne[1] && m_down->ne[1] == m_up->ne[0];
}

// the nodes of the experts between their inputs and their sum get no memory. The hidden units have a scratch at the node of the activation, they are computed in parts if it is too small for all rows
// mem: ggml_cuda_moe_relu_pp_mem, supported: true if the kernel for the batch of a prompt can compute the match
template <typename M, typename F>
static void ggml_cuda_moe_relu_set_no_memory(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params, M && mem, F && supported) {
    const size_t part = ggml_cuda_no_memory_part();
    if (part == 0 || params->set_no_memory == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_relu_match m;
        if (!ggml_cuda_match_moe_relu(cgraph, i, m) || m.down->src[2] != m.up->src[2] || !ggml_moe_rows_promised(m.up->src[2]) || !supported(m)) {
            continue;
        }
        const ggml_tensor * w = m.up->src[0];
        const ggml_tensor * ids = m.up->src[2];
        const int64_t n_rows = ids->ne[0]*ids->ne[1];
        // the 8-bit rows of the input are there for all parts
        const size_t size = std::min<size_t>(mem(w->ne[0], w->ne[1], n_rows), mem(w->ne[0], 0, n_rows) + part);
        for (int k = i; k < i + m.node_count - 1; ++k) {
            if (cgraph->nodes[k]->view_src == nullptr) {
                params->set_no_memory(params->user_data, cgraph->nodes[k]);
            }
        }
        m.act->extra = params->add_scratch(params->user_data, size, cgraph->nodes[i], m.sum.dst);
        i += m.node_count - 1;
    }
}

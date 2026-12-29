#pragma once

// Finds the nodes of a NemoChonk block that a kernel of nemo.cuh replaces. No CUDA in here, so that tests can use it without a card.
// The model builder puts the nodes of a run next to each other if TIGWELD_NEMO_FUSE is set.

#include "ggml-impl.h"
#include "match-utils.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>

static constexpr int NEMO_EMBD    = 3072;
static constexpr int NEMO_HEADS   = 24;
static constexpr int NEMO_DIM     = 128; // of q and k
static constexpr int NEMO_VALUE   = 64;
static constexpr int NEMO_STEPS   = 3;   // of the delta net per token
static constexpr int NEMO_WINDOW  = 3;   // columns of the conv before the first token
static constexpr int NEMO_STREAMS = 3;
static constexpr int NEMO_LATENT  = 768;
static constexpr int NEMO_TOKENS  = 4;
static constexpr int NEMO_PEND    = 9;   // steps that can be replayed

static constexpr int NEMO_CHANNELS = NEMO_HEADS*(NEMO_DIM + NEMO_STEPS*(NEMO_DIM + NEMO_VALUE));

static inline bool nemo_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// nodes that compute one after the other, between them only views and nodes without rows
struct nemo_run {
    static constexpr int N = 96;

    const ggml_cgraph * graph;
    int     at;     // the next node to look at
    int     end;    // the last node of the run
    bool    ok     = true;
    int     n      = 0;
    int     n_outs = 0;
    int     idxs[N];
    ggml_op ops [N];
    int     outs[16];

    nemo_run(const ggml_cgraph * graph, const int i) : graph(graph), at(i), end(i) {}

    bool member(const ggml_tensor * t) const {
        t = t->view_src != nullptr && nemo_is_view(t) ? t->view_src : t;
        for (int k = 0; k < n; ++k) {
            if (graph->nodes[idxs[k]] == t) {
                return true;
            }
        }
        return false;
    }

    // the next node that computes
    const ggml_tensor * any() {
        for (; ok; ++at) {
            if (at >= graph->n_nodes || n == N) {
                ok = false;
                break;
            }
            const ggml_tensor * node = graph->nodes[at];
            const bool view = nemo_is_view(node);
            if (view ? !member(node) : ggml_is_empty(node)) {
                continue;
            }
            idxs[n] = at;
            ops [n] = node->op;
            ++n;
            if (view && ggml_is_empty(node)) {
                output(at); // its readers have nothing to do
            }
            if (!view) {
                end = at++;
                return node;
            }
        }
        return nullptr;
    }

    // it must have this op. out: other nodes may read the result
    const ggml_tensor * next(const ggml_op op, const bool out = false) {
        const ggml_tensor * node = any();
        if (node == nullptr || node->op != op) {
            ok = false;
            return nullptr;
        }
        if (out) {
            output(end);
        }
        return node;
    }

    void output(const int idx) {
        if (n_outs == (int) (sizeof(outs)/sizeof(outs[0]))) {
            ok = false;
            return;
        }
        outs[n_outs++] = idx;
    }

    // no node outside reads anything but the outputs
    bool closed() const {
        return ok && ggml_can_fuse_subgraph_ext(graph, idxs, n, ops, outs, n_outs);
    }

    // fn(node) for the nodes that only this run reads. The run must be closed
    template <typename F>
    void inner(F && fn) const {
        for (int k = 0; k < n; ++k) {
            ggml_tensor * node = graph->nodes[idxs[k]];
            if (node->view_src == nullptr && !nemo_is_view(node) && std::find(outs, outs + n_outs, idxs[k]) == outs + n_outs) {
                fn(node);
            }
        }
    }
};

static inline bool nemo_is(const ggml_tensor * t, const ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

// all values of t in rows of ne0
static inline bool nemo_rows(const ggml_tensor * t, const int64_t ne0, const int64_t n, const ggml_type type = GGML_TYPE_F32) {
    return t != nullptr && t->type == type && t->ne[0] == ne0 && ggml_nelements(t) == ne0*n && ggml_is_contiguous(t);
}

// t has the same values as src, only the shape can differ
static inline bool nemo_same(const ggml_tensor * t, const ggml_tensor * src) {
    return is_f32(t) && ggml_is_contiguous(t) && ggml_is_contiguous(src) && is_part_of(t, src, 0, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, { t->ne[0], t->ne[0]*t->ne[1], t->ne[0]*t->ne[1]*t->ne[2] }) &&
        ggml_nelements(t) == ggml_nelements(src);
}

static inline bool nemo_pad_is(const ggml_tensor * t, const std::array<int, 6> & pad) {
    for (int k = 0; k < 9; ++k) {
        if (ggml_get_op_params_i32(t, k) != (k < 6 ? pad[k] : 0)) {
            return false;
        }
    }
    return true;
}

//
// the recurrent layer between its matmuls
//

struct nemo_gdp_nodes {
    int end;
    const ggml_tensor * cur;
    const ggml_tensor * alpha;
    const ggml_tensor * beta;
    const ggml_tensor * x[3];
    const ggml_tensor * z;
    const ggml_tensor * conv;
    const ggml_tensor * dt;
    const ggml_tensor * a;
    const ggml_tensor * gamma;
    const ggml_tensor * state;
    const ggml_tensor * state_dst;
    const ggml_tensor * hist;
    const ggml_tensor * hist_dst;
    ggml_tensor *       out;
    float eps;
    float qk_scale;
    float out_eps;
    const ggml_tensor * qk;      // q and k of all tokens, allocated while x is in use
    const ggml_tensor * qkv;     // allocated while qk and v are in use
    const ggml_tensor * gates[2]; // results for alpha and beta if they are computed before the run, else null

    // replay, else null
    const ggml_tensor * cols;
    const ggml_tensor * cell;
    const ggml_tensor * n_rep;
    const ggml_tensor * pend[3];
    const ggml_tensor * pend_dst[4];
    int  n_pend;
    bool keep;
};

// no checks of the data pointers. line: the check that failed
static inline bool nemo_gdp_match(const ggml_cgraph * graph, const int i, nemo_gdp_nodes & m, int & line) {
    constexpr int64_t E = NEMO_EMBD;
    constexpr int64_t H = NEMO_HEADS;
    constexpr int64_t D = NEMO_DIM;
    constexpr int64_t V = NEMO_VALUE;
    constexpr int64_t R = NEMO_STEPS;
    constexpr int64_t W = NEMO_WINDOW;
    constexpr int64_t C = NEMO_CHANNELS;

    line = 0;
    const auto no = [&](const int at) {
        line = at;
        return false;
    };

    const ggml_op first = graph->nodes[i]->op;
    if ((first != GGML_OP_CONCAT || graph->nodes[i]->ne[0] != D*H*(1 + R)) && (first != GGML_OP_GET_ROWS || graph->nodes[i]->ne[0] != C)) {
        return false;
    }

    // all nodes up to the product behind the norm behind the delta net, the order of the first ones can differ
    nemo_run run(graph, i);
    const ggml_tensor * out    = nullptr;
    const ggml_tensor * cpy[6] = {};
    int n_nodes = 0;
    int n_cpy   = 0;
    for (int part = 0; out == nullptr;) {
        const ggml_tensor * t = run.any();
        if (t == nullptr || ++n_nodes > 40) {
            return no(__LINE__);
        }
        if (t->op == GGML_OP_CPY) {
            if (n_cpy == 6) {
                return no(__LINE__);
            }
            cpy[n_cpy++] = t;
            run.output(run.end);
        } else if (t->op == GGML_OP_GATED_DELTA_NET || (part == 1 && t->op == GGML_OP_RMS_NORM)) {
            ++part;
        } else if (part == 2 && t->op == GGML_OP_MUL) {
            out = t;
            run.output(run.end);
        }
    }
    m.end = run.end;

    // the node behind source s of t, null if it is not a new one of the run
    int n_found = 1 + n_cpy;
    const auto src = [&](const ggml_tensor * t, const int s, const ggml_op op) -> const ggml_tensor * {
        t = t != nullptr ? t->src[s] : nullptr;
        while (t != nullptr && nemo_is_view(t)) {
            t = t->src[0];
        }
        if (t == nullptr || t->op != op || !run.member(t)) {
            return nullptr;
        }
        ++n_found;
        return t;
    };
    const ggml_tensor * norm   = src(out,    0, GGML_OP_RMS_NORM);
    const ggml_tensor * gated  = src(norm,   0, GGML_OP_MUL);
    const ggml_tensor * attn   = src(gated,  0, GGML_OP_CONT);
    const ggml_tensor * z      = src(gated,  1, GGML_OP_UNARY);
    const ggml_tensor * gdn    = src(attn,   0, GGML_OP_GATED_DELTA_NET);
    const ggml_tensor * q_pad  = src(gdn,    0, GGML_OP_PAD);
    const ggml_tensor * q      = src(q_pad,  0, GGML_OP_SCALE);
    const ggml_tensor * q_norm = src(q,      0, GGML_OP_RMS_NORM);
    const ggml_tensor * k      = src(gdn,    1, GGML_OP_SCALE);
    const ggml_tensor * k_norm = src(k,      0, GGML_OP_RMS_NORM);
    const ggml_tensor * v_pad  = src(gdn,    2, GGML_OP_PAD);
    const ggml_tensor * mixed  = src(v_pad,  0, GGML_OP_UNARY);
    const ggml_tensor * conv   = src(mixed,  0, GGML_OP_SSM_CONV);
    const ggml_tensor * g_pad  = src(gdn,    3, GGML_OP_PAD);
    const ggml_tensor * g      = src(g_pad,  0, GGML_OP_MUL);
    const ggml_tensor * g_soft = src(g,      0, GGML_OP_UNARY);
    const ggml_tensor * g_dt   = src(g_soft, 0, GGML_OP_ADD);
    const ggml_tensor * b      = src(gdn,    4, GGML_OP_UNARY);
    const bool early = g_dt != nullptr && b != nullptr && g_dt->src[0]->op == GGML_OP_MUL_MAT && b->src[0]->op == GGML_OP_MUL_MAT && !run.member(g_dt->src[0]) && !run.member(b->src[0]);
    const ggml_tensor * alpha  = early ? g_dt->src[0] : src(g_dt, 0, GGML_OP_MUL_MAT);
    const ggml_tensor * beta   = early ? b->src[0]    : src(b,    0, GGML_OP_MUL_MAT);

    const bool replay = gdn != nullptr && gdn->src[6] != nullptr;
    const ggml_tensor * turned  = replay ? src(conv, 0, GGML_OP_CONT) : nullptr;
    const ggml_tensor * cat     = src(replay ? turned : conv, 0, GGML_OP_CONCAT);
    const ggml_tensor * win     = replay ? src(cat, 0, GGML_OP_GET_ROWS) : nullptr;
    const ggml_tensor * qkv     = src(cat, 1, GGML_OP_CONCAT);
    const ggml_tensor * qk      = src(qkv, 0, GGML_OP_CONCAT);
    const ggml_tensor * pend[3] = {};
    if (replay) {
        for (int j = 0; j < 3; ++j) {
            pend[j] = src(gdn, 6 + j, GGML_OP_GET_ROWS);
        }
    }
    if (n_found != n_nodes || n_cpy != (replay ? 6 : 2) || n_nodes != (replay ? 35 : 26) - (early ? 2 : 0)) {
        return no(__LINE__);
    }
    // the stores: the window, the state, then the pending k, v, gate and beta
    const ggml_tensor * stored[6] = { cat, gdn, k, v_pad, g_pad, b };
    const ggml_tensor * store [6] = {};
    for (int j = 0; j < n_cpy; ++j) {
        const ggml_tensor * t = cpy[j]->src[0];
        while (nemo_is_view(t)) {
            t = t->src[0];
        }
        for (int l = 0; l < n_cpy; ++l) {
            if (t == stored[l]) {
                store[l] = cpy[j];
            }
        }
    }
    for (int j = 0; j < n_cpy; ++j) {
        if (store[j] == nullptr) {
            return no(__LINE__);
        }
    }

    m.qk       = qk;
    m.qkv      = qkv;
    m.gates[0] = early ? alpha : nullptr;
    m.gates[1] = early ? beta  : nullptr;

    // gate and beta
    m.cur   = alpha->src[1];
    m.alpha = alpha->src[0];
    m.beta  = beta->src[0];
    m.dt    = g_dt->src[1];
    m.a     = g->src[1];
    const int64_t nt = m.cur->ne[1];
    if (!nemo_rows(m.cur, E, nt) || beta->src[1] != m.cur || !nemo_rows(m.alpha, E, H, GGML_TYPE_BF16) || !nemo_rows(m.beta, E, H*R, GGML_TYPE_BF16) || !nemo_rows(m.dt, H, 1) || !nemo_rows(m.a, H, 1) ||
            !nemo_rows(alpha, H, nt) || !nemo_rows(beta, H*R, nt) || g_dt->src[0] != alpha || !nemo_is(g_soft, GGML_UNARY_OP_SOFTPLUS) || g_soft->src[0] != g_dt || g->src[0] != g_soft || !nemo_is(b, GGML_UNARY_OP_SIGMOID) || b->src[0] != beta ||
            !nemo_same(g_pad->src[0], g) || !nemo_pad_is(g_pad, { 0, 0, 0, (int) R - 1, 0, 0 })) {
        return no(__LINE__);
    }

    // conv
    m.x[0] = qk->src[0];
    m.x[1] = qk->src[1];
    m.x[2] = qkv->src[1];
    m.conv = conv->src[1];
    m.hist_dst = store[0]->src[1];
    if (!nemo_rows(m.x[0], D*H, nt) || !nemo_rows(m.x[1], D*H*R, nt) || !nemo_rows(m.x[2], V*H*R, nt) || !nemo_rows(m.conv, W + 1, C) || qkv->src[0] != qk ||
            ggml_get_op_params_i32(qk, 0) != 0 || ggml_get_op_params_i32(qkv, 0) != 0 || !nemo_is(mixed, GGML_UNARY_OP_SILU) || mixed->src[0] != conv || !nemo_rows(mixed, C, nt)) {
        return no(__LINE__);
    }
    const ggml_tensor * moved = store[0]->src[0];
    if (replay) {
        const int64_t n_dst = moved->ne[1];
        m.hist = win->src[0];
        m.cols = win->src[1];
        m.keep = n_dst != W;
        const ggml_tensor * tr = turned->src[0];
        if (cat->src[0] != win || !nemo_same(cat->src[1], qkv) || ggml_get_op_params_i32(cat, 0) != 1 || !nemo_rows(cat, C, W + nt) || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat || conv->src[0] != turned ||
                (m.keep && n_dst != W + nt) || !is_part_of(moved, cat, (W + nt - n_dst)*C, { C, n_dst, 1, 1 }, { C }) || !is_i32(m.cols, W) ||
                !is_f32(m.hist) || m.hist->ne[0] != C || m.hist->ne[1] < n_dst || m.hist->ne[2]*m.hist->ne[3] != 1 || !ggml_is_contiguous(m.hist) ||
                !is_f32(m.hist_dst) || !ggml_are_same_shape(m.hist_dst, moved) || m.hist_dst->nb[1] != m.hist->nb[1]) {
            return no(__LINE__);
        }
    } else {
        const ggml_tensor * tr = cat->src[1];
        m.hist = cat->src[0];
        m.cols = nullptr;
        m.keep = false;
        if (tr->op != GGML_OP_TRANSPOSE || !nemo_same(tr->src[0], qkv) || tr->src[0]->ne[0] != C || ggml_get_op_params_i32(cat, 0) != 0 || !nemo_rows(cat, W + nt, C) || conv->src[0] != cat ||
                !is_part_of(moved, cat, nt, { W, C, 1, 1 }, { W + nt }) || !nemo_rows(m.hist, W, C) || !is_f32(m.hist_dst) || !ggml_is_contiguous(m.hist_dst) || ggml_nelements(m.hist_dst) != W*C) {
            return no(__LINE__);
        }
    }

    // q, k and v
    m.eps      = ggml_get_op_params_f32(q_norm, 0);
    m.qk_scale = ggml_get_op_params_f32(q, 0);
    if (!is_part_of(q_norm->src[0], mixed, 0, { D, H, 1, nt }, { D, D*H, C }) || !is_part_of(k_norm->src[0], mixed, D*H, { D, H, R, nt }, { D, D*H, C }) ||
            !is_part_of(v_pad->src[0], mixed, D*H*(1 + R), { V, H, R, nt }, { V, V*H, C }) || q->src[0] != q_norm || k->src[0] != k_norm || q_pad->src[0] != q ||
            ggml_get_op_params_f32(k_norm, 0) != m.eps || ggml_get_op_params_f32(k, 0) != m.qk_scale || ggml_get_op_params_f32(q, 1) != 0.0f || ggml_get_op_params_f32(k, 1) != 0.0f ||
            !nemo_pad_is(q_pad, { 0, 0, 0, 0, (int) R - 1, 0 }) || !nemo_pad_is(v_pad, { 0, (int) (D - V), 0, 0, 0, 0 })) {
        return no(__LINE__);
    }

    // delta net and its state
    const ggml_tensor * last = store[1]->src[0];
    m.state     = gdn->src[5];
    m.state_dst = store[1]->src[1];
    if (!is_f32(gdn) || !nemo_same(gdn->src[0], q_pad) || !nemo_same(gdn->src[1], k) || !nemo_same(gdn->src[2], v_pad) || !nemo_same(gdn->src[3], g_pad) || !nemo_same(gdn->src[4], b) ||
            gdn->src[0]->ne[0] != D || gdn->src[0]->ne[1] != H || gdn->src[0]->ne[2] != R*nt || ggml_get_op_params_i32(gdn, 0) > 1 || (gdn->src[6] != nullptr) != replay ||
            !nemo_rows(m.state, D, D*H) || !is_f32(last) || !ggml_is_contiguous(last) || ggml_nelements(last) != D*D*H || last->view_src != gdn || last->view_offs != D*H*R*nt*sizeof(float) ||
            !is_f32(m.state_dst) || !ggml_is_contiguous(m.state_dst) || ggml_nelements(m.state_dst) != D*D*H) {
        return no(__LINE__);
    }
    m.cell   = nullptr;
    m.n_rep  = nullptr;
    m.n_pend = 0;
    for (auto & t : m.pend) {
        t = nullptr;
    }
    for (auto & t : m.pend_dst) {
        t = nullptr;
    }
    if (replay) {
        const int64_t P = ggml_get_op_params_i32(gdn, 1);
        m.n_pend = P;
        m.n_rep  = gdn->src[9];
        m.cell   = pend[0]->src[1];
        if (P < 1 || (ggml_get_op_params_i32(gdn, 2) != 0) != m.keep || !is_i32(m.n_rep, 1) || !is_i32(m.cell, 1)) {
            return no(__LINE__);
        }
        const int64_t n_row[3] = { D*H*P, D*H*P, 2*H*P };
        for (int j = 0; j < 3; ++j) {
            m.pend[j] = pend[j]->src[0];
            if (!nemo_same(gdn->src[6 + j], pend[j]) || pend[j]->src[1] != m.cell || !is_f32(m.pend[j]) || !ggml_is_matrix(m.pend[j]) || !ggml_is_contiguous(m.pend[j]) || m.pend[j]->ne[0] != n_row[j]) {
                return no(__LINE__);
            }
        }
        for (int j = 0; j < 4; ++j) {
            const ggml_tensor * in  = gdn->src[1 + j];
            const ggml_tensor * dst = store[2 + j]->src[1];
            const int64_t ne0  = j < 2 ? D : 1;
            const int64_t n_st = m.keep ? R*nt : std::min(R*nt, P); // nobody reads them if they are not kept
            if (!is_part_of(store[2 + j]->src[0], in, 0, { ne0, H, n_st, 1 }, { ne0, ne0*H }) || !is_part_of(dst, dst, 0, { ne0, H, n_st, 1 }, { ne0, ne0*H })) {
                return no(__LINE__);
            }
            m.pend_dst[j] = dst;
        }
    }

    // out = norm(attn*silu(z))*gamma
    m.z       = z->src[0];
    m.gamma   = out->src[1];
    m.out     = const_cast<ggml_tensor *>(out);
    m.out_eps = ggml_get_op_params_f32(norm, 0);
    if (!is_part_of(attn->src[0], gdn, (R - 1)*D*H, { V, H, nt, 1 }, { D, R*D*H }) || !nemo_rows(attn, V*H, nt) || !nemo_is(z, GGML_UNARY_OP_SILU) || !nemo_rows(m.z, V*H, nt) || gated->src[0] != attn || gated->src[1] != z ||
            norm->ne[0] != V || !nemo_same(norm->src[0], gated) || !nemo_same(out->src[0], norm) || !nemo_rows(out, V*H, nt) || !nemo_rows(m.gamma, V*H, 1)) {
        return no(__LINE__);
    }
    return run.closed() || no(__LINE__);
}

//
// one step of the residual streams: [y = a + b,] streams = mix*streams + w*y, then norm(r*streams)*gamma for one or two readers r
// the new streams can go over the old ones, with a copy
//

struct nemo_mix_nodes {
    int end;
    const ggml_tensor * y[2];    // the second one can be null
    const ggml_tensor * w;       // [streams]
    const ggml_tensor * mix;     // [streams, streams]
    const ggml_tensor * streams; // [streams, embd*nt]
    ggml_tensor *       next;    // the new streams
    int n_reads;
    const ggml_tensor * read [2]; // [streams]
    const ggml_tensor * gamma[2];
    ggml_tensor *       out  [2];
    float eps;
    ggml_tensor *       inner[9]; // the nodes that only these nodes read
    int n_inner;
};

static inline bool nemo_mix_match(const ggml_cgraph * graph, const int i, nemo_mix_nodes & m, int & line) {
    constexpr int64_t E = NEMO_EMBD;
    constexpr int64_t S = NEMO_STREAMS;

    line = 0;
    const auto no = [&](const int at) {
        line = at;
        return false;
    };

    const ggml_tensor * node = graph->nodes[i];
    const bool add = node->op == GGML_OP_ADD && node->ne[0] == E;
    if (!add && (node->op != GGML_OP_MUL_MAT || node->ne[0] != S || node->src[0]->ne[0] != 1)) {
        return false;
    }
    nemo_run run(graph, i);
    const ggml_tensor * sum     = add ? run.next(GGML_OP_ADD) : nullptr;
    const ggml_tensor * written = run.next(GGML_OP_MUL_MAT);
    if (!run.ok || written->ne[0] != S || written->src[0]->ne[0] != 1) {
        return false;
    }
    const ggml_tensor * mixed   = run.next(GGML_OP_MUL_MAT);
    const ggml_tensor * total   = run.next(GGML_OP_ADD);
    if (!run.ok) {
        return no(__LINE__);
    }
    const ggml_tensor * next    = total;
    {
        nemo_run more = run;
        const ggml_tensor * moved = more.next(GGML_OP_CPY);
        if (more.ok && moved->src[0] == total && moved->src[1] == mixed->src[1] && nemo_same(moved, moved->src[1])) {
            next = moved;
            run  = more;
        }
    }
    run.output(run.end);
    const ggml_tensor * update = written->src[1];
    const int64_t nt = written->ne[1]/E;
    m.w       = written->src[0];
    m.mix     = mixed->src[0];
    m.streams = mixed->src[1];
    m.next    = const_cast<ggml_tensor *>(next);
    m.y[0]    = add ? sum->src[0] : update->view_src != nullptr ? update->src[0] : update;
    m.y[1]    = add ? sum->src[1] : nullptr;
    if (!nemo_rows(m.w, 1, S) || !nemo_rows(m.mix, S, S) || !nemo_rows(m.streams, S, E*nt) || !nemo_rows(update, 1, E*nt) || (add && !nemo_same(update, sum)) || !nemo_rows(m.y[0], E, nt) || (add && !nemo_rows(m.y[1], E, nt)) ||
            total->src[0] != written || total->src[1] != mixed || !nemo_rows(total, S, E*nt) || !nemo_rows(next, S, E*nt) || (!add && !nemo_same(update, m.y[0]))) {
        return no(__LINE__);
    }

    m.n_reads = 0;
    m.end     = run.end;
    for (int r = 0; r < 2; ++r) {
        nemo_run more = run;
        const ggml_tensor * read = more.next(GGML_OP_MUL_MAT);
        const ggml_tensor * norm = more.next(GGML_OP_RMS_NORM);
        const ggml_tensor * out  = more.next(GGML_OP_MUL, true);
        if (!more.ok || read->src[1] != next || !nemo_rows(read->src[0], S, 1) || !nemo_same(norm->src[0], read) || !nemo_rows(norm, E, nt) || out->src[0] != norm || !nemo_rows(out->src[1], E, 1) || !nemo_rows(out, E, nt) ||
                (r > 0 && ggml_get_op_params_f32(norm, 0) != m.eps)) {
            break;
        }
        m.read [r] = read->src[0];
        m.gamma[r] = out->src[1];
        m.out  [r] = const_cast<ggml_tensor *>(out);
        m.eps      = ggml_get_op_params_f32(norm, 0);
        m.n_reads  = r + 1;
        m.end      = more.end;
        run        = more;
    }
    if (m.n_reads == 0 || !run.closed()) {
        return no(__LINE__);
    }
    m.n_inner = 0;
    run.inner([&](ggml_tensor * t) { m.inner[m.n_inner++] = t; });
    return true;
}

//
// the activation of a dense FFN: relu(s1*tanh(s0*x))^2
//

struct nemo_relu_nodes {
    int end;
    const ggml_tensor * x;
    ggml_tensor *       out;
    float s0;
    float s1;
};

static inline bool nemo_relu_match(const ggml_cgraph * graph, const int i, nemo_relu_nodes & m) {
    const ggml_tensor * node = graph->nodes[i];
    if (node->op != GGML_OP_SCALE || node->ne[0] % 1024 != 0) {
        return false;
    }
    nemo_run run(graph, i);
    const ggml_tensor * in   = run.next(GGML_OP_SCALE);
    const ggml_tensor * tanh = run.next(GGML_OP_UNARY);
    const ggml_tensor * soft = run.next(GGML_OP_SCALE);
    const ggml_tensor * relu = run.next(GGML_OP_UNARY);
    const ggml_tensor * sqr  = run.next(GGML_OP_SQR, true);
    if (!run.ok || !nemo_is(tanh, GGML_UNARY_OP_TANH) || !nemo_is(relu, GGML_UNARY_OP_RELU) || tanh->src[0] != in || soft->src[0] != tanh || relu->src[0] != soft || sqr->src[0] != relu ||
            !is_f32(in->src[0]) || !ggml_is_contiguous(in->src[0]) || !is_f32(sqr) || !ggml_is_contiguous(sqr) || ggml_get_op_params_f32(in, 1) != 0.0f || ggml_get_op_params_f32(soft, 1) != 0.0f) {
        return false;
    }
    m.end = run.end;
    m.x   = in->src[0];
    m.out = const_cast<ggml_tensor *>(sqr);
    m.s0  = ggml_get_op_params_f32(in,   0);
    m.s1  = ggml_get_op_params_f32(soft, 0);
    return run.closed();
}

//
// the sum of the routed experts: norm(a + b)*gamma
//

struct nemo_latent_nodes {
    int end;
    const ggml_tensor * y[2];
    const ggml_tensor * gamma;
    ggml_tensor *       out;
    float eps;
};

static inline bool nemo_latent_match(const ggml_cgraph * graph, const int i, nemo_latent_nodes & m) {
    constexpr int64_t L = NEMO_LATENT;
    const ggml_tensor * node = graph->nodes[i];
    if (node->op != GGML_OP_ADD || node->ne[0] != L) {
        return false;
    }
    nemo_run run(graph, i);
    const ggml_tensor * sum  = run.next(GGML_OP_ADD);
    const ggml_tensor * norm = run.next(GGML_OP_RMS_NORM);
    const ggml_tensor * out  = run.next(GGML_OP_MUL, true);
    const int64_t nt = node->ne[1];
    if (!run.ok || norm->src[0] != sum || out->src[0] != norm || !nemo_rows(sum->src[0], L, nt) || !nemo_rows(sum->src[1], L, nt) || !nemo_rows(out->src[1], L, 1) || !nemo_rows(out, L, nt)) {
        return false;
    }
    m.end   = run.end;
    m.y[0]  = sum->src[0];
    m.y[1]  = sum->src[1];
    m.gamma = out->src[1];
    m.out   = const_cast<ggml_tensor *>(out);
    m.eps   = ggml_get_op_params_f32(norm, 0);
    return run.closed();
}

//
// the hand-over between two blocks, see nemo-hand.cuh
//   front: up = latent_up*(norm(a + b)*gamma), a part of y in the step of the streams
//   back:  the best experts of sigmoid(router*x) + bias with their weights, and latent_down*x. x is a result of the step
//

static constexpr int NEMO_EXPERTS = 512;

struct nemo_hand_nodes {
    int     end;
    int64_t n_tokens;
    bool    front;
    bool    back;

    nemo_latent_nodes   latent;
    const ggml_tensor * latent_up;
    ggml_tensor *       up;

    nemo_mix_nodes      mix; // with a front y[1] is up, with a back out[0] is x

    const ggml_tensor * router;
    const ggml_tensor * bias;
    const ggml_tensor * latent_down;
    ggml_tensor *       probs;
    ggml_tensor *       scores;
    ggml_tensor *       sort;
    ggml_tensor *       ids;      // the first columns of sort
    ggml_tensor *       ids_cont; // can be null
    ggml_tensor *       weights;
    ggml_tensor *       down;
    float clamp_val;
    float scale;
};

// the nodes behind the step of the streams. Returns 0 or the line of the check that failed
static inline int nemo_hand_match_back(const ggml_cgraph * graph, nemo_hand_nodes & m) {
    constexpr int64_t E = NEMO_EMBD;
    constexpr int64_t X = NEMO_EXPERTS;
    const int64_t nt = m.n_tokens;

    nemo_run run(graph, m.mix.end + 1);
    const ggml_tensor * logits = run.next(GGML_OP_MUL_MAT);
    const ggml_tensor * probs  = run.next(GGML_OP_UNARY);
    const ggml_tensor * scores = run.next(GGML_OP_ADD);
    const ggml_tensor * sort   = run.next(GGML_OP_ARGSORT);
    const ggml_tensor * rows   = run.next(GGML_OP_GET_ROWS);
    const ggml_tensor * sum    = run.next(GGML_OP_SUM_ROWS);
    const ggml_tensor * clamp  = run.next(GGML_OP_CLAMP);
    const ggml_tensor * div    = run.next(GGML_OP_DIV);
    const ggml_tensor * scaled = run.next(GGML_OP_SCALE);
    const ggml_tensor * down   = run.next(GGML_OP_MUL_MAT);
    if (!run.ok) {
        return __LINE__;
    }
    const ggml_tensor * x   = logits->src[1];
    const ggml_tensor * ids = rows->src[1];
    if (x == m.mix.out[1]) {
        std::swap(m.mix.read [0], m.mix.read [1]);
        std::swap(m.mix.gamma[0], m.mix.gamma[1]);
        std::swap(m.mix.out  [0], m.mix.out  [1]);
    }
    if (x != m.mix.out[0] || down->src[1] != x || !nemo_rows(logits->src[0], E, X, GGML_TYPE_BF16) || !nemo_rows(logits, X, nt) || !nemo_rows(down->src[0], E, NEMO_LATENT, GGML_TYPE_Q8_0) || !nemo_rows(down, NEMO_LATENT, nt)) {
        return __LINE__;
    }
    if (!nemo_is(probs, GGML_UNARY_OP_SIGMOID) || probs->src[0] != logits || !nemo_rows(probs, X, nt) || scores->src[0] != probs || !nemo_rows(scores->src[1], X, 1) || !nemo_rows(scores, X, nt) ||
            sort->src[0] != scores || ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC || !nemo_rows(sort, X, nt, GGML_TYPE_I32)) {
        return __LINE__;
    }
    const int64_t n_used = ids->ne[0];
    if (ids->op != GGML_OP_VIEW || ids->view_src != sort || ids->view_offs != 0 || ids->type != GGML_TYPE_I32 || n_used > 32 || ids->ne[1] != nt || ggml_nelements(ids) != n_used*nt || (nt > 1 && ids->nb[1] != sort->nb[1]) ||
            !nemo_same(rows->src[0], probs) || rows->src[0]->ne[0] != 1 || rows->src[0]->ne[1] != X || ggml_nelements(rows) != n_used*nt) {
        return __LINE__;
    }
    if (!nemo_same(sum->src[0], rows) || sum->src[0]->ne[0] != n_used || clamp->src[0] != sum || ggml_get_op_params_f32(clamp, 1) != INFINITY || !nemo_same(div->src[0], rows) || div->src[0]->ne[0] != n_used || div->src[1] != clamp ||
            ggml_nelements(div) != n_used*nt || !nemo_same(scaled->src[0], div) || ggml_get_op_params_f32(scaled, 1) != 0.0f || !is_f32(scaled) || !ggml_is_contiguous(scaled) || ggml_nelements(scaled) != n_used*nt) {
        return __LINE__;
    }
    m.end      = run.end;
    m.ids_cont = nullptr;
    {
        nemo_run more = run;
        const ggml_tensor * cont = more.next(GGML_OP_CONT);
        if (more.ok && cont->src[0] == ids && cont->type == GGML_TYPE_I32 && ggml_is_contiguous(cont)) {
            m.ids_cont = const_cast<ggml_tensor *>(cont);
            m.end      = more.end;
        }
    }
    m.router      = logits->src[0];
    m.bias        = scores->src[1];
    m.latent_down = down->src[0];
    m.probs       = const_cast<ggml_tensor *>(probs);
    m.scores      = const_cast<ggml_tensor *>(scores);
    m.sort        = const_cast<ggml_tensor *>(sort);
    m.ids         = const_cast<ggml_tensor *>(ids);
    m.weights     = const_cast<ggml_tensor *>(scaled);
    m.down        = const_cast<ggml_tensor *>(down);
    m.clamp_val   = ggml_get_op_params_f32(clamp, 0);
    m.scale       = ggml_get_op_params_f32(scaled, 0);
    return 0;
}

static inline bool nemo_hand_match(const ggml_cgraph * graph, const int i, nemo_hand_nodes & m, int & line) {
    line = 0;
    const auto no = [&](const int at) {
        line = at;
        return false;
    };

    int at = i;
    m.front = nemo_latent_match(graph, i, m.latent);
    if (m.front) {
        nemo_run run(graph, m.latent.end + 1);
        const ggml_tensor * up = run.next(GGML_OP_MUL_MAT);
        if (!run.ok || up->src[1] != m.latent.out || !nemo_rows(up->src[0], NEMO_LATENT, NEMO_EMBD, GGML_TYPE_Q8_0) || !nemo_rows(up, NEMO_EMBD, m.latent.out->ne[1])) {
            return no(__LINE__);
        }
        m.latent_up = up->src[0];
        m.up        = const_cast<ggml_tensor *>(up);
        at = run.end + 1;
        while (at < graph->n_nodes && nemo_is_view(graph->nodes[at])) {
            ++at;
        }
    }
    if (at == graph->n_nodes || !nemo_mix_match(graph, at, m.mix, line)) {
        return m.front && no(__LINE__);
    }
    m.n_tokens = m.mix.out[0]->ne[1];
    m.end      = m.mix.end;
    if (m.front) {
        if (m.mix.y[0] == m.up) {
            std::swap(m.mix.y[0], m.mix.y[1]);
        }
        if (m.mix.y[1] != m.up) {
            return no(__LINE__);
        }
    }
    const int back = m.mix.n_reads == 2 ? nemo_hand_match_back(graph, m) : __LINE__;
    m.back = back == 0;
    if (!m.back && (!m.front || m.mix.n_reads != 1)) {
        return no(back);
    }

    // no node outside reads anything but the results and their views
    const ggml_tensor * results[] = { m.mix.next, m.mix.out[0], m.mix.n_reads == 2 ? m.mix.out[1] : nullptr, m.back ? m.weights : nullptr, m.back ? m.down : nullptr, m.back ? m.ids_cont : nullptr };
    nemo_run run(graph, i);
    do {
        run.any();
    } while (run.ok && run.end < m.end);
    for (int k = 0; k < run.n; ++k) {
        const ggml_tensor * t    = graph->nodes[run.idxs[k]];
        const ggml_tensor * base = nemo_is_view(t) ? t->view_src : t;
        if (m.back && base == m.sort && t != base) {
            if (t->view_offs != 0 || t->ne[0] > m.ids->ne[0]) {
                return no(__LINE__); // the kernel writes only the first ids of each row
            }
            run.output(run.idxs[k]);
        } else if (base != nullptr && std::find(std::begin(results), std::end(results), base) != std::end(results)) {
            run.output(run.idxs[k]);
        }
    }
    return run.closed() || no(__LINE__);
}

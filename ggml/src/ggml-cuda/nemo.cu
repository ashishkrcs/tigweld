#include "nemo-op.cuh"
#include "common-launch.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "nemo.cuh"
#include "nemo-hand.cuh"
#include "no-memory.h"
#include "nemo-pp.cuh"
#include "q8-share.cuh"

#include <atomic>
#include <cmath>
#include <initializer_list>
#include <type_traits>

static int nemo_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_NEMO_FUSE");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

enum nemo_kind {
    NEMO_KIND_GDP,
    NEMO_KIND_MIX,
    NEMO_KIND_RELU,
    NEMO_KIND_LATENT,
};

struct nemo_found {
    nemo_kind kind;
    int       end;
    int64_t   n_tokens;

    nemo_gdp_nodes    gdp;
    nemo_mix_nodes    mix;
    nemo_relu_nodes   relu;
    nemo_latent_nodes latent;

    // must not overlap, the last result is the last node
    const ggml_tensor * in[8];
    ggml_tensor *       out[3];
    int                 n_in  = 0;
    int                 n_out = 0;

    void reads(std::initializer_list<const ggml_tensor *> ts) {
        for (const ggml_tensor * t : ts) {
            if (t != nullptr) {
                in[n_in++] = t;
            }
        }
    }
};

static bool nemo_find(const ggml_cgraph * cgraph, const int i, nemo_found & f) {
    const int           mode = nemo_mode();
    const ggml_tensor * node = cgraph->nodes[i];
    if ((mode & 15) == 0) {
        return false;
    }
    int line = 0;
    f.n_in  = 0;
    f.n_out = 0;
    if ((mode & 1) != 0 && (node->op == GGML_OP_CONCAT || node->op == GGML_OP_GET_ROWS) && nemo_gdp_match(cgraph, i, f.gdp, line)) {
        f.kind     = NEMO_KIND_GDP;
        f.end      = f.gdp.end;
        f.n_tokens = f.gdp.cur->ne[1];
        f.reads({ f.gdp.cur, f.gdp.x[0], f.gdp.x[1], f.gdp.x[2], f.gdp.z, f.gdp.cols, f.gdp.cell, f.gdp.n_rep });
        f.out[f.n_out++] = f.gdp.out;
        return true;
    }
    if ((mode & 2) != 0 && (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL_MAT) && nemo_mix_match(cgraph, i, f.mix, line)) {
        f.kind     = NEMO_KIND_MIX;
        f.end      = f.mix.end;
        f.n_tokens = f.mix.out[0]->ne[1];
        f.reads({ f.mix.y[0], f.mix.y[1], f.mix.streams });
        f.out[f.n_out++] = f.mix.next;
        for (int k = 0; k < f.mix.n_reads; ++k) {
            f.out[f.n_out++] = f.mix.out[k];
        }
        return true;
    }
    if ((mode & 4) != 0 && node->op == GGML_OP_SCALE && nemo_relu_match(cgraph, i, f.relu)) {
        f.kind     = NEMO_KIND_RELU;
        f.end      = f.relu.end;
        f.n_tokens = ggml_nrows(f.relu.out);
        f.reads({ f.relu.x });
        f.out[f.n_out++] = f.relu.out;
        return true;
    }
    if ((mode & 8) != 0 && node->op == GGML_OP_ADD && nemo_latent_match(cgraph, i, f.latent)) {
        f.kind     = NEMO_KIND_LATENT;
        f.end      = f.latent.end;
        f.n_tokens = f.latent.out->ne[1];
        f.reads({ f.latent.y[0], f.latent.y[1] });
        f.out[f.n_out++] = f.latent.out;
        return true;
    }
    if (line != 0 && (mode & 16) != 0) {
        GGML_LOG_INFO("nemo: %s: no match in line %d\n", node->name, line);
    }
    return false;
}

int ggml_cuda_nemo_outputs(const ggml_cgraph * cgraph, const int i, const ggml_tensor * (&outs)[2]) {
    nemo_found f;
    if (!nemo_find(cgraph, i, f)) {
        return 0;
    }
    int n = 0;
    for (int k = f.kind == NEMO_KIND_MIX ? 1 : 0; k < f.n_out; ++k) {
        outs[n++] = f.out[k];
    }
    return n;
}

// larger batches need bit 32. The activation of a dense FFN is not worth the memory that the plan of the graph needs for it then
static bool nemo_batch_ok(const nemo_found & f) {
    return f.n_tokens < 32 || ((nemo_mode() & 32) != 0 && f.kind != NEMO_KIND_RELU);
}

static bool nemo_hand_find(const ggml_cgraph * cgraph, const int i, nemo_hand_nodes & m) {
    const int mode = nemo_mode();
    int line = 0;
    if ((mode & 64) == 0) {
        return false;
    }
    const bool found = nemo_hand_match(cgraph, i, m, line);
    if (!found && line != 0 && (mode & 16) != 0) {
        GGML_LOG_INFO("nemo: %s: no hand-over in line %d\n", cgraph->nodes[i]->name, line);
    }
    return found && m.n_tokens <= NEMO_TOKENS;
}

void ggml_cuda_nemo_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    const bool no_memory = ggml_cuda_no_memory_part() > 0 && params->set_no_memory != nullptr;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // the parts of a hand-over get their own ones too, because it can still be computed in parts
        nemo_hand_nodes h = {};
        if (nemo_hand_find(cgraph, i, h)) {
            ggml_tensor * last = cgraph->nodes[h.end];
            const auto keep = [&](std::initializer_list<const ggml_tensor *> ts) {
                for (const ggml_tensor * t : ts) {
                    if (t != nullptr && t != last) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), last);
                    }
                }
            };
            keep({ h.mix.y[0], h.mix.y[1], h.mix.streams, h.mix.next, h.mix.out[0] });
            if (h.front) {
                keep({ h.latent.y[0], h.latent.y[1] });
            }
            if (h.back) {
                keep({ h.mix.out[1], h.probs, h.scores, h.sort, h.weights, h.down });
            }
        }

        nemo_found f;
        if (!nemo_find(cgraph, i, f) || !nemo_batch_ok(f)) {
            continue;
        }
        if (f.kind == NEMO_KIND_GDP && f.gdp.gates[0] != nullptr) {
            i = f.end; // these kernels use the memory of the nodes that they replace
            continue;
        }
        ggml_tensor * last = f.out[f.n_out - 1];
        for (int k = 0; k < f.n_in; ++k) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(f.in[k]), last);
        }
        for (int k = 0; k + 1 < f.n_out; ++k) {
            params->add_alloc_dep(params->user_data, f.out[k], last);
        }
        if (f.kind == NEMO_KIND_MIX && f.n_tokens >= 32 && no_memory) {
            for (int k = 0; k < f.mix.n_inner; ++k) {
                params->set_no_memory(params->user_data, f.mix.inner[k]);
            }
        } else if (f.kind == NEMO_KIND_MIX && f.mix.y[1] != nullptr) {
            // the kernel starts behind the sum if a matmul has taken it
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], last);
        }
        i = f.end;
    }
}

static int nemo_no(const char * name, const int line) {
    if ((nemo_mode() & 16) != 0) {
        GGML_LOG_INFO("nemo: %s: not possible, line %d\n", name, line);
    }
    return 0;
}

static int nemo_over(const char * name, const ggml_tensor * a, const ggml_tensor * b) {
    if ((nemo_mode() & 16) != 0) {
        GGML_LOG_INFO("nemo: %s: not possible, %s lies over %s\n", name, a->name, b->name);
    }
    return 0;
}

static nemo_gdp_args nemo_gdp_args_of(const nemo_gdp_nodes & m) {
    const auto data   = [](const ggml_tensor * t) { return t != nullptr ? (const float *) t->data : nullptr; };
    const bool replay = m.cols != nullptr;
    nemo_gdp_args a = {};
    a.cur        = data(m.cur);
    a.alpha      = (const char *) m.alpha->data;
    a.beta       = (const char *) m.beta->data;
    a.z          = data(m.z);
    a.conv       = data(m.conv);
    a.dt         = data(m.dt);
    a.a          = data(m.a);
    a.gamma      = data(m.gamma);
    a.out        = (float *) m.out->data;
    a.state      = (float *) m.state->data;
    a.hist       = (float *) m.hist->data;
    a.hist_c     = replay ? 1 : NEMO_WINDOW;
    a.hist_j     = replay ? NEMO_CHANNELS : 1;
    a.n_pend     = m.n_pend;
    a.keep       = m.keep;
    a.stride_z   = m.z->nb[1]/sizeof(float);
    a.eps        = m.eps;
    a.qk_scale   = m.qk_scale;
    a.attn_scale = 1.0f/sqrtf((float) NEMO_DIM);
    a.out_eps    = m.out_eps;
    for (int j = 0; j < 3; ++j) {
        a.x[j]        = data(m.x[j]);
        a.stride_x[j] = m.x[j]->nb[1]/sizeof(float);
        a.pend[j]     = data(m.pend[j]);
    }
    if (replay) {
        a.cols  = (const int32_t *) m.cols->data;
        a.cell  = (const int32_t *) m.cell->data;
        a.n_rep = (const int32_t *) m.n_rep->data;
        for (int j = 0; j < 4; ++j) {
            a.pend_out[j] = (float *) m.pend_dst[j]->data;
        }
    }
    return a;
}

// the state and the window stay where they are, the kernels load 16 bytes at once
static bool nemo_gdp_in_place(const nemo_gdp_nodes & m) {
    if (m.state->data != m.state_dst->data || m.hist->data != m.hist_dst->data) {
        return false;
    }
    for (const ggml_tensor * t : { m.cur, m.alpha, m.beta, m.z, m.conv, m.gamma, (const ggml_tensor *) m.out, m.state, m.pend[0], m.pend[1], m.pend_dst[0], m.pend_dst[1] }) {
        if (t != nullptr && (uintptr_t) t->data % sizeof(float4) != 0) {
            return false;
        }
    }
    return true;
}

// the recurrent layer for the batches of a prompt. Returns 0 or the line of the check that failed
static int nemo_pp_gdp(ggml_backend_cuda_context & ctx, const nemo_gdp_nodes & m) {
    const int64_t nt = m.cur->ne[1];
    if (m.gates[0] == nullptr || m.keep || nt < NEMO_WINDOW || !nemo_gdp_in_place(m)) {
        return __LINE__;
    }
    for (const ggml_tensor * t : { m.x[0], m.x[1], m.x[2], m.qk, m.qkv }) {
        if ((uintptr_t) t->data % sizeof(float4) != 0) {
            return __LINE__;
        }
    }
    // the rows of q and k go to the memory of qk, the results of the delta net to a part of qkv. The plan of the graph has kept both away from what is still needed
    for (const ggml_tensor * t : { m.x[0], m.x[1], m.x[2], m.z, m.gates[0], m.gates[1], (const ggml_tensor *) m.qkv }) {
        if (ggml_cuda_tensors_overlap(m.qk, t)) {
            return __LINE__;
        }
    }
    if (ggml_cuda_tensors_overlap(m.qkv, m.x[2]) || ggml_cuda_tensors_overlap(m.qkv, m.z) || (m.out->data != m.z->data && ggml_cuda_tensors_overlap(m.out, m.z))) {
        return __LINE__;
    }
    const size_t size = ggml_nbytes(m.out);
    char * attn = (char *) m.qkv->data;
    if (attn < (char *) m.out->data + size && (char *) m.out->data < attn + size) {
        attn = (char *) m.out->data + size;
        if (attn + size > (char *) m.qkv->data + ggml_nbytes(m.qkv)) {
            return __LINE__;
        }
    }

    ggml_cuda_pool_alloc<float4> pre(ctx.pool(), nt*NEMO_HEADS*2);
    nemo_pp_args a = {};
    a.g     = nemo_gdp_args_of(m);
    a.alpha = (const float *) m.gates[0]->data;
    a.beta  = (const float *) m.gates[1]->data;
    a.rows  = (float *) m.qk->data;
    a.pre   = pre.get();
    a.attn  = (float *) attn;
    a.nt    = nt;
    const auto params = [&](const int64_t n_blocks) {
        return ggml_cuda_kernel_launch_params(dim3(n_blocks, 1, 1), dim3(WARP_SIZE, NEMO_PP_THREADS/WARP_SIZE, 1), 0, ctx.stream());
    };
    static const int ahead = getenv("TIGWELD_NEMO_AHEAD") != nullptr ? atoi(getenv("TIGWELD_NEMO_AHEAD")) : 2;
    ggml_cuda_kernel_launch(nemo_pp_rows, params((nt + NEMO_PP_CHUNK - 1)/NEMO_PP_CHUNK*(NEMO_HEADS*WARP_SIZE/NEMO_PP_THREADS)), a);
    ggml_cuda_kernel_launch(nemo_pp_hist, params(NEMO_PP_Q*NEMO_WINDOW/NEMO_PP_THREADS), a);
    switch (ahead) {
        case 0:  ggml_cuda_kernel_launch(nemo_pp_state<0>, params(NEMO_HEADS), a); break;
        case 1:  ggml_cuda_kernel_launch(nemo_pp_state<1>, params(NEMO_HEADS), a); break;
        case 3:  ggml_cuda_kernel_launch(nemo_pp_state<3>, params(NEMO_HEADS), a); break;
        default: ggml_cuda_kernel_launch(nemo_pp_state<2>, params(NEMO_HEADS), a); break;
    }
    ggml_cuda_kernel_launch(nemo_pp_out, params((nt + NEMO_PP_OUT_CHUNK - 1)/NEMO_PP_OUT_CHUNK*(NEMO_HEADS*(NEMO_VALUE/4)/NEMO_PP_THREADS)), a);
    return 0;
}

static bool nemo_aligned(std::initializer_list<const void *> ps) {
    for (const void * p : ps) {
        if ((uintptr_t) p % sizeof(float4) != 0) {
            return false;
        }
    }
    return true;
}

// The CPU part ends, the next one starts: all that the card has to do between them as one kernel, see nemo-hand.cuh
static int nemo_hand_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    nemo_hand_nodes m = {};
    if (!nemo_hand_find(cgraph, i, m)) {
        return 0;
    }
    const nemo_mix_nodes & mix = m.mix;
    const char * name    = cgraph->nodes[m.end]->name;
    const int    nt      = (int) m.n_tokens;
    uint32_t *   arrived = ggml_cuda_barrier_counter(ctx, 25);
    // a block fills an SM. With a front the kernel waits for the CPU, which can wait for a kernel of the second stream: that one needs a free SM
    if (arrived == nullptr || !ggml_cuda_can_launch_together(ctx.device, NEMO_HAND_BLOCKS + nt + m.front)) {
        return nemo_no(name, __LINE__);
    }

    ggml_tensor * scratch_lat  = nullptr;
    ggml_tensor * scratch_x[2] = {};
    block_q8_1  * lat     = m.front ? ggml_cuda_q8_scratch(ctx, m.latent.out, scratch_lat, true) : nullptr;
    block_q8_1  * x_q8[2] = {};
    for (int k = 0; k < mix.n_reads; ++k) {
        x_q8[k] = ggml_cuda_q8_scratch(ctx, mix.out[k], scratch_x[k]);
    }
    if ((m.front && lat == nullptr) || (m.back && x_q8[0] == nullptr)) {
        return nemo_no(name, __LINE__);
    }

    // The steps in which the kernel needs a tensor: 0 inputs, 1 lat, 2 up, 3 the streams and their readers, 4 the experts, 5 ids_cont. A result is needed until the end.
    // All blocks are behind a step before the next one starts, so memory can have a new use then. Only without a front the tokens do not wait for each other before step 4
    struct use {
        const ggml_tensor * t;
        int first;
        int last;
    };
    const int  inputs = m.front ? 0 : 3;
    const auto front  = [&](const ggml_tensor * t) { return m.front ? t : nullptr; };
    const auto back   = [&](const ggml_tensor * t) { return m.back  ? t : nullptr; };
    const auto rows_8 = [&](const int k) { return x_q8[k] != nullptr ? scratch_x[k] : nullptr; };
    const use reads[] = {
        { front(m.latent.y[0]), 0, inputs }, { front(m.latent.y[1]), 0, inputs }, { mix.y[0], 0, inputs }, { m.front ? nullptr : mix.y[1], 0, inputs }, { mix.streams, 0, inputs },
    };
    const use writes[] = {
        { scratch_lat,       0, 1 }, // while other tokens still read
        { front(m.up),       1, 3 },
        { mix.next,          3, 5 },
        { mix.out[0],        3, 5 },
        { back(mix.out[1]),  3, 5 },
        { rows_8(0),         3, m.back ? 4 : 5 },
        { rows_8(1),         3, 5 },
        { back(m.probs),     4, 4 },
        { back(m.scores),    4, 4 },
        { back(m.sort),      4, 5 },
        { back(m.weights),   4, 5 },
        { back(m.down),      4, 5 },
        { back(m.ids_cont),  5, 5 },
    };
    const auto conflict = [](const use & a, const use & b) {
        return a.t != nullptr && b.t != nullptr && a.first <= b.last && b.first <= a.last && ggml_cuda_tensors_overlap(a.t, b.t);
    };
    for (const use & w : writes) {
        for (const use & r : reads) {
            // the new streams can lie over the old ones, but not shifted
            const bool in_place = w.t == mix.next && r.t == mix.streams && w.t->data == r.t->data;
            if (!in_place && conflict(w, r)) {
                return nemo_over(name, w.t, r.t);
            }
        }
        for (const use * o = writes; o != &w; ++o) {
            if (conflict(w, *o)) {
                return nemo_over(name, w.t, o->t);
            }
        }
    }

    const auto data = [](const ggml_tensor * t) { return t != nullptr ? (float *) t->data : nullptr; };
    nemo_hand_args a = {};
    a.arrived     = arrived;
    a.mix.y[0]    = data(mix.y[0]);
    a.mix.y[1]    = m.front ? nullptr : data(mix.y[1]);
    a.mix.w       = data(mix.w);
    a.mix.mix     = data(mix.mix);
    a.mix.streams = data(mix.streams);
    a.mix.next    = data(mix.next);
    a.mix.eps     = mix.eps;
    bool ok = nemo_aligned({ a.mix.y[0], a.mix.y[1], a.mix.w, a.mix.mix, a.mix.streams, a.mix.next });
    for (int k = 0; k < mix.n_reads; ++k) {
        a.mix.read  [k] = data(mix.read [k]);
        a.mix.gamma [k] = data(mix.gamma[k]);
        a.mix.out   [k] = data(mix.out  [k]);
        a.mix.out_q8[k] = x_q8[k];
        ok = ok && nemo_aligned({ a.mix.read[k], a.mix.gamma[k], a.mix.out[k], x_q8[k] });
    }
    const ggml_tensor * rows = nullptr;
    if (m.front) {
        rows        = m.latent.y[1];
        a.part      = data(m.latent.y[0]);
        a.host      = data(rows);
        a.gamma     = data(m.latent.gamma);
        a.latent_up = (const char *) m.latent_up->data;
        a.lat       = lat;
        a.up        = data(m.up);
        a.eps       = m.latent.eps;
        ok = ok && nemo_aligned({ a.part, a.host, a.gamma, a.latent_up, lat, a.up });
    }
    if (m.back) {
        a.router      = m.router->data;
        a.bias        = data(m.bias);
        a.latent_down = (const char *) m.latent_down->data;
        a.probs       = data(m.probs);
        a.scores      = data(m.scores);
        a.down        = data(m.down);
        a.weights     = data(m.weights);
        a.ids         = (int32_t *) m.ids->data;
        a.ids_cont    = m.ids_cont != nullptr ? (int32_t *) m.ids_cont->data : nullptr;
        a.n_used      = (int) m.ids->ne[0];
        a.clamp_val   = m.clamp_val;
        a.scale       = m.scale;
        ok = ok && nemo_aligned({ a.router, a.latent_down });
    }
    if (!ok) {
        return nemo_no(name, __LINE__);
    }

    // The copy of the rows of the CPU can still wait in the list, then the kernel reads them in host memory.
    // If nothing else is in the list, it waits for the CPU too, see hc_mix_host_try
    auto & copies = ctx.copies;
    if (m.front && ctx.stream_context().recording) {
        for (int k = 0; k < copies.n; ++k) {
            const bool first = copies.dst[k] == m.latent.y[0]->data;
            if ((!first && copies.dst[k] != rows->data) || copies.size[k] != ggml_nelements(rows) || !nemo_aligned({ copies.src[k] })) {
                continue;
            }
            a.part = data(m.latent.y[first ? 1 : 0]);
            a.host = (const float *) copies.src[k];
            copies.n--;
            for (int j = k; j < copies.n; ++j) {
                copies.dst [j] = copies.dst [j + 1];
                copies.src [j] = copies.src [j + 1];
                copies.size[j] = copies.size[j + 1];
            }
            if (copies.n == 1 && copies.size[0] == 0) {
                a.flag   = copies.src[0];
                a.late   = copies.dst[0];
                copies.n = 0;
            }
            break;
        }
    }
    if (m.back) {
        // the ids of one token have no gaps
        const ggml_tensor * ids = m.ids_cont != nullptr ? m.ids_cont : nt == 1 ? m.ids : nullptr;
        a.host_down    = (float *)   ggml_cuda_host_memory(ctx, cgraph, m.end, m.down);
        a.host_weights = (float *)   ggml_cuda_host_memory(ctx, cgraph, m.end, m.weights);
        a.host_ids[0]  = (int32_t *) ggml_cuda_host_memory(ctx, cgraph, m.end, ids);
        a.host_ids[1]  = (int32_t *) ggml_cuda_host_memory(ctx, cgraph, m.end, ids);
    }

    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(NEMO_HAND_BLOCKS + nt), dim3(NEMO_HAND_THREADS), 0, ctx.stream());
    const auto launch = [&](auto n_tokens) {
        constexpr int n = decltype(n_tokens)::value;
        if (!m.back) {
            ggml_cuda_kernel_launch_together(nemo_hand<nv_bfloat16, n, true, false>, params, a);
        } else if (!m.front) {
            ggml_cuda_kernel_launch_together(nemo_hand<nv_bfloat16, n, false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch_together(nemo_hand<nv_bfloat16, n, true, true>, params, a);
        }
    };
    switch (nt) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
    }
    if (m.back && ctx.stream_context().recording) {
        ggml_cuda_flag_kernel_set(ctx, &a, sizeof(a), offsetof(nemo_hand_args, host_done));
    }
    // with a back the memory of the first rows can have a new use now, and nobody else reads them
    for (int k = m.back ? 1 : 0; k < mix.n_reads; ++k) {
        if (x_q8[k] != nullptr) {
            ggml_cuda_q8_written(ctx, mix.out[k], scratch_x[k]);
        }
    }

    static std::atomic<int> n_kernels[3];
    if (n_kernels[m.front + 2*m.back - 1]++ == 0) {
        static const char * const names[3] = { "from the experts to a recurrent layer", "to the experts", "from the experts to the next ones" };
        GGML_LOG_INFO("nemo: the hand-over %s is one kernel, first %s, %d tokens%s\n", names[m.front + 2*m.back - 1], name, nt, a.flag != nullptr ? ", it waits for the CPU" : "");
    }
    return m.end - i;
}

int ggml_cuda_try_fuse_nemo(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (const int n = nemo_hand_try(*cuda_ctx, cgraph, i)) {
        return n;
    }
    nemo_found f;
    if (!nemo_find(cgraph, i, f)) {
        return 0;
    }
    const char * name = f.out[f.n_out - 1]->name;
    if (f.kind == NEMO_KIND_GDP && f.gdp.gates[0] != nullptr) {
        if ((nemo_mode() & 32) == 0) {
            return 0;
        }
        const int line = nemo_pp_gdp(*cuda_ctx, f.gdp);
        if (line != 0) {
            return nemo_no(name, line);
        }
        static std::atomic<int> n_kernels{0};
        if (n_kernels++ == 0) {
            GGML_LOG_INFO("nemo: the recurrent layer is fused for prompts, first %s, %d tokens\n", name, (int) f.n_tokens);
        }
        return f.end - i;
    }
    if (!nemo_batch_ok(f) || (f.kind == NEMO_KIND_GDP && (f.n_tokens > NEMO_TOKENS || f.gdp.n_pend > NEMO_PEND))) {
        return nemo_no(name, __LINE__);
    }
    for (int k = 0; k < f.n_out; ++k) {
        for (int j = 0; j < f.n_in; ++j) {
            // the new streams can lie over the old ones, but not shifted
            const bool in_place = (f.kind == NEMO_KIND_RELU || (f.kind == NEMO_KIND_MIX && f.in[j] == f.mix.streams && k == 0)) && f.in[j]->data == f.out[k]->data;
            if (!in_place && ggml_cuda_tensors_overlap(f.in[j], f.out[k])) {
                return nemo_no(name, __LINE__);
            }
        }
        for (int j = 0; j < k; ++j) {
            if (ggml_cuda_tensors_overlap(f.out[j], f.out[k])) {
                return nemo_no(name, __LINE__);
            }
        }
    }
    const auto aligned = [](std::initializer_list<const ggml_tensor *> ts) {
        for (const ggml_tensor * t : ts) {
            if (t != nullptr && (uintptr_t) t->data % sizeof(float4) != 0) {
                return false;
            }
        }
        return true;
    };

    // the q8_1 rows for the next matmuls
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    const bool    padded     = f.kind == NEMO_KIND_LATENT;
    ggml_tensor * scratch[3] = {};
    block_q8_1  * q8     [3] = {};
    for (int k = f.kind == NEMO_KIND_MIX ? 1 : 0; k < f.n_out; ++k) {
        q8[k] = ggml_cuda_q8_scratch(ctx, f.out[k], scratch[k], padded);
        if (q8[k] == nullptr) {
            continue;
        }
        for (int j = 0; j < f.n_in + f.n_out; ++j) {
            if (ggml_cuda_tensors_overlap(scratch[k], j < f.n_in ? f.in[j] : f.out[j - f.n_in])) {
                q8[k] = nullptr; // the next matmul converts them
                break;
            }
        }
    }

    const auto params = [&](const int64_t n_blocks, const int n_threads) {
        return ggml_cuda_kernel_launch_params(dim3(n_blocks, 1, 1), dim3(WARP_SIZE, n_threads/WARP_SIZE, 1), 0, ctx.stream());
    };
    const auto data = [](const ggml_tensor * t) { return t != nullptr ? (const float *) t->data : nullptr; };

    switch (f.kind) {
        case NEMO_KIND_GDP:
            {
                const nemo_gdp_nodes & m = f.gdp;
                const bool replay = m.cols != nullptr;
                if (!nemo_gdp_in_place(m)) {
                    return nemo_no(name, __LINE__);
                }
                nemo_gdp_args a = nemo_gdp_args_of(m);
                a.out_q8 = q8[0];
                const auto launch = [&](auto n_tokens) {
                    constexpr int nt = decltype(n_tokens)::value;
                    if (replay) {
                        ggml_cuda_kernel_launch(nemo_gdp<nt, NEMO_PEND>, params(NEMO_HEADS, NEMO_GDP_THREADS), a);
                    } else {
                        ggml_cuda_kernel_launch(nemo_gdp<nt, 0>, params(NEMO_HEADS, NEMO_GDP_THREADS), a);
                    }
                };
                switch (f.n_tokens) {
                    case 1: launch(std::integral_constant<int, 1>{}); break;
                    case 2: launch(std::integral_constant<int, 2>{}); break;
                    case 3: launch(std::integral_constant<int, 3>{}); break;
                    case 4: launch(std::integral_constant<int, 4>{}); break;
                }
            } break;
        case NEMO_KIND_MIX:
            {
                const nemo_mix_nodes & m = f.mix;
                nemo_mix_args a = {};
                a.y[0]    = data(m.y[0]);
                a.y[1]    = data(m.y[1]);
                a.w       = data(m.w);
                a.mix     = data(m.mix);
                a.streams = data(m.streams);
                a.next    = (float *) m.next->data;
                a.eps     = m.eps;
                bool ok = aligned({ m.y[0], m.y[1], m.w, m.mix, m.streams, m.next });
                for (int k = 0; k < m.n_reads; ++k) {
                    a.read  [k] = data(m.read [k]);
                    a.gamma [k] = data(m.gamma[k]);
                    a.out   [k] = (float *) m.out[k]->data;
                    a.out_q8[k] = q8[1 + k];
                    ok = ok && aligned({ m.read[k], m.gamma[k], m.out[k] });
                }
                if (!ok) {
                    return nemo_no(name, __LINE__);
                }
                if (m.n_reads == 1) {
                    ggml_cuda_kernel_launch(nemo_mix<1>, params(f.n_tokens, NEMO_MIX_THREADS), a);
                } else {
                    ggml_cuda_kernel_launch(nemo_mix<2>, params(f.n_tokens, NEMO_MIX_THREADS), a);
                }
            } break;
        case NEMO_KIND_RELU:
            {
                const nemo_relu_nodes & m = f.relu;
                if (!aligned({ m.x, m.out })) {
                    return nemo_no(name, __LINE__);
                }
                ggml_cuda_kernel_launch(nemo_relu, params(ggml_nelements(m.out)/4/NEMO_RELU_THREADS, NEMO_RELU_THREADS), data(m.x), (float *) m.out->data, q8[0], m.s0, m.s1);
            } break;
        case NEMO_KIND_LATENT:
            {
                const nemo_latent_nodes & m = f.latent;
                if (!aligned({ m.y[0], m.y[1], m.gamma, m.out })) {
                    return nemo_no(name, __LINE__);
                }
                ggml_cuda_kernel_launch(nemo_latent, params(f.n_tokens, NEMO_LATENT_THREADS), data(m.y[0]), data(m.y[1]), data(m.gamma), (float *) m.out->data, q8[0], m.eps);
            } break;
    }
    for (int k = 0; k < f.n_out; ++k) {
        if (q8[k] != nullptr) {
            ggml_cuda_q8_written(ctx, f.out[k], scratch[k], padded);
        }
    }

    static std::atomic<int> n_kernels[4];
    if (n_kernels[f.kind]++ == 0) {
        static const char * const names[4] = { "recurrent layer", "residual streams", "activation", "sum of the routed experts" };
        GGML_LOG_INFO("nemo: the %s is fused, first %s, %d tokens\n", names[f.kind], name, (int) f.n_tokens);
    }
    return f.end - i;
}

// the front of an attention layer that selects its cells with a block index as one kernel, see attn-front.cuh

#include "attn-front.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "match-utils.cuh"
#include "q8-share.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <type_traits>
#include <vector>

// TIGWELD_ATTN_FUSE: 1 with the matmuls of K, V and the index, 2 without them, +4 print what does not match and the number of kernels
static int attn_front_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_ATTN_FUSE");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

struct attn_front_nodes {
    int end;
    const ggml_tensor * cur;      // null: the matmuls are not a part of the group
    const ggml_tensor * mm[4];    // in the order of attn_front_args
    const ggml_tensor * q;
    const ggml_tensor * gamma[4]; // of Q, K, index query, pooled keys
    float               eps[4];
    const ggml_tensor * store_i;  // SET_ROWS of index keys, pooled keys, K and V
    const ggml_tensor * store_p;
    const ggml_tensor * store_k;
    const ggml_tensor * store_v;
    const ggml_tensor * pool_cells;
    const ggml_tensor * pool_pos;
    const ggml_tensor * pos;
    float               pool_scale;
    ggml_tensor *       q_out;
    ggml_tensor *       iq_out;   // the ropes have equal parameters
    bool                rotated;  // Q, K and V go through Hadamard transforms

    // what the kernel reads besides weights and caches
    std::array<const ggml_tensor *, 13> inputs() const {
        return { cur, q, mm[0], mm[1], mm[2], mm[3], pos, pool_pos, pool_cells, store_i->src[1], store_p->src[1], store_k->src[1], store_v->src[1] };
    }
};

// no checks of the data pointers
static bool attn_front_match(const ggml_cgraph * cgraph, const int i, attn_front_nodes & m) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,                    //  0: index key, V, K and index query, in any order
        GGML_OP_FILL, GGML_OP_CONCAT, GGML_OP_SET_ROWS,                                        //  4: store of the index keys
        GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_SCALE,  //  7: means of 4 index keys
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS,                         // 13: store of the pooled keys
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_MUL_MAT,                          // 17: Q
        GGML_OP_MUL_MAT,                                                                       // 21: V
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_MUL_MAT,                          // 22: K, the 3 MUL_MAT are not there without rotation
        GGML_OP_SET_ROWS, GGML_OP_SET_ROWS, GGML_OP_PAD,                                       // 26: stores of K and V
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE,                                           // 29: index query
    };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);
    constexpr int n_max = 96;

    constexpr int64_t E = ATTN_FRONT_EMBD;
    constexpr int64_t D = ATTN_FRONT_HEAD;
    constexpr int64_t H = ATTN_FRONT_Q;
    constexpr int64_t W = ATTN_FRONT_WIDE;
    constexpr int64_t I = ATTN_FRONT_IDX;
    constexpr int64_t P = ATTN_FRONT_POOL;

    const bool matmuls = cgraph->nodes[i]->op == GGML_OP_MUL_MAT;
    if (!matmuls && cgraph->nodes[i]->op != GGML_OP_FILL) {
        return false;
    }
    int step = matmuls ? 0 : 4;
    const auto no = [&](const int line) {
        if (step > 6 && (attn_front_mode() & 4) != 0) {
            GGML_LOG_INFO("attn_front: %s: step %d, no match in line %d\n", cgraph->nodes[i]->name, step, line);
        }
        return false;
    };

    int                 idxs[n_max];
    ggml_op             idx_ops[n_max];
    int                 outs[n_max];
    const ggml_tensor * nd[n_ops] = {};
    int n      = 0;
    int n_outs = 0;
    m.rotated  = true;
    const auto root = [](const ggml_tensor * t) { return t->view_src != nullptr ? t->view_src : t; };
    const auto is_in = [&](const int * list, const int n_list, const ggml_tensor * t) {
        for (int k = 0; k < n_list; ++k) {
            if (cgraph->nodes[list[k]] == t) {
                return true;
            }
        }
        return false;
    };
    for (int j = i; step < n_ops; ++j) {
        if (j >= cgraph->n_nodes || n == n_max) {
            return no(__LINE__);
        }
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            // the views of the tensors that only the kernel uses
            if (!is_in(idxs, n, root(node)) || is_in(outs, n_outs, root(node))) {
                continue;
            }
        } else {
            if (step == 20 && node->op != ops[step]) {
                m.rotated = false;
                step = 22;
            } else if (step == 25 && !m.rotated) {
                step = 26;
            }
            if (node->op != ops[step] || (step < 4 && (node->src[0]->type != GGML_TYPE_BF16 || node->src[1] != cgraph->nodes[i]->src[1]))) {
                return no(__LINE__);
            }
            nd[step++] = node;
        }
        idxs   [n] = j;
        idx_ops[n] = node->op;
        ++n;
        if (node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_PAD || step == n_ops) {
            outs[n_outs++] = j;
        }
        m.end = j;
    }

    if (!m.rotated) {
        nd[20] = nd[19];
        nd[21] = root(nd[27]->src[0]);
        nd[25] = nd[24];
    }

    const auto is_store = [&](const ggml_tensor * t, const ggml_type type, const ggml_tensor * src, const int64_t n_values, const int64_t n_rows) {
        const ggml_tensor * rows = t->src[1];
        return t->type == type && ggml_is_matrix(t) && t->ne[0] == n_values && is_part_of(t->src[0], src, 0, { n_values, n_rows, 1, 1 }, { n_values }) &&
            rows->type == GGML_TYPE_I64 && ggml_is_contiguous(rows) && rows->ne[0] == n_rows && ggml_nelements(rows) == n_rows;
    };
    const auto is_hadamard = [&](const ggml_tensor * t, const ggml_tensor * src, const int64_t n_values) {
        return ggml_cuda_op_mul_mat_use_fwht(t) && t->ne[0] == n_values && is_f32(t->src[1]) && is_view_of(t->src[1], src);
    };

    // the products
    const int64_t nt = nd[28]->ne[2];
    m.mm[0] = root(nd[29]->src[0]);
    m.mm[1] = root(nd[22]->src[0]);
    m.mm[2] = m.rotated ? root(nd[21]->src[1]) : nd[21];
    m.mm[3] = nd[5]->src[0];
    m.cur   = matmuls ? nd[0]->src[1] : nullptr;
    for (int k = 0; k < 4; ++k) {
        const ggml_tensor * mm = m.mm[k];
        const int64_t       nr = k == 3 ? I : W;
        if (!is_f32(mm) || !ggml_is_contiguous(mm) || mm->ne[0] != nr || mm->ne[1] != nt || ggml_nelements(mm) != nr*nt) {
            return no(__LINE__);
        }
        if (matmuls) {
            const ggml_tensor * w = mm->src[0];
            if (std::find(m.mm, m.mm + 4, nd[k]) == m.mm + 4 || w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) || w->ne[0] != E || w->ne[1] != nr || ggml_nelements(w) != E*nr) {
                return no(__LINE__);
            }
        }
    }
    if (matmuls && (!is_f32(m.cur) || !ggml_is_contiguous(m.cur) || m.cur->ne[0] != E || ggml_nelements(m.cur) != E*nt)) {
        return no(__LINE__);
    }

    // index keys
    const ggml_tensor * zero = nd[4];
    const ggml_tensor * cat  = nd[5];
    m.store_i = nd[6];
    if (!is_f32(zero) || !ggml_are_same_shape(zero, m.mm[3]) || ggml_get_op_params_f32(zero, 0) != 0.0f || cat->src[1] != zero || ggml_get_op_params_i32(cat, 0) != 0 ||
            !ggml_is_contiguous(cat) || !is_store(m.store_i, GGML_TYPE_Q8_0, cat, 2*I, nt)) {
        return no(__LINE__);
    }

    // means of the index keys
    const ggml_tensor * keys = nd[7];
    m.store_p    = nd[16];
    m.pool_cells = keys->src[1];
    m.pool_scale = ggml_get_op_params_f32(nd[12], 0);
    const int64_t       n_new  = m.store_p->src[1]->ne[0];
    const ggml_tensor * cached = keys->src[0];
    if (!is_f32(keys) || !ggml_is_contiguous(keys) || cached->type != GGML_TYPE_Q8_0 || cached->ne[0] != I || root(cached) != root(m.store_i) || cached->view_offs != m.store_i->view_offs ||
            cached->nb[1] != m.store_i->nb[1] || !is_i32(m.pool_cells, P*n_new) || nd[12]->src[0] != nd[11] || ggml_get_op_params_f32(nd[12], 1) != 0.0f) {
        return no(__LINE__);
    }
    for (int k = 0; k < P; ++k) {
        const ggml_tensor * t = nd[8 + k];
        if (!is_f32(t) || !ggml_is_contiguous(t) || !is_part_of(t->src[k == 0 ? 0 : 1], keys, k*I, { I, n_new, 1, 1 }, { P*I }) || (k > 0 && t->src[0] != nd[7 + k])) {
            return no(__LINE__);
        }
    }

    // rope(rms_norm * gamma) with n heads of d values per token
    const ggml_tensor * rope = nd[19];
    const auto is_norm_rope = [&](const int s, const int k, const int64_t d, const int64_t n_heads, const int64_t n_tokens) {
        const ggml_tensor * norm  = nd[s];
        const ggml_tensor * mul   = nd[s + 1];
        const ggml_tensor * r     = nd[s + 2];
        const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        m.gamma[k] = gamma;
        m.eps[k]   = ggml_get_op_params_f32(norm, 0);
        return is_f32(norm->src[0]) && ggml_nelements(norm) == d*n_heads*n_tokens && (mul->src[0] == norm || mul->src[1] == norm) && ggml_are_same_shape(mul, norm) &&
            is_f32(gamma) && ggml_is_contiguous(gamma) && gamma->ne[0] == d && ggml_nelements(gamma) == d &&
            is_f32(r) && ggml_is_contiguous(r) && is_view_of(r->src[0], mul) && r->ne[0] == d && r->ne[1] == n_heads && r->ne[2] == n_tokens && r->ne[3] == 1 &&
            r->src[2] == nullptr && is_i32(r->src[1], 4*n_tokens) && memcmp(r->op_params, rope->op_params, 16*sizeof(int32_t)) == 0;
    };
    m.q        = nd[17]->src[0];
    m.pos      = rope->src[1];
    m.pool_pos = nd[15]->src[1];
    const int rope_mode = ggml_get_op_params_i32(rope, 2);
    if (ggml_get_op_params_i32(rope, 1) != ATTN_FRONT_ROT || (rope_mode != GGML_ROPE_TYPE_MROPE && rope_mode != GGML_ROPE_TYPE_IMROPE) ||
            ggml_get_op_params_f32(rope, 7) != 0.0f || ggml_get_op_params_i32(rope, 15) != 0 || nd[24]->src[1] != m.pos || nd[31]->src[1] != m.pos) {
        return no(__LINE__);
    }
    // the pooled keys are the second half of the rows of the index keys, or they have rows of their own after these
    const bool side_by_side = m.store_p->view_offs == m.store_i->view_offs + ggml_row_size(GGML_TYPE_Q8_0, I) && m.store_p->nb[1] == m.store_i->nb[1];
    const bool apart        = m.store_p->view_offs >= m.store_i->view_offs + ggml_nbytes(m.store_i);
    if (nd[13]->src[0] != nd[12] || !is_norm_rope(13, 3, I, 1, n_new) || !is_store(m.store_p, GGML_TYPE_Q8_0, nd[15], I, n_new) || root(m.store_p) != root(m.store_i) || !(side_by_side || apart)) {
        return no(__LINE__);
    }

    // Q, K and V
    m.q_out   = const_cast<ggml_tensor *>(nd[28]);
    m.store_k = nd[26];
    m.store_v = nd[27];
    const ggml_type kv_type = m.store_k->type;
    if (kv_type != GGML_TYPE_Q8_0 && kv_type != GGML_TYPE_NVFP4) {
        return no(__LINE__);
    }
    if (m.q->ne[0] != D || m.q->ne[1] != H || m.q->ne[2] != nt || !is_norm_rope(17, 0, D, H, nt) || (m.rotated && !is_hadamard(nd[20], nd[19], D)) ||
            !is_f32(m.q_out) || !ggml_is_contiguous(m.q_out) || !is_view_of(m.q_out->src[0], nd[20]) || ggml_nelements(m.q_out) != D*H*nt) {
        return no(__LINE__);
    }
    for (int k = 0; k < 9; ++k) {
        if (ggml_get_op_params_i32(m.q_out, k) != 0) {
            return no(__LINE__); // rows of padding
        }
    }
    if (!is_part_of(nd[22]->src[0], m.mm[1], 0, { D, W/D, nt, 1 }, { D, W }) || !is_norm_rope(22, 1, D, W/D, nt) || (m.rotated && !is_hadamard(nd[25], nd[24], D)) || !is_store(m.store_k, kv_type, nd[25], W, nt) ||
            (m.rotated && !is_hadamard(nd[21], m.mm[2], D/4)) || !is_store(m.store_v, kv_type, nd[21], W, nt)) {
        return no(__LINE__);
    }

    // index query
    m.iq_out = const_cast<ggml_tensor *>(nd[31]);
    if (!is_part_of(nd[29]->src[0], m.mm[0], 0, { I, W/I, nt, 1 }, { I, W }) || !is_norm_rope(29, 2, I, W/I, nt)) {
        return no(__LINE__);
    }

    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, idx_ops, outs, n_outs) || no(__LINE__);
}

int ggml_cuda_try_fuse_attn_front(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int mode = attn_front_mode();
    attn_front_nodes m;
    if ((mode & 3) == 0 || ((mode & 1) == 0 && cgraph->nodes[i]->op == GGML_OP_MUL_MAT) || !attn_front_match(cgraph, i, m)) {
        return 0;
    }
    ggml_backend_cuda_context & ctx = *cuda_ctx;
    const auto no = [&](const int line) {
        if ((mode & 4) != 0) {
            GGML_LOG_INFO("attn_front: %s: not possible, line %d\n", m.iq_out->name, line);
        }
        return 0;
    };

    const int64_t nt      = m.iq_out->ne[2];
    const int     nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int     nk      = (ATTN_FRONT_ROWS + 2*nsm - 1)/(2*nsm); // rows of the matmuls per block and set of 8 warps
    const size_t  smem    = m.cur != nullptr ? sizeof(float)*MMVF_FEW_THREADS/WARP_SIZE*nk*mmvq_few_pow2(nt) : 0;
    uint32_t *    arrived = ggml_cuda_barrier_counter(ctx, 24);
    if (nt > ATTN_FRONT_TOKENS || arrived == nullptr || smem > 32*1024 || !ggml_cuda_can_launch_together(ctx.device, 1)) {
        return no(__LINE__);
    }
    // other blocks can still read their inputs when a block writes its results
    std::vector<const ggml_tensor *> results = { m.q_out, m.iq_out };
    if (m.cur != nullptr) {
        results.insert(results.end(), m.mm, m.mm + 4);
    }
    for (const ggml_tensor * r : results) {
        for (const ggml_tensor * t : m.inputs()) {
            if (t != nullptr && t != r && ggml_cuda_tensors_overlap(r, t)) {
                return no(__LINE__);
            }
        }
    }
    if (ggml_cuda_tensors_overlap(m.q_out, m.iq_out)) {
        return no(__LINE__);
    }
    for (const ggml_tensor * t : { m.mm[3], m.gamma[3], m.cur }) {
        if (t != nullptr && (uintptr_t) t->data % sizeof(float4) != 0) {
            return no(__LINE__);
        }
    }

    attn_front_args a = {};
    a.nt    = nt;
    a.n_new = m.store_p->src[1]->ne[0];
    a.cur   = m.cur != nullptr ? (const float *) m.cur->data : nullptr;
    for (int k = 0; k < 4; ++k) {
        a.w [k] = m.cur != nullptr ? (const char *) m.mm[k]->src[0]->data : nullptr;
        a.mm[k] = (float *) m.mm[k]->data;
    }
    a.q          = (const float *) m.q->data;
    a.stride_q   = m.q->nb[1]/sizeof(float);
    a.stride_qt  = m.q->nb[2]/sizeof(float);
    a.q_out      = (float *) m.q_out->data;
    a.iq_out     = (float *) m.iq_out->data;
    a.gamma_q    = (const float *) m.gamma[0]->data;
    a.gamma_k    = (const float *) m.gamma[1]->data;
    a.gamma_iq   = (const float *) m.gamma[2]->data;
    a.gamma_ik   = (const float *) m.gamma[3]->data;
    a.eps_q      = m.eps[0];
    a.eps_k      = m.eps[1];
    a.eps_iq     = m.eps[2];
    a.eps_ik     = m.eps[3];
    a.cache_i    = (char *) m.store_i->data;
    a.cache_p    = (char *) m.store_p->data;
    a.cache_k    = (char *) m.store_k->data;
    a.cache_v    = (char *) m.store_v->data;
    a.stride_i   = m.store_i->nb[1];
    a.stride_p   = m.store_p->nb[1];
    a.stride_k   = m.store_k->nb[1];
    a.stride_v   = m.store_v->nb[1];
    a.cells_i    = (const int64_t *) m.store_i->src[1]->data;
    a.cells_k    = (const int64_t *) m.store_k->src[1]->data;
    a.cells_v    = (const int64_t *) m.store_v->src[1]->data;
    a.pool_cells = (const int32_t *) m.pool_cells->data;
    a.pool_dst   = (const int64_t *) m.store_p->src[1]->data;
    a.pool_pos   = (const int32_t *) m.pool_pos->data;
    a.pool_scale = m.pool_scale;
    a.pos        = (const int32_t *) m.pos->data;
    a.arrived    = arrived;

    // as rope_mrope_pos_idx
    const int  sect[4]    = { ggml_get_op_params_i32(m.iq_out, 11), ggml_get_op_params_i32(m.iq_out, 12), ggml_get_op_params_i32(m.iq_out, 13), ggml_get_op_params_i32(m.iq_out, 14) };
    const bool interleave = ggml_get_op_params_i32(m.iq_out, 2) == GGML_ROPE_TYPE_IMROPE;
    for (int k = 0; k < ATTN_FRONT_ROT/2; ++k) {
        const int s = k % (sect[0] + sect[1] + sect[2] + sect[3]);
        int part;
        if (interleave) {
            part = s % 3;
            part = s < 3*sect[part] ? part : 3;
        } else {
            part = s < sect[0] ? 0 : s < sect[0] + sect[1] ? 1 : s < sect[0] + sect[1] + sect[2] ? 2 : 3;
        }
        a.rope_part |= (uint64_t) part << 2*k;
    }
    a.theta_scale = powf(ggml_get_op_params_f32(m.iq_out, 5), -2.0f/ATTN_FRONT_ROT);
    a.freq_scale  = ggml_get_op_params_f32(m.iq_out, 6);
    a.attn_factor = ggml_get_op_params_f32(m.iq_out, 8);
    a.had_k       = 1/sqrtf(ATTN_FRONT_HEAD);
    a.had_v       = 1/sqrtf(ATTN_FRONT_HEAD/4);
    a.rotated     = m.rotated;
    a.nvfp4       = m.store_k->type == GGML_TYPE_NVFP4;
    a.n_head      = ATTN_FRONT_HEAD;
    a.n_idx       = ATTN_FRONT_IDX;

    const auto launch = [&](auto n_tokens) {
        constexpr int n = decltype(n_tokens)::value;
        const int     n_threads = n > 0 ? MMVF_FEW_THREADS : ATTN_FRONT_WARPS*WARP_SIZE;
        ggml_cuda_kernel_launch_together(attn_front<n>, ggml_cuda_kernel_launch_params(dim3(nsm), dim3(n_threads), smem, ctx.stream()), a);
    };
    switch (m.cur != nullptr ? nt : 0) {
        case 0:  launch(std::integral_constant<int, 0>{}); break;
        case 1:  launch(std::integral_constant<int, 1>{}); break;
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 3:  launch(std::integral_constant<int, 3>{}); break;
        case 4:  launch(std::integral_constant<int, 4>{}); break;
        default: launch(std::integral_constant<int, 8>{}); break;
    }

    if ((mode & 4) != 0) {
        static std::atomic<int> n_kernels{0};
        const int n = ++n_kernels;
        if ((n & (n - 1)) == 0) {
            GGML_LOG_INFO("attn_front: %d kernels, the last one for %d tokens and %d pooled keys, with matmuls %d\n", n, (int) nt, a.n_new, (int) (m.cur != nullptr));
        }
    }
    return m.end - i;
}

// Puts the 5 matmuls that read the input of the layer next to each other: Q first, the other 4 are a part of the kernel if all of them are BF16.
// No checks of the batch size, graph_optimize must give the same node order for every ubatch size.
static void attn_front_gather(ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * key = cgraph->nodes[i];
    if (key->op != GGML_OP_MUL_MAT || key->src[0]->type != GGML_TYPE_BF16) {
        return;
    }
    // the index key goes to its cache together with zeros
    bool found = false;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 8; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        found = found || (t->op == GGML_OP_CONCAT && t->src[0] == key && t->src[1]->op == GGML_OP_FILL);
    }
    if (!found) {
        return;
    }
    std::vector<ggml_tensor *> nodes; // the matmuls with other types, then BF16, then the other nodes
    std::vector<ggml_tensor *> bf16;
    int last = i;
    for (int j = i; j < cgraph->n_nodes && j < i + 128; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == key->src[1]) {
            (t->src[0]->type == GGML_TYPE_BF16 ? bf16 : nodes).push_back(t);
            last = j;
        }
    }
    if (nodes.size() + bf16.size() != 5) {
        return;
    }
    nodes.insert(nodes.end(), bf16.begin(), bf16.end());
    for (int j = i; j <= last; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT || t->src[1] != key->src[1]) {
            nodes.push_back(t);
        }
    }
    std::copy(nodes.begin(), nodes.end(), cgraph->nodes + i);
}

void ggml_cuda_attn_front_optimize(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if ((attn_front_mode() & 3) == 0) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        attn_front_gather(cgraph, i);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        attn_front_nodes m;
        if (((attn_front_mode() & 1) == 0 && cgraph->nodes[i]->op == GGML_OP_MUL_MAT) || !attn_front_match(cgraph, i, m) || m.iq_out->ne[2] >= 32) {
            continue; // only the small graphs of a generation step, the plan of the large ones stays as it is
        }
        for (const ggml_tensor * t : m.inputs()) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), m.iq_out);
            }
        }
        params->add_alloc_dep(params->user_data, m.q_out, m.iq_out);
        i = m.end;
    }
}

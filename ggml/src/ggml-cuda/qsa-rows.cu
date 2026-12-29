#include "fusion.cuh"
#include "kv-slots.cuh"
#include "kv-stage.cuh"
#include "pp.cuh"
#include "qsa-rows.cuh"
#include "qsa-scan.cuh"
#include "qsa-select.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>

#include "../ggml-impl.h"

// ggml_internal_qsa_rows, see ggml_compute_forward_internal_qsa_rows: the row lists (I32) and their mask (F16) are two nodes with the same sources,
// both come from one run of the kernels

static constexpr int64_t QR_NEMBD = 128;
static constexpr int64_t QR_NHEAD = 4;


struct qsa_rows_params {
    int32_t n_top;
    int32_t n_group;
    int32_t kpool;
    int32_t n_first;
    float   weight;
    int32_t min_keys; // with a copy of the keys: from this number on it is used
};

static qsa_rows_params qsa_rows_get_params(const ggml_tensor * op) {
    qsa_rows_params p;
    memcpy(&p, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    return p;
}

bool ggml_cuda_qsa_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * keys  = op->src[1];
    const ggml_tensor * cells = op->src[2];
    if (q == nullptr || keys == nullptr || cells == nullptr || ggml_cuda_info().devices[ggml_cuda_get_device()].cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    const qsa_rows_params p = qsa_rows_get_params(op);
    const int64_t n_tokens  = q->ne[2];
    const int64_t n_blocks  = keys->ne[1] - p.n_first;

    // the copy of the keys belongs to the kernel, cells has one more value then
    const ggml_tensor * copy = op->src[3];
    if (copy != nullptr && (p.n_group != 1 || n_tokens > QR_MAX_TOK || !ggml_is_contiguous(copy) || ggml_nbytes(copy) < qs_copy_size(n_blocks))) {
        return false;
    }

    return (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16) && ggml_is_matrix(op) && ggml_is_contiguous(op) &&
        q->type == GGML_TYPE_F32 && q->ne[0] == QR_NEMBD && q->ne[1] == QR_NHEAD && q->ne[3] == 1 && q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 &&
        keys->type == GGML_TYPE_Q8_0 && ggml_is_matrix(keys) && keys->ne[0] == QR_NEMBD && keys->nb[1] == QR_ROW && keys->view_offs % 8 == 0 &&
        cells->type == GGML_TYPE_I32 && ggml_is_vector(cells) && ggml_is_contiguous(cells) && cells->ne[0] == n_tokens + (copy != nullptr) &&
        (p.n_group == 1 || p.n_group == 8) && p.kpool == QR_MEMBERS && p.weight > 0.0f &&
        p.n_top >= 1 && p.n_top <= n_blocks && n_blocks % QR_KEYS == 0 && n_blocks <= INT_MAX/8 &&
        op->ne[0] % 8 == 0 && op->ne[0] >= (std::min<int64_t>(n_blocks, p.n_group*p.n_top) + p.n_group)*p.kpool;
}

// rows: [n_res, n_groups], mask: [n_res, n_groups*n_group], both contiguous
// store: the arguments of ks_kernel, when the kernel of the selection does its work too
static void qsa_rows_run(ggml_backend_cuda_context & ctx, const ggml_tensor * op, char * rows, char * mask, char * work, const size_t n_work, const ks_args * store = nullptr) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * keys  = op->src[1];
    const ggml_tensor * cells = op->src[2];

    const qsa_rows_params p = qsa_rows_get_params(op);

    const int     n_tokens = q->ne[2];
    const int     n_max    = keys->ne[1] - p.n_first;
    const int64_t nbr      = op->ne[0]*sizeof(int32_t);
    const int64_t nbm      = op->ne[0]*sizeof(uint16_t);
    const char *  k0       = (const char *) keys->data + (int64_t) p.n_first*QR_ROW;

    GGML_ASSERT((uintptr_t) q->data % 16 == 0 && (uintptr_t) k0 % 8 == 0 && (uintptr_t) rows % 16 == 0 && (uintptr_t) mask % 16 == 0);

    if (p.n_group > 1) {
        ggml_cuda_pp_qsa_rows(ctx, (const char *) q->data, k0, (const int32_t *) cells->data, rows, mask, work, n_work, p.weight, n_max, n_tokens, p.n_top, op->ne[0], q->nb[1], q->nb[2]);
        return;
    }

    static const int parts = getenv("TIGWELD_QSA_FP16X2") && atoi(getenv("TIGWELD_QSA_FP16X2")) != 0 ? 2 : 1;
    static const int bps   = getenv("TIGWELD_QSA_BLOCKS") ? std::max(1, atoi(getenv("TIGWELD_QSA_BLOCKS"))) : 4;

    GGML_ASSERT(n_work >= (size_t) n_max*std::min(n_tokens, QR_MAX_TOK)*sizeof(float));
    for (int t0 = 0; t0 < n_tokens; t0 += QR_MAX_TOK) {
        qr_args a;
        a.q        = (const char *) q->data + t0*q->nb[2];
        a.nbq1     = q->nb[1];
        a.nbq2     = q->nb[2];
        a.keys     = (const uint8_t *) k0;
        a.cells    = (const int32_t *) cells->data + t0;
        a.score    = (float *) work;
        a.rows     = rows + t0*nbr;
        a.mask     = mask + t0*nbm;
        a.nbr      = nbr;
        a.nbm      = nbm;
        a.weight   = p.weight;
        a.n_tokens = std::min(n_tokens - t0, QR_MAX_TOK);
        a.n_max    = n_max;
        a.n_top    = p.n_top;
        a.n_res    = op->ne[0];

        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (op->src[3] != nullptr) {
            qs_args s  = {};
            s.r        = a;
            s.copy     = (uint8_t *) op->src[3]->data;
            s.min_keys = p.min_keys;
            s.n_warps  = nsm*QR_NWARPS;
            if (store != nullptr) {
                s.store = *store;
            }
            GGML_ASSERT(ggml_cuda_can_launch_together(ctx.device, QR_MAX_TOK) && s.fits() && (uintptr_t) s.copy % 16 == 0 && (uintptr_t) work % 16 == 0);
            qs_launch(s, nsm, ctx.stream());
        } else {
            qr_launch(a, nsm, parts, bps, ctx.stream());
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// the work memory is behind the lists of an I32 node
static char * qsa_rows_work(const ggml_tensor * rows, size_t & n_work) {
    const qsa_rows_params p = qsa_rows_get_params(rows);
    const int64_t n_groups  = (rows->src[0]->ne[2] + p.n_group - 1)/p.n_group;
    char * work = (char *) GGML_PAD((uintptr_t) rows->data + n_groups*rows->nb[1], 128);
    n_work = (char *) rows->data + ggml_nbytes(rows) - work;
    return work;
}

void ggml_cuda_op_qsa_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const qsa_rows_params p = qsa_rows_get_params(dst);
    const int64_t n_groups  = (dst->src[0]->ne[2] + p.n_group - 1)/p.n_group;

    // the result of the other node goes to a buffer
    if (dst->type == GGML_TYPE_I32) {
        ggml_cuda_pool_alloc<char> mask(ctx.pool(), dst->ne[0]*n_groups*p.n_group*sizeof(uint16_t));
        size_t n_work;
        char * work = qsa_rows_work(dst, n_work);
        qsa_rows_run(ctx, dst, (char *) dst->data, mask.get(), work, n_work);
    } else {
        const int64_t n_max  = dst->src[1]->ne[1] - p.n_first;
        const size_t  n_work = n_max*(p.n_group == 1 ? QR_MAX_TOK*sizeof(float) : ggml_cuda_pp_qsa_rows_work(64));
        ggml_cuda_pool_alloc<char> rows(ctx.pool(), dst->ne[0]*n_groups*sizeof(int32_t));
        ggml_cuda_pool_alloc<char> work(ctx.pool(), n_work);
        qsa_rows_run(ctx, dst, rows.get(), (char *) dst->data, work.get(), n_work);
    }
}

static ks_args kv_slots_args(const ggml_tensor * dst);

int ggml_cuda_try_fuse_qsa_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_CUSTOM) {
        return 0;
    }
    const char * id = ggml_internal_op_id(a);
    if (id == nullptr || strcmp(id, "ggml_internal_qsa_rows") != 0) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j == cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * b = cgraph->nodes[j];
    const char * id_b = b->op == GGML_OP_CUSTOM ? ggml_internal_op_id(b) : nullptr;
    if (id_b == nullptr || strcmp(id_b, id) != 0 || a->src[0] != b->src[0] || a->src[1] != b->src[1] || a->src[2] != b->src[2] || a->src[3] != b->src[3] || a->ne[0] != b->ne[0] ||
            memcmp(&a->op_params[GGML_INTERNAL_OP_PARAMS], &b->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(qsa_rows_params)) != 0 ||
            (a->type == GGML_TYPE_I32) == (b->type == GGML_TYPE_I32) || !ggml_cuda_qsa_rows_supported(a) || !ggml_cuda_qsa_rows_supported(b)) {
        return 0;
    }
    // the second result is written before its turn
    if (ggml_cuda_tensors_overlap(a, b) || ggml_cuda_tensors_overlap(b, b->src[0]) || ggml_cuda_tensors_overlap(b, b->src[2])) {
        return 0;
    }

    ggml_tensor * rows = a->type == GGML_TYPE_I32 ? a : b;
    ggml_tensor * mask = a->type == GGML_TYPE_I32 ? b : a;
    size_t n_work;
    char * work = qsa_rows_work(rows, n_work);

    // the store of K and V: its result is written when nothing reads the queries and the work memory any more
    static const bool load = getenv("TIGWELD_QSA_LOAD") == nullptr || atoi(getenv("TIGWELD_QSA_LOAD")) != 0;
    int k = j + 1;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    const ggml_tensor * c    = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    const char *        id_c = c != nullptr && c->op == GGML_OP_CUSTOM ? ggml_internal_op_id(c) : nullptr;
    if (load && id_c != nullptr && strcmp(id_c, "ggml_internal_kv_slots") == 0 && rows->src[3] != nullptr && ggml_cuda_kv_slots_supported(c) &&
            c->src[0]->view_src == rows && c->src[0]->view_offs == 0 && c->src[0]->nb[1] == rows->nb[1] && c->src[1] == rows->src[2] &&
            !ggml_cuda_tensors_overlap(c, rows) && !ggml_cuda_tensors_overlap(c, mask) && !ggml_cuda_tensors_overlap(c, c->src[1])) {
        const ks_args s = kv_slots_args(c);
        if (s.n_top == qsa_rows_get_params(rows).n_top && s.n_tokens == rows->src[0]->ne[2] && qs_store_fits(s, ggml_cuda_info().devices[cuda_ctx->device].nsm)) {
            qsa_rows_run(*cuda_ctx, rows, (char *) rows->data, (char *) mask->data, work, n_work, &s);
            return k - i;
        }
    }
    qsa_rows_run(*cuda_ctx, rows, (char *) rows->data, (char *) mask->data, work, n_work);

    return j - i;
}

// ggml_internal_kv_slots, see ggml_compute_forward_internal_kv_slots

struct kv_slots_params {
    int32_t n_top;
    int32_t n_cache;
    int32_t n_ring;
    int32_t kpool;
    char *  host[2];
};

static kv_slots_params kv_slots_get_params(const ggml_tensor * op) {
    kv_slots_params p;
    memcpy(&p, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    return p;
}

bool ggml_cuda_kv_slots_supported(const ggml_tensor * op) {
    for (int i = 0; i < 5; ++i) {
        if (op->src[i] == nullptr) {
            return false;
        }
    }
    const ggml_tensor * rows  = op->src[0];
    const ggml_tensor * cells = op->src[1];
    const ggml_tensor * tab   = op->src[2];

    const kv_slots_params p = kv_slots_get_params(op);
    const int64_t n_tokens  = op->ne[1];

    bool res = op->type == GGML_TYPE_I32 && ggml_is_matrix(op) && ggml_is_contiguous(op) && op->ne[0] % 4 == 0 &&
        rows->type == GGML_TYPE_I32 && ggml_are_same_shape(rows, op) && ggml_is_contiguous(rows) &&
        cells->type == GGML_TYPE_I32 && ggml_is_vector(cells) && ggml_is_contiguous(cells) && cells->ne[0] >= n_tokens &&
        tab->type == GGML_TYPE_I32 && ggml_is_vector(tab) && ggml_is_contiguous(tab) &&
        p.kpool == QR_MEMBERS && n_tokens <= KS_MAX_TOK && p.n_top >= 1 && p.n_top <= KS_MAX_TOP && op->ne[0] >= p.n_top*QR_MEMBERS &&
        p.n_ring % QR_MEMBERS == 0 && p.n_cache >= n_tokens*p.n_top && ks_smem(p.n_cache) <= 64*1024;
    for (int i = 3; i < 5; ++i) {
        res = res && ggml_is_matrix(op->src[i]) && op->src[i]->nb[1] % KS_WORD == 0;
    }
    return res;
}

static ks_args kv_slots_args(const ggml_tensor * dst) {
    const kv_slots_params p = kv_slots_get_params(dst);

    ks_args a;
    a.rows  = (const int32_t *) dst->src[0]->data;
    a.cells = (const int32_t *) dst->src[1]->data;
    a.tab   = (int32_t *) dst->src[2]->data;
    a.dst   = (int32_t *) dst->data;
    for (int i = 0; i < 2; ++i) {
        a.dev[i]   = (char *) dst->src[3 + i]->data;
        a.host[i]  = p.host[i];
        a.words[i] = dst->src[3 + i]->nb[1]/KS_WORD;
        GGML_ASSERT((uintptr_t) a.dev[i] % KS_WORD == 0 && (uintptr_t) a.host[i] % KS_WORD == 0);
    }
    a.n_tokens = dst->ne[1];
    a.n_res    = dst->ne[0];
    a.n_top    = p.n_top;
    a.n_blocks = dst->src[2]->ne[0] - KS_HEAD - 2*p.n_cache;
    a.n_cache  = p.n_cache;
    a.n_ring   = p.n_ring;
    GGML_ASSERT((uintptr_t) a.dst % 16 == 0);
    return a;
}

void ggml_cuda_op_kv_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ks_launch(kv_slots_args(dst), ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

// ggml_internal_kv_stage, see ggml_compute_forward_internal_kv_stage

bool ggml_cuda_kv_stage_supported(const ggml_tensor * op) {
    for (int i = 0; i < 8; ++i) {
        if (op->src[i] == nullptr) {
            return false;
        }
    }
    const ggml_tensor * rows  = op->src[0];
    const ggml_tensor * cells = op->src[1];
    const ggml_tensor * tab   = op->src[2];
    const ggml_tensor * work  = op->src[7];

    const kv_slots_params p = kv_slots_get_params(op);

    bool res = op->type == GGML_TYPE_I32 && ggml_is_matrix(op) && ggml_is_contiguous(op) && op->ne[0] % QR_MEMBERS == 0 && ggml_are_same_shape(rows, op) &&
        cells->type == GGML_TYPE_I32 && ggml_is_vector(cells) && ggml_is_contiguous(cells) &&
        tab->type  == GGML_TYPE_I32 && ggml_is_vector(tab)  && ggml_is_contiguous(tab) &&
        work->type == GGML_TYPE_I32 && ggml_is_vector(work) && ggml_is_contiguous(work) && work->ne[0] > KT_HEAD &&
        p.kpool == QR_MEMBERS && p.n_ring % QR_MEMBERS == 0;
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * store = op->src[3 + i];
        const ggml_tensor * stage = op->src[5 + i];
        res = res && ggml_is_matrix(store) && ggml_is_matrix(stage) && store->type == stage->type && store->ne[0] == stage->ne[0] && store->nb[1] == stage->nb[1] &&
            stage->nb[1] % KS_WORD == 0 && stage->ne[1] <= (work->ne[0] - KT_HEAD)*QR_MEMBERS;
    }
    return res;
}

void ggml_cuda_op_kv_stage(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const kv_slots_params p = kv_slots_get_params(dst);

    kt_args a = {};
    a.k.rows  = (const int32_t *) dst->data;
    a.k.cells = (const int32_t *) dst->src[1]->data;
    a.k.tab   = (int32_t *) dst->src[2]->data;
    for (int i = 0; i < 2; ++i) {
        a.store[i]   = (char *) dst->src[3 + i]->data;
        a.k.dev[i]   = (char *) dst->src[5 + i]->data;
        a.k.host[i]  = p.host[i];
        a.k.words[i] = dst->src[5 + i]->nb[1]/KS_WORD;
        GGML_ASSERT((uintptr_t) a.store[i] % KS_WORD == 0 && (uintptr_t) a.k.dev[i] % KS_WORD == 0 && (uintptr_t) a.k.host[i] % KS_WORD == 0);
    }
    a.k.n_tokens = dst->src[1]->ne[0];
    a.k.n_res    = dst->ne[0];
    a.k.n_blocks = dst->src[7]->ne[0] - KT_HEAD;
    a.k.n_cache  = p.n_cache;
    a.k.n_ring   = p.n_ring;
    a.work       = (int *) dst->src[7]->data;
    a.n_lists    = dst->ne[1];
    GGML_ASSERT(dst->src[0]->data == dst->data);

    kt_launch(a, ggml_cuda_info().devices[ctx.device].nsm, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

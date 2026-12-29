#include "pp.cuh"
#include "pp-packed.cuh"
#include "mmvq-tiles.cuh"
#include "weight-ring.cuh"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

// The packed inputs lie in the compute buffer. graph_optimize adds a scratch tensor for each packed tensor, it lives from the first to the last matmul that reads it.
// The first one packs it. The link to the scratch tensors is in the op params of the MUL_MAT, behind the values of ggml
struct packed_link {
    ggml_tensor * weights;
    ggml_tensor * tokens;
    int32_t n_tokens; // number of tokens in `tokens`
    int32_t first;    // place of the first token of the matmul in them
};

constexpr size_t PACKED_LINK_AT = 4*sizeof(int32_t);
static_assert(PACKED_LINK_AT + sizeof(packed_link) <= GGML_MAX_OP_PARAMS, "no room for the link");

static packed_link packed_get_link(const ggml_tensor * node) {
    packed_link link;
    memcpy(&link, (const char *) node->op_params + PACKED_LINK_AT, sizeof(link));
    return link;
}

static void packed_set_link(ggml_tensor * node, const packed_link & link) {
    memcpy((char *) node->op_params + PACKED_LINK_AT, &link, sizeof(link));
}

// f gets the kernel that packs the weights of the type
template <typename F>
static bool packed_weights_with(const ggml_type type, F && f) {
    switch (type) {
        case GGML_TYPE_Q8_0:    f(packed_weights_kernel<GGML_TYPE_Q8_0>);    return true;
        case GGML_TYPE_Q3_K:    f(packed_weights_kernel<GGML_TYPE_Q3_K>);    return true;
        case GGML_TYPE_IQ2_XXS: f(packed_weights_kernel<GGML_TYPE_IQ2_XXS>); return true;
        case GGML_TYPE_IQ2_XS:  f(packed_weights_kernel<GGML_TYPE_IQ2_XS>);  return true;
        case GGML_TYPE_IQ2_S:   f(packed_weights_kernel<GGML_TYPE_IQ2_S>);   return true;
        case GGML_TYPE_IQ3_XXS: f(packed_weights_kernel<GGML_TYPE_IQ3_XXS>); return true;
        case GGML_TYPE_IQ3_S:   f(packed_weights_kernel<GGML_TYPE_IQ3_S>);   return true;
        case GGML_TYPE_IQ4_XS:  f(packed_weights_kernel<GGML_TYPE_IQ4_XS>);  return true;
        default:                return false;
    }
}

// The first launch of a kernel loads it, and that can wait until all queues are done. So load all of them at once
static void packed_load_kernels() {
    const auto load = [](auto kernel) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    };
    load(packed_tokens_kernel);
    load(packed_mul_mat_kernel);
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        packed_weights_with((ggml_type) type, load);
    }
}

// the smallest number of tokens for which the packing takes less time than the product wins
constexpr int64_t PACKED_MIN_TOKENS = 192;

// more than any matrix of a layer has. An output matrix for all tokens of a batch would take too much of the compute buffer
constexpr size_t PACKED_MAX_WEIGHTS = 128*1024*1024;

struct packed_dims {
    int     nb;     // number of columns/256
    int64_t gx, gy; // groups of 48 rows and of 64 tokens
    size_t  n_x, n_e, n_y, n_r;

    packed_dims(const int64_t nc, const int64_t nr, const int64_t nt) {
        nb  = nc/256;
        gx  = (nr + PACKED_NWX*PACKED_ROWS - 1)/(PACKED_NWX*PACKED_ROWS)*PACKED_NWX;
        gy  = (nt + PACKED_TOKENS - 1)/PACKED_TOKENS;
        n_x = GGML_PAD((packed_steps(gx, nb) + 1)*sizeof(packed_rows), 128);
        n_e = gx*nb*sizeof(packed_sums);
        n_y = GGML_PAD((packed_steps(gy, nb) + 1)*sizeof(packed_step), 128);
        n_r = gy*nb*sizeof(packed_scale);
    }
};

static bool packed_can_run(const ggml_tensor * node) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    return ggml_cuda_pp_enabled(GGML_CUDA_PP_PACKED, src1->ne[1]) && src1->ne[1] >= PACKED_MIN_TOKENS && packed_weights_with(src0->type, [](auto) {}) &&
            src0->ne[0]%256 == 0 && ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_contiguous(src0) && !ggml_cuda_is_tiled(src0) && !ggml_cuda_weight_ring_has(node) &&
            packed_dims(src0->ne[0], src0->ne[1], 1).n_x <= PACKED_MAX_WEIGHTS &&
            src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && node->nb[0] == sizeof(float) &&
            src0->buffer != nullptr && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !ggml_backend_buffer_is_host(src0->buffer);
}

void ggml_cuda_pp_packed_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    struct packed_tensor {
        size_t  size;
        int     first, last; // nodes
        size_t  offs, stride; // of the tokens
        int64_t ne0, ne1;
        ggml_tensor * scratch;
    };
    struct reader {
        int node, weights, tokens;
        int32_t first;
    };
    std::vector<packed_tensor> packed;
    std::vector<reader> readers;
    std::unordered_map<const ggml_tensor *, int> weights;
    std::unordered_map<const ggml_tensor *, std::vector<int>> tokens; // by the tensor that owns the memory

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT) {
            packed_set_link(node, {}); // it can be left from an earlier split of the same graph
            if (packed_can_run(node)) {
                const ggml_tensor * src0 = node->src[0];
                const ggml_tensor * src1 = node->src[1];
                const packed_dims d(src0->ne[0], src0->ne[1], src1->ne[1]);

                const auto w = weights.emplace(src0, (int) packed.size());
                if (w.second) {
                    packed.push_back({ d.n_x + d.n_e, i, i, 0, 0, 0, 0, nullptr });
                }
                packed[w.first->second].last = i;

                // the tokens can be a part of those that another matmul packs
                reader r = { i, w.first->second, -1, 0 };
                std::vector<int> & same = tokens[src1->view_src != nullptr ? src1->view_src : src1];
                const size_t offs = src1->view_src != nullptr ? src1->view_offs : 0;
                for (const int k : same) {
                    const packed_tensor & p = packed[k];
                    if (p.stride == src1->nb[1] && p.ne0 == src1->ne[0] && offs >= p.offs && (offs - p.offs)%(p.stride*PACKED_TOKENS) == 0 && (int64_t) ((offs - p.offs)/p.stride) + src1->ne[1] <= p.ne1) {
                        r.tokens = k;
                        r.first  = (int32_t) ((offs - p.offs)/p.stride);
                    }
                }
                if (r.tokens < 0) {
                    r.tokens = (int) packed.size();
                    same.push_back(r.tokens);
                    packed.push_back({ d.n_y + d.n_r, i, i, offs, src1->nb[1], src1->ne[0], src1->ne[1], nullptr });
                }
                packed[r.tokens].last = i;
                readers.push_back(r);
            }
        }
        if (node->view_src != nullptr && !ggml_op_is_empty(node->op)) {
            tokens.erase(node->view_src); // changed in place
        }
    }

    for (packed_tensor & p : packed) {
        p.scratch = params->add_scratch(params->user_data, p.size, cgraph->nodes[p.first], cgraph->nodes[p.last]);
    }
    for (const reader & r : readers) {
        packed_set_link(cgraph->nodes[r.node], { packed[r.weights].scratch, packed[r.tokens].scratch, (int32_t) packed[r.tokens].ne1, r.first });
    }
}

bool ggml_cuda_pp_packed_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT && packed_get_link(node).weights != nullptr && ctx.curr_stream_no == 0 && ggml_cuda_is_aligned(node->src[1], 16) && !ggml_cuda_weight_ring_has(node);
}

bool ggml_cuda_pp_mul_mat_packed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_pp_packed_supported(ctx, dst) || dst->src[0] != src0 || dst->src[1] != src1) {
        return false;
    }
    const packed_link link = packed_get_link(dst);
    const int64_t nr = src0->ne[1];
    const int64_t nt = src1->ne[1];
    const bool has_tokens = ctx.packed.count(link.tokens) > 0;
    if (!has_tokens && link.n_tokens != nt) {
        return false; // the matmul with all the tokens did not run here
    }
    if (!ctx.packed_loaded) {
        packed_load_kernels();
        ctx.packed_loaded = true;
    }
    cudaStream_t stream = ctx.stream();

    const packed_dims d(src0->ne[0], nr, link.n_tokens);
    const int     nb = d.nb;
    const int64_t g0 = link.first/PACKED_TOKENS;
    packed_rows  * x = (packed_rows  *) link.weights->data;
    packed_sums  * e = (packed_sums  *) ((char *) x + d.n_x);
    packed_step  * y = (packed_step  *) link.tokens->data;
    packed_scale * r = (packed_scale *) ((char *) y + d.n_y);
    if (!has_tokens) {
        packed_tokens_kernel<<<d.gy*PACKED_NY/2, dim3(32, 8), 0, stream>>>((const float *) src1->data, y, r, src1->nb[1]/sizeof(float), nt, nb);
        ctx.packed.insert(link.tokens);
    }
    if (ctx.packed.insert(link.weights).second) {
        packed_weights_with(src0->type, [&](auto kernel) {
            const dim3 grid((d.gx*PACKED_ROWS + 127)/128, nb);
            kernel<<<grid, dim3(32, 8), 0, stream>>>((const char *) src0->data, x, e, nr, d.gx, nb, src0->nb[1]/ggml_type_size(src0->type));
        });
    }
    void * start = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&start, packed_start));
    const dim3 grid(d.gx/PACKED_NWX, (nt + PACKED_NWY*PACKED_TOKENS - 1)/(PACKED_NWY*PACKED_TOKENS));
    packed_mul_mat_kernel<<<grid, dim3(32, PACKED_NWX*PACKED_NWY), 0, stream>>>(x, e, y + g0*packed_steps(1, nb), r + g0*nb,
        (float *) dst->data, (const int *) start, nr, nt, nb, dst->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

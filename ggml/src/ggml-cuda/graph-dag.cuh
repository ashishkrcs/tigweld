#pragma once

// A captured graph is a chain: each kernel waits for the one before it, also when it does not read its results.
// Here the kernels get only the edges that their memory needs, so that independent kernels can overlap.
// TIGWELD_GRAPH_DAG: bit 0 on, bit 1 small kernels get a high priority, bit 2 print the edges

#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

static inline int ggml_cuda_dag_mode() {
    static const int mode = [] {
        const char * env = getenv("TIGWELD_GRAPH_DAG");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode;
}

// the graphs of a generation step: a few rows in each matmul
static inline bool ggml_cuda_dag_wanted(const ggml_cgraph * cgraph) {
    if ((ggml_cuda_dag_mode() & 1) == 0) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && ggml_nrows(node->src[1]) > 16) {
            return false;
        }
    }
    return true;
}

// The tensors of an attention layer with an indexer stay allocated from the first matmul of its input to the attention.
// Else the kernels of one branch reuse the memory of another branch and have to wait for it. Only in small graphs, there it takes about 1 MiB.
static inline void ggml_cuda_dag_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_dag_wanted(cgraph)) {
        return;
    }
    const auto root = [](const ggml_tensor * t) { return t->view_src != nullptr ? t->view_src : t; };

    int  attn    = -1;
    bool indexer = false;
    std::unordered_map<const ggml_tensor *, int> n_readers; // matmuls that read a tensor
    for (int i = 0; i < cgraph->n_nodes && attn < 0; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        indexer = indexer || node->op == GGML_OP_LIGHTNING_INDEXER;
        if (node->op == GGML_OP_MUL_MAT) {
            n_readers[root(node->src[1])]++;
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            attn = i;
        }
    }
    if (attn < 0 || !indexer) {
        return;
    }

    int first = 0;
    while (first < attn && (cgraph->nodes[first]->op != GGML_OP_MUL_MAT || n_readers[root(cgraph->nodes[first]->src[1])] < 3)) {
        ++first;
    }
    for (int i = first; i < attn; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->view_src == nullptr && !ggml_is_empty(node) && node->op != GGML_OP_NONE) {
            params->add_alloc_dep(params->user_data, node, cgraph->nodes[attn]);
        }
        if (node->op == GGML_OP_MUL_MAT && node->extra != nullptr) {
            params->add_alloc_dep(params->user_data, (ggml_tensor *) node->extra, cgraph->nodes[attn]);
        }
    }
}

struct ggml_cuda_dag {
    struct range {
        uintptr_t begin;
        uintptr_t end;
        bool      write;
    };

    // the kernels of one op or of one group of fused ops
    struct step {
        const ggml_tensor * first;
        const ggml_tensor * last;
        size_t              end; // nodes of the capture up to here
        bool                big; // reads weights or the KV cache
        std::vector<range>  ranges;
    };

    std::vector<step>  steps;
    std::vector<range> ranges; // of the current step
    size_t             n_written = 0;
    size_t             pool_used = 0; // each step has its own part of the pool

    void clear() {
        steps.clear();
        ranges.clear();
        pool_used = 0;
    }

    void touch(const void * ptr, const size_t size, const bool write) {
        if (ptr != nullptr && size > 0) {
            ranges.push_back({ (uintptr_t) ptr, (uintptr_t) ptr + size, write });
        }
    }

    void pool_alloc(const void * ptr, const size_t size) {
        touch(ptr, size, true);
        pool_used += size;
    }

    void begin_step(const ggml_backend_cuda_context & ctx) {
        n_written = ctx.convert_written.size();
    }

    // nodes i0 to i1 of the graph were captured
    void end_step(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i0, const int i1, cudaStream_t stream) {
        bool big = false;
        for (int i = i0; i <= i1; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE) {
                continue;
            }
            touch(node->data, ggml_nbytes(node), true);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] != nullptr) {
                    touch(node->src[j]->data, ggml_nbytes(node->src[j]), false);
                }
            }
            const bool matmul = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
            if (matmul && node->extra != nullptr) {
                const ggml_tensor * scratch = (const ggml_tensor *) node->extra;
                touch(scratch->data, ggml_nbytes(scratch), false);
            }
            big = big || node->op == GGML_OP_FLASH_ATTN_EXT || (matmul && ggml_nbytes(node->src[0]) > (1u << 20));
        }
        for (size_t i = n_written; i < ctx.convert_written.size(); ++i) {
            touch(ctx.convert_written[i]->data, ggml_nbytes(ctx.convert_written[i]), true);
        }

        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cudaGraph_t graph = nullptr;
        size_t n = 0;
        CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
        GGML_ASSERT(status == cudaStreamCaptureStatusActive);
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
        if (n == (steps.empty() ? 0 : steps.back().end)) {
            return; // no kernel yet, the ranges go to the next step
        }
        steps.push_back({ cgraph->nodes[i0], cgraph->nodes[i1], n, big, std::move(ranges) });
        ranges.clear();
    }

    static bool conflict(const step & a, const step & b) {
        for (const range & x : a.ranges) {
            for (const range & y : b.ranges) {
                if ((x.write || y.write) && x.begin < y.end && y.begin < x.end) {
                    return true;
                }
            }
        }
        return false;
    }

    // returns the flags for the instantiation
    unsigned int apply(cudaGraph_t graph) {
        const int n_steps = steps.size();
        size_t n = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
        size_t n_edges = 0;
        CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &n_edges));
        if (n_steps < 2 || steps.back().end != n || n_edges != n - 1) {
            return 0;
        }

        // the order of the capture: follow the chain
        std::vector<cudaGraphNode_t> nodes(n), from(n_edges), to(n_edges);
        size_t n_root = 1;
        CUDA_CHECK(cudaGraphGetRootNodes(graph, nodes.data(), &n_root));
        CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), nullptr, &n_edges));
        std::unordered_map<cudaGraphNode_t, cudaGraphNode_t> next;
        for (size_t i = 0; i < n_edges; ++i) {
            next.emplace(from[i], to[i]);
        }
        for (size_t i = 1; i < n; ++i) {
            const auto it = next.find(nodes[i - 1]);
            if (it == next.end()) {
                return 0;
            }
            nodes[i] = it->second;
        }

        from.clear();
        to.clear();
        std::vector<cudaGraphNode_t> del_from, del_to;
        std::vector<std::vector<bool>> before(n_steps, std::vector<bool>(n_steps, false));
        for (int j = 0; j < n_steps; ++j) {
            const size_t first = j == 0 ? 0 : steps[j - 1].end;
            bool chained = false;
            for (int i = j - 1; i >= 0; --i) {
                if (before[j][i] || !conflict(steps[i], steps[j])) {
                    continue;
                }
                before[j][i] = true;
                for (int k = 0; k < i; ++k) {
                    before[j][k] = before[j][k] || before[i][k];
                }
                if (i == j - 1) {
                    chained = true;
                } else {
                    from.push_back(nodes[steps[i].end - 1]);
                    to.push_back(nodes[first]);
                }
                if (ggml_cuda_dag_mode() & 4) {
                    GGML_LOG_INFO("dag: edge %d %d\n", i, j);
                }
            }
            if (j > 0 && !chained) {
                del_from.push_back(nodes[first - 1]);
                del_to.push_back(nodes[first]);
            }
            if (ggml_cuda_dag_mode() & 4) {
                GGML_LOG_INFO("dag: step %d of %d, %d kernels, big %d, %s (%s) to %s (%s)\n", j, n_steps, (int) (steps[j].end - first), steps[j].big,
                        steps[j].first->name, ggml_op_name(steps[j].first->op), steps[j].last->name, ggml_op_name(steps[j].last->op));
            }
        }
        if (del_from.empty()) {
            return 0;
        }
        CUDA_CHECK(cudaGraphRemoveDependencies(graph, del_from.data(), del_to.data(), nullptr, del_from.size()));
        if (!from.empty()) {
            CUDA_CHECK(cudaGraphAddDependencies(graph, from.data(), to.data(), nullptr, from.size()));
        }

        if ((ggml_cuda_dag_mode() & 2) == 0) {
            return 0;
        }
        int lo = 0;
        int hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        for (int j = 0; j < n_steps; ++j) {
            for (size_t k = j == 0 ? 0 : steps[j - 1].end; k < steps[j].end; ++k) {
                cudaGraphNodeType type;
                CUDA_CHECK(cudaGraphNodeGetType(nodes[k], &type));
                if (type == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue value = {};
                    value.priority = steps[j].big ? lo : hi;
                    CUDA_CHECK(cudaGraphKernelNodeSetAttribute(nodes[k], cudaLaunchAttributePriority, &value));
                }
            }
        }
        return cudaGraphInstantiateFlagUseNodePriority;
    }
};

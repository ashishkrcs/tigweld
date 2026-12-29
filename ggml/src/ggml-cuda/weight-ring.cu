#include "weight-ring.cuh"

#include "ggml-cuda.h"

#include <unordered_map>
#include <vector>

struct ggml_backend_cuda_ring {
    struct slot {
        int          loaded = -1;
        bool         in_use = false; // used was recorded
        cudaEvent_t  copied = nullptr;
        cudaEvent_t  used   = nullptr;
    };
    struct entry {
        int chain;
        int slot;
        int next;  // the one that uses the slot after it
        int after; // the one after it in the chain
        std::vector<const ggml_tensor *> weights;
        std::vector<ggml_backend_cuda_ring_src> src;
    };

    int                device;
    int                current = -1;
    cudaStream_t       copies  = nullptr;
    std::vector<slot>  slots;
    std::vector<entry> entries;

    void load(int id) {
        const entry & e = entries[id];
        slot & s = slots[e.slot];
        if (s.in_use) {
            CUDA_CHECK(cudaStreamWaitEvent(copies, s.used, 0));
        }
        for (size_t i = 0; i < e.weights.size(); ++i) {
            const ggml_backend_cuda_ring_src & src = e.src[i];
            const size_t width = ggml_nbytes(e.weights[i])/src.n_rows;
            if (src.n_rows == 1 || src.stride == width) {
                CUDA_CHECK(cudaMemcpyAsync(e.weights[i]->data, src.data, width*src.n_rows, cudaMemcpyHostToDevice, copies));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(e.weights[i]->data, width, src.data, src.stride, width, src.n_rows, cudaMemcpyHostToDevice, copies));
            }
        }
        CUDA_CHECK(cudaEventRecord(s.copied, copies));
        s.loaded = id;
    }

    // the kernels in the stream are the last ones that read the weights of the current entry
    void close(cudaStream_t stream) {
        slot & s = slots[entries[current].slot];
        CUDA_CHECK(cudaEventRecord(s.used, stream));
        s.in_use = true;
        current  = -1;
    }
};

struct ring_weight {
    ggml_backend_cuda_ring * ring;
    int                      entry;
};

static std::unordered_map<const ggml_tensor *, ring_weight> ring_weights;

static const ring_weight * find_weight(const ggml_tensor * node) {
    if (ring_weights.empty() || node->op != GGML_OP_MUL_MAT) {
        return nullptr;
    }
    const auto it = ring_weights.find(node->src[0]);
    return it == ring_weights.end() ? nullptr : &it->second;
}

bool ggml_cuda_weight_ring_has(const ggml_tensor * node) {
    return find_weight(node) != nullptr;
}

bool ggml_cuda_weight_ring_can_fuse(const ggml_tensor * node) {
    const ring_weight * w = find_weight(node);
    return w == nullptr || w->ring->entries[w->entry].weights.size() > 1;
}

void ggml_cuda_weight_ring_begin(const ggml_tensor * node, cudaStream_t stream) {
    const ring_weight * w = find_weight(node);
    if (w == nullptr || w->ring->current == w->entry) {
        return;
    }
    ggml_backend_cuda_ring & r = *w->ring;
    if (r.current != -1) {
        r.close(stream); // an eval callback has ended the graph inside of an entry
    }
    const int slot = r.entries[w->entry].slot;
    if (r.slots[slot].loaded != w->entry) {
        r.load(w->entry);
        // the start of a chain: nothing has loaded the one after it, too
        const int after = r.entries[w->entry].after;
        if (r.entries[after].slot != slot && r.slots[r.entries[after].slot].loaded != after) {
            r.load(after);
        }
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, r.slots[slot].copied, 0));
    r.current = w->entry;
}

void ggml_cuda_weight_ring_end(const ggml_tensor * node, cudaStream_t stream) {
    const ring_weight * w = find_weight(node);
    if (w == nullptr) {
        return;
    }
    ggml_backend_cuda_ring & r = *w->ring;
    GGML_ASSERT(r.current == w->entry);
    const auto & e = r.entries[w->entry];
    if (e.weights.back() != node->src[0]) {
        return;
    }
    r.close(stream);
    if (e.next != w->entry) {
        r.load(e.next);
    }
}

static ggml_backend_cuda_ring * ring_new(ggml_backend_dev_t dev, int n_slots) {
    auto * r = new ggml_backend_cuda_ring();
    r->device = -1;
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i) == dev) {
            r->device = i;
        }
    }
    GGML_ASSERT(r->device >= 0);
    ggml_cuda_set_device(r->device);
    CUDA_CHECK(cudaStreamCreateWithFlags(&r->copies, cudaStreamNonBlocking));
    r->slots.resize(n_slots);
    for (auto & s : r->slots) {
        CUDA_CHECK(cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.used,   cudaEventDisableTiming));
    }
    return r;
}

static void ring_add(ggml_backend_cuda_ring * r, int chain, int slot, ggml_tensor * const * weights, const ggml_backend_cuda_ring_src * src, int n_weights) {
    const int id = (int) r->entries.size();
    int first = id;
    int prev  = -1;
    int start = id; // of the chain
    int last  = id;
    for (int i = 0; i < id; ++i) {
        if (r->entries[i].chain != chain) {
            continue;
        }
        start = std::min(start, i);
        last  = i;
        if (r->entries[i].slot == slot) {
            first = std::min(first, i);
            prev  = i;
        }
    }
    r->entries.push_back({ chain, slot, first, start, {}, {} });
    r->entries[last].after = last == id ? start : id;
    r->entries.back().weights.assign(weights, weights + n_weights);
    r->entries.back().src    .assign(src,     src     + n_weights);
    if (prev >= 0) {
        r->entries[prev].next = id;
    }
    for (int i = 0; i < n_weights; ++i) {
        ring_weights[weights[i]] = { r, id };
    }
}

static void ring_free(ggml_backend_cuda_ring * r) {
    for (auto it = ring_weights.begin(); it != ring_weights.end();) {
        it = it->second.ring == r ? ring_weights.erase(it) : std::next(it);
    }
    ggml_cuda_set_device(r->device);
    CUDA_CHECK(cudaStreamSynchronize(r->copies));
    for (auto & s : r->slots) {
        CUDA_CHECK(cudaEventDestroy(s.copied));
        CUDA_CHECK(cudaEventDestroy(s.used));
    }
    CUDA_CHECK(cudaStreamDestroy(r->copies));
    delete r;
}

const ggml_backend_cuda_ring_i * ggml_cuda_weight_ring_interface() {
    static const ggml_backend_cuda_ring_i res = { ring_new, ring_add, ring_free };
    return &res;
}

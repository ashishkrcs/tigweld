#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    llama_pos p_min = -1;
};

// a sorted set in blocks of up to N elements: a long sequence has no tree node per cell, and adding or removing the last elements touches one block
template <typename T, size_t N = 1024>
class llama_block_set {
public:
    class const_iterator {
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type        = T;
        using difference_type   = std::ptrdiff_t;
        using pointer           = const T *;
        using reference         = const T &;

        const_iterator() = default;
        const_iterator(const llama_block_set * set, size_t b, size_t i) : set(set), b(b), i(i) {}

        reference operator*()  const { return set->blocks[b][i]; }
        pointer   operator->() const { return &set->blocks[b][i]; }

        const_iterator & operator++() {
            if (++i == set->blocks[b].size()) {
                ++b;
                i = 0;
            }
            return *this;
        }

        const_iterator & operator--() {
            if (i == 0) {
                i = set->blocks[--b].size();
            }
            --i;
            return *this;
        }

        bool operator==(const const_iterator & other) const { return b == other.b && i == other.i; }
        bool operator!=(const const_iterator & other) const { return !(*this == other); }

    private:
        const llama_block_set * set = nullptr;
        size_t b = 0;
        size_t i = 0;
    };

    bool   empty() const { return n == 0; }
    size_t size()  const { return n; }

    const T & front() const { return blocks.front().front(); }
    const T & back()  const { return blocks.back().back(); }

    const_iterator begin() const { return { this, 0, 0 }; }
    const_iterator end()   const { return { this, blocks.size(), 0 }; }

    void clear() {
        blocks.clear();
        n = 0;
    }

    // the first element that is not less than x
    const_iterator lower_bound(const T & x) const {
        if (empty() || back() < x) {
            return end();
        }
        const size_t b = find_block(x);
        const auto & v = blocks[b];
        const size_t i = std::lower_bound(v.begin(), v.end(), x) - v.begin();
        return i < v.size() ? const_iterator(this, b, i) : const_iterator(this, b + 1, 0);
    }

    // the first element that is greater than x
    const_iterator upper_bound(const T & x) const {
        auto it = lower_bound(x);
        if (it != end() && !(x < *it)) {
            ++it;
        }
        return it;
    }

    void insert(const T & x) {
        if (empty() || back() < x) {
            if (blocks.empty() || blocks.back().size() == N) {
                blocks.emplace_back();
                blocks.back().reserve(N);
            }
            blocks.back().push_back(x);
            ++n;
            return;
        }
        const size_t b = find_block(x);
        auto & v = blocks[b];
        const auto it = std::lower_bound(v.begin(), v.end(), x);
        if (it != v.end() && !(x < *it)) {
            return;
        }
        v.insert(it, x);
        ++n;
        if (v.size() > N) {
            std::vector<T> half(v.begin() + N/2, v.end());
            v.resize(N/2);
            blocks.insert(blocks.begin() + b + 1, std::move(half));
        }
    }

    // returns the number of removed elements
    size_t erase(const T & x) {
        if (empty()) {
            return 0;
        }
        const size_t b = find_block(x);
        auto & v = blocks[b];
        const auto it = std::lower_bound(v.begin(), v.end(), x);
        if (it == v.end() || x < *it) {
            return 0;
        }
        v.erase(it);
        --n;
        if (v.empty()) {
            blocks.erase(blocks.begin() + b);
        }
        return 1;
    }

private:
    // no block is empty
    std::vector<std::vector<T>> blocks;

    size_t n = 0;

    // the last block that does not start behind x, or the first block
    size_t find_block(const T & x) const {
        if (!(x < blocks.back().front())) {
            return blocks.size() - 1;
        }
        const auto it = std::upper_bound(blocks.begin(), blocks.end(), x, [](const T & a, const std::vector<T> & v) { return a < v.front(); });
        return it == blocks.begin() ? 0 : it - blocks.begin() - 1;
    }
};

// a set of cell indices as bits, with its first and last element
class llama_cell_set {
public:
    bool     empty() const { return n == 0; }
    uint32_t size()  const { return n; }
    uint32_t front() const { return first; }
    uint32_t back()  const { return last; }

    void clear() {
        std::fill(bits.begin(), bits.end(), 0);
        n = 0;
    }

    void insert(uint32_t i) {
        if (i/64 >= bits.size()) {
            bits.resize(i/64 + 1, 0);
        }
        const uint64_t bit = 1ull << (i%64);
        if (bits[i/64] & bit) {
            return;
        }
        bits[i/64] |= bit;
        first = n == 0 ? i : std::min(first, i);
        last  = n == 0 ? i : std::max(last,  i);
        ++n;
    }

    void erase(uint32_t i) {
        const uint64_t bit = 1ull << (i%64);
        if (i/64 >= bits.size() || !(bits[i/64] & bit)) {
            return;
        }
        bits[i/64] &= ~bit;
        if (--n == 0) {
            return;
        }
        if (i == first) {
            uint32_t w = i/64;
            while (bits[w] == 0) {
                ++w;
            }
            first = 64*w + ctz64(bits[w]);
        }
        if (i == last) {
            uint32_t w = i/64;
            while (bits[w] == 0) {
                --w;
            }
            uint64_t b = bits[w];
            while (b & (b - 1)) {
                b &= b - 1;
            }
            last = 64*w + ctz64(b);
        }
    }

private:
    std::vector<uint64_t> bits;

    uint32_t n     = 0;
    uint32_t first = 0;
    uint32_t last  = 0;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;
    using seq_pos_t = llama_block_set<std::pair<llama_pos, uint32_t>>;

    void reset() {
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i] =  0;
            seq[i].reset();
        }

        has_shift = false;
        n_grows   = 0;

        used.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_bits[s].clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.empty() ? 0 : used.front();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : used.back() + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            n_grows  = std::min(n_grows, idx);
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            n_grows  = std::min(n_grows, idx);
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        return false;
    }

    // remove seq_id from its cells at positions in [p0, p1)
    // return the lowest index of a cell that becomes empty, or size() if none does
    uint32_t seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        uint32_t res = size();

        // from the last cell to the first one: the end of a sequence goes without moving other elements
        std::vector<uint32_t> cells;
        const auto & sp = seq_pos[seq_id];
        for (auto it = sp.lower_bound({ p0, 0 }); it != sp.end() && it->first < p1; ++it) {
            cells.push_back(it->second);
        }
        for (size_t k = cells.size(); k-- > 0; ) {
            if (seq_rm(cells[k], seq_id)) {
                res = std::min(res, cells[k]);
            }
        }

        return res;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // the full set of sequences this cell is visible to
    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const seq_pos_t & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that contain seq_id
    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id].size();
    }

    // number of cells that contain seq_id at a position >= p_min
    uint32_t seq_n_cells(llama_seq_id seq_id, llama_pos p_min) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        return std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
    }

    // list cells in position order for a single sequence, in cell order for a union of sequences
    // one list of max `n_per_seq` for each slice, padded with -1
    // the cells of slice s at a position below slices[s].p_min are skipped
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        assert(slices.size() >= 1);

        const int64_t n_slices = (int64_t) slices.size();

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            const llama_pos pm = slices[s].p_min;

            int32_t * dst = data + s*n_per_seq;
            int32_t * end = dst + n_per_seq;

            // reusing a freed cell must not change the order of the attention sum
            if (slices[s].seq_ids.size() == 1) {
                const llama_seq_id seq_id = slices[s].seq_ids.front();
                const auto & sp = seq_pos[seq_id];

                std::fill(dst, end, -1);
                if (sp.empty()) {
                    continue;
                }

                const llama_pos base = sp.begin()->first;
                bool dense = base >= pm && int64_t(sp.back().first) - base + 1 == int64_t(sp.size());
                if (dense) {
                    GGML_ASSERT(sp.size() <= (size_t) n_per_seq);
                    const auto & bits = seq_bits[seq_id];
                    for (uint32_t w = 0; w < n_words; ++w) {
                        for (uint64_t b = bits[w]; b != 0; b &= b - 1) {
                            const int32_t i = 64*w + ctz64(b);
                            const int32_t j = pos[i] - base;
                            dense &= dst[j] < 0;
                            dst[j] = i;
                        }
                    }
                }

                // gaps and repeated positions can cancel out in the range check above
                if (!dense) {
                    for (auto it = sp.lower_bound({ pm, 0 }); it != sp.end(); ++it) {
                        GGML_ASSERT(dst < end);
                        *dst++ = it->second;
                    }
                }
                continue;
            }

            for (uint32_t w = 0; w < n_words; ++w) {
                uint64_t word = 0;
                for (const llama_seq_id seq_id : slices[s].seq_ids) {
                    const auto & bits = seq_bits[seq_id];
                    if (w < bits.size()) {
                        word |= bits[w];
                    }
                }

                for (uint64_t b = word; b != 0; b &= b - 1) {
                    const int32_t i = 64*w + ctz64(b);
                    if (pos[i] >= pm) {
                        GGML_ASSERT(dst < end);
                        *dst++ = i;
                    }
                }
            }

            std::fill(dst, end, -1);
        }
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].back().first;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    // whether the position grows from cell to cell in [0, n)
    // note: call only if these cells are not empty
    bool pos_grows(uint32_t n) const {
        assert(n <= pos.size());

        // only the cells that came since the last call are compared
        while (n_grows < n && (n_grows == 0 || pos[n_grows] > pos[n_grows - 1])) {
            ++n_grows;
        }

        return n_grows >= n;
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i]  = p;
        n_grows = std::min(n_grows, i);

        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;
        n_grows   = std::min(n_grows, i);

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += p_old - pos[i];
        n_grows   = std::min(n_grows, i);

        seq_pos_add(i);

        has_shift = true;
    }

private:
    bool has_shift = false;

    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    llama_cell_set used;

    std::vector<llama_pos> pos;

    // the positions are known to grow in [0, n_grows), see pos_grows()
    mutable uint32_t n_grows = 0;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_pos> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].front() and seq_pos[s].back() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    seq_pos_t seq_pos[LLAMA_MAX_SEQ];

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);
        GGML_UNUSED(n);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    void seq_pos_inc(llama_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;

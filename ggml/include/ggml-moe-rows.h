#pragma once

#include "ggml.h"

// How many rows of a batch each expert has that a lookup table maps to the device. The host knows it before the launch, so a kernel can plan its tiles with it.
// The device copy of the table points to it from its op_params, the owner keeps it until the next copy of the same table.

struct ggml_moe_rows {
    int32_t n;       // experts with rows
    int32_t n_rows;  // the sum of their rows
    const int32_t * pos;  // [n] value of the table
    const int32_t * rows; // [n]

    // the experts are on their way: before the first kernel that reads them, the queue waits until the number is value or more. NULL if they are there
    void     * number;
    uint32_t   value;
    int32_t  * n_waits;                // the kernels count their waits here
    bool    (* written)(void * data);  // true if the other queue has the write
    void     * data;
};

#define GGML_MOE_ROWS_MAGIC 0x4d6f6552

struct ggml_moe_rows_param {
    int32_t magic;
    int32_t pad;
    const struct ggml_moe_rows * rows;
};

#ifdef __cplusplus
#include <cstring>

static_assert(sizeof(ggml_moe_rows_param) <= GGML_MAX_OP_PARAMS, "no room for ggml_moe_rows_param");

// rows == nullptr: the kernels have to look at the table
static inline void ggml_moe_rows_set(struct ggml_tensor * table, const struct ggml_moe_rows * rows) {
    ggml_moe_rows_param p = { rows != nullptr ? GGML_MOE_ROWS_MAGIC : 0, 0, rows };
    memcpy(table->op_params, &p, sizeof(p));
}

// the lookup of ids: a GET_ROWS from a table, ids can be a view of it
static inline const struct ggml_tensor * ggml_moe_rows_lookup(const struct ggml_tensor * ids) {
    while (ids != nullptr && (ids->op == GGML_OP_RESHAPE || ids->op == GGML_OP_VIEW)) {
        ids = ids->src[0];
    }
    return ids != nullptr && ids->op == GGML_OP_GET_ROWS && ids->src[0]->op == GGML_OP_NONE ? ids : nullptr;
}

// ids: the values of the table for a batch
static inline const struct ggml_moe_rows * ggml_moe_rows_get(const struct ggml_tensor * ids) {
    const ggml_tensor * lookup = ggml_moe_rows_lookup(ids);
    if (lookup == nullptr) {
        return nullptr;
    }
    ggml_moe_rows_param p;
    memcpy(&p, lookup->src[0]->op_params, sizeof(p));
    return p.magic == GGML_MOE_ROWS_MAGIC ? p.rows : nullptr;
}

// the owner of the table sets the rows before each launch of this lookup: the plan of the graph can rely on them
static inline void ggml_moe_rows_promise(const struct ggml_tensor * ids) {
    ggml_tensor * lookup = (ggml_tensor *) ggml_moe_rows_lookup(ids);
    GGML_ASSERT(lookup != nullptr);
    const int32_t magic = GGML_MOE_ROWS_MAGIC;
    memcpy(lookup->op_params, &magic, sizeof(magic));
}

static inline bool ggml_moe_rows_promised(const struct ggml_tensor * ids) {
    const ggml_tensor * lookup = ggml_moe_rows_lookup(ids);
    int32_t magic = 0;
    if (lookup != nullptr) {
        memcpy(&magic, lookup->op_params, sizeof(magic));
    }
    return magic == GGML_MOE_ROWS_MAGIC;
}
#endif

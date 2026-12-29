// matmuls of large batches with packed inputs, for Turing GPUs
// - the weights and the activations are packed first, in the order in which the registers of a warp need them. So the kernel of the product has no decoder, no shared memory and no barrier, and it is the same for all types
// - a warp makes the product of 48 rows and 64 tokens, a block 96 rows and 256 tokens
// - a step has 32 columns, a slot of a step has the products of 16 rows and 16 tokens. A wall behind each slot keeps the compiler from changing the order
// - the weights stay exact: int8 values with one scale per 32 columns. The activations get one scale per 256 columns
#pragma once

#include "mmq.cuh"

constexpr int PACKED_NX     = 6; // groups of 8 rows of a warp
constexpr int PACKED_NY     = 8; // groups of 8 tokens of a warp
constexpr int PACKED_ROWS   = 8*PACKED_NX;
constexpr int PACKED_TOKENS = 8*PACKED_NY;
constexpr int PACKED_NWX    = 2; // warps of a block
constexpr int PACKED_NWY    = 4;

// The products start with this value instead of 0, so the sum is a float without a conversion. Every other step has the negative value and negative activations, then the start values nearly cancel out
// They come from memory, because the compiler would load a constant again for each product
constexpr float PACKED_START = 12582912.0f;

static __device__ float packed_start[4] = { PACKED_START, PACKED_START, -PACKED_START, -PACKED_START };

// 48 rows x 32 columns
struct alignas(128) packed_rows {
    int4   a[PACKED_NX/2][32]; // [p][lane]: rows 16*p + lane/4: .x columns 0-15, .y columns 16-31. Rows 16*p + 8 + lane/4: .z and .w
    float2 f[PACKED_NX/2][8];  // [p][i]: scales of the rows 16*p + i and 16*p + 8 + i
};

// the start values of 256 columns with the scales of the weights
struct packed_sums {
    float2 k[PACKED_NX/2][8];
};

// 64 tokens x 32 columns. The inputs of a product must be in different register banks, so the halves have the other order here
struct packed_step {
    int4 q[PACKED_NY/2][32]; // [j][lane]: tokens 16*j + lane/4: .y columns 0-15, .x columns 16-31. Tokens 16*j + 8 + lane/4: .w and .z
};

// scale of 256 columns / scale of the next 256 columns, for the last ones the scale itself
struct packed_scale {
    float4 r[PACKED_NY/2][4]; // [j][c]: tokens 16*j + 2*c, 16*j + 2*c + 1, 16*j + 8 + 2*c, 16*j + 8 + 2*c + 1
};

// nb: number of columns/256. Each group has a step of zeros in front and behind. The loop reads one step more, so the memory has one more at the end
static constexpr int64_t packed_steps(const int64_t n_groups, const int64_t nb) {
    return n_groups*(nb*8 + 2);
}

template <ggml_type type>
static __global__ void packed_weights_kernel(const char * __restrict__ x, packed_rows * __restrict__ dst, packed_sums * __restrict__ sums, const int n_rows, const int n_groups, const int nb, const int stride) {
    constexpr int J  = 64;
    constexpr int I  = ggml_cuda_mmq_get_I(type, J, true, GGML_PREC_Q8);
    constexpr int S  = ggml_cuda_mmq_get_sram_stride(type, J, true, GGML_PREC_Q8);
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    static_assert(I == 128 && ggml_cuda_mmq_get_nthreads(type, J, true, GGML_PREC_Q8) == 256, "bad tile");
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, true, GGML_PREC_Q8, false>();

    static __shared__ __align__(16) int tile[I*S + ggml_cuda_mmq_get_table_size(type)];
    if constexpr (ggml_cuda_mmq_get_table_size(type) > 0) {
        ggml_cuda_mmq_load_table<type, J, true>(tile);
        __syncthreads();
    }
    const int row0 = blockIdx.x*I;
    const int kb   = blockIdx.y;
    // the loader needs at least one row, a block without rows writes only zeros
    if (row0 < n_rows) {
        load_tiles(x, nullptr, tile, row0*stride + kb*(256/qk), n_rows - row0 - 1, stride);
    }
    __syncthreads();

    const int part  = blockIdx.x*(I/16) + threadIdx.y;
    const int group = part/(PACKED_NX/2);
    const int p     = part%(PACKED_NX/2);
    if (group >= n_groups) {
        return;
    }
    const int lane = threadIdx.x;
    packed_rows * o = dst + (int64_t) group*(nb*8 + 2);

    const int   r0  = threadIdx.y*16 + lane/4;
    const int   m0  = row0 + r0     < n_rows ? -1 : 0;
    const int   m1  = row0 + r0 + 8 < n_rows ? -1 : 0;
    const int * v0  = tile + r0*S + lane%4;
    const int * v1  = v0 + 8*S;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        o[1 + kb*8 + s].a[p][lane] = make_int4(v0[s*8] & m0, v0[s*8 + 4] & m0, v1[s*8] & m1, v1[s*8 + 4] & m1);
    }

    const int     i  = lane%8;
    const int     r1 = threadIdx.y*16 + i;
    const bool    b0 = row0 + r1     < n_rows;
    const bool    b1 = row0 + r1 + 8 < n_rows;
    const float * f0 = (const float *) tile + r1*S + 64;
    const float * f1 = f0 + 8*S;
#pragma unroll
    for (int s = lane/8; s < 8; s += 4) {
        o[1 + kb*8 + s].f[p][i] = make_float2(b0 ? f0[s] : 0.0f, b1 ? f1[s] : 0.0f);
    }
    if (lane < 8) {
        double k0 = 0.0;
        double k1 = 0.0;
        for (int s = 0; s < 8; ++s) {
            k0 += s%2 ? (double) f0[s] : -(double) f0[s];
            k1 += s%2 ? (double) f1[s] : -(double) f1[s];
        }
        sums[(int64_t) group*nb + kb].k[p][i] = make_float2(b0 ? (float) (k0*PACKED_START) : 0.0f, b1 ? (float) (k1*PACKED_START) : 0.0f);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (kb == (e ? nb - 1 : 0)) {
            o[e*(nb*8 + 1)].a[p][lane] = make_int4(0, 0, 0, 0);
            if (lane < 8) {
                o[e*(nb*8 + 1)].f[p][i] = make_float2(0.0f, 0.0f);
            }
        }
    }
}

static __device__ __forceinline__ int packed_bytes(const float4 & v, const float inv) {
    const uint32_t a = __float_as_uint(__fmaf_rn(v.x, inv, PACKED_START));
    const uint32_t b = __float_as_uint(__fmaf_rn(v.y, inv, PACKED_START));
    const uint32_t c = __float_as_uint(__fmaf_rn(v.z, inv, PACKED_START));
    const uint32_t d = __float_as_uint(__fmaf_rn(v.w, inv, PACKED_START));
    return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

// a block has 16 tokens, a warp two of them
static __global__ void packed_tokens_kernel(const float * __restrict__ x, packed_step * __restrict__ y, packed_scale * __restrict__ r, const int64_t stride, const int n_tokens, const int nb) {
    const int lane = threadIdx.x;
    const int b    = lane%4;
    const int s    = lane/4;
    const int i    = threadIdx.y;
    const int g    = blockIdx.x/(PACKED_NY/2);
    const int j    = blockIdx.x%(PACKED_NY/2);
    const int t0   = blockIdx.x*16 + i;

    packed_step  * o = y + (int64_t) g*(nb*8 + 2);
    packed_scale * q = r + (int64_t) g*nb;
    const float * x0 = x + t0*stride + s*32 + b*4;
    const float * x1 = x0 + 8*stride;
    const bool    b0 = t0     < n_tokens;
    const bool    b1 = t0 + 8 < n_tokens;

    if (s < 2) {
        o[s*(nb*8 + 1)].q[j][i*4 + b] = make_int4(0, 0, 0, 0);
    }
    const auto put = [&](const int k, const float v0, const float v1) {
        if (lane < 2) {
            ((float *) &q[k].r[j][i/2])[lane*2 + i%2] = lane ? v1 : v0;
        }
    };
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // the scale of zeros in front of the first other value, so small that the rounding of their sums has no effect
    float d0 = 1e-22f;
    float d1 = 1e-22f;
    for (int k = 0; k < nb; ++k) {
        const float4 v0 = b0 ? *(const float4 *) (x0 + k*256)      : zero;
        const float4 v1 = b0 ? *(const float4 *) (x0 + k*256 + 16) : zero;
        const float4 v2 = b1 ? *(const float4 *) (x1 + k*256)      : zero;
        const float4 v3 = b1 ? *(const float4 *) (x1 + k*256 + 16) : zero;
        const auto peak = [](const float4 & v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); };
        float p0 = fmaxf(peak(v0), peak(v1));
        float p1 = fmaxf(peak(v2), peak(v3));
#pragma unroll
        for (int n = 16; n > 0; n /= 2) {
            p0 = fmaxf(p0, __shfl_xor_sync(0xffffffff, p0, n));
            p1 = fmaxf(p1, __shfl_xor_sync(0xffffffff, p1, n));
        }
        const float n0 = p0 > 1e-20f ? p0*(1.0f/127.0f) : d0;
        const float n1 = p1 > 1e-20f ? p1*(1.0f/127.0f) : d1;
        if (k > 0) {
            put(k - 1, d0/n0, d1/n1);
        }
        d0 = n0;
        d1 = n1;
        const float sign = s%2 ? 1.0f : -1.0f;
        const float i0   = sign/n0;
        const float i1   = sign/n1;
        o[1 + k*8 + s].q[j][i*4 + b] = make_int4(packed_bytes(v1, i0), packed_bytes(v0, i0), packed_bytes(v3, i1), packed_bytes(v2, i1));
    }
    put(nb - 1, d0, d1);
}

static __device__ __forceinline__ void packed_mma(int & d0, int & d1, const int a, const int b, const int c0, const int c1) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};" : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

static __device__ __forceinline__ int4 packed_load4(const void * p) {
    int4 r;
    asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ float4 packed_load4f(const void * p) {
    float4 r;
    asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ float2 packed_load2f(const void * p) {
    float2 r;
    asm("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
    return r;
}

// it does nothing, but the compiler moves no instruction over it
static __device__ __forceinline__ void packed_wall() {
    asm volatile("pmevent 0;");
}

// start: packed_start
__launch_bounds__(256, 1)
static __global__ void packed_mul_mat_kernel(
        const packed_rows * __restrict__ x, const packed_sums * __restrict__ e, const packed_step * __restrict__ y, const packed_scale * __restrict__ r,
        float * __restrict__ dst, const int * __restrict__ start, const int n_rows, const int n_tokens, const int nb, const int64_t stride_dst) {
    constexpr int NX = PACKED_NX;
    constexpr int NY = PACKED_NY;
    constexpr int NP = NX/2;
    constexpr int NQ = NY/2;
    constexpr int NS = NP*NQ; // slots of a step

    const int lane = threadIdx.x;
    const int gx   = blockIdx.x*PACKED_NWX + threadIdx.y%PACKED_NWX;
    const int gy   = blockIdx.y*PACKED_NWY + threadIdx.y/PACKED_NWX;
    if (gx*PACKED_ROWS >= n_rows || gy*PACKED_TOKENS >= n_tokens) {
        return;
    }

    const char * xa = (const char *) (x + (int64_t) gx*(nb*8 + 2)) + lane*sizeof(int4);
    const char * xf = (const char *) (x + (int64_t) gx*(nb*8 + 2)) + offsetof(packed_rows, f) + lane/4*sizeof(float2);
    const char * ya = (const char *) (y + (int64_t) gy*(nb*8 + 2)) + lane*sizeof(int4);
    const char * xe = (const char *) (e + (int64_t) gx*nb) + lane/4*sizeof(float2);
    const char * yr = (const char *) (r + (int64_t) gy*nb) + lane%4*sizeof(float4);

    int bias[2][2];
    asm volatile("ld.global.b32 %0, [%4]; ld.global.b32 %1, [%4+4]; ld.global.b32 %2, [%4+8]; ld.global.b32 %3, [%4+12];"
        : "=r"(bias[0][0]), "=r"(bias[0][1]), "=r"(bias[1][0]), "=r"(bias[1][1]) : "l"(start));

    int4   a[2][NP]; // two sets of inputs: one is in use while the other one is loaded
    float2 f[2][NP];
    int4   q[2][NQ];
    float4 g[NQ];
    float2 k[NP];
    float  acc[NX][NY][2];
    int    c[2][2][2]; // the products of the slot before
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        a[0][p] = make_int4(0, 0, 0, 0);
        f[0][p] = f[1][p] = k[p] = make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        q[0][j] = make_int4(0, 0, 0, 0);
        g[j]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int i = 0; i < NX*NY*2; ++i) {
        ((float *) acc)[i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ((int *) c)[i] = 0;
    }

    // adds the products of a slot
    const auto add = [&](const int slot, const float2 & s) {
        const int p = slot/NQ;
        const int j = slot%NQ;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    acc[2*p + i][2*j + t][l] = __fmaf_rn(__int_as_float(c[i][t][l]), i ? s.y : s.x, acc[2*p + i][2*j + t][l]);
                }
            }
        }
    };
    // takes the start values out of half of the sums of a slot and gives them the scale of the next 256 columns
    const auto turn = [&](const int slot, const int t) {
        const int p = slot/NQ;
        const int j = slot%NQ;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float ki = i ? k[p].y : k[p].x;
            acc[2*p + i][2*j + t][0] = (acc[2*p + i][2*j + t][0] - ki)*(t ? g[j].z : g[j].x);
            acc[2*p + i][2*j + t][1] = (acc[2*p + i][2*j + t][1] - ki)*(t ? g[j].w : g[j].y);
        }
    };
    // h: the set of inputs. pair: 0 and 1 are the two steps in which the sums change to the next 256 columns. ends: the last step of 256 columns
    const auto step = [&](const int h, const int pair, const bool ends) {
#pragma unroll
        for (int slot = 0; slot < NS; ++slot) {
            const int p = slot/NQ;
            const int j = slot%NQ;
            int n[2][2][2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int b0 = t ? q[h][j].w : q[h][j].y;
                packed_mma(n[0][t][0], n[0][t][1], a[h][p].x, b0, bias[h][0], bias[h][1]);
                packed_mma(n[1][t][0], n[1][t][1], a[h][p].z, b0, bias[h][0], bias[h][1]);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int b1 = t ? q[h][j].z : q[h][j].x;
                packed_mma(n[0][t][0], n[0][t][1], a[h][p].y, b1, n[0][t][0], n[0][t][1]);
                packed_mma(n[1][t][0], n[1][t][1], a[h][p].w, b1, n[1][t][0], n[1][t][1]);
            }
            if (slot > 0) {
                add(slot - 1, f[h][(slot - 1)/NQ]);
            } else {
                add(NS - 1, f[1 - h][NP - 1]);
            }
            if (pair >= 0) {
#pragma unroll
                for (int i = 0; i < 2*NS; ++i) {
                    if ((i > 1 ? i : 1) == pair*NS + slot) {
                        turn(i/2, i%2);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    c[i][t][0] = n[i][t][0];
                    c[i][t][1] = n[i][t][1];
                }
            }
            // the inputs of the next step, as soon as their registers are free
            if (slot >= 1 && slot <= NQ) {
                q[1 - h][slot - 1] = packed_load4(ya + (h + 1)*sizeof(packed_step) + (slot - 1)*sizeof(int4)*32);
                if (ends) {
                    g[slot - 1] = packed_load4f(yr + (slot - 1)*sizeof(float4)*4);
                }
            }
            if (slot >= 1 && slot <= NP) {
                a[1 - h][slot - 1] = packed_load4 (xa + (h + 1)*sizeof(packed_rows) + (slot - 1)*sizeof(int4)*32);
                f[1 - h][slot - 1] = packed_load2f(xf + (h + 1)*sizeof(packed_rows) + (slot - 1)*sizeof(float2)*8);
                if (ends) {
                    k[slot - 1] = packed_load2f(xe + (slot - 1)*sizeof(float2)*8);
                }
            }
            packed_wall();
        }
    };

#pragma unroll 1
    for (int b = 0; ; ++b) {
        step(0, 0, false);
        step(1, 1, false);
        xa += 2*sizeof(packed_rows);
        xf += 2*sizeof(packed_rows);
        ya += 2*sizeof(packed_step);
        if (b == nb) {
            break;
        }
#pragma unroll 1
        for (int i = 0; i < 3; ++i) {
            step(0, -1, false);
            step(1, -1, i == 2);
            xa += 2*sizeof(packed_rows);
            xf += 2*sizeof(packed_rows);
            ya += 2*sizeof(packed_step);
        }
        xe += sizeof(packed_sums);
        yr += sizeof(packed_scale);
    }

    const int64_t r0 = (int64_t) gx*PACKED_ROWS   + lane/4;
    const int64_t t0 = (int64_t) gy*PACKED_TOKENS + lane%4*2;
#pragma unroll
    for (int t = 0; t < NY; ++t) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int64_t token = t0 + 8*t + l;
            if (token < n_tokens) {
#pragma unroll
                for (int s = 0; s < NX; ++s) {
                    if (r0 + 8*s < n_rows) {
                        dst[token*stride_dst + r0 + 8*s] = acc[s][t][l];
                    }
                }
            }
        }
    }
}

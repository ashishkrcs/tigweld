#include "moe-relu-op.cuh"

#include <cstdint>

// The host keeps the down matrices of the routed experts by columns, see ggml_cpu_moe_relu_to_columns: as many bytes as in the model file, in another order.
// The kernels of the device need the blocks of the model file. So the matrix comes to the device as it is in host memory and gets its rows here.

struct moe_rows_args {
    const uint8_t * src[GGML_CUDA_MOE_ROWS_MAX];
    uint8_t       * dst[GGML_CUDA_MOE_ROWS_MAX];
    int n_rows;
    int n_blocks; // per row
};

// see form in moe-relu-x86.h
template <ggml_type T> struct moe_rows_form;
template <> struct moe_rows_form<GGML_TYPE_IQ2_XXS> { static constexpr int n_idx = 1, hi_bits = 0, n_sign = 7, n_scale =  8, size = sizeof(block_iq2_xxs); };
template <> struct moe_rows_form<GGML_TYPE_IQ2_XS>  { static constexpr int n_idx = 1, hi_bits = 1, n_sign = 7, n_scale = 16, size = sizeof(block_iq2_xs);  };
template <> struct moe_rows_form<GGML_TYPE_IQ2_S>   { static constexpr int n_idx = 1, hi_bits = 2, n_sign = 8, n_scale = 16, size = sizeof(block_iq2_s);   };
template <> struct moe_rows_form<GGML_TYPE_IQ3_XXS> { static constexpr int n_idx = 2, hi_bits = 0, n_sign = 7, n_scale =  8, size = sizeof(block_iq3_xxs); };
template <> struct moe_rows_form<GGML_TYPE_IQ3_S>   { static constexpr int n_idx = 2, hi_bits = 1, n_sign = 8, n_scale =  8, size = sizeof(block_iq3_s);   };

// 4 x 4 bytes
static __device__ __forceinline__ void moe_rows_transpose_bytes(const uint32_t * v, uint32_t * t) {
    const uint32_t a = __byte_perm(v[0], v[1], 0x5140), b = __byte_perm(v[0], v[1], 0x7362);
    const uint32_t c = __byte_perm(v[2], v[3], 0x5140), d = __byte_perm(v[2], v[3], 0x7362);
    t[0] = __byte_perm(a, c, 0x5410);
    t[1] = __byte_perm(a, c, 0x7632);
    t[2] = __byte_perm(b, d, 0x5410);
    t[3] = __byte_perm(b, d, 0x7632);
}

// 8 x 8 bits, x has the bytes 0 to 3
static __device__ __forceinline__ void moe_rows_transpose_bits(uint32_t & x, uint32_t & y) {
    uint32_t t;
    t = (x ^ (x >>  7)) & 0x00aa00aa; x ^= t ^ (t <<  7);
    t = (y ^ (y >>  7)) & 0x00aa00aa; y ^= t ^ (t <<  7);
    t = (x ^ (x >> 14)) & 0x0000cccc; x ^= t ^ (t << 14);
    t = (y ^ (y >> 14)) & 0x0000cccc; y ^= t ^ (t << 14);
    t = (x ^ (y <<  4)) & 0xf0f0f0f0; x ^= t; y ^= t >> 4;
}

// a warp has 32 rows of two blocks: with an even number of blocks all words of the result are aligned
template <ggml_type T>
static __global__ void moe_down_to_rows(const moe_rows_args a) {
    using F = moe_rows_form<T>;
    constexpr int NW = (F::size - 2)/4; // words of a block after its scale

    const int nr         = a.n_rows;
    const int offs_scale = 2*nr;
    const int offs_group = offs_scale + F::n_scale*nr/2;
    const int offs_hi    = F::n_idx*nr;
    const int offs_sign  = offs_hi + F::n_idx*F::hi_bits*nr/8;
    const int size_group = offs_sign + F::n_sign*nr/8;

    const int warp = threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int r0   = blockIdx.x*256 + warp*32;
    if (r0 >= nr) {
        return;
    }
    const int r = r0 + lane;

    __shared__ uint4    s_bytes[8][F::n_idx + 1][32][2]; // for each group of 8 columns a byte per row: the indices, then the signs
    __shared__ uint32_t s_hi[8][2][32];

    uint32_t w[2][NW];
    uint32_t d[2];
    for (int k = 0; k < 2; ++k) {
        const uint8_t * p = a.src[blockIdx.z] + (size_t) (2*blockIdx.y + k)*F::size*nr;

        // the lane is a group of 8 columns
        {
            const uint8_t * q = p + offs_group + lane*size_group;
            for (int j = 0; j < F::n_idx; ++j) {
                const uint4 * l = (const uint4 *) (q + j*nr + r0);
                s_bytes[warp][j][lane][0] = l[0];
                s_bytes[warp][j][lane][1] = l[1];
            }
            if constexpr (F::hi_bits == 1) {
                for (int j = 0; j < F::n_idx; ++j) {
                    s_hi[warp][j][lane] = *(const uint32_t *) (q + offs_hi + j*(nr/8) + r0/8);
                }
            }
            if constexpr (F::hi_bits == 2) {
                const uint2 h = *(const uint2 *) (q + offs_hi + r0/4);
                s_hi[warp][0][lane] = h.x;
                s_hi[warp][1][lane] = h.y;
            }
            uint32_t v[8];
            for (int u = 0; u < 8; ++u) {
                v[u] = u < F::n_sign ? *(const uint32_t *) (q + offs_sign + u*(nr/8) + r0/8) : 0;
            }
            uint32_t x[4], y[4];
            moe_rows_transpose_bytes(v,     x);
            moe_rows_transpose_bytes(v + 4, y);
            for (int i = 0; i < 4; ++i) {
                moe_rows_transpose_bits(x[i], y[i]);
            }
            s_bytes[warp][F::n_idx][lane][0] = make_uint4(x[0], y[0], x[1], y[1]);
            s_bytes[warp][F::n_idx][lane][1] = make_uint4(x[2], y[2], x[3], y[3]);
        }
        __syncwarp();

        // the lane is a row
        d[k] = ((const uint16_t *) p)[r];
        uint32_t scales[2] = { 0, 0 };
        for (int i = 0; i < F::n_scale; ++i) {
            scales[i/8] |= (uint32_t) (p[offs_scale + i*(nr/2) + r/2] >> 4*(r%2) & 15) << 4*(i%8);
        }
        const uint8_t * lo = (const uint8_t *) s_bytes[warp][0]        + lane;
        const uint8_t * l1 = (const uint8_t *) s_bytes[warp][F::n_idx/2] + lane; // of the second indices, if there are any
        const uint8_t * sg = (const uint8_t *) s_bytes[warp][F::n_idx] + lane;
        const auto bytes = [](const uint8_t * b, int g) {
            return (uint32_t) b[32*g] | (uint32_t) b[32*g + 32] << 8 | (uint32_t) b[32*g + 64] << 16 | (uint32_t) b[32*g + 96] << 24;
        };
        const auto signs7 = [&](int i) {
            const int g = 4*i;
            return (uint32_t) sg[32*g] | (uint32_t) sg[32*g + 32] << 7 | (uint32_t) sg[32*g + 64] << 14 | (uint32_t) sg[32*g + 96] << 21 | (scales[0] >> 4*i & 15) << 28;
        };
        if constexpr (T == GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[k][2*i]     = bytes(lo, 4*i);
                w[k][2*i + 1] = signs7(i);
            }
        }
        if constexpr (T == GGML_TYPE_IQ2_XS) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t v = 0;
                for (int m = 0; m < 2; ++m) {
                    const int g = 2*i + m;
                    v |= ((uint32_t) lo[32*g] | (s_hi[warp][0][g] >> lane & 1) << 8 | (uint32_t) sg[32*g] << 9) << 16*m;
                }
                w[k][i] = v;
            }
            w[k][16] = scales[0];
            w[k][17] = scales[1];
        }
        if constexpr (T == GGML_TYPE_IQ2_S) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[k][i]     = bytes(lo, 4*i);
                w[k][8 + i] = bytes(sg, 4*i);
            }
            const uint32_t * h = s_hi[warp][lane/16];
            for (int i = 0; i < 2; ++i) {
                uint32_t v = 0;
                for (int g = 0; g < 16; ++g) {
                    v |= (h[16*i + g] >> 2*(lane%16) & 3) << 2*g;
                }
                w[k][16 + i] = v;
            }
            w[k][18] = scales[0];
            w[k][19] = scales[1];
        }
        if constexpr (T == GGML_TYPE_IQ3_XXS || T == GGML_TYPE_IQ3_S) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int g = 2*i;
                w[k][i] = (uint32_t) lo[32*g] | (uint32_t) l1[32*g] << 8 | (uint32_t) lo[32*g + 32] << 16 | (uint32_t) l1[32*g + 32] << 24;
            }
        }
        if constexpr (T == GGML_TYPE_IQ3_XXS) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[k][16 + i] = signs7(i);
            }
        }
        if constexpr (T == GGML_TYPE_IQ3_S) {
            for (int i = 0; i < 2; ++i) {
                uint32_t v = 0;
                for (int g = 0; g < 16; ++g) {
                    v |= ((s_hi[warp][0][16*i + g] >> lane & 1) | (s_hi[warp][1][16*i + g] >> lane & 1) << 1) << 2*g;
                }
                w[k][16 + i] = v;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[k][18 + i] = bytes(sg, 4*i);
            }
            w[k][26] = scales[0];
        }
        __syncwarp();
    }

    uint32_t * o = (uint32_t *) (a.dst[blockIdx.z] + ((size_t) r*a.n_blocks + 2*blockIdx.y)*F::size);
    o[0] = d[0] | w[0][0] << 16;
#pragma unroll
    for (int i = 1; i < NW; ++i) {
        o[i] = w[0][i - 1] >> 16 | w[0][i] << 16;
    }
    o[NW] = w[0][NW - 1] >> 16 | d[1] << 16;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        o[NW + 1 + i] = w[1][i];
    }
}

bool ggml_cuda_moe_down_to_rows(cudaStream_t stream, ggml_type type, int64_t n_rows, int64_t n, int count, const void * const * src, void * const * dst) {
    if (n_rows % 128 != 0 || n % (2*QK_K) != 0 || count > GGML_CUDA_MOE_ROWS_MAX) { // the kernel reads 16 bytes at once
        return false;
    }
    moe_rows_args a = {};
    a.n_rows   = (int) n_rows;
    a.n_blocks = (int) (n/QK_K);
    for (int i = 0; i < count; ++i) {
        a.src[i] = (const uint8_t *) src[i];
        a.dst[i] = (uint8_t *) dst[i];
    }
    const auto launch = [&](auto kernel) {
        if (count > 0) {
            const dim3 grid((uint32_t) ((n_rows + 255)/256), (uint32_t) (a.n_blocks/2), (uint32_t) count);
            kernel<<<grid, 256, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        } else {
            // this loads the kernel. Its first launch would do it, and that can wait until all queues are done, also one that waits for this kernel
            cudaFuncAttributes attr;
            CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // An SM must be idle to change its split of cache and shared memory. Without this wish the kernel can need a split that no SM has while another kernel waits for the host.
            // Then it does not start, and if the host waits for it nothing goes on
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1));
#endif
        }
        return true;
    };
    switch (type) {
        case GGML_TYPE_IQ2_XXS: return launch(moe_down_to_rows<GGML_TYPE_IQ2_XXS>);
        case GGML_TYPE_IQ2_XS:  return launch(moe_down_to_rows<GGML_TYPE_IQ2_XS>);
        case GGML_TYPE_IQ2_S:   return launch(moe_down_to_rows<GGML_TYPE_IQ2_S>);
        case GGML_TYPE_IQ3_XXS: return launch(moe_down_to_rows<GGML_TYPE_IQ3_XXS>);
        case GGML_TYPE_IQ3_S:   return launch(moe_down_to_rows<GGML_TYPE_IQ3_S>);
        default:                return false;
    }
}

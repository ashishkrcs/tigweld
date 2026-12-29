#pragma once

#include "mmq-load-tiles.cuh"
#include "mmvq-lane.cuh"

// Loader of the x tile for the IQ2 and IQ3 types, for the MMA tiles of NVIDIA GPUs. The tile has the same bits as the one of the loaders in mmq-load-tiles.cuh, but it is ready sooner:
// - the lanes need different entries of the grid. In global memory each of them costs the load of a cache line, so a block copies the grid to shared memory behind the tile
// - 8 lanes share a row of 256 values. One load of 16 bytes per lane gets all its bytes, then the lanes exchange them through the place of the row in the tile

// 256 values of a row in shared memory
struct mmq_grid_block {
    const int * p;
    int         off; // of the first byte, a multiple of 2

    // 4 bytes from byte o on, o is a multiple of 2
    __device__ __forceinline__ uint32_t word(const int o) const {
        const int   a = off + o;
        const int * w = p + (a >> 2);
        return __funnelshift_r(w[0], w[1], 8*(a & 3));
    }

    __device__ __forceinline__ uint2 words(const int o) const {
        const int      a = off + o;
        const int    * w = p + (a >> 2);
        const uint32_t m = w[1];
        return make_uint2(__funnelshift_r(w[0], m, 8*(a & 3)), __funnelshift_r(m, w[2], 8*(a & 3)));
    }

    __device__ __forceinline__ uint32_t byte(const int o) const {
        return ((const uint8_t *) p)[off + o];
    }

    __device__ __forceinline__ float half(const int o) const {
        return __half2float(__ushort_as_half(*(const unsigned short *) ((const char *) p + off + o)));
    }
};

// read: gets the bytes of the values 32*k to 32*k + 31
// values: these values as int8, returns their scale
template <ggml_type type> struct mmq_grid {
    static constexpr int bs = 0;
};

// 8 values of an IQ2 type. The bytes 0 to 2 of lut are the int8 values for the grid values 8, 25, 43
static __device__ __forceinline__ void mmq_grid_iq2_values(const uint32_t code, const uint32_t signs, const uint32_t lut, uint32_t * v) {
    const uint32_t e   = code ^ (((signs*0x08040201u) >> 1) & 0x44444444u);
    const uint32_t neg = 0x01010100u - lut;
    const uint32_t a   = lane_prmt(lut, neg, e);       // values 3 7 2 6
    const uint32_t b   = lane_prmt(lut, neg, e >> 16); // values 1 5 0 4
    v[0] = lane_prmt(a, b, 0x0246);
    v[1] = lane_prmt(a, b, 0x1357);
}

template <> struct mmq_grid<GGML_TYPE_IQ2_XXS> {
    static constexpr int bs = sizeof(block_iq2_xxs);

    uint2 q;
    float d;

    __device__ __forceinline__ void read(const mmq_grid_block & b, const int k) {
        d = b.half(0);
        q = b.words(2 + 8*k);
    }

    __device__ __forceinline__ float values(const uint32_t * table, uint32_t (&v)[8]) const {
        const uint32_t signs = lane_even(lane_spread7(q.y));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            mmq_grid_iq2_values(table[(q.x >> 8*l) & 0xFF], (signs >> 8*l) & 0xFF, 0x002B1908u, v + 2*l);
        }
        return d*(int) ((q.y >> 27) | 1)*0.125f;
    }
};

// one int8 block has two groups of 16 values with scales of their own, see iq2_scale_pairs
struct mmq_grid_pair {
    uint32_t lut[2];
    float    scale;

    __device__ __forceinline__ mmq_grid_pair(const uint32_t * table, const uint32_t i) {
        const uint2 p = ((const uint2 *) table)[i];
        lut[0] = p.x;
        lut[1] = __funnelshift_r(p.x, p.y, 24);
        scale  = __half2float(__ushort_as_half((unsigned short) (p.y >> 16)));
    }
};

template <> struct mmq_grid<GGML_TYPE_IQ2_XS> {
    static constexpr int bs = sizeof(block_iq2_xs);

    uint2    q;
    uint32_t sc;
    float    d;

    __device__ __forceinline__ void read(const mmq_grid_block & b, const int k) {
        d  = b.half(0);
        q  = b.words(2 + 8*k);
        sc = b.byte(66 + k);
    }

    __device__ __forceinline__ float values(const uint32_t * table, uint32_t (&v)[8]) const {
        const mmq_grid_pair pair(table + 512, sc);
        const uint32_t signs = lane_even(((q.x >> 9) & 0x007F007Fu) | ((q.y >> 1) & 0x7F007F00u)); // of the entries 0, 2, 1, 3
        mmq_grid_iq2_values(table[(q.x >>  0) & 0x1FF], (signs >>  0) & 0xFF, pair.lut[0], v + 0);
        mmq_grid_iq2_values(table[(q.x >> 16) & 0x1FF], (signs >> 16) & 0xFF, pair.lut[0], v + 2);
        mmq_grid_iq2_values(table[(q.y >>  0) & 0x1FF], (signs >>  8) & 0xFF, pair.lut[1], v + 4);
        mmq_grid_iq2_values(table[(q.y >> 16) & 0x1FF], (signs >> 24) & 0xFF, pair.lut[1], v + 6);
        return d*pair.scale;
    }
};

template <> struct mmq_grid<GGML_TYPE_IQ2_S> {
    static constexpr int bs = sizeof(block_iq2_s);

    uint32_t q, signs, qh, sc;
    float    d;

    __device__ __forceinline__ void read(const mmq_grid_block & b, const int k) {
        d     = b.half(0);
        q     = b.word( 2 + 4*k);
        signs = b.word(34 + 4*k);
        qh    = b.byte(66 + k);
        sc    = b.byte(74 + k);
    }

    __device__ __forceinline__ float values(const uint32_t * table, uint32_t (&v)[8]) const {
        const mmq_grid_pair pair(table + 1024, sc);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            mmq_grid_iq2_values(table[((q >> 8*l) & 0xFF) | ((qh << (8 - 2*l)) & 0x300)], (signs >> 8*l) & 0xFF, pair.lut[l/2], v + 2*l);
        }
        return d*pair.scale;
    }
};

template <> struct mmq_grid<GGML_TYPE_IQ3_XXS> {
    static constexpr int bs = sizeof(block_iq3_xxs);

    uint2    q;
    uint32_t a;
    float    d;

    __device__ __forceinline__ void read(const mmq_grid_block & b, const int k) {
        d = b.half(0);
        q = b.words(2 + 8*k);
        a = b.word(66 + 4*k);
    }

    __device__ __forceinline__ float values(const uint32_t * table, uint32_t (&v)[8]) const {
        const uint32_t signs = lane_even(lane_spread7(a));
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t g = table[((l < 4 ? q.x : q.y) >> 8*(l%4)) & 0xFF];
            const uint32_t m = lane_mask(signs >> 4*l);
            // the values of the grid are not 0: no carry leaves a byte
            v[l] = (g ^ m) + (m & 0x01010101u);
        }
        return d*(int) ((a >> 27) | 1)*0.25f;
    }
};

template <> struct mmq_grid<GGML_TYPE_IQ3_S> {
    static constexpr int bs = sizeof(block_iq3_s);

    uint2    q;
    uint32_t signs, qh, sc;
    float    d;

    __device__ __forceinline__ void read(const mmq_grid_block & b, const int k) {
        d     = b.half(0);
        q     = b.words(2 + 8*k);
        qh    = b.byte( 66 + k);
        signs = b.word( 74 + 4*k);
        sc    = b.byte(106 + k/2) >> 4*(k%2);
    }

    __device__ __forceinline__ float values(const uint32_t * table, uint32_t (&v)[8]) const {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t g = table[(((l < 4 ? q.x : q.y) >> 8*(l%4)) & 0xFF) | ((qh << (8 - l)) & 0x100)];
            // the values of the grid are odd: -g == ~g | 1
            v[l] = (g ^ lane_mask(signs >> 4*l)) | 0x01010101u;
        }
        return d*(int) (2*(sc & 15) + 1);
    }
};

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ uint32_t * ggml_cuda_mmq_get_table(int * x_tile) {
    return (uint32_t *) x_tile + ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8)*ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
}

// Copies the grid to shared memory. A block needs it once, with a barrier between it and the first tile
template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_load_table(int * x_tile) {
#ifdef TURING_MMA_AVAILABLE
    constexpr int n = ggml_cuda_mmq_get_table_size(type);
    if constexpr (n > 0) {
        typedef lane_type<type> T;
        constexpr int nthreads = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8);
        static_assert(n == T::nt + (T::split ? 512 : 0) && T::nt % nthreads == 0, "bad table");

        uint32_t * table = ggml_cuda_mmq_get_table<type, J, fallback>(x_tile);
#pragma unroll
        for (int i0 = 0; i0 < n; i0 += nthreads) {
            const int i = i0 + threadIdx.y*32 + threadIdx.x;
            table[i] = i0 < T::nt ? T::table(i) : ((const uint32_t *) iq2_scale_pairs)[i - T::nt];
        }
    }
#else
    GGML_UNUSED(x_tile);
#endif // TURING_MMA_AVAILABLE
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_grid(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
#ifdef TURING_MMA_AVAILABLE
    if constexpr (ggml_cuda_mmq_get_table_size(type) > 0) {
        typedef mmq_grid<type> G;
        constexpr int I  = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
        constexpr int S  = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
        constexpr int nr = I*8/ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8);
        static_assert(S % 4 == 0 && 4*S >= G::bs + 16 + 8, "bad tile");

        const uint32_t * table = ggml_cuda_mmq_get_table<type, J, fallback>(x_tile);
        const int k = threadIdx.x % 8;

        int * row[nr];
        int   off[nr];
        uint4 u[nr];
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            const int i = r*(I/nr) + threadIdx.y*4 + threadIdx.x/8;
            // rows behind the last one get its values
            const char * b = x + (int64_t) (kbx0 + (fallback ? min(i, i_max) : i)*stride)*G::bs;

            row[r] = x_tile + i*S;
            off[r] = (int) ((uintptr_t) b & 15);
            u[r]   = ((const uint4 *) (b - off[r]))[min(k, (off[r] + G::bs - 1)/16)];
        }
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            *(uint4 *) (row[r] + 4*k) = u[r];
        }
        __syncwarp();

        G g[nr];
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            g[r].read({ row[r], off[r] }, k);
        }
        __syncwarp();

#pragma unroll
        for (int r = 0; r < nr; ++r) {
            uint32_t v[8];
            const float d = g[r].values(table, v);
            *(uint4 *) (row[r] + 8*k + 0) = make_uint4(v[0], v[1], v[2], v[3]);
            *(uint4 *) (row[r] + 8*k + 4) = make_uint4(v[4], v[5], v[6], v[7]);
            ((float *) row[r])[2*MMQ_TILE_NE_K + k] = d;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_tile, kbx0, i_max, stride);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

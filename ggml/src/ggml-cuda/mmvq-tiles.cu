#include "mmvq-tiles.cuh"
#include "mmvq-tiles-types.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "mm.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

static constexpr int TILE_MAX_COLS = 32;           // with more columns of src1 the general matrix kernel is faster
static constexpr int TILE_SMEM     = 64*1024;      // shared memory of a block
static constexpr int TILE_PART     = 16*1024*1024; // bytes that are in the usual format at once

// one sum for each set of rows
template <int nset> struct tile_sums { float s[nset]; };

template <int nset>
static __device__ __forceinline__ tile_sums<nset> tile_add(const tile_sums<nset> & keep, const tile_sums<nset> & send, const int bit) {
    tile_sums<nset> r;
#pragma unroll
    for (int i = 0; i < nset; ++i) {
        r.s[i] = keep.s[i] + __shfl_xor_sync(0xffffffff, send.s[i], bit);
    }
    return r;
}

// v[j]: column j ^ ((lane & 15)/2 & tile_mirror(j)) -> the sum over 8 lanes for column (lane & 15)/2, if there is such a column.
// In each stage two groups of columns are added over a pair of lanes, one half of the pair goes on with each group. If both groups are complete, tile_mirror has put the one to keep first.
template <int nset, int ncols, int n = ncols, int size = 1, int bit = 2>
static __device__ __forceinline__ tile_sums<nset> tile_reduce(const tile_sums<nset> * v, const int lane) {
    if constexpr (bit == 16) {
        static_assert(n == 1);
        return v[0];
    } else {
        constexpr int m = (n + 1)/2;
        tile_sums<nset> h[m];
#pragma unroll
        for (int i = 0; i < n/2; ++i) {
            if ((2*i + 2)*size <= ncols) {
                h[i] = tile_add<nset>(v[2*i], v[2*i + 1], bit);
            } else {
                // the last group can have fewer columns
                const bool hi = lane & bit;
                tile_sums<nset> keep;
                tile_sums<nset> send;
#pragma unroll
                for (int k = 0; k < nset; ++k) {
                    keep.s[k] = hi ? v[2*i + 1].s[k] : v[2*i].s[k];
                    send.s[k] = hi ? v[2*i].s[k] : v[2*i + 1].s[k];
                }
                h[i] = tile_add<nset>(keep, send, bit);
            }
        }
        if constexpr (n % 2 != 0) {
            h[m - 1] = tile_add<nset>(v[n - 1], v[n - 1], bit);
        }
        return tile_reduce<nset, ncols, m, 2*size, 2*bit>(h, lane);
    }
}

template <int ncols>
static constexpr __host__ __device__ int tile_mirror(const int j) {
    int m = 0;
    for (int b = 1; b < ncols && ((j/(2*b))*2 + 2)*b <= ncols; b *= 2) {
        m |= b;
    }
    return m;
}

struct tile_work {
    int nchunks; // tiles of a row
    int base;    // units of a block, the first blocks have one more. A unit has nset sets of 4 rows
    int more;
    int nmax;    // units of a group: the partial sums of a group fit in the shared memory
    tile_const c;
    const tile_lines * lines;
};

// Each SM has one block, and each warp of it the same number of steps. A step is a unit of rows for 512 values of src1.
// The weights of the next step are loaded before the products of this one, the values of src1 stay in registers for all rows of the group.
template <ggml_type type, int ncols, int nset, int nwarps>
__launch_bounds__(32*nwarps, 1)
static __global__ void mul_mat_vec_q_tiles(
        const char * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const tile_work wk, const uint32_t stride_row, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    typedef tile_type<type> T;
    constexpr int nu = TILE_ROWS*nset;

    extern __shared__ __align__(16) char smem[];
    char  * table = smem;
    float * part  = (float *) (smem + T::size);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int l    = lane & 15;
    const int pair = lane >> 4;

    tile_lane a;
    a.bits = tile_hide(16*(l & 1));
    T::lane(lane, a);

    const int nunits = wk.base + (blockIdx.x < wk.more ? 1 : 0);
    const int row0   = nu*((int) blockIdx.x*wk.base + min((int) blockIdx.x, wk.more));

    tile_const c;
    c.bias = tile_hide(wk.c.bias);
    c.odd  = tile_hide(wk.c.odd);
    c.lo   = tile_hide(wk.c.lo);
    c.hi   = tile_hide(wk.c.hi);
    const uint32_t step = tile_hide(nu*stride_row);

    typename T::col u[ncols];
    typename T::raw w[nset];
    uint32_t        o[nset][T::np];

    const auto fetch = [&]() {
#pragma unroll
        for (int q = 0; q < nset; ++q) {
            T::fetch(x, o[q], w[q]);
        }
    };
    const auto begin = [&](const int chunk, const int row) {
#pragma unroll
        for (int q = 0; q < nset; ++q) {
            T::start((uint32_t) (row + TILE_ROWS*q)*stride_row + (uint32_t) (chunk*T::bytes), lane, o[q]);
        }
        fetch();
    };

    // the part of the table that this warp writes
    constexpr int nt = T::mode == TILE_PLAIN ? T::size/4 : 64;
    constexpr int ne = T::mode == TILE_PLAIN ? (nt + 32*nwarps - 1)/(32*nwarps) : (nt + nwarps - 1)/nwarps;
    uint4    line [T::mode == TILE_LINES ? ne : 1];
    uint32_t entry[T::mode == TILE_PLAIN ? ne : 1];
    if constexpr (T::mode == TILE_LINES) {
#pragma unroll
        for (int k = 0; k < ne; ++k) {
            line[k] = T::entry(wk.lines->v[4*min(warp + nwarps*k, nt - 1) + lane/8], lane);
        }
    }
    if constexpr (T::mode == TILE_PLAIN) {
#pragma unroll
        for (int k = 0; k < ne; ++k) {
            entry[k] = T::table(min(32*(warp + nwarps*k) + lane, nt - 1));
        }
    }

    const bool own      = (l >> 1) < ncols;
    const bool by_chunk = wk.nchunks <= nwarps; // partial sums for each chunk, else for each warp
    const int  nslots   = by_chunk ? wk.nchunks : nwarps;

    for (int g = 0; ; ) {
        // the steps of all chunks in sequence, each warp has an equal part of them
        const int n     = min(wk.nmax, nunits - g);
        const int all   = wk.nchunks*n;
        int       s     = all*warp/nwarps;
        const int e     = all*(warp + 1)/nwarps;
        int       chunk = s/n;
        int       unit  = s - chunk*n;
        int       done  = 0;
        const int row   = row0 + g*nu;
        const int ns    = n*nu*ncols;

        if (s < e) {
            begin(chunk, row + unit*nu);
        }
        if (g == 0) {
            if constexpr (T::mode == TILE_LINES) {
                __syncwarp(); // the first weights are asked for before the table is written
#pragma unroll
                for (int k = 0; k < ne; ++k) {
                    ((uint4 *) table)[32*min(warp + nwarps*k, nt - 1) + lane] = line[k];
                }
            }
            if constexpr (T::mode == TILE_PLAIN) {
                __syncwarp();
#pragma unroll
                for (int k = 0; k < ne; ++k) {
                    ((uint32_t *) table)[min(32*(warp + nwarps*k) + lane, nt - 1)] = entry[k];
                }
            }
            if constexpr (T::mode != TILE_NONE) {
                __syncthreads();
            }
        }

        while (s < e) {
            // steps with this chunk. After n steps all of the slot has a value, from then on the sums are added to it
            const int  m   = min(min(n - unit, e - s), done < n ? n - done : n);
            const bool add = done >= n;
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const int jc = j ^ ((l >> 1) & tile_mirror<ncols>(j));
                const block_q8_1 * b = y + jc*stride_col_y + 16*chunk + l;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u[j].u[i] = ((const uint32_t *) b->qs)[i];
                }
                u[j].h = *(const uint16_t *) &b->ds;
            }
            float * sums  = part + (by_chunk ? chunk : warp)*ns + (unit*nu + pair*2 + (l & 1))*ncols + (l >> 1);
            float * last  = sums + (m - 1)*(nu*ncols);
            bool    fresh = true;
            while (true) {
                typename T::row q[nset][2];
#pragma unroll
                for (int z = 0; z < nset; ++z) {
                    T::decode(w[z], a, table, c, q[z]);
                }
                // the last time the same rows are loaded again
                const bool     more = sums != last;
                const uint32_t go   = more ? step : 0;
#pragma unroll
                for (int z = 0; z < nset; ++z) {
#pragma unroll
                    for (int j = 0; j < T::np; ++j) {
                        o[z][j] += go;
                    }
                }
                fetch();
                if (fresh) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        T::template order_col<T>(u[j]);
                    }
                    fresh = false;
                }
                tile_sums<nset> v[2][ncols];
#pragma unroll
                for (int z = 0; z < nset; ++z) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
#pragma unroll
                        for (int j = 0; j < ncols; ++j) {
                            v[k][j].s[z] = T::product(q[z][k], u[j], c);
                        }
                    }
                }
                tile_sums<nset> h[ncols];
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    h[j] = tile_add<nset>(v[0][j], v[1][j], 1);
                }
                tile_sums<nset> r = tile_reduce<nset, ncols>(h, lane);
#pragma unroll
                for (int z = 0; z < nset; ++z) {
                    float * d = sums + z*TILE_ROWS*ncols;
                    if (own && add) {
                        r.s[z] += *d;
                    }
                    if (own) {
                        *d = r.s[z];
                    }
                }
                if (!more) {
                    break;
                }
                sums += nu*ncols;
            }
            s    += m;
            done += m;
            unit += m;
            if (unit == n) {
                unit = 0;
                ++chunk;
            }
            if (s < e) {
                begin(chunk, row + unit*nu);
            }
        }
        __syncthreads();
        for (int k = 32*warp + lane; k < ns; k += 32*nwarps) {
            float t = 0.0f;
            for (int j = 0; j < nslots; ++j) {
                t += part[j*ns + k];
            }
            dst[(k % ncols)*stride_col_dst + row + k/ncols] = t;
        }
        g += n;
        if (g == nunits) {
            break;
        }
        __syncthreads();
    }
}

template <ggml_type type>
static __global__ void tiles_fill_lines(tile_lines * lines) {
    const int i = 32*threadIdx.y + threadIdx.x;
    lines->v[i] = tile_type<type>::line(i);
}

// values of a block of the usual format
template <ggml_type type>
static constexpr __host__ __device__ int tile_block_size() {
    return TILE_COLS*TILE_ROWS*(int) sizeof(typename tile_type<type>::block)/tile_type<type>::bytes;
}

static constexpr int TILE_UNPACK_WARPS = 8;

// a warp has a tile
template <ggml_type type>
static __global__ void tiles_unpack(const char * __restrict__ x, char * __restrict__ dst, const int nchunks, const int ntiles, const uint32_t stride_row) {
    typedef tile_type<type> T;
    const int tile = blockIdx.x*TILE_UNPACK_WARPS + threadIdx.y;
    if (tile >= ntiles) {
        return;
    }
    const int lane  = threadIdx.x;
    const int row   = TILE_ROWS*(tile/nchunks);
    const int chunk = tile % nchunks;

    uint32_t        o[T::np];
    typename T::raw w;
    T::start((uint32_t) row*stride_row + (uint32_t) (chunk*T::bytes), lane, o);
    T::fetch(x, o, w);

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        char * b = dst + (size_t) (row + 2*(lane >> 4) + r)*stride_row + chunk*(T::bytes/TILE_ROWS);
        T::unpack(w, lane, r, ((typename T::block *) b)[(lane & 15)*32/tile_block_size<type>()]);
    }
}

// host: the rows [r0, r1) of the usual format to tiles
template <ggml_type type>
static void tiles_pack_rows(const char * src, const size_t stride, char * dst, const int64_t r0, const int64_t r1, const int nchunks) {
    typedef tile_type<type> T;
    char * tile = dst + r0/TILE_ROWS*nchunks*T::bytes;
    for (int64_t row = r0; row < r1; row += TILE_ROWS) {
        for (int chunk = 0; chunk < nchunks; ++chunk) {
            const char * b = src + row*stride + chunk*(T::bytes/TILE_ROWS);
            memset(tile, 0, T::bytes);
            for (int lane = 0; lane < 32; ++lane) {
                for (int k = 0; k < 2; ++k) {
                    const char * r = b + (2*(lane/16) + (k ^ (lane & 1)))*stride;
                    T::pack(((const typename T::block *) r)[(lane % 16)*32/tile_block_size<type>()], lane, k, tile);
                }
            }
            tile += T::bytes;
        }
    }
}

// calls f with the type as a constant, returns false if there are no tiles for it
template <typename F>
static bool tiles_dispatch(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});   return true;
        case GGML_TYPE_IQ1_M:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ2_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_Q2_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});    return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        default:                return false;
    }
}

// the tables of each device, made with the first tensor of a type
static tile_lines * g_tile_lines[GGML_CUDA_MAX_DEVICES][GGML_TYPE_COUNT];

static void tiles_make_lines(const ggml_type type) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    tile_lines *& lines = g_tile_lines[ggml_cuda_get_device()][type];
    if (lines != nullptr) {
        return;
    }
    tiles_dispatch(type, [&](auto t) {
        constexpr ggml_type tt = decltype(t)::value;
        if constexpr (tile_type<tt>::mode == TILE_LINES) {
            CUDA_CHECK(cudaMalloc(&lines, sizeof(tile_lines)));
            ggml_cuda_kernel_launch(tiles_fill_lines<tt>, ggml_cuda_kernel_launch_params(dim3(1, 1, 1), dim3(32, 8, 1), 0, cudaStreamPerThread), lines);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    });
}

const tile_lines * ggml_cuda_tiles_lines(const ggml_type type) {
    return g_tile_lines[ggml_cuda_get_device()][type];
}

bool ggml_cuda_tiles_init(const ggml_type type, const int64_t ncols, const int64_t nrows) {
    if (!ggml_cuda_few_kernels(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) || ncols % TILE_COLS != 0 || nrows % (2*TILE_ROWS) != 0 ||
            !tiles_dispatch(type, [](auto) {}) || ggml_row_size(type, ncols)*nrows >= UINT32_MAX) {
        return false;
    }
    tiles_make_lines(type);
    return true;
}

void ggml_cuda_tiles_pack(const ggml_type type, const int64_t ncols, const int64_t nrows, const void * src, const size_t stride, void * dst) {
    GGML_ASSERT(ncols % TILE_COLS == 0 && nrows % TILE_ROWS == 0);
    const bool ok = tiles_dispatch(type, [&](auto t) {
        const int64_t nthreads = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 16);
        const int64_t rows     = GGML_PAD((nrows + nthreads - 1)/nthreads, TILE_ROWS);
        if (rows >= nrows) {
            tiles_pack_rows<decltype(t)::value>((const char *) src, stride, (char *) dst, 0, nrows, (int) (ncols/TILE_COLS));
            return;
        }
        std::vector<std::thread> threads;
        for (int64_t r = 0; r < nrows; r += rows) {
            threads.emplace_back(tiles_pack_rows<decltype(t)::value>, (const char *) src, stride, (char *) dst, r, std::min(r + rows, nrows), (int) (ncols/TILE_COLS));
        }
        for (std::thread & thread : threads) {
            thread.join();
        }
    });
    GGML_ASSERT(ok);
}

bool ggml_cuda_tiles_convert(ggml_tensor * t) {
    if (t->view_src != nullptr || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_cuda_is_tiled(t) || !ggml_cuda_tiles_init(t->type, t->ne[0], t->ne[1])) {
        return false;
    }
    std::vector<char> usual(ggml_nbytes(t));
    std::vector<char> tiles(ggml_nbytes(t));
    ggml_backend_tensor_get(t, usual.data(), 0, usual.size());
    ggml_cuda_tiles_pack(t->type, t->ne[0], t->ne[1], usual.data(), t->nb[1], tiles.data());
    ggml_backend_tensor_set(t, tiles.data(), 0, tiles.size());
    t->flags |= GGML_TENSOR_FLAG_TILES;
    return true;
}

bool ggml_cuda_tiles_direct(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return ggml_is_matrix(src1) && src1->ne[1] <= TILE_MAX_COLS && dst->type == GGML_TYPE_F32 &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 || src1->type == GGML_TYPE_Q8_1) && src0->view_src == nullptr;
}

template <ggml_type type, int ncols, int nset, int nwarps>
static void tiles_launch(
        const void * x, const void * y, float * dst, const int64_t ncols_x, const int64_t nrows, const size_t row_size,
        const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    typedef tile_type<type> T;
    constexpr int nu  = TILE_ROWS*nset;
    const int     id  = ggml_cuda_get_device();
    const int     nsm = ggml_cuda_info().devices[id].nsm;
    const int     n   = (int) nrows/nu;

    tile_work wk;
    wk.nchunks = (int) ncols_x/TILE_COLS;
    wk.base    = n/nsm;
    wk.more    = n % nsm;
    // equal groups, as large as the shared memory allows
    const int most    = (TILE_SMEM - T::size)/((int) sizeof(float)*std::min(wk.nchunks, nwarps)*nu*ncols);
    const int nunits  = wk.base + (wk.more > 0 ? 1 : 0);
    const int ngroups = (nunits + most - 1)/most;
    wk.nmax    = (nunits + ngroups - 1)/ngroups;
    wk.c       = { (uint32_t) TILE_BIAS, (uint32_t) TILE_BIAS + 1, T::lo, T::hi };
    wk.lines   = g_tile_lines[id][type];

    const auto kernel = mul_mat_vec_q_tiles<type, ncols, nset, nwarps>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, TILE_SMEM);
    ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(std::min(nsm, n), 1, 1), dim3(32, nwarps, 1), TILE_SMEM, stream),
        (const char *) x, (const block_q8_1 *) y, dst, wk, (uint32_t) row_size, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
}

// functions and not lambdas in lambdas: there MSVC does not take the type as a constant
template <ggml_type type, int ncols>
static void tiles_launch_type(
        const ggml_tensor * src0, const block_q8_1 * y, float * dst, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    // more warps with fewer registers are only better for the types with the most instructions
    constexpr bool many = (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) && ncols <= 4;
    tiles_launch<type, ncols, many ? 1 : 2, many ? 16 : 8>(
        src0->data, y, dst, src0->ne[0], src0->ne[1], src0->nb[1], stride_col_y, stride_col_dst, stream);
}

template <ggml_type type>
static void tiles_launch_cols(
        const int ncols, const ggml_tensor * src0, const block_q8_1 * y, float * dst, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    switch (ncols) {
        case 1: tiles_launch_type<type, 1>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 2: tiles_launch_type<type, 2>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 3: tiles_launch_type<type, 3>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 4: tiles_launch_type<type, 4>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 5: tiles_launch_type<type, 5>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 6: tiles_launch_type<type, 6>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 7: tiles_launch_type<type, 7>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        case 8: tiles_launch_type<type, 8>(src0, y, dst, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_tiles(
        const ggml_tensor * src0, const void * y, float * dst, const int64_t ncols, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_is_tiled(src0) && src0->view_src == nullptr);

    constexpr int MAX = 8; // columns of a launch
    for (int64_t j = 0; j < ncols; j += MAX) {
        const int  n  = (int) std::min<int64_t>(ncols - j, MAX);
        const auto yj = (const block_q8_1 *) y + j*stride_col_y;
        const auto dj = dst + j*stride_col_dst;

        tiles_dispatch(src0->type, [&](auto t) {
            tiles_launch_cols<decltype(t)::value>(n, src0, yj, dj, stride_col_y, stride_col_dst, stream);
        });
    }
}

int64_t ggml_cuda_tiles_max_rows(const ggml_tensor * src0, const ggml_tensor * src1) {
    // cuBLAS cannot write a part of the rows
    if (!ggml_cuda_should_use_mmq(src0->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, src1->ne[1], /*n_experts =*/ 0)) {
        return src0->ne[1];
    }
    constexpr int64_t step = 128; // see ggml_cuda_mmq_needs_fallback
    const int64_t most   = std::max<int64_t>(TILE_PART/(step*src0->nb[1]), 1)*step;
    const int64_t nparts = (src0->ne[1] + most - 1)/most;
    return std::min(src0->ne[1], GGML_PAD((src0->ne[1] + nparts - 1)/nparts, step));
}

void ggml_cuda_tiles_unpack(const ggml_tensor * t, const int64_t first, const int64_t nrows, void * dst, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_is_tiled(t) && t->view_src == nullptr && first % TILE_ROWS == 0 && nrows % TILE_ROWS == 0 && first + nrows <= t->ne[1]);
    tiles_dispatch(t->type, [&](auto type) {
        const int nchunks = (int) (t->ne[0]/TILE_COLS);
        const int ntiles  = (int) (nrows/TILE_ROWS)*nchunks;
        ggml_cuda_kernel_launch(tiles_unpack<decltype(type)::value>,
            ggml_cuda_kernel_launch_params(dim3((ntiles + TILE_UNPACK_WARPS - 1)/TILE_UNPACK_WARPS, 1, 1), dim3(32, TILE_UNPACK_WARPS, 1), 0, stream),
            (const char *) t->data + first*t->nb[1], (char *) dst, nchunks, ntiles, (uint32_t) t->nb[1]);
    });
}

void ggml_cuda_tiles_reserve(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_set_device(ctx.device);
    size_t size_rows  = 0;
    size_t size_src1  = 0;
    size_t size_fixup = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            GGML_ASSERT((node->op == GGML_OP_MUL_MAT && j == 0) || !ggml_cuda_is_tiled(node->src[j]));
        }
        if (node->op != GGML_OP_MUL_MAT || !ggml_cuda_is_tiled(node->src[0]) || ggml_cuda_tiles_direct(node->src[0], node->src[1], node) || ggml_cuda_op_scratch(node) != nullptr) {
            continue;
        }
        if (ggml_cuda_tiles_wide(node->src[0], node->src[1], node)) {
            size_src1  = std::max(size_src1, ggml_cuda_tiles_wide_size(node->src[1]));
            size_fixup = std::max(size_fixup, ggml_cuda_tiles_wide_parts(ctx.device));
        } else {
            size_rows = std::max(size_rows, ggml_cuda_tiles_max_rows(node->src[0], node->src[1])*node->src[0]->nb[1]);
            size_src1 = std::max(size_src1, ggml_row_size(GGML_TYPE_Q8_1, ggml_nelements(node->src[1])) + 64*1024);
        }
    }
    if (size_rows + size_src1 + size_fixup == 0) {
        return; // the first use makes the pool, and it can only lie in lent memory if that is in use then
    }
    // the pool keeps them. MMQ needs a third buffer if its blocks end inside of a tile
    if (size_rows > 0) {
        size_fixup = std::max(size_fixup, ggml_cuda_info().devices[ctx.device].nsm*128*128*sizeof(float));
    }
    ggml_cuda_pool_alloc<char> rows (ctx.pool());
    ggml_cuda_pool_alloc<char> src1 (ctx.pool());
    ggml_cuda_pool_alloc<char> fixup(ctx.pool());
    if (size_rows > 0) {
        rows.alloc(size_rows);
    }
    if (size_src1 > 0) {
        src1.alloc(size_src1);
    }
    if (size_fixup > 0) {
        fixup.alloc(size_fixup);
    }
}

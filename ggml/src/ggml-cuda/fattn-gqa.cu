#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"
#include "fattn-gqa.cuh"

#define FATTN_GQA_NTHREADS 128
#define FATTN_GQA_NWARPS   (FATTN_GQA_NTHREADS/WARP_SIZE)
#ifndef FATTN_GQA_AHEAD
#define FATTN_GQA_AHEAD    2  // V rows that are loaded ahead
#endif
#define FATTN_GQA_NROWS    64 // max. rows per warp between two updates of the softmax maximum

// Flash attention for one query per sequence, q8_0 K/V that are read through kv_rows, NH Q heads per K/V head.
// One block does all Q heads of one K/V head, so each K/V row is read once.
// A q8_0 row is read as aligned words: each pair of blocks has 17 words, and no word has values of two blocks.
template <int D, int NH> // D == head size
__launch_bounds__(FATTN_GQA_NTHREADS, 1)
static __global__ void flash_attn_ext_gqa(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert(D == 256 && NH == 8, "bad configuration");

    constexpr int nblocks_row = D/QK8_0;                // threads per row for K
    constexpr int nrows_K     = WARP_SIZE/nblocks_row;  // rows per step for K
    constexpr int nwords      = 9;                      // words with values of one q8_0 block
    constexpr int nv2         = D/WARP_SIZE/2;          // half2 values per thread for V

    const int sequence = blockIdx.z / ne12;
    const int head_KV  = blockIdx.z - sequence*ne12;

    const float * GGML_CUDA_RESTRICT Q        = (const float *) (Q_ptr + sequence*int64_t(s03) + (head_KV*NH)*int64_t(s02));
    const char  * GGML_CUDA_RESTRICT K        = K_ptr + head_KV*int64_t(s12);
    const char  * GGML_CUDA_RESTRICT V        = V_ptr + head_KV*int64_t(s22);
    const half  * GGML_CUDA_RESTRICT mask     = mask_ptr + (sequence % ne33)*s33;
    const int   * GGML_CUDA_RESTRICT rows     = KV_rows_ptr + int64_t(sequence)*ne11;
    float       * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2      * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    const int tid  = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int ib   = threadIdx.x % nblocks_row; // q8_0 block of this thread for K
    const int irow = threadIdx.x / nblocks_row; // row of this thread for K

    __shared__ union {
        struct {
            int    q32[NH][D/4];
            float2 ds[NH][nblocks_row];
        } q;
        half  KQ[FATTN_GQA_NWARPS][FATTN_GQA_NROWS][NH];
        half2 VKQ[FATTN_GQA_NWARPS][NH/2][D/2];
    } shared;
    __shared__ int    k_last[FATTN_GQA_NWARPS];
    __shared__ float2 meta[FATTN_GQA_NWARPS][NH];

    // the list ends with padding, find the last row that is not masked
    const int k_max = KV_max_ptr ? KV_max_ptr[sequence] : ne11;
    {
        float last = -1.0f;
#pragma unroll
        for (int i = 0; i < FATTN_KQ_STRIDE; i += FATTN_GQA_NTHREADS) {
            const int k = k_max - FATTN_KQ_STRIDE + i + tid;
            if (k >= 0 && !isinf(__half2float(mask[k]))) {
                last = k;
            }
        }
        last = warp_reduce_max(last);
        if (threadIdx.x == 0) {
            k_last[threadIdx.y] = int(last);
        }
    }

    // Q as q8_1
#pragma unroll
    for (int h0 = 0; h0 < NH; h0 += FATTN_GQA_NWARPS) {
        const int h = h0 + threadIdx.y;
        const float * Q_h = Q + h*2*int64_t(s02);
#pragma unroll
        for (int i0 = 0; i0 < D/4; i0 += WARP_SIZE) {
            quantize_q8_1_to_shared<float2, WARP_SIZE>(Q_h + i0*4, scale, shared.q.q32[h] + i0, shared.q.ds[h] + i0/QI8_1);
        }
    }

    __syncthreads();

    int k_end = -1;
#pragma unroll
    for (int w = 0; w < FATTN_GQA_NWARPS; ++w) {
        k_end = max(k_end, k_last[w]);
    }
    k_end = k_end < 0 ? max(k_max - FATTN_KQ_STRIDE, 0) : k_end + 1;

    // Q with the same place in the words as the K block of this thread, 0 at the place of the deltas
    const bool odd = ib & 1;
    int   Q_i32[NH][nwords];
    float Q_d[NH];
    // entry h belongs to Q head (h ^ ib), so that the sum over the threads needs no selects
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const int * q32 = shared.q.q32[h ^ ib];
        int prev = 0;
#pragma unroll
        for (int i = 0; i < nwords; ++i) {
            const int next = i < nwords - 1 ? q32[ib*QI8_0 + i] : 0;
            Q_i32[h][i] = odd ? prev : int((uint32_t(next) << 16) | (uint32_t(prev) >> 16));
            prev = next;
        }
        Q_d[h] = shared.q.ds[h ^ ib][ib].x;
    }

    __syncthreads();

    half2 VKQ[NH][nv2];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
#pragma unroll
        for (int i = 0; i < nv2; ++i) {
            VKQ[h][i] = make_half2(0.0f, 0.0f);
        }
    }
    float KQ_max = -FLT_MAX/2.0f; // for Q head ib
    float KQ_sum = 0.0f;

    constexpr int nsteps = FATTN_GQA_NROWS/nrows_K;

    // each block has a part of the list, its warps take turns with nrows_K rows
    const int ngroups = (k_end + nrows_K - 1)/nrows_K;
    const int g_start = int64_t(ngroups)*(blockIdx.y + 0)/gridDim.y + threadIdx.y;
    const int g_stop  = int64_t(ngroups)*(blockIdx.y + 1)/gridDim.y;

    for (int g0 = g_start; g0 < g_stop; g0 += nsteps*FATTN_GQA_NWARPS) {
        const int nsteps_cur = min(nsteps, (g_stop - g0 + FATTN_GQA_NWARPS - 1)/FATTN_GQA_NWARPS);

        float KQ[nsteps];
        float KQ_max_new = KQ_max;

        for (int is = 0; is < nsteps_cur; ++is) {
            const int k = (g0 + is*FATTN_GQA_NWARPS)*nrows_K + irow;
            const bool valid = k < k_end;

            const uint32_t * K_words = (const uint32_t *) (K + int64_t(valid ? max(rows[k], 0) : 0)*s11 + ((34*ib) & ~3));

            uint32_t words[nwords];
#pragma unroll
            for (int i = 0; i < nwords; ++i) {
                words[i] = K_words[i];
            }

            half d16;
            *((uint16_t *) &d16) = uint16_t(odd ? words[0] >> 16 : words[0] & 0xFFFF);
            const float d = __half2float(d16);

            float s[NH];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < nwords; ++i) {
                    sumi = ggml_cuda_dp4a(int(words[i]), Q_i32[h][i], sumi);
                }
                s[h] = float(sumi)*(d*Q_d[h]);
            }

            // sum over the threads of the row, thread ib gets the result of head ib
#pragma unroll
            for (int n = NH/2; n > 0; n >>= 1) {
#pragma unroll
                for (int h = 0; h < n; ++h) {
                    s[h] += ggml_cuda_shfl_xor(s[h + n], n, WARP_SIZE);
                }
            }

            KQ[is] = valid ? s[0] + __half2float(mask[k]) : -INFINITY;
            KQ_max_new = fmaxf(KQ_max_new, KQ[is] + FATTN_KQ_MAX_OFFSET);
        }

#pragma unroll
        for (int offset = nblocks_row; offset < WARP_SIZE; offset <<= 1) {
            KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, offset, WARP_SIZE));
        }

        if (g0 != g_start) {
            const float KQ_max_scale = expf(KQ_max - KQ_max_new);
            KQ_sum *= KQ_max_scale;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float scale_h = __shfl_sync(0xFFFFFFFF, KQ_max_scale, h);
#pragma unroll
                for (int i = 0; i < nv2; ++i) {
                    VKQ[h][i] *= make_half2(scale_h, scale_h);
                }
            }
        }
        KQ_max = KQ_max_new;

        for (int is = 0; is < nsteps_cur; ++is) {
            const float val = expf(KQ[is] - KQ_max);
            KQ_sum += val;
            shared.KQ[threadIdx.y][is*nrows_K + irow][ib] = __float2half(val);
        }

        ggml_cuda_syncwarp();

        // V: each thread has 8 values of the row
        const int iv   = threadIdx.x / (WARP_SIZE/nblocks_row); // q8_0 block of this thread for V
        const int jv   = threadIdx.x % (WARP_SIZE/nblocks_row);
        const int ofsv = 34*iv + 2 + 8*jv;
        const int shv  = 8*(ofsv & 3);

        // the words of the rows after this one are already on the way while the thread works on this one
        uint32_t next[FATTN_GQA_AHEAD][4];
        const auto load_V = [&](uint32_t * w, const int ir) {
            const int k = (g0 + ir/nrows_K*FATTN_GQA_NWARPS)*nrows_K + ir%nrows_K;
            const char * V_row = V + int64_t(ir < nsteps_cur*nrows_K && k < k_end ? max(rows[k], 0) : 0)*s21;
            const uint32_t * V_words = (const uint32_t *) (V_row + (ofsv & ~3));
            w[0] = V_words[0];
            w[1] = V_words[1];
            w[2] = V_words[shv ? 2 : 1];
            w[3] = *((const uint16_t *) (V_row + 34*iv));
        };
#pragma unroll
        for (int i = 0; i < FATTN_GQA_AHEAD; ++i) {
            load_V(next[i], i);
        }

        for (int ir = 0; ir < nsteps_cur*nrows_K; ++ir) {
            const int k = (g0 + ir/nrows_K*FATTN_GQA_NWARPS)*nrows_K + ir%nrows_K;
            if (k >= k_end) {
                break;
            }
            const uint32_t w0 = next[0][0];
            const uint32_t w1 = next[0][1];
            const uint32_t w2 = next[0][2];
            half d;
            *((uint16_t *) &d) = uint16_t(next[0][3]);
#pragma unroll
            for (int i = 0; i < FATTN_GQA_AHEAD - 1; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    next[i][j] = next[i + 1][j];
                }
            }
            load_V(next[FATTN_GQA_AHEAD - 1], ir + FATTN_GQA_AHEAD);

            // the bytes + 128 in the mantissa of 1024.0
            const uint32_t v0 = __funnelshift_r(w0, w1, shv) ^ 0x80808080;
            const uint32_t v1 = __funnelshift_r(w1, w2, shv) ^ 0x80808080;
            const uint32_t u[nv2] = {
                ( v0       & 0x00FF00FF) | 0x64006400, ((v0 >> 8) & 0x00FF00FF) | 0x64006400,
                ( v1       & 0x00FF00FF) | 0x64006400, ((v1 >> 8) & 0x00FF00FF) | 0x64006400,
            };

            const half2 d2 = __half2half2(d);

            half2 val[nv2];
#pragma unroll
            for (int i = 0; i < nv2; ++i) {
                val[i] = __hmul2(__hadd2(*((const half2 *) &u[i]), make_half2(-1152.0f, -1152.0f)), d2);
            }

            half2 KQ_k[NH/2];
#pragma unroll
            for (int h = 0; h < NH/2; ++h) {
                KQ_k[h] = ((const half2 *) shared.KQ[threadIdx.y][ir])[h];
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const half2 KQ_h = __half2half2(h & 1 ? __high2half(KQ_k[h/2]) : __low2half(KQ_k[h/2]));
#pragma unroll
                for (int i = 0; i < nv2; ++i) {
                    VKQ[h][i] = __hfma2(val[i], KQ_h, VKQ[h][i]);
                }
            }
        }

        ggml_cuda_syncwarp();
    }

    // sum over the rows of the warp
#pragma unroll
    for (int offset = nblocks_row; offset < WARP_SIZE; offset <<= 1) {
        KQ_sum += ggml_cuda_shfl_xor(KQ_sum, offset, WARP_SIZE);
    }
    if (irow == 0) {
        meta[threadIdx.y][ib] = make_float2(KQ_max, KQ_sum);
    }

    __syncthreads();

    // merge the warps
    float KQ_max_all[NH];
    float KQ_sum_all[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        KQ_max_all[h] = meta[0][h].x;
#pragma unroll
        for (int w = 1; w < FATTN_GQA_NWARPS; ++w) {
            KQ_max_all[h] = fmaxf(KQ_max_all[h], meta[w][h].x);
        }
        KQ_sum_all[h] = 0.0f;
#pragma unroll
        for (int w = 0; w < FATTN_GQA_NWARPS; ++w) {
            KQ_sum_all[h] += meta[w][h].y*expf(meta[w][h].x - KQ_max_all[h]);
        }
        const float KQ_max_scale = expf(meta[threadIdx.y][h].x - KQ_max_all[h]);
#pragma unroll
        for (int i = 0; i < nv2; ++i) {
            VKQ[h][i] *= make_half2(KQ_max_scale, KQ_max_scale);
        }
    }

#pragma unroll
    for (int h0 = 0; h0 < NH; h0 += NH/2) {
        __syncthreads();
#pragma unroll
        for (int h = 0; h < NH/2; ++h) {
#pragma unroll
            for (int i = 0; i < nv2; i += 2) {
                const uint32_t a = *((const uint32_t *) &VKQ[h0 + h][i + 0]); // values 0 and 2
                const uint32_t b = *((const uint32_t *) &VKQ[h0 + h][i + 1]); // values 1 and 3
                uint32_t * out = (uint32_t *) shared.VKQ[threadIdx.y][h] + threadIdx.x*nv2 + i;
                out[0] = (a & 0xFFFF) | (b << 16);
                out[1] = (a >> 16)    | (b & 0xFFFF0000);
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < NH/2; ++h) {
            const int head = head_KV*NH + h0 + h;
            float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < FATTN_GQA_NWARPS; w += 2) {
                const float2 tmp = __half22float2(__hadd2(shared.VKQ[w][h][tid], shared.VKQ[w + 1][h][tid]));
                sum.x += tmp.x;
                sum.y += tmp.y;
            }
            if (gridDim.y == 1) {
                sum.x = fattn_normalize(sum.x, KQ_sum_all[h0 + h]);
                sum.y = fattn_normalize(sum.y, KQ_sum_all[h0 + h]);
            }
            ((float2 *) (dst + ((int64_t(sequence)*ne02 + head)*gridDim.y + blockIdx.y)*D))[tid] = sum;
        }
    }

    if (gridDim.y != 1 && tid < NH) {
        dst_meta[(int64_t(sequence)*ne02 + head_KV*NH + tid)*gridDim.y + blockIdx.y] = make_float2(KQ_max_all[tid], KQ_sum_all[tid]);
    }
#else
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_flash_attn_ext_gqa_supported(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(dst);
    return false;
#else
    static const bool enabled = getenv("TIGWELD_FATTN_GQA") && atoi(getenv("TIGWELD_FATTN_GQA")) > 0;
    if (!enabled) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return kv_rows && mask && !sinks && !ggml_flash_attn_ext_has_bias(dst) && max_bias == 0.0f && logit_softcap == 0.0f &&
        K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && K->ne[0] == 256 && V->ne[0] == 256 &&
        Q->ne[1] == 1 && Q->ne[2] == 8*K->ne[2] && mask->ne[2] == 1 && kv_rows->ne[0] % FATTN_KQ_STRIDE == 0 &&
        K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
        (uintptr_t) K->data % 4 == 0 && (uintptr_t) V->data % 4 == 0;
#endif
}

void ggml_cuda_flash_attn_ext_gqa(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int nbatch = getenv("TIGWELD_FATTN_GQA_BATCH") ? atoi(getenv("TIGWELD_FATTN_GQA_BATCH")) : 64;
    launch_fattn<256, 1, 8, char, char>(ctx, dst, flash_attn_ext_gqa<256, 8>, FATTN_GQA_NWARPS, 0, nbatch, false, false, false, false);
}

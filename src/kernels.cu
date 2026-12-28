#include "kernels.cuh"

#include <cuda_pipeline.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

constexpr int FP32_BM = 128;
constexpr int FP32_BN = 128;
constexpr int FP32_BK = 16;
constexpr int FP32_THREADS = 256;
constexpr int BF16_BM = 128;
constexpr int BF16_BN = 128;
constexpr int BF16_BK = 32;
constexpr int BF16_A_STRIDE = 32;
constexpr int BF16_B_STRIDE = 128;
constexpr int BF16_THREADS = 512;

template <int STRIDE>
__device__ __forceinline__ int swizzled_offset(int row, int col) {
    static_assert((STRIDE & (STRIDE - 1)) == 0);
    // Vector granularity is 8 BF16 values (16 bytes). XOR the 16-byte chunk
    // index with the row to spread successive ldmatrix rows over shared banks.
    return row * STRIDE + (col ^ (((row & 7) * 8) & (STRIDE - 1)));
}

__device__ __forceinline__ std::uint32_t shared_address(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    std::uint32_t (&regs)[4], const void* ptr) {
    const std::uint32_t address = shared_address(ptr);
    asm(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
        : "r"(address));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    std::uint32_t (&regs)[2], const void* ptr) {
    const std::uint32_t address = shared_address(ptr);
    asm(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
        "{%0, %1}, [%2];\n"
        : "=r"(regs[0]), "=r"(regs[1])
        : "r"(address));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&acc)[4], const std::uint32_t (&a)[4],
    const std::uint32_t (&b)[2]) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

template <int BM, int BN, int BK, int THREADS>
__device__ __forceinline__ void load_shared_scalar(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* as,
    float* bs,
    int m, int n, int k, int row0, int col0, int k0) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < BM * BK; idx += THREADS) {
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = row0 + r;
        const int gc = k0 + c;
        as[idx] = (gr < m && gc < k) ? a[gr * k + gc] : 0.0f;
    }
    for (int idx = tid; idx < BK * BN; idx += THREADS) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gr = k0 + r;
        const int gc = col0 + c;
        bs[idx] = (gr < k && gc < n) ? b[gr * n + gc] : 0.0f;
    }
}

template <int BM, int BN, int BK>
__device__ __forceinline__ void set_stage_value(
    float* as, float* bs, int idx, bool is_a,
    const float* __restrict__ a, const float* __restrict__ b,
    int m, int n, int k, int row0, int col0, int k0) {
    if (is_a) {
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = row0 + r;
        const int gc = k0 + c;
        as[idx] = (gr < m && gc < k) ? a[gr * k + gc] : 0.0f;
    } else {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gr = k0 + r;
        const int gc = col0 + c;
        bs[idx] = (gr < k && gc < n) ? b[gr * n + gc] : 0.0f;
    }
}

template <int BM, int BN, int BK, int THREADS>
__device__ __forceinline__ void load_stage_vectorized(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* as,
    float* bs,
    int m, int n, int k, int row0, int col0, int k0) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid * 4; idx < BM * BK; idx += THREADS * 4) {
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = row0 + r;
        const int gc = k0 + c;
        float* dst = as + idx;
        const float* src = a + static_cast<std::size_t>(gr) * k + gc;
        const bool valid = gr < m && gc + 3 < k;
        if (valid && ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0)) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int gj = gc + j;
                dst[j] = (gr < m && gj < k) ? src[j] : 0.0f;
            }
        }
    }
    for (int idx = tid * 4; idx < BK * BN; idx += THREADS * 4) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gr = k0 + r;
        const int gc = col0 + c;
        float* dst = bs + idx;
        const float* src = b + static_cast<std::size_t>(gr) * n + gc;
        const bool valid = gr < k && gc + 3 < n;
        if (valid && ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0)) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int gj = gc + j;
                dst[j] = (gr < k && gj < n) ? src[j] : 0.0f;
            }
        }
    }
}

template <int BM, int BN, int BK, int THREADS>
__device__ __forceinline__ void cp_async_stage(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* as,
    float* bs,
    int m, int n, int k, int row0, int col0, int k0) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid * 4; idx < BM * BK; idx += THREADS * 4) {
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = row0 + r;
        const int gc = k0 + c;
        const bool full = gr < m && gc + 3 < k &&
            ((reinterpret_cast<std::uintptr_t>(a + static_cast<std::size_t>(gr) * k + gc) & 15u) == 0);
        if (full) {
            __pipeline_memcpy_async(
                as + idx, a + static_cast<std::size_t>(gr) * k + gc, 16);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int gj = gc + j;
                as[idx + j] = (gr < m && gj < k)
                    ? a[static_cast<std::size_t>(gr) * k + gj] : 0.0f;
            }
        }
    }
    for (int idx = tid * 4; idx < BK * BN; idx += THREADS * 4) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gr = k0 + r;
        const int gc = col0 + c;
        const bool full = gr < k && gc + 3 < n &&
            ((reinterpret_cast<std::uintptr_t>(b + static_cast<std::size_t>(gr) * n + gc) & 15u) == 0);
        if (full) {
            __pipeline_memcpy_async(
                bs + idx, b + static_cast<std::size_t>(gr) * n + gc, 16);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int gj = gc + j;
                bs[idx + j] = (gr < k && gj < n)
                    ? b[static_cast<std::size_t>(gr) * n + gj] : 0.0f;
            }
        }
    }
    __pipeline_commit();
}

template <int BM, int BN, int BK, int A_STRIDE, int B_STRIDE>
__device__ __forceinline__ void cp_async_bf16_stage(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16 (*as)[A_STRIDE],
    __nv_bfloat16 (*bs)[B_STRIDE],
    int m, int n, int k, int row0, int col0, int k0) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    constexpr int threads = BF16_THREADS;
    constexpr int vector_elements = 8;
    for (int idx = tid * vector_elements; idx < BM * BK;
         idx += threads * vector_elements) {
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = row0 + r;
        const int gc = k0 + c;
        __nv_bfloat16* dst =
            &as[0][0] + swizzled_offset<A_STRIDE>(r, c);
        const __nv_bfloat16* src =
            a + static_cast<std::size_t>(gr) * k + gc;
        const bool full = gr < m && gc + vector_elements <= k &&
            ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0);
        if (full) {
            __pipeline_memcpy_async(dst, src, 16);
        } else {
            #pragma unroll
            for (int j = 0; j < vector_elements; ++j) {
                dst[j] = (gr < m && gc + j < k)
                    ? src[j] : __float2bfloat16(0.0f);
            }
        }
    }
    for (int idx = tid * vector_elements; idx < BK * BN;
         idx += threads * vector_elements) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gr = k0 + r;
        const int gc = col0 + c;
        __nv_bfloat16* dst =
            &bs[0][0] + swizzled_offset<B_STRIDE>(r, c);
        const __nv_bfloat16* src =
            b + static_cast<std::size_t>(gr) * n + gc;
        const bool full = gr < k && gc + vector_elements <= n &&
            ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0);
        if (full) {
            __pipeline_memcpy_async(dst, src, 16);
        } else {
            #pragma unroll
            for (int j = 0; j < vector_elements; ++j) {
                dst[j] = (gr < k && gc + j < n)
                    ? src[j] : __float2bfloat16(0.0f);
            }
        }
    }
    __pipeline_commit();
}

template <bool VectorLoads, bool AsyncPipeline>
__global__ __launch_bounds__(FP32_THREADS)
void gemm_tiled_fp32_kernel(const float* __restrict__ a,
                            const float* __restrict__ b,
                            float* __restrict__ c,
                            int m, int n, int k) {
    constexpr int BM = FP32_BM;
    constexpr int BN = FP32_BN;
    constexpr int BK = FP32_BK;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    float acc[8][8] = {};

    if constexpr (AsyncPipeline) {
        __shared__ float as[2][BM * BK];
        __shared__ float bs[2][BK * BN];
        int stage = 0;
        cp_async_stage<BM, BN, BK, FP32_THREADS>(
            a, b, as[0], bs[0], m, n, k, row0, col0, 0);
        for (int k0 = 0; k0 < k; k0 += BK) {
            __pipeline_wait_prior(0);
            __syncthreads();
            const int next = k0 + BK;
            const int next_stage = stage ^ 1;
            if (next < k) {
                cp_async_stage<BM, BN, BK, FP32_THREADS>(
                    a, b, as[next_stage], bs[next_stage],
                    m, n, k, row0, col0, next);
            }
            #pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                float ar[8];
                float br[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ar[i] = as[stage][(ty * 8 + i) * BK + kk];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    br[j] = bs[stage][kk * BN + tx * 8 + j];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
            stage = next_stage;
        }
    } else {
        __shared__ float as[BM * BK];
        __shared__ float bs[BK * BN];
        for (int k0 = 0; k0 < k; k0 += BK) {
            if constexpr (VectorLoads) {
                load_stage_vectorized<BM, BN, BK, FP32_THREADS>(
                    a, b, as, bs, m, n, k, row0, col0, k0);
            } else {
                load_shared_scalar<BM, BN, BK, FP32_THREADS>(
                    a, b, as, bs, m, n, k, row0, col0, k0);
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                float ar[8];
                float br[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ar[i] = as[(ty * 8 + i) * BK + kk];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    br[j] = bs[kk * BN + tx * 8 + j];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = row0 + ty * 8 + i;
        if (row >= m) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + tx * 8 + j;
            if (col < n) {
                c[static_cast<std::size_t>(row) * n + col] = acc[i][j];
            }
        }
    }
}

template <bool Fused>
__global__ __launch_bounds__(BF16_THREADS)
void gemm_bf16_mma_kernel(const __nv_bfloat16* __restrict__ a,
                          const __nv_bfloat16* __restrict__ b,
                          const float* __restrict__ bias,
                          float* __restrict__ c,
                          int m, int n, int k) {
    constexpr int BM = BF16_BM;
    constexpr int BN = BF16_BN;
    constexpr int BK = BF16_BK;
    constexpr int A_STRIDE = BF16_A_STRIDE;
    constexpr int B_STRIDE = BF16_B_STRIDE;
    struct SharedStorage {
        __nv_bfloat16 a[2][BM][A_STRIDE];
        __nv_bfloat16 b[2][BK][B_STRIDE];
    };
    __shared__ SharedStorage storage;

    // Process 16 M tiles per N sweep. The group keeps A resident while each B
    // tile is reused across the group, reducing L2 replacement thrashing.
    constexpr int M_GROUP = 16;
    const int linear_block = blockIdx.x + blockIdx.y * gridDim.x;
    const int group_width = M_GROUP * gridDim.x;
    const int group = linear_block / group_width;
    const int first_m = group * M_GROUP;
    const int group_rows = min(
        static_cast<int>(gridDim.y) - first_m, M_GROUP);
    const int within_group = linear_block - group * group_width;
    const int block_m = first_m + within_group % group_rows;
    const int block_n = within_group / group_rows;
    const int tile_row = block_m * BM;
    const int tile_col = block_n * BN;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    constexpr int M_FRAGMENTS = 2;
    const int warp_m = (warp / 4) * 32;
    const int warp_n = (warp % 4) * 32;

    float acc[M_FRAGMENTS][4][4] = {};

    cp_async_bf16_stage<BM, BN, BK, A_STRIDE, B_STRIDE>(
        a, b, storage.a[0], storage.b[0],
        m, n, k, tile_row, tile_col, 0);
    int stage = 0;
    for (int k0 = 0; k0 < k; k0 += BK) {
        const int next = k0 + BK;
        const int next_stage = stage ^ 1;
        // The next iteration's top barrier also protects stage reuse, so a
        // second barrier at the end of the K loop is unnecessary.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (next < k) {
            cp_async_bf16_stage<BM, BN, BK, A_STRIDE, B_STRIDE>(
                a, b,
                storage.a[next_stage],
                storage.b[next_stage],
                m, n, k, tile_row, tile_col, next);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            std::uint32_t af[M_FRAGMENTS][4];
            const __nv_bfloat16* shared_a =
                &storage.a[stage][0][0];
            // A is row-major 16x16; x4 supplies the four MMA A registers.
            #pragma unroll
            for (int mi = 0; mi < M_FRAGMENTS; ++mi) {
                const int row = warp_m + mi * 16 + (lane & 15);
                const int col = kk + (lane >> 4) * 8;
                ldmatrix_x4(
                    af[mi],
                    shared_a + swizzled_offset<A_STRIDE>(row, col));
            }
            const __nv_bfloat16* shared_b =
                &storage.b[stage][0][0];
            // B is row-major KxN. ldmatrix.trans produces the column-major
            // operand expected by mma.sync.m16n8k16.
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                std::uint32_t bf[2];
                const int row = kk + (lane & 15);
                const int col = warp_n + ni * 8;
                ldmatrix_x2_trans(
                    bf, shared_b + swizzled_offset<B_STRIDE>(row, col));
                #pragma unroll
                for (int mi = 0; mi < M_FRAGMENTS; ++mi) {
                    mma_bf16_m16n8k16(acc[mi][ni], af[mi], bf);
                }
            }
        }
        stage = next_stage;
    }

    const int lane_row = lane >> 2;
    const int lane_col = (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < M_FRAGMENTS; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gr0 = tile_row + warp_m + mi * 16 + lane_row;
            const int gr1 = gr0 + 8;
            const int gc0 = tile_col + warp_n + ni * 8 + lane_col;
            const int gc1 = gc0 + 1;
            if (gr0 < m && gc0 < n) {
                float value = acc[mi][ni][0];
                if constexpr (Fused) value = silu(value + bias[gc0]);
                c[static_cast<std::size_t>(gr0) * n + gc0] = value;
            }
            if (gr0 < m && gc1 < n) {
                float value = acc[mi][ni][1];
                if constexpr (Fused) value = silu(value + bias[gc1]);
                c[static_cast<std::size_t>(gr0) * n + gc1] = value;
            }
            if (gr1 < m && gc0 < n) {
                float value = acc[mi][ni][2];
                if constexpr (Fused) value = silu(value + bias[gc0]);
                c[static_cast<std::size_t>(gr1) * n + gc0] = value;
            }
            if (gr1 < m && gc1 < n) {
                float value = acc[mi][ni][3];
                if constexpr (Fused) value = silu(value + bias[gc1]);
                c[static_cast<std::size_t>(gr1) * n + gc1] = value;
            }
        }
    }
}

template <int BM, int BN, int BK, int BR, int BC, int TM, int TN>
__global__ __launch_bounds__(BR * BC)
void gemm_fp32_cpasync_sweep_kernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int m, int n, int k) {
    static_assert(BM == BR * TM);
    static_assert(BN == BC * TN);
    constexpr int THREADS = BR * BC;
    constexpr int A_TILE = BM * BK;
    constexpr int B_TILE = BK * BN;
    constexpr int STAGE_STRIDE = A_TILE + B_TILE;

    extern __shared__ float shared[];

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    float acc[TM][TN] = {};

    int stage = 0;
    cp_async_stage<BM, BN, BK, THREADS>(
        a, b, shared, shared + A_TILE, m, n, k, row0, col0, 0);
    for (int k0 = 0; k0 < k; k0 += BK) {
        __pipeline_wait_prior(0);
        __syncthreads();
        float* current_as = shared + stage * STAGE_STRIDE;
        float* current_bs = current_as + A_TILE;
        const int next = k0 + BK;
        const int next_stage = stage ^ 1;
        if (next < k) {
            float* next_as = shared + next_stage * STAGE_STRIDE;
            cp_async_stage<BM, BN, BK, THREADS>(
                a, b, next_as, next_as + A_TILE,
                m, n, k, row0, col0, next);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float ar[TM];
            float br[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                ar[i] = current_as[(ty * TM + i) * BK + kk];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                br[j] = current_bs[kk * BN + tx * TN + j];
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + ty * TM + i;
        if (row >= m) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = col0 + tx * TN + j;
            if (col < n) {
                c[static_cast<std::size_t>(row) * n + col] = acc[i][j];
            }
        }
    }
}

template <int BM, int BN, int BK, int BR, int BC, int TM, int TN>
void launch_fp32_sweep(const float* a, const float* b, float* c,
                       int m, int n, int k, cudaStream_t stream) {
    constexpr int SHARED_BYTES =
        2 * (BM * BK + BK * BN) * static_cast<int>(sizeof(float));
    static const cudaError_t attribute_status = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(
            gemm_fp32_cpasync_sweep_kernel<BM, BN, BK, BR, BC, TM, TN>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        SHARED_BYTES);
    if (attribute_status != cudaSuccess) {
        throw std::runtime_error(
            "cudaFuncSetAttribute failed: " +
            std::string(cudaGetErrorString(attribute_status)));
    }
    const dim3 block(BC, BR);
    const dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM);
    gemm_fp32_cpasync_sweep_kernel<BM, BN, BK, BR, BC, TM, TN>
        <<<grid, block, SHARED_BYTES, stream>>>(a, b, c, m, n, k);
}

__global__ void gemm_naive_fp32_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c, int m, int n, int k) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    float sum = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        sum += a[static_cast<std::size_t>(row) * k + kk] *
               b[static_cast<std::size_t>(kk) * n + col];
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

__global__ void gemm_coalesced_fp32_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c, int m, int n, int k) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int row = blockIdx.y * 8 + threadIdx.y;
    if (row >= m || col >= n) return;
    float sums[4] = {};
    int kk = 0;
    for (; kk + 3 < k; kk += 4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            sums[u] = fmaf(
                __ldg(a + static_cast<std::size_t>(row) * k + kk + u),
                __ldg(b + static_cast<std::size_t>(kk + u) * n + col),
                sums[u]);
        }
    }
    float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (; kk < k; ++kk) {
        sum = fmaf(a[static_cast<std::size_t>(row) * k + kk],
                   b[static_cast<std::size_t>(kk) * n + col], sum);
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

__global__ void gemm_shared_fp32_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c, int m, int n, int k) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 16;
    __shared__ float as[BM][BK];
    __shared__ float bs[BK][BN];
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    float sum[4] = {};
    for (int k0 = 0; k0 < k; k0 += BK) {
        for (int idx = ty * blockDim.x + tx; idx < BM * BK;
             idx += blockDim.x * blockDim.y) {
            const int r = idx / BK;
            const int kk = idx % BK;
            as[r][kk] = row0 + r < m && k0 + kk < k
                ? a[static_cast<std::size_t>(row0 + r) * k + k0 + kk] : 0.0f;
        }
        for (int idx = ty * blockDim.x + tx; idx < BK * BN;
             idx += blockDim.x * blockDim.y) {
            const int kk = idx / BN;
            const int col = idx % BN;
            bs[kk][col] = k0 + kk < k && col0 + col < n
                ? b[static_cast<std::size_t>(k0 + kk) * n + col0 + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                sum[r] = fmaf(as[ty + r * 8][kk], bs[kk][tx], sum[r]);
            }
        }
        __syncthreads();
    }
    const int col = col0 + tx;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + ty + r * 8;
        if (row < m && col < n) {
            c[static_cast<std::size_t>(row) * n + col] = sum[r];
        }
    }
}

__global__ void bias_silu_separate_kernel(
    float* __restrict__ c, const float* __restrict__ bias,
    std::size_t count, int n) {
    const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const int col = idx % n;
        c[idx] = silu(c[idx] + bias[col]);
    }
}

}  // namespace

const char* kernel_name(GemmKernel kernel) {
    switch (kernel) {
        case GemmKernel::NaiveFp32: return "gemm_naive_fp32";
        case GemmKernel::CoalescedFp32: return "gemm_coalesced_fp32";
        case GemmKernel::SharedFp32: return "gemm_shared_fp32";
        case GemmKernel::RegisterFp32: return "gemm_register_fp32";
        case GemmKernel::VectorizedFp32: return "gemm_vectorized_fp32";
        case GemmKernel::CpAsyncFp32: return "gemm_cp_async_fp32";
        case GemmKernel::Fp32SweepF0: return "gemm_fp32_cpasync_f0_64x64x16";
        case GemmKernel::Fp32SweepF1: return "gemm_fp32_cpasync_f1_64x128x16";
        case GemmKernel::Fp32SweepF2: return "gemm_fp32_cpasync_f2_128x64x16";
        case GemmKernel::Fp32SweepF3: return "gemm_fp32_cpasync_f3_128x128x16";
        case GemmKernel::Fp32SweepF4: return "gemm_fp32_cpasync_f4_128x128x8";
        case GemmKernel::Fp32SweepF5: return "gemm_fp32_cpasync_f5_128x128x32";
        case GemmKernel::Bf16TensorCore: return "gemm_bf16_tensorcore";
        case GemmKernel::Bf16TensorCoreFusedBiasSilu:
            return "gemm_bf16_tensorcore_fused_bias_silu";
        case GemmKernel::BiasSiluSeparate: return "bias_silu_separate";
    }
    return "unknown";
}

void launch_naive_fp32(const float* a, const float* b, float* c,
                       int m, int n, int k, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (m + 15) / 16);
    gemm_naive_fp32_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

void launch_coalesced_fp32(const float* a, const float* b, float* c,
                           int m, int n, int k, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((n + 31) / 32, (m + 7) / 8);
    gemm_coalesced_fp32_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

void launch_shared_fp32(const float* a, const float* b, float* c,
                        int m, int n, int k, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((n + 31) / 32, (m + 31) / 32);
    gemm_shared_fp32_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

void launch_register_fp32(const float* a, const float* b, float* c,
                          int m, int n, int k, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((n + FP32_BN - 1) / FP32_BN, (m + FP32_BM - 1) / FP32_BM);
    gemm_tiled_fp32_kernel<false, false><<<grid, block, 0, stream>>>(
        a, b, c, m, n, k);
}

void launch_vectorized_fp32(const float* a, const float* b, float* c,
                            int m, int n, int k, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((n + FP32_BN - 1) / FP32_BN, (m + FP32_BM - 1) / FP32_BM);
    gemm_tiled_fp32_kernel<true, false><<<grid, block, 0, stream>>>(
        a, b, c, m, n, k);
}

void launch_cp_async_fp32(const float* a, const float* b, float* c,
                          int m, int n, int k, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((n + FP32_BN - 1) / FP32_BN, (m + FP32_BM - 1) / FP32_BM);
    gemm_tiled_fp32_kernel<false, true><<<grid, block, 0, stream>>>(
        a, b, c, m, n, k);
}

void launch_cp_async_fp32_f0(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<64, 64, 16, 8, 8, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_cp_async_fp32_f1(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<64, 128, 16, 8, 16, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_cp_async_fp32_f2(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<128, 64, 16, 16, 8, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_cp_async_fp32_f3(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<128, 128, 16, 16, 16, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_cp_async_fp32_f4(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<128, 128, 8, 16, 16, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_cp_async_fp32_f5(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream) {
    launch_fp32_sweep<128, 128, 32, 16, 16, 8, 8>(
        a, b, c, m, n, k, stream);
}

void launch_bf16_tensorcore(const __nv_bfloat16* a,
                            const __nv_bfloat16* b,
                            float* c,
                            int m, int n, int k,
                            cudaStream_t stream) {
    dim3 block(32, 16);
    dim3 grid((n + BF16_BN - 1) / BF16_BN, (m + BF16_BM - 1) / BF16_BM);
    gemm_bf16_mma_kernel<false><<<grid, block, 0, stream>>>(
        a, b, nullptr, c, m, n, k);
}

void launch_bf16_tensorcore_fused_bias_silu(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const float* bias,
    float* c,
    int m, int n, int k,
    cudaStream_t stream) {
    dim3 block(32, 16);
    dim3 grid((n + BF16_BN - 1) / BF16_BN, (m + BF16_BM - 1) / BF16_BM);
    gemm_bf16_mma_kernel<true><<<grid, block, 0, stream>>>(
        a, b, bias, c, m, n, k);
}

void launch_bias_silu_separate(float* c, const float* bias,
                               std::size_t count, int n,
                               cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    bias_silu_separate_kernel<<<grid, block, 0, stream>>>(c, bias, count, n);
}

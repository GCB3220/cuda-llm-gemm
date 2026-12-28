#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

enum class GemmKernel {
    NaiveFp32,
    CoalescedFp32,
    SharedFp32,
    RegisterFp32,
    VectorizedFp32,
    CpAsyncFp32,
    Fp32SweepF0,
    Fp32SweepF1,
    Fp32SweepF2,
    Fp32SweepF3,
    Fp32SweepF4,
    Fp32SweepF5,
    Bf16TensorCore,
    Bf16TensorCoreFusedBiasSilu,
    BiasSiluSeparate,
};

const char* kernel_name(GemmKernel kernel);

void launch_naive_fp32(const float* a, const float* b, float* c,
                       int m, int n, int k, cudaStream_t stream);
void launch_coalesced_fp32(const float* a, const float* b, float* c,
                           int m, int n, int k, cudaStream_t stream);
void launch_shared_fp32(const float* a, const float* b, float* c,
                        int m, int n, int k, cudaStream_t stream);
void launch_register_fp32(const float* a, const float* b, float* c,
                          int m, int n, int k, cudaStream_t stream);
void launch_vectorized_fp32(const float* a, const float* b, float* c,
                            int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32(const float* a, const float* b, float* c,
                          int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f0(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f1(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f2(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f3(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f4(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_cp_async_fp32_f5(const float* a, const float* b, float* c,
                             int m, int n, int k, cudaStream_t stream);
void launch_bf16_tensorcore(const __nv_bfloat16* a,
                            const __nv_bfloat16* b,
                            float* c,
                            int m, int n, int k,
                            cudaStream_t stream);
void launch_bf16_tensorcore_fused_bias_silu(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const float* bias,
    float* c,
    int m, int n, int k,
    cudaStream_t stream);
void launch_bias_silu_separate(float* c, const float* bias,
                               std::size_t count, int n,
                               cudaStream_t stream);

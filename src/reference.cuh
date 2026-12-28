#pragma once

#include <cuda_bf16.h>

void cublas_gemm_fp32(const float* a, const float* b, float* c,
                      int m, int n, int k);
void cublas_gemm_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                      float* c, int m, int n, int k);

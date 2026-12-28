#include "reference.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + " failed with status " +
            std::to_string(static_cast<int>(status)));
    }
}

struct CublasHandle {
    cublasHandle_t handle{};
    CublasHandle() {
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
        check_cublas(cublasCreate(&handle), "cublasCreate");
        check_cublas(
            cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH),
            "cublasSetMathMode");
        check_cublas(
            cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST),
            "cublasSetPointerMode");
    }
    ~CublasHandle() {
        if (handle != nullptr) cublasDestroy(handle);
    }
};

CublasHandle& handle() {
    static CublasHandle instance;
    return instance;
}

}  // namespace

void cublas_gemm_fp32(const float* a, const float* b, float* c,
                      int m, int n, int k) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasSgemm(
            handle().handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n,
            m,
            k,
            &alpha,
            b,
            n,
            a,
            k,
            &beta,
            c,
            n),
        "cublasSgemm");
}

void cublas_gemm_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                      float* c, int m, int n, int k) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasGemmEx(
            handle().handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n,
            m,
            k,
            &alpha,
            b,
            CUDA_R_16BF,
            n,
            a,
            CUDA_R_16BF,
            k,
            &beta,
            c,
            CUDA_R_32F,
            n,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
}

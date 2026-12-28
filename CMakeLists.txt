cmake_minimum_required(VERSION 3.28)

project(cuda_llm_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit 12.6 REQUIRED)

add_executable(cuda_llm_gemm
    src/main.cpp
    src/kernels.cu
    src/reference.cpp
)

target_include_directories(cuda_llm_gemm PRIVATE
    src
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(cuda_llm_gemm PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-arch=sm_89;-Xptxas=-v;--expt-relaxed-constexpr>
)

target_link_libraries(cuda_llm_gemm PRIVATE
    CUDA::cublas
    CUDA::cudart
)

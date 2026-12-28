# CUDA LLM GEMM

Reproducible CUDA C++ GEMM optimization for LLM-shaped workloads on
RTX 4060 Laptop GPU (`sm_89`).

The project implements FP32 CUDA-core kernels and BF16 Tensor Core kernels
with FP32 accumulation. CUTLASS, CuTe, and cuBLAS are not used by custom
kernels. cuBLAS is used only as the strict same-precision reference and
performance baseline.

The final BF16 path uses a `128x128x32` CTA, 16 warps, eight FP32
accumulators per warp, two-stage `cp.async`, XOR-swizzled shared memory,
`ldmatrix`, and `mma.sync.m16n8k16`. CTA traversal is grouped across 16 M tiles
for L2 reuse.

## Kernels

- `gemm_naive_fp32`
- `gemm_coalesced_fp32`
- `gemm_shared_fp32`
- `gemm_register_fp32`
- `gemm_vectorized_fp32`
- `gemm_cp_async_fp32`
- `gemm_bf16_tensorcore`
- `gemm_bf16_tensorcore_fused_bias_silu`
- `bias_silu_separate`

The fused epilogue computes:

```text
Y = SiLU(A @ B + bias)
```

## Build

Ensure CUDA Toolkit 12.6 and CMake 3.28 or newer are installed and available
on `PATH`.

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build build -j
```

## Correctness

```bash
scripts/run_tests.sh
```

The test matrix includes:

- `4096 x 4096 x 4096`
- `1/4/8 x 4096 x 4096`
- `127 x 129 x 257`
- `255 x 513 x 769`
- `173 x 257 x 311`

Small workloads use a CPU reference. Larger workloads use cuBLAS with strict
FP32 and TF32 disabled. BF16 inputs are quantized before both the custom and
reference GEMMs.

## Benchmark

```bash
scripts/run_benchmarks.sh
```

Results are appended to `results/benchmark.csv`. Every row records CUDA Event
mean/P50/P95/min/max, TFLOPS, effective bandwidth, correctness error metrics,
temperature, power, and memory/SM clocks.

## Profiling and SASS

```bash
scripts/run_profile.sh
```

NCU reports and text details are in `results/ncu/`. SASS and representative
HMMA/LDGSTS fragments are in `results/sass/`.

Compute Sanitizer cannot initialize in this WSL2 WDDM environment:
the required Windows WDDM debugger interface is disabled and enabling it
requires administrator access. The exact failure is retained in
`results/compute-sanitizer.log`.

```bash
scripts/run_sanitizer.sh
```

## Primary Result

At `4096^3` on RTX 4060 Laptop:

- Naive FP32: `218.63 ms`, `0.629 TFLOPS`
- Final CPAsync FP32: `27.68 ms`, `4.965 TFLOPS`
- BF16 MMA: `6.929 ms`, `19.836 TFLOPS`, `3.995x` over CPAsync FP32
- BF16 fused Bias+SiLU: `6.970 ms`, `19.717 TFLOPS`
- BF16 + separate epilogue: `7.528 ms`
- cuBLAS strict FP32: `25.06 ms`; cuBLAS BF16: `6.462 ms`

BF16 reaches `93.26%` of same-precision cuBLAS TFLOPS. ptxas reports 62
registers/thread, zero spills, and 32 KiB shared memory. The full final test
matrix passes, including non-divisible and small-M shapes.

See `REPORT.md` for the complete analysis and negative results.

## License

MIT

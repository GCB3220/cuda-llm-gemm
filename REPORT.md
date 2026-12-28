# CUDA LLM GEMM Report

## 1. Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Memory | 8188 MiB |
| Compute capability | 8.9 |
| SM count | 24 |
| Driver | 566.26 |
| CUDA compiler | 12.6.77 |
| CMake | 3.28.3 |
| OS | WSL2 Ubuntu 24.04 |
| WSL memory | 7.3 GiB |

Raw environment output is in `results/environment.txt`.

## 2. Implementation Architecture

The project is a standalone CUDA C++17 CMake project targeting `sm_89`.
Custom kernels do not use CUTLASS, CuTe, or cuBLAS. cuBLAS is used only as a
strict same-precision reference and performance baseline.

### FP32 CUDA-core ladder

1. Naive: one output per thread with direct global accumulation.
2. Coalesced: `32x8` output tile, four-way K unrolling, read-only loads.
3. Shared: `32x32x16` CTA with shared A/B tiles.
4. Register: `128x128` CTA, 256 threads, 8x8 outputs per thread.
5. float4: register tile plus aligned 16-byte global-to-shared loads with a
   scalar boundary fallback.
6. CPAsync: two-stage 32 KiB shared pipeline with 16-byte `cp.async`
   transfers overlapped with register-tile compute.

### BF16 Tensor Core

The final BF16 path uses direct PTX rather than WMMA APIs:

- `128x128x32` CTA, 512 threads, and 16 warps.
- Each warp owns a `32x32` output region and eight `m16n8` FP32 accumulators.
- Two-stage `cp.async` pipeline with 16-byte transfers and 32 KiB shared
  memory.
- A/B shared layouts use an XOR swizzle at 8-BF16 granularity.
- A uses `ldmatrix.x4`; row-major B uses `ldmatrix.x2.trans`.
- Compute uses `mma.sync.m16n8k16` with BF16 inputs and FP32 accumulation.
- The double buffer uses one CTA barrier per K tile; the redundant bottom
  barrier was removed and the next iteration's top barrier protects reuse.
- CTA traversal groups 16 M tiles, improving L2 reuse of B across M tiles and
  A across the group's N sweep.
- The fused path computes `SiLU(accumulator + bias[column])` directly from
  accumulator registers, avoiding an intermediate C round trip.
- Boundary outputs are predicated per element; boundary K loads are zero-filled.

## 3. Correctness

Small shapes use a CPU FMA reference. Larger shapes use cuBLAS with
`NVIDIA_TF32_OVERRIDE=0`, `CUBLAS_DEFAULT_MATH`, and
`CUBLAS_COMPUTE_32F`. BF16 inputs are explicitly quantized BF16 values in both
the custom kernel and the FP32-accumulation reference.

Pass criterion:

```text
abs_error <= atol + rtol * abs(reference)
FP32: atol=1e-3, rtol=1e-4
BF16: atol=5e-2, rtol=1e-2
```

All kernels passed:

- `17x31x29`
- `127x129x257`
- `255x513x769`
- `173x257x311`
- `M={1,4,8}, N=4096, K=4096`
- `4096x4096x4096`

Representative final `4096^3` errors:

| Path | Max abs | Max relative | Mean abs |
|---|---:|---:|---:|
| FP32 CPAsync | 0 | 0 | 0 |
| BF16 MMA | 0 | 0 | 0 |
| BF16 Fused | 2.38e-7 | 2.36e-7 | 1.75e-9 |
| BF16 + separate epilogue | 2.38e-7 | 2.36e-7 | 1.75e-9 |

Full output: `results/correctness-all.log`.

Compute Sanitizer cannot initialize on this WSL2 WDDM host because the Windows
debugger interface is unavailable. Exact failure evidence is retained in
`results/compute-sanitizer.log`. Boundary correctness is verified, but this
does not substitute for a sanitizer pass.

## 4. Final Benchmark

Timing uses CUDA Events. Every invocation synchronizes before measurement.
The final CSV records warmup, iterations, repeats, mean/P50/P95/min/max,
TFLOPS, logical minimum-traffic bandwidth, errors, temperature, power, and
clocks.

### Dense `4096^3`

Source: `results/benchmark.csv`, with
`warmup=10, iters=50, repeat=5` for the final compute kernels.

| Kernel | Mean ms | TFLOPS | Effective GB/s |
|---|---:|---:|---:|
| Naive FP32 | 218.634 | 0.629 | 0.92 |
| Coalesced FP32 | 242.748 | 0.566 | 0.83 |
| Shared FP32 | 94.189 | 1.459 | 2.14 |
| Register FP32 | 41.961 | 3.275 | 4.80 |
| float4 FP32 | 29.905 | 4.596 | 6.73 |
| CPAsync FP32 | 27.683 | 4.965 | 7.27 |
| cuBLAS strict FP32 | 25.062 | 5.484 | 8.03 |
| BF16 MMA | 6.929 | 19.836 | 19.37 |
| BF16 fused Bias+SiLU | 6.970 | 19.717 | 19.26 |
| BF16 + separate epilogue | 7.528 | 18.256 | 17.83 |
| cuBLAS BF16 | 6.462 | 21.269 | 20.77 |

Final comparisons:

- BF16 MMA is `3.995x` faster than CPAsync FP32.
- BF16 MMA reaches `93.26%` of same-precision cuBLAS BF16 TFLOPS.
- Fused Bias+SiLU is `7.41%` faster than GEMM plus a separate epilogue.
- Fused is `0.60%` slower than unfused GEMM because the extra `exp` and
  scalar work are no longer hidden at this compute rate.
- ptxas reports 62 registers/thread, 32 KiB shared memory, zero spill stores,
  and zero spill loads for both BF16 specializations.

### LLM Decode-shaped workloads

`N=4096`, `K=4096`, mean ms:

| M | Best custom FP32 | cuBLAS FP32 | BF16 MMA | cuBLAS BF16 |
|---:|---:|---:|---:|---:|
| 1 | Coalesced 0.318 | 0.311 | 0.303 | 0.145 |
| 4 | Coalesced 0.323 | 0.315 | 0.291 | 0.082 |
| 8 | Coalesced 0.513 | 0.316 | 0.394 | 0.081 |

BF16 MMA is now the fastest custom path for these small-M shapes, but the
large CTA still repeats work when M is much smaller than 128. cuBLAS remains
substantially faster because it selects a small-M schedule.

### Fusion negative result

Fusion does not win at small M:

- M=1: `0.3974 ms` fused versus `0.3924 ms` separate (`1.26%` slower).
- M=4: `0.3975 ms` fused versus `0.3947 ms` separate (`0.72%` slower).
- M=8: `0.3962 ms` fused versus `0.3168 ms` separate (`25.0%` slower).

The separate epilogue is nearly free for M=1/4 because its grid is tiny; for
M=8 its bandwidth work is still cheaper than serializing SiLU over the BF16
GEMM CTA.

## 5. NCU on a Large Shape

NCU `--set full` was re-collected at `1024^3`, replacing the earlier
`256^3` grid-underfilled profiles.

| Kernel | Duration us | Compute SM | DRAM | L1/TEX | L2 | Theoretical occ. | Achieved occ. | Regs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 CPAsync | 535.87 | 52.09% | 7.03% | 64.89% | 12.51% | 33.33% | 28.72% | 128 |
| BF16 MMA | 175.84 | 32.26% | 10.70% | 36.51% | 18.68% | 66.67% | 54.65% | 62 |
| BF16 Fused | 177.66 | 31.89% | 10.67% | 37.99% | 19.51% | 66.67% | 55.84% | 62 |

The BF16 kernel has 655,360 excessive shared wavefronts out of 1,966,080
observed wavefronts. XOR swizzling and direct MMA reduced LSU pressure relative
to the padded WMMA designs, but shared/L1 remains the largest NCU throughput
component. Reports and text exports are in `results/ncu/`.

## 6. SASS

The final binary contains 32 `HMMA.16816.F32.BF16` instructions and 20
`LDGSTS` instructions across the compiled specializations. Representative
fragments include:

```text
LDGSTS.E.BYPASS.128 [R15], [R4.64]
LDSM.16.MT88.2 R44, [R44+0x4000]
LDSM.16.M88.4 R36, [R36]
HMMA.16816.F32.BF16 R24, R40, R2.reuse, R24
```

Full SASS: `results/sass/cuda_llm_gemm.sass`.

## 7. Real Tuning History

All numbers below are local measurements; unsuccessful configurations remain
retained.

| Stage | `4096^3` time | TFLOPS | Outcome |
|---|---:|---:|---|
| Initial WMMA `64x32` | 36.22 ms | 3.79 | Baseline |
| WMMA `64x64`, 2 acc/warp | 28.64 ms | 4.80 | Positive |
| BK64 + padding + cp.async | 13.20 ms | 10.42 | Positive |
| WMMA `64x128`, 4 acc/warp | 10.77 ms | 12.76 | Positive |
| WMMA `128x64`, 4 acc/warp | 10.65 ms | 12.90 | Positive |
| WMMA `128x128`, 8 acc/warp | 8.50 ms | 16.16 | Positive |
| `128x96`, 6 acc/warp | 10.57 ms | 13.00 | Negative |
| `128x128`, BK64 dynamic shared | 9.45 ms | 14.54 | Negative |
| Swizzled `ldmatrix/mma.sync` | 7.88 ms | 17.44 | Positive |
| 16-warp direct MMA | 7.85 ms | 17.52 | Positive |
| `256x128`, 32-warp CTA | 8.07 ms | 17.03 | Negative |
| Three-stage cp.async | 8.00 ms | 17.19 | Negative |
| M_GROUP=8 L2 swizzle | 7.64 ms | 17.99 | Positive |
| M_GROUP=16 L2 swizzle | 7.16 ms | 19.20 | Positive |
| Single-barrier double buffer | 6.83 ms | 20.12 | Positive |

M_GROUP=12 reached 18.96 TFLOPS and M_GROUP=20 reached 18.55 TFLOPS, both
below M_GROUP=16. The 128x256 large-tile test produced 10.25 TFLOPS at
`1024^3`. Stride-only padding sweeps at A40/A48/A56 and B136/B144/B152 were
effectively identical.

## 8. Negative Results and Limits

- `128x96`, BK64, three-stage cp.async, 32-warp/4-accumulator, and 1024-thread
  large tiles all reduced measured throughput.
- The best 4096 result is sensitive to clock/thermal state. Three independent
  pre-final processes ranged from 18.91 to 19.09 TFLOPS; the final unified
  harness measured 19.84 TFLOPS.
- The BF16 kernel is optimized for dense GEMM. It is not a production
  small-M decode schedule.
- Effective bandwidth is logical minimum traffic, not measured HBM bytes.
- NCU profiling uses one cold launch and CUDA-GPU replay; its duration is not
  a replacement for the CUDA Event benchmark.
- Compute Sanitizer is blocked by the local WSL2 WDDM configuration.

## 9. Reproduction

Ensure CUDA Toolkit 12.6 and CMake 3.28 or newer are installed and available
on `PATH`.

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build build -j

scripts/run_tests.sh
scripts/run_benchmarks.sh
scripts/run_profile.sh
```

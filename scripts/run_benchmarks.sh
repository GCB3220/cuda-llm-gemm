#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
bin=./build/cuda_llm_gemm
rm -f results/benchmark.csv
: > results/benchmark-all.log

bench() {
  "$bin" "$@" 2>&1 | tee -a results/benchmark-all.log
}

for kernel in gemm_naive_fp32 gemm_coalesced_fp32 gemm_shared_fp32; do
  bench --kernel "$kernel" --m 4096 --n 4096 --k 4096 \
    --dtype fp32 --warmup 3 --iters 10 --repeat 3 --check
done
for kernel in gemm_register_fp32 gemm_vectorized_fp32 gemm_cp_async_fp32; do
  bench --kernel "$kernel" --m 4096 --n 4096 --k 4096 \
    --dtype fp32 --warmup 10 --iters 50 --repeat 5 --check
done
bench --kernel cublas --m 4096 --n 4096 --k 4096 \
  --dtype fp32 --warmup 10 --iters 50 --repeat 5 --check

for kernel in gemm_bf16_tensorcore gemm_bf16_tensorcore_fused_bias_silu bias_silu_separate; do
  bench --kernel "$kernel" --m 4096 --n 4096 --k 4096 \
    --dtype bf16 --warmup 10 --iters 50 --repeat 5 --check
done
bench --kernel cublas --m 4096 --n 4096 --k 4096 \
  --dtype bf16 --warmup 10 --iters 50 --repeat 5 --check

for m in 1 4 8; do
  for kernel in gemm_naive_fp32 gemm_coalesced_fp32 gemm_shared_fp32 \
    gemm_register_fp32 gemm_vectorized_fp32 gemm_cp_async_fp32; do
    bench --kernel "$kernel" --m "$m" --n 4096 --k 4096 \
      --dtype fp32 --warmup 10 --iters 50 --repeat 5 --check
  done
  bench --kernel cublas --m "$m" --n 4096 --k 4096 \
    --dtype fp32 --warmup 10 --iters 50 --repeat 5 --check
  for kernel in gemm_bf16_tensorcore gemm_bf16_tensorcore_fused_bias_silu bias_silu_separate; do
    bench --kernel "$kernel" --m "$m" --n 4096 --k 4096 \
      --dtype bf16 --warmup 10 --iters 50 --repeat 5 --check
  done
  bench --kernel cublas --m "$m" --n 4096 --k 4096 \
    --dtype bf16 --warmup 10 --iters 50 --repeat 5 --check
done

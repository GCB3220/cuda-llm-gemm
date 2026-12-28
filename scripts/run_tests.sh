#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
bin=./build/cuda_llm_gemm

fp32_kernels=(
  gemm_naive_fp32
  gemm_coalesced_fp32
  gemm_shared_fp32
  gemm_register_fp32
  gemm_vectorized_fp32
  gemm_cp_async_fp32
)
bf16_kernels=(
  gemm_bf16_tensorcore
  gemm_bf16_tensorcore_fused_bias_silu
  bias_silu_separate
)

log=results/correctness-all.log
: > "$log"

run_shapes() {
  local m=$1 n=$2 k=$3
  for kernel in "${fp32_kernels[@]}"; do
    "$bin" --kernel "$kernel" --m "$m" --n "$n" --k "$k" \
      --dtype fp32 --warmup 0 --iters 0 --repeat 0 --check
  done
  for kernel in "${bf16_kernels[@]}"; do
    "$bin" --kernel "$kernel" --m "$m" --n "$n" --k "$k" \
      --dtype bf16 --warmup 0 --iters 0 --repeat 0 --check
  done
}

{
  run_shapes 17 31 29
  run_shapes 127 129 257
  run_shapes 255 513 769
  run_shapes 173 257 311
  for m in 1 4 8; do run_shapes "$m" 4096 4096; done
  run_shapes 4096 4096 4096
} 2>&1 | tee -a "$log"

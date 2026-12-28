#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

bin=./build/cuda_llm_gemm
csv=results/fp32-cpasync-tile-sweep.csv
log=results/fp32-cpasync-tile-sweep.log
rm -f "$csv"
: > "$log"

kernels=(
  gemm_fp32_cpasync_f0_64x64x16
  gemm_fp32_cpasync_f1_64x128x16
  gemm_fp32_cpasync_f2_128x64x16
  gemm_fp32_cpasync_f3_128x128x16
  gemm_fp32_cpasync_f4_128x128x8
  gemm_fp32_cpasync_f5_128x128x32
)

for kernel in "${kernels[@]}"; do
  "$bin" \
    --kernel "$kernel" \
    --m 4096 --n 4096 --k 4096 \
    --dtype fp32 \
    --warmup 10 --iters 50 --repeat 5 \
    --check \
    --results "$csv" \
    2>&1 | tee -a "$log"
done

#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

compute-sanitizer --tool memcheck --error-exitcode 9 \
  ./build/cuda_llm_gemm \
  --kernel gemm_cp_async_fp32 \
  --m 127 --n 129 --k 257 --dtype fp32 \
  --warmup 0 --iters 0 --repeat 0 --check \
  > results/compute-sanitizer.log 2>&1

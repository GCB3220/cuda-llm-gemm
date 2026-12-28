#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
bin=./build/cuda_llm_gemm
mkdir -p results/ncu results/sass

ncu -f --set full --target-processes all --launch-count 1 \
  --kernel-name-base demangled --kernel-name regex:gemm_tiled_fp32_kernel \
  -o results/ncu/fp32_cp_async "$bin" --kernel gemm_cp_async_fp32 \
  --m 1024 --n 1024 --k 1024 --dtype fp32 --warmup 0 --iters 0 --repeat 0 --check \
  > results/ncu/fp32_cp_async.log 2>&1
ncu -f --set full --target-processes all --launch-count 1 \
  --kernel-name-base demangled --kernel-name regex:gemm_bf16_mma_kernel \
  -o results/ncu/bf16_tensorcore "$bin" --kernel gemm_bf16_tensorcore \
  --m 1024 --n 1024 --k 1024 --dtype bf16 --warmup 0 --iters 0 --repeat 0 --check \
  > results/ncu/bf16_tensorcore.log 2>&1
ncu -f --set full --target-processes all --launch-count 1 \
  --kernel-name-base demangled --kernel-name regex:gemm_bf16_mma_kernel \
  -o results/ncu/bf16_fused "$bin" --kernel gemm_bf16_tensorcore_fused_bias_silu \
  --m 1024 --n 1024 --k 1024 --dtype bf16 --warmup 0 --iters 0 --repeat 0 --check \
  > results/ncu/bf16_fused.log 2>&1

for name in fp32_cp_async bf16_tensorcore bf16_fused; do
  ncu --import "results/ncu/${name}.ncu-rep" --page details --print-details all \
    > "results/ncu/${name}_details.txt" 2>&1
done

cuobjdump --dump-sass "$bin" > results/sass/cuda_llm_gemm.sass
rg -n -C 3 'HMMA|LDGSTS' results/sass/cuda_llm_gemm.sass \
  > results/sass/representative-fragments.txt

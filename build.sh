#!/bin/bash
# build the OptiQ tools: quantize, imatrix, perplexity / KL divergence, gguf-split and the analysis tools
#   ./build.sh            CUDA for the native GPU arch plus the CPU backend
#   CUDA=0 ./build.sh     CPU only
#   ARCH=89 ./build.sh    CUDA for a given compute capability
# without ARCH the compute capabilities of the GPUs in the machine are taken from nvidia-smi, and without a GPU
# the default architecture list of ggml is used
set -e
cd "$(dirname "$0")"
CUDA=${CUDA:-1}
if [ -z "$ARCH" ] && command -v nvidia-smi > /dev/null; then
    ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | tr -d . | sort -u | paste -sd ';')
fi
if [ "$CUDA" = 1 ]; then
    command -v nvcc > /dev/null || export PATH=/usr/local/cuda/bin:$PATH
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON ${ARCH:+-DCMAKE_CUDA_ARCHITECTURES="$ARCH"}
else
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
fi
cmake --build build -j "$(nproc)"
ls build/bin

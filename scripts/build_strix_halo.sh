#!/usr/bin/env bash
# gfx1151 専用。既存の RDNA4 ビルドやシステムの ROCm 構成は変更しない。
set -euo pipefail

if [[ $# -gt 1 || ${1:-} == -h || ${1:-} == --help ]]; then
    echo "Usage: $0 [build-dir]   (ROCM_PATH, SHELF_LIBCXX_LLVM_ROOT, JOBS)"
    [[ $# -le 1 ]] && exit 0
    exit 2
fi
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
out=${1:-"$repo/build-strix-halo"}
jobs=${JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be a positive integer' >&2; exit 2; }

if [[ -z ${ROCM_PATH:-} ]]; then
    if command -v rocm-sdk >/dev/null; then
        ROCM_PATH=$(rocm-sdk path --root)
    elif [[ -x /opt/rocm/core/lib/llvm/bin/clang++ ]]; then
        ROCM_PATH=/opt/rocm/core
    else
        ROCM_PATH=/opt/rocm
    fi
fi
libcxx=${SHELF_LIBCXX_LLVM_ROOT:-/usr/lib/llvm-23}
if [[ ! -x "$ROCM_PATH/lib/llvm/bin/clang++" ||
      ! -f "$libcxx/include/c++/v1/vector" || ! -f "$libcxx/lib/libc++.so" ]]; then
    echo 'Check ROCM_PATH (AMD clang++) and SHELF_LIBCXX_LLVM_ROOT (libc++ 23)' >&2
    exit 2
fi
if [[ -f "$out/CMakeCache.txt" ]] && ! grep -Eq '^CMAKE_HIP_ARCHITECTURES:[^=]+=gfx1151$' "$out/CMakeCache.txt"; then
    echo 'Use a new build directory for gfx1151' >&2
    exit 2
fi

ROCM_PATH=$(cd -- "$ROCM_PATH" && pwd -P)
libcxx=$(cd -- "$libcxx" && pwd -P)
export ROCM_PATH
export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$libcxx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CXX="$ROCM_PATH/lib/llvm/bin/clang++"
export HIPCXX="$CXX"

cmake -S "$repo" -B "$out" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_PLATFORM=amd \
    -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_HIP_COMPILER="$HIPCXX" \
    -DSHELF_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DSHELF_LIBCXX_LLVM_ROOT="$libcxx" \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 \
    -DSHELF_HY4_ONLY=OFF -DSHELF_BUILD_BENCHMARKS=ON \
    -DSHELF_BUILD_TESTS=ON -DSHELF_BUILD_OPTIONAL_TESTS=OFF
cmake --build "$out" --parallel "$jobs"
printf 'Next: python3 %q --build-dir %q\n' "$repo/scripts/check_strix_halo.py" "$out"

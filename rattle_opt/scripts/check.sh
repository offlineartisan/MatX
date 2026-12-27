#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/rattle_opt"

CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
bazel test --disk_cache="$CACHE" --jobs=2 --nocache_test_results \
  @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...
bazel build --disk_cache="$CACHE" --jobs=2 \
  //:matx_bridge //:libmatx_rattle.so

mkdir -p "$ROOT/rattle_opt/build"
cp "$ROOT/rattle_opt/bazel-bin/libmatx_rattle.so" "$ROOT/rattle_opt/build/"

g++ -O3 -std=c++20 -Wall -Wextra \
  -I"$ROOT/include" -I/opt/cuda/include -I/opt/cuda/include/cccl \
  -I"$ROOT/rattle_opt/include" \
  "$ROOT/rattle_opt/harness/test_rattle_ffi.cpp" \
  -L"$ROOT/rattle_opt/build" -Wl,-rpath,"$ROOT/rattle_opt/build" -lmatx_rattle \
  -o "$ROOT/rattle_opt/build/test_rattle_ffi"

taskset -c 0 "$ROOT/rattle_opt/build/test_rattle_ffi"

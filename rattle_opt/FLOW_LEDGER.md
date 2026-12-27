# Flow Ledger — NVIDIA/MatX (`matx::detail::float_to_fp16_bits` / `float_to_bf16_bits` / `float_to_half_constexpr`)

## 1. Policy, License & Rules Gate
- **Upstream:** `NVIDIA/MatX`, base branch `main`
- **Effective license:** `BSD-3-Clause` at root (`LICENSE`) and all touched files (`include/matx/core/half.h`, `test/00_misc/HalfTests.cu`, `test/CMakeLists.txt`). Strictly permissive; `rattle-opt` may be published after `sanitize_rattle_opt.py`.
- **AI policy:** `AGENTS.md` welcomes contributions with unit tests and preserved behavior; no AI ban.
- **DCO / CLA:** Not required by `CONTRIBUTING.md`; commits signed with `git commit -s`.
- **Open PRs checked:** `#1300`, `#1269`, `#1247`, `#1211`, `#987` — zero overlap with `include/matx/core/half.h` or `test/00_misc/Half*`.

## 2. Red-Test & Upstream Defect Audit (Exhaustive `2^32`)
Executed on unmodified `upstream/main` (`nvcc 13.5`, `-O3 -std=c++20 -arch=sm_75`, AMD Ryzen 9 7900X3D + NVIDIA GeForce RTX 2080 Ti):
- `test/00_misc/HalfTests.cu` failed compilation (RED) on unmodified `upstream/main`:
  - `static_assert(IsBf16NaN(Bf16FromU32(0x7fffffffu)))` failed (`0x7fffffff -> 0x8000`, `-0.0`)
  - `static_assert(IsBf16NaN(Bf16FromU32(0xffffffffu)))` failed (`0xffffffff -> 0x0000`, `+0.0`)
  - `static_assert(IsBf16NaN(Bf16FromU32(0x7f800001u)))` failed (`0x7f800001 -> 0x7f80`, `+Inf`)
  - `static_assert(IsFp16NaN(Fp16FromU32(0x7f800001u)))` failed (`0x7f800001 -> 0x7c00`, `+Inf`)
  - Plus FP16 RNE rounding/overflow/subnormal `static_assert`s failed.
- Exhaustive `2^32` (4,294,967,296) float32 scan against CUDA `__float2half_rn` / `__float2bfloat16_rn`:
  - `float_to_fp16_bits`: `352,289,792` non-NaN rounding mismatches + `16,382` NaN-to-Inf corruptions (`369,067,006` total bit diffs vs `__float2half_rn`).
  - `float_to_bf16_bits`: `0` non-NaN mismatches + `131,072` NaN corruptions (`0x7fff8000..0x7fffffff -> -0.0`, `0xffff8000..0xffffffff -> +0.0`, `0x7f800001..0x7f808000 -> +Inf`, `0xff800001..0xff808000 -> -Inf`).

## 3. Rattle Proofs (`rattle_opt/`)
- **Crates:** `//base:matx_base`, `//opt:matx_opt`, `//:matx_bridge`, `//:libmatx_rattle.so`
- **Trust tier:** `#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, **0 axioms**, **0 `unsafe` blocks/fns**, **0 `dsp_core` duplicates** (`dup_scan.py`).
- **Properties proved:**
  - `float_bits_to_bf16_base`: exact `f32_to_bf16_spec`, `nan_preserved` (`abs_bits > 0x7f800000 -> 0x7fff`), `sign_preserved`, `inf_preserved`, and textbook IEEE-754 `bf16_rne_law` (`hi + rne_inc hi lo 32768`).
  - `float_bits_to_fp16_base`: exact `f32_to_fp16_spec`, `nan_preserved`, `sign_preserved`, `inf_preserved`, `zero_preserved`, `fp16_normal_rne_law`, and `fp16_subnormal_rne_law` (covering variable shift `14 <= shift <= 24` and carry to `0x0400`).
  - `float_bits_to_bf16_opt` (branchless `wrapping_add` + select) and `float_bits_to_fp16_opt` (single unsigned wrapping-subtraction range check `(abs_bits.wrapping_sub(0x38800000)) < 0x0efff000`): proved bit-for-bit equal to `base` specs over all `u32` inputs.
  - `f32_to_bf16_slice_opt` and `f32_to_fp16_slice_opt`: 8-lane AVX2 SIMD (`u32x8 -> u16x8`, consuming `dsp_core::load_u32x8`) + scalar tail, proved bit-for-bit equal to `base` specs on every element `0 <= i < len`.
- **Verdict:** `bazel test --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...` -> 3/3 PASSED. `bazel build //:matx_bridge //:libmatx_rattle.so` -> succeeded.
- **Codegen audit (`objdump -d libmatx_rattle.so`):** 386 AVX2 `ymm` instructions (`vmovups`, `vandps`, `vpsrld`, `vpaddd`, `vpcmpgtd`), `0` `ud2` traps in exported `matx_rattle_*` functions.
- **Rattle planted-bug checks:**
  1. `base/src/lib.rt`: `0x0fffu32 -> 0x0ffeu32` -> `//base:matx_base_test` FAILED TO BUILD (caught by prover).
  2. `opt/src/lib.rt`: BF16 NaN `0x7fffu16 -> 0x7f80u16` -> `//opt:matx_opt_test` FAILED TO BUILD (caught by prover).
  3. `opt/src/lib.rt`: FP16 normal span `0x0eff_f000u32 -> 0x0f00_0000u32` -> `//opt:matx_opt_test` FAILED TO BUILD (caught by prover).
  Restored clean code -> PASS.

## 4. Native Backport (`fix/half-float-conversion-nan-rne`) & Multi-Target Verification
- **Files changed:** `include/matx/core/half.h`, `test/00_misc/HalfTests.cu`, `test/CMakeLists.txt` (zero Rattle leakage).
- **Exhaustive `2^32` parity (4,294,967,296 float32 inputs):**
  - GPU `sm_75` (RTX 2080 Ti) patched `matxFp16`/`matxBf16`/`float_to_*_bits` vs CUDA `__float2half_rn`/`__float2bfloat16_rn`: `fp16_diffs=0`, `bf16_diffs=0`.
  - Host x86-64 patched `matxFp16`/`matxBf16` vs CUDA host `__float2half_rn`/`__float2bfloat16_rn`: `fp16_diffs=0`, `bf16_diffs=0`.
  - Host x86-64 patched `matxFp16`/`matxBf16` vs proved `libmatx_rattle.so` (`f32_to_{fp16,bf16}_slice_opt`): `fp16_diffs=0`, `bf16_diffs=0`.
- **Unit test suites (`nvcc 13.5`, `-O3 -std=c++20 -arch=sm_75 -Werror all-warnings` + full MatX GCC `WARN_FLAGS` + `-Werror`):**
  - `test/00_misc/HalfTests.cu`: 2/2 PASSED (`HostConversionMatchesCudaIntrinsics`, `DeviceConversionMatchesCudaIntrinsics`) + all compile-time `static_assert`s.
  - `test/00_misc/HalfComplexTests.cu`: 4/4 PASSED (`matxFp16Complex` & `matxBf16Complex`, host & GPU).
- **Host compilers & sanitizers:**
  - `g++ 16.2.1` full MatX `WARN_FLAGS` + `-Werror`: 0 warnings, PASS.
  - `g++ 16.2.1` `-fsanitize=address,undefined`: PASS.
  - `clang++ 23.1.5` `-Wall -Wextra -Wconversion -Werror -fsanitize=undefined`: 0 warnings, PASS.
  - Stack usage (`g++ -O3 -fstack-usage`): `call_fp16`: 8 bytes static; `call_bf16`: 8 bytes static.
- **PTX codegen check:**
  - `nvcc -O3 -std=c++20 -arch=sm_75 -ptx`: emits `cvt.rn.f16.f32`.
  - `nvcc -O3 -std=c++20 -arch=sm_80 -ptx`: emits `cvt.rn.f16.f32` and `cvt.rn.bf16.f32`.
- **Native planted-bug checks (`HalfTests.cu`):**
  1. Remove BF16 NaN guard -> RED (`HalfTests.cu:64,65`).
  2. Corrupt FP16 normal bias `0x0fffu -> 0x0ffeu` -> RED (`HalfTests.cu:88,90`).
  3. Corrupt FP16 underflow threshold `0x33000000u -> 0x33800000u` -> RED (`HalfTests.cu:94,95`).
  4. Corrupt FP16 NaN return `0x7fffu -> sign|0x7c00u` -> RED (`HalfTests.cu:72`).
  Restored clean code -> GREEN.

## 5. Pinned Benchmarks (20 rounds median after 5 warmup, `nvcc 13.5` / `g++ 16.2.1`, `-O3 -std=c++20 -arch=sm_75`)
- **GPU (NVIDIA GeForce RTX 2080 Ti, `sm_75`, 64M conversions):**
  - `matxFp16(float)`: `0.171 ms` -> `0.056 ms` (**3.07x speedup**, hardware `cvt.rn.f16.f32`).
  - `matxBf16(float)`: `0.088 ms` (buggy, no NaN guard) -> `0.124 ms` (`0.71x` on `sm_75` due to NaN guard; `sm_80+` dispatches to hardware `cvt.rn.bf16.f32`).
- **Host CPU (AMD Ryzen 9 7900X3D, `taskset -c 0`, N=1,048,576 mixed floats):**
  - `matxFp16(float)`: `16.502 ms` -> `9.358 ms` (**1.76x speedup** vs upstream; **2.43x** faster than CUDA host `__float2half_rn` at `22.787 ms`; proved Rattle AVX2 `rattle_opt`: `0.424 ms`, 38.89x).
  - `matxBf16(float)`: `0.308 ms` (buggy, no NaN guard) -> `0.380 ms` (`0.81x` vs buggy upstream for NaN guard; **1.63x** faster than CUDA host `__float2bfloat16_rn` at `0.620 ms`; proved Rattle AVX2 `rattle_opt`: `0.334 ms`).

## 6. Cleanroom `dsp_core` Proof Candidates (Permissive BSD-3-Clause)
- General exact natural-number IEEE-754 Round-to-Nearest-Even division lemma `rne_div_exact : (p x : ℕ) → 0 < p → (x + (p - 1) + (x / (2 * p)) % 2) / (2 * p) ≡ x / (2 * p) + rne_inc (x / (2 * p)) (x % (2 * p)) p`.
- Disjoint power-of-two `bit_or_pow2_add : (k m : ℕ) → m < 2 ^ k → bit_or (2 ^ k) m ≡ 2 ^ k + m`.
- Exact bit-level binary32 -> FP16 / BF16 conversion specs and 8-lane AVX2 SIMD kernels.

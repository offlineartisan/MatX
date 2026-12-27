# Target Sheet — NVIDIA/MatX (`matx::detail::float_to_fp16_bits`, `float_to_bf16_bits`, `float_to_half_constexpr`)

## 1. Integration, License & Policy Rules
- **Upstream repository:** `NVIDIA/MatX` (`https://github.com/NVIDIA/MatX`)
- **Default / PR base branch:** `main`
- **Root license:** `BSD-3-Clause` (`LICENSE`, Copyright (c) 2021, NVIDIA Corporation)
- **Target file licenses:**
  - `include/matx/core/half.h`: `BSD-3-Clause` (lines 1-31)
  - `include/matx/core/defines.h`: `BSD-3-Clause` (lines 1-31)
  - `test/00_misc/HalfComplexTests.cu`: no custom header (inherits root `BSD-3-Clause`)
  - `test/CMakeLists.txt`: inherits root `BSD-3-Clause`
- **License & Copyleft Boundary:** Strictly permissive (`BSD-3-Clause`) at both repo root and every touched file. No copyleft files or flags involved. `rattle-opt` branch may be published to fork after `sanitize_rattle_opt.py`.
- **AI policy:** `AGENTS.md` exists at repo root and welcomes contributions with unit tests and matching behavior; no AI ban in `AGENTS.md`, `CONTRIBUTING.md`, or `README.md`.
- **DCO / CLA:** Not required by `CONTRIBUTING.md` (some NVIDIA commits include `Signed-off-by`, others do not; we will still pass `git commit -s` for cleanliness).
- **PR template:** None in `.github/` (`.github/` contains `copy-pr-bot.yaml`, `ISSUE_TEMPLATE/`, `workflows/`).
- **Formatter:** No `.clang-format` at repo root; `include/matx/core/half.h` uses 2-space indentation, Allman/K&R mixed style matching surrounding functions.
- **Compiler warning gates (`CMakeLists.txt:258-289`):**
  - Host C++ (`GNU`): `-Wall -Wextra -Wcast-align -Wunused -Wshadow -Wno-unknown-pragmas -Wnon-virtual-dtor -Wconversion -Wmisleading-indentation -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wnull-dereference -Werror`
  - CUDA (`nvcc`): `-Werror all-warnings`
  - C++ standard: C++20 (`cxx_std_20`, `cuda_std_20`)
- **Open overlapping PRs (checked 2026-12-27):** `#1300`, `#1269`, `#1247`, `#1211`, `#987` — none touch `include/matx/core/half.h` or `test/00_misc/Half*`.

## 2. Target Functions & Shipped Callers
- **Target file:** `include/matx/core/half.h:56-120`
- **Target symbols:**
  - `matx::detail::float_to_fp16_bits(float f)`
  - `matx::detail::float_to_bf16_bits(float f)`
  - `matx::detail::float_to_half_constexpr<T>(float f)`
- **Shipped callers:**
  - `matxHalf<T>::matxHalf(float f)` (`include/matx/core/half.h:151`)
  - `matxHalf<T>::matxHalf(double d)` (`include/matx/core/half.h:161`)
  - `matxHalf<T>::matxHalf(T2 x_)` for all integral `T2` (`include/matx/core/half.h:174`)
  - Reached on BOTH compile-time (`constexpr`) AND runtime (host CPU and CUDA device `__CUDA_ARCH__`) whenever constructing `matxFp16` or `matxBf16`.

## 3. Defects Reproduced on Unmodified `upstream/main`
Exhaustive scan over all `2^32` (4,294,967,296) IEEE-754 binary32 bit patterns against CUDA `__float2half_rn` / `__float2bfloat16_rn` (both host and RTX 2080 Ti `sm_75`):
1. **`float_to_bf16_bits` NaN corruption (131,072 inputs):**
   - `0x7fff8000..0x7fffffff` (32,768 positive NaNs) overflow rounding bias into `0x8000` (`-0.0`).
   - `0xffff8000..0xffffffff` (32,768 negative NaNs) wrap around 32-bit addition into `0x0000` (`+0.0`).
   - `0x7f800001..0x7f808000` (32,768 positive NaNs) truncate/round to `0x7f80` (`+Inf`).
   - `0xff800001..0xff808000` (32,768 negative NaNs) truncate/round to `0xff80` (`-Inf`).
2. **`float_to_fp16_bits` NaN corruption (16,382 inputs):**
   - Checks `mantissa != 0` *after* right-shifting mantissa by 13 (`(bits >> 13) & 0x3ff`), so all 16,382 float32 NaNs with payload only in bits `0..12` (e.g. `0x7f800001`, `0xff800001`) produce `0x7c00` (`+Inf`) or `0xfc00` (`-Inf`).
3. **`float_to_fp16_bits` truncation instead of IEEE-754 round-to-nearest-even (352,289,792 non-NaN inputs):**
   - Truncates normal and subnormal mantissas instead of RNE, disagreeing with `__float2half_rn`, `matxHalf::operator=(float)`, and `float_to_bf16_bits`.
   - Fails to overflow halfway value `65520.0f` (`0x477ff000`) to `+Inf` (`0x7c00`).
   - Flushes `(2^-25, 2^-24)` (e.g. `0x33000001`) to `0x0000` instead of rounding to `0x0001` (`denorm_min`).
4. **Device runtime path misses hardware `cvt.rn.f16.f32` / `cvt.rn.bf16.f32`:**
   - `float_to_half_constexpr` executes software bit manipulation on `__CUDA_ARCH__` at runtime instead of guarding with `cuda::std::is_constant_evaluated()`.

## 4. Numerical Contract (`Regime A`)
Exact bit-level integer specification over `u32 -> u16` (0 LSB drift):
- **Non-NaN (`(bits & 0x7fffffff) <= 0x7f800000`):** Exact IEEE-754 round-to-nearest-even (`fp16` and `bf16`), sign-preserving (`bit15(out) == bit31(in)`), exact overflow to `±Inf`, exact underflow/subnormal rounding to `±0` or subnormal/normal carry.
- **NaN (`(bits & 0x7fffffff) > 0x7f800000`):** Canonical quiet NaN `0x7fff` (matching CUDA `__float2half_rn` / `__float2bfloat16_rn` and PTX `cvt.rn.{f16,bf16}.f32` across all `2^32` float32 inputs).

## 5. Verification Coverage
- **Host x86-64 Linux (AMD Ryzen 9 7900X3D):**
  - `g++ 16.2.1` (`-std=c++20 -O3` + full MatX `WARN_FLAGS` + `-Werror`)
  - `clang++ 23.1.5` (`-std=c++20 -O3 -Wall -Wextra -Werror`)
  - ASan + UBSan (`-fsanitize=address,undefined`)
  - `constexpr` `static_assert` compile-time checks
  - Exhaustive `2^32` parity against CUDA host `__float2half_rn` / `__float2bfloat16_rn` and independent mathematical reference
  - `-fstack-usage` frame audit
  - Direct C++ FFI parity against proved `libmatx_rattle.so` (`base` and `opt`)
- **GPU (NVIDIA GeForce RTX 2080 Ti, `sm_75`, CUDA 13.5 `nvcc`):**
  - Exhaustive `2^32` device kernel parity against `cvt.rn.f16.f32` / `__float2bfloat16_rn`
  - Existing `test/00_misc/HalfComplexTests.cu` + new `test/00_misc/HalfTests.cu` compiled with `nvcc -std=c++20 -arch=sm_75 -Werror all-warnings` and executed against GTest
  - GPU throughput benchmark (`cudaEventElapsedTime`, 20+ rounds after warmup)
- **Not tested:** Non-x86 host architectures (ARM64/MSVC) and `sm_80+` hardware (`cvt.rn.bf16.f32` is guarded by `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)` and PTX-verified with `nvcc -arch=sm_80 -ptx`).

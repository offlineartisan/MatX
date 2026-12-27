// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "matx/core/half.h"
#include "matx_rattle.h"

static double median(std::vector<double> &v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main() {
  // 1. Exhaustive 2^32 parity check of proved Rattle AVX2 opt slices vs CUDA host intrinsics
  constexpr uint32_t CHUNK = 1u << 20; // 1M elements per chunk, 4096 chunks = 2^32
  std::vector<uint32_t> src(CHUNK);
  std::vector<uint16_t> dst_fp16_opt(CHUNK);
  std::vector<uint16_t> dst_bf16_opt(CHUNK);

  uint64_t err_fp16_rattle = 0, err_bf16_rattle = 0;
  uint64_t err_fp16_matx = 0, err_bf16_matx = 0;

  for (uint32_t c = 0; c < 4096u; ++c) {
    const uint32_t base = c * CHUNK;
    for (uint32_t i = 0; i < CHUNK; ++i) {
      src[i] = base + i;
    }
    matx_rattle_f32_to_fp16_slice_opt(src.data(), CHUNK, dst_fp16_opt.data(), CHUNK);
    matx_rattle_f32_to_bf16_slice_opt(src.data(), CHUNK, dst_bf16_opt.data(), CHUNK);
    for (uint32_t i = 0; i < CHUNK; ++i) {
      const float f = cuda::std::bit_cast<float>(src[i]);
      const uint16_t ref_fp16 = cuda::std::bit_cast<uint16_t>(__float2half_rn(f));
      const uint16_t ref_bf16 = cuda::std::bit_cast<uint16_t>(__float2bfloat16_rn(f));
      if (dst_fp16_opt[i] != ref_fp16) err_fp16_rattle++;
      if (dst_bf16_opt[i] != ref_bf16) err_bf16_rattle++;
      if (matx::detail::float_to_fp16_bits(f) != ref_fp16) err_fp16_matx++;
      if (matx::detail::float_to_bf16_bits(f) != ref_bf16) err_bf16_matx++;
    }
  }
  printf("EXHAUSTIVE 2^32 PARITY:\n");
  printf("  rattle_opt_fp16 vs cuda __float2half_rn    : diffs = %llu\n", (unsigned long long)err_fp16_rattle);
  printf("  rattle_opt_bf16 vs cuda __float2bfloat16_rn: diffs = %llu\n", (unsigned long long)err_bf16_rattle);
  printf("  matx_hdr_fp16   vs cuda __float2half_rn    : diffs = %llu\n", (unsigned long long)err_fp16_matx);
  printf("  matx_hdr_bf16   vs cuda __float2bfloat16_rn: diffs = %llu\n", (unsigned long long)err_bf16_matx);

  // Also verify rattle_base == rattle_opt on odd tail lengths (0..31) + all special edge cases
  const uint32_t edges[] = {
      0x7fffffffu, 0xffffffffu, 0x7f800001u, 0xff800001u, 0x7fc00000u, 0xffc00000u,
      0x7f800000u, 0xff800000u, 0x00000000u, 0x80000000u, 0x477ff000u, 0x477fefffu,
      0x38800000u, 0x387fffffu, 0x387fe000u, 0x387fdfffu, 0x33000000u, 0x33000001u,
      0x3f800000u, 0x3f801000u, 0x3f801800u, 0x3f803000u, 0x7f7fffffu, 0xff7fffffu,
      0x7fff8000u, 0xffff8000u, 0x7f808000u, 0xff808000u, 0x00800000u, 0x00000001u,
      0xbf801800u,
  };
  constexpr size_t NE = sizeof(edges) / sizeof(edges[0]);
  std::vector<uint16_t> b_fp(NE), o_fp(NE), b_bf(NE), o_bf(NE);
  for (size_t len = 0; len <= NE; ++len) {
    matx_rattle_f32_to_fp16_slice_base(edges, len, b_fp.data(), len);
    matx_rattle_f32_to_fp16_slice_opt(edges, len, o_fp.data(), len);
    matx_rattle_f32_to_bf16_slice_base(edges, len, b_bf.data(), len);
    matx_rattle_f32_to_bf16_slice_opt(edges, len, o_bf.data(), len);
    for (size_t i = 0; i < len; ++i) {
      if (b_fp[i] != o_fp[i] || b_fp[i] != matx_rattle_float_bits_to_fp16_opt(edges[i])) {
        printf("FAIL fp16 tail mismatch at len=%zu i=%zu\n", len, i);
        return 1;
      }
      if (b_bf[i] != o_bf[i] || b_bf[i] != matx_rattle_float_bits_to_bf16_opt(edges[i])) {
        printf("FAIL bf16 tail mismatch at len=%zu i=%zu\n", len, i);
        return 1;
      }
    }
  }
  printf("TAIL/EDGE PARITY (len=0..%zu): PASS\n", NE);

  // 2. Pinned CPU-0 interleaved benchmark (1M mixed floats: 99% normal + 1% subnormal/edge)
  constexpr size_t N = 1u << 20;
  std::vector<float> fin(N);
  std::vector<uint32_t> uin(N);
  std::vector<uint16_t> out(N);
  for (size_t i = 0; i < N; ++i) {
    float f = (i % 97 == 0) ? (1e-6f * static_cast<float>(i % 10))
                            : (static_cast<float>(static_cast<int>(i) - static_cast<int>(N / 2)) * 0.0137f);
    fin[i] = f;
    uin[i] = cuda::std::bit_cast<uint32_t>(f);
  }

  std::vector<double> t_fp16_matx, t_fp16_rbase, t_fp16_ropt, t_fp16_cuda;
  std::vector<double> t_bf16_matx, t_bf16_rbase, t_bf16_ropt, t_bf16_cuda;
  volatile uint16_t sink = 0;

  for (int r = 0; r < 25; ++r) {
    auto run_ms = [&](auto &&fn) {
      auto t0 = std::chrono::steady_clock::now();
      fn();
      sink = out[static_cast<size_t>(r) % N];
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    double m1 = run_ms([&] { for (size_t i = 0; i < N; ++i) out[i] = matx::detail::float_to_fp16_bits(fin[i]); });
    double m2 = run_ms([&] { matx_rattle_f32_to_fp16_slice_base(uin.data(), N, out.data(), N); });
    double m3 = run_ms([&] { matx_rattle_f32_to_fp16_slice_opt(uin.data(), N, out.data(), N); });
    double m4 = run_ms([&] { for (size_t i = 0; i < N; ++i) out[i] = cuda::std::bit_cast<uint16_t>(__float2half_rn(fin[i])); });
    double b1 = run_ms([&] { for (size_t i = 0; i < N; ++i) out[i] = matx::detail::float_to_bf16_bits(fin[i]); });
    double b2 = run_ms([&] { matx_rattle_f32_to_bf16_slice_base(uin.data(), N, out.data(), N); });
    double b3 = run_ms([&] { matx_rattle_f32_to_bf16_slice_opt(uin.data(), N, out.data(), N); });
    double b4 = run_ms([&] { for (size_t i = 0; i < N; ++i) out[i] = cuda::std::bit_cast<uint16_t>(__float2bfloat16_rn(fin[i])); });
    if (r >= 5) {
      t_fp16_matx.push_back(m1); t_fp16_rbase.push_back(m2); t_fp16_ropt.push_back(m3); t_fp16_cuda.push_back(m4);
      t_bf16_matx.push_back(b1); t_bf16_rbase.push_back(b2); t_bf16_ropt.push_back(b3); t_bf16_cuda.push_back(b4);
    }
  }
  (void)sink;
  printf("\nPINNED CPU-0 BENCHMARK (N=1048576, 20 rounds median after 5 warmup):\n");
  printf("  FP16 matx_hdr   : %.3f ms\n", median(t_fp16_matx));
  printf("  FP16 rattle_base: %.3f ms\n", median(t_fp16_rbase));
  printf("  FP16 rattle_opt : %.3f ms\n", median(t_fp16_ropt));
  printf("  FP16 cuda_host  : %.3f ms\n", median(t_fp16_cuda));
  printf("  BF16 matx_hdr   : %.3f ms\n", median(t_bf16_matx));
  printf("  BF16 rattle_base: %.3f ms\n", median(t_bf16_rbase));
  printf("  BF16 rattle_opt : %.3f ms\n", median(t_bf16_ropt));
  printf("  BF16 cuda_host  : %.3f ms\n", median(t_bf16_cuda));

  return (err_fp16_rattle == 0 && err_bf16_rattle == 0) ? 0 : 1;
}

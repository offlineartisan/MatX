// SPDX-License-Identifier: BSD-3-Clause
#ifndef MATX_RATTLE_H
#define MATX_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Scalar IEEE-754 binary32 bit pattern -> BF16 bit pattern (RNE + canonical NaN 0x7fff).
uint16_t matx_rattle_float_bits_to_bf16_base(uint32_t bits);
uint16_t matx_rattle_float_bits_to_bf16_opt(uint32_t bits);

// Scalar IEEE-754 binary32 bit pattern -> FP16 bit pattern (RNE + canonical NaN 0x7fff).
uint16_t matx_rattle_float_bits_to_fp16_base(uint32_t bits);
uint16_t matx_rattle_float_bits_to_fp16_opt(uint32_t bits);

// Slice conversions: requires src_ptr != NULL (if src_len > 0), dst_ptr != NULL (if dst_len > 0),
// non-aliasing src and dst, and src_len <= dst_len.
void matx_rattle_f32_to_bf16_slice_base(const uint32_t *src_ptr, size_t src_len,
                                        uint16_t *dst_ptr, size_t dst_len);
void matx_rattle_f32_to_bf16_slice_opt(const uint32_t *src_ptr, size_t src_len,
                                       uint16_t *dst_ptr, size_t dst_len);

void matx_rattle_f32_to_fp16_slice_base(const uint32_t *src_ptr, size_t src_len,
                                        uint16_t *dst_ptr, size_t dst_len);
void matx_rattle_f32_to_fp16_slice_opt(const uint32_t *src_ptr, size_t src_len,
                                       uint16_t *dst_ptr, size_t dst_len);

#ifdef __cplusplus
}
#endif

#endif // MATX_RATTLE_H

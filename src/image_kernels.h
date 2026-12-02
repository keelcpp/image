#pragma once

#include "keel/core.h"

namespace stem::image::detail {

using keel::as;
using keel::f32;
using keel::f64;
using keel::i16;
using keel::i32;
using keel::u8;
using keel::u16;
using keel::u32;
using keel::u64;
using keel::usize;

inline constexpr f64 kLumaR = 0.298936021293775;
inline constexpr f64 kLumaG = 0.587043074451121;
inline constexpr f64 kLumaB = 0.114020904255103;

void rgb_to_gray_u8(const u8* r, const u8* g, const u8* b, u8* out, usize n) noexcept;
void rgb_to_gray_u16(const u16* r, const u16* g, const u16* b, u16* out, usize n) noexcept;
void rgb_to_gray_i16(const i16* r, const i16* g, const i16* b, i16* out, usize n) noexcept;
void rgb_to_gray_f32(const f32* r, const f32* g, const f32* b, f32* out, usize n) noexcept;
void rgb_to_gray_f64(const f64* r, const f64* g, const f64* b, f64* out, usize n) noexcept;

void invert_nonzero_to_u8(const u8* ext, u8* out, usize n) noexcept;
void u8_to_f64(const u8* src, f64* dst, usize n) noexcept;

void imfilter_interior_f64(const f64* src, f64* dst, usize height,
                           i32 ic0, i32 ic1, i32 ir0, i32 ir1,
                           i32 kh, i32 kw, i32 half_r, i32 half_c,
                           const f64* kdata, bool flip_kernel) noexcept;

[[nodiscard]] f64 canny_grad_mag_f64(const f64* gx, const f64* gy, f64* mag, usize n) noexcept;

void min_inplace_u8(u8* dst, const u8* src, usize n) noexcept;
void max_inplace_u8(u8* dst, const u8* src, usize n) noexcept;
void and_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept;
void or_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept;

void bwperim_interior(const u8* bw, u8* out, usize height, usize width, i32 conn) noexcept;

} // namespace stem::image::detail

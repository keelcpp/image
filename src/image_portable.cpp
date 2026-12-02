#include "image_kernels.h"

#include "keel/algo.h"
#include "keel/math.h"

namespace stem::image::detail {

void rgb_to_gray_u8(const u8* r, const u8* g, const u8* b, u8* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        const u32 acc = u32{5015318u} * as<u32>(r[i]) + u32{9848950u} * as<u32>(g[i]) +
                        u32{1912953u} * as<u32>(b[i]) + u32{8388608u};
        out[i] = as<u8>(acc >> 24);
    }
}

void rgb_to_gray_u16(const u16* r, const u16* g, const u16* b, u16* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        const f64 y = kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]);
        out[i] = as<u16>(keel::clamp(keel::round(y), 0.0, 65535.0));
    }
}

void rgb_to_gray_i16(const i16* r, const i16* g, const i16* b, i16* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        const f64 y = kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]);
        out[i] = as<i16>(keel::clamp(keel::round(y), -32768.0, 32767.0));
    }
}

void rgb_to_gray_f32(const f32* r, const f32* g, const f32* b, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = as<f32>(kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]));
    }
}

void rgb_to_gray_f64(const f64* r, const f64* g, const f64* b, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = kLumaR * r[i] + kLumaG * g[i] + kLumaB * b[i];
    }
}

void invert_nonzero_to_u8(const u8* ext, u8* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = (ext[i] != u8{0}) ? u8{0} : u8{1};
    }
}

void u8_to_f64(const u8* src, f64* dst, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        dst[i] = as<f64>(src[i]);
    }
}

void imfilter_interior_f64(const f64* src, f64* dst, usize height,
                           i32 ic0, i32 ic1, i32 ir0, i32 ir1,
                           i32 kh, i32 kw, i32 half_r, i32 half_c,
                           const f64* kdata, bool flip_kernel) noexcept {
    auto get_k = [&](i32 ki, i32 kj) noexcept -> f64 {
        const i32 kki = flip_kernel ? (kh - 1 - ki) : ki;
        const i32 kkj = flip_kernel ? (kw - 1 - kj) : kj;
        return kdata[as<usize>(kkj) * as<usize>(kh) + as<usize>(kki)];
    };

    f64 kbuf[256];
    const bool use_kbuf = (kh * kw <= 256);
    if (use_kbuf) {
        for (i32 kj = 0; kj < kw; ++kj) {
            for (i32 ki = 0; ki < kh; ++ki) {
                kbuf[kj * kh + ki] = get_k(ki, kj);
            }
        }
    }
    auto kwgt = [&](i32 ki, i32 kj) noexcept -> f64 {
        return use_kbuf ? kbuf[kj * kh + ki] : get_k(ki, kj);
    };

    if (kh == 1) {
        for (i32 oc = ic0; oc < ic1; ++oc) {
            f64* dcol = dst + as<usize>(oc) * height;
            for (i32 r = ir0; r < ir1; ++r) {
                f64 s = 0.0;
                for (i32 kj = 0; kj < kw; ++kj) {
                    s += kwgt(0, kj) * src[as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r)];
                }
                dcol[r] = s;
            }
        }
        return;
    }

    if (kw == 1) {
        for (i32 oc = ic0; oc < ic1; ++oc) {
            f64* dcol = dst + as<usize>(oc) * height;
            const f64* col_base = src + as<usize>(oc - half_c) * height;
            for (i32 r = ir0; r < ir1; ++r) {
                f64 s = 0.0;
                const f64* cptr = col_base + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    s += kwgt(ki, 0) * cptr[ki];
                }
                dcol[r] = s;
            }
        }
        return;
    }

    for (i32 oc = ic0; oc < ic1; ++oc) {
        f64* dcol = dst + as<usize>(oc) * height;
        for (i32 r = ir0; r < ir1; ++r) {
            f64 s = 0.0;
            for (i32 kj = 0; kj < kw; ++kj) {
                const f64* cptr = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    s += kwgt(ki, kj) * cptr[ki];
                }
            }
            dcol[r] = s;
        }
    }
}

f64 canny_grad_mag_f64(const f64* gx, const f64* gy, f64* mag, usize n) noexcept {
    f64 max_mag = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 m = keel::sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
        mag[i] = m;
        if (m > max_mag) {
            max_mag = m;
        }
    }
    return max_mag;
}

void min_inplace_u8(u8* dst, const u8* src, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        dst[i] = keel::min(dst[i], src[i]);
    }
}

void max_inplace_u8(u8* dst, const u8* src, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        dst[i] = keel::max(dst[i], src[i]);
    }
}

void and_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept {
    for (usize i = 0; i < n_words; ++i) {
        dst[i] &= src[i];
    }
}

void or_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept {
    for (usize i = 0; i < n_words; ++i) {
        dst[i] |= src[i];
    }
}

void bwperim_interior(const u8* bw, u8* out, usize height, usize width, i32 conn) noexcept {
    for (usize c = 1; c + 1 < width; ++c) {
        const u8* col_m = bw + (c - 1) * height;
        const u8* col_0 = bw + c * height;
        const u8* col_p = bw + (c + 1) * height;
        u8* dst = out + c * height;
        for (usize r = 1; r + 1 < height; ++r) {
            if (col_0[r] == u8{0}) {
                dst[r] = u8{0};
                continue;
            }
            bool inner = (col_0[r - 1] != u8{0}) && (col_0[r + 1] != u8{0}) &&
                         (col_m[r] != u8{0}) && (col_p[r] != u8{0});
            if (conn == 8 && inner) {
                inner = (col_m[r - 1] != u8{0}) && (col_m[r + 1] != u8{0}) &&
                        (col_p[r - 1] != u8{0}) && (col_p[r + 1] != u8{0});
            }
            dst[r] = inner ? u8{0} : u8{1};
        }
    }
}

} // namespace stem::image::detail

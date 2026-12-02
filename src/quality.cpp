#include "stem/image.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

Result<f64> mse(ArrayRef<f64> a, ArrayRef<f64> b) noexcept {
    if (a.empty() || a.size() != b.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (keel::is_nan(a[i]) || keel::is_nan(b[i])) {
            return ErrorCode::InvalidArgument;
        }
        const f64 d = a[i] - b[i];
        sum += d * d;
    }
    return sum / as<f64>(n);
}

Result<f64> mse(ArrayRef<c64> a, ArrayRef<c64> b) noexcept {
    if (a.empty() || a.size() != b.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (keel::is_nan(a[i].real()) || keel::is_nan(a[i].imag()) ||
            keel::is_nan(b[i].real()) || keel::is_nan(b[i].imag())) {
            return ErrorCode::InvalidArgument;
        }
        const c64 d = a[i] - b[i];
        sum += d.real() * d.real() + d.imag() * d.imag();
    }
    return sum / as<f64>(n);
}

Result<f64> psnr(ArrayRef<f64> a, ArrayRef<f64> b, f64 peak) noexcept {
    if (!(peak > 0.0) || !keel::is_finite(peak)) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(const f64 m, mse(a, b));
    if (m == 0.0) return Limits<f64>::infinity();
    return 10.0 * keel::log10((peak * peak) / m);
}

f64 mean2(ArrayRef<f64> img) noexcept {
    const usize n = img.size();
    if (n == 0) return Limits<f64>::quiet_nan();
    f64 s = 0.0;
    for (usize i = 0; i < n; ++i) {
        s += img[i];
    }
    return s / as<f64>(n);
}

f64 std2(ArrayRef<f64> img) noexcept {
    const usize n = img.size();
    if (n == 0) return Limits<f64>::quiet_nan();
    if (n == 1) return 0.0;
    const f64 mu = mean2(img);
    f64 v = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = img[i] - mu;
        v += d * d;
    }
    return keel::sqrt(v / as<f64>(n - 1));
}

Error gaussian_kernel_2d(f64 sigma, MutMatRef<f64> out) noexcept {
    if (out.empty() || !(sigma > 0.0) || !keel::is_finite(sigma)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = out.rows();
    const usize width = out.cols();
    const usize total = out.size();
    f64* out_col_major = out.data();

    const f64 cy = 0.5 * as<f64>(height - 1);
    const f64 cx = 0.5 * as<f64>(width - 1);
    const f64 inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    f64 sum = 0.0;
    for (usize c = 0; c < width; ++c) {
        const f64 dx = as<f64>(c) - cx;
        for (usize r = 0; r < height; ++r) {
            const f64 dy = as<f64>(r) - cy;
            const f64 v = keel::exp(-(dx * dx + dy * dy) * inv_2s2);
            out_col_major[c * height + r] = v;
            sum += v;
        }
    }
    if (sum > 0.0) {
        const f64 inv_sum = 1.0 / sum;
        for (usize i = 0; i < total; ++i) {
            out_col_major[i] *= inv_sum;
        }
    }
    return Error::ok();
}

Error correlate_2d_replicate(MatRef<f64> img, MatRef<f64> kernel, MutMatRef<f64> out) noexcept {
    if (img.empty() || kernel.empty() || out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize kh = kernel.rows();
    const usize kw = kernel.cols();
    const f64* img_col_major = img.data();
    const f64* kernel_col_major = kernel.data();
    f64* out_col_major = out.data();

    const i64 h_i = as<i64>(height);
    const i64 w_i = as<i64>(width);
    const i64 cy = as<i64>(kh / 2);
    const i64 cx = as<i64>(kw / 2);

    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            f64 acc = 0.0;
            for (usize kc = 0; kc < kw; ++kc) {
                i64 sc = as<i64>(c) + as<i64>(kc) - cx;
                if (sc < 0) sc = 0;
                else if (sc >= w_i) sc = w_i - 1;
                const usize sc_u = as<usize>(sc);
                const usize k_col_off = kc * kh;
                const usize s_col_off = sc_u * height;
                for (usize kr = 0; kr < kh; ++kr) {
                    i64 sr = as<i64>(r) + as<i64>(kr) - cy;
                    if (sr < 0) sr = 0;
                    else if (sr >= h_i) sr = h_i - 1;
                    acc += img_col_major[s_col_off + as<usize>(sr)] *
                           kernel_col_major[k_col_off + kr];
                }
            }
            out_col_major[c * height + r] = acc;
        }
    }
    return Error::ok();
}

Result<f64> ssim(MatRef<f64> a, MatRef<f64> b, f64 dynamic_range, Allocator* alloc) {
    if (!(dynamic_range > 0.0) || !keel::is_finite(dynamic_range) || a.empty() ||
        b.rows() != a.rows() || b.cols() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = a.rows();
    const usize width = a.cols();
    const usize total = a.size();

    f64 kernel_buf[11 * 11]{};
    KEEL_TRY(gaussian_kernel_2d(1.5, MutMatRef<f64>(MutArrayRef<f64>(kernel_buf, 121u), 11u, 11u)));
    const MatRef<f64> kernel_view(ArrayRef<f64>(kernel_buf, 121u), 11u, 11u);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> mu_a(total, scratch.allocator());
    Array<f64> mu_b(total, scratch.allocator());
    Array<f64> aa(total, scratch.allocator());
    Array<f64> bb(total, scratch.allocator());
    Array<f64> ab(total, scratch.allocator());
    Array<f64> sa2(total, scratch.allocator());
    Array<f64> sb2(total, scratch.allocator());
    Array<f64> sab(total, scratch.allocator());

    KEEL_TRY(correlate_2d_replicate(a, kernel_view, MutMatRef<f64>(mu_a.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(b, kernel_view, MutMatRef<f64>(mu_b.as_mut_ref(), height, width)));

    const f64* a_ptr = a.data();
    const f64* b_ptr = b.data();
    for (usize i = 0; i < total; ++i) {
        const f64 av = a_ptr[i];
        const f64 bv = b_ptr[i];
        aa[i] = av * av;
        bb[i] = bv * bv;
        ab[i] = av * bv;
    }

    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(aa.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sa2.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(bb.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sb2.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(ab.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sab.as_mut_ref(), height, width)));

    constexpr f64 k1 = 0.01;
    constexpr f64 k2 = 0.03;
    const f64 c1 = (k1 * dynamic_range) * (k1 * dynamic_range);
    const f64 c2 = (k2 * dynamic_range) * (k2 * dynamic_range);

    f64 sum = 0.0;
    usize cnt = 0;
    for (usize i = 0; i < total; ++i) {
        const f64 ma = mu_a[i];
        const f64 mb = mu_b[i];
        const f64 va = keel::max(0.0, sa2[i] - ma * ma);
        const f64 vb = keel::max(0.0, sb2[i] - mb * mb);
        const f64 cov = sab[i] - ma * mb;

        const f64 num = (2.0 * ma * mb + c1) * (2.0 * cov + c2);
        const f64 den = (ma * ma + mb * mb + c1) * (va + vb + c2);
        if (den > 0.0) {
            sum += num / den;
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / as<f64>(cnt)) : 1.0;
}

} // namespace stem::image

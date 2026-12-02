#include "stem/image.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

namespace {

inline usize lin3(usize r, usize c, usize p, usize h, usize w) noexcept {
    return r + c * h + p * h * w;
}

inline bool mul3_overflows(usize a, usize b, usize c) noexcept {
    if (a == 0u || b == 0u || c == 0u) return false;
    if (a > Limits<usize>::kMax / b) return true;
    return (a * b) > Limits<usize>::kMax / c;
}

} // namespace

Error fspecial3_average(MutVolRef<f64> out) noexcept {
    if (out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize n = out.size();
    f64* out_col_major = out.data();
    const f64 v = 1.0 / as<f64>(n);
    for (usize i = 0; i < n; ++i) out_col_major[i] = v;
    return Error::ok();
}

Error fspecial3_gaussian(f64 sr, f64 sc, f64 sp, MutVolRef<f64> out) noexcept {
    if (out.empty() || !keel::is_finite(sr) || !keel::is_finite(sc) || !keel::is_finite(sp) ||
        !(sr > 0.0) || !(sc > 0.0) || !(sp > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = out.extent(0);
    const usize w = out.extent(1);
    const usize p = out.extent(2);
    const usize n = out.size();
    f64* out_col_major = out.data();
    const f64 cy = 0.5 * (as<f64>(h) - 1.0);
    const f64 cx = 0.5 * (as<f64>(w) - 1.0);
    const f64 cz = 0.5 * (as<f64>(p) - 1.0);
    f64 sum = 0.0;
    for (usize z = 0; z < p; ++z) {
        const f64 dp = (as<f64>(z) - cz) / sp;
        for (usize c = 0; c < w; ++c) {
            const f64 dc = (as<f64>(c) - cx) / sc;
            for (usize r = 0; r < h; ++r) {
                const f64 dr = (as<f64>(r) - cy) / sr;
                const f64 v = keel::exp(-0.5 * (dr * dr + dc * dc + dp * dp));
                out_col_major[lin3(r, c, z, h, w)] = v;
                sum += v;
            }
        }
    }
    if (sum > 0.0) {
        const f64 inv = 1.0 / sum;
        for (usize i = 0; i < n; ++i) out_col_major[i] *= inv;
    }
    return Error::ok();
}

Result<Kernel3D> fspecial3_ellipsoid(f64 ar, f64 ac, f64 ap, Allocator* alloc) {
    if (!keel::is_finite(ar) || !keel::is_finite(ac) || !keel::is_finite(ap) || !(ar > 0.0) ||
        !(ac > 0.0) || !(ap > 0.0) || ar > 1e6 || ac > 1e6 || ap > 1e6) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = as<usize>(2.0 * keel::ceil(ar) + 1.0);
    const usize w = as<usize>(2.0 * keel::ceil(ac) + 1.0);
    const usize p = as<usize>(2.0 * keel::ceil(ap) + 1.0);
    if (mul3_overflows(h, w, p)) return ErrorCode::InvalidArgument;

    Kernel3D out;
    out.height = h;
    out.width = w;
    out.depth = p;
    const usize n = h * w * p;
    out.data = Array<f64>(n, 0.0, alloc);

    const f64 cy = 0.5 * (as<f64>(h) - 1.0);
    const f64 cx = 0.5 * (as<f64>(w) - 1.0);
    const f64 cz = 0.5 * (as<f64>(p) - 1.0);
    f64 sum = 0.0;
    for (usize z = 0; z < p; ++z) {
        const f64 dp = (as<f64>(z) - cz) / ap;
        for (usize c = 0; c < w; ++c) {
            const f64 dc = (as<f64>(c) - cx) / ac;
            for (usize r = 0; r < h; ++r) {
                const f64 dr = (as<f64>(r) - cy) / ar;
                const f64 v = (dr * dr + dc * dc + dp * dp <= 1.0) ? 1.0 : 0.0;
                out.data[lin3(r, c, z, h, w)] = v;
                sum += v;
            }
        }
    }
    if (sum > 0.0) {
        const f64 inv = 1.0 / sum;
        for (usize i = 0; i < n; ++i) out.data[i] *= inv;
    }
    return out;
}

Error fspecial3_laplacian(f64 gamma1, f64 gamma2, MutVolRef<f64> out_3x3x3) noexcept {
    if (!keel::is_finite(gamma1) || !keel::is_finite(gamma2) || !(gamma1 >= 0.0) ||
        !(gamma2 >= 0.0) || gamma1 + gamma2 > 1.0 || out_3x3x3.extent(0) != 3u ||
        out_3x3x3.extent(1) != 3u || out_3x3x3.extent(2) != 3u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 face = 1.0 - gamma1 - gamma2;
    const f64 edge = gamma1 * 0.25;
    const f64 corner = gamma2 * 0.25;
    const f64 center = -6.0 + 3.0 * gamma1 + 4.0 * gamma2;
    f64* dst = out_3x3x3.data();

    for (usize z = 0; z < 3u; ++z) {
        const i32 dp = as<i32>(z) - 1;
        for (usize c = 0; c < 3u; ++c) {
            const i32 dc = as<i32>(c) - 1;
            for (usize r = 0; r < 3u; ++r) {
                const i32 dr = as<i32>(r) - 1;
                const i32 d2 = dr * dr + dc * dc + dp * dp;
                f64 val = corner;
                if (d2 == 0) val = center;
                else if (d2 == 1) val = face;
                else if (d2 == 2) val = edge;
                dst[lin3(r, c, z, 3u, 3u)] = val;
            }
        }
    }
    return Error::ok();
}

Error fspecial3_log(f64 sr, f64 sc, f64 sp, MutVolRef<f64> out, Allocator* alloc) {
    if (out.empty() || !keel::is_finite(sr) || !keel::is_finite(sc) || !keel::is_finite(sp) ||
        !(sr > 0.0) || !(sc > 0.0) || !(sp > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = out.extent(0);
    const usize w = out.extent(1);
    const usize p = out.extent(2);
    const usize n = out.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> g(n, 0.0, scratch.allocator());
    KEEL_TRY(fspecial3_gaussian(sr, sc, sp, MutVolRef<f64>(g.as_mut_ref(), h, w, p)));

    f64* out_col_major = out.data();
    const f64 cy = 0.5 * (as<f64>(h) - 1.0);
    const f64 cx = 0.5 * (as<f64>(w) - 1.0);
    const f64 cz = 0.5 * (as<f64>(p) - 1.0);
    const f64 sr2 = sr * sr;
    const f64 sc2 = sc * sc;
    const f64 sp2 = sp * sp;

    f64 mean = 0.0;
    for (usize z = 0; z < p; ++z) {
        const f64 dp = as<f64>(z) - cz;
        for (usize c = 0; c < w; ++c) {
            const f64 dc = as<f64>(c) - cx;
            for (usize r = 0; r < h; ++r) {
                const f64 dr = as<f64>(r) - cy;
                const usize idx = lin3(r, c, z, h, w);
                const f64 lap = (dr * dr - sr2) / (sr2 * sr2) + (dc * dc - sc2) / (sc2 * sc2) +
                                (dp * dp - sp2) / (sp2 * sp2);
                const f64 val = g[idx] * lap;
                out_col_major[idx] = val;
                mean += val;
            }
        }
    }
    mean /= as<f64>(n);
    for (usize i = 0; i < n; ++i) out_col_major[i] -= mean;
    return Error::ok();
}

Error fspecial3_gradient(bool sobel, Axis3D axis, MutVolRef<f64> out_3x3x3) noexcept {
    if (out_3x3x3.extent(0) != 3u || out_3x3x3.extent(1) != 3u || out_3x3x3.extent(2) != 3u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 w1 = sobel ? 2.0 : 1.0;
    auto sm = [&](i32 x) noexcept -> f64 { return (x == 0) ? w1 : 1.0; };
    f64* dst = out_3x3x3.data();

    for (usize z = 0; z < 3u; ++z) {
        const i32 dp = as<i32>(z) - 1;
        for (usize c = 0; c < 3u; ++c) {
            const i32 dc = as<i32>(c) - 1;
            for (usize r = 0; r < 3u; ++r) {
                const i32 dr = as<i32>(r) - 1;
                f64 val = 0.0;
                switch (axis) {
                    case Axis3D::X: val = as<f64>(-dc) * sm(dr) * sm(dp); break;
                    case Axis3D::Y: val = as<f64>(-dr) * sm(dc) * sm(dp); break;
                    case Axis3D::Z: val = as<f64>(-dp) * sm(dr) * sm(dc); break;
                }
                dst[lin3(r, c, z, 3u, 3u)] = val;
            }
        }
    }
    return Error::ok();
}

} // namespace stem::image

# Changelog

All notable changes to `keelcpp/image` are documented in this file.

## [1.3.0] - 2026-12-01

### Added
- **Direct column-run connected-component APIs (`keel/image.h`, `src/region.cpp`)**:
  - Added `BwColumnRun`, `BwColumnRunsResult`, and `bw_column_runs_2d` to extract canonical 1-based connected-component vertical column runs in lexicographic `(c, r0)` order without materializing an `H*W` `i32` label matrix.
  - Added `RegionPropsBwRunsResult` and `region_props_bw_runs_2d` to compute `RegionProps2D` (`Basic`, `Ellipse`, `Perimeter`) and return the canonical column runs in a single CCL pass.

## [1.2.0] - 2026-11-30

### Added
- **SIMD kernels, bit-packed binary morphology, and scanline region ops**:
  - Added `u8` grayscale conversion (`rgb_to_gray_planar_u8`), separable `f32`/`f64` 2D correlation, Canny hysteresis edge detection, bit-packed 64-pixel binary morphology (`morph_dilate_2d`, `morph_erode_2d`, `imclose_2d`), scanline binary hole filling (`imfill_holes_2d`), and direct binary `region_props_bw_2d`.

## [1.1.0] - 2026-11-30

### Changed
- **Overload & naming unification (`keel/image.h`, `src/color.cpp`, `src/filter.cpp`)**:
  - Replaced type-suffixed planar/interleaved conversion names (`interleaved_to_planar_f64`/`_f32`, `planar_f64_to_interleaved`, `planar_f32_to_interleaved`, `image_to_planar_f64`/`_f32`, `planar_f64_to_image`, `planar_f32_to_image`) with clean C++20 overloads `interleaved_to_planar`, `planar_to_interleaved`, `image_to_planar`, and `planar_to_image`.
  - Renamed `entropyfilt_u8` to `entropyfilt_2d`.

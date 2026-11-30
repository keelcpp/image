# Changelog

All notable changes to `keelcpp/image` are documented in this file.

## [1.1.0] - 2026-11-30

### Changed
- **Overload & naming unification (`keel/image.h`, `src/color.cpp`, `src/filter.cpp`)**:
  - Replaced type-suffixed planar/interleaved conversion names (`interleaved_to_planar_f64`/`_f32`, `planar_f64_to_interleaved`, `planar_f32_to_interleaved`, `image_to_planar_f64`/`_f32`, `planar_f64_to_image`, `planar_f32_to_image`) with clean C++20 overloads `interleaved_to_planar`, `planar_to_interleaved`, `image_to_planar`, and `planar_to_image`.
  - Renamed `entropyfilt_u8` to `entropyfilt_2d`.

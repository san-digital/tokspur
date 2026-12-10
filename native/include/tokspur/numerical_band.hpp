// SPDX-License-Identifier: Apache-2.0
#pragma once

// Pure C++20 condition-scaled ULP / sumabs inner-product error bands and
// strided surface padding / tail-sentinel verifiers (zero Metal/CoreML deps).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>

namespace tokspur::numerical_band {

inline constexpr uint8_t kDefaultByteSentinel = 0x5au;
inline constexpr uint32_t kCanonicalQnanBitsF32 = 0x7fc00000u;

// Distance in binary32 ULPs between `actual` and `expected`.
// - Any NaN input returns `UINT64_MAX`.
// - Finite vs infinite (or opposite-sign infinities) returns `UINT64_MAX` so
//   overflow to +/-Inf never masquerades as 1 ULP away from +/-FLT_MAX.
// - `-0.0f` and `+0.0f` have distance 0 when `strict_zero_sign == false`, and
//   distance 1 when `strict_zero_sign == true`.
[[nodiscard]] inline uint64_t ulp_distance_f32(float actual, float expected, bool strict_zero_sign = false) noexcept {
    if (std::isnan(actual) || std::isnan(expected)) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint32_t a_bits = std::bit_cast<uint32_t>(actual);
    const uint32_t e_bits = std::bit_cast<uint32_t>(expected);
    if (a_bits == e_bits) return 0u;

    const bool a_inf = std::isinf(actual);
    const bool e_inf = std::isinf(expected);
    if (a_inf || e_inf) {
        return std::numeric_limits<uint64_t>::max();
    }

    if (!strict_zero_sign && actual == 0.0f && expected == 0.0f) {
        return 0u;
    }

    if (strict_zero_sign) {
        const auto to_ordered_strict = [](uint32_t bits) noexcept -> uint64_t {
            return (bits & 0x80000000u)
                ? uint64_t(0xffffffffu - bits)
                : (uint64_t(0x80000000u) + uint64_t(bits));
        };
        const uint64_t oa = to_ordered_strict(a_bits);
        const uint64_t oe = to_ordered_strict(e_bits);
        return oa >= oe ? (oa - oe) : (oe - oa);
    }

    const auto to_ordered = [](uint32_t bits) noexcept -> uint64_t {
        const uint32_t mag = bits & 0x7fffffffu;
        if (mag == 0u) return 0x80000000ull;
        return (bits & 0x80000000u) ? (0x80000000ull - uint64_t(mag)) : (0x80000000ull + uint64_t(mag));
    };
    const uint64_t oa = to_ordered(a_bits);
    const uint64_t oe = to_ordered(e_bits);
    return oa >= oe ? (oa - oe) : (oe - oa);
}

// Spacing of 1 binary32 ULP at `x` (returns `denorm_min` in the subnormal/zero range).
[[nodiscard]] inline double ulp_spacing_f32(float x) noexcept {
    const float ax = std::fabs(x);
    if (!std::isfinite(ax)) return std::numeric_limits<double>::infinity();
    const float next = std::nextafter(ax, std::numeric_limits<float>::infinity());
    return double(next) - double(ax);
}

// Higham condition-scaled inner-product error profile (`BMN-02`-style).
struct BandProfile {
    std::string_view name = "custom";
    bool require_exact_ulp = false;
    uint64_t max_ulps = 0;
    bool strict_zero_sign = false;
    double unit_input = 0.0;      // Input quantisation/rounding unit u_in
    double unit_accum = 0.0;      // Accumulator unit roundoff u_acc
    double k_exponent = 1.0;      // Reduction growth exponent alpha in K^alpha * u_acc
    double scale_factor = 1.0;    // Multiplicative safety factor on condition-scaled sumabs
    double abs_floor = 0.0;       // Underflow / flush-to-zero absolute floor
    double eta_norm = 1.0e-12;    // Denominator floor for kappa = S_abs / max(|y_ref|, eta_norm)

    [[nodiscard]] static constexpr BandProfile exact_0ulp(bool strict_zero = false) noexcept {
        BandProfile p{};
        p.name = "exact_0ulp";
        p.require_exact_ulp = true;
        p.max_ulps = 0;
        p.strict_zero_sign = strict_zero;
        p.eta_norm = 1.0e-12;
        return p;
    }

    [[nodiscard]] static constexpr BandProfile cpu_gpu_fp32_accum() noexcept {
        BandProfile p{};
        p.name = "cpu_gpu_fp32_accum";
        p.require_exact_ulp = false;
        p.max_ulps = 1;
        p.unit_input = 0.0;
        p.unit_accum = 0x1.0p-24; // IEEE-754 binary32 unit roundoff 2^-24
        p.k_exponent = 1.0;       // Higham gamma_K worst-case serial/SIMD bound
        p.scale_factor = 1.0;
        p.abs_floor = 0x1.0p-126;
        p.eta_norm = 1.0e-12;
        return p;
    }

    [[nodiscard]] static constexpr BandProfile nax_or_amx_bf16_in_fp32_accum() noexcept {
        BandProfile p{};
        p.name = "nax_or_amx_bf16_in_fp32_accum";
        p.require_exact_ulp = false;
        p.max_ulps = 1;
        p.unit_input = 0x1.0p-8;  // BF16 unit roundoff 2^-8
        p.unit_accum = 0x1.0p-24; // FP32 accumulator unit roundoff 2^-24
        p.k_exponent = 1.0;
        p.scale_factor = 1.0;
        p.abs_floor = 0x1.0p-126;
        p.eta_norm = 1.0e-12;
        return p;
    }

    [[nodiscard]] static constexpr BandProfile ane_fp16() noexcept {
        BandProfile p{};
        p.name = "ane_fp16";
        p.require_exact_ulp = false;
        p.max_ulps = 2;
        p.unit_input = 0x1.0p-11; // FP16 unit roundoff 2^-11
        p.unit_accum = 0x1.0p-11; // FP16 tree/blocked accumulation unit roundoff 2^-11
        p.k_exponent = 0.5;       // Blocked/tree reduction growth sqrt(K)
        p.scale_factor = 2.0;
        p.abs_floor = 0x1.0p-14;  // FP16 minimum normal 2^-14 (FTZ subnormal floor)
        p.eta_norm = 0x1.0p-14;
        return p;
    }

    [[nodiscard]] double allowed_abs_error(size_t k, double s_abs, float y_ref_f32) const noexcept {
        const double ulp_term = double(max_ulps) * ulp_spacing_f32(y_ref_f32);
        const double base_floor = std::max(abs_floor, ulp_term);
        if (require_exact_ulp) return ulp_term;
        const double gamma_in = 2.0 * unit_input + unit_input * unit_input;
        const double k_eff = k > 0 ? std::pow(static_cast<double>(k), k_exponent) : 0.0;
        const double ku = k_eff * unit_accum;
        const double gamma_acc = ku < 0.5 ? (ku / (1.0 - ku)) : (2.0 * ku);
        const double gamma_total = scale_factor * ((1.0 + gamma_in) * (1.0 + gamma_acc) - 1.0);
        return gamma_total * s_abs + base_floor;
    }
};

struct DotBandResult {
    bool passed = false;
    bool nonfinite_detected = false;
    bool shape_mismatch = false;
    double y_ref = 0.0;
    double s_abs = 0.0;
    double kappa = 1.0;
    double abs_err = 0.0;
    double rel_err = 0.0;
    double allowed_abs_err = 0.0;
    uint64_t ulp_dist = 0;

    [[nodiscard]] explicit constexpr operator bool() const noexcept { return passed; }
};

[[nodiscard]] inline DotBandResult check_dot_band(
    float actual,
    std::span<const float> a,
    std::span<const float> b,
    const BandProfile& profile = BandProfile::cpu_gpu_fp32_accum()) noexcept {
    DotBandResult res{};
    if (a.size() != b.size()) {
        res.shape_mismatch = true;
        res.ulp_dist = std::numeric_limits<uint64_t>::max();
        return res;
    }
    if (!std::isfinite(actual)) {
        res.nonfinite_detected = true;
        res.ulp_dist = std::numeric_limits<uint64_t>::max();
        return res;
    }
    double y_ref = 0.0;
    double s_abs = 0.0;
    for (size_t k = 0; k < a.size(); ++k) {
        const float ak = a[k];
        const float bk = b[k];
        if (!std::isfinite(ak) || !std::isfinite(bk)) {
            res.nonfinite_detected = true;
            res.ulp_dist = std::numeric_limits<uint64_t>::max();
            return res;
        }
        const double prod = static_cast<double>(ak) * static_cast<double>(bk);
        y_ref += prod;
        s_abs += std::fabs(prod);
    }
    const float y_ref_f32 = static_cast<float>(y_ref);
    if (!std::isfinite(y_ref) || !std::isfinite(s_abs) || !std::isfinite(y_ref_f32)) {
        res.nonfinite_detected = true;
        res.ulp_dist = std::numeric_limits<uint64_t>::max();
        return res;
    }

    const double eta = std::max(profile.eta_norm, std::numeric_limits<double>::min());
    const double denom = std::max(std::fabs(y_ref), eta);
    res.y_ref = y_ref;
    res.s_abs = s_abs;
    res.kappa = s_abs > 0.0 ? (s_abs / denom) : 1.0;
    res.abs_err = std::fabs(static_cast<double>(actual) - y_ref);
    res.rel_err = res.abs_err / denom;
    res.ulp_dist = ulp_distance_f32(actual, y_ref_f32, profile.strict_zero_sign);
    res.allowed_abs_err = profile.allowed_abs_error(a.size(), s_abs, y_ref_f32);

    if (profile.require_exact_ulp) {
        res.passed = (res.ulp_dist <= profile.max_ulps);
    } else {
        res.passed = (res.ulp_dist <= profile.max_ulps) || (res.abs_err <= res.allowed_abs_err);
    }
    return res;
}

struct MatrixBandResult {
    bool passed = false;
    bool nonfinite_detected = false;
    bool shape_mismatch = false;
    size_t total_elements = 0;
    size_t failed_elements = 0;
    size_t worst_row = 0;
    size_t worst_col = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double max_kappa = 1.0;
    double max_ratio_to_band = 0.0;
    uint64_t max_ulp_dist = 0;
    DotBandResult worst_entry{};

    [[nodiscard]] explicit constexpr operator bool() const noexcept { return passed; }
};

// Evaluates C[M, N] = A[M, K] * B[K, N] (when `b_transposed == false`, B is K x N row-major)
// or C[M, N] = A[M, K] * B[N, K]^T (when `b_transposed == true`, B is N x K row-major)
// against Higham condition-scaled FP64 inner-product bands per output entry.
[[nodiscard]] inline MatrixBandResult check_matrix_band(
    std::span<const float> actual_c,
    std::span<const float> a,
    std::span<const float> b,
    size_t m,
    size_t n,
    size_t k,
    const BandProfile& profile = BandProfile::cpu_gpu_fp32_accum(),
    bool b_transposed = false) noexcept {
    MatrixBandResult out{};
    if (m != 0 && k > std::numeric_limits<size_t>::max() / m) { out.shape_mismatch = true; return out; }
    if (n != 0 && k > std::numeric_limits<size_t>::max() / n) { out.shape_mismatch = true; return out; }
    if (m != 0 && n > std::numeric_limits<size_t>::max() / m) { out.shape_mismatch = true; return out; }
    if (a.size() != m * k || b.size() != k * n || actual_c.size() != m * n) {
        out.shape_mismatch = true;
        return out;
    }
    out.total_elements = m * n;
    if (out.total_elements == 0) {
        out.passed = true;
        return out;
    }

    // Check B finiteness once up front when `b_transposed == false` to avoid O(M*N*K) re-packing on fault.
    for (const float bv : b) {
        if (!std::isfinite(bv)) {
            out.nonfinite_detected = true;
            out.failed_elements = out.total_elements;
            out.max_ulp_dist = std::numeric_limits<uint64_t>::max();
            return out;
        }
    }
    for (const float av : a) {
        if (!std::isfinite(av)) {
            out.nonfinite_detected = true;
            out.failed_elements = out.total_elements;
            out.max_ulp_dist = std::numeric_limits<uint64_t>::max();
            return out;
        }
    }

    for (size_t r = 0; r < m; ++r) {
        const float* a_row = a.data() + r * k;
        for (size_t col = 0; col < n; ++col) {
            const float c_val = actual_c[r * n + col];
            DotBandResult entry{};
            if (b_transposed) {
                entry = check_dot_band(
                    c_val,
                    std::span<const float>(a_row, k),
                    std::span<const float>(b.data() + col * k, k),
                    profile);
            } else {
                if (!std::isfinite(c_val)) {
                    entry.nonfinite_detected = true;
                    entry.ulp_dist = std::numeric_limits<uint64_t>::max();
                } else {
                    double y_ref = 0.0;
                    double s_abs = 0.0;
                    for (size_t j = 0; j < k; ++j) {
                        const double prod = static_cast<double>(a_row[j]) * static_cast<double>(b[j * n + col]);
                        y_ref += prod;
                        s_abs += std::fabs(prod);
                    }
                    const float y_ref_f32 = static_cast<float>(y_ref);
                    if (!std::isfinite(y_ref) || !std::isfinite(s_abs) || !std::isfinite(y_ref_f32)) {
                        entry.nonfinite_detected = true;
                        entry.ulp_dist = std::numeric_limits<uint64_t>::max();
                    } else {
                        const double eta = std::max(profile.eta_norm, std::numeric_limits<double>::min());
                        const double denom = std::max(std::fabs(y_ref), eta);
                        entry.y_ref = y_ref;
                        entry.s_abs = s_abs;
                        entry.kappa = s_abs > 0.0 ? (s_abs / denom) : 1.0;
                        entry.abs_err = std::fabs(static_cast<double>(c_val) - y_ref);
                        entry.rel_err = entry.abs_err / denom;
                        entry.ulp_dist = ulp_distance_f32(c_val, y_ref_f32, profile.strict_zero_sign);
                        entry.allowed_abs_err = profile.allowed_abs_error(k, s_abs, y_ref_f32);
                        entry.passed = profile.require_exact_ulp
                            ? (entry.ulp_dist <= profile.max_ulps)
                            : ((entry.ulp_dist <= profile.max_ulps) || (entry.abs_err <= entry.allowed_abs_err));
                    }
                }
            }

            if (entry.nonfinite_detected) out.nonfinite_detected = true;
            if (!entry.passed) ++out.failed_elements;

            const double ratio = entry.nonfinite_detected
                ? std::numeric_limits<double>::infinity()
                : (entry.allowed_abs_err > 0.0
                    ? (entry.abs_err / entry.allowed_abs_err)
                    : (entry.abs_err > 0.0 ? std::numeric_limits<double>::infinity() : 0.0));

            out.max_abs_err = std::max(out.max_abs_err, entry.abs_err);
            out.max_rel_err = std::max(out.max_rel_err, entry.rel_err);
            out.max_kappa = std::max(out.max_kappa, entry.kappa);
            out.max_ulp_dist = std::max(out.max_ulp_dist, entry.ulp_dist);

            if ((r == 0 && col == 0) || ratio > out.max_ratio_to_band ||
                (!entry.passed && out.worst_entry.passed)) {
                out.max_ratio_to_band = std::max(out.max_ratio_to_band, ratio);
                out.worst_row = r;
                out.worst_col = col;
                out.worst_entry = entry;
            } else {
                out.max_ratio_to_band = std::max(out.max_ratio_to_band, ratio);
            }
        }
    }
    out.passed = (out.failed_elements == 0) && !out.nonfinite_detected && !out.shape_mismatch;
    return out;
}

struct TailCheckResult {
    bool passed = false;
    bool invalid_geometry = false;
    size_t offending_row = 0;
    size_t offending_offset = 0;
    uint32_t actual_bits = 0;
    uint32_t expected_bits = 0;

    [[nodiscard]] explicit constexpr operator bool() const noexcept { return passed; }
};

// Verifies that every intra-row pitch padding byte `[active_row_bytes, row_stride_bytes)`
// across `0 <= r < active_rows` AND every byte of trailing capacity rows
// `active_rows <= r < capacity_rows` remains `0x00` (e.g. 64-byte-pitched IOSurface / Metal views).
[[nodiscard]] inline TailCheckResult check_strided_zero_pad_tail(
    const void* base,
    size_t active_rows,
    size_t capacity_rows,
    size_t active_row_bytes,
    size_t row_stride_bytes) noexcept {
    TailCheckResult res{};
    res.expected_bits = 0u;
    if (active_rows > capacity_rows || active_row_bytes > row_stride_bytes) {
        res.invalid_geometry = true;
        return res;
    }
    if (capacity_rows != 0 && row_stride_bytes > std::numeric_limits<size_t>::max() / capacity_rows) {
        res.invalid_geometry = true;
        return res;
    }
    const size_t total_bytes = capacity_rows * row_stride_bytes;
    if (total_bytes == 0) {
        res.passed = true;
        return res;
    }
    if (base == nullptr) {
        res.invalid_geometry = true;
        return res;
    }

    const auto* bytes = static_cast<const uint8_t*>(base);
    for (size_t r = 0; r < active_rows; ++r) {
        const uint8_t* row_ptr = bytes + r * row_stride_bytes;
        for (size_t off = active_row_bytes; off < row_stride_bytes; ++off) {
            if (row_ptr[off] != 0x00u) {
                res.offending_row = r;
                res.offending_offset = off;
                res.actual_bits = row_ptr[off];
                return res;
            }
        }
    }
    for (size_t r = active_rows; r < capacity_rows; ++r) {
        const uint8_t* row_ptr = bytes + r * row_stride_bytes;
        for (size_t off = 0; off < row_stride_bytes; ++off) {
            if (row_ptr[off] != 0x00u) {
                res.offending_row = r;
                res.offending_offset = off;
                res.actual_bits = row_ptr[off];
                return res;
            }
        }
    }
    res.passed = true;
    return res;
}

// Verifies that all trailing byte slots `[active_bytes, capacity_bytes)` retain `sentinel` (default `0x5a`).
[[nodiscard]] inline TailCheckResult check_sentinel_tail(
    const void* base,
    size_t active_bytes,
    size_t capacity_bytes,
    uint8_t sentinel = kDefaultByteSentinel) noexcept {
    TailCheckResult res{};
    res.expected_bits = sentinel;
    if (active_bytes > capacity_bytes) {
        res.invalid_geometry = true;
        return res;
    }
    if (active_bytes == capacity_bytes) {
        res.passed = true;
        return res;
    }
    if (base == nullptr) {
        res.invalid_geometry = true;
        return res;
    }
    const auto* bytes = static_cast<const uint8_t*>(base);
    for (size_t off = active_bytes; off < capacity_bytes; ++off) {
        if (bytes[off] != sentinel) {
            res.offending_row = 0;
            res.offending_offset = off;
            res.actual_bits = bytes[off];
            return res;
        }
    }
    res.passed = true;
    return res;
}

// Strided 2D variant of `check_sentinel_tail` (`0x5a` across intra-row pad and trailing rows).
[[nodiscard]] inline TailCheckResult check_sentinel_tail(
    const void* base,
    size_t active_rows,
    size_t capacity_rows,
    size_t active_row_bytes,
    size_t row_stride_bytes,
    uint8_t sentinel) noexcept {
    TailCheckResult res{};
    res.expected_bits = sentinel;
    if (active_rows > capacity_rows || active_row_bytes > row_stride_bytes) {
        res.invalid_geometry = true;
        return res;
    }
    if (capacity_rows != 0 && row_stride_bytes > std::numeric_limits<size_t>::max() / capacity_rows) {
        res.invalid_geometry = true;
        return res;
    }
    if (capacity_rows * row_stride_bytes == 0) {
        res.passed = true;
        return res;
    }
    if (base == nullptr) {
        res.invalid_geometry = true;
        return res;
    }
    const auto* bytes = static_cast<const uint8_t*>(base);
    for (size_t r = 0; r < active_rows; ++r) {
        const uint8_t* row_ptr = bytes + r * row_stride_bytes;
        for (size_t off = active_row_bytes; off < row_stride_bytes; ++off) {
            if (row_ptr[off] != sentinel) {
                res.offending_row = r;
                res.offending_offset = off;
                res.actual_bits = row_ptr[off];
                return res;
            }
        }
    }
    for (size_t r = active_rows; r < capacity_rows; ++r) {
        const uint8_t* row_ptr = bytes + r * row_stride_bytes;
        for (size_t off = 0; off < row_stride_bytes; ++off) {
            if (row_ptr[off] != sentinel) {
                res.offending_row = r;
                res.offending_offset = off;
                res.actual_bits = row_ptr[off];
                return res;
            }
        }
    }
    res.passed = true;
    return res;
}

// Verifies that all trailing 32-bit float slots `[active_elements, capacity_elements)`
// retain the exact quiet-NaN bit pattern `qnan_bits` (default `0x7fc00000u`).
[[nodiscard]] inline TailCheckResult check_qnan_tail(
    const void* base,
    size_t active_elements,
    size_t capacity_elements,
    uint32_t qnan_bits = kCanonicalQnanBitsF32) noexcept {
    TailCheckResult res{};
    res.expected_bits = qnan_bits;
    if (active_elements > capacity_elements) {
        res.invalid_geometry = true;
        return res;
    }
    if (active_elements == capacity_elements) {
        res.passed = true;
        return res;
    }
    if (base == nullptr) {
        res.invalid_geometry = true;
        return res;
    }
    const auto* bytes = static_cast<const std::byte*>(base);
    for (size_t idx = active_elements; idx < capacity_elements; ++idx) {
        uint32_t word = 0;
        std::memcpy(&word, bytes + idx * sizeof(uint32_t), sizeof(uint32_t));
        if (word != qnan_bits) {
            res.offending_row = 0;
            res.offending_offset = idx;
            res.actual_bits = word;
            return res;
        }
    }
    res.passed = true;
    return res;
}

} // namespace tokspur::numerical_band

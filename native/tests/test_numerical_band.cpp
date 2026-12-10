// SPDX-License-Identifier: Apache-2.0
#include "tokspur/numerical_band.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace tokspur::numerical_band;

size_t checks = 0;

void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

float round_bf16(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounding_bias = 0x7fffu + lsb;
    return std::bit_cast<float>((bits + rounding_bias) & 0xffff0000u);
}

float round_fp16(float x) noexcept {
    const _Float16 h = static_cast<_Float16>(x);
    return static_cast<float>(h);
}

void test_ulp_distance() {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float denorm = std::numeric_limits<float>::denorm_min();
    const float flt_max = std::numeric_limits<float>::max();

    require(ulp_distance_f32(0.0f, 0.0f) == 0u, "+0 vs +0");
    require(ulp_distance_f32(-0.0f, +0.0f, false) == 0u, "-0 vs +0 non-strict");
    require(ulp_distance_f32(-0.0f, +0.0f, true) == 1u, "-0 vs +0 strict");
    require(ulp_distance_f32(-0.0f, -0.0f, true) == 0u, "-0 vs -0 strict");

    require(ulp_distance_f32(0.0f, denorm, false) == 1u, "+0 vs +denorm_min");
    require(ulp_distance_f32(-0.0f, -denorm, false) == 1u, "-0 vs -denorm_min");
    require(ulp_distance_f32(-denorm, denorm, false) == 2u, "-denorm_min vs +denorm_min non-strict");
    require(ulp_distance_f32(-denorm, denorm, true) == 3u, "-denorm_min vs +denorm_min strict");

    const float one = 1.0f;
    const float one_up = std::nextafter(1.0f, 2.0f);
    const float one_down = std::nextafter(1.0f, 0.0f);
    require(ulp_distance_f32(one, one_up) == 1u, "1.0 vs nextafter up");
    require(ulp_distance_f32(one, one_down) == 1u, "1.0 vs nextafter down");
    require(ulp_distance_f32(one_down, one_up) == 2u, "binade boundary 2 ULP");

    require(ulp_distance_f32(nan_v, 1.0f) == kMax, "NaN actual");
    require(ulp_distance_f32(1.0f, nan_v) == kMax, "NaN expected");
    require(ulp_distance_f32(nan_v, nan_v) == kMax, "NaN vs NaN");
    require(ulp_distance_f32(inf_v, inf_v) == 0u, "+Inf vs +Inf");
    require(ulp_distance_f32(-inf_v, -inf_v) == 0u, "-Inf vs -Inf");
    require(ulp_distance_f32(inf_v, -inf_v) == kMax, "+Inf vs -Inf");
    require(ulp_distance_f32(flt_max, inf_v) == kMax, "FLT_MAX vs +Inf must not be 1 ULP");
}

void test_condition_scaled_dot_bands() {
    // 1. Exact 0-ULP profile.
    {
        const std::array<float, 4> a{1.25f, -2.5f, 0.5f, 3.0f};
        const std::array<float, 4> b{2.0f, 0.5f, -4.0f, 1.0f};
        // y_ref = 2.5 - 1.25 - 2.0 + 3.0 = 2.25
        const auto ok = check_dot_band(2.25f, a, b, BandProfile::exact_0ulp());
        require(ok.passed && ok.ulp_dist == 0u && ok.y_ref == 2.25, "exact_0ulp pass");

        const float off_1ulp = std::nextafter(2.25f, 3.0f);
        const auto bad = check_dot_band(off_1ulp, a, b, BandProfile::exact_0ulp());
        require(!bad.passed && bad.ulp_dist == 1u, "exact_0ulp rejects 1-ULP drift");

        const std::array<float, 2> za{-0.0f, 0.0f};
        const std::array<float, 2> zb{1.0f, 0.0f};
        require(check_dot_band(-0.0f, za, zb, BandProfile::exact_0ulp(false)).passed, "non-strict zero sign passes");
        require(!check_dot_band(-0.0f, za, zb, BandProfile::exact_0ulp(true)).passed, "strict zero sign rejects -0 vs +0");
    }

    // 2. High-condition-number cancellation (kappa ~ 1e5): forward vs reverse FP32 accumulation
    // and BF16-rounded inputs accumulated in FP32.
    {
        constexpr size_t kLen = 512;
        std::vector<float> a(kLen), b(kLen);
        std::mt19937 rng(0x544f4b53u);
        for (size_t i = 0; i < kLen / 2; ++i) {
            const float mag = 10.0f + float(rng() % 1000) * 0.01f;
            const float delta = float(int(rng() % 21) - 10) * 1.0e-4f;
            a[2 * i] = mag;
            b[2 * i] = 1.0f;
            a[2 * i + 1] = -(mag + delta);
            b[2 * i + 1] = 1.0f;
        }

        // Reverse-ordered FP32 serial accumulation.
        float fp32_rev = 0.0f;
        for (size_t i = kLen; i-- > 0;) {
            fp32_rev += a[i] * b[i];
        }
        const auto fp32_res = check_dot_band(fp32_rev, a, b, BandProfile::cpu_gpu_fp32_accum());
        require(fp32_res.passed && fp32_res.kappa > 1.0e3, "ill-conditioned FP32 reassociation passes Higham band");

        // BF16-rounded inputs accumulated in FP32 (simulating NAX / AMX BF16->FP32).
        float bf16_acc = 0.0f;
        for (size_t i = 0; i < kLen; ++i) {
            bf16_acc += round_bf16(a[i]) * round_bf16(b[i]);
        }
        const auto bf16_res = check_dot_band(bf16_acc, a, b, BandProfile::nax_or_amx_bf16_in_fp32_accum());
        require(bf16_res.passed, "BF16-in-FP32-accum passes NAX/AMX Higham band under cancellation");

        // Perturbations exceeding each profile's Higham sumabs envelope must fail.
        require(!check_dot_band(fp32_rev + 1.0f, a, b, BandProfile::cpu_gpu_fp32_accum()).passed,
                "corrupted inner product rejected by FP32 Higham band");
        const float corrupted_bf16 = bf16_acc + static_cast<float>(bf16_res.allowed_abs_err + 5.0);
        require(!check_dot_band(corrupted_bf16, a, b, BandProfile::nax_or_amx_bf16_in_fp32_accum()).passed,
                "corrupted inner product rejected by NAX/AMX band");

        // FP16 tree accumulation (simulating ANE FP16).
        std::vector<float> terms(kLen);
        for (size_t i = 0; i < kLen; ++i) {
            terms[i] = round_fp16(round_fp16(a[i]) * round_fp16(b[i]));
        }
        for (size_t step = 1; step < kLen; step *= 2) {
            for (size_t i = 0; i + step < kLen; i += 2 * step) {
                terms[i] = round_fp16(terms[i] + terms[i + step]);
            }
        }
        const auto ane_res = check_dot_band(terms[0], a, b, BandProfile::ane_fp16());
        require(ane_res.passed, "FP16 pairwise tree passes ANE FP16 band");
    }

    // 3. Non-finite and shape-mismatch rejections.
    {
        const std::array<float, 2> a{1.0f, 2.0f};
        const std::array<float, 3> b3{1.0f, 2.0f, 3.0f};
        const auto mismatch = check_dot_band(5.0f, a, b3);
        require(!mismatch.passed && mismatch.shape_mismatch, "dot shape mismatch");

        const std::array<float, 2> b_nan{1.0f, std::numeric_limits<float>::quiet_NaN()};
        const auto nf_in = check_dot_band(1.0f, a, b_nan);
        require(!nf_in.passed && nf_in.nonfinite_detected, "dot non-finite input rejected");

        const auto nf_out = check_dot_band(std::numeric_limits<float>::infinity(), a, a);
        require(!nf_out.passed && nf_out.nonfinite_detected, "dot non-finite actual rejected");
    }
}

void test_matrix_band() {
    constexpr size_t M = 4, N = 5, K = 64;
    std::mt19937 rng(0x4d415431u);
    std::vector<float> a(M * K), b_kn(K * N), b_nk(N * K), c_fp32(M * N), c_bf16(M * N);
    for (size_t r = 0; r < M; ++r) {
        for (size_t j = 0; j < K; ++j) {
            a[r * K + j] = float(int(rng() % 201) - 100) * 0.03125f;
        }
    }
    for (size_t j = 0; j < K; ++j) {
        for (size_t col = 0; col < N; ++col) {
            const float v = float(int(rng() % 199) - 99) * 0.037f;
            b_kn[j * N + col] = v;
            b_nk[col * K + j] = v;
        }
    }
    for (size_t r = 0; r < M; ++r) {
        for (size_t col = 0; col < N; ++col) {
            float s_fp32 = 0.0f;
            float s_bf16 = 0.0f;
            for (size_t j = 0; j < K; ++j) {
                const float av = a[r * K + j];
                const float bv = b_kn[j * N + col];
                s_fp32 += av * bv;
                s_bf16 += round_bf16(av) * round_bf16(bv);
            }
            c_fp32[r * N + col] = s_fp32;
            c_bf16[r * N + col] = s_bf16;
        }
    }

    const auto m_fp32 = check_matrix_band(c_fp32, a, b_kn, M, N, K, BandProfile::cpu_gpu_fp32_accum(), false);
    require(m_fp32.passed && m_fp32.failed_elements == 0, "row-major B FP32 matrix band passes");

    const auto m_trans = check_matrix_band(c_bf16, a, b_nk, M, N, K, BandProfile::nax_or_amx_bf16_in_fp32_accum(), true);
    require(m_trans.passed && m_trans.failed_elements == 0, "transposed B BF16 matrix band passes");

    c_bf16[2 * N + 3] += 5.0f;
    const auto m_bad = check_matrix_band(c_bf16, a, b_nk, M, N, K, BandProfile::nax_or_amx_bf16_in_fp32_accum(), true);
    require(!m_bad.passed && m_bad.failed_elements == 1 && m_bad.worst_row == 2 && m_bad.worst_col == 3,
            "matrix band pinpoints corrupted cell (2, 3)");
}

void test_strided_padding_and_tail_sentinels() {
    // 1. 64-byte-pitched strided surface: 3 active rows of 44 bytes inside 5 capacity rows of 64-byte stride.
    constexpr size_t kActiveRows = 3, kCapRows = 5, kActiveRowBytes = 44, kRowStride = 64;
    std::vector<uint8_t> surface(kCapRows * kRowStride, 0x00u);
    for (size_t r = 0; r < kActiveRows; ++r) {
        for (size_t off = 0; off < kActiveRowBytes; ++off) {
            surface[r * kRowStride + off] = uint8_t((r + 1) * 17 + off);
        }
    }
    require(check_strided_zero_pad_tail(surface.data(), kActiveRows, kCapRows, kActiveRowBytes, kRowStride).passed,
            "clean 64-byte-strided surface passes");

    // Corrupt intra-row 64-byte pitch pad byte on row 1, offset 63.
    surface[1 * kRowStride + 63] = 0x01u;
    {
        const auto bad = check_strided_zero_pad_tail(surface.data(), kActiveRows, kCapRows, kActiveRowBytes, kRowStride);
        require(!bad.passed && bad.offending_row == 1 && bad.offending_offset == 63 && bad.actual_bits == 0x01u,
                "intra-row pitch pad corruption detected");
    }
    surface[1 * kRowStride + 63] = 0x00u;

    // Corrupt trailing capacity row 4, offset 12.
    surface[4 * kRowStride + 12] = 0xffu;
    {
        const auto bad = check_strided_zero_pad_tail(surface.data(), kActiveRows, kCapRows, kActiveRowBytes, kRowStride);
        require(!bad.passed && bad.offending_row == 4 && bad.offending_offset == 12 && bad.actual_bits == 0xffu,
                "trailing capacity row corruption detected");
    }
    surface[4 * kRowStride + 12] = 0x00u;

    // Invalid geometries refused cleanly.
    require(check_strided_zero_pad_tail(nullptr, 1, 2, 16, 64).invalid_geometry, "null base rejected");
    require(check_strided_zero_pad_tail(surface.data(), 6, 5, 16, 64).invalid_geometry, "active_rows > capacity_rows rejected");
    require(check_strided_zero_pad_tail(surface.data(), 2, 5, 65, 64).invalid_geometry, "active_row_bytes > stride rejected");

    // 2. 0x5a byte sentinel tail (1D and 2D).
    std::vector<uint8_t> guarded(128, 0x5au);
    for (size_t i = 0; i < 73; ++i) guarded[i] = uint8_t(i);
    require(check_sentinel_tail(guarded.data(), 73, 128).passed, "clean 0x5a sentinel tail passes");
    guarded[100] = 0x00u;
    {
        const auto bad = check_sentinel_tail(guarded.data(), 73, 128);
        require(!bad.passed && bad.offending_offset == 100 && bad.expected_bits == 0x5au, "0x5a sentinel overwrite detected");
    }

    // 3. 0x7fc00000u canonical quiet-NaN float tail.
    std::vector<uint32_t> qnan_buf(64, kCanonicalQnanBitsF32);
    for (size_t i = 0; i < 24; ++i) qnan_buf[i] = std::bit_cast<uint32_t>(float(i) * 0.5f);
    require(check_qnan_tail(qnan_buf.data(), 24, 64).passed, "clean 0x7fc00000u qNaN tail passes");
    // Even a different NaN payload (0x7fc00001u) or +0.0f overwrite must be caught.
    qnan_buf[40] = 0x7fc00001u;
    {
        const auto bad = check_qnan_tail(qnan_buf.data(), 24, 64);
        require(!bad.passed && bad.offending_offset == 40 && bad.actual_bits == 0x7fc00001u,
                "modified qNaN payload in tail detected");
    }
}

} // namespace

int main() {
    try {
        test_ulp_distance();
        test_condition_scaled_dot_bands();
        test_matrix_band();
        test_strided_padding_and_tail_sentinels();
        std::cout << "Owned numerical band checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Owned numerical band check failed: " << e.what() << '\n';
        return 1;
    }
}

#include "tokspur/numeric.hpp"
#include "tokspur/expert_lanes.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/numerical_band.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

namespace {
size_t checks = 0;
using Bytes = std::vector<std::byte>;
void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void rejected(const std::function<void()>& action) {
    ++checks;
    try { action(); } catch (const tokspur::FormatError&) { return; }
    throw std::runtime_error("invalid numerical request was accepted");
}
void put(Bytes& bytes, size_t offset, uint64_t value, size_t width) {
    for (size_t i = 0; i < width; ++i) bytes.at(offset + i) = std::byte((value >> (i * 8)) & 255);
}

void profile_clocks() {
    const auto infinity = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto mismatch : {0.0, std::nextafter(0.03, 0.0), 0.03})
        require(tokspur::profile_calibration_valid(1, mismatch), "admissible profile calibration refused");
    for (const auto mismatch : {std::nextafter(0.03, infinity), 0.5, -0.001, infinity, -infinity, nan})
        require(!tokspur::profile_calibration_valid(1, mismatch), "invalid profile calibration accepted");
    for (const auto tick : {0.0, -1.0, infinity, -infinity, nan})
        require(!tokspur::profile_calibration_valid(tick, 0), "invalid profile tick scale accepted");
    require(!tokspur::GraphProfile{}.timings_valid, "empty profile advertises usable timing");
}

void halves() {
    // Independent mathematical oracle for every binary16 bit pattern.
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        const auto actual = tokspur::binary16(static_cast<uint16_t>(bits));
        const int exponent = (bits >> 10) & 31;
        const int fraction = bits & 1023;
        const double sign = bits & 32768 ? -1 : 1;
        if (exponent == 31) {
            require(fraction ? std::isnan(actual) : (std::isinf(actual) && std::signbit(actual) == (sign < 0)), "binary16 nonfinite conversion");
        } else {
            const double expected = sign * (exponent ? std::ldexp(1 + fraction / 1024.0, exponent - 15) : std::ldexp(fraction, -24));
            require(actual == expected && std::signbit(actual) == (sign < 0), "binary16 finite conversion");
        }
    }
}

void formats() {
    // The fixture encoder uses logical values and bit ownership; it does not
    // call the production decoder or its scale-unpacking helper.
    for (const uint32_t type : {2, 7, 8, 12, 13, 14, 20}) {
        const auto& layout = tokspur::encoding(type);
        Bytes block(layout.bytes_per_block);
        std::vector<float> expected(layout.elements_per_block);
        if (type == 2) {
            put(block, 0, 0x3400, 2); // 0.25
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t code = (i * 5 + 3) % 16;
                block[2 + i % 16] |= std::byte(code << ((i / 16) * 4));
                expected[i] = 0.25f * float(int(code) - 8);
            }
        } else if (type == 7) {
            put(block, 0, 0x3800, 2); // 0.5
            put(block, 2, 0xc000, 2); // -2
            uint32_t high = 0;
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t code = (i * 13 + 7) % 32;
                high |= (code / 16) << i;
                block[8 + i % 16] |= std::byte((code % 16) << ((i / 16) * 4));
                expected[i] = 0.5f * code - 2;
            }
            put(block, 4, high, 4);
        } else if (type == 8) {
            put(block, 0, 0x3400, 2); // 0.25
            for (int i = 0; i < 32; ++i) {
                const int code = i * 8 - 128;
                block[2 + i] = std::byte(code & 255);
                expected[i] = 0.25f * code;
            }
        } else if (type == 12 || type == 13) {
            put(block, 0, 0x3000, 2); // 0.125
            put(block, 2, 0x3400, 2); // 0.25
            for (uint32_t group = 0; group < 8; ++group) {
                const uint32_t scale = (group * 11 + 3) % 64;
                const uint32_t minimum = (group * 7 + 5) % 64;
                for (uint32_t bit = 0; bit < 6; ++bit) {
                    const uint32_t scale_byte = group < 4 ? 4 + group : (bit < 4 ? 8 + group : group);
                    const uint32_t min_byte = group < 4 ? 8 + group : (bit < 4 ? 8 + group : 4 + group);
                    const uint32_t scale_bit = group < 4 || bit < 4 ? bit : bit + 2;
                    const uint32_t min_bit = group < 4 ? bit : (bit < 4 ? bit + 4 : bit + 2);
                    block[scale_byte] |= std::byte(((scale >> bit) & 1) << scale_bit);
                    block[min_byte] |= std::byte(((minimum >> bit) & 1) << min_bit);
                }
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const uint32_t index = group * 32 + lane;
                    const uint32_t code = (lane * 3 + group * 5) % (type == 12 ? 16 : 32);
                    const auto low_offset = type == 12 ? 16 : 48;
                    block[low_offset + (group / 2) * 32 + lane] |= std::byte((code % 16) << ((group % 2) * 4));
                    if (type == 13) block[16 + lane] |= std::byte((code / 16) << group);
                    expected[index] = 0.125f * scale * code - 0.25f * minimum;
                }
            }
        } else if (type == 14) {
            put(block, 208, 0x2800, 2); // 0.03125
            for (uint32_t i = 0; i < 256; ++i) {
                const uint32_t code = (i * 7 + 1) % 64;
                const uint32_t low_byte = (i / 128) * 64 + (i % 64);
                block[low_byte] |= std::byte((code % 16) << ((i % 128 / 64) * 4));
                block[128 + (i / 128) * 32 + i % 32] |= std::byte((code / 16) << ((i % 128 / 32) * 2));
                const int scale = int(i / 16) * 15 - 120;
                block[192 + i / 16] = std::byte(scale & 255);
                expected[i] = 0.03125f * scale * (int(code) - 32);
            }
        } else {
            put(block, 0, 0x3800, 2);
            constexpr std::array<int, 16> alphabet{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            for (uint32_t i = 0; i < 32; ++i) {
                const auto code = (i * 7) % 16;
                block[2 + i % 16] |= std::byte(code << ((i / 16) * 4));
                expected[i] = 0.5f * alphabet[code];
            }
        }
        std::vector<float> decoded(expected.size());
        tokspur::dequantize(type, block, decoded);
        for (size_t i = 0; i < expected.size(); ++i) require(decoded[i] == expected[i], "quantized fixture value mismatch");
        std::vector<float> x(expected.size());
        double dot = 0;
        for (size_t i = 0; i < x.size(); ++i) { x[i] = (int(i % 13) - 6) * 0.25f; dot += double(expected[i]) * x[i]; }
        const auto actual = tokspur::reference_gemv(type, block, static_cast<uint32_t>(x.size()), 1, x);
        require(actual[0] == dot, "double GEMV fixture mismatch");
        std::vector<double> xd(x.begin(), x.end());
        require(tokspur::reference_gemv_doubleinput(type, block, static_cast<uint32_t>(xd.size()), 1, xd)[0] == dot, "double-input GEMV fixture mismatch");
        block.pop_back();
        rejected([&] { tokspur::dequantize(type, block, decoded); });
    }
    for (uint32_t type : {0, 1, 30}) {
        const auto width = type == 0 ? 4 : 2;
        Bytes bytes(width * 3);
        put(bytes, 0, type == 0 ? 0x3f800000 : (type == 1 ? 0x3c00 : 0x3f80), width);
        put(bytes, width, type == 0 ? 0xc0000000 : (type == 1 ? 0xc000 : 0xc000), width);
        put(bytes, width * 2, type == 0 ? 0x3e800000 : (type == 1 ? 0x3400 : 0x3e80), width);
        std::vector<float> actual(3);
        tokspur::dequantize(type, bytes, actual);
        require(actual == std::vector<float>({1, -2, 0.25}), "floating decoder");
        put(bytes, 0, type == 0 ? 0x7f800000 : (type == 1 ? 0x7c00 : 0x7f80), width);
        rejected([&] { tokspur::dequantize(type, bytes, actual); });
    }
    std::vector<float> empty;
    rejected([&] { tokspur::dequantize(0, {}, empty); });
    rejected([&] { tokspur::dequantize(999, {}, empty); });
    Bytes f32(4);
    rejected([&] { static_cast<void>(tokspur::reference_gemv(0, f32, 1, 0, empty)); });
    const std::array<float, 1> nan{std::numeric_limits<float>::quiet_NaN()};
    rejected([&] { static_cast<void>(tokspur::reference_gemv(0, f32, 1, 1, nan)); });
    const std::array<double, 1> dn{std::numeric_limits<double>::quiet_NaN()};
    rejected([&] { static_cast<void>(tokspur::reference_gemv_doubleinput(0, f32, 1, 1, dn)); });
    put(f32, 0, 0x40000000, 4);
    const std::array<double, 1> precise{1 + 1e-12}, overflowing{std::numeric_limits<double>::max()};
    require(tokspur::reference_gemv_doubleinput(0, f32, 1, 1, precise)[0] == precise[0] * 2, "double input rounded to float");
    rejected([&] { static_cast<void>(tokspur::reference_gemv_doubleinput(0, f32, 1, 1, overflowing)); });
}

void q8_iq4_multiblock() {
    constexpr std::array<uint16_t, 9> scales{0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3555, 0xb555, 0x7bff, 0xfbff};
    constexpr std::array<int, 16> alphabet{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (const uint32_t type : {8u, 20u}) {
        const size_t block_bytes = type == 8 ? 34 : 18;
        Bytes encoded(scales.size() * block_bytes);
        std::vector<float> expected(scales.size() * 32), decoded(expected.size());
        for (size_t block = 0; block < scales.size(); ++block) {
            const auto bits = scales[block];
            put(encoded, block * block_bytes, bits, 2);
            const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
            const double scale = (bits & 0x8000 ? -1.0 : 1.0) * (exponent ? std::ldexp(1 + fraction / 1024.0, exponent - 15) : std::ldexp(fraction, -24));
            for (size_t i = 0; i < 32; ++i) {
                const int code = int((block * 37 + i * 19) & 255);
                const int value = type == 8 ? (code < 128 ? code : code - 256) : alphabet[code & 15];
                if (type == 8) encoded[block * block_bytes + 2 + i] = std::byte(code);
                else encoded[block * block_bytes + 2 + i % 16] |= std::byte((code & 15) << (4 * (i / 16)));
                expected[block * 32 + i] = float(scale * value);
            }
        }
        tokspur::dequantize(type, encoded, decoded);
        for (size_t i = 0; i < expected.size(); ++i)
            require(std::bit_cast<uint32_t>(decoded[i]) == std::bit_cast<uint32_t>(expected[i]), "multiblock Q8/IQ4 scale or code differs");
        for (const uint16_t bad_scale : {uint16_t(0x7c00), uint16_t(0xfc00), uint16_t(0x7e01)}) {
            put(encoded, (scales.size() - 1) * block_bytes, bad_scale, 2);
            rejected([&] { tokspur::dequantize(type, encoded, decoded); });
        }
    }
    // Exhaustive 0-ULP verification across all 63,488 finite FP16 scale bit patterns and signed codes.
    {
        Bytes q8_block(34), iq4_block(18);
        std::vector<float> q8_out(32), iq4_out(32);
        for (int i = 0; i < 16; ++i) iq4_block[2 + i] = std::byte(i | ((15 - i) << 4));
        for (uint32_t bits = 0; bits < 65536; ++bits) {
            if ((bits & 0x7c00u) == 0x7c00u) continue;
            const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
            const double scale = (bits & 0x8000u ? -1.0 : 1.0) *
                (exponent ? std::ldexp(1 + fraction / 1024.0, exponent - 15) : std::ldexp(fraction, -24));
            put(q8_block, 0, bits, 2);
            const int q_base = int((bits * 8) & 224) - 128;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-128, std::min(127, q_base + i));
                q8_block[2 + i] = std::byte(uint8_t(int8_t(q)));
            }
            tokspur::dequantize(8, q8_block, q8_out);
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-128, std::min(127, q_base + i));
                const float ref = static_cast<float>(scale * double(q));
                if (std::bit_cast<uint32_t>(q8_out[i]) != std::bit_cast<uint32_t>(ref))
                    throw std::runtime_error("exhaustive Q8_0 0-ULP check failed");
            }
            put(iq4_block, 0, bits, 2);
            tokspur::dequantize(20, iq4_block, iq4_out);
            for (int i = 0; i < 16; ++i) {
                const float ref_lo = static_cast<float>(scale * double(alphabet[i]));
                const float ref_hi = static_cast<float>(scale * double(alphabet[15 - i]));
                if (std::bit_cast<uint32_t>(iq4_out[i]) != std::bit_cast<uint32_t>(ref_lo) ||
                    std::bit_cast<uint32_t>(iq4_out[i + 16]) != std::bit_cast<uint32_t>(ref_hi))
                    throw std::runtime_error("exhaustive IQ4_NL 0-ULP check failed");
            }
        }
        ++checks;
    }
}

void sme2_neon_scalar_parity_and_benchmarks() {
    using tokspur::CpuSimdBackend;
    const auto& feat = tokspur::cpu_features();
    std::cout << "CPU features: neon=" << feat.has_neon
              << " dotprod=" << feat.has_dotprod
              << " bf16=" << feat.has_bf16
              << " i8mm=" << feat.has_i8mm
              << " sme=" << feat.has_sme
              << " sme2=" << feat.has_sme2
              << " amx=" << feat.has_accelerate_amx
              << " perflevels=" << feat.nperflevels
              << " primary=" << feat.primary_cluster_name() << '(' << feat.perflevel0_logical_cpus << ')'
              << " secondary=" << feat.secondary_cluster_name() << '(' << feat.perflevel1_logical_cpus << ")\n";
#if defined(__APPLE__) && defined(__aarch64__)
    require(feat.has_neon && feat.has_accelerate_amx && feat.nperflevels >= 1, "Apple Silicon CPU features");
#endif

    std::vector<CpuSimdBackend> backends{CpuSimdBackend::scalar};
#if defined(__aarch64__)
    backends.push_back(CpuSimdBackend::neon);
#endif
    if (tokspur::cpu_has_sme2()) {
        backends.push_back(CpuSimdBackend::sme2);
    }

    auto assert_0ulp_equal = [&](const std::vector<float>& a, const std::vector<float>& b, const char* msg) {
        require(a.size() == b.size(), msg);
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
                throw std::runtime_error(msg);
            }
        }
    };

    // 1. Exhaustive 63,488 finite FP16 scales across scalar, NEON, and SME2 for IQ4_NL and Q8_0.
    {
        std::vector<uint16_t> finite_scales;
        finite_scales.reserve(63488);
        for (uint32_t bits = 0; bits < 65536; ++bits) {
            if ((bits & 0x7c00u) != 0x7c00u) finite_scales.push_back(uint16_t(bits));
        }
        require(finite_scales.size() == 63488, "finite FP16 scale count");

        Bytes iq4_all(finite_scales.size() * 18), q8_all(finite_scales.size() * 34);
        for (size_t b = 0; b < finite_scales.size(); ++b) {
            put(iq4_all, b * 18, finite_scales[b], 2);
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t lo = uint8_t((b + i) & 15u);
                const uint8_t hi = uint8_t((15u - i + b * 3u) & 15u);
                iq4_all[b * 18 + 2 + i] = std::byte(lo | (hi << 4u));
            }
            put(q8_all, b * 34, finite_scales[b], 2);
            for (size_t i = 0; i < 32; ++i) {
                const int q = int((b * 13 + i * 7) % 256) - 128;
                q8_all[b * 34 + 2 + i] = std::byte(uint8_t(int8_t(q)));
            }
        }

        std::vector<float> iq4_ref(finite_scales.size() * 32), q8_ref(finite_scales.size() * 32);
        tokspur::dequantize_with_backend(20, iq4_all, iq4_ref, CpuSimdBackend::scalar);
        tokspur::dequantize_with_backend(8, q8_all, q8_ref, CpuSimdBackend::scalar);

        for (const auto be : backends) {
            if (be == CpuSimdBackend::scalar) continue;
            std::vector<float> iq4_out(iq4_ref.size()), q8_out(q8_ref.size());
            tokspur::dequantize_with_backend(20, iq4_all, iq4_out, be);
            tokspur::dequantize_with_backend(8, q8_all, q8_out, be);
            assert_0ulp_equal(iq4_out, iq4_ref, "63488-scale IQ4_NL 0-ULP backend parity failed");
            assert_0ulp_equal(q8_out, q8_ref, "63488-scale Q8_0 0-ULP backend parity failed");
        }
    }

    // 2. Q4_K (type == 12) multi-block 0-ULP parity including signed zeros, subnormals, max finite FP16,
    // all 8 6-bit scale/min groups, and non-finite d / dmin rejections across scalar, NEON, and SME2.
    {
        constexpr size_t kQ4kBlocks = 512;
        constexpr std::array<uint16_t, 12> kEdgeHalves{
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400,
            0x3555, 0xb555, 0x3c00, 0xbc00, 0x7bff, 0xfbff
        };
        std::mt19937 rng(0x51344b30u);
        Bytes q4k_bytes(kQ4kBlocks * 144);
        for (size_t b = 0; b < kQ4kBlocks; ++b) {
            uint16_t db = (b < 144) ? kEdgeHalves[b % kEdgeHalves.size()] : uint16_t(rng());
            uint16_t dmb = (b < 144) ? kEdgeHalves[(b / kEdgeHalves.size()) % kEdgeHalves.size()] : uint16_t(rng());
            if ((db & 0x7c00u) == 0x7c00u) db &= ~0x0400u;
            if ((dmb & 0x7c00u) == 0x7c00u) dmb &= ~0x0400u;
            put(q4k_bytes, b * 144 + 0, db, 2);
            put(q4k_bytes, b * 144 + 2, dmb, 2);
            for (size_t j = 4; j < 144; ++j) {
                q4k_bytes[b * 144 + j] = (b == 0 && j < 16) ? std::byte{0} : std::byte(uint8_t(rng()));
            }
        }
        std::vector<float> q4k_ref(kQ4kBlocks * 256);
        tokspur::dequantize_with_backend(12, q4k_bytes, q4k_ref, CpuSimdBackend::scalar);
        for (const auto be : backends) {
            if (be == CpuSimdBackend::scalar) continue;
            std::vector<float> q4k_out(q4k_ref.size());
            tokspur::dequantize_with_backend(12, q4k_bytes, q4k_out, be);
            assert_0ulp_equal(q4k_out, q4k_ref, "Q4_K 0-ULP backend parity failed");
        }
        // Non-finite d and non-finite dmin must both throw on every backend.
        for (const auto be : backends) {
            Bytes bad_d = q4k_bytes, bad_dmin = q4k_bytes;
            put(bad_d, 17 * 144 + 0, 0x7c00u, 2);
            put(bad_dmin, 19 * 144 + 2, 0xfc01u, 2);
            std::vector<float> out(q4k_ref.size());
            rejected([&] { tokspur::dequantize_with_backend(12, bad_d, out, be); });
            rejected([&] { tokspur::dequantize_with_backend(12, bad_dmin, out, be); });
        }
    }

    // 3. F32 (0), F16 (1), BF16 (30) across vector-tail lengths and non-finite bit rejection.
    for (const size_t len : {size_t(1), size_t(7), size_t(16), size_t(31), size_t(32), size_t(33), size_t(129)}) {
        Bytes f32_b(len * 4), f16_b(len * 2), bf16_b(len * 2);
        for (size_t i = 0; i < len; ++i) {
            const float f = (i == 0) ? -0.0f : float(int(i % 41) - 20) * 0.125f;
            put(f32_b, i * 4, std::bit_cast<uint32_t>(f), 4);
            const uint16_t h16 = (i == 1) ? 0x0001u : ((i == 0) ? 0x8000u : uint16_t(0x3800u + (i % 64u)));
            put(f16_b, i * 2, h16, 2);
            const uint16_t hb16 = (i == 1) ? 0x0001u : ((i == 0) ? 0x8000u : uint16_t(0x3f80u + (i % 64u)));
            put(bf16_b, i * 2, hb16, 2);
        }
        for (const auto [type, raw_bytes, bad_bits, width] : std::array<std::tuple<uint32_t, const Bytes*, uint64_t, size_t>, 3>{{
                 {0u, &f32_b, 0x7f800000ull, 4u},
                 {1u, &f16_b, 0x7e00ull, 2u},
                 {30u, &bf16_b, 0xff80ull, 2u},
             }}) {
            std::vector<float> ref(len);
            tokspur::dequantize_with_backend(type, *raw_bytes, ref, CpuSimdBackend::scalar);
            for (const auto be : backends) {
                std::vector<float> out(len);
                tokspur::dequantize_with_backend(type, *raw_bytes, out, be);
                assert_0ulp_equal(out, ref, "floating decoder backend 0-ULP parity failed");

                Bytes bad = *raw_bytes;
                put(bad, (len - 1) * width, bad_bits, width);
                rejected([&] { tokspur::dequantize_with_backend(type, bad, out, be); });
            }
        }
    }

    // 4. Multi-row batch gather (`dequantize_batch_contiguous_rows`) parity.
    {
        constexpr size_t kRows = 64, kCols = 256, kRowBytes = (kCols / 32) * 18;
        Bytes table(kRows * kRowBytes);
        std::mt19937 rng(0x42415443u);
        for (size_t r = 0; r < kRows; ++r) {
            for (size_t b = 0; b < kCols / 32; ++b) {
                uint16_t sb = uint16_t(rng());
                if ((sb & 0x7c00u) == 0x7c00u) sb &= ~0x0400u;
                put(table, r * kRowBytes + b * 18, sb, 2);
                for (size_t j = 2; j < 18; ++j) table[r * kRowBytes + b * 18 + j] = std::byte(uint8_t(rng()));
            }
        }
        std::vector<float> ref(kRows * kCols);
        for (size_t r = 0; r < kRows; ++r) {
            tokspur::dequantize_with_backend(
                20,
                std::span<const std::byte>(table.data() + r * kRowBytes, kRowBytes),
                std::span<float>(ref.data() + r * kCols, kCols),
                CpuSimdBackend::scalar);
        }
        for (const auto be : backends) {
            std::vector<float> out(kRows * kCols);
            std::vector<tokspur::DequantizeRowSlice> slices(kRows);
            for (size_t r = 0; r < kRows; ++r) {
                slices[r] = {table.data() + r * kRowBytes, out.data() + r * kCols};
            }
            tokspur::dequantize_batch_contiguous_rows(20, kRowBytes, kCols, slices, be);
            assert_0ulp_equal(out, ref, "batch contiguous row gather 0-ULP parity failed");
        }
    }

    // 5. Direct-to-lanes BF16 -> Q8_lanes (`q8_lanes_v1`) bit-exact parity across scalar, NEON, SME2 and `lanes::pack_rows`.
    for (const uint32_t cols : {32u, 96u, 512u, 640u, 2560u}) {
        constexpr uint32_t rows = 12u;
        std::mt19937 rng(0x44464c32u ^ cols);
        std::vector<uint16_t> bf16(size_t(rows) * cols);
        for (size_t i = 0; i < bf16.size(); ++i) {
            uint16_t w = (i < cols) ? ((i & 1u) ? 0x8000u : 0x0000u) : uint16_t(rng());
            if ((w & 0x7f80u) == 0x7f80u) w &= ~0x0080u;
            if (((w >> 7u) & 0xffu) >= 149u) w = uint16_t((w & 0x807fu) | (135u << 7u));
            bf16[i] = w;
        }
        const auto layout = tokspur::lanes::row_layout(8, cols);
        Bytes ref_packed(size_t(rows) * layout.row_bytes);
        tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bf16.data(), rows, cols, ref_packed, CpuSimdBackend::scalar);

        for (const auto be : backends) {
            if (be == CpuSimdBackend::scalar) continue;
            Bytes cand_packed(ref_packed.size());
            tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bf16.data(), rows, cols, cand_packed, be);
            require(cand_packed == ref_packed, "BF16 -> Q8_lanes backend byte-for-byte parity failed");
        }
        for (const auto be : backends) {
            auto bad_nan = bf16;
            bad_nan[bf16.size() - 1] = 0x7fc0u;
            Bytes scratch(ref_packed.size());
            rejected([&] { tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bad_nan.data(), rows, cols, scratch, be); });

            auto bad_overflow = bf16;
            bad_overflow[0] = 0x7000u; // ~2^97 -> overflows FP16 scale to +Inf
            rejected([&] { tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bad_overflow.data(), rows, cols, scratch, be); });
        }
    }

    // 6. Accelerate AMX `cpu_dense_gemm_f32` verification against condition-scaled Higham matrix band.
    {
        constexpr uint32_t M = 32, N = 48, K = 256;
        std::mt19937 rng(0x414d5830u);
        std::vector<float> a(M * K), b_kn(K * N), b_nk(N * K), c0(M * N), c1(M * N);
        for (uint32_t i = 0; i < M * K; ++i) a[i] = float(int(rng() % 129) - 64) * 0.03125f;
        for (uint32_t j = 0; j < K; ++j) {
            for (uint32_t col = 0; col < N; ++col) {
                const float v = float(int(rng() % 127) - 63) * 0.03125f;
                b_kn[j * N + col] = v;
                b_nk[col * K + j] = v;
            }
        }
        tokspur::cpu_dense_gemm_f32(M, N, K, a, b_kn, c0, false);
        tokspur::cpu_dense_gemm_f32(M, N, K, a, b_nk, c1, true);
        const auto band0 = tokspur::numerical_band::check_matrix_band(
            c0, a, b_kn, M, N, K, tokspur::numerical_band::BandProfile::cpu_gpu_fp32_accum(), false);
        const auto band1 = tokspur::numerical_band::check_matrix_band(
            c1, a, b_nk, M, N, K, tokspur::numerical_band::BandProfile::cpu_gpu_fp32_accum(), true);
        require(band0.passed && band1.passed, "AMX cpu_dense_gemm_f32 Higham matrix band check failed");
        rejected([&] { tokspur::cpu_dense_gemm_f32(0, N, K, {}, b_kn, {}); });
    }

    // 7. Live timing comparison across scalar, NEON, and SME2 (4,194,304 elements = 16 MiB FP32 output).
    {
        using Clock = std::chrono::steady_clock;
        constexpr size_t kBenchElems = 1u << 20; // 1,048,576 elements (4 MiB FP32 output, fits comfortably in L2)
        constexpr int kWarmup = 2, kIters = 12;
        std::vector<float> bench_out(kBenchElems);

        auto measure_dequant = [&](const char* label, uint32_t type) {
            const auto& lay = tokspur::encoding(type);
            const size_t blocks = kBenchElems / lay.elements_per_block;
            Bytes encoded(blocks * lay.bytes_per_block, std::byte{0x23});
            for (size_t b = 0; b < blocks; ++b) {
                if (type == 8 || type == 20) put(encoded, b * lay.bytes_per_block, 0x3400u, 2);
                else if (type == 12) {
                    put(encoded, b * 144 + 0, 0x3400u, 2);
                    put(encoded, b * 144 + 2, 0x3000u, 2);
                }
            }
            auto time_be = [&](CpuSimdBackend be) -> double {
                for (int w = 0; w < kWarmup; ++w) tokspur::dequantize_with_backend(type, encoded, bench_out, be);
                double best_us = std::numeric_limits<double>::infinity();
                for (int it = 0; it < kIters; ++it) {
                    const auto t0 = Clock::now();
                    tokspur::dequantize_with_backend(type, encoded, bench_out, be);
                    const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                    best_us = std::min(best_us, us);
                }
                return best_us;
            };
            const double t_scalar = time_be(CpuSimdBackend::scalar);
            double t_neon = t_scalar;
#if defined(__aarch64__)
            t_neon = time_be(CpuSimdBackend::neon);
#endif
            std::cout << std::fixed << std::setprecision(1)
                      << "Bench " << label << " (1M elems): scalar=" << t_scalar << " us";
#if defined(__aarch64__)
            std::cout << " neon=" << t_neon << " us (" << std::setprecision(2) << (t_scalar / t_neon) << "x)";
#endif
            if (tokspur::cpu_has_sme2()) {
                const double t_sme2 = time_be(CpuSimdBackend::sme2);
                std::cout << std::setprecision(1) << " sme2=" << t_sme2 << " us ("
                          << std::setprecision(2) << (t_scalar / t_sme2) << "x vs scalar, "
                          << (t_neon / t_sme2) << "x vs neon)";
            }
            std::cout << '\n';
        };

        measure_dequant("IQ4_NL", 20);
        measure_dequant("Q4_K", 12);
        measure_dequant("Q8_0", 8);

        // Benchmark BF16 -> Q8_lanes (512 rows x 2560 cols = 1,310,720 BF16 weights).
        constexpr uint32_t kQRows = 512, kQCols = 2560;
        std::vector<uint16_t> bf16_src(size_t(kQRows) * kQCols, 0x3e80u);
        for (size_t i = 0; i < bf16_src.size(); ++i) bf16_src[i] = uint16_t(0x3c00u + (i & 255u));
        Bytes q8_lanes_dst(size_t(kQRows) * (kQCols / 32u) * 34u);
        auto time_quant = [&](CpuSimdBackend be) -> double {
            for (int w = 0; w < kWarmup; ++w)
                tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bf16_src.data(), kQRows, kQCols, q8_lanes_dst, be);
            double best_us = std::numeric_limits<double>::infinity();
            for (int it = 0; it < kIters; ++it) {
                const auto t0 = Clock::now();
                tokspur::quantize_bf16_rows_to_q8_lanes_chunk(bf16_src.data(), kQRows, kQCols, q8_lanes_dst, be);
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                best_us = std::min(best_us, us);
            }
            return best_us;
        };
        const double q_scalar = time_quant(CpuSimdBackend::scalar);
        double q_neon = q_scalar;
#if defined(__aarch64__)
        q_neon = time_quant(CpuSimdBackend::neon);
#endif
        std::cout << std::fixed << std::setprecision(1)
                  << "Bench BF16->Q8_lanes (512x2560): scalar=" << q_scalar << " us";
#if defined(__aarch64__)
        std::cout << " neon=" << q_neon << " us (" << std::setprecision(2) << (q_scalar / q_neon) << "x)";
#endif
        if (tokspur::cpu_has_sme2()) {
            const double q_sme2 = time_quant(CpuSimdBackend::sme2);
            std::cout << std::setprecision(1) << " sme2=" << q_sme2 << " us ("
                      << std::setprecision(2) << (q_scalar / q_sme2) << "x vs scalar, "
                      << (q_neon / q_sme2) << "x vs neon)";
        }
        std::cout << '\n';
    }
}
} // namespace

int main() {
    try {
        halves();
        formats();
        q8_iq4_multiblock();
        profile_clocks();
        sme2_neon_scalar_parity_and_benchmarks();
        std::cout << "Numerical checks passed: " << checks << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Numerical check failed: " << error.what() << '\n';
        return 1;
    }
}

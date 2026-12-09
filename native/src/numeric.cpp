#include "tokspur/numeric.hpp"
#include "tokspur/gguf.hpp"

#include <array>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <bit>
#include <cmath>

namespace tokspur {
namespace {

uint8_t byte(std::span<const std::byte> data, size_t offset) {
    return std::to_integer<uint8_t>(data[offset]);
}

uint16_t word(std::span<const std::byte> data, size_t offset) {
    return uint16_t(byte(data, offset)) | (uint16_t(byte(data, offset + 1)) << 8);
}

uint32_t dword(std::span<const std::byte> data, size_t offset) {
    return uint32_t(word(data, offset)) | (uint32_t(word(data, offset + 2)) << 16);
}

// In Q4_K/Q5_K, groups A-D use the low six bits of bytes 0-7;
// groups E-H combine four bits in bytes 8-11 with the high two bits above.
uint32_t group_scale(std::span<const std::byte> block, size_t group, bool minimum) {
    const size_t lane = group % 4;
    if (group < 4) return byte(block, 4 + lane + (minimum ? 4 : 0)) & 63;
    const auto packed = byte(block, 12 + lane);
    const auto upper = byte(block, 4 + lane + (minimum ? 4 : 0)) >> 6;
    return ((packed >> (minimum ? 4 : 0)) & 15) | (upper << 4);
}

double value(uint32_t type, std::span<const std::byte> block, size_t index) {
    switch (type) {
        case 0: return std::bit_cast<float>(dword(block, 0));
        case 1: return binary16(word(block, 0));
        case 30: return std::bit_cast<float>(uint32_t(word(block, 0)) << 16);
        case 2: {
            const int code = (byte(block, 2 + index % 16) >> (4 * (index / 16))) & 15;
            return double(binary16(word(block, 0))) * (code - 8);
        }
        case 7: {
            const uint32_t low = (byte(block, 8 + index % 16) >> (4 * (index / 16))) & 15;
            const uint32_t high = (dword(block, 4) >> index) & 1;
            return double(binary16(word(block, 0))) * (low | (high << 4)) + binary16(word(block, 2));
        }
        case 8: return double(binary16(word(block, 0))) * std::bit_cast<int8_t>(byte(block, 2 + index));
        case 12: case 13: {
            const auto low_offset = type == 12 ? 16 : 48;
            uint32_t quant = (byte(block, low_offset + (index / 64) * 32 + index % 32) >> (4 * ((index % 64) / 32))) & 15;
            if (type == 13) quant |= ((byte(block, 16 + index % 32) >> (index / 32)) & 1) << 4;
            return double(binary16(word(block, 0))) * group_scale(block, index / 32, false) * quant -
                   double(binary16(word(block, 2))) * group_scale(block, index / 32, true);
        }
        case 14: {
            const auto within = index % 128;
            const auto section = index / 128;
            const auto low = (byte(block, section * 64 + within % 64) >> (4 * (within / 64))) & 15;
            const auto high = (byte(block, 128 + section * 32 + within % 32) >> (2 * (within / 32))) & 3;
            const auto scale = std::bit_cast<int8_t>(byte(block, 192 + index / 16));
            return double(binary16(word(block, 208))) * scale * (int(low | (high << 4)) - 32);
        }
        case 20: {
            // This is the encoded format's fixed nonlinear value alphabet, not learned weights.
            constexpr std::array<int, 16> alphabet{-127, -104, -83, -65, -49, -35, -22, -10,
                                                   1, 13, 25, 38, 53, 69, 89, 113};
            const auto code = (byte(block, 2 + index % 16) >> (4 * (index / 16))) & 15;
            return double(binary16(word(block, 0))) * alphabet[code];
        }
        default: throw FormatError("no owned numerical decoder for this encoding");
    }
}

void validate(uint32_t type, size_t bytes, size_t elements) {
    if (!can_decode(type)) throw FormatError("no owned numerical decoder for this encoding");
    const auto& layout = encoding(type);
    if (!elements || elements % layout.elements_per_block ||
        checked_mul(elements / layout.elements_per_block, layout.bytes_per_block) != bytes) {
        throw FormatError("quantized input/output size mismatch");
    }
}

#if defined(__aarch64__)
inline void store_scaled_s8x16(const int8x16_t q, const float32x4_t vscale, float* out) {
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
    vst1q_f32(out + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vscale));
    vst1q_f32(out + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo16)),           vscale));
    vst1q_f32(out + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vscale));
    vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi16)),           vscale));
}
#endif

} // namespace

float binary16(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000) << 16;
    uint32_t mantissa = bits & 1023;
    const uint32_t exponent = (bits >> 10) & 31;
    if (exponent == 31) return std::bit_cast<float>(sign | 0x7f800000 | (mantissa << 13));
    if (exponent) return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
    if (!mantissa) return std::bit_cast<float>(sign);
    uint32_t normalized_exponent = 113;
    while (!(mantissa & 1024)) { mantissa <<= 1; --normalized_exponent; }
    return std::bit_cast<float>(sign | (normalized_exponent << 23) | ((mantissa & 1023) << 13));
}

bool can_decode(uint32_t type) {
    return type == 0 || type == 1 || type == 2 || type == 7 || type == 8 || type == 12 || type == 13 || type == 14 || type == 20 || type == 30;
}

void dequantize(uint32_t type, std::span<const std::byte> bytes, std::span<float> output) {
    validate(type, bytes.size(), output.size());
    if (type == 2) {
        // Exact 0-ULP proof: FP16 scale has <= 11 significand bits and (code - 8) in [-8, 7]
        // has <= 4 magnitude bits, so their product uses <= 15 <= 24 FP32 significand bits.
        const size_t blocks = output.size() / 32;
        const auto* src = reinterpret_cast<const uint8_t*>(bytes.data());
        float* dst = output.data();
#if defined(__aarch64__)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0fu);
        const int8x16_t offset8 = vdupq_n_s8(8);
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 18;
            const uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float32x4_t vscale = vdupq_n_f32(binary16(d_bits));
            const uint8x16_t packed = vld1q_u8(bp + 2);
            float* out_b = dst + b * 32;
            store_scaled_s8x16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), offset8), vscale, out_b);
            store_scaled_s8x16(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset8), vscale, out_b + 16);
        }
#else
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 18;
            const uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float scale = binary16(d_bits);
            const uint8_t* qs = bp + 2;
            float* out_b = dst + b * 32;
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t packed = qs[i];
                out_b[i] = scale * float(int(packed & 15u) - 8);
                out_b[i + 16] = scale * float(int(packed >> 4u) - 8);
            }
        }
#endif
        return;
    }
#if defined(__aarch64__)
    if (type == 14) {
        // Exact 0-ULP proof: FP16 d (<= 11 bits) * int8 scale (<= 7 bits) uses <= 18 bits,
        // and * (code - 32) in [-32, 31] (<= 6 bits) uses <= 24 <= 24 FP32 significand bits.
        const size_t blocks = output.size() / 256;
        const auto* src = reinterpret_cast<const uint8_t*>(bytes.data());
        float* dst = output.data();
        const uint8x16_t mask_lo4 = vdupq_n_u8(0x0fu);
        const uint8x16_t mask_lo2 = vdupq_n_u8(0x03u);
        const int8x16_t offset32 = vdupq_n_s8(32);
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 210;
            const uint16_t d_bits = uint16_t(bp[208]) | (uint16_t(bp[209]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float d = binary16(d_bits);
            const auto* sc = reinterpret_cast<const int8_t*>(bp + 192);
            for (size_t sec = 0; sec < 2; ++sec) {
                const uint8_t* ql = bp + sec * 64;
                const uint8_t* qh = bp + 128 + sec * 32;
                const int8_t* sc_s = sc + sec * 8;
                float* out_s = dst + b * 256 + sec * 128;

                const uint8x16_t ql0_lo = vld1q_u8(ql + 0);
                const uint8x16_t ql0_hi = vld1q_u8(ql + 16);
                const uint8x16_t ql1_lo = vld1q_u8(ql + 32);
                const uint8x16_t ql1_hi = vld1q_u8(ql + 48);
                const uint8x16_t qh_lo  = vld1q_u8(qh + 0);
                const uint8x16_t qh_hi  = vld1q_u8(qh + 16);

                auto unpack_store = [&](uint8x16_t lo_nib, uint8x16_t hi_2b, int8_t s, float* out_p) {
                    const uint8x16_t u6 = vorrq_u8(lo_nib, vshlq_n_u8(hi_2b, 4));
                    const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(u6), offset32);
                    store_scaled_s8x16(q, vdupq_n_f32(d * float(s)), out_p);
                };

                unpack_store(vandq_u8(ql0_lo, mask_lo4), vandq_u8(qh_lo, mask_lo2), sc_s[0], out_s + 0);
                unpack_store(vandq_u8(ql0_hi, mask_lo4), vandq_u8(qh_hi, mask_lo2), sc_s[1], out_s + 16);
                unpack_store(vandq_u8(ql1_lo, mask_lo4), vandq_u8(vshrq_n_u8(qh_lo, 2), mask_lo2), sc_s[2], out_s + 32);
                unpack_store(vandq_u8(ql1_hi, mask_lo4), vandq_u8(vshrq_n_u8(qh_hi, 2), mask_lo2), sc_s[3], out_s + 48);
                unpack_store(vshrq_n_u8(ql0_lo, 4), vandq_u8(vshrq_n_u8(qh_lo, 4), mask_lo2), sc_s[4], out_s + 64);
                unpack_store(vshrq_n_u8(ql0_hi, 4), vandq_u8(vshrq_n_u8(qh_hi, 4), mask_lo2), sc_s[5], out_s + 80);
                unpack_store(vshrq_n_u8(ql1_lo, 4), vshrq_n_u8(qh_lo, 6), sc_s[6], out_s + 96);
                unpack_store(vshrq_n_u8(ql1_hi, 4), vshrq_n_u8(qh_hi, 6), sc_s[7], out_s + 112);
            }
        }
        return;
    }
#endif
    if (type == 8) {
        // Exact 0-ULP proof: FP16 scale has 11 significand bits (exp >= -24) and int8 has <= 7
        // magnitude bits, so their exact product uses <= 18 <= 24 FP32 significand bits with zero rounding.
        const size_t blocks = output.size() / 32;
        const auto* src = reinterpret_cast<const uint8_t*>(bytes.data());
        float* dst = output.data();
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 34;
            const uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float scale = binary16(d_bits);
            const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
            float* out_b = dst + b * 32;
#if defined(__aarch64__)
            const float32x4_t vscale = vdupq_n_f32(scale);
            store_scaled_s8x16(vld1q_s8(qs), vscale, out_b);
            store_scaled_s8x16(vld1q_s8(qs + 16), vscale, out_b + 16);
#else
            for (size_t i = 0; i < 32; ++i) out_b[i] = scale * static_cast<float>(qs[i]);
#endif
        }
        return;
    }
    if (type == 20) {
        const size_t blocks = output.size() / 32;
        const auto* src = reinterpret_cast<const uint8_t*>(bytes.data());
        float* dst = output.data();
#if defined(__aarch64__)
        alignas(16) static constexpr int8_t kIq4NlLut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113
        };
        const int8x16_t lut = vld1q_s8(kIq4NlLut);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0fu);
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 18;
            const uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float32x4_t vscale = vdupq_n_f32(binary16(d_bits));
            const uint8x16_t packed = vld1q_u8(bp + 2);
            float* out_b = dst + b * 32;
            store_scaled_s8x16(vqtbl1q_s8(lut, vandq_u8(packed, mask_lo)), vscale, out_b);
            store_scaled_s8x16(vqtbl1q_s8(lut, vshrq_n_u8(packed, 4)), vscale, out_b + 16);
        }
#else
        constexpr std::array<float, 16> alphabet{-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                                                 1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 18;
            const uint16_t d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
            const float scale = binary16(d_bits);
            const uint8_t* qs = bp + 2;
            float* out_b = dst + b * 32;
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t packed = qs[i];
                out_b[i] = scale * alphabet[packed & 15u];
                out_b[i + 16] = scale * alphabet[packed >> 4u];
            }
        }
#endif
        return;
    }
    const auto& layout = encoding(type);
    for (size_t start = 0; start < output.size(); start += layout.elements_per_block) {
        const auto block = bytes.subspan((start / layout.elements_per_block) * layout.bytes_per_block, layout.bytes_per_block);
        for (uint32_t i = 0; i < layout.elements_per_block; ++i) {
            const auto decoded = value(type, block, i);
            if (!std::isfinite(decoded)) throw FormatError("nonfinite model weight");
            const float rounded = static_cast<float>(decoded);
            if (!std::isfinite(rounded)) throw FormatError("model weight exceeds FP32 range");
            output[start + i] = rounded;
        }
    }
}

template<class Scalar>
static std::vector<double> reference_gemv_impl(uint32_t type, std::span<const std::byte> matrix,
                                               uint32_t columns, uint32_t rows, std::span<const Scalar> input) {
    if (!rows || columns != input.size()) throw FormatError("GEMV shape mismatch");
    validate(type, matrix.size(), checked_mul(columns, rows));
    const auto& layout = encoding(type);
    if (columns % layout.elements_per_block) throw FormatError("GEMV row is not block-aligned");
    for (const auto x : input) if (!std::isfinite(x)) throw FormatError("nonfinite GEMV input");
    std::vector<double> output(rows, 0);
    const size_t blocks_per_row = columns / layout.elements_per_block;
    for (uint32_t row = 0; row < rows; ++row) {
        double sum = 0;
        for (size_t group = 0; group < blocks_per_row; ++group) {
            const auto block = matrix.subspan((row * blocks_per_row + group) * layout.bytes_per_block, layout.bytes_per_block);
            for (uint32_t i = 0; i < layout.elements_per_block; ++i) {
                const double weight = value(type, block, i);
                if (!std::isfinite(weight)) throw FormatError("nonfinite model weight");
                sum += weight * input[group * layout.elements_per_block + i];
            }
        }
        if (!std::isfinite(sum)) throw FormatError("nonfinite GEMV reference result");
        output[row] = sum;
    }
    return output;
}

std::vector<double> reference_gemv(uint32_t type, std::span<const std::byte> matrix,
                                  uint32_t columns, uint32_t rows, std::span<const float> input) {
    return reference_gemv_impl(type, matrix, columns, rows, input);
}

std::vector<double> reference_gemv_doubleinput(uint32_t type, std::span<const std::byte> matrix,
                                             uint32_t columns, uint32_t rows, std::span<const double> input) {
    return reference_gemv_impl(type, matrix, columns, rows, input);
}

} // namespace tokspur

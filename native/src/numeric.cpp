#include "tokspur/numeric.hpp"
#include "tokspur/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__APPLE__)
#include <arm_sme.h>
#endif
#if defined(__APPLE__) && defined(TOKSPUR_HAS_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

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

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8u);
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

inline uint16_t f32_to_f16_bits_rne(float v) noexcept {
#if defined(__aarch64__) || defined(__FLT16_MAX__)
    const _Float16 h = static_cast<_Float16>(v);
    return std::bit_cast<uint16_t>(h);
#else
    const uint32_t f = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (f >> 16u) & 0x8000u;
    const uint32_t abs_f = f & 0x7fffffffu;
    if (abs_f >= 0x7f800000u) {
        return uint16_t(sign | 0x7c00u | ((abs_f > 0x7f800000u) ? 0x0200u : 0u));
    }
    if (abs_f >= 0x477fe000u) {
        if (abs_f > 0x477fefffu || (abs_f == 0x477fefffu)) return uint16_t(sign | 0x7c00u);
    }
    if (abs_f < 0x33000000u) return uint16_t(sign);
    if (abs_f < 0x38800000u) {
        const uint32_t exp = abs_f >> 23u;
        const uint32_t shift = 126u - exp;
        const uint32_t mant = 0x00800000u | (abs_f & 0x007fffffu);
        const uint32_t half_bit = 1u << (12u + shift);
        const uint32_t mask = (half_bit << 1u) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t q = mant >> (13u + shift);
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return uint16_t(sign | q);
    }
    const uint32_t exp16 = ((abs_f >> 23u) - 112u) << 10u;
    const uint32_t mant = abs_f & 0x007fffffu;
    uint32_t q = exp16 | (mant >> 13u);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    return uint16_t(sign | q);
#endif
}

inline void unpack_q4k_scales_mins(const uint8_t* bp, uint32_t sc[8], uint32_t m[8]) noexcept {
    for (uint32_t g = 0; g < 4u; ++g) {
        sc[g] = bp[4u + g] & 63u;
        m[g]  = bp[8u + g] & 63u;
    }
    for (uint32_t lane = 0; lane < 4u; ++lane) {
        const uint32_t packed = bp[12u + lane];
        sc[4u + lane] = (packed & 15u) | ((uint32_t(bp[4u + lane]) >> 6u) << 4u);
        m[4u + lane]  = (packed >> 4u) | ((uint32_t(bp[8u + lane]) >> 6u) << 4u);
    }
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

CpuSimdBackend resolve_backend(CpuSimdBackend requested) {
    if (requested == CpuSimdBackend::auto_detect) {
        if (cpu_has_sme2()) return CpuSimdBackend::sme2;
#if defined(__aarch64__)
        return CpuSimdBackend::neon;
#else
        return CpuSimdBackend::scalar;
#endif
    }
    if (requested == CpuSimdBackend::sme2) {
        if (!cpu_has_sme2()) throw FormatError("SME2 backend requested on host without FEAT_SME2");
        return CpuSimdBackend::sme2;
    }
    if (requested == CpuSimdBackend::neon) {
#if defined(__aarch64__)
        return CpuSimdBackend::neon;
#else
        throw FormatError("NEON backend requested on non-AArch64 host");
#endif
    }
    return CpuSimdBackend::scalar;
}

void decode_scalar_rows(uint32_t type, size_t row_bytes, size_t row_width, std::span<const DequantizeRowSlice> rows) {
    const auto& layout = encoding(type);
    for (const auto& slice : rows) {
        std::span<const std::byte> bytes(slice.src, row_bytes);
        float* output = slice.dst;
        for (size_t start = 0; start < row_width; start += layout.elements_per_block) {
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
}

#if defined(__aarch64__)
inline void store_scaled_s8x16(const int8x16_t q, const float32x4_t vscale, float* out) noexcept {
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
    vst1q_f32(out + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vscale));
    vst1q_f32(out + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo16)),           vscale));
    vst1q_f32(out + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vscale));
    vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi16)),           vscale));
}

inline void store_fma_u8x16(const uint8x16_t q, float d_sc, float neg_dm_m, float* out) noexcept {
    const float32x4_t vbase = vdupq_n_f32(neg_dm_m);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q));
    vst1q_f32(out + 0,  vfmaq_n_f32(vbase, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  d_sc));
    vst1q_f32(out + 4,  vfmaq_n_f32(vbase, vcvtq_f32_u32(vmovl_high_u16(lo16)),           d_sc));
    vst1q_f32(out + 8,  vfmaq_n_f32(vbase, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  d_sc));
    vst1q_f32(out + 12, vfmaq_n_f32(vbase, vcvtq_f32_u32(vmovl_high_u16(hi16)),           d_sc));
}

void decode_neon_rows(uint32_t type, size_t row_bytes, size_t row_width, std::span<const DequantizeRowSlice> rows) {
    if (type == 0) {
        const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint32_t*>(slice.src);
            auto* dst = reinterpret_cast<uint32_t*>(slice.dst);
            size_t i = 0;
            for (; i + 16 <= row_width; i += 16) {
                const uint32x4_t v0 = vld1q_u32(src + i + 0);
                const uint32x4_t v1 = vld1q_u32(src + i + 4);
                const uint32x4_t v2 = vld1q_u32(src + i + 8);
                const uint32x4_t v3 = vld1q_u32(src + i + 12);
                const uint32x4_t b01 = vorrq_u32(vceqq_u32(vandq_u32(v0, exp_mask), exp_mask),
                                                 vceqq_u32(vandq_u32(v1, exp_mask), exp_mask));
                const uint32x4_t b23 = vorrq_u32(vceqq_u32(vandq_u32(v2, exp_mask), exp_mask),
                                                 vceqq_u32(vandq_u32(v3, exp_mask), exp_mask));
                if (vmaxvq_u32(vorrq_u32(b01, b23)) != 0u) [[unlikely]] {
                    throw FormatError("nonfinite model weight");
                }
                vst1q_u32(dst + i + 0, v0);
                vst1q_u32(dst + i + 4, v1);
                vst1q_u32(dst + i + 8, v2);
                vst1q_u32(dst + i + 12, v3);
            }
            for (; i < row_width; ++i) {
                const uint32_t bits = load_u32_le(reinterpret_cast<const uint8_t*>(src + i));
                if ((bits & 0x7f800000u) == 0x7f800000u) throw FormatError("nonfinite model weight");
                dst[i] = bits;
            }
        }
        return;
    }
    if (type == 1) {
        const uint16x8_t exp_mask = vdupq_n_u16(0x7c00u);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint16_t*>(slice.src);
            float* dst = slice.dst;
            size_t i = 0;
            for (; i + 16 <= row_width; i += 16) {
                const uint16x8_t h0 = vld1q_u16(src + i + 0);
                const uint16x8_t h1 = vld1q_u16(src + i + 8);
                const uint16x8_t bad = vorrq_u16(vceqq_u16(vandq_u16(h0, exp_mask), exp_mask),
                                                 vceqq_u16(vandq_u16(h1, exp_mask), exp_mask));
                if (vmaxvq_u16(bad) != 0u) [[unlikely]] {
                    throw FormatError("nonfinite model weight");
                }
                const float16x8_t f0 = vreinterpretq_f16_u16(h0);
                const float16x8_t f1 = vreinterpretq_f16_u16(h1);
                vst1q_f32(dst + i + 0,  vcvt_f32_f16(vget_low_f16(f0)));
                vst1q_f32(dst + i + 4,  vcvt_high_f32_f16(f0));
                vst1q_f32(dst + i + 8,  vcvt_f32_f16(vget_low_f16(f1)));
                vst1q_f32(dst + i + 12, vcvt_high_f32_f16(f1));
            }
            for (; i < row_width; ++i) {
                const uint16_t bits = load_u16_le(reinterpret_cast<const uint8_t*>(src + i));
                if ((bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
                dst[i] = binary16(bits);
            }
        }
        return;
    }
    if (type == 30) {
        const uint16x8_t exp_mask = vdupq_n_u16(0x7f80u);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint16_t*>(slice.src);
            float* dst = slice.dst;
            size_t i = 0;
            for (; i + 16 <= row_width; i += 16) {
                const uint16x8_t h0 = vld1q_u16(src + i + 0);
                const uint16x8_t h1 = vld1q_u16(src + i + 8);
                const uint16x8_t bad = vorrq_u16(vceqq_u16(vandq_u16(h0, exp_mask), exp_mask),
                                                 vceqq_u16(vandq_u16(h1, exp_mask), exp_mask));
                if (vmaxvq_u16(bad) != 0u) [[unlikely]] {
                    throw FormatError("nonfinite model weight");
                }
                vst1q_f32(dst + i + 0,  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16)));
                vst1q_f32(dst + i + 4,  vreinterpretq_f32_u32(vshll_high_n_u16(h0, 16)));
                vst1q_f32(dst + i + 8,  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16)));
                vst1q_f32(dst + i + 12, vreinterpretq_f32_u32(vshll_high_n_u16(h1, 16)));
            }
            for (; i < row_width; ++i) {
                const uint16_t bits = load_u16_le(reinterpret_cast<const uint8_t*>(src + i));
                if ((bits & 0x7f80u) == 0x7f80u) throw FormatError("nonfinite model weight");
                dst[i] = std::bit_cast<float>(uint32_t(bits) << 16u);
            }
        }
        return;
    }
    if (type == 2) {
        // Exact 0-ULP proof: FP16 scale has <= 11 significand bits and (code - 8) in [-8, 7]
        // has <= 4 magnitude bits, so their product uses <= 15 <= 24 FP32 significand bits.
        const size_t blocks = row_width / 32;
        const uint8x16_t mask_lo = vdupq_n_u8(0x0fu);
        const int8x16_t offset8 = vdupq_n_s8(8);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint8_t*>(slice.src);
            float* dst = slice.dst;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 18;
                const uint16_t d_bits = load_u16_le(bp);
                if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
                const float32x4_t vscale = vdupq_n_f32(binary16(d_bits));
                const uint8x16_t packed = vld1q_u8(bp + 2);
                float* out_b = dst + b * 32;
                store_scaled_s8x16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), offset8), vscale, out_b);
                store_scaled_s8x16(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset8), vscale, out_b + 16);
            }
        }
        return;
    }
    if (type == 8) {
        // Exact 0-ULP proof: FP16 scale has 11 significand bits (exp >= -24) and int8 has <= 7
        // magnitude bits, so their exact product uses <= 18 <= 24 FP32 significand bits with zero rounding.
        const size_t blocks = row_width / 32;
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint8_t*>(slice.src);
            float* dst = slice.dst;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 34;
                const uint16_t d_bits = load_u16_le(bp);
                if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
                const float32x4_t vscale = vdupq_n_f32(binary16(d_bits));
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* out_b = dst + b * 32;
                store_scaled_s8x16(vld1q_s8(qs), vscale, out_b);
                store_scaled_s8x16(vld1q_s8(qs + 16), vscale, out_b + 16);
            }
        }
        return;
    }
    if (type == 12) {
        // Exact 0-ULP proof: d_sc = float(double(d)*sc) (<= 17 bits) and dm_m = float(double(dmin)*m)
        // (<= 17 bits) are exact in FP32, and hardware FMA fmaf(q, d_sc, -dm_m) computes the single-rounded
        // value matching float(double(d)*sc*q - double(dmin)*m) bit-for-bit including signed zero.
        const size_t blocks = row_width / 256;
        const uint8x16_t mask_lo = vdupq_n_u8(0x0fu);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint8_t*>(slice.src);
            float* dst = slice.dst;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 144;
                const uint16_t d_bits = load_u16_le(bp);
                const uint16_t dmin_bits = load_u16_le(bp + 2);
                if ((d_bits & 0x7c00u) == 0x7c00u || (dmin_bits & 0x7c00u) == 0x7c00u) {
                    throw FormatError("nonfinite model weight");
                }
                const double d = double(binary16(d_bits));
                const double dmin = double(binary16(dmin_bits));
                uint32_t sc[8], m[8];
                unpack_q4k_scales_mins(bp, sc, m);
                float* out_b = dst + b * 256;
                for (uint32_t pair = 0; pair < 4u; ++pair) {
                    const uint32_t g_lo = pair * 2u;
                    const uint32_t g_hi = g_lo + 1u;
                    const float d_sc_lo = static_cast<float>(d * double(sc[g_lo]));
                    const float neg_dm_lo = -static_cast<float>(dmin * double(m[g_lo]));
                    const float d_sc_hi = static_cast<float>(d * double(sc[g_hi]));
                    const float neg_dm_hi = -static_cast<float>(dmin * double(m[g_hi]));

                    const uint8_t* qs = bp + 16u + pair * 32u;
                    const uint8x16_t p0 = vld1q_u8(qs + 0);
                    const uint8x16_t p1 = vld1q_u8(qs + 16);

                    float* out_p = out_b + pair * 64u;
                    store_fma_u8x16(vandq_u8(p0, mask_lo), d_sc_lo, neg_dm_lo, out_p + 0);
                    store_fma_u8x16(vandq_u8(p1, mask_lo), d_sc_lo, neg_dm_lo, out_p + 16);
                    store_fma_u8x16(vshrq_n_u8(p0, 4), d_sc_hi, neg_dm_hi, out_p + 32);
                    store_fma_u8x16(vshrq_n_u8(p1, 4), d_sc_hi, neg_dm_hi, out_p + 48);
                }
            }
        }
        return;
    }
    if (type == 14) {
        // Exact 0-ULP proof: FP16 d (<= 11 bits) * int8 scale (<= 7 bits) uses <= 18 bits,
        // and * (code - 32) in [-32, 31] (<= 6 bits) uses <= 24 <= 24 FP32 significand bits.
        const size_t blocks = row_width / 256;
        const uint8x16_t mask_lo4 = vdupq_n_u8(0x0fu);
        const uint8x16_t mask_lo2 = vdupq_n_u8(0x03u);
        const int8x16_t offset32 = vdupq_n_s8(32);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint8_t*>(slice.src);
            float* dst = slice.dst;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 210;
                const uint16_t d_bits = load_u16_le(bp + 208);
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
        }
        return;
    }
    if (type == 20) {
        alignas(16) static constexpr int8_t kIq4NlLut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113
        };
        const size_t blocks = row_width / 32;
        const int8x16_t lut = vld1q_s8(kIq4NlLut);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0fu);
        for (const auto& slice : rows) {
            const auto* src = reinterpret_cast<const uint8_t*>(slice.src);
            float* dst = slice.dst;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 18;
                const uint16_t d_bits = load_u16_le(bp);
                if ((d_bits & 0x7c00u) == 0x7c00u) throw FormatError("nonfinite model weight");
                const float32x4_t vscale = vdupq_n_f32(binary16(d_bits));
                const uint8x16_t packed = vld1q_u8(bp + 2);
                float* out_b = dst + b * 32;
                store_scaled_s8x16(vqtbl1q_s8(lut, vandq_u8(packed, mask_lo)), vscale, out_b);
                store_scaled_s8x16(vqtbl1q_s8(lut, vshrq_n_u8(packed, 4)), vscale, out_b + 16);
            }
        }
        return;
    }
    decode_scalar_rows(type, row_bytes, row_width, rows);
}
#endif // defined(__aarch64__)

} // namespace
} // namespace tokspur

#if defined(__aarch64__) && defined(__APPLE__)

alignas(64) static constexpr float kIq4NlLutF32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

alignas(64) static constexpr float kLinearNibbleLutF32[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f
};

[[maybe_unused]] static inline uint16_t sme2_load_u16_le(const uint8_t* p) noexcept {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8u);
}

static inline uint16_t sme2_f32_to_f16_bits_rne(float v) noexcept {
    const _Float16 h = static_cast<_Float16>(v);
    return std::bit_cast<uint16_t>(h);
}

alignas(64) static constexpr uint16_t kIq4NlScaleIdxU16[32] = {
    0, 64, 9, 64, 18, 64, 27, 64,
    0, 64, 9, 64, 18, 64, 27, 64,
    0, 64, 9, 64, 18, 64, 27, 64,
    0, 64, 9, 64, 18, 64, 27, 64
};

alignas(64) static constexpr uint8_t kIq4NlNibbleIdxU8[64] = {
     2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71
};

alignas(64) static constexpr uint16_t kQ8_0ScaleIdxU16[32] = {
    0, 128, 17, 128, 34, 128, 51, 128,
    0, 128, 17, 128, 34, 128, 51, 128,
    0, 128, 17, 128, 34, 128, 51, 128,
    0, 128, 17, 128, 34, 128, 51, 128
};

alignas(64) static constexpr uint8_t kQ4kScLoIdxU8[64] = {
     4, 255, 255, 255, 255, 255, 255, 255,
     5, 255, 255, 255, 255, 255, 255, 255,
     6, 255, 255, 255, 255, 255, 255, 255,
     7, 255, 255, 255, 255, 255, 255, 255,
    12, 255, 255, 255, 255, 255, 255, 255,
    13, 255, 255, 255, 255, 255, 255, 255,
    14, 255, 255, 255, 255, 255, 255, 255,
    15, 255, 255, 255, 255, 255, 255, 255
};

alignas(64) static constexpr uint8_t kQ4kScHiIdxU8[64] = {
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
      4, 255, 255, 255, 255, 255, 255, 255,
      5, 255, 255, 255, 255, 255, 255, 255,
      6, 255, 255, 255, 255, 255, 255, 255,
      7, 255, 255, 255, 255, 255, 255, 255
};

alignas(64) static constexpr uint8_t kQ4kMLoIdxU8[64] = {
     8, 255, 255, 255, 255, 255, 255, 255,
     9, 255, 255, 255, 255, 255, 255, 255,
    10, 255, 255, 255, 255, 255, 255, 255,
    11, 255, 255, 255, 255, 255, 255, 255,
    12, 255, 255, 255, 255, 255, 255, 255,
    13, 255, 255, 255, 255, 255, 255, 255,
    14, 255, 255, 255, 255, 255, 255, 255,
    15, 255, 255, 255, 255, 255, 255, 255
};

alignas(64) static constexpr uint8_t kQ4kMHiIdxU8[64] = {
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
      8, 255, 255, 255, 255, 255, 255, 255,
      9, 255, 255, 255, 255, 255, 255, 255,
     10, 255, 255, 255, 255, 255, 255, 255,
     11, 255, 255, 255, 255, 255, 255, 255
};

alignas(64) static constexpr uint64_t kQ4kMask63_15U64[8] = {
    63u, 63u, 63u, 63u, 15u, 15u, 15u, 15u
};

alignas(64) static constexpr uint64_t kQ4kShift0_4U64[8] = {
    0u, 0u, 0u, 0u, 4u, 4u, 4u, 4u
};

__attribute__((target("sme2"))) __arm_locally_streaming
static bool sme2_decode_f32_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    const size_t vl = svcntw();
    const svbool_t pf = svptrue_b32();
    svuint32_t max_exp = svdup_u32(0);
    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint32_t*>(rows[r].src);
        auto* dst = reinterpret_cast<uint32_t*>(rows[r].dst);
        size_t i = 0;
        for (; i + vl <= row_width; i += vl) {
            const svuint32_t v = svld1_u32(pf, src + i);
            max_exp = svmax_u32_x(pf, max_exp, svand_n_u32_x(pf, v, 0x7f800000u));
            svst1_u32(pf, dst + i, v);
        }
        if (i < row_width) {
            const svbool_t pt = svwhilelt_b32(static_cast<uint64_t>(i), static_cast<uint64_t>(row_width));
            const svuint32_t v = svld1_u32(pt, src + i);
            max_exp = svmax_u32_m(pt, max_exp, svand_n_u32_z(pt, v, 0x7f800000u));
            svst1_u32(pt, dst + i, v);
        }
    }
    return svmaxv_u32(pf, max_exp) < 0x7f800000u;
}

__attribute__((target("sme2"))) __arm_locally_streaming
static bool sme2_decode_bf16_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    const size_t vl16 = svcnth();
    const size_t vl32 = svcntw();
    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();
    const svuint16_t zero16 = svdup_u16(0);
    svuint16_t max_exp = svdup_u16(0);
    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint16_t*>(rows[r].src);
        auto* dst = reinterpret_cast<uint32_t*>(rows[r].dst);
        size_t i = 0;
        for (; i + vl16 <= row_width; i += vl16) {
            const svuint16_t h = svld1_u16(p16, src + i);
            max_exp = svmax_u16_x(p16, max_exp, svand_n_u16_x(p16, h, 0x7f80u));
            const svuint32_t lo = svreinterpret_u32_u16(svzip1_u16(zero16, h));
            const svuint32_t hi = svreinterpret_u32_u16(svzip2_u16(zero16, h));
            svst1_u32(p32, dst + i, lo);
            svst1_u32(p32, dst + i + vl32, hi);
        }
        for (; i < row_width; ++i) {
            const uint16_t bits = src[i];
            if ((bits & 0x7f80u) == 0x7f80u) [[unlikely]] return false;
            dst[i] = uint32_t(bits) << 16u;
        }
    }
    return svmaxv_u16(p16, max_exp) < 0x7f80u;
}

__attribute__((target("sme2"))) __arm_locally_streaming
static bool sme2_decode_f16_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    const size_t vl16 = svcnth();
    const size_t vl32 = svcntw();
    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();
    svuint16_t max_exp = svdup_u16(0);
    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint16_t*>(rows[r].src);
        float* dst = rows[r].dst;
        size_t i = 0;
        for (; i + vl16 <= row_width; i += vl16) {
            const svuint16_t h = svld1_u16(p16, src + i);
            max_exp = svmax_u16_x(p16, max_exp, svand_n_u16_x(p16, h, 0x7c00u));
            const svfloat32_t lo = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpklo_u32(h)));
            const svfloat32_t hi = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpkhi_u32(h)));
            svst1_f32(p32, dst + i, lo);
            svst1_f32(p32, dst + i + vl32, hi);
        }
        if (i < row_width) {
            const svbool_t pt16 = svwhilelt_b16(static_cast<uint64_t>(i), static_cast<uint64_t>(row_width));
            const svuint16_t h = svld1_u16(pt16, src + i);
            max_exp = svmax_u16_m(pt16, max_exp, svand_n_u16_z(pt16, h, 0x7c00u));
            const svbool_t pt_lo = svwhilelt_b32(static_cast<uint64_t>(i), static_cast<uint64_t>(row_width));
            svst1_f32(pt_lo, dst + i, svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpklo_u32(h))));
            if (i + vl32 < row_width) {
                const svbool_t pt_hi = svwhilelt_b32(static_cast<uint64_t>(i + vl32), static_cast<uint64_t>(row_width));
                svst1_f32(pt_hi, dst + i + vl32, svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpkhi_u32(h))));
            }
        }
    }
    return svmaxv_u16(p16, max_exp) < 0x7c00u;
}

__attribute__((target("sme2"))) __arm_locally_streaming
static bool sme2_decode_q8_0_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    const size_t blocks = row_width / 32;
    const svbool_t p16_u16 = svptrue_b16();
    const svbool_t p1_u16 = svwhilelt_b16(0u, 1u);
    const svbool_t pf = svptrue_b32();
    const svuint16_t v_scale_idx = svld1_u16(p16_u16, kQ8_0ScaleIdxU16);
    svuint16_t max_exp = svdup_u16(0);

    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint8_t*>(rows[r].src);
        float* dst = rows[r].dst;
        size_t b = 0;
        for (; b + 4 <= blocks; b += 4) {
            const uint8_t* bp0 = src + b * 34;
            const svuint16_t v0_u16 = svreinterpret_u16_u8(svld1_u8(svptrue_b8(), bp0));
            const svuint16_t v1_u16 = svreinterpret_u16_u8(svld1_u8(svptrue_b8(), bp0 + 64));
            const svuint16_t d_u16 = svtbl2_u16(svcreate2_u16(v0_u16, v1_u16), v_scale_idx);
            max_exp = svmax_u16_x(p16_u16, max_exp, svand_n_u16_x(p16_u16, d_u16, 0x7c00u));
            const svfloat32_t sc = svcvt_f32_f16_x(pf, svreinterpret_f16_u16(d_u16));

            const auto* q0 = reinterpret_cast<const int8_t*>(bp0 + 2);
            const auto* q1 = reinterpret_cast<const int8_t*>(bp0 + 36);
            const auto* q2 = reinterpret_cast<const int8_t*>(bp0 + 70);
            const auto* q3 = reinterpret_cast<const int8_t*>(bp0 + 104);
            float* out = dst + b * 32;
            svst1_f32(pf, out + 0,   svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q0)),      sc, 0));
            svst1_f32(pf, out + 16,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q0 + 16)), sc, 0));
            svst1_f32(pf, out + 32,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q1)),      sc, 1));
            svst1_f32(pf, out + 48,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q1 + 16)), sc, 1));
            svst1_f32(pf, out + 64,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q2)),      sc, 2));
            svst1_f32(pf, out + 80,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q2 + 16)), sc, 2));
            svst1_f32(pf, out + 96,  svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q3)),      sc, 3));
            svst1_f32(pf, out + 112, svmul_lane_f32(svcvt_f32_s32_x(pf, svld1sb_s32(pf, q3 + 16)), sc, 3));
        }
        for (; b < blocks; ++b) {
            const uint8_t* bp = src + b * 34;
            const svuint16_t d_load = svreinterpret_u16_u8(svld1_u8(svwhilelt_b8(0u, 2u), bp));
            max_exp = svmax_u16_m(p1_u16, max_exp, svand_n_u16_z(p1_u16, d_load, 0x7c00u));
            const svfloat32_t sc = svcvt_f32_f16_x(pf, svreinterpret_f16_u16(svdup_lane_u16(d_load, 0)));
            const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
            float* out_b = dst + b * 32;
            svst1_f32(pf, out_b,      svmul_f32_x(pf, svcvt_f32_s32_x(pf, svld1sb_s32(pf, qs)),      sc));
            svst1_f32(pf, out_b + 16, svmul_f32_x(pf, svcvt_f32_s32_x(pf, svld1sb_s32(pf, qs + 16)), sc));
        }
    }
    return svmaxv_u16(p16_u16, max_exp) < 0x7c00u;
}

__attribute__((target("sme2"))) __arm_locally_streaming __arm_new("zt0")
static bool sme2_decode_iq4_nl_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    svldr_zt(0, kIq4NlLutF32);
    const size_t blocks = row_width / 32;
    const svbool_t p64_b8 = svptrue_b8();
    const svbool_t p8_b8 = svwhilelt_b8(0u, 8u);
    const svbool_t p16_b8 = svwhilelt_b8(0u, 16u);
    const svbool_t p2_b8 = svwhilelt_b8(0u, 2u);
    const svbool_t p16_u16 = svptrue_b16();
    const svbool_t p1_u16 = svwhilelt_b16(0u, 1u);
    const svbool_t pf = svptrue_b32();
    const svuint16_t v_scale_idx = svld1_u16(p16_u16, kIq4NlScaleIdxU16);
    const svuint8_t v_nib_idx = svld1_u8(p64_b8, kIq4NlNibbleIdxU8);
    svuint16_t max_exp = svdup_u16(0);

    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint8_t*>(rows[r].src);
        float* dst = rows[r].dst;
        size_t b = 0;
        for (; b + 4 <= blocks; b += 4) {
            const uint8_t* bp0 = src + b * 18;
            const svuint8_t v0 = svld1_u8(p64_b8, bp0);
            const svuint8_t v1 = svld1_u8(p8_b8, bp0 + 64);

            const svuint16_t d_u16 = svtbl_u16(svreinterpret_u16_u8(v0), v_scale_idx);
            max_exp = svmax_u16_x(p16_u16, max_exp, svand_n_u16_x(p16_u16, d_u16, 0x7c00u));
            const svfloat32_t sc = svcvt_f32_f16_x(pf, svreinterpret_f16_u16(d_u16));

            const svuint8_t zn = svtbl2_u8(svcreate2_u8(v0, v1), v_nib_idx);
            const svfloat32x2_t lut0 = svluti4_lane_zt_f32_x2(0, zn, 0);
            const svfloat32x2_t lut1 = svluti4_lane_zt_f32_x2(0, zn, 1);
            const svfloat32x2_t lut2 = svluti4_lane_zt_f32_x2(0, zn, 2);
            const svfloat32x2_t lut3 = svluti4_lane_zt_f32_x2(0, zn, 3);

            const svfloat32_t lo0 = svuzp1_f32(svget2_f32(lut0, 0), svget2_f32(lut0, 1));
            const svfloat32_t hi0 = svuzp2_f32(svget2_f32(lut0, 0), svget2_f32(lut0, 1));
            const svfloat32_t lo1 = svuzp1_f32(svget2_f32(lut1, 0), svget2_f32(lut1, 1));
            const svfloat32_t hi1 = svuzp2_f32(svget2_f32(lut1, 0), svget2_f32(lut1, 1));
            const svfloat32_t lo2 = svuzp1_f32(svget2_f32(lut2, 0), svget2_f32(lut2, 1));
            const svfloat32_t hi2 = svuzp2_f32(svget2_f32(lut2, 0), svget2_f32(lut2, 1));
            const svfloat32_t lo3 = svuzp1_f32(svget2_f32(lut3, 0), svget2_f32(lut3, 1));
            const svfloat32_t hi3 = svuzp2_f32(svget2_f32(lut3, 0), svget2_f32(lut3, 1));

            float* out = dst + b * 32;
            svst1_f32(pf, out + 0,   svmul_lane_f32(lo0, sc, 0));
            svst1_f32(pf, out + 16,  svmul_lane_f32(hi0, sc, 0));
            svst1_f32(pf, out + 32,  svmul_lane_f32(lo1, sc, 1));
            svst1_f32(pf, out + 48,  svmul_lane_f32(hi1, sc, 1));
            svst1_f32(pf, out + 64,  svmul_lane_f32(lo2, sc, 2));
            svst1_f32(pf, out + 80,  svmul_lane_f32(hi2, sc, 2));
            svst1_f32(pf, out + 96,  svmul_lane_f32(lo3, sc, 3));
            svst1_f32(pf, out + 112, svmul_lane_f32(hi3, sc, 3));
        }
        for (; b < blocks; ++b) {
            const uint8_t* bp = src + b * 18;
            const svuint16_t d_load = svreinterpret_u16_u8(svld1_u8(p2_b8, bp));
            max_exp = svmax_u16_m(p1_u16, max_exp, svand_n_u16_z(p1_u16, d_load, 0x7c00u));
            const svfloat32_t sc = svcvt_f32_f16_x(pf, svreinterpret_f16_u16(svdup_lane_u16(d_load, 0)));
            const svuint8_t zn = svld1_u8(p16_b8, bp + 2);
            const svfloat32x2_t lut = svluti4_lane_zt_f32_x2(0, zn, 0);
            const svfloat32_t lo = svuzp1_f32(svget2_f32(lut, 0), svget2_f32(lut, 1));
            const svfloat32_t hi = svuzp2_f32(svget2_f32(lut, 0), svget2_f32(lut, 1));
            float* out_b = dst + b * 32;
            svst1_f32(pf, out_b + 0,  svmul_f32_x(pf, lo, sc));
            svst1_f32(pf, out_b + 16, svmul_f32_x(pf, hi, sc));
        }
    }
    return svmaxv_u16(p16_u16, max_exp) < 0x7c00u;
}

template <uint64_t BaseLane>
__attribute__((target("sme2"), always_inline)) static inline void sme2_q4k_half_128(
    svuint8_t zn,
    svfloat32_t vd_sc_all,
    svfloat32_t vneg_dm_all,
    float* out_128) noexcept __arm_streaming __arm_in("zt0") {
    const svbool_t pf = svptrue_b32();

    const svfloat32x2_t p0 = svluti4_lane_zt_f32_x2(0, zn, 0);
    const svfloat32x2_t p1 = svluti4_lane_zt_f32_x2(0, zn, 1);
    const svfloat32x2_t p2 = svluti4_lane_zt_f32_x2(0, zn, 2);
    const svfloat32x2_t p3 = svluti4_lane_zt_f32_x2(0, zn, 3);

    const svfloat32_t g0_a = svuzp1_f32(svget2_f32(p0, 0), svget2_f32(p0, 1));
    const svfloat32_t g1_a = svuzp2_f32(svget2_f32(p0, 0), svget2_f32(p0, 1));
    const svfloat32_t g0_b = svuzp1_f32(svget2_f32(p1, 0), svget2_f32(p1, 1));
    const svfloat32_t g1_b = svuzp2_f32(svget2_f32(p1, 0), svget2_f32(p1, 1));

    const svfloat32_t g2_a = svuzp1_f32(svget2_f32(p2, 0), svget2_f32(p2, 1));
    const svfloat32_t g3_a = svuzp2_f32(svget2_f32(p2, 0), svget2_f32(p2, 1));
    const svfloat32_t g2_b = svuzp1_f32(svget2_f32(p3, 0), svget2_f32(p3, 1));
    const svfloat32_t g3_b = svuzp2_f32(svget2_f32(p3, 0), svget2_f32(p3, 1));

    const svfloat32_t vd0 = svdup_lane_f32(vd_sc_all, BaseLane + 0), vm0 = svdup_lane_f32(vneg_dm_all, BaseLane + 0);
    const svfloat32_t vd1 = svdup_lane_f32(vd_sc_all, BaseLane + 1), vm1 = svdup_lane_f32(vneg_dm_all, BaseLane + 1);
    const svfloat32_t vd2 = svdup_lane_f32(vd_sc_all, BaseLane + 2), vm2 = svdup_lane_f32(vneg_dm_all, BaseLane + 2);
    const svfloat32_t vd3 = svdup_lane_f32(vd_sc_all, BaseLane + 3), vm3 = svdup_lane_f32(vneg_dm_all, BaseLane + 3);

    svst1_f32(pf, out_128 + 0,   svmad_f32_x(pf, g0_a, vd0, vm0));
    svst1_f32(pf, out_128 + 16,  svmad_f32_x(pf, g0_b, vd0, vm0));
    svst1_f32(pf, out_128 + 32,  svmad_f32_x(pf, g1_a, vd1, vm1));
    svst1_f32(pf, out_128 + 48,  svmad_f32_x(pf, g1_b, vd1, vm1));
    svst1_f32(pf, out_128 + 64,  svmad_f32_x(pf, g2_a, vd2, vm2));
    svst1_f32(pf, out_128 + 80,  svmad_f32_x(pf, g2_b, vd2, vm2));
    svst1_f32(pf, out_128 + 96,  svmad_f32_x(pf, g3_a, vd3, vm3));
    svst1_f32(pf, out_128 + 112, svmad_f32_x(pf, g3_b, vd3, vm3));
}

__attribute__((target("sme2"))) __arm_locally_streaming __arm_new("zt0")
static bool sme2_decode_q4_k_rows(const tokspur::DequantizeRowSlice* rows, size_t row_count, size_t row_width) noexcept {
    svldr_zt(0, kLinearNibbleLutF32);
    const size_t blocks = row_width / 256;
    const svbool_t p64_b8 = svptrue_b8();
    const svbool_t p16_b8 = svwhilelt_b8(0u, 16u);
    const svbool_t p16_u16 = svptrue_b16();
    const svbool_t p2_u16 = svwhilelt_b16(0u, 2u);
    const svbool_t pf64 = svptrue_b64();
    const svbool_t pf32 = svptrue_b32();

    const svuint8_t v_sc_lo_idx = svld1_u8(p64_b8, kQ4kScLoIdxU8);
    const svuint8_t v_sc_hi_idx = svld1_u8(p64_b8, kQ4kScHiIdxU8);
    const svuint8_t v_m_lo_idx  = svld1_u8(p64_b8, kQ4kMLoIdxU8);
    const svuint8_t v_m_hi_idx  = svld1_u8(p64_b8, kQ4kMHiIdxU8);
    const svuint64_t v_mask_63_15 = svld1_u64(pf64, kQ4kMask63_15U64);
    const svuint64_t v_shift_0_4  = svld1_u64(pf64, kQ4kShift0_4U64);
    svuint16_t max_exp = svdup_u16(0);

    for (size_t r = 0; r < row_count; ++r) {
        const auto* src = reinterpret_cast<const uint8_t*>(rows[r].src);
        float* dst = rows[r].dst;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* bp = src + b * 144;
            const svuint8_t hdr_u8 = svld1_u8(p16_b8, bp);
            const svuint16_t hdr_u16 = svreinterpret_u16_u8(hdr_u8);
            max_exp = svmax_u16_m(p2_u16, max_exp, svand_n_u16_z(p2_u16, hdr_u16, 0x7c00u));

            const svfloat64_t vd_f64 = svcvt_f64_f16_x(pf64, svreinterpret_f16_u16(svdup_lane_u16(hdr_u16, 0)));
            const svfloat64_t vdmin_f64 = svcvt_f64_f16_x(pf64, svreinterpret_f16_u16(svdup_lane_u16(hdr_u16, 1)));

            const svuint64_t sc_lo = svand_u64_x(pf64, svreinterpret_u64_u8(svtbl_u8(hdr_u8, v_sc_lo_idx)), v_mask_63_15);
            const svuint64_t sc_hi = svand_n_u64_x(pf64, svlsr_n_u64_x(pf64, svreinterpret_u64_u8(svtbl_u8(hdr_u8, v_sc_hi_idx)), 2), 0x30u);
            const svfloat64_t vsc_f64 = svcvt_f64_u64_x(pf64, svorr_u64_x(pf64, sc_lo, sc_hi));

            const svuint64_t m_lo = svand_u64_x(pf64, svlsr_u64_x(pf64, svreinterpret_u64_u8(svtbl_u8(hdr_u8, v_m_lo_idx)), v_shift_0_4), v_mask_63_15);
            const svuint64_t m_hi = svand_n_u64_x(pf64, svlsr_n_u64_x(pf64, svreinterpret_u64_u8(svtbl_u8(hdr_u8, v_m_hi_idx)), 2), 0x30u);
            const svfloat64_t vm_f64 = svcvt_f64_u64_x(pf64, svorr_u64_x(pf64, m_lo, m_hi));

            const svfloat32_t vd_sc_even = svcvt_f32_f64_x(pf64, svmul_f64_x(pf64, vd_f64, vsc_f64));
            const svfloat32_t vdm_even = svcvt_f32_f64_x(pf64, svmul_f64_x(pf64, vdmin_f64, vm_f64));
            const svfloat32_t vd_sc = svuzp1_f32(vd_sc_even, vd_sc_even);
            const svfloat32_t vneg_dm = svneg_f32_x(pf32, svuzp1_f32(vdm_even, vdm_even));

            float* out_b = dst + b * 256;
            const svuint8_t zn0 = svld1_u8(p64_b8, bp + 16);
            const svuint8_t zn1 = svld1_u8(p64_b8, bp + 80);
            sme2_q4k_half_128<0>(zn0, vd_sc, vneg_dm, out_b);
            sme2_q4k_half_128<4>(zn1, vd_sc, vneg_dm, out_b + 128);
        }
    }
    return svmaxv_u16(p16_u16, max_exp) < 0x7c00u;
}

__attribute__((target("sme2"), always_inline)) static inline svuint16_t sme2_pair_max_u16(
    svbool_t p16, svuint16_t a, svuint16_t b) noexcept __arm_streaming {
    return svmax_u16_x(p16, svuzp1_u16(a, b), svuzp2_u16(a, b));
}

template <uint32_t RowIdx>
__attribute__((target("sme2"), always_inline)) static inline void sme2_quant_bf16_to_za_row(
    svuint16_t h,
    svfloat32_t inv_d_all) noexcept __arm_streaming __arm_inout("za") {
    const svbool_t p16_f32 = svptrue_b32();
    const svbool_t p32_s8 = svwhilelt_b8(0u, 32u);
    const svuint16_t zero16 = svdup_u16(0);
    const svfloat32_t inv_d = svdup_lane_f32(inv_d_all, RowIdx);
    const svuint32_t u_lo = svreinterpret_u32_u16(svzip1_u16(zero16, h));
    const svuint32_t u_hi = svreinterpret_u32_u16(svzip2_u16(zero16, h));
    const svfloat32_t f_lo = svmul_f32_x(p16_f32, svreinterpret_f32_u32(u_lo), inv_d);
    const svfloat32_t f_hi = svmul_f32_x(p16_f32, svreinterpret_f32_u32(u_hi), inv_d);
    svint32_t i_lo = svcvt_s32_f32_x(p16_f32, svrintn_f32_x(p16_f32, f_lo));
    svint32_t i_hi = svcvt_s32_f32_x(p16_f32, svrintn_f32_x(p16_f32, f_hi));
    i_lo = svmax_n_s32_x(p16_f32, svmin_n_s32_x(p16_f32, i_lo, 127), -127);
    i_hi = svmax_n_s32_x(p16_f32, svmin_n_s32_x(p16_f32, i_hi, 127), -127);
    const svint16_t s16 = svuzp1_s16(svreinterpret_s16_s32(i_lo), svreinterpret_s16_s32(i_hi));
    const svint8_t q32 = svuzp1_s8(svreinterpret_s8_s16(s16), svdup_s8(0));
    svwrite_hor_za8_s8_m(0, RowIdx, p32_s8, q32);
}

__attribute__((target("sme2"), always_inline)) static inline int sme2_quant_bf16_block32(
    const uint16_t* blk,
    uint16_t& d_bits_out,
    svint8_t& q32_out) noexcept __arm_streaming {
    const svbool_t p16_u16 = svptrue_b16();
    const svbool_t p16_f32 = svptrue_b32();
    const svuint16_t zero16 = svdup_u16(0);

    const svuint16_t h = svld1_u16(p16_u16, blk);
    const svuint32_t u_lo = svreinterpret_u32_u16(svzip1_u16(zero16, h));
    const svuint32_t u_hi = svreinterpret_u32_u16(svzip2_u16(zero16, h));
    const svuint32_t ab_lo = svand_n_u32_x(p16_f32, u_lo, 0x7fffffffu);
    const svuint32_t ab_hi = svand_n_u32_x(p16_f32, u_hi, 0x7fffffffu);
    const uint32_t max_ab = svmaxv_u32(p16_f32, svmax_u32_x(p16_f32, ab_lo, ab_hi));
    if (max_ab >= 0x7f800000u) [[unlikely]] return -1;

    const float amax = std::bit_cast<float>(max_ab);
    const uint16_t d_bits = sme2_f32_to_f16_bits_rne(amax / 127.0f);
    if ((d_bits & 0x7c00u) == 0x7c00u) [[unlikely]] return -2;
    d_bits_out = d_bits;
    const float d = static_cast<float>(std::bit_cast<_Float16>(d_bits));
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;

    const svfloat32_t f_lo = svmul_n_f32_x(p16_f32, svreinterpret_f32_u32(u_lo), inv_d);
    const svfloat32_t f_hi = svmul_n_f32_x(p16_f32, svreinterpret_f32_u32(u_hi), inv_d);
    svint32_t i_lo = svcvt_s32_f32_x(p16_f32, svrintn_f32_x(p16_f32, f_lo));
    svint32_t i_hi = svcvt_s32_f32_x(p16_f32, svrintn_f32_x(p16_f32, f_hi));
    i_lo = svmax_n_s32_x(p16_f32, svmin_n_s32_x(p16_f32, i_lo, 127), -127);
    i_hi = svmax_n_s32_x(p16_f32, svmin_n_s32_x(p16_f32, i_hi, 127), -127);

    const svint16_t s16 = svuzp1_s16(svreinterpret_s16_s32(i_lo), svreinterpret_s16_s32(i_hi));
    q32_out = svuzp1_s8(svreinterpret_s8_s16(s16), svdup_s8(0));
    return 0;
}

__attribute__((target("sme2"))) __arm_locally_streaming __arm_new("za")
static int quantize_bf16_q8_lanes_sme2(const uint16_t* src_bf16, uint32_t rows, uint32_t cols, uint8_t* dst_base) noexcept {
    const uint32_t blocks = cols / 32u;
    const uint32_t meta = blocks * 2u;
    const uint64_t row_bytes = uint64_t(blocks) * 34u;
    const svbool_t p16_u16 = svptrue_b16();
    const svbool_t p16_half = svwhilelt_b16(0u, 16u);
    const svbool_t pf = svptrue_b32();
    const svbool_t p32_s8 = svwhilelt_b8(0u, 32u);
    const svbool_t p16_s8 = svwhilelt_b8(0u, 16u);
    const svuint16_t zero16 = svdup_u16(0);
    const svint8_t zero_s8 = svdup_s8(0);
    const svfloat32_t v127 = svdup_f32(127.0f);
    const svfloat32_t vone = svdup_f32(1.0f);
    const svfloat32_t vzero = svdup_f32(0.0f);

    svuint32_t global_max_ab = svdup_u32(0);
    svuint16_t global_max_d = svdup_u16(0);

    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* row_src = src_bf16 + uint64_t(r) * cols;
        uint8_t* dst_row = dst_base + uint64_t(r) * row_bytes;
        uint32_t b = 0;
        for (; b + 16u <= blocks; b += 16u) {
            const uint16_t* bs = row_src + uint64_t(b) * 32u;
            const svuint16_t h0  = svld1_u16(p16_u16, bs +  0u * 32u);
            const svuint16_t h1  = svld1_u16(p16_u16, bs +  1u * 32u);
            const svuint16_t h2  = svld1_u16(p16_u16, bs +  2u * 32u);
            const svuint16_t h3  = svld1_u16(p16_u16, bs +  3u * 32u);
            const svuint16_t h4  = svld1_u16(p16_u16, bs +  4u * 32u);
            const svuint16_t h5  = svld1_u16(p16_u16, bs +  5u * 32u);
            const svuint16_t h6  = svld1_u16(p16_u16, bs +  6u * 32u);
            const svuint16_t h7  = svld1_u16(p16_u16, bs +  7u * 32u);
            const svuint16_t h8  = svld1_u16(p16_u16, bs +  8u * 32u);
            const svuint16_t h9  = svld1_u16(p16_u16, bs +  9u * 32u);
            const svuint16_t h10 = svld1_u16(p16_u16, bs + 10u * 32u);
            const svuint16_t h11 = svld1_u16(p16_u16, bs + 11u * 32u);
            const svuint16_t h12 = svld1_u16(p16_u16, bs + 12u * 32u);
            const svuint16_t h13 = svld1_u16(p16_u16, bs + 13u * 32u);
            const svuint16_t h14 = svld1_u16(p16_u16, bs + 14u * 32u);
            const svuint16_t h15 = svld1_u16(p16_u16, bs + 15u * 32u);

            const svuint16_t s1_0 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h0,  0x7fffu), svand_n_u16_x(p16_u16, h1,  0x7fffu));
            const svuint16_t s1_1 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h2,  0x7fffu), svand_n_u16_x(p16_u16, h3,  0x7fffu));
            const svuint16_t s1_2 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h4,  0x7fffu), svand_n_u16_x(p16_u16, h5,  0x7fffu));
            const svuint16_t s1_3 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h6,  0x7fffu), svand_n_u16_x(p16_u16, h7,  0x7fffu));
            const svuint16_t s1_4 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h8,  0x7fffu), svand_n_u16_x(p16_u16, h9,  0x7fffu));
            const svuint16_t s1_5 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h10, 0x7fffu), svand_n_u16_x(p16_u16, h11, 0x7fffu));
            const svuint16_t s1_6 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h12, 0x7fffu), svand_n_u16_x(p16_u16, h13, 0x7fffu));
            const svuint16_t s1_7 = sme2_pair_max_u16(p16_u16, svand_n_u16_x(p16_u16, h14, 0x7fffu), svand_n_u16_x(p16_u16, h15, 0x7fffu));

            const svuint16_t s2_0 = sme2_pair_max_u16(p16_u16, s1_0, s1_1);
            const svuint16_t s2_1 = sme2_pair_max_u16(p16_u16, s1_2, s1_3);
            const svuint16_t s2_2 = sme2_pair_max_u16(p16_u16, s1_4, s1_5);
            const svuint16_t s2_3 = sme2_pair_max_u16(p16_u16, s1_6, s1_7);

            const svuint16_t s3_0 = sme2_pair_max_u16(p16_u16, s2_0, s2_1);
            const svuint16_t s3_1 = sme2_pair_max_u16(p16_u16, s2_2, s2_3);
            const svuint16_t s4   = sme2_pair_max_u16(p16_u16, s3_0, s3_1);
            const svuint16_t max16 = sme2_pair_max_u16(p16_u16, s4, zero16);

            const svuint32_t max_ab32 = svreinterpret_u32_u16(svzip1_u16(zero16, max16));
            global_max_ab = svmax_u32_x(pf, global_max_ab, max_ab32);

            const svfloat16_t d_f16 = svcvt_f16_f32_x(pf, svdiv_f32_x(pf, svreinterpret_f32_u32(max_ab32), v127));
            global_max_d = svmax_u16_x(p16_u16, global_max_d, svand_n_u16_x(p16_u16, svreinterpret_u16_f16(d_f16), 0x7c00u));
            const svuint16_t d_packed = svuzp1_u16(svreinterpret_u16_f16(d_f16), zero16);
            svst1_u16(p16_half, reinterpret_cast<uint16_t*>(dst_row + b * 2u), d_packed);

            const svfloat32_t d_f32 = svcvt_f32_f16_x(pf, d_f16);
            const svfloat32_t inv_d = svsel_f32(svcmpgt_n_f32(pf, d_f32, 0.0f), svdiv_f32_x(pf, vone, d_f32), vzero);

            sme2_quant_bf16_to_za_row<0>(h0, inv_d);
            sme2_quant_bf16_to_za_row<1>(h1, inv_d);
            sme2_quant_bf16_to_za_row<2>(h2, inv_d);
            sme2_quant_bf16_to_za_row<3>(h3, inv_d);
            sme2_quant_bf16_to_za_row<4>(h4, inv_d);
            sme2_quant_bf16_to_za_row<5>(h5, inv_d);
            sme2_quant_bf16_to_za_row<6>(h6, inv_d);
            sme2_quant_bf16_to_za_row<7>(h7, inv_d);
            sme2_quant_bf16_to_za_row<8>(h8, inv_d);
            sme2_quant_bf16_to_za_row<9>(h9, inv_d);
            sme2_quant_bf16_to_za_row<10>(h10, inv_d);
            sme2_quant_bf16_to_za_row<11>(h11, inv_d);
            sme2_quant_bf16_to_za_row<12>(h12, inv_d);
            sme2_quant_bf16_to_za_row<13>(h13, inv_d);
            sme2_quant_bf16_to_za_row<14>(h14, inv_d);
            sme2_quant_bf16_to_za_row<15>(h15, inv_d);

            auto* out_q = reinterpret_cast<int8_t*>(dst_row + meta + uint64_t(b / 16u) * 512u);
            #pragma clang loop unroll(full)
            for (uint32_t j = 0; j < 32u; ++j) {
                const svint8_t col = svread_ver_za8_s8_m(zero_s8, p16_s8, 0, j);
                svst1_s8(p16_s8, out_q + j * 16u, col);
            }
        }
        if (b < blocks) {
            if (svmaxv_u32(pf, global_max_ab) >= 0x7f800000u) [[unlikely]] return -1;
            if (svmaxv_u16(p16_u16, global_max_d) >= 0x7c00u) [[unlikely]] return -2;
            global_max_ab = svdup_u32(0);
            global_max_d = svdup_u16(0);
            const uint32_t width = blocks - b;
            uint8_t* out_q = dst_row + meta + uint64_t(b / 16u) * 512u;
            for (uint32_t k = 0; k < width; ++k) {
                uint16_t d_bits = 0;
                svint8_t q32;
                const int rc = sme2_quant_bf16_block32(row_src + uint64_t(b + k) * 32u, d_bits, q32);
                if (rc != 0) [[unlikely]] return rc;
                dst_row[(b + k) * 2u + 0u] = uint8_t(d_bits & 0xffu);
                dst_row[(b + k) * 2u + 1u] = uint8_t(d_bits >> 8u);
                alignas(64) int8_t tmp[64];
                svst1_s8(p32_s8, tmp, q32);
                for (uint32_t j = 0; j < 32u; ++j) out_q[j * width + k] = static_cast<uint8_t>(tmp[j]);
            }
        }
    }
    if (svmaxv_u32(pf, global_max_ab) >= 0x7f800000u) [[unlikely]] return -1;
    if (svmaxv_u16(p16_u16, global_max_d) >= 0x7c00u) [[unlikely]] return -2;
    return 0;
}

#endif // defined(__aarch64__) && defined(__APPLE__)

namespace tokspur {
namespace {

#if defined(__aarch64__) && defined(__APPLE__)
void decode_sme2_rows(uint32_t type, size_t row_bytes, size_t row_width, std::span<const DequantizeRowSlice> rows) {
    bool ok = true;
    switch (type) {
        case 0:  ok = sme2_decode_f32_rows(rows.data(), rows.size(), row_width); break;
        case 1:  ok = sme2_decode_f16_rows(rows.data(), rows.size(), row_width); break;
        case 30: ok = sme2_decode_bf16_rows(rows.data(), rows.size(), row_width); break;
        case 8:  ok = sme2_decode_q8_0_rows(rows.data(), rows.size(), row_width); break;
        case 12: ok = sme2_decode_q4_k_rows(rows.data(), rows.size(), row_width); break;
        case 20: ok = sme2_decode_iq4_nl_rows(rows.data(), rows.size(), row_width); break;
        default:
            decode_neon_rows(type, row_bytes, row_width, rows);
            return;
    }
    if (!ok) throw FormatError("nonfinite model weight");
}
#endif

// ---------------------------------------------------------------------------
// Direct-to-Lanes BF16 -> Q8_0 (`q8_lanes_v1`) Quantiser (Scalar / NEON / SME2)

int quantize_bf16_q8_lanes_scalar(const uint16_t* src_bf16, uint32_t rows, uint32_t cols, uint8_t* dst_base) noexcept {
    const uint32_t blocks = cols / 32u;
    const uint32_t meta = blocks * 2u;
    const uint64_t row_bytes = uint64_t(blocks) * 34u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* row_src = src_bf16 + uint64_t(r) * cols;
        uint8_t* dst_row = dst_base + uint64_t(r) * row_bytes;
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint16_t* blk = row_src + uint64_t(b) * 32u;
            float vals[32];
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                const float f = std::bit_cast<float>(uint32_t(blk[j]) << 16u);
                if (!std::isfinite(f)) [[unlikely]] return -1;
                vals[j] = f;
                amax = std::max(amax, std::fabs(f));
            }
            const uint16_t d_bits = f32_to_f16_bits_rne(amax / 127.0f);
            if ((d_bits & 0x7c00u) == 0x7c00u) [[unlikely]] return -2;
            const float d = binary16(d_bits);
            const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
            dst_row[b * 2u + 0u] = uint8_t(d_bits & 0xffu);
            dst_row[b * 2u + 1u] = uint8_t(d_bits >> 8u);
            const uint32_t run = b / 16u;
            const uint32_t width = std::min(16u, blocks - run * 16u);
            const uint32_t within_run = b % 16u;
            uint8_t* out_run = dst_row + meta + uint64_t(run) * 512u;
            for (uint32_t j = 0; j < 32u; ++j) {
                const int q = std::clamp(int(std::nearbyint(vals[j] * inv_d)), -127, 127);
                out_run[j * width + within_run] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return 0;
}

#if defined(__aarch64__)
inline void neon_transpose_16x16_s8(int8x16_t r[16]) noexcept {
    int8x16_t t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = vtrn1q_s8(r[i], r[i + 1]);
        t[i + 1] = vtrn2q_s8(r[i], r[i + 1]);
    }
    int16x8_t s[16];
    for (int i = 0; i < 16; i += 4) {
        for (int k = 0; k < 2; ++k) {
            s[i + k]     = vtrn1q_s16(vreinterpretq_s16_s8(t[i + k]), vreinterpretq_s16_s8(t[i + k + 2]));
            s[i + k + 2] = vtrn2q_s16(vreinterpretq_s16_s8(t[i + k]), vreinterpretq_s16_s8(t[i + k + 2]));
        }
    }
    int32x4_t u[16];
    for (int i = 0; i < 16; i += 8) {
        for (int k = 0; k < 4; ++k) {
            u[i + k]     = vtrn1q_s32(vreinterpretq_s32_s16(s[i + k]), vreinterpretq_s32_s16(s[i + k + 4]));
            u[i + k + 4] = vtrn2q_s32(vreinterpretq_s32_s16(s[i + k]), vreinterpretq_s32_s16(s[i + k + 4]));
        }
    }
    for (int k = 0; k < 8; ++k) {
        r[k]     = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(u[k]), vreinterpretq_s64_s32(u[k + 8])));
        r[k + 8] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(u[k]), vreinterpretq_s64_s32(u[k + 8])));
    }
}

int quantize_bf16_q8_lanes_neon(const uint16_t* src_bf16, uint32_t rows, uint32_t cols, uint8_t* dst_base) noexcept {
    const uint32_t blocks = cols / 32u;
    const uint32_t meta = blocks * 2u;
    const uint64_t row_bytes = uint64_t(blocks) * 34u;
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const int16x8_t min127 = vdupq_n_s16(-127);
    const int16x8_t max127 = vdupq_n_s16(127);

    const auto quant_block = [&](const uint16_t* blk, uint16_t& d_bits_out, int8x16_t& q_lo, int8x16_t& q_hi) noexcept -> int {
        const uint16x8_t h0 = vld1q_u16(blk + 0);
        const uint16x8_t h1 = vld1q_u16(blk + 8);
        const uint16x8_t h2 = vld1q_u16(blk + 16);
        const uint16x8_t h3 = vld1q_u16(blk + 24);

        const uint32x4_t u0 = vshll_n_u16(vget_low_u16(h0), 16);
        const uint32x4_t u1 = vshll_high_n_u16(h0, 16);
        const uint32x4_t u2 = vshll_n_u16(vget_low_u16(h1), 16);
        const uint32x4_t u3 = vshll_high_n_u16(h1, 16);
        const uint32x4_t u4 = vshll_n_u16(vget_low_u16(h2), 16);
        const uint32x4_t u5 = vshll_high_n_u16(h2, 16);
        const uint32x4_t u6 = vshll_n_u16(vget_low_u16(h3), 16);
        const uint32x4_t u7 = vshll_high_n_u16(h3, 16);

        const uint32x4_t m01 = vmaxq_u32(vandq_u32(u0, abs_mask), vandq_u32(u1, abs_mask));
        const uint32x4_t m23 = vmaxq_u32(vandq_u32(u2, abs_mask), vandq_u32(u3, abs_mask));
        const uint32x4_t m45 = vmaxq_u32(vandq_u32(u4, abs_mask), vandq_u32(u5, abs_mask));
        const uint32x4_t m67 = vmaxq_u32(vandq_u32(u6, abs_mask), vandq_u32(u7, abs_mask));
        const uint32_t max_ab = vmaxvq_u32(vmaxq_u32(vmaxq_u32(m01, m23), vmaxq_u32(m45, m67)));
        if (max_ab >= 0x7f800000u) [[unlikely]] return -1;

        const float amax = std::bit_cast<float>(max_ab);
        const uint16_t d_bits = f32_to_f16_bits_rne(amax / 127.0f);
        if ((d_bits & 0x7c00u) == 0x7c00u) [[unlikely]] return -2;
        d_bits_out = d_bits;
        const float d = static_cast<float>(std::bit_cast<_Float16>(d_bits));
        const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;

        const auto to_s8x16 = [&](uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t e) noexcept -> int8x16_t {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vreinterpretq_f32_u32(a), inv_d));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vreinterpretq_f32_u32(b), inv_d));
            const int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vreinterpretq_f32_u32(c), inv_d));
            const int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vreinterpretq_f32_u32(e), inv_d));
            const int16x8_t s01 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1)), min127), max127);
            const int16x8_t s23 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3)), min127), max127);
            return vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        };
        q_lo = to_s8x16(u0, u1, u2, u3);
        q_hi = to_s8x16(u4, u5, u6, u7);
        return 0;
    };

    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* row_src = src_bf16 + uint64_t(r) * cols;
        uint8_t* dst_row = dst_base + uint64_t(r) * row_bytes;
        uint32_t b = 0;
        for (; b + 16u <= blocks; b += 16u) {
            int8x16_t lo_tile[16], hi_tile[16];
            for (uint32_t k = 0; k < 16u; ++k) {
                uint16_t d_bits = 0;
                const int rc = quant_block(row_src + uint64_t(b + k) * 32u, d_bits, lo_tile[k], hi_tile[k]);
                if (rc != 0) [[unlikely]] return rc;
                dst_row[(b + k) * 2u + 0u] = uint8_t(d_bits & 0xffu);
                dst_row[(b + k) * 2u + 1u] = uint8_t(d_bits >> 8u);
            }
            neon_transpose_16x16_s8(lo_tile);
            neon_transpose_16x16_s8(hi_tile);
            auto* out_q = reinterpret_cast<int8_t*>(dst_row + meta + uint64_t(b / 16u) * 512u);
            for (uint32_t j = 0; j < 16u; ++j) vst1q_s8(out_q + j * 16u, lo_tile[j]);
            for (uint32_t j = 0; j < 16u; ++j) vst1q_s8(out_q + (16u + j) * 16u, hi_tile[j]);
        }
        if (b < blocks) {
            const uint32_t width = blocks - b;
            uint8_t* out_q = dst_row + meta + uint64_t(b / 16u) * 512u;
            for (uint32_t k = 0; k < width; ++k) {
                uint16_t d_bits = 0;
                int8x16_t q_lo, q_hi;
                const int rc = quant_block(row_src + uint64_t(b + k) * 32u, d_bits, q_lo, q_hi);
                if (rc != 0) [[unlikely]] return rc;
                dst_row[(b + k) * 2u + 0u] = uint8_t(d_bits & 0xffu);
                dst_row[(b + k) * 2u + 1u] = uint8_t(d_bits >> 8u);
                alignas(16) int8_t tmp[32];
                vst1q_s8(tmp, q_lo);
                vst1q_s8(tmp + 16, q_hi);
                for (uint32_t j = 0; j < 32u; ++j) out_q[j * width + k] = static_cast<uint8_t>(tmp[j]);
            }
        }
    }
    return 0;
}
#endif // defined(__aarch64__)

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

void dequantize_batch_contiguous_rows(
    uint32_t type,
    size_t row_bytes,
    size_t row_width,
    std::span<const DequantizeRowSlice> rows,
    CpuSimdBackend backend) {
    validate(type, row_bytes, row_width);
    if (rows.empty()) return;
    for (const auto& s : rows) {
        if (s.src == nullptr || s.dst == nullptr) {
            throw FormatError("null row slice in batch dequantisation");
        }
    }
    [[maybe_unused]] const CpuSimdBackend resolved = resolve_backend(backend);
#if defined(__aarch64__) && defined(__APPLE__)
    if (resolved == CpuSimdBackend::sme2) {
        decode_sme2_rows(type, row_bytes, row_width, rows);
        return;
    }
#endif
#if defined(__aarch64__)
    if (resolved == CpuSimdBackend::neon) {
        decode_neon_rows(type, row_bytes, row_width, rows);
        return;
    }
#endif
    decode_scalar_rows(type, row_bytes, row_width, rows);
}

void dequantize_with_backend(
    uint32_t type,
    std::span<const std::byte> bytes,
    std::span<float> output,
    CpuSimdBackend backend) {
    validate(type, bytes.size(), output.size());
    const DequantizeRowSlice single{bytes.data(), output.data()};
    dequantize_batch_contiguous_rows(type, bytes.size(), output.size(), std::span(&single, 1), backend);
}

void dequantize(uint32_t type, std::span<const std::byte> bytes, std::span<float> output) {
    dequantize_with_backend(type, bytes, output, CpuSimdBackend::auto_detect);
}

void quantize_bf16_rows_to_q8_lanes_chunk(
    const uint16_t* src_bf16,
    uint32_t rows,
    uint32_t cols,
    std::span<std::byte> dst_packed,
    CpuSimdBackend backend) {
    if (cols < 32u || (cols % 32u) != 0u || cols > 65536u) {
        throw FormatError("DFlash2 Q8_0 columns must be a multiple of 32");
    }
    const uint64_t row_bytes = uint64_t(cols / 32u) * 34u;
    if (dst_packed.size() != checked_mul(uint64_t(rows), row_bytes)) {
        throw FormatError("DFlash2 Q8_0 packed byte mismatch");
    }
    if (rows == 0u) return;
    if (src_bf16 == nullptr) {
        throw FormatError("null BF16 source in DFlash2 Q8_0 quantisation");
    }

    [[maybe_unused]] const CpuSimdBackend resolved = resolve_backend(backend);
    auto* dst = reinterpret_cast<uint8_t*>(dst_packed.data());
    int rc = 0;
#if defined(__aarch64__) && defined(__APPLE__)
    if (resolved == CpuSimdBackend::sme2) {
        rc = quantize_bf16_q8_lanes_sme2(src_bf16, rows, cols, dst);
    } else
#endif
#if defined(__aarch64__)
    if (resolved == CpuSimdBackend::neon) {
        rc = quantize_bf16_q8_lanes_neon(src_bf16, rows, cols, dst);
    } else
#endif
    {
        rc = quantize_bf16_q8_lanes_scalar(src_bf16, rows, cols, dst);
    }

    if (rc == -1) throw FormatError("nonfinite BF16 weight in DFlash2 checkpoint");
    if (rc != 0) throw FormatError("nonfinite Q8_0 scale in DFlash2 quantisation");
}

void cpu_dense_gemm_f32(
    uint32_t m,
    uint32_t n,
    uint32_t k,
    std::span<const float> a,
    std::span<const float> b,
    std::span<float> c,
    bool b_transposed,
    float alpha,
    float beta) {
    if (!m || !n || !k) throw FormatError("GEMM dimensions must be positive");
    if (a.size() != checked_mul(uint64_t(m), uint64_t(k)) ||
        b.size() != checked_mul(uint64_t(k), uint64_t(n)) ||
        c.size() != checked_mul(uint64_t(m), uint64_t(n))) {
        throw FormatError("GEMM shape mismatch");
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        throw FormatError("nonfinite GEMM scalar");
    }
    for (const float x : a) if (!std::isfinite(x)) throw FormatError("nonfinite GEMM input");
    for (const float x : b) if (!std::isfinite(x)) throw FormatError("nonfinite GEMM input");
    if (beta != 0.0f) {
        for (const float x : c) if (!std::isfinite(x)) throw FormatError("nonfinite GEMM input");
    } else {
        std::fill(c.begin(), c.end(), 0.0f);
    }

    if (m > uint32_t(std::numeric_limits<int>::max()) ||
        n > uint32_t(std::numeric_limits<int>::max()) ||
        k > uint32_t(std::numeric_limits<int>::max())) {
        throw FormatError("GEMM dimension exceeds BLAS integer bound");
    }
#if defined(__APPLE__) && defined(TOKSPUR_HAS_ACCELERATE)
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        b_transposed ? CblasTrans : CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        alpha,
        a.data(),
        static_cast<int>(k),
        b.data(),
        static_cast<int>(b_transposed ? k : n),
        beta,
        c.data(),
        static_cast<int>(n));
#else
    for (uint32_t r = 0; r < m; ++r) {
        const float* a_row = a.data() + uint64_t(r) * k;
        for (uint32_t col = 0; col < n; ++col) {
            double acc = 0.0;
            if (b_transposed) {
                const float* b_row = b.data() + uint64_t(col) * k;
                for (uint32_t j = 0; j < k; ++j) acc += double(a_row[j]) * double(b_row[j]);
            } else {
                for (uint32_t j = 0; j < k; ++j) acc += double(a_row[j]) * double(b[uint64_t(j) * n + col]);
            }
            c[uint64_t(r) * n + col] = float(double(alpha) * acc + (beta != 0.0f ? double(beta) * double(c[uint64_t(r) * n + col]) : 0.0));
        }
    }
#endif

    for (const float x : c) {
        if (!std::isfinite(x)) throw FormatError("nonfinite GEMM result");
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

#pragma once

// Public Apple Silicon Core ML + zero-copy IOSurface <-> MTLBuffer <-> MLMultiArray
// speculative drafter subsystem (M1-M6 portable; uses exclusively public frameworks:
// Foundation, Metal, IOSurface, CoreVideo, and CoreML).

#include "tokspur/gguf.hpp"

#if defined(__APPLE__)
#include <IOSurface/IOSurfaceRef.h>
#include <CoreVideo/CVPixelBuffer.h>
#else
using IOSurfaceRef = void*;
using CVPixelBufferRef = void*;
using CFTypeRef = const void*;
#endif

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>
#endif

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tokspur {

// Minimum row/plane pitch alignment in bytes for shared IOSurface <-> Metal <-> Core ML views.
inline constexpr uint64_t kAneRowAlignmentBytes = 64;

// Maximum speculative draft lookahead tokens verified in one batch.
inline constexpr uint32_t kMaxAneDraftTokens = 16;

// Exact 2^53 dyadic integer CDF grid size for lossless speculative rejection sampling.
inline constexpr uint64_t kAneCdf53GridSize = uint64_t{1} << 53;

enum class AneTensorDType : uint8_t {
    fp16 = 0,
    fp32 = 1,
};

[[nodiscard]] constexpr uint32_t ane_dtype_bytes(AneTensorDType dtype) noexcept {
    return dtype == AneTensorDType::fp16 ? 2u : 4u;
}

[[nodiscard]] constexpr std::string_view ane_dtype_name(AneTensorDType dtype) noexcept {
    return dtype == AneTensorDType::fp16 ? "fp16" : "fp32";
}

// IEEE-754 binary32 -> binary16 bit conversion with round-to-nearest-even behaviour.
[[nodiscard]] inline uint16_t fp32_to_fp16_bits(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp = (bits >> 23u) & 0xffu;
    uint32_t mantissa = bits & 0x007fffffu;

    if (exp == 0xffu) {
        if (mantissa != 0u) {
            const uint16_t nan_payload = static_cast<uint16_t>((mantissa >> 13u) | 0x0200u);
            return static_cast<uint16_t>(sign | 0x7c00u | nan_payload);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    const int32_t half_exp = unbiased + 15;

    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    if (half_exp <= 0) {
        if (half_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t remainder = mantissa & mask;
        uint32_t subnormal = mantissa >> shift;
        if (remainder > half_bit || (remainder == half_bit && (subnormal & 1u) != 0u)) {
            ++subnormal;
        }
        return static_cast<uint16_t>(sign | subnormal);
    }

    const uint32_t remainder = mantissa & 0x1fffu;
    uint32_t rounded_mantissa = mantissa >> 13u;
    uint32_t rounded_exp = static_cast<uint32_t>(half_exp);
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded_mantissa & 1u) != 0u)) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x0400u) {
            rounded_mantissa = 0u;
            ++rounded_exp;
            if (rounded_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (rounded_exp << 10u) | rounded_mantissa);
}

// IEEE-754 binary16 -> binary32 exact conversion.
[[nodiscard]] inline float fp16_bits_to_fp32(uint16_t bits) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10u) & 0x1fu;
    uint32_t mantissa = static_cast<uint32_t>(bits) & 0x03ffu;

    if (exp == 0u) {
        if (mantissa == 0u) {
            return std::bit_cast<float>(sign);
        }
        uint32_t norm_exp = 127u - 14u;
        while ((mantissa & 0x0400u) == 0u) {
            mantissa <<= 1u;
            --norm_exp;
        }
        mantissa &= 0x03ffu;
        return std::bit_cast<float>(sign | (norm_exp << 23u) | (mantissa << 13u));
    }

    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mantissa << 13u));
    }

    const uint32_t f32_exp = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (f32_exp << 23u) | (mantissa << 13u));
}

// IEEE-754 bfloat16 -> binary32 exact conversion.
[[nodiscard]] inline float bf16_bits_to_fp32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16u);
}

// Rejects NaN/Inf with FormatError and clamps finite magnitudes to FP16 [-65504, 65504].
[[nodiscard]] uint16_t fp32_to_clamped_fp16_bits(
    float value,
    std::string_view tensor_label = "weight");

[[nodiscard]] uint16_t bf16_to_clamped_fp16_bits(
    uint16_t bf16_bits,
    std::string_view tensor_label = "weight");

// Zero-copy 64-byte-aligned IOSurface <-> MTLBuffer <-> MLMultiArray unified-memory tensor.
class CoreMlAneDrafter;

class IosurfaceMetalTensor {
public:
    class CpuReadGuard {
    public:
        explicit CpuReadGuard(const IosurfaceMetalTensor& tensor);
        ~CpuReadGuard() noexcept;

        CpuReadGuard(const CpuReadGuard&) = delete;
        CpuReadGuard& operator=(const CpuReadGuard&) = delete;
        CpuReadGuard(CpuReadGuard&& other) noexcept;
        CpuReadGuard& operator=(CpuReadGuard&& other) noexcept;

        void unlock() noexcept;

        [[nodiscard]] const void* base_address() const noexcept;
        [[nodiscard]] const void* row_ptr(uint32_t row) const;
        [[nodiscard]] float read_f32(uint32_t row, uint32_t col) const;
        [[nodiscard]] uint16_t read_fp16_bits(uint32_t row, uint32_t col) const;
        void read_row_as_f32(uint32_t row, std::span<float> destination) const;

    private:
        const IosurfaceMetalTensor* tensor_ = nullptr;
    };

    class CpuWriteGuard {
    public:
        explicit CpuWriteGuard(IosurfaceMetalTensor& tensor);
        ~CpuWriteGuard() noexcept;

        CpuWriteGuard(const CpuWriteGuard&) = delete;
        CpuWriteGuard& operator=(const CpuWriteGuard&) = delete;
        CpuWriteGuard(CpuWriteGuard&& other) noexcept;
        CpuWriteGuard& operator=(CpuWriteGuard&& other) noexcept;

        void unlock() noexcept;

        [[nodiscard]] void* base_address() const noexcept;
        [[nodiscard]] void* row_ptr(uint32_t row) const;
        [[nodiscard]] float read_f32(uint32_t row, uint32_t col) const;
        [[nodiscard]] uint16_t read_fp16_bits(uint32_t row, uint32_t col) const;
        void write_f32(uint32_t row, uint32_t col, float value) const;
        void write_fp16_bits(uint32_t row, uint32_t col, uint16_t bits) const;
        void write_row_from_f32(uint32_t row, std::span<const float> source) const;

    private:
        IosurfaceMetalTensor* tensor_ = nullptr;
    };

    explicit IosurfaceMetalTensor(std::span<const uint32_t> shape,
                                  AneTensorDType dtype = AneTensorDType::fp16);
    IosurfaceMetalTensor(uint32_t rows, uint32_t cols,
                         AneTensorDType dtype = AneTensorDType::fp16);
    IosurfaceMetalTensor(void* bridged_mtl_device,
                         std::span<const uint32_t> shape,
                         AneTensorDType dtype = AneTensorDType::fp16);
    IosurfaceMetalTensor(void* bridged_mtl_device,
                         uint32_t rows, uint32_t cols,
                         AneTensorDType dtype = AneTensorDType::fp16);

#ifdef __OBJC__
    IosurfaceMetalTensor(id<MTLDevice> device,
                         std::span<const uint32_t> shape,
                         AneTensorDType dtype = AneTensorDType::fp16)
        : IosurfaceMetalTensor((__bridge void*)device, shape, dtype) {}

    IosurfaceMetalTensor(id<MTLDevice> device,
                         uint32_t rows, uint32_t cols,
                         AneTensorDType dtype = AneTensorDType::fp16)
        : IosurfaceMetalTensor((__bridge void*)device, rows, cols, dtype) {}
#endif

    ~IosurfaceMetalTensor();

    IosurfaceMetalTensor(const IosurfaceMetalTensor&) = delete;
    IosurfaceMetalTensor& operator=(const IosurfaceMetalTensor&) = delete;
    IosurfaceMetalTensor(IosurfaceMetalTensor&& other) noexcept;
    IosurfaceMetalTensor& operator=(IosurfaceMetalTensor&& other) noexcept;

    [[nodiscard]] AneTensorDType dtype() const noexcept;
    [[nodiscard]] std::span<const uint32_t> shape() const noexcept;
    [[nodiscard]] std::span<const uint64_t> strides_elements() const noexcept;

    // Flattened 2D surface geometry: rows = product(shape[0..n-2]), cols = shape[n-1].
    [[nodiscard]] uint32_t rows() const noexcept;
    [[nodiscard]] uint32_t cols() const noexcept;
    [[nodiscard]] uint64_t logical_element_count() const noexcept;
    [[nodiscard]] uint32_t bytes_per_element() const noexcept;
    [[nodiscard]] uint64_t bytes_per_row() const noexcept;
    [[nodiscard]] uint64_t row_stride_elements() const noexcept;
    [[nodiscard]] uint64_t alloc_size_bytes() const noexcept;

    [[nodiscard]] IOSurfaceRef iosurface() const noexcept;
    [[nodiscard]] void* base_address() noexcept;
    [[nodiscard]] const void* base_address() const noexcept;
    [[nodiscard]] void* metal_buffer_contents() const noexcept;
    [[nodiscard]] bool is_unified_zero_copy() const noexcept;

    // Explicit IOSurface CPU synchronisation primitives and RAII guards.
    void lock_cpu_read() const;
    void unlock_cpu_read() const noexcept;
    void lock_cpu_write();
    void unlock_cpu_write() noexcept;

    [[nodiscard]] CpuReadGuard cpu_read_guard() const { return CpuReadGuard(*this); }
    [[nodiscard]] CpuWriteGuard cpu_write_guard() { return CpuWriteGuard(*this); }

    // Creates an IOSurface-backed CVPixelBufferRef without copying underlying pages.
    // Caller owns the returned CVPixelBufferRef and must release it with CVPixelBufferRelease.
    [[nodiscard]] CVPixelBufferRef create_pixel_buffer() const;

    // C-ABI opaque Objective-C bridges (identical class layout across .cpp and .mm).
    [[nodiscard]] void* bridged_metal_buffer() const noexcept;
    [[nodiscard]] void* bridged_metal_device() const noexcept;
    [[nodiscard]] std::shared_ptr<void> keepalive_token() const noexcept;
    [[nodiscard]] CFTypeRef create_cf_multi_array_view() const;
    [[nodiscard]] CFTypeRef create_cf_row_multi_array_view(uint32_t row) const;
    [[nodiscard]] CFTypeRef create_cf_pixel_buffer_multi_array() const;

#ifdef __OBJC__
    [[nodiscard]] id<MTLBuffer> metal_buffer() const noexcept {
        return (__bridge id<MTLBuffer>)bridged_metal_buffer();
    }

    [[nodiscard]] id<MTLDevice> metal_device() const noexcept {
        return (__bridge id<MTLDevice>)bridged_metal_device();
    }

    // Zero-copy MLMultiArray view over IOSurfaceGetBaseAddress with exact 64-byte-aligned strides.
    [[nodiscard]] MLMultiArray* create_multi_array_view() const {
        return CFBridgingRelease(create_cf_multi_array_view());
    }

    // Zero-copy 1D [cols] MLMultiArray view over a single 64-byte-aligned row of the IOSurface.
    [[nodiscard]] MLMultiArray* create_row_multi_array_view(uint32_t row) const {
        return CFBridgingRelease(create_cf_row_multi_array_view(row));
    }

    // Zero-copy CVPixelBuffer-backed MLMultiArray (supported by Core ML for FP16 tensors).
    [[nodiscard]] MLMultiArray* create_pixel_buffer_multi_array() const {
        return CFBridgingRelease(create_cf_pixel_buffer_multi_array());
    }
#endif

private:
    friend class CoreMlAneDrafter;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Public Core ML speculative offload policy.
enum class AneOffloadMode : uint8_t {
    off = 0,
    prime_only = 1,
    full = 2,
};

enum class AneComputeUnits : uint8_t {
    cpu_only = 0,
    cpu_and_ane = 1,
    all = 2,
    cpu_and_gpu = 3,
};

enum class AneDrafterPhase : uint8_t {
    prime = 0,
    draft = 1,
};

[[nodiscard]] AneOffloadMode parse_ane_offload_mode(std::string_view text);
[[nodiscard]] std::string_view ane_offload_mode_name(AneOffloadMode mode) noexcept;
[[nodiscard]] AneComputeUnits parse_ane_compute_units(std::string_view text);
[[nodiscard]] std::string_view ane_compute_units_name(AneComputeUnits units) noexcept;

struct AneHardwareInfo {
    bool neural_engine_available = false;
    uint32_t neural_engine_core_count = 0;
    bool unified_memory_metal_available = false;
    std::string metal_device_name;
};

// Queries public CoreML MLAllComputeDevices() + Metal device state without any private frameworks.
[[nodiscard]] AneHardwareInfo query_ane_hardware_info();

struct AneResidencyReport {
    bool neural_engine_available = false;
    uint32_t neural_engine_core_count = 0;
    double ane_cost_fraction = 0.0;
    uint32_t total_ops = 0;
    uint32_t ane_ops = 0;
    uint32_t gpu_ops = 0;
    uint32_t cpu_fallback_ops = 0;
    uint32_t heavy_cpu_fallback_ops = 0;
    std::string first_heavy_cpu_op;
};

// Inspects a Core ML model (.mlmodelc, .mlpackage, or .mlmodel) via public MLComputePlan.
[[nodiscard]] AneResidencyReport inspect_ane_residency(
    const std::filesystem::path& model_path,
    AneComputeUnits compute_units = AneComputeUnits::cpu_and_ane);

// Inspects an in-memory Core ML specification + optional MILBlob v2 weight.bin via MLModelAsset + MLComputePlan.
[[nodiscard]] AneResidencyReport inspect_ane_residency_in_memory(
    std::span<const std::byte> mlprogram_spec,
    std::span<const std::byte> weight_blob = {},
    AneComputeUnits compute_units = AneComputeUnits::cpu_and_ane);

// Startup residency gate: requires neural_engine_available, heavy_cpu_fallback_ops == 0,
// and ane_cost_fraction >= min_ane_cost_fraction, throwing FormatError with full diagnostics otherwise.
void enforce_ane_residency_gate(
    const AneResidencyReport& report,
    std::string_view model_label,
    double min_ane_cost_fraction = 0.90);

// Compiles a .mlmodel or .mlpackage on disk into a .mlmodelc bundle via CoreML.framework.
// If destination_mlmodelc_path is empty, places <stem>.mlmodelc next to source_model_path.
[[nodiscard]] std::filesystem::path compile_coreml_model(
    const std::filesystem::path& source_model_path,
    const std::filesystem::path& destination_mlmodelc_path = {});

// Programmatic Core ML NeuralNetwork (.mlmodel) generator with zero Python/coremltools dependency.
// Builds a two-input (hidden_states, token_position), two-output (draft_hidden, draft_logits)
// innerProduct + ReLU MLP drafter block compatible with MLComputeUnitsCPUAndNeuralEngine.
struct AneSyntheticDrafterSpec {
    uint32_t hidden_dim = 64;
    uint32_t intermediate_dim = 128;
    uint32_t vocab_dim = 32;
    AneTensorDType io_dtype = AneTensorDType::fp16;
    bool include_token_position_input = true;

    std::string hidden_input_name = "hidden_states";
    std::string token_position_input_name = "token_position";
    std::string hidden_output_name = "draft_hidden";
    std::string logits_output_name = "draft_logits";

    // Row-major weights: [out_channels, in_channels].
    std::vector<float> w_hidden;      // [intermediate_dim, hidden_dim]
    std::vector<float> b_hidden;      // [intermediate_dim]
    std::vector<float> w_tok_pos;     // [intermediate_dim, 2]
    std::vector<float> b_tok_pos;     // [intermediate_dim]
    std::vector<float> w_out_hidden;  // [hidden_dim, intermediate_dim]
    std::vector<float> b_out_hidden;  // [hidden_dim]
    std::vector<float> w_out_logits;  // [vocab_dim, intermediate_dim]
    std::vector<float> b_out_logits;  // [vocab_dim]

    [[nodiscard]] static AneSyntheticDrafterSpec make_deterministic(
        uint32_t hidden_dim = 64,
        uint32_t intermediate_dim = 128,
        uint32_t vocab_dim = 32,
        AneTensorDType io_dtype = AneTensorDType::fp16,
        uint64_t seed = 0x544f4b53505552ULL);

    // Normalises (token_id, position) into bounded [0, 1) conditioning scalars safe for FP16 ANE.
    [[nodiscard]] static std::array<float, 2> encode_token_position_features(
        uint32_t token_id, uint32_t position) noexcept;

    // Serialises a self-contained Core ML binary protobuf (.mlmodel) byte stream.
    [[nodiscard]] std::vector<std::byte> encode_mlmodel_protobuf() const;

    // Writes the binary .mlmodel specification to disk.
    void write_mlmodel_file(const std::filesystem::path& path) const;

    // Exact FP32 reference forward pass for numerical verification against Core ML / ANE.
    void evaluate_reference_f32(std::span<const float> hidden_in,
                                uint32_t token_id,
                                uint32_t position,
                                std::span<float> draft_hidden_out,
                                std::span<float> draft_logits_out) const;
};

struct AneDrafterConfig {
    AneOffloadMode mode = AneOffloadMode::full;
    AneComputeUnits compute_units = AneComputeUnits::cpu_and_ane;
    bool allow_low_precision_gpu = true;
    bool allow_cpu_fallback = true;

    std::string hidden_input_name = "hidden_states";
    std::string token_position_input_name = "token_position";
    std::string hidden_output_name = "draft_hidden";
    std::string logits_output_name = "draft_logits";
};

struct AneDrafterTelemetry {
    uint64_t total_requests = 0;
    uint64_t prime_predictions = 0;
    uint64_t draft_predictions = 0;
    uint64_t async_predictions = 0;
    uint64_t mode_skips = 0;
    uint64_t cpu_fallbacks = 0;
    uint64_t input_zero_copy_views = 0;
    uint64_t output_backing_zero_copy_hits = 0;
    double last_ane_predict_ms = 0.0;
    double total_ane_predict_ms = 0.0;
    double min_ane_predict_ms = 0.0;
    double max_ane_predict_ms = 0.0;
};

struct AnePredictResult {
    bool executed = false;
    bool used_cpu_fallback = false;
    bool used_zero_copy_input = false;
    bool used_zero_copy_output_backing = false;
    uint32_t rows_processed = 0;
    double ane_predict_ms = 0.0;
};

struct AneNamedTensorBinding {
    std::string_view name;
    const IosurfaceMetalTensor* tensor = nullptr;
};

struct AneNamedMutableTensorBinding {
    std::string_view name;
    IosurfaceMetalTensor* tensor = nullptr;
};

struct AneMilProgramBundle {
    std::vector<std::byte> mlmodel_spec;
    std::vector<std::byte> weight_blob;
};

void write_mil_mlpackage(
    const AneMilProgramBundle& bundle,
    const std::filesystem::path& mlpackage_dir);

[[nodiscard]] std::filesystem::path resolve_or_compile_cached_mil_model(
    const AneMilProgramBundle& bundle,
    const std::filesystem::path& preferred_cache_dir,
    std::string_view cache_stem);

// Minimal 4D 1x1 conv + FP16 RMSNorm MILSpec.Program builder for ANE residency and overflow tests.
[[nodiscard]] AneMilProgramBundle build_ane_conv_rmsnorm_mil_program(
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t seq_len,
    float rms_eps,
    std::span<const float> conv_weights_f32,
    std::span<const float> rms_gamma_f32,
    bool overflow_safe_rmsnorm = true,
    std::string_view input_name = "x",
    std::string_view output_name = "y");

struct DFlash2PrimeMilSpec {
    uint32_t target_hidden = 2560;
    uint32_t num_taps = 5;
    uint32_t hidden = 2560;
    uint32_t num_layers = 5;
    uint32_t kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t bucket_n = 32;
    float rms_eps = 1e-6f;

    std::vector<uint16_t> fc_weight_fp16;        // [hidden, num_taps * target_hidden]
    std::vector<uint16_t> hidden_norm_fp16;      // [hidden]
    std::vector<uint16_t> fused_kv_weight_fp16;  // [num_layers * 2 * (kv_heads * head_dim), hidden]
};

[[nodiscard]] AneMilProgramBundle build_dflash2_prime_mil_program(
    const DFlash2PrimeMilSpec& spec);

struct DFlash2FullLayerMilWeights {
    std::vector<uint16_t> input_norm_fp16;       // [H]
    std::vector<uint16_t> attn_conv_proj_fp16;   // [4 * (H / group_size), H]
    std::vector<uint16_t> attn_conv_base_fp16;   // [4 * H]
    std::vector<uint16_t> qkv_proj_fp16;         // [(q_heads + 2 * kv_heads) * head_dim, H]
    std::vector<uint16_t> q_norm_fp16;           // [head_dim]
    std::vector<uint16_t> k_norm_fp16;           // [head_dim]
    std::vector<uint16_t> o_proj_fp16;           // [H, q_heads * head_dim]
    std::vector<uint16_t> post_attn_norm_fp16;   // [H]
    std::vector<uint16_t> mlp_conv_proj_fp16;    // [4 * (H / group_size), H]
    std::vector<uint16_t> mlp_conv_base_fp16;    // [4 * H]
    std::vector<uint16_t> gate_proj_fp16;        // [intermediate_size, H]
    std::vector<uint16_t> up_proj_fp16;          // [intermediate_size, H]
    std::vector<uint16_t> down_proj_fp16;        // [H, intermediate_size]
};

struct DFlash2FullMilSpec {
    uint32_t hidden = 2560;
    uint32_t intermediate_size = 8640;
    uint32_t num_layers = 5;
    uint32_t q_heads = 16;
    uint32_t kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t sliding_window = 2048;
    uint32_t block_size = 8;
    uint32_t selector_rank = 256;
    uint32_t group_size = 16;
    float rms_eps = 1e-6f;

    std::vector<DFlash2FullLayerMilWeights> layers;
    std::vector<uint16_t> final_norm_fp16;       // [H]
    std::vector<uint16_t> selector_proj_fp16;    // [selector_rank, H]
};

[[nodiscard]] AneMilProgramBundle build_dflash2_full_mil_program(
    const DFlash2FullMilSpec& spec);

class CoreMlAneDrafter {
public:
    explicit CoreMlAneDrafter(const std::filesystem::path& model_path,
                              const AneDrafterConfig& config = {});
    CoreMlAneDrafter(std::span<const std::byte> mlprogram_spec,
                     std::span<const std::byte> weight_blob = {},
                     const AneDrafterConfig& config = {});
    ~CoreMlAneDrafter();

    CoreMlAneDrafter(const CoreMlAneDrafter&) = delete;
    CoreMlAneDrafter& operator=(const CoreMlAneDrafter&) = delete;
    CoreMlAneDrafter(CoreMlAneDrafter&& other) noexcept;
    CoreMlAneDrafter& operator=(CoreMlAneDrafter&& other) noexcept;

    void set_mode(AneOffloadMode mode) noexcept;
    [[nodiscard]] AneOffloadMode mode() const noexcept;
    [[nodiscard]] AneComputeUnits configured_compute_units() const noexcept;
    [[nodiscard]] AneComputeUnits active_compute_units() const noexcept;
    [[nodiscard]] bool should_execute(AneDrafterPhase phase) const noexcept;
    [[nodiscard]] AneResidencyReport inspect_residency() const;

    [[nodiscard]] AneDrafterTelemetry telemetry() const;
    void reset_telemetry() noexcept;

    // Synchronous multi-tensor zero-copy Core ML prediction over full IOSurface tensors.
    [[nodiscard]] AnePredictResult predict_tensors(
        AneDrafterPhase phase,
        std::span<const AneNamedTensorBinding> inputs,
        std::span<const AneNamedMutableTensorBinding> outputs,
        uint32_t rows_hint = 1);

    // Asynchronous multi-tensor zero-copy Core ML prediction over full IOSurface tensors.
    [[nodiscard]] std::future<AnePredictResult> predict_tensors_async(
        AneDrafterPhase phase,
        std::span<const AneNamedTensorBinding> inputs,
        std::span<const AneNamedMutableTensorBinding> outputs,
        uint32_t rows_hint = 1);

    // Synchronous single-row Core ML prediction over IOSurface-backed unified-memory tensors.
    [[nodiscard]] AnePredictResult predict(AneDrafterPhase phase,
                                           const IosurfaceMetalTensor& hidden_states,
                                           uint32_t token_id,
                                           uint32_t position,
                                           IosurfaceMetalTensor* draft_hidden_out,
                                           IosurfaceMetalTensor* draft_logits_out,
                                           uint32_t row_index = 0);

    // Multi-row context priming helper (runs AneDrafterPhase::prime across [0, token_ids.size())).
    [[nodiscard]] AnePredictResult prime_context(const IosurfaceMetalTensor& hidden_states,
                                                 std::span<const uint32_t> token_ids,
                                                 uint32_t start_position,
                                                 IosurfaceMetalTensor* draft_hidden_out,
                                                 IosurfaceMetalTensor* draft_logits_out);

    // Single-step speculative decode drafter helper (runs AneDrafterPhase::draft).
    [[nodiscard]] AnePredictResult draft_step(const IosurfaceMetalTensor& hidden_states,
                                              uint32_t token_id,
                                              uint32_t position,
                                              IosurfaceMetalTensor* draft_hidden_out,
                                              IosurfaceMetalTensor* draft_logits_out,
                                              uint32_t row_index = 0);

    // Asynchronous Core ML prediction using -[MLModel predictionFromFeatures:options:completionHandler:].
    [[nodiscard]] std::future<AnePredictResult> predict_async(
        AneDrafterPhase phase,
        const IosurfaceMetalTensor& hidden_states,
        uint32_t token_id,
        uint32_t position,
        IosurfaceMetalTensor* draft_hidden_out,
        IosurfaceMetalTensor* draft_logits_out,
        uint32_t row_index = 0);

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Deterministic SplitMix64 PRNG seeded from (seed, step_offset) for the 2^53 dyadic grid.
class SplitMix64Rng {
public:
    static constexpr uint64_t kGridSize = kAneCdf53GridSize;

    constexpr explicit SplitMix64Rng(uint64_t seed, uint64_t step_offset = 0) noexcept
        : state_(mix_seed(seed, step_offset)) {}

    [[nodiscard]] constexpr uint64_t next_u64() noexcept {
        ++draws_;
        state_ += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }

    // Uniform integer in {0, 1, ..., 2^53 - 1} with zero modulo bias.
    [[nodiscard]] constexpr uint64_t next_grid_u53() noexcept {
        return next_u64() >> 11u;
    }

    [[nodiscard]] constexpr uint64_t state() const noexcept { return state_; }
    [[nodiscard]] constexpr uint64_t draws_consumed() const noexcept { return draws_; }

private:
    [[nodiscard]] static constexpr uint64_t mix_seed(uint64_t seed, uint64_t step_offset) noexcept {
        uint64_t z = seed ^ (step_offset * 0xd1b54a32d192ed03ULL + 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }

    uint64_t state_ = 0;
    uint64_t draws_ = 0;
};

struct AneSamplingParams {
    float temperature = 1.0f;  // 0.0f selects deterministic greedy argmax (lowest-ID tie-break).
    uint32_t top_k = 0;        // 0 disables top-k truncation.
    float top_p = 1.0f;        // (0.0f, 1.0f] nucleus prefix threshold.
};

struct AneVerifyResult {
    std::array<uint32_t, kMaxAneDraftTokens + 1> emitted_tokens{};
    uint32_t emitted_count = 0;
    uint32_t accepted_count = 0;
    uint32_t bonus_or_replacement_token = 0;
    bool all_accepted = false;
    uint64_t rng_draws_consumed = 0;
    uint64_t final_rng_state = 0;
};

// Quantises logits (with temperature, top-k, top-p) onto the exact 2^53 integer grid.
[[nodiscard]] std::vector<uint64_t> quantise_logits_cdf53(
    std::span<const float> logits,
    const AneSamplingParams& params);

// Samples a single token on the exact 2^53 integer CDF grid using SplitMix64Rng.
[[nodiscard]] uint32_t sample_token_cdf53(
    std::span<const uint64_t> cdf53_mass_units,
    SplitMix64Rng& rng);

[[nodiscard]] uint32_t sample_logits_cdf53(
    std::span<const float> logits,
    const AneSamplingParams& params,
    SplitMix64Rng& rng);

// Exact 2^53 integer-grid lossless speculative rejection sampler from draft & target logits.
// - draft_tokens: K proposed tokens (0 < K <= 16)
// - draft_logits: K * vocab_size floats
// - target_logits: (K + 1) * vocab_size floats (rows 0..K-1 verify drafts, row K samples bonus)
[[nodiscard]] AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    std::span<const float> draft_logits,
    std::span<const float> target_logits,
    uint32_t vocab_size,
    const AneSamplingParams& draft_params,
    const AneSamplingParams& target_params,
    uint64_t seed,
    uint64_t step_offset = 0);

[[nodiscard]] inline AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    std::span<const float> draft_logits,
    std::span<const float> target_logits,
    uint32_t vocab_size,
    const AneSamplingParams& params,
    uint64_t seed,
    uint64_t step_offset = 0) {
    return verify_ane_draft_tokens_cdf53(
        draft_tokens, draft_logits, target_logits, vocab_size, params, params, seed, step_offset);
}

// Zero-copy IOSurface tensor overload (supports FP16 or FP32 draft/target logit tensors).
[[nodiscard]] AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    const IosurfaceMetalTensor& draft_logits_tensor,
    const IosurfaceMetalTensor& target_logits_tensor,
    const AneSamplingParams& params,
    uint64_t seed,
    uint64_t step_offset = 0);

// Direct probability-distribution overload on the 2^53 dyadic grid.
// Handles arbitrary/adversarial draft distributions including q_t(d_t) == 0 without division by zero.
[[nodiscard]] AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    std::span<const double> draft_probabilities,
    std::span<const double> target_probabilities,
    uint32_t vocab_size,
    uint64_t seed,
    uint64_t step_offset = 0,
    bool greedy = false);

} // namespace tokspur

#import "tokspur/ane_drafter.hpp"

#import <CoreML/MLAllComputeDevices.h>
#import <CoreML/MLCPUComputeDevice.h>
#import <CoreML/MLComputePlan.h>
#import <CoreML/MLComputePlanCost.h>
#import <CoreML/MLComputePlanDeviceUsage.h>
#import <CoreML/MLGPUComputeDevice.h>
#import <CoreML/MLModelAsset.h>
#import <CoreML/MLModelStructure.h>
#import <CoreML/MLModelStructureNeuralNetwork.h>
#import <CoreML/MLModelStructureNeuralNetworkLayer.h>
#import <CoreML/MLModelStructureProgram.h>
#import <CoreML/MLModelStructureProgramBlock.h>
#import <CoreML/MLModelStructureProgramFunction.h>
#import <CoreML/MLModelStructureProgramOperation.h>
#import <CoreML/MLNeuralEngineComputeDevice.h>
#include <mach/vm_page_size.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace tokspur {
namespace {

constexpr uint64_t kMaxSurfaceDimension = 65536ULL;

struct UInt128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    [[nodiscard]] constexpr bool operator<(const UInt128& other) const noexcept {
        return hi != other.hi ? (hi < other.hi) : (lo < other.lo);
    }
};

[[nodiscard]] constexpr UInt128 mul_u64_u64(uint64_t a, uint64_t b) noexcept {
    const uint64_t a_lo = a & 0xffffffffULL;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xffffffffULL;
    const uint64_t b_hi = b >> 32u;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid = (p0 >> 32u) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    const uint64_t hi = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
    const uint64_t lo = (mid << 32u) | (p0 & 0xffffffffULL);
    return UInt128{hi, lo};
}

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

[[nodiscard]] std::string ns_error_message(NSError* error, std::string_view fallback) {
    if (error != nil && error.localizedDescription != nil) {
        return std::string(fallback) + ": " + std::string([error.localizedDescription UTF8String]);
    }
    return std::string(fallback);
}

[[nodiscard]] MLMultiArrayDataType to_ml_dtype(AneTensorDType dtype) noexcept {
    return dtype == AneTensorDType::fp16 ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32;
}

[[nodiscard]] MLComputeUnits to_ml_compute_units(AneComputeUnits units) noexcept {
    switch (units) {
    case AneComputeUnits::cpu_only:
        return MLComputeUnitsCPUOnly;
    case AneComputeUnits::cpu_and_ane:
        return MLComputeUnitsCPUAndNeuralEngine;
    case AneComputeUnits::all:
        return MLComputeUnitsAll;
    case AneComputeUnits::cpu_and_gpu:
        return MLComputeUnitsCPUAndGPU;
    }
    return MLComputeUnitsCPUAndNeuralEngine;
}

// Minimal self-contained Protocol Buffers binary wire encoder for Core ML specifications.
class ProtoWireWriter {
public:
    void write_varint(uint64_t value) {
        while (value >= 0x80ULL) {
            bytes_.push_back(static_cast<std::byte>((value & 0x7fULL) | 0x80ULL));
            value >>= 7u;
        }
        bytes_.push_back(static_cast<std::byte>(value));
    }

    void write_tag(uint32_t field_number, uint32_t wire_type) {
        write_varint((static_cast<uint64_t>(field_number) << 3u) | static_cast<uint64_t>(wire_type));
    }

    void write_uint64_field(uint32_t field_number, uint64_t value) {
        write_tag(field_number, 0u);
        write_varint(value);
    }

    void write_bytes_field(uint32_t field_number, std::span<const std::byte> payload) {
        write_tag(field_number, 2u);
        write_varint(payload.size());
        bytes_.insert(bytes_.end(), payload.begin(), payload.end());
    }

    void write_message_field(uint32_t field_number, const ProtoWireWriter& nested) {
        write_bytes_field(field_number, nested.bytes());
    }

    void write_string_field(uint32_t field_number, std::string_view text) {
        write_tag(field_number, 2u);
        write_varint(text.size());
        const auto* ptr = reinterpret_cast<const std::byte*>(text.data());
        bytes_.insert(bytes_.end(), ptr, ptr + text.size());
    }

    void write_packed_f32_field(uint32_t field_number, std::span<const float> values) {
        write_tag(field_number, 2u);
        const size_t byte_len = values.size() * sizeof(float);
        write_varint(byte_len);
        const size_t offset = bytes_.size();
        bytes_.resize(offset + byte_len);
        if (byte_len > 0) {
            std::memcpy(bytes_.data() + offset, values.data(), byte_len);
        }
    }

    void write_packed_i64_field(uint32_t field_number, std::span<const int64_t> values) {
        ProtoWireWriter packed;
        for (int64_t v : values) {
            packed.write_varint(static_cast<uint64_t>(v));
        }
        write_bytes_field(field_number, packed.bytes());
    }

    void write_packed_bool_field(uint32_t field_number, std::span<const uint8_t> values) {
        ProtoWireWriter packed;
        for (uint8_t v : values) {
            packed.write_varint(v != 0u ? 1ULL : 0ULL);
        }
        write_bytes_field(field_number, packed.bytes());
    }

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::vector<std::byte> take() && noexcept { return std::move(bytes_); }

private:
    std::vector<std::byte> bytes_;
};

[[nodiscard]] ProtoWireWriter encode_array_feature_description(
    std::string_view name,
    std::span<const uint32_t> shape,
    AneTensorDType dtype) {
    // CoreML FeatureTypes.proto: ArrayFeatureType { repeated int64 shape = 1; ArrayDataType dataType = 2; }
    constexpr uint64_t kProtoFloat16 = 65552ULL;
    constexpr uint64_t kProtoFloat32 = 65568ULL;

    ProtoWireWriter array_type;
    for (uint32_t dim : shape) {
        array_type.write_uint64_field(1u, dim);
    }
    array_type.write_uint64_field(2u, dtype == AneTensorDType::fp16 ? kProtoFloat16 : kProtoFloat32);

    ProtoWireWriter feature_type;
    feature_type.write_message_field(5u, array_type); // ArrayFeatureType multiArrayType = 5

    ProtoWireWriter desc;
    desc.write_string_field(1u, name);
    desc.write_message_field(3u, feature_type);
    return desc;
}

[[nodiscard]] ProtoWireWriter encode_weight_params(std::span<const float> values) {
    // CoreML NeuralNetwork.proto: WeightParams { repeated float floatValue = 1; }
    ProtoWireWriter weights;
    weights.write_packed_f32_field(1u, values);
    return weights;
}

[[nodiscard]] ProtoWireWriter encode_inner_product_layer(
    std::string_view layer_name,
    std::string_view input_name,
    std::string_view output_name,
    uint32_t in_channels,
    uint32_t out_channels,
    std::span<const float> w,
    std::span<const float> b) {
    if (w.size() != static_cast<size_t>(in_channels) * static_cast<size_t>(out_channels)) {
        throw std::invalid_argument("Core ML innerProduct weight size mismatch");
    }
    if (b.size() != static_cast<size_t>(out_channels)) {
        throw std::invalid_argument("Core ML innerProduct bias size mismatch");
    }

    // InnerProductLayerParams (field 140 in NeuralNetworkLayer):
    // uint64 inputChannels = 1; uint64 outputChannels = 2; bool hasBias = 10;
    // WeightParams weights = 20; WeightParams bias = 21;
    ProtoWireWriter ip;
    ip.write_uint64_field(1u, in_channels);
    ip.write_uint64_field(2u, out_channels);
    ip.write_uint64_field(10u, 1u);
    ip.write_message_field(20u, encode_weight_params(w));
    ip.write_message_field(21u, encode_weight_params(b));

    ProtoWireWriter layer;
    layer.write_string_field(1u, layer_name);
    layer.write_string_field(2u, input_name);
    layer.write_string_field(3u, output_name);
    layer.write_message_field(140u, ip);
    return layer;
}

[[nodiscard]] ProtoWireWriter encode_add_layer(
    std::string_view layer_name,
    std::string_view lhs_input,
    std::string_view rhs_input,
    std::string_view output_name) {
    // AddLayerParams is field 230 in NeuralNetworkLayer (empty message).
    ProtoWireWriter empty_add;
    ProtoWireWriter layer;
    layer.write_string_field(1u, layer_name);
    layer.write_string_field(2u, lhs_input);
    layer.write_string_field(2u, rhs_input);
    layer.write_string_field(3u, output_name);
    layer.write_message_field(230u, empty_add);
    return layer;
}

[[nodiscard]] ProtoWireWriter encode_relu_layer(
    std::string_view layer_name,
    std::string_view input_name,
    std::string_view output_name) {
    // ActivationParams (field 130 in NeuralNetworkLayer): ActivationReLU ReLU = 10 (empty message).
    ProtoWireWriter empty_relu;
    ProtoWireWriter act;
    act.write_message_field(10u, empty_relu);

    ProtoWireWriter layer;
    layer.write_string_field(1u, layer_name);
    layer.write_string_field(2u, input_name);
    layer.write_string_field(3u, output_name);
    layer.write_message_field(130u, act);
    return layer;
}

} // namespace

uint16_t fp32_to_clamped_fp16_bits(float value, std::string_view tensor_label) {
    if (!std::isfinite(value)) {
        throw FormatError("Non-finite FP32 value encountered while converting " +
                          std::string(tensor_label) + " to FP16 for ANE");
    }
    const float clamped = std::clamp(value, -65504.0f, 65504.0f);
    return fp32_to_fp16_bits(clamped);
}

uint16_t bf16_to_clamped_fp16_bits(uint16_t bf16_bits, std::string_view tensor_label) {
    return fp32_to_clamped_fp16_bits(bf16_bits_to_fp32(bf16_bits), tensor_label);
}

// ============================================================================
// IosurfaceMetalTensor Implementation
// ============================================================================

struct IosurfaceMetalTensor::Impl {
    id<MTLDevice> device = nil;
    id<MTLBuffer> buffer = nil;
    IOSurfaceRef surface = nullptr;

    AneTensorDType dtype = AneTensorDType::fp16;
    std::vector<uint32_t> shape;
    std::vector<uint64_t> strides_elements;

    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t logical_elements = 0;
    uint32_t bytes_per_elem = 0;
    uint64_t bytes_per_row = 0;
    uint64_t row_stride_elems = 0;
    uint64_t alloc_bytes = 0;

    Impl(id<MTLDevice> mtl_device, std::span<const uint32_t> dims, AneTensorDType tensor_dtype)
        : device(mtl_device), dtype(tensor_dtype) {
        if (device == nil) {
            device = MTLCreateSystemDefaultDevice();
        }
        if (device == nil) {
            throw std::runtime_error("Metal system default device is unavailable on this host");
        }
        if (dims.empty() || dims.size() > 8u) {
            throw std::invalid_argument("IosurfaceMetalTensor shape rank must be in [1, 8]");
        }

        uint64_t outer_rows = 1ULL;
        uint64_t total_elems = 1ULL;
        for (size_t i = 0; i < dims.size(); ++i) {
            const uint32_t d = dims[i];
            if (d == 0u) {
                throw std::invalid_argument("IosurfaceMetalTensor forbids zero-length dimensions");
            }
            if (total_elems > std::numeric_limits<uint64_t>::max() / d) {
                throw std::overflow_error("IosurfaceMetalTensor element count overflow");
            }
            total_elems *= d;
            if (i + 1u < dims.size()) {
                outer_rows *= d;
            }
        }

        const uint64_t inner_cols = dims.back();
        if (outer_rows > kMaxSurfaceDimension || inner_cols > kMaxSurfaceDimension) {
            throw std::out_of_range("IosurfaceMetalTensor dimensions exceed IOSurface bounds");
        }

        shape.assign(dims.begin(), dims.end());
        rows = static_cast<uint32_t>(outer_rows);
        cols = static_cast<uint32_t>(inner_cols);
        logical_elements = total_elems;
        bytes_per_elem = ane_dtype_bytes(dtype);

        const uint64_t unaligned_row_bytes = inner_cols * static_cast<uint64_t>(bytes_per_elem);
        bytes_per_row = align_up_u64(unaligned_row_bytes, kAneRowAlignmentBytes);
        row_stride_elems = bytes_per_row / static_cast<uint64_t>(bytes_per_elem);

        strides_elements.resize(shape.size(), 1ULL);
        if (shape.size() >= 2u) {
            strides_elements[shape.size() - 2u] = row_stride_elems;
            for (size_t idx = shape.size() - 2u; idx > 0u; --idx) {
                strides_elements[idx - 1u] = strides_elements[idx] * static_cast<uint64_t>(shape[idx]);
            }
        }

        if (outer_rows > std::numeric_limits<uint64_t>::max() / bytes_per_row) {
            throw std::overflow_error("IosurfaceMetalTensor byte capacity overflow");
        }
        const uint64_t plane_bytes = outer_rows * bytes_per_row;
        const uint64_t page_bytes = align_up_u64(
            std::max<uint64_t>(static_cast<uint64_t>(vm_page_size), kAneRowAlignmentBytes),
            kAneRowAlignmentBytes);
        alloc_bytes = align_up_u64(std::max<uint64_t>(plane_bytes, kAneRowAlignmentBytes), page_bytes);

        const OSType pixel_format = dtype == AneTensorDType::fp16
                                        ? kCVPixelFormatType_OneComponent16Half
                                        : kCVPixelFormatType_OneComponent32Float;

        @autoreleasepool {
            NSDictionary* properties = @{
                (__bridge NSString*)kIOSurfaceWidth : @(cols),
                (__bridge NSString*)kIOSurfaceHeight : @(rows),
                (__bridge NSString*)kIOSurfaceBytesPerElement : @(bytes_per_elem),
                (__bridge NSString*)kIOSurfaceBytesPerRow : @(bytes_per_row),
                (__bridge NSString*)kIOSurfaceAllocSize : @(alloc_bytes),
                (__bridge NSString*)kIOSurfacePixelFormat : @(pixel_format),
            };
            surface = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
        }
        if (surface == nullptr) {
            throw std::runtime_error("IOSurfaceCreate failed to allocate shared unified-memory surface");
        }

        const size_t actual_bpr = IOSurfaceGetBytesPerRow(surface);
        const size_t actual_alloc = IOSurfaceGetAllocSize(surface);
        if (actual_bpr < bytes_per_row || (actual_bpr % kAneRowAlignmentBytes) != 0u) {
            CFRelease(surface);
            surface = nullptr;
            throw std::runtime_error("IOSurface row stride failed 64-byte alignment verification");
        }
        bytes_per_row = static_cast<uint64_t>(actual_bpr);
        row_stride_elems = bytes_per_row / static_cast<uint64_t>(bytes_per_elem);
        alloc_bytes = static_cast<uint64_t>(actual_alloc);

        if (shape.size() >= 2u) {
            strides_elements[shape.size() - 2u] = row_stride_elems;
            for (size_t idx = shape.size() - 2u; idx > 0u; --idx) {
                strides_elements[idx - 1u] = strides_elements[idx] * static_cast<uint64_t>(shape[idx]);
            }
        }

        // Deterministically zero-initialise unified pages prior to Metal/ANE sharing.
        if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess) {
            CFRelease(surface);
            surface = nullptr;
            throw std::runtime_error("IOSurfaceLock failed during tensor zero-initialisation");
        }
        void* base = IOSurfaceGetBaseAddress(surface);
        if (base != nullptr && alloc_bytes > 0) {
            std::memset(base, 0, static_cast<size_t>(alloc_bytes));
        }
        IOSurfaceUnlock(surface, 0, nullptr);

        // Bind the page-aligned IOSurface unified-memory pages zero-copy into Metal
        // using public MTLDevice newBufferWithBytesNoCopy: with IOSurface use-count pinning.
        IOSurfaceRef retained_for_metal = surface;
        CFRetain(retained_for_metal);
        IOSurfaceIncrementUseCount(retained_for_metal);
        __block bool mtl_released = false;

        @autoreleasepool {
            buffer = [device newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surface)
                                               length:static_cast<NSUInteger>(alloc_bytes)
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void* /*pointer*/, NSUInteger /*length*/) {
                                              if (!mtl_released) {
                                                  mtl_released = true;
                                                  IOSurfaceDecrementUseCount(retained_for_metal);
                                                  CFRelease(retained_for_metal);
                                              }
                                          }];
        }
        if (buffer == nil) {
            if (!mtl_released) {
                mtl_released = true;
                IOSurfaceDecrementUseCount(retained_for_metal);
                CFRelease(retained_for_metal);
            }
            CFRelease(surface);
            surface = nullptr;
            throw std::runtime_error(
                "MTLDevice newBufferWithBytesNoCopy failed to bind IOSurface shared buffer");
        }
    }

    ~Impl() {
        buffer = nil;
        if (surface != nullptr) {
            CFRelease(surface);
            surface = nullptr;
        }
    }
};

IosurfaceMetalTensor::IosurfaceMetalTensor(std::span<const uint32_t> shape, AneTensorDType dtype)
    : impl_(std::make_shared<Impl>(nil, shape, dtype)) {}

IosurfaceMetalTensor::IosurfaceMetalTensor(uint32_t rows, uint32_t cols, AneTensorDType dtype)
    : IosurfaceMetalTensor(std::array<uint32_t, 2>{rows, cols}, dtype) {}

IosurfaceMetalTensor::IosurfaceMetalTensor(void* bridged_mtl_device,
                                           std::span<const uint32_t> shape,
                                           AneTensorDType dtype)
    : impl_(std::make_shared<Impl>((__bridge id<MTLDevice>)bridged_mtl_device, shape, dtype)) {}

IosurfaceMetalTensor::IosurfaceMetalTensor(void* bridged_mtl_device,
                                           uint32_t rows,
                                           uint32_t cols,
                                           AneTensorDType dtype)
    : IosurfaceMetalTensor(bridged_mtl_device, std::array<uint32_t, 2>{rows, cols}, dtype) {}

IosurfaceMetalTensor::~IosurfaceMetalTensor() = default;
IosurfaceMetalTensor::IosurfaceMetalTensor(IosurfaceMetalTensor&&) noexcept = default;
IosurfaceMetalTensor& IosurfaceMetalTensor::operator=(IosurfaceMetalTensor&&) noexcept = default;

AneTensorDType IosurfaceMetalTensor::dtype() const noexcept {
    return impl_ ? impl_->dtype : AneTensorDType::fp16;
}
std::span<const uint32_t> IosurfaceMetalTensor::shape() const noexcept {
    return impl_ ? std::span<const uint32_t>(impl_->shape) : std::span<const uint32_t>{};
}
std::span<const uint64_t> IosurfaceMetalTensor::strides_elements() const noexcept {
    return impl_ ? std::span<const uint64_t>(impl_->strides_elements) : std::span<const uint64_t>{};
}
uint32_t IosurfaceMetalTensor::rows() const noexcept { return impl_ ? impl_->rows : 0u; }
uint32_t IosurfaceMetalTensor::cols() const noexcept { return impl_ ? impl_->cols : 0u; }
uint64_t IosurfaceMetalTensor::logical_element_count() const noexcept {
    return impl_ ? impl_->logical_elements : 0ULL;
}
uint32_t IosurfaceMetalTensor::bytes_per_element() const noexcept {
    return impl_ ? impl_->bytes_per_elem : 0u;
}
uint64_t IosurfaceMetalTensor::bytes_per_row() const noexcept {
    return impl_ ? impl_->bytes_per_row : 0ULL;
}
uint64_t IosurfaceMetalTensor::row_stride_elements() const noexcept {
    return impl_ ? impl_->row_stride_elems : 0ULL;
}
uint64_t IosurfaceMetalTensor::alloc_size_bytes() const noexcept {
    return impl_ ? impl_->alloc_bytes : 0ULL;
}

IOSurfaceRef IosurfaceMetalTensor::iosurface() const noexcept {
    return impl_ ? impl_->surface : nullptr;
}

void* IosurfaceMetalTensor::base_address() noexcept {
    return impl_ && impl_->surface ? IOSurfaceGetBaseAddress(impl_->surface) : nullptr;
}

const void* IosurfaceMetalTensor::base_address() const noexcept {
    return impl_ && impl_->surface ? IOSurfaceGetBaseAddress(impl_->surface) : nullptr;
}

void* IosurfaceMetalTensor::metal_buffer_contents() const noexcept {
    return impl_ && impl_->buffer != nil ? [impl_->buffer contents] : nullptr;
}

bool IosurfaceMetalTensor::is_unified_zero_copy() const noexcept {
    const void* surf_ptr = base_address();
    const void* mtl_ptr = metal_buffer_contents();
    return surf_ptr != nullptr && surf_ptr == mtl_ptr &&
           [impl_->buffer storageMode] == MTLStorageModeShared;
}

void IosurfaceMetalTensor::lock_cpu_read() const {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot lock moved-from IosurfaceMetalTensor");
    }
    if (IOSurfaceLock(impl_->surface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
        throw std::runtime_error("IOSurfaceLock(kIOSurfaceLockReadOnly) failed");
    }
}

void IosurfaceMetalTensor::unlock_cpu_read() const noexcept {
    if (impl_ && impl_->surface != nullptr) {
        (void)IOSurfaceUnlock(impl_->surface, kIOSurfaceLockReadOnly, nullptr);
    }
}

void IosurfaceMetalTensor::lock_cpu_write() {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot lock moved-from IosurfaceMetalTensor");
    }
    if (IOSurfaceLock(impl_->surface, 0, nullptr) != kIOReturnSuccess) {
        throw std::runtime_error("IOSurfaceLock(read-write) failed");
    }
}

void IosurfaceMetalTensor::unlock_cpu_write() noexcept {
    if (impl_ && impl_->surface != nullptr) {
        (void)IOSurfaceUnlock(impl_->surface, 0, nullptr);
    }
}

void* IosurfaceMetalTensor::bridged_metal_buffer() const noexcept {
    return impl_ ? (__bridge void*)impl_->buffer : nullptr;
}

void* IosurfaceMetalTensor::bridged_metal_device() const noexcept {
    return impl_ ? (__bridge void*)impl_->device : nullptr;
}

std::shared_ptr<void> IosurfaceMetalTensor::keepalive_token() const noexcept {
    return impl_;
}

CVPixelBufferRef IosurfaceMetalTensor::create_pixel_buffer() const {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot create CVPixelBuffer from moved-from IosurfaceMetalTensor");
    }
    CVPixelBufferRef pixel_buffer = nullptr;
    const CVReturn status = CVPixelBufferCreateWithIOSurface(
        kCFAllocatorDefault, impl_->surface, nullptr, &pixel_buffer);
    if (status != kCVReturnSuccess || pixel_buffer == nullptr) {
        throw std::runtime_error("CVPixelBufferCreateWithIOSurface failed for tensor surface");
    }
    return pixel_buffer;
}

CFTypeRef IosurfaceMetalTensor::create_cf_multi_array_view() const {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot create MLMultiArray from moved-from IosurfaceMetalTensor");
    }
    @autoreleasepool {
        NSMutableArray<NSNumber*>* ns_shape =
            [NSMutableArray arrayWithCapacity:impl_->shape.size()];
        for (uint32_t dim : impl_->shape) {
            [ns_shape addObject:@(dim)];
        }

        NSMutableArray<NSNumber*>* ns_strides =
            [NSMutableArray arrayWithCapacity:impl_->strides_elements.size()];
        for (uint64_t st : impl_->strides_elements) {
            [ns_strides addObject:@(st)];
        }

        void* ptr = IOSurfaceGetBaseAddress(impl_->surface);
        if (ptr == nullptr) {
            throw std::runtime_error("IOSurfaceGetBaseAddress returned null");
        }

        IOSurfaceRef retained_surface = impl_->surface;
        CFRetain(retained_surface);
        IOSurfaceIncrementUseCount(retained_surface);
        __block bool released = false;

        NSError* error = nil;
        MLMultiArray* view =
            [[MLMultiArray alloc] initWithDataPointer:ptr
                                                shape:ns_shape
                                             dataType:to_ml_dtype(impl_->dtype)
                                              strides:ns_strides
                                          deallocator:^(void* /*bytes*/) {
                                              if (!released) {
                                                  released = true;
                                                  IOSurfaceDecrementUseCount(retained_surface);
                                                  CFRelease(retained_surface);
                                              }
                                          }
                                                error:&error];
        if (view == nil) {
            if (!released) {
                released = true;
                IOSurfaceDecrementUseCount(retained_surface);
                CFRelease(retained_surface);
            }
            throw std::runtime_error(
                ns_error_message(error, "MLMultiArray initWithDataPointer failed"));
        }
        return CFBridgingRetain(view);
    }
}

CFTypeRef IosurfaceMetalTensor::create_cf_row_multi_array_view(uint32_t row) const {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot create row MLMultiArray from moved-from tensor");
    }
    if (row >= impl_->rows) {
        throw std::out_of_range("Row index out of bounds in create_row_multi_array_view");
    }
    @autoreleasepool {
        auto* base_bytes = static_cast<std::byte*>(IOSurfaceGetBaseAddress(impl_->surface));
        if (base_bytes == nullptr) {
            throw std::runtime_error("IOSurfaceGetBaseAddress returned null");
        }
        void* row_ptr = base_bytes + static_cast<size_t>(row) * static_cast<size_t>(impl_->bytes_per_row);

        IOSurfaceRef retained_surface = impl_->surface;
        CFRetain(retained_surface);
        IOSurfaceIncrementUseCount(retained_surface);
        __block bool released = false;

        NSError* error = nil;
        MLMultiArray* view =
            [[MLMultiArray alloc] initWithDataPointer:row_ptr
                                                shape:@[ @(impl_->cols) ]
                                             dataType:to_ml_dtype(impl_->dtype)
                                              strides:@[ @1 ]
                                          deallocator:^(void* /*bytes*/) {
                                              if (!released) {
                                                  released = true;
                                                  IOSurfaceDecrementUseCount(retained_surface);
                                                  CFRelease(retained_surface);
                                              }
                                          }
                                                error:&error];
        if (view == nil) {
            if (!released) {
                released = true;
                IOSurfaceDecrementUseCount(retained_surface);
                CFRelease(retained_surface);
            }
            throw std::runtime_error(
                ns_error_message(error, "MLMultiArray row initWithDataPointer failed"));
        }
        return CFBridgingRetain(view);
    }
}

CFTypeRef IosurfaceMetalTensor::create_cf_pixel_buffer_multi_array() const {
    if (!impl_ || impl_->surface == nullptr) {
        throw std::logic_error("Cannot create pixel-buffer MLMultiArray from moved-from tensor");
    }
    if (impl_->dtype != AneTensorDType::fp16) {
        throw std::invalid_argument(
            "Core ML initWithPixelBuffer:shape: requires FP16 (OneComponent16Half) tensor");
    }
    @autoreleasepool {
        CVPixelBufferRef px = create_pixel_buffer();
        NSMutableArray<NSNumber*>* ns_shape = [NSMutableArray array];
        if (impl_->shape.size() == 1u) {
            [ns_shape addObject:@1];
            [ns_shape addObject:@(impl_->cols)];
        } else {
            for (uint32_t dim : impl_->shape) {
                [ns_shape addObject:@(dim)];
            }
        }
        MLMultiArray* view = [[MLMultiArray alloc] initWithPixelBuffer:px shape:ns_shape];
        CVPixelBufferRelease(px);
        if (view == nil) {
            throw std::runtime_error("MLMultiArray initWithPixelBuffer:shape: returned nil");
        }
        return CFBridgingRetain(view);
    }
}

// --- CpuReadGuard ---

IosurfaceMetalTensor::CpuReadGuard::CpuReadGuard(const IosurfaceMetalTensor& tensor)
    : tensor_(&tensor) {
    tensor_->lock_cpu_read();
}

IosurfaceMetalTensor::CpuReadGuard::~CpuReadGuard() noexcept { unlock(); }

IosurfaceMetalTensor::CpuReadGuard::CpuReadGuard(CpuReadGuard&& other) noexcept
    : tensor_(std::exchange(other.tensor_, nullptr)) {}

IosurfaceMetalTensor::CpuReadGuard& IosurfaceMetalTensor::CpuReadGuard::operator=(
    CpuReadGuard&& other) noexcept {
    if (this != &other) {
        unlock();
        tensor_ = std::exchange(other.tensor_, nullptr);
    }
    return *this;
}

void IosurfaceMetalTensor::CpuReadGuard::unlock() noexcept {
    if (tensor_ != nullptr) {
        tensor_->unlock_cpu_read();
        tensor_ = nullptr;
    }
}

const void* IosurfaceMetalTensor::CpuReadGuard::base_address() const noexcept {
    return tensor_ != nullptr ? tensor_->base_address() : nullptr;
}

const void* IosurfaceMetalTensor::CpuReadGuard::row_ptr(uint32_t row) const {
    if (tensor_ == nullptr) {
        throw std::logic_error("CpuReadGuard is unlocked");
    }
    if (row >= tensor_->rows()) {
        throw std::out_of_range("Row index out of bounds in CpuReadGuard::row_ptr");
    }
    const auto* base = static_cast<const std::byte*>(tensor_->base_address());
    return base + static_cast<size_t>(row) * static_cast<size_t>(tensor_->bytes_per_row());
}

float IosurfaceMetalTensor::CpuReadGuard::read_f32(uint32_t row, uint32_t col) const {
    const void* rptr = row_ptr(row);
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuReadGuard::read_f32");
    }
    if (tensor_->dtype() == AneTensorDType::fp32) {
        return static_cast<const float*>(rptr)[col];
    }
    return fp16_bits_to_fp32(static_cast<const uint16_t*>(rptr)[col]);
}

uint16_t IosurfaceMetalTensor::CpuReadGuard::read_fp16_bits(uint32_t row, uint32_t col) const {
    const void* rptr = row_ptr(row);
    if (tensor_->dtype() != AneTensorDType::fp16) {
        throw std::logic_error("CpuReadGuard::read_fp16_bits requires an FP16 tensor");
    }
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuReadGuard::read_fp16_bits");
    }
    return static_cast<const uint16_t*>(rptr)[col];
}

void IosurfaceMetalTensor::CpuReadGuard::read_row_as_f32(
    uint32_t row, std::span<float> destination) const {
    const void* rptr = row_ptr(row);
    if (destination.size() != tensor_->cols()) {
        throw std::out_of_range("Destination span length mismatch in CpuReadGuard::read_row_as_f32");
    }
    if (tensor_->dtype() == AneTensorDType::fp32) {
        std::memcpy(destination.data(), rptr, destination.size() * sizeof(float));
        return;
    }
    const auto* half_ptr = static_cast<const uint16_t*>(rptr);
    for (size_t c = 0; c < destination.size(); ++c) {
        destination[c] = fp16_bits_to_fp32(half_ptr[c]);
    }
}

// --- CpuWriteGuard ---

IosurfaceMetalTensor::CpuWriteGuard::CpuWriteGuard(IosurfaceMetalTensor& tensor)
    : tensor_(&tensor) {
    tensor_->lock_cpu_write();
}

IosurfaceMetalTensor::CpuWriteGuard::~CpuWriteGuard() noexcept { unlock(); }

IosurfaceMetalTensor::CpuWriteGuard::CpuWriteGuard(CpuWriteGuard&& other) noexcept
    : tensor_(std::exchange(other.tensor_, nullptr)) {}

IosurfaceMetalTensor::CpuWriteGuard& IosurfaceMetalTensor::CpuWriteGuard::operator=(
    CpuWriteGuard&& other) noexcept {
    if (this != &other) {
        unlock();
        tensor_ = std::exchange(other.tensor_, nullptr);
    }
    return *this;
}

void IosurfaceMetalTensor::CpuWriteGuard::unlock() noexcept {
    if (tensor_ != nullptr) {
        tensor_->unlock_cpu_write();
        tensor_ = nullptr;
    }
}

void* IosurfaceMetalTensor::CpuWriteGuard::base_address() const noexcept {
    return tensor_ != nullptr ? tensor_->base_address() : nullptr;
}

void* IosurfaceMetalTensor::CpuWriteGuard::row_ptr(uint32_t row) const {
    if (tensor_ == nullptr) {
        throw std::logic_error("CpuWriteGuard is unlocked");
    }
    if (row >= tensor_->rows()) {
        throw std::out_of_range("Row index out of bounds in CpuWriteGuard::row_ptr");
    }
    auto* base = static_cast<std::byte*>(tensor_->base_address());
    return base + static_cast<size_t>(row) * static_cast<size_t>(tensor_->bytes_per_row());
}

float IosurfaceMetalTensor::CpuWriteGuard::read_f32(uint32_t row, uint32_t col) const {
    const void* rptr = row_ptr(row);
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuWriteGuard::read_f32");
    }
    if (tensor_->dtype() == AneTensorDType::fp32) {
        return static_cast<const float*>(rptr)[col];
    }
    return fp16_bits_to_fp32(static_cast<const uint16_t*>(rptr)[col]);
}

uint16_t IosurfaceMetalTensor::CpuWriteGuard::read_fp16_bits(uint32_t row, uint32_t col) const {
    const void* rptr = row_ptr(row);
    if (tensor_->dtype() != AneTensorDType::fp16) {
        throw std::logic_error("CpuWriteGuard::read_fp16_bits requires an FP16 tensor");
    }
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuWriteGuard::read_fp16_bits");
    }
    return static_cast<const uint16_t*>(rptr)[col];
}

void IosurfaceMetalTensor::CpuWriteGuard::write_f32(uint32_t row, uint32_t col, float value) const {
    void* rptr = row_ptr(row);
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuWriteGuard::write_f32");
    }
    if (tensor_->dtype() == AneTensorDType::fp32) {
        static_cast<float*>(rptr)[col] = value;
    } else {
        static_cast<uint16_t*>(rptr)[col] = fp32_to_fp16_bits(value);
    }
}

void IosurfaceMetalTensor::CpuWriteGuard::write_fp16_bits(
    uint32_t row, uint32_t col, uint16_t bits) const {
    void* rptr = row_ptr(row);
    if (tensor_->dtype() != AneTensorDType::fp16) {
        throw std::logic_error("CpuWriteGuard::write_fp16_bits requires an FP16 tensor");
    }
    if (col >= tensor_->cols()) {
        throw std::out_of_range("Column index out of bounds in CpuWriteGuard::write_fp16_bits");
    }
    static_cast<uint16_t*>(rptr)[col] = bits;
}

void IosurfaceMetalTensor::CpuWriteGuard::write_row_from_f32(
    uint32_t row, std::span<const float> source) const {
    void* rptr = row_ptr(row);
    if (source.size() != tensor_->cols()) {
        throw std::out_of_range("Source span length mismatch in CpuWriteGuard::write_row_from_f32");
    }
    if (tensor_->dtype() == AneTensorDType::fp32) {
        std::memcpy(rptr, source.data(), source.size() * sizeof(float));
        return;
    }
    auto* half_ptr = static_cast<uint16_t*>(rptr);
    for (size_t c = 0; c < source.size(); ++c) {
        half_ptr[c] = fp32_to_fp16_bits(source[c]);
    }
}

// ============================================================================
// Policy Helpers, Hardware Discovery & Core ML Model Compilation
// ============================================================================

AneOffloadMode parse_ane_offload_mode(std::string_view text) {
    if (text == "off" || text == "0") return AneOffloadMode::off;
    if (text == "prime_only" || text == "prime-only" || text == "1") return AneOffloadMode::prime_only;
    if (text == "full" || text == "2") return AneOffloadMode::full;
    throw std::invalid_argument("Unsupported ANE offload mode: expected off, prime-only, or full");
}

std::string_view ane_offload_mode_name(AneOffloadMode mode) noexcept {
    switch (mode) {
    case AneOffloadMode::off:
        return "off";
    case AneOffloadMode::prime_only:
        return "prime_only";
    case AneOffloadMode::full:
        return "full";
    }
    return "off";
}

AneComputeUnits parse_ane_compute_units(std::string_view text) {
    if (text == "cpu_only") return AneComputeUnits::cpu_only;
    if (text == "cpu_and_ane") return AneComputeUnits::cpu_and_ane;
    if (text == "all") return AneComputeUnits::all;
    if (text == "cpu_and_gpu") return AneComputeUnits::cpu_and_gpu;
    throw std::invalid_argument(
        "Unsupported ANE compute units: expected cpu_only, cpu_and_ane, cpu_and_gpu, or all");
}

std::string_view ane_compute_units_name(AneComputeUnits units) noexcept {
    switch (units) {
    case AneComputeUnits::cpu_only:
        return "cpu_only";
    case AneComputeUnits::cpu_and_ane:
        return "cpu_and_ane";
    case AneComputeUnits::all:
        return "all";
    case AneComputeUnits::cpu_and_gpu:
        return "cpu_and_gpu";
    }
    return "cpu_and_ane";
}

AneHardwareInfo query_ane_hardware_info() {
    AneHardwareInfo info;
    @autoreleasepool {
        id<MTLDevice> mtl = MTLCreateSystemDefaultDevice();
        if (mtl != nil) {
            info.unified_memory_metal_available = [mtl hasUnifiedMemory];
            if (mtl.name != nil) {
                info.metal_device_name = [mtl.name UTF8String];
            }
        }
        NSArray<id<MLComputeDeviceProtocol>>* devices = MLAllComputeDevices();
        for (id<MLComputeDeviceProtocol> dev in devices) {
            if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                auto* ane_dev = static_cast<MLNeuralEngineComputeDevice*>(dev);
                info.neural_engine_available = true;
                info.neural_engine_core_count =
                    static_cast<uint32_t>(std::max<NSInteger>(0, ane_dev.totalCoreCount));
            }
        }
    }
    return info;
}

namespace {

[[nodiscard]] std::string next_ane_temp_token() {
    static std::atomic<uint64_t> counter{0};
    const auto nanos = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto seq = counter.fetch_add(1u, std::memory_order_relaxed);
    return std::to_string(static_cast<uint64_t>(::getpid())) + "_" +
           std::to_string(nanos) + "_" + std::to_string(seq);
}

[[nodiscard]] bool looks_like_compiled_mlmodelc_bundle(const std::filesystem::path& dir_path) {
    static constexpr std::array<std::string_view, 6> kMarkers{
        "coremldata.bin", "metadata.json", "model.mil",
        "model.espresso.net", "weights", "analytics"};
    std::error_code ec;
    bool has_any_entry = false;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        if (ec) return false;
        has_any_entry = true;
        const std::string name = entry.path().filename().string();
        for (std::string_view marker : kMarkers) {
            if (name == marker) return true;
        }
    }
    return !has_any_entry;
}

} // namespace

std::filesystem::path compile_coreml_model(
    const std::filesystem::path& source_model_path,
    const std::filesystem::path& destination_mlmodelc_path) {
    if (!std::filesystem::exists(source_model_path)) {
        throw std::invalid_argument("Core ML source model path does not exist: " +
                                    source_model_path.string());
    }
    const std::string src_ext = source_model_path.extension().string();
    if (src_ext != ".mlmodel" && src_ext != ".mlpackage") {
        throw std::invalid_argument(
            "Core ML source path must end with .mlmodel or .mlpackage: " +
            source_model_path.string());
    }

    std::filesystem::path target_path = destination_mlmodelc_path;
    if (target_path.empty()) {
        target_path = source_model_path.parent_path() /
                      (source_model_path.stem().string() + ".mlmodelc");
    } else if (!target_path.has_filename() && target_path.has_parent_path()) {
        target_path = target_path.parent_path();
    }

    if (target_path.filename().empty() || target_path.extension() != ".mlmodelc") {
        throw std::invalid_argument(
            "Core ML compiled destination must end with .mlmodelc: " + target_path.string());
    }

    std::error_code ec;
    const auto canon_src = std::filesystem::weakly_canonical(source_model_path, ec);
    ec.clear();
    const auto canon_dst = std::filesystem::weakly_canonical(target_path, ec);
    if (!ec && !canon_src.empty() && canon_src == canon_dst) {
        throw std::invalid_argument(
            "Core ML compiled destination must differ from source model path");
    }

    ec.clear();
    const auto dst_status = std::filesystem::symlink_status(target_path, ec);
    if (std::filesystem::is_symlink(dst_status)) {
        throw std::invalid_argument(
            "Core ML compiled destination must not be a symlink: " + target_path.string());
    }
    const bool existing_bundle = std::filesystem::exists(dst_status);
    if (existing_bundle) {
        if (!std::filesystem::is_directory(dst_status)) {
            throw std::invalid_argument(
                "Existing Core ML destination is not a directory bundle: " +
                target_path.string());
        }
        if (!looks_like_compiled_mlmodelc_bundle(target_path)) {
            throw std::invalid_argument(
                "Refusing to overwrite non-empty directory without Core ML bundle artefacts: " +
                target_path.string());
        }
    }

    const std::filesystem::path parent_dir =
        target_path.has_parent_path() ? target_path.parent_path()
                                      : std::filesystem::current_path();
    ec.clear();
    if (!std::filesystem::exists(parent_dir, ec)) {
        std::filesystem::create_directories(parent_dir, ec);
        if (ec) {
            throw std::runtime_error(
                "Failed to create parent directory for compiled .mlmodelc bundle: " +
                ec.message());
        }
    } else if (!std::filesystem::is_directory(parent_dir, ec)) {
        throw std::invalid_argument(
            "Parent path for compiled .mlmodelc bundle is not a directory: " +
            parent_dir.string());
    }

    __block NSURL* compiled_temp_url = nil;
    __block NSError* compile_error = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    @autoreleasepool {
        NSString* ns_src = [NSString stringWithUTF8String:source_model_path.c_str()];
        NSURL* src_url = [NSURL fileURLWithPath:ns_src];
        [MLModel compileModelAtURL:src_url
                 completionHandler:^(NSURL* _Nullable model_url, NSError* _Nullable error) {
                     compiled_temp_url = model_url;
                     compile_error = error;
                     dispatch_semaphore_signal(sem);
                 }];
    }
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    if (compiled_temp_url == nil) {
        throw std::runtime_error(
            ns_error_message(compile_error, "MLModel compileModelAtURL failed"));
    }

    const std::filesystem::path temp_compiled_path([compiled_temp_url.path UTF8String]);
    struct TempCleanupGuard {
        std::filesystem::path path;
        ~TempCleanupGuard() {
            if (!path.empty()) {
                std::error_code cleanup_ec;
                std::filesystem::remove_all(path, cleanup_ec);
            }
        }
    } temp_guard{temp_compiled_path};

    // Stage the compiled bundle alongside target_path first so the existing bundle is never
    // deleted before its replacement is complete on the target filesystem.
    const std::string token = next_ane_temp_token();
    const std::filesystem::path stage_path =
        parent_dir / (".tokspur_stage_" + target_path.filename().string() + "_" + token);
    TempCleanupGuard stage_guard{stage_path};

    ec.clear();
    std::filesystem::rename(temp_compiled_path, stage_path, ec);
    if (!ec) {
        temp_guard.path.clear();
    } else {
        ec.clear();
        std::filesystem::copy(temp_compiled_path, stage_path,
                              std::filesystem::copy_options::recursive, ec);
        if (ec) {
            throw std::runtime_error("Failed to stage compiled .mlmodelc bundle: " +
                                     ec.message());
        }
    }

    if (!std::filesystem::is_directory(stage_path, ec) ||
        !looks_like_compiled_mlmodelc_bundle(stage_path)) {
        throw std::runtime_error("Staged Core ML bundle failed integrity verification");
    }

    if (std::filesystem::exists(target_path, ec)) {
        const std::filesystem::path backup_path =
            parent_dir / (".tokspur_backup_" + target_path.filename().string() + "_" + token);
        ec.clear();
        std::filesystem::rename(target_path, backup_path, ec);
        if (ec) {
            throw std::runtime_error(
                "Failed to move existing .mlmodelc bundle aside before replacement: " +
                ec.message());
        }
        ec.clear();
        std::filesystem::rename(stage_path, target_path, ec);
        if (ec) {
            std::error_code rollback_ec;
            std::filesystem::rename(backup_path, target_path, rollback_ec);
            throw std::runtime_error("Failed to activate staged .mlmodelc bundle: " +
                                     ec.message());
        }
        stage_guard.path.clear();
        std::error_code cleanup_ec;
        std::filesystem::remove_all(backup_path, cleanup_ec);
    } else {
        ec.clear();
        std::filesystem::rename(stage_path, target_path, ec);
        if (ec) {
            throw std::runtime_error("Failed to install staged .mlmodelc bundle: " +
                                     ec.message());
        }
        stage_guard.path.clear();
    }
    return target_path;
}

// ============================================================================
// Public MLComputePlan Residency Inspection & Startup Gate
// ============================================================================

namespace {

[[nodiscard]] MLModelAsset* create_in_memory_model_asset(
    std::span<const std::byte> mlprogram_spec,
    std::span<const std::byte> weight_blob) {
    if (mlprogram_spec.empty()) {
        throw FormatError("In-memory Core ML specification must not be empty");
    }
    NSData* spec_data = [NSData dataWithBytes:mlprogram_spec.data()
                                       length:mlprogram_spec.size()];
    NSError* err = nil;
    MLModelAsset* asset = nil;
    if (!weight_blob.empty()) {
        NSData* blob_data = [NSData dataWithBytes:weight_blob.data()
                                           length:weight_blob.size()];
        NSURL* weight_key = [NSURL URLWithString:@"weights/weight.bin"];
        NSDictionary<NSURL*, NSData*>* mapping = @{ weight_key : blob_data };
        asset = [MLModelAsset modelAssetWithSpecificationData:spec_data
                                                  blobMapping:mapping
                                                        error:&err];
    } else {
        asset = [MLModelAsset modelAssetWithSpecificationData:spec_data
                                                        error:&err];
    }
    if (asset == nil) {
        throw FormatError(ns_error_message(err, "MLModelAsset construction failed"));
    }
    return asset;
}

[[nodiscard]] std::string strip_mil_opset_prefix(std::string_view op_name) {
    const size_t dot = op_name.rfind('.');
    const std::string_view bare = (dot == std::string_view::npos) ? op_name : op_name.substr(dot + 1u);
    std::string lower;
    lower.reserve(bare.size());
    for (char c : bare) {
        lower.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    }
    return lower;
}

[[nodiscard]] bool is_heavy_compute_op_name(std::string_view bare_lower) noexcept {
    return bare_lower == "conv" ||
           bare_lower == "convolution" ||
           bare_lower == "matmul" ||
           bare_lower == "batchedmatmul" ||
           bare_lower == "linear" ||
           bare_lower == "inner_product" ||
           bare_lower == "innerproduct";
}

void accumulate_program_block_residency(
    MLComputePlan* plan,
    MLModelStructureProgramBlock* block,
    AneResidencyReport& report,
    double& total_weight,
    double& ane_weight) {
    if (block == nil) return;
    for (MLModelStructureProgramOperation* op in block.operations) {
        const std::string raw_name =
            op.operatorName != nil ? std::string([op.operatorName UTF8String]) : std::string{};
        const std::string bare = strip_mil_opset_prefix(raw_name);
        if (bare != "const") {
            ++report.total_ops;
            MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:op];
            MLComputePlanCost* cost = [plan estimatedCostOfMLProgramOperation:op];
            const double w =
                (cost != nil && std::isfinite(cost.weight) && cost.weight > 0.0) ? cost.weight : 0.0;
            total_weight += w;

            id<MLComputeDeviceProtocol> pref = usage != nil ? usage.preferredComputeDevice : nil;
            if (pref != nil && [pref isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                ++report.ane_ops;
                ane_weight += w;
            } else if (pref != nil && [pref isKindOfClass:[MLGPUComputeDevice class]]) {
                ++report.gpu_ops;
            } else {
                ++report.cpu_fallback_ops;
                if (is_heavy_compute_op_name(bare)) {
                    ++report.heavy_cpu_fallback_ops;
                    if (report.first_heavy_cpu_op.empty()) {
                        report.first_heavy_cpu_op = raw_name.empty() ? bare : raw_name;
                    }
                }
            }
        }
        for (MLModelStructureProgramBlock* nested in op.blocks) {
            accumulate_program_block_residency(plan, nested, report, total_weight, ane_weight);
        }
    }
}

[[nodiscard]] AneResidencyReport summarise_compute_plan(MLComputePlan* plan) {
    const AneHardwareInfo hw = query_ane_hardware_info();
    AneResidencyReport report{};
    report.neural_engine_available = hw.neural_engine_available;
    report.neural_engine_core_count = hw.neural_engine_core_count;
    if (plan == nil || plan.modelStructure == nil) {
        return report;
    }

    if (plan.modelStructure.program != nil) {
        double total_weight = 0.0;
        double ane_weight = 0.0;
        NSDictionary<NSString*, MLModelStructureProgramFunction*>* fns =
            plan.modelStructure.program.functions;
        for (NSString* fn_name in fns) {
            MLModelStructureProgramFunction* fn = fns[fn_name];
            accumulate_program_block_residency(plan, fn.block, report, total_weight, ane_weight);
        }
        if (report.total_ops == 0u) {
            report.ane_cost_fraction = 0.0;
        } else if (total_weight > 0.0) {
            report.ane_cost_fraction = ane_weight / total_weight;
        } else {
            report.ane_cost_fraction =
                static_cast<double>(report.ane_ops) / static_cast<double>(report.total_ops);
        }
        return report;
    }

    if (plan.modelStructure.neuralNetwork != nil) {
        for (MLModelStructureNeuralNetworkLayer* layer in plan.modelStructure.neuralNetwork.layers) {
            ++report.total_ops;
            MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForNeuralNetworkLayer:layer];
            id<MLComputeDeviceProtocol> pref = usage != nil ? usage.preferredComputeDevice : nil;
            if (pref != nil && [pref isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                ++report.ane_ops;
            } else if (pref != nil && [pref isKindOfClass:[MLGPUComputeDevice class]]) {
                ++report.gpu_ops;
            } else {
                ++report.cpu_fallback_ops;
                const std::string raw_type =
                    layer.type != nil ? std::string([layer.type UTF8String]) : std::string{};
                const std::string bare = strip_mil_opset_prefix(raw_type);
                if (is_heavy_compute_op_name(bare)) {
                    ++report.heavy_cpu_fallback_ops;
                    if (report.first_heavy_cpu_op.empty()) {
                        report.first_heavy_cpu_op =
                            layer.name != nil ? std::string([layer.name UTF8String]) : bare;
                    }
                }
            }
        }
        report.ane_cost_fraction = report.total_ops > 0u
            ? static_cast<double>(report.ane_ops) / static_cast<double>(report.total_ops)
            : 0.0;
    }
    return report;
}

[[nodiscard]] AneResidencyReport inspect_compute_plan_for_asset(
    MLModelAsset* asset,
    AneComputeUnits compute_units) {
    if (asset == nil) {
        throw FormatError("Cannot inspect MLComputePlan for nil MLModelAsset");
    }
    __block MLComputePlan* loaded_plan = nil;
    __block NSError* plan_error = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    @autoreleasepool {
        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = to_ml_compute_units(compute_units);
        [MLComputePlan loadModelAsset:asset
                        configuration:cfg
                    completionHandler:^(MLComputePlan* _Nullable plan, NSError* _Nullable err) {
                        loaded_plan = plan;
                        plan_error = err;
                        dispatch_semaphore_signal(sem);
                    }];
    }
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (loaded_plan == nil) {
        throw FormatError(ns_error_message(plan_error, "MLComputePlan loadModelAsset failed"));
    }
    @autoreleasepool {
        return summarise_compute_plan(loaded_plan);
    }
}

} // namespace

AneResidencyReport inspect_ane_residency(
    const std::filesystem::path& model_path,
    AneComputeUnits compute_units) {
    if (!std::filesystem::exists(model_path)) {
        throw FormatError("Cannot inspect ANE residency for missing path: " + model_path.string());
    }
    std::filesystem::path compiled_path = model_path;
    struct TempDirGuard {
        std::filesystem::path path;
        ~TempDirGuard() {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
        }
    } temp_guard;

    const std::string ext = model_path.extension().string();
    if (ext == ".mlmodel" || ext == ".mlpackage") {
        const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() /
            ("tokspur_plan_" + next_ane_temp_token() + ".mlmodelc");
        compiled_path = compile_coreml_model(model_path, temp_dir);
        temp_guard.path = compiled_path;
    } else if (ext != ".mlmodelc") {
        throw FormatError("inspect_ane_residency expects .mlmodelc, .mlpackage, or .mlmodel: " +
                          model_path.string());
    }

    __block MLComputePlan* loaded_plan = nil;
    __block NSError* plan_error = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:compiled_path.c_str()]];
        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = to_ml_compute_units(compute_units);
        [MLComputePlan loadContentsOfURL:url
                           configuration:cfg
                       completionHandler:^(MLComputePlan* _Nullable plan, NSError* _Nullable err) {
                           loaded_plan = plan;
                           plan_error = err;
                           dispatch_semaphore_signal(sem);
                       }];
    }
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (loaded_plan == nil) {
        throw FormatError(ns_error_message(plan_error, "MLComputePlan loadContentsOfURL failed"));
    }
    @autoreleasepool {
        return summarise_compute_plan(loaded_plan);
    }
}

AneResidencyReport inspect_ane_residency_in_memory(
    std::span<const std::byte> mlprogram_spec,
    std::span<const std::byte> weight_blob,
    AneComputeUnits compute_units) {
    @autoreleasepool {
        MLModelAsset* asset = create_in_memory_model_asset(mlprogram_spec, weight_blob);
        return inspect_compute_plan_for_asset(asset, compute_units);
    }
}

void enforce_ane_residency_gate(
    const AneResidencyReport& report,
    std::string_view model_label,
    double min_ane_cost_fraction) {
    if (!report.neural_engine_available ||
        report.total_ops == 0u ||
        report.heavy_cpu_fallback_ops != 0u ||
        !(report.ane_cost_fraction >= min_ane_cost_fraction)) {
        std::string msg = "ANE residency gate rejected " + std::string(model_label) +
            ": neural_engine_available=" + (report.neural_engine_available ? "true" : "false") +
            ", ane_cost_fraction=" + std::to_string(report.ane_cost_fraction) +
            " (required >= " + std::to_string(min_ane_cost_fraction) + ")" +
            ", ane_ops=" + std::to_string(report.ane_ops) + "/" + std::to_string(report.total_ops) +
            ", cpu_fallback_ops=" + std::to_string(report.cpu_fallback_ops) +
            ", heavy_cpu_fallback_ops=" + std::to_string(report.heavy_cpu_fallback_ops);
        if (!report.first_heavy_cpu_op.empty()) {
            msg += " (first heavy CPU fallback: " + report.first_heavy_cpu_op + ")";
        }
        throw FormatError(msg);
    }
}

// ============================================================================
// Programmatic MILSpec.Program (Core ML v8) + MILBlob v2 Builders
// ============================================================================

namespace {

enum class MilDataType : uint64_t {
    kBool = 1ULL,
    kString = 2ULL,
    kFloat16 = 10ULL,
    kFloat32 = 11ULL,
    kInt32 = 23ULL,
};

class MilBlobV2Writer {
public:
    MilBlobV2Writer() {
        bytes_.resize(64u, std::byte{0});
    }

    [[nodiscard]] uint64_t append_fp16(std::span<const uint16_t> values) {
        const uint64_t aligned = align_up_u64(bytes_.size(), 64ULL);
        bytes_.resize(static_cast<size_t>(aligned), std::byte{0});

        const uint64_t meta_offset = bytes_.size();
        const uint64_t payload_bytes = values.size() * sizeof(uint16_t);
        const uint64_t data_offset = meta_offset + 64ULL;
        const uint64_t padded_payload = align_up_u64(payload_bytes, 64ULL);

        bytes_.resize(static_cast<size_t>(data_offset + padded_payload), std::byte{0});
        constexpr uint32_t kSentinel = 0xDEADBEEFu;
        constexpr uint32_t kMilBlobFloat16 = 1u;
        std::memcpy(bytes_.data() + meta_offset + 0u, &kSentinel, sizeof(uint32_t));
        std::memcpy(bytes_.data() + meta_offset + 4u, &kMilBlobFloat16, sizeof(uint32_t));
        std::memcpy(bytes_.data() + meta_offset + 8u, &payload_bytes, sizeof(uint64_t));
        std::memcpy(bytes_.data() + meta_offset + 16u, &data_offset, sizeof(uint64_t));
        if (payload_bytes > 0u) {
            std::memcpy(bytes_.data() + data_offset, values.data(), static_cast<size_t>(payload_bytes));
        }
        ++count_;
        return meta_offset;
    }

    [[nodiscard]] std::vector<std::byte> finish() && {
        constexpr uint32_t kVersion = 2u;
        std::memcpy(bytes_.data() + 0u, &count_, sizeof(uint32_t));
        std::memcpy(bytes_.data() + 4u, &kVersion, sizeof(uint32_t));
        return std::move(bytes_);
    }

private:
    std::vector<std::byte> bytes_;
    uint32_t count_ = 0u;
};

[[nodiscard]] ProtoWireWriter mil_tensor_value_type(
    MilDataType dtype,
    std::span<const uint32_t> dims) {
    ProtoWireWriter tt;
    tt.write_uint64_field(1u, static_cast<uint64_t>(dtype));
    tt.write_uint64_field(2u, dims.size());
    for (uint32_t d : dims) {
        ProtoWireWriter cdim;
        cdim.write_uint64_field(1u, d);
        ProtoWireWriter dim;
        dim.write_message_field(1u, cdim);
        tt.write_message_field(3u, dim);
    }
    ProtoWireWriter vt;
    vt.write_message_field(1u, tt);
    return vt;
}

[[nodiscard]] ProtoWireWriter mil_named_value_type(
    std::string_view name,
    MilDataType dtype,
    std::span<const uint32_t> dims) {
    ProtoWireWriter nvt;
    nvt.write_string_field(1u, name);
    nvt.write_message_field(2u, mil_tensor_value_type(dtype, dims));
    return nvt;
}

[[nodiscard]] ProtoWireWriter mil_string_scalar_value(std::string_view s) {
    ProtoWireWriter rs;
    rs.write_string_field(1u, s);
    ProtoWireWriter tv;
    tv.write_message_field(4u, rs);
    ProtoWireWriter imm;
    imm.write_message_field(1u, tv);
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kString, {}));
    val.write_message_field(3u, imm);
    return val;
}

[[nodiscard]] ProtoWireWriter mil_bool_scalar_value(bool b) {
    const std::array<uint8_t, 1> arr{static_cast<uint8_t>(b ? 1u : 0u)};
    ProtoWireWriter rb;
    rb.write_packed_bool_field(1u, arr);
    ProtoWireWriter tv;
    tv.write_message_field(3u, rb);
    ProtoWireWriter imm;
    imm.write_message_field(1u, tv);
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kBool, {}));
    val.write_message_field(3u, imm);
    return val;
}

[[nodiscard]] ProtoWireWriter mil_int32_scalar_value(int32_t v) {
    const std::array<int64_t, 1> arr{static_cast<int64_t>(v)};
    ProtoWireWriter ri;
    ri.write_packed_i64_field(1u, arr);
    ProtoWireWriter tv;
    tv.write_message_field(2u, ri);
    ProtoWireWriter imm;
    imm.write_message_field(1u, tv);
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kInt32, {}));
    val.write_message_field(3u, imm);
    return val;
}

[[nodiscard]] ProtoWireWriter mil_int32_vec_value(std::span<const int32_t> vals) {
    std::vector<int64_t> i64s(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        i64s[i] = static_cast<int64_t>(vals[i]);
    }
    ProtoWireWriter ri;
    ri.write_packed_i64_field(1u, i64s);
    ProtoWireWriter tv;
    tv.write_message_field(2u, ri);
    ProtoWireWriter imm;
    imm.write_message_field(1u, tv);
    const std::array<uint32_t, 1> dims{static_cast<uint32_t>(vals.size())};
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kInt32, dims));
    val.write_message_field(3u, imm);
    return val;
}

[[nodiscard]] ProtoWireWriter mil_fp16_scalar_value(uint16_t bits) {
    std::array<std::byte, 2> raw{};
    std::memcpy(raw.data(), &bits, sizeof(uint16_t));
    ProtoWireWriter rb;
    rb.write_bytes_field(1u, raw);
    ProtoWireWriter tv;
    tv.write_message_field(7u, rb);
    ProtoWireWriter imm;
    imm.write_message_field(1u, tv);
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kFloat16, {}));
    val.write_message_field(3u, imm);
    return val;
}

[[nodiscard]] ProtoWireWriter mil_fp16_blob_value(
    std::span<const uint32_t> dims,
    uint64_t blob_meta_offset) {
    ProtoWireWriter bf;
    bf.write_string_field(1u, "@model_path/weights/weight.bin");
    bf.write_uint64_field(2u, blob_meta_offset);
    ProtoWireWriter val;
    val.write_message_field(2u, mil_tensor_value_type(MilDataType::kFloat16, dims));
    val.write_message_field(5u, bf);
    return val;
}

class MilGraphEmitter {
public:
    MilBlobV2Writer blobs;
    std::vector<ProtoWireWriter> ops;

    std::string next_name(std::string_view prefix) {
        return std::string(prefix) + "_" + std::to_string(seq_++);
    }

    static void add_attr(ProtoWireWriter& op, std::string_view key, const ProtoWireWriter& val) {
        ProtoWireWriter entry;
        entry.write_string_field(1u, key);
        entry.write_message_field(2u, val);
        op.write_message_field(5u, entry);
    }

    static void add_input_var(ProtoWireWriter& op, std::string_view param, std::string_view var_name) {
        ProtoWireWriter bind;
        bind.write_string_field(1u, var_name);
        ProtoWireWriter arg;
        arg.write_message_field(1u, bind);
        ProtoWireWriter entry;
        entry.write_string_field(1u, param);
        entry.write_message_field(2u, arg);
        op.write_message_field(2u, entry);
    }

    static void add_input_vars(
        ProtoWireWriter& op,
        std::string_view param,
        std::span<const std::string> var_names) {
        ProtoWireWriter arg;
        for (const auto& name : var_names) {
            ProtoWireWriter bind;
            bind.write_string_field(1u, name);
            arg.write_message_field(1u, bind);
        }
        ProtoWireWriter entry;
        entry.write_string_field(1u, param);
        entry.write_message_field(2u, arg);
        op.write_message_field(2u, entry);
    }

    void emit_const(
        std::string_view out_name,
        MilDataType dtype,
        std::span<const uint32_t> dims,
        const ProtoWireWriter& val) {
        ProtoWireWriter op;
        op.write_string_field(1u, "const");
        op.write_message_field(3u, mil_named_value_type(out_name, dtype, dims));
        add_attr(op, "name", mil_string_scalar_value(out_name));
        add_attr(op, "val", val);
        ops.push_back(std::move(op));
    }

    std::string const_str(std::string_view prefix, std::string_view s) {
        const std::string name = next_name(prefix);
        emit_const(name, MilDataType::kString, {}, mil_string_scalar_value(s));
        return name;
    }

    std::string const_bool(std::string_view prefix, bool b) {
        const std::string name = next_name(prefix);
        emit_const(name, MilDataType::kBool, {}, mil_bool_scalar_value(b));
        return name;
    }

    std::string const_i32(std::string_view prefix, int32_t v) {
        const std::string name = next_name(prefix);
        emit_const(name, MilDataType::kInt32, {}, mil_int32_scalar_value(v));
        return name;
    }

    std::string const_i32_vec(std::string_view prefix, std::initializer_list<int32_t> vals) {
        const std::string name = next_name(prefix);
        const std::vector<int32_t> vec(vals.begin(), vals.end());
        const std::array<uint32_t, 1> dims{static_cast<uint32_t>(vec.size())};
        emit_const(name, MilDataType::kInt32, dims, mil_int32_vec_value(vec));
        return name;
    }

    std::string const_f16(std::string_view prefix, float value) {
        const std::string name = next_name(prefix);
        emit_const(name, MilDataType::kFloat16, {},
                   mil_fp16_scalar_value(fp32_to_clamped_fp16_bits(value, prefix)));
        return name;
    }

    std::string const_f16_blob(
        std::string_view prefix,
        std::initializer_list<uint32_t> dims_list,
        std::span<const uint16_t> data) {
        const std::vector<uint32_t> dims(dims_list.begin(), dims_list.end());
        uint64_t expected = 1ULL;
        for (uint32_t d : dims) expected *= d;
        if (data.size() != expected) {
            throw FormatError("MIL weight blob element count mismatch for " + std::string(prefix));
        }
        const std::string name = next_name(prefix);
        const uint64_t off = blobs.append_fp16(data);
        emit_const(name, MilDataType::kFloat16, dims, mil_fp16_blob_value(dims, off));
        return name;
    }

    void ensure_common_constants() {
        if (common_ready_) return;
        c_pad_valid_ = const_str("c_pad_type", "valid");
        c_pad_zeros_ = const_i32_vec("c_pad", {0, 0, 0, 0});
        c_ones_2d_ = const_i32_vec("c_ones2", {1, 1});
        c_groups_1_ = const_i32("c_g1", 1);
        c_true_ = const_bool("c_true", true);
        c_false_ = const_bool("c_false", false);
        c_one_f16_ = const_f16("c_one", 1.0f);
        c_zero_f16_ = const_f16("c_zero", 0.0f);
        common_ready_ = true;
    }

    std::string emit_conv1x1(
        std::string_view prefix,
        std::string_view x_var,
        std::string_view w_var,
        uint32_t out_channels,
        uint32_t seq_len) {
        ensure_common_constants();
        const std::string out = next_name(prefix);
        const std::array<uint32_t, 4> out_dims{1u, out_channels, 1u, seq_len};
        ProtoWireWriter op;
        op.write_string_field(1u, "conv");
        add_input_var(op, "x", x_var);
        add_input_var(op, "weight", w_var);
        add_input_var(op, "pad_type", c_pad_valid_);
        add_input_var(op, "pad", c_pad_zeros_);
        add_input_var(op, "strides", c_ones_2d_);
        add_input_var(op, "dilations", c_ones_2d_);
        add_input_var(op, "groups", c_groups_1_);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_unary(
        std::string_view op_type,
        std::string_view prefix,
        std::string_view x_var,
        std::span<const uint32_t> out_dims) {
        ensure_common_constants();
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, op_type);
        add_input_var(op, "x", x_var);
        if (op_type == "rsqrt") {
            add_input_var(op, "epsilon", c_zero_f16_);
        }
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_binary(
        std::string_view op_type,
        std::string_view prefix,
        std::string_view x_var,
        std::string_view y_var,
        std::span<const uint32_t> out_dims) {
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, op_type);
        add_input_var(op, "x", x_var);
        add_input_var(op, "y", y_var);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_reduce(
        std::string_view op_type,
        std::string_view prefix,
        std::string_view x_var,
        std::string_view axes_var,
        std::span<const uint32_t> out_dims) {
        ensure_common_constants();
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, op_type);
        add_input_var(op, "x", x_var);
        add_input_var(op, "axes", axes_var);
        add_input_var(op, "keep_dims", c_true_);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_reshape(
        std::string_view prefix,
        std::string_view x_var,
        std::initializer_list<uint32_t> dims_list) {
        const std::vector<uint32_t> dims(dims_list.begin(), dims_list.end());
        std::vector<int32_t> i32_dims(dims.size());
        for (size_t i = 0; i < dims.size(); ++i) i32_dims[i] = static_cast<int32_t>(dims[i]);
        const std::string shape_c = next_name("c_shape");
        const std::array<uint32_t, 1> sdim{static_cast<uint32_t>(i32_dims.size())};
        emit_const(shape_c, MilDataType::kInt32, sdim, mil_int32_vec_value(i32_dims));

        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "reshape");
        add_input_var(op, "x", x_var);
        add_input_var(op, "shape", shape_c);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_transpose(
        std::string_view prefix,
        std::string_view x_var,
        std::initializer_list<int32_t> perm_list,
        std::initializer_list<uint32_t> out_dims_list) {
        const std::string perm_c = const_i32_vec("c_perm", perm_list);
        const std::vector<uint32_t> out_dims(out_dims_list.begin(), out_dims_list.end());
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "transpose");
        add_input_var(op, "x", x_var);
        add_input_var(op, "perm", perm_c);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_slice(
        std::string_view prefix,
        std::string_view x_var,
        std::initializer_list<int32_t> begin_list,
        std::initializer_list<int32_t> end_list,
        std::initializer_list<uint32_t> out_dims_list) {
        const std::string b_c = const_i32_vec("c_begin", begin_list);
        const std::string e_c = const_i32_vec("c_end", end_list);
        const std::vector<uint32_t> out_dims(out_dims_list.begin(), out_dims_list.end());
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "slice_by_index");
        add_input_var(op, "x", x_var);
        add_input_var(op, "begin", b_c);
        add_input_var(op, "end", e_c);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_concat(
        std::string_view prefix,
        std::initializer_list<std::string> vars_list,
        int32_t axis,
        std::initializer_list<uint32_t> out_dims_list) {
        ensure_common_constants();
        const std::string ax_c = const_i32("c_axis", axis);
        const std::vector<std::string> vars(vars_list.begin(), vars_list.end());
        const std::vector<uint32_t> out_dims(out_dims_list.begin(), out_dims_list.end());
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "concat");
        add_input_vars(op, "values", vars);
        add_input_var(op, "axis", ax_c);
        add_input_var(op, "interleave", c_false_);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_matmul(
        std::string_view prefix,
        std::string_view x_var,
        std::string_view y_var,
        bool transpose_x,
        bool transpose_y,
        std::initializer_list<uint32_t> out_dims_list) {
        ensure_common_constants();
        const std::vector<uint32_t> out_dims(out_dims_list.begin(), out_dims_list.end());
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "matmul");
        add_input_var(op, "x", x_var);
        add_input_var(op, "y", y_var);
        add_input_var(op, "transpose_x", transpose_x ? c_true_ : c_false_);
        add_input_var(op, "transpose_y", transpose_y ? c_true_ : c_false_);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    std::string emit_softmax(
        std::string_view prefix,
        std::string_view x_var,
        int32_t axis,
        std::initializer_list<uint32_t> out_dims_list) {
        const std::string ax_c = const_i32("c_sm_axis", axis);
        const std::vector<uint32_t> out_dims(out_dims_list.begin(), out_dims_list.end());
        const std::string out = next_name(prefix);
        ProtoWireWriter op;
        op.write_string_field(1u, "softmax");
        add_input_var(op, "x", x_var);
        add_input_var(op, "axis", ax_c);
        op.write_message_field(3u, mil_named_value_type(out, MilDataType::kFloat16, out_dims));
        add_attr(op, "name", mil_string_scalar_value(out));
        ops.push_back(std::move(op));
        return out;
    }

    void emit_cast_to_fp32_named(
        std::string_view exact_out_name,
        std::string_view x_var,
        std::initializer_list<uint32_t> dims_list) {
        const std::string dt_c = const_str("c_dtype", "fp32");
        const std::vector<uint32_t> dims(dims_list.begin(), dims_list.end());
        ProtoWireWriter op;
        op.write_string_field(1u, "cast");
        add_input_var(op, "x", x_var);
        add_input_var(op, "dtype", dt_c);
        op.write_message_field(3u, mil_named_value_type(exact_out_name, MilDataType::kFloat32, dims));
        add_attr(op, "name", mil_string_scalar_value(exact_out_name));
        ops.push_back(std::move(op));
    }

    // Overflow-safe max-scaled FP16 RMSNorm along `axis` of a 4D tensor:
    //   m = max(reduce_max(|x|), 1.0), u = x / m, eps_s = (eps / m) / m,
    //   y = u * rsqrt(reduce_mean(u * u) + eps_s) * gamma.
    // Two separate divisions (eps / m) / m avoid intermediate m * m overflow when m > 255.9.
    std::string emit_rmsnorm_4d(
        std::string_view prefix,
        std::string_view x_var,
        std::array<uint32_t, 4> dims,
        int32_t axis,
        std::string_view gamma_var,
        std::string_view eps_var,
        bool overflow_safe = true) {
        ensure_common_constants();
        if (axis < 0 || axis >= 4) {
            throw FormatError("MIL 4D RMSNorm axis out of range");
        }
        std::array<uint32_t, 4> red_dims = dims;
        red_dims[static_cast<size_t>(axis)] = 1u;
        const std::string axes_var = const_i32_vec("c_rms_ax", {axis});

        if (!overflow_safe) {
            const std::string x2 = emit_binary("mul", std::string(prefix) + "_x2", x_var, x_var, dims);
            const std::string mean = emit_reduce("reduce_mean", std::string(prefix) + "_mean", x2, axes_var, red_dims);
            const std::string var = emit_binary("add", std::string(prefix) + "_var", mean, eps_var, red_dims);
            const std::string inv = emit_unary("rsqrt", std::string(prefix) + "_inv", var, red_dims);
            const std::string normed = emit_binary("mul", std::string(prefix) + "_norm", x_var, inv, dims);
            return emit_binary("mul", std::string(prefix) + "_out", normed, gamma_var, dims);
        }

        const std::string abs_x = emit_unary("abs", std::string(prefix) + "_abs", x_var, dims);
        const std::string m_raw = emit_reduce("reduce_max", std::string(prefix) + "_mraw", abs_x, axes_var, red_dims);
        const std::string m = emit_binary("maximum", std::string(prefix) + "_m", m_raw, c_one_f16_, red_dims);
        const std::string u = emit_binary("real_div", std::string(prefix) + "_u", x_var, m, dims);
        const std::string u2 = emit_binary("mul", std::string(prefix) + "_u2", u, u, dims);
        const std::string mean_u2 = emit_reduce("reduce_mean", std::string(prefix) + "_mean", u2, axes_var, red_dims);
        const std::string eps_d1 = emit_binary("real_div", std::string(prefix) + "_eps1", eps_var, m, red_dims);
        const std::string eps_s = emit_binary("real_div", std::string(prefix) + "_eps2", eps_d1, m, red_dims);
        const std::string var_s = emit_binary("add", std::string(prefix) + "_var", mean_u2, eps_s, red_dims);
        const std::string inv = emit_unary("rsqrt", std::string(prefix) + "_inv", var_s, red_dims);
        const std::string normed = emit_binary("mul", std::string(prefix) + "_norm", u, inv, dims);
        return emit_binary("mul", std::string(prefix) + "_out", normed, gamma_var, dims);
    }

    // Dynamic 2-tap grouped causal convolution along sequence axis 3 of (1, H, 1, S).
    std::string emit_dynamic_conv_4d(
        std::string_view prefix,
        std::string_view x_var,
        std::string_view dyn_var,
        std::span<const uint16_t> base_4h_fp16,
        uint32_t hidden,
        uint32_t group_size,
        uint32_t seq_len,
        bool finish,
        std::string_view residual_var,
        std::string_view zero_col_var) {
        const uint32_t cg = hidden / group_size;
        const size_t base_offset = finish ? (2ULL * hidden) : 0ULL;
        const std::string b0 = const_f16_blob(
            std::string(prefix) + "_b0",
            {1u, cg, group_size, 1u},
            base_4h_fp16.subspan(base_offset, hidden));
        const std::string b1 = const_f16_blob(
            std::string(prefix) + "_b1",
            {1u, cg, group_size, 1u},
            base_4h_fp16.subspan(base_offset + hidden, hidden));

        const std::string x4 = emit_reshape(
            std::string(prefix) + "_x4", x_var, {1u, cg, group_size, seq_len});
        const std::string x_head = emit_slice(
            std::string(prefix) + "_xh",
            x4,
            {0, 0, 0, 0},
            {1, static_cast<int32_t>(cg), static_cast<int32_t>(group_size), static_cast<int32_t>(seq_len - 1u)},
            {1u, cg, group_size, seq_len - 1u});
        const std::string x_prev = emit_concat(
            std::string(prefix) + "_xp",
            {std::string(zero_col_var), x_head},
            3,
            {1u, cg, group_size, seq_len});

        const int32_t d_base = finish ? static_cast<int32_t>(2u * cg) : 0;
        const std::string d0 = emit_slice(
            std::string(prefix) + "_d0",
            dyn_var,
            {0, d_base, 0, 0},
            {1, d_base + static_cast<int32_t>(cg), 1, static_cast<int32_t>(seq_len)},
            {1u, cg, 1u, seq_len});
        const std::string d1 = emit_slice(
            std::string(prefix) + "_d1",
            dyn_var,
            {0, d_base + static_cast<int32_t>(cg), 0, 0},
            {1, d_base + static_cast<int32_t>(2u * cg), 1, static_cast<int32_t>(seq_len)},
            {1u, cg, 1u, seq_len});

        const std::array<uint32_t, 4> grp_dims{1u, cg, group_size, seq_len};
        const std::string c0 = emit_binary("add", std::string(prefix) + "_c0", b0, d0, grp_dims);
        const std::string c1 = emit_binary("add", std::string(prefix) + "_c1", b1, d1, grp_dims);
        const std::string t0 = emit_binary("mul", std::string(prefix) + "_t0", x4, c0, grp_dims);
        const std::string t1 = emit_binary("mul", std::string(prefix) + "_t1", x_prev, c1, grp_dims);
        const std::string sum4 = emit_binary("add", std::string(prefix) + "_sum4", t0, t1, grp_dims);
        const std::string flat = emit_reshape(
            std::string(prefix) + "_flat", sum4, {1u, hidden, 1u, seq_len});
        if (!finish) {
            return flat;
        }
        const std::array<uint32_t, 4> flat_dims{1u, hidden, 1u, seq_len};
        return emit_binary("add", std::string(prefix) + "_res", flat, residual_var, flat_dims);
    }

    struct FeatureSpec {
        std::string name;
        AneTensorDType dtype = AneTensorDType::fp16;
        std::vector<uint32_t> shape;
    };

    [[nodiscard]] AneMilProgramBundle finish_bundle(
        std::span<const FeatureSpec> inputs,
        std::span<const FeatureSpec> outputs) && {
        ProtoWireWriter block;
        for (const auto& out : outputs) {
            block.write_string_field(2u, out.name);
        }
        for (const auto& op : ops) {
            block.write_message_field(3u, op);
        }

        ProtoWireWriter fn;
        for (const auto& in : inputs) {
            const MilDataType mdt =
                in.dtype == AneTensorDType::fp16 ? MilDataType::kFloat16 : MilDataType::kFloat32;
            fn.write_message_field(1u, mil_named_value_type(in.name, mdt, in.shape));
        }
        fn.write_string_field(2u, "CoreML7");
        {
            ProtoWireWriter bs;
            bs.write_string_field(1u, "CoreML7");
            bs.write_message_field(2u, block);
            fn.write_message_field(3u, bs);
        }

        ProtoWireWriter prog;
        prog.write_uint64_field(1u, 1ULL);
        {
            ProtoWireWriter fe;
            fe.write_string_field(1u, "main");
            fe.write_message_field(2u, fn);
            prog.write_message_field(2u, fe);
        }

        ProtoWireWriter desc;
        for (const auto& in : inputs) {
            desc.write_message_field(1u, encode_array_feature_description(in.name, in.shape, in.dtype));
        }
        for (const auto& out : outputs) {
            desc.write_message_field(10u, encode_array_feature_description(out.name, out.shape, out.dtype));
        }
        ProtoWireWriter metadata;
        metadata.write_string_field(1u, "Tokspur programmatic Apple Neural Engine MIL program");
        metadata.write_string_field(3u, "Tokspur");
        desc.write_message_field(100u, metadata);

        ProtoWireWriter model;
        model.write_uint64_field(1u, 8ULL); // Core ML specificationVersion = 8 (CoreML7 MIL)
        model.write_message_field(2u, desc);
        model.write_message_field(502u, prog); // MILSpec.Program mlProgram = 502

        return AneMilProgramBundle{
            std::move(model).take(),
            std::move(blobs).finish(),
        };
    }

private:
    uint64_t seq_ = 0u;
    bool common_ready_ = false;
    std::string c_pad_valid_;
    std::string c_pad_zeros_;
    std::string c_ones_2d_;
    std::string c_groups_1_;
    std::string c_true_;
    std::string c_false_;
    std::string c_one_f16_;
    std::string c_zero_f16_;
};

void write_binary_file(const std::filesystem::path& path, std::span<const std::byte> data) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw FormatError("Failed to open Core ML package file for writing: " + path.string());
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    if (!out) {
        throw FormatError("Failed to flush Core ML package file: " + path.string());
    }
}

} // namespace

void write_mil_mlpackage(
    const AneMilProgramBundle& bundle,
    const std::filesystem::path& mlpackage_dir) {
    if (bundle.mlmodel_spec.empty()) {
        throw FormatError("Cannot write .mlpackage from empty MIL specification");
    }
    const std::filesystem::path coreml_dir = mlpackage_dir / "Data" / "com.apple.CoreML";
    const std::filesystem::path weights_dir = coreml_dir / "weights";
    std::filesystem::create_directories(weights_dir);

    write_binary_file(coreml_dir / "model.mlmodel", bundle.mlmodel_spec);
    write_binary_file(weights_dir / "weight.bin", bundle.weight_blob);

    static constexpr std::string_view kManifestJson = R"JSON({
    "fileFormatVersion": "1.0.0",
    "itemInfoEntries": {
        "11111111-1111-1111-1111-111111111111": {
            "author": "com.apple.CoreML",
            "description": "CoreML Model Specification",
            "name": "model.mlmodel",
            "path": "com.apple.CoreML/model.mlmodel"
        },
        "22222222-2222-2222-2222-222222222222": {
            "author": "com.apple.CoreML",
            "description": "CoreML Model Weights",
            "name": "weights",
            "path": "com.apple.CoreML/weights"
        }
    },
    "rootModelIdentifier": "11111111-1111-1111-1111-111111111111"
})JSON";
    const auto* ptr = reinterpret_cast<const std::byte*>(kManifestJson.data());
    write_binary_file(mlpackage_dir / "Manifest.json",
                      std::span<const std::byte>(ptr, kManifestJson.size()));
}

std::filesystem::path resolve_or_compile_cached_mil_model(
    const AneMilProgramBundle& bundle,
    const std::filesystem::path& preferred_cache_dir,
    std::string_view cache_stem) {
    if (cache_stem.empty()) {
        throw FormatError("Core ML ANE cache stem must not be empty");
    }
    const std::string bundle_name = std::string(cache_stem) + ".mlmodelc";
    const std::filesystem::path fallback_cache_dir =
        std::filesystem::temp_directory_path() /
        ("tokspur_ane_cache_" + std::to_string(static_cast<uint64_t>(::geteuid())));

    std::error_code ec;
    if (!preferred_cache_dir.empty()) {
        const std::filesystem::path preferred_target = preferred_cache_dir / bundle_name;
        if (std::filesystem::is_directory(preferred_target, ec) &&
            looks_like_compiled_mlmodelc_bundle(preferred_target)) {
            return preferred_target;
        }
    }
    ec.clear();
    const std::filesystem::path fallback_target = fallback_cache_dir / bundle_name;
    if (std::filesystem::is_directory(fallback_target, ec) &&
        looks_like_compiled_mlmodelc_bundle(fallback_target)) {
        return fallback_target;
    }

    const std::filesystem::path temp_pkg =
        std::filesystem::temp_directory_path() /
        ("tokspur_mil_" + next_ane_temp_token() + ".mlpackage");
    struct TempPkgGuard {
        std::filesystem::path path;
        ~TempPkgGuard() {
            if (!path.empty()) {
                std::error_code cleanup_ec;
                std::filesystem::remove_all(path, cleanup_ec);
            }
        }
    } pkg_guard{temp_pkg};

    write_mil_mlpackage(bundle, temp_pkg);

    if (!preferred_cache_dir.empty()) {
        try {
            return compile_coreml_model(temp_pkg, preferred_cache_dir / bundle_name);
        } catch (...) {
            // Read-only model directory or cross-volume permission refusal: fall back to $TMPDIR.
        }
    }
    return compile_coreml_model(temp_pkg, fallback_target);
}

AneMilProgramBundle build_ane_conv_rmsnorm_mil_program(
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t seq_len,
    float rms_eps,
    std::span<const float> conv_weights_f32,
    std::span<const float> rms_gamma_f32,
    bool overflow_safe_rmsnorm,
    std::string_view input_name,
    std::string_view output_name) {
    if (in_channels == 0u || out_channels == 0u || seq_len == 0u || !(rms_eps > 0.0f)) {
        throw FormatError("Invalid geometry or epsilon for conv+RMSNorm MIL program");
    }
    if (conv_weights_f32.size() != static_cast<size_t>(out_channels) * in_channels ||
        rms_gamma_f32.size() != out_channels) {
        throw FormatError("Weight or gamma span size mismatch in build_ane_conv_rmsnorm_mil_program");
    }

    std::vector<uint16_t> w_fp16(conv_weights_f32.size());
    for (size_t i = 0; i < conv_weights_f32.size(); ++i) {
        w_fp16[i] = fp32_to_clamped_fp16_bits(conv_weights_f32[i], "conv_weight");
    }
    std::vector<uint16_t> g_fp16(rms_gamma_f32.size());
    for (size_t i = 0; i < rms_gamma_f32.size(); ++i) {
        g_fp16[i] = fp32_to_clamped_fp16_bits(rms_gamma_f32[i], "rms_gamma");
    }

    MilGraphEmitter g;
    const std::string c_eps = g.const_f16("c_eps", rms_eps);
    const std::string w_var = g.const_f16_blob("w_conv", {out_channels, in_channels, 1u, 1u}, w_fp16);
    const std::string g_var = g.const_f16_blob("w_gamma", {1u, out_channels, 1u, 1u}, g_fp16);

    const std::string conv_out = g.emit_conv1x1("conv", input_name, w_var, out_channels, seq_len);
    const std::array<uint32_t, 4> out_dims{1u, out_channels, 1u, seq_len};
    const std::string rms_out = g.emit_rmsnorm_4d(
        "rms", conv_out, out_dims, 1, g_var, c_eps, overflow_safe_rmsnorm);

    // Bind exact output_name via zero-overhead identity mul by 1.0_f16.
    const std::string c_one = g.const_f16("c_out_one", 1.0f);
    {
        ProtoWireWriter op;
        op.write_string_field(1u, "mul");
        MilGraphEmitter::add_input_var(op, "x", rms_out);
        MilGraphEmitter::add_input_var(op, "y", c_one);
        op.write_message_field(3u, mil_named_value_type(output_name, MilDataType::kFloat16, out_dims));
        MilGraphEmitter::add_attr(op, "name", mil_string_scalar_value(output_name));
        g.ops.push_back(std::move(op));
    }

    const std::array<MilGraphEmitter::FeatureSpec, 1> inputs{{
        {std::string(input_name), AneTensorDType::fp16, {1u, in_channels, 1u, seq_len}},
    }};
    const std::array<MilGraphEmitter::FeatureSpec, 1> outputs{{
        {std::string(output_name), AneTensorDType::fp16, {1u, out_channels, 1u, seq_len}},
    }};
    return std::move(g).finish_bundle(inputs, outputs);
}

AneMilProgramBundle build_dflash2_prime_mil_program(const DFlash2PrimeMilSpec& spec) {
    const uint32_t fc_in = spec.num_taps * spec.target_hidden;
    const uint32_t kv_two_width = 2u * spec.kv_heads * spec.head_dim;
    const uint32_t fused_kv_out = spec.num_layers * kv_two_width;
    if (fc_in == 0u || spec.hidden == 0u || spec.num_layers == 0u ||
        spec.bucket_n == 0u || (spec.bucket_n % 32u) != 0u || !(spec.rms_eps > 0.0f)) {
        throw FormatError("Invalid DFlash2PrimeMilSpec geometry");
    }
    if (spec.fc_weight_fp16.size() != static_cast<size_t>(spec.hidden) * fc_in ||
        spec.hidden_norm_fp16.size() != spec.hidden ||
        spec.fused_kv_weight_fp16.size() != static_cast<size_t>(fused_kv_out) * spec.hidden) {
        throw FormatError("DFlash2PrimeMilSpec weight buffer length mismatch");
    }

    MilGraphEmitter g;
    const std::string c_eps = g.const_f16("c_eps", spec.rms_eps);
    const std::string w_fc =
        g.const_f16_blob("w_fc", {spec.hidden, fc_in, 1u, 1u}, spec.fc_weight_fp16);
    const std::string w_hnorm =
        g.const_f16_blob("w_hnorm", {1u, spec.hidden, 1u, 1u}, spec.hidden_norm_fp16);
    const std::string w_kv =
        g.const_f16_blob("w_fused_kv", {fused_kv_out, spec.hidden, 1u, 1u}, spec.fused_kv_weight_fp16);

    const std::string fc_out =
        g.emit_conv1x1("fc_proj", "taps_nchw", w_fc, spec.hidden, spec.bucket_n);
    const std::string h_norm = g.emit_rmsnorm_4d(
        "hidden_norm", fc_out, {1u, spec.hidden, 1u, spec.bucket_n}, 1, w_hnorm, c_eps, true);
    const std::string kv_flat =
        g.emit_conv1x1("fused_kv_proj", h_norm, w_kv, fused_kv_out, spec.bucket_n);
    const std::string kv_4d = g.emit_reshape(
        "kv_4d", kv_flat, {1u, spec.num_layers, kv_two_width, spec.bucket_n});

    // Final transpose -> exact output "context_kv" of shape (1, num_layers, bucket_n, 2 * kv_width) FP16.
    const std::string perm_c = g.const_i32_vec("c_out_perm", {0, 1, 3, 2});
    const std::array<uint32_t, 4> out_dims{1u, spec.num_layers, spec.bucket_n, kv_two_width};
    {
        ProtoWireWriter op;
        op.write_string_field(1u, "transpose");
        MilGraphEmitter::add_input_var(op, "x", kv_4d);
        MilGraphEmitter::add_input_var(op, "perm", perm_c);
        op.write_message_field(3u, mil_named_value_type("context_kv", MilDataType::kFloat16, out_dims));
        MilGraphEmitter::add_attr(op, "name", mil_string_scalar_value("context_kv"));
        g.ops.push_back(std::move(op));
    }

    const std::array<MilGraphEmitter::FeatureSpec, 1> inputs{{
        {"taps_nchw", AneTensorDType::fp16, {1u, fc_in, 1u, spec.bucket_n}},
    }};
    const std::array<MilGraphEmitter::FeatureSpec, 1> outputs{{
        {"context_kv", AneTensorDType::fp16, {1u, spec.num_layers, spec.bucket_n, kv_two_width}},
    }};
    return std::move(g).finish_bundle(inputs, outputs);
}

AneMilProgramBundle build_dflash2_full_mil_program(const DFlash2FullMilSpec& spec) {
    const uint32_t H = spec.hidden;
    const uint32_t Inter = spec.intermediate_size;
    const uint32_t S = spec.block_size;
    const uint32_t Win = spec.sliding_window;
    const uint32_t QHeads = spec.q_heads;
    const uint32_t KVHeads = spec.kv_heads;
    const uint32_t D = spec.head_dim;
    const uint32_t GSize = spec.group_size;

    if (H == 0u || Inter == 0u || spec.num_layers == 0u || S < 2u || Win == 0u ||
        KVHeads == 0u || QHeads < KVHeads || (QHeads % KVHeads) != 0u ||
        D != 128u || GSize != 16u || (H % GSize) != 0u ||
        spec.selector_rank == 0u || !(spec.rms_eps > 0.0f) ||
        spec.layers.size() != spec.num_layers) {
        throw FormatError("Invalid DFlash2FullMilSpec geometry");
    }

    const uint32_t Cg = H / GSize;
    const uint32_t DynOut = 4u * Cg;
    const uint32_t QDim = QHeads * D;
    const uint32_t KDim = KVHeads * D;
    const uint32_t QkvOut = QDim + 2u * KDim;
    const uint32_t G = QHeads / KVHeads;
    const uint32_t PadTail = (32u - (S % 32u)) % 32u;
    const uint32_t KTot = Win + S + PadTail;

    if (spec.final_norm_fp16.size() != H ||
        spec.selector_proj_fp16.size() != static_cast<size_t>(spec.selector_rank) * H) {
        throw FormatError("DFlash2FullMilSpec final_norm or selector_proj size mismatch");
    }

    MilGraphEmitter g;
    const std::string c_eps = g.const_f16("c_eps", spec.rms_eps);
    const std::string c_attn_scale =
        g.const_f16("c_attn_scale", 1.0f / std::sqrt(static_cast<float>(D)));

    const std::vector<uint16_t> zero_col_data(static_cast<size_t>(Cg) * GSize, 0u);
    const std::string c_zero_col = g.const_f16_blob("c_zero_col", {1u, Cg, GSize, 1u}, zero_col_data);

    std::string c_zero_kv_pad;
    if (PadTail > 0u) {
        const std::vector<uint16_t> zero_kv_data(static_cast<size_t>(KVHeads) * PadTail * D, 0u);
        c_zero_kv_pad = g.const_f16_blob("c_zero_kv_pad", {1u, KVHeads, PadTail, D}, zero_kv_data);
    }

    std::vector<MilGraphEmitter::FeatureSpec> inputs;
    inputs.push_back({"hidden_in", AneTensorDType::fp16, {1u, 1u, S, H}});
    inputs.push_back({"rope_cos", AneTensorDType::fp16, {1u, 1u, S, D}});
    inputs.push_back({"rope_sin", AneTensorDType::fp16, {1u, 1u, S, D}});
    inputs.push_back({"attn_mask", AneTensorDType::fp16, {1u, 1u, S, KTot}});
    for (uint32_t l = 0u; l < spec.num_layers; ++l) {
        inputs.push_back({"ring_k_" + std::to_string(l), AneTensorDType::fp16, {1u, KVHeads, Win, D}});
        inputs.push_back({"ring_v_" + std::to_string(l), AneTensorDType::fp16, {1u, KVHeads, Win, D}});
    }

    // Transpose (1, 1, S, H) -> (1, H, 1, S) for ANE 4D 1x1 conv channels.
    std::string cur_h = g.emit_transpose("in_nchw", "hidden_in", {0, 3, 1, 2}, {1u, H, 1u, S});

    for (uint32_t l = 0u; l < spec.num_layers; ++l) {
        const auto& lw = spec.layers[l];
        if (lw.input_norm_fp16.size() != H ||
            lw.attn_conv_proj_fp16.size() != static_cast<size_t>(DynOut) * H ||
            lw.attn_conv_base_fp16.size() != 4ULL * H ||
            lw.qkv_proj_fp16.size() != static_cast<size_t>(QkvOut) * H ||
            lw.q_norm_fp16.size() != D ||
            lw.k_norm_fp16.size() != D ||
            lw.o_proj_fp16.size() != static_cast<size_t>(H) * QDim ||
            lw.post_attn_norm_fp16.size() != H ||
            lw.mlp_conv_proj_fp16.size() != static_cast<size_t>(DynOut) * H ||
            lw.mlp_conv_base_fp16.size() != 4ULL * H ||
            lw.gate_proj_fp16.size() != static_cast<size_t>(Inter) * H ||
            lw.up_proj_fp16.size() != static_cast<size_t>(Inter) * H ||
            lw.down_proj_fp16.size() != static_cast<size_t>(H) * Inter) {
            throw FormatError("DFlash2FullMilSpec weight size mismatch in layer " + std::to_string(l));
        }

        const std::string pfx = "l" + std::to_string(l);

        // 1. Input RMSNorm + dynamic 2-tap grouped attention pre-conv.
        const std::string w_in_norm =
            g.const_f16_blob(pfx + "_w_in_norm", {1u, H, 1u, 1u}, lw.input_norm_fp16);
        const std::string norm_h =
            g.emit_rmsnorm_4d(pfx + "_in_norm", cur_h, {1u, H, 1u, S}, 1, w_in_norm, c_eps, true);

        const std::string w_ac_proj =
            g.const_f16_blob(pfx + "_w_ac_proj", {DynOut, H, 1u, 1u}, lw.attn_conv_proj_fp16);
        const std::string ac_dyn =
            g.emit_conv1x1(pfx + "_ac_proj", norm_h, w_ac_proj, DynOut, S);
        const std::string ac_pre = g.emit_dynamic_conv_4d(
            pfx + "_ac_pre", norm_h, ac_dyn, lw.attn_conv_base_fp16, H, GSize, S, false, {}, c_zero_col);

        // 2. Fused QKV 1x1 conv -> Q, K, V split + Q/K RMSNorm + half-split RoPE.
        const std::string w_qkv =
            g.const_f16_blob(pfx + "_w_qkv", {QkvOut, H, 1u, 1u}, lw.qkv_proj_fp16);
        const std::string qkv = g.emit_conv1x1(pfx + "_qkv", ac_pre, w_qkv, QkvOut, S);

        const std::string q_sl = g.emit_slice(
            pfx + "_q_sl", qkv, {0, 0, 0, 0},
            {1, static_cast<int32_t>(QDim), 1, static_cast<int32_t>(S)}, {1u, QDim, 1u, S});
        const std::string k_sl = g.emit_slice(
            pfx + "_k_sl", qkv, {0, static_cast<int32_t>(QDim), 0, 0},
            {1, static_cast<int32_t>(QDim + KDim), 1, static_cast<int32_t>(S)}, {1u, KDim, 1u, S});
        const std::string v_sl = g.emit_slice(
            pfx + "_v_sl", qkv, {0, static_cast<int32_t>(QDim + KDim), 0, 0},
            {1, static_cast<int32_t>(QkvOut), 1, static_cast<int32_t>(S)}, {1u, KDim, 1u, S});

        const std::string q_4d = g.emit_transpose(
            pfx + "_q_tr",
            g.emit_reshape(pfx + "_q_rs", q_sl, {1u, QHeads, D, S}),
            {0, 1, 3, 2}, {1u, QHeads, S, D});
        const std::string k_4d = g.emit_transpose(
            pfx + "_k_tr",
            g.emit_reshape(pfx + "_k_rs", k_sl, {1u, KVHeads, D, S}),
            {0, 1, 3, 2}, {1u, KVHeads, S, D});
        const std::string v_blk = g.emit_transpose(
            pfx + "_v_tr",
            g.emit_reshape(pfx + "_v_rs", v_sl, {1u, KVHeads, D, S}),
            {0, 1, 3, 2}, {1u, KVHeads, S, D});

        const std::string w_qn = g.const_f16_blob(pfx + "_w_qn", {1u, 1u, 1u, D}, lw.q_norm_fp16);
        const std::string w_kn = g.const_f16_blob(pfx + "_w_kn", {1u, 1u, 1u, D}, lw.k_norm_fp16);
        const std::string q_normed =
            g.emit_rmsnorm_4d(pfx + "_qn", q_4d, {1u, QHeads, S, D}, 3, w_qn, c_eps, true);
        const std::string k_normed =
            g.emit_rmsnorm_4d(pfx + "_kn", k_4d, {1u, KVHeads, S, D}, 3, w_kn, c_eps, true);

        const int32_t half_d = static_cast<int32_t>(D / 2u);
        const std::string q_lo = g.emit_slice(
            pfx + "_q_lo", q_normed, {0, 0, 0, 0},
            {1, static_cast<int32_t>(QHeads), static_cast<int32_t>(S), half_d},
            {1u, QHeads, S, D / 2u});
        const std::string q_hi = g.emit_slice(
            pfx + "_q_hi", q_normed, {0, 0, 0, half_d},
            {1, static_cast<int32_t>(QHeads), static_cast<int32_t>(S), static_cast<int32_t>(D)},
            {1u, QHeads, S, D / 2u});
        const std::string q_rot = g.emit_concat(pfx + "_q_rot", {q_hi, q_lo}, 3, {1u, QHeads, S, D});
        const std::array<uint32_t, 4> q_dims{1u, QHeads, S, D};
        const std::string q_rope = g.emit_binary(
            "add", pfx + "_q_rope",
            g.emit_binary("mul", pfx + "_qc", q_normed, "rope_cos", q_dims),
            g.emit_binary("mul", pfx + "_qs", q_rot, "rope_sin", q_dims),
            q_dims);

        const std::string k_lo = g.emit_slice(
            pfx + "_k_lo", k_normed, {0, 0, 0, 0},
            {1, static_cast<int32_t>(KVHeads), static_cast<int32_t>(S), half_d},
            {1u, KVHeads, S, D / 2u});
        const std::string k_hi = g.emit_slice(
            pfx + "_k_hi", k_normed, {0, 0, 0, half_d},
            {1, static_cast<int32_t>(KVHeads), static_cast<int32_t>(S), static_cast<int32_t>(D)},
            {1u, KVHeads, S, D / 2u});
        const std::string k_rot = g.emit_concat(pfx + "_k_rot", {k_hi, k_lo}, 3, {1u, KVHeads, S, D});
        const std::array<uint32_t, 4> k_dims{1u, KVHeads, S, D};
        const std::string k_rope = g.emit_binary(
            "add", pfx + "_k_rope",
            g.emit_binary("mul", pfx + "_kc", k_normed, "rope_cos", k_dims),
            g.emit_binary("mul", pfx + "_ks", k_rot, "rope_sin", k_dims),
            k_dims);

        // 3. Sliding-window ring + block KV concatenation and Grouped-Query Attention.
        const std::string rk_name = "ring_k_" + std::to_string(l);
        const std::string rv_name = "ring_v_" + std::to_string(l);
        const std::string k_tot = PadTail > 0u
            ? g.emit_concat(pfx + "_k_tot", {rk_name, k_rope, c_zero_kv_pad}, 2, {1u, KVHeads, KTot, D})
            : g.emit_concat(pfx + "_k_tot", {rk_name, k_rope}, 2, {1u, KVHeads, KTot, D});
        const std::string v_tot = PadTail > 0u
            ? g.emit_concat(pfx + "_v_tot", {rv_name, v_blk, c_zero_kv_pad}, 2, {1u, KVHeads, KTot, D})
            : g.emit_concat(pfx + "_v_tot", {rv_name, v_blk}, 2, {1u, KVHeads, KTot, D});

        const std::string q_gqa = g.emit_reshape(pfx + "_q_gqa", q_rope, {1u, KVHeads, G * S, D});
        const std::string scores_gqa =
            g.emit_matmul(pfx + "_qk", q_gqa, k_tot, false, true, {1u, KVHeads, G * S, KTot});
        const std::string scores_scaled = g.emit_binary(
            "mul", pfx + "_qks", scores_gqa, c_attn_scale,
            std::array<uint32_t, 4>{1u, KVHeads, G * S, KTot});
        const std::string scores_4d =
            g.emit_reshape(pfx + "_qk4", scores_scaled, {1u, QHeads, S, KTot});
        const std::string scores_masked = g.emit_binary(
            "add", pfx + "_qkm", scores_4d, "attn_mask",
            std::array<uint32_t, 4>{1u, QHeads, S, KTot});
        const std::string probs_4d =
            g.emit_softmax(pfx + "_probs", scores_masked, -1, {1u, QHeads, S, KTot});
        const std::string probs_gqa =
            g.emit_reshape(pfx + "_probs_gqa", probs_4d, {1u, KVHeads, G * S, KTot});
        const std::string attn_gqa =
            g.emit_matmul(pfx + "_pv", probs_gqa, v_tot, false, false, {1u, KVHeads, G * S, D});
        const std::string attn_4d =
            g.emit_reshape(pfx + "_attn4", attn_gqa, {1u, QHeads, S, D});
        const std::string attn_tr =
            g.emit_transpose(pfx + "_attn_tr", attn_4d, {0, 1, 3, 2}, {1u, QHeads, D, S});
        const std::string attn_flat =
            g.emit_reshape(pfx + "_attn_flat", attn_tr, {1u, QDim, 1u, S});

        // 4. o_proj + attn_conv.finish + residual.
        const std::string w_o =
            g.const_f16_blob(pfx + "_w_o", {H, QDim, 1u, 1u}, lw.o_proj_fp16);
        const std::string o_out = g.emit_conv1x1(pfx + "_o_proj", attn_flat, w_o, H, S);
        const std::string res_1 = g.emit_dynamic_conv_4d(
            pfx + "_ac_fin", o_out, ac_dyn, lw.attn_conv_base_fp16, H, GSize, S, true, cur_h, c_zero_col);

        // 5. Post-attention RMSNorm + dynamic 2-tap grouped MLP pre-conv + SwiGLU + mlp_conv.finish + residual.
        const std::string w_pan =
            g.const_f16_blob(pfx + "_w_pan", {1u, H, 1u, 1u}, lw.post_attn_norm_fp16);
        const std::string post_norm =
            g.emit_rmsnorm_4d(pfx + "_pan", res_1, {1u, H, 1u, S}, 1, w_pan, c_eps, true);

        const std::string w_mc_proj =
            g.const_f16_blob(pfx + "_w_mc_proj", {DynOut, H, 1u, 1u}, lw.mlp_conv_proj_fp16);
        const std::string mc_dyn =
            g.emit_conv1x1(pfx + "_mc_proj", post_norm, w_mc_proj, DynOut, S);
        const std::string mc_pre = g.emit_dynamic_conv_4d(
            pfx + "_mc_pre", post_norm, mc_dyn, lw.mlp_conv_base_fp16, H, GSize, S, false, {}, c_zero_col);

        const std::string w_gate =
            g.const_f16_blob(pfx + "_w_gate", {Inter, H, 1u, 1u}, lw.gate_proj_fp16);
        const std::string w_up =
            g.const_f16_blob(pfx + "_w_up", {Inter, H, 1u, 1u}, lw.up_proj_fp16);
        const std::string w_down =
            g.const_f16_blob(pfx + "_w_down", {H, Inter, 1u, 1u}, lw.down_proj_fp16);

        const std::string gate = g.emit_conv1x1(pfx + "_gate", mc_pre, w_gate, Inter, S);
        const std::string up = g.emit_conv1x1(pfx + "_up", mc_pre, w_up, Inter, S);
        const std::array<uint32_t, 4> inter_dims{1u, Inter, 1u, S};
        const std::string gate_silu = g.emit_unary("silu", pfx + "_silu", gate, inter_dims);
        const std::string swiglu = g.emit_binary("mul", pfx + "_swiglu", gate_silu, up, inter_dims);
        const std::string down = g.emit_conv1x1(pfx + "_down", swiglu, w_down, H, S);

        cur_h = g.emit_dynamic_conv_4d(
            pfx + "_mc_fin", down, mc_dyn, lw.mlp_conv_base_fp16, H, GSize, S, true, res_1, c_zero_col);
    }

    // Final RMSNorm -> draft_final [1, 1, S, H] FP32 and selector_proj(rows 1..S-1) -> draft_selector_hidden_7 [1, 1, S-1, selector_rank] FP32.
    const std::string w_fn = g.const_f16_blob("w_final_norm", {1u, H, 1u, 1u}, spec.final_norm_fp16);
    const std::string final_nchw =
        g.emit_rmsnorm_4d("final_norm", cur_h, {1u, H, 1u, S}, 1, w_fn, c_eps, true);
    const std::string final_nhwc_f16 =
        g.emit_transpose("final_nhwc", final_nchw, {0, 2, 3, 1}, {1u, 1u, S, H});
    g.emit_cast_to_fp32_named("draft_final", final_nhwc_f16, {1u, 1u, S, H});

    const uint32_t prop_rows = S - 1u;
    const std::string prop_nchw = g.emit_slice(
        "final_proposals", final_nchw,
        {0, 0, 0, 1},
        {1, static_cast<int32_t>(H), 1, static_cast<int32_t>(S)},
        {1u, H, 1u, prop_rows});
    const std::string w_sel =
        g.const_f16_blob("w_selector_proj", {spec.selector_rank, H, 1u, 1u}, spec.selector_proj_fp16);
    const std::string sel_nchw =
        g.emit_conv1x1("selector_proj", prop_nchw, w_sel, spec.selector_rank, prop_rows);
    const std::string sel_nhwc_f16 = g.emit_transpose(
        "selector_nhwc", sel_nchw, {0, 2, 3, 1}, {1u, 1u, prop_rows, spec.selector_rank});
    g.emit_cast_to_fp32_named(
        "draft_selector_hidden_7", sel_nhwc_f16, {1u, 1u, prop_rows, spec.selector_rank});

    const std::array<MilGraphEmitter::FeatureSpec, 2> outputs{{
        {"draft_final", AneTensorDType::fp32, {1u, 1u, S, H}},
        {"draft_selector_hidden_7", AneTensorDType::fp32, {1u, 1u, prop_rows, spec.selector_rank}},
    }};
    return std::move(g).finish_bundle(inputs, outputs);
}

// ============================================================================
// AneSyntheticDrafterSpec Implementation
// ============================================================================

AneSyntheticDrafterSpec AneSyntheticDrafterSpec::make_deterministic(
    uint32_t hidden_dim,
    uint32_t intermediate_dim,
    uint32_t vocab_dim,
    AneTensorDType io_dtype,
    uint64_t seed) {
    if (hidden_dim == 0u || intermediate_dim == 0u || vocab_dim == 0u) {
        throw std::invalid_argument("AneSyntheticDrafterSpec dimensions must be non-zero");
    }

    AneSyntheticDrafterSpec spec;
    spec.hidden_dim = hidden_dim;
    spec.intermediate_dim = intermediate_dim;
    spec.vocab_dim = vocab_dim;
    spec.io_dtype = io_dtype;
    spec.include_token_position_input = true;

    SplitMix64Rng rng(seed, 0);
    const auto fill_weights = [&](std::vector<float>& vec, size_t count, float scale) {
        vec.resize(count);
        for (size_t i = 0; i < count; ++i) {
            // Quantise weights onto exact FP16-representable values so CPU/ANE weight storage is identical.
            const double u = static_cast<double>(rng.next_grid_u53()) /
                             static_cast<double>(kAneCdf53GridSize);
            const float raw = static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
            vec[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(raw));
        }
    };

    const float scale_in = 1.0f / std::sqrt(static_cast<float>(hidden_dim));
    const float scale_mid = 1.0f / std::sqrt(static_cast<float>(intermediate_dim));

    fill_weights(spec.w_hidden, static_cast<size_t>(intermediate_dim) * hidden_dim, scale_in);
    fill_weights(spec.b_hidden, intermediate_dim, 0.05f);
    fill_weights(spec.w_tok_pos, static_cast<size_t>(intermediate_dim) * 2u, 0.15f);
    fill_weights(spec.b_tok_pos, intermediate_dim, 0.02f);
    fill_weights(spec.w_out_hidden, static_cast<size_t>(hidden_dim) * intermediate_dim, scale_mid);
    fill_weights(spec.b_out_hidden, hidden_dim, 0.03f);
    fill_weights(spec.w_out_logits, static_cast<size_t>(vocab_dim) * intermediate_dim, scale_mid);
    fill_weights(spec.b_out_logits, vocab_dim, 0.05f);
    return spec;
}

std::array<float, 2> AneSyntheticDrafterSpec::encode_token_position_features(
    uint32_t token_id, uint32_t position) noexcept {
    const float tok_norm = static_cast<float>(token_id % 1024u) * (1.0f / 1024.0f);
    const float pos_norm = static_cast<float>(position % 4096u) * (1.0f / 4096.0f);
    return {
        fp16_bits_to_fp32(fp32_to_fp16_bits(tok_norm)),
        fp16_bits_to_fp32(fp32_to_fp16_bits(pos_norm)),
    };
}

std::vector<std::byte> AneSyntheticDrafterSpec::encode_mlmodel_protobuf() const {
    if (hidden_dim == 0u || intermediate_dim == 0u || vocab_dim == 0u) {
        throw std::invalid_argument("AneSyntheticDrafterSpec dimensions must be positive");
    }

    // Core ML specificationVersion 7 supports FLOAT16 and FLOAT32 multiArray features.
    const uint64_t spec_version = io_dtype == AneTensorDType::fp16 ? 7ULL : 4ULL;

    ProtoWireWriter description;
    description.write_message_field(
        1u, encode_array_feature_description(
                hidden_input_name, std::array<uint32_t, 1>{hidden_dim}, io_dtype));
    if (include_token_position_input) {
        description.write_message_field(
            1u, encode_array_feature_description(
                    token_position_input_name, std::array<uint32_t, 1>{2u}, io_dtype));
    }
    description.write_message_field(
        10u, encode_array_feature_description(
                 hidden_output_name, std::array<uint32_t, 1>{hidden_dim}, io_dtype));
    description.write_message_field(
        10u, encode_array_feature_description(
                 logits_output_name, std::array<uint32_t, 1>{vocab_dim}, io_dtype));

    ProtoWireWriter metadata;
    metadata.write_string_field(1u, "Tokspur programmatic Apple Silicon Core ML ANE drafter");
    metadata.write_string_field(3u, "Tokspur");
    description.write_message_field(100u, metadata);

    ProtoWireWriter nn;
    if (include_token_position_input) {
        nn.write_message_field(
            1u, encode_inner_product_layer("fc_hidden", hidden_input_name, "h_proj",
                                           hidden_dim, intermediate_dim, w_hidden, b_hidden));
        nn.write_message_field(
            1u, encode_inner_product_layer("fc_tok_pos", token_position_input_name, "tp_proj",
                                           2u, intermediate_dim, w_tok_pos, b_tok_pos));
        nn.write_message_field(1u, encode_add_layer("fuse_context", "h_proj", "tp_proj", "pre_act"));
    } else {
        nn.write_message_field(
            1u, encode_inner_product_layer("fc_hidden", hidden_input_name, "pre_act",
                                           hidden_dim, intermediate_dim, w_hidden, b_hidden));
    }
    nn.write_message_field(1u, encode_relu_layer("relu_mid", "pre_act", "mid_act"));
    nn.write_message_field(
        1u, encode_inner_product_layer("fc_out_hidden", "mid_act", hidden_output_name,
                                       intermediate_dim, hidden_dim, w_out_hidden, b_out_hidden));
    nn.write_message_field(
        1u, encode_inner_product_layer("fc_out_logits", "mid_act", logits_output_name,
                                       intermediate_dim, vocab_dim, w_out_logits, b_out_logits));

    ProtoWireWriter model;
    model.write_uint64_field(1u, spec_version);
    model.write_message_field(2u, description);
    model.write_message_field(500u, nn);
    return std::move(model).take();
}

void AneSyntheticDrafterSpec::write_mlmodel_file(const std::filesystem::path& path) const {
    const std::vector<std::byte> bytes = encode_mlmodel_protobuf();
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open .mlmodel path for writing: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error("Failed to flush .mlmodel bytes to disk: " + path.string());
    }
}

void AneSyntheticDrafterSpec::evaluate_reference_f32(
    std::span<const float> hidden_in,
    uint32_t token_id,
    uint32_t position,
    std::span<float> draft_hidden_out,
    std::span<float> draft_logits_out) const {
    if (hidden_in.size() != hidden_dim) {
        throw std::invalid_argument("Reference hidden_in size mismatch");
    }
    if (!draft_hidden_out.empty() && draft_hidden_out.size() != hidden_dim) {
        throw std::invalid_argument("Reference draft_hidden_out size mismatch");
    }
    if (!draft_logits_out.empty() && draft_logits_out.size() != vocab_dim) {
        throw std::invalid_argument("Reference draft_logits_out size mismatch");
    }

    const auto tp = encode_token_position_features(token_id, position);
    std::vector<float> mid(intermediate_dim, 0.0f);
    for (uint32_t m = 0; m < intermediate_dim; ++m) {
        double acc = static_cast<double>(b_hidden[m]);
        const size_t w_row = static_cast<size_t>(m) * hidden_dim;
        for (uint32_t i = 0; i < hidden_dim; ++i) {
            acc += static_cast<double>(w_hidden[w_row + i]) * static_cast<double>(hidden_in[i]);
        }
        if (include_token_position_input) {
            acc += static_cast<double>(b_tok_pos[m]) +
                   static_cast<double>(w_tok_pos[static_cast<size_t>(m) * 2u + 0u]) * tp[0] +
                   static_cast<double>(w_tok_pos[static_cast<size_t>(m) * 2u + 1u]) * tp[1];
        }
        mid[m] = acc > 0.0 ? static_cast<float>(acc) : 0.0f;
    }

    if (!draft_hidden_out.empty()) {
        for (uint32_t j = 0; j < hidden_dim; ++j) {
            double acc = static_cast<double>(b_out_hidden[j]);
            const size_t w_row = static_cast<size_t>(j) * intermediate_dim;
            for (uint32_t m = 0; m < intermediate_dim; ++m) {
                acc += static_cast<double>(w_out_hidden[w_row + m]) * static_cast<double>(mid[m]);
            }
            draft_hidden_out[j] = static_cast<float>(acc);
        }
    }

    if (!draft_logits_out.empty()) {
        for (uint32_t v = 0; v < vocab_dim; ++v) {
            double acc = static_cast<double>(b_out_logits[v]);
            const size_t w_row = static_cast<size_t>(v) * intermediate_dim;
            for (uint32_t m = 0; m < intermediate_dim; ++m) {
                acc += static_cast<double>(w_out_logits[w_row + m]) * static_cast<double>(mid[m]);
            }
            draft_logits_out[v] = static_cast<float>(acc);
        }
    }
}

// ============================================================================
// CoreMlAneDrafter Implementation
// ============================================================================

struct CoreMlAneDrafter::Impl {
    AneDrafterConfig config;
    std::atomic<AneOffloadMode> mode{AneOffloadMode::full};
    AneComputeUnits active_units = AneComputeUnits::cpu_and_ane;

    std::filesystem::path compiled_path;
    bool owns_temp_compiled_dir = false;
    MLModelAsset* in_memory_asset = nil;

    MLModel* primary_model = nil;
    MLModel* cpu_fallback_model = nil;

    mutable std::mutex mutex;
    AneDrafterTelemetry telemetry{};

    static MLModel* load_model_from_asset_sync(
        MLModelAsset* asset,
        MLModelConfiguration* ml_cfg,
        NSError** out_error) {
        __block MLModel* loaded = nil;
        __block NSError* load_err = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [MLModel loadModelAsset:asset
                  configuration:ml_cfg
              completionHandler:^(MLModel* _Nullable model, NSError* _Nullable err) {
                  loaded = model;
                  load_err = err;
                  dispatch_semaphore_signal(sem);
              }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (out_error != nullptr) {
            *out_error = load_err;
        }
        return loaded;
    }

    Impl(std::span<const std::byte> mlprogram_spec,
         std::span<const std::byte> weight_blob,
         const AneDrafterConfig& cfg)
        : config(cfg), mode(cfg.mode), active_units(cfg.compute_units) {
        @autoreleasepool {
            in_memory_asset = create_in_memory_model_asset(mlprogram_spec, weight_blob);
            MLModelConfiguration* ml_cfg = [[MLModelConfiguration alloc] init];
            ml_cfg.allowLowPrecisionAccumulationOnGPU = config.allow_low_precision_gpu ? YES : NO;
            ml_cfg.computeUnits = to_ml_compute_units(config.compute_units);

            NSError* load_error = nil;
            primary_model = load_model_from_asset_sync(in_memory_asset, ml_cfg, &load_error);
            if (primary_model == nil) {
                if (config.allow_cpu_fallback && config.compute_units != AneComputeUnits::cpu_only) {
                    MLModelConfiguration* cpu_cfg = [[MLModelConfiguration alloc] init];
                    cpu_cfg.allowLowPrecisionAccumulationOnGPU = NO;
                    cpu_cfg.computeUnits = MLComputeUnitsCPUOnly;
                    NSError* cpu_err = nil;
                    primary_model = load_model_from_asset_sync(in_memory_asset, cpu_cfg, &cpu_err);
                    if (primary_model != nil) {
                        active_units = AneComputeUnits::cpu_only;
                        telemetry.cpu_fallbacks = 1;
                    } else {
                        throw FormatError(ns_error_message(
                            cpu_err, "Failed to load in-memory Core ML model on ANE and CPU"));
                    }
                } else {
                    throw FormatError(ns_error_message(
                        load_error, "Failed to load in-memory Core ML model"));
                }
            }
        }
    }

    Impl(const std::filesystem::path& model_path, const AneDrafterConfig& cfg)
        : config(cfg), mode(cfg.mode), active_units(cfg.compute_units) {
        if (!std::filesystem::exists(model_path)) {
            throw std::invalid_argument("CoreMlAneDrafter model path does not exist: " +
                                        model_path.string());
        }

        const std::string ext = model_path.extension().string();
        if (ext == ".mlmodelc") {
            compiled_path = model_path;
            owns_temp_compiled_dir = false;
        } else if (ext == ".mlmodel" || ext == ".mlpackage") {
            const std::filesystem::path temp_dir =
                std::filesystem::temp_directory_path() /
                ("tokspur_ane_" + next_ane_temp_token() + ".mlmodelc");
            compiled_path = compile_coreml_model(model_path, temp_dir);
            owns_temp_compiled_dir = true;
        } else {
            throw std::invalid_argument(
                "CoreMlAneDrafter expects a .mlmodelc, .mlmodel, or .mlpackage path");
        }

        @autoreleasepool {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:compiled_path.c_str()]];
            MLModelConfiguration* ml_cfg = [[MLModelConfiguration alloc] init];
            ml_cfg.allowLowPrecisionAccumulationOnGPU = config.allow_low_precision_gpu ? YES : NO;
            ml_cfg.computeUnits = to_ml_compute_units(config.compute_units);

            NSError* load_error = nil;
            primary_model = [MLModel modelWithContentsOfURL:url
                                              configuration:ml_cfg
                                                      error:&load_error];
            if (primary_model == nil) {
                if (config.allow_cpu_fallback && config.compute_units != AneComputeUnits::cpu_only) {
                    MLModelConfiguration* cpu_cfg = [[MLModelConfiguration alloc] init];
                    cpu_cfg.allowLowPrecisionAccumulationOnGPU = NO;
                    cpu_cfg.computeUnits = MLComputeUnitsCPUOnly;
                    NSError* cpu_err = nil;
                    primary_model = [MLModel modelWithContentsOfURL:url
                                                      configuration:cpu_cfg
                                                              error:&cpu_err];
                    if (primary_model != nil) {
                        active_units = AneComputeUnits::cpu_only;
                        telemetry.cpu_fallbacks = 1;
                    } else {
                        cleanup_temp();
                        throw std::runtime_error(
                            ns_error_message(cpu_err, "Failed to load Core ML model on ANE and CPU"));
                    }
                } else {
                    cleanup_temp();
                    throw std::runtime_error(
                        ns_error_message(load_error, "Failed to load Core ML model"));
                }
            }
        }
    }

    ~Impl() {
        primary_model = nil;
        cpu_fallback_model = nil;
        in_memory_asset = nil;
        cleanup_temp();
    }

    void cleanup_temp() noexcept {
        if (owns_temp_compiled_dir && !compiled_path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(compiled_path, ec);
            owns_temp_compiled_dir = false;
        }
    }

    MLModel* ensure_cpu_fallback_model() {
        std::lock_guard<std::mutex> lock(mutex);
        if (cpu_fallback_model != nil) {
            return cpu_fallback_model;
        }
        @autoreleasepool {
            MLModelConfiguration* cpu_cfg = [[MLModelConfiguration alloc] init];
            cpu_cfg.allowLowPrecisionAccumulationOnGPU = NO;
            cpu_cfg.computeUnits = MLComputeUnitsCPUOnly;
            NSError* err = nil;
            if (in_memory_asset != nil) {
                cpu_fallback_model = load_model_from_asset_sync(in_memory_asset, cpu_cfg, &err);
            } else {
                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:compiled_path.c_str()]];
                cpu_fallback_model = [MLModel modelWithContentsOfURL:url configuration:cpu_cfg error:&err];
            }
            if (cpu_fallback_model == nil) {
                throw std::runtime_error(
                    ns_error_message(err, "Failed to instantiate CPU fallback MLModel"));
            }
        }
        return cpu_fallback_model;
    }

    [[nodiscard]] bool should_run_phase(AneDrafterPhase phase) const noexcept {
        const AneOffloadMode current = mode.load(std::memory_order_relaxed);
        if (current == AneOffloadMode::off) return false;
        if (current == AneOffloadMode::prime_only) return phase == AneDrafterPhase::prime;
        return true;
    }

    struct PreparedInvocation {
        id<MLFeatureProvider> input_provider = nil;
        MLPredictionOptions* options = nil;
        NSString* ns_hidden_out = nil;
        NSString* ns_logits_out = nil;
        MLMultiArray* hidden_out_view = nil;
        MLMultiArray* logits_out_view = nil;
        std::shared_ptr<IosurfaceMetalTensor::Impl> hidden_in_storage;
        std::shared_ptr<IosurfaceMetalTensor::Impl> hidden_out_storage;
        std::shared_ptr<IosurfaceMetalTensor::Impl> logits_out_storage;
        bool hidden_backing_proposed = false;
        bool logits_backing_proposed = false;
        bool zero_copy_input = false;
    };

    PreparedInvocation prepare_invocation(const IosurfaceMetalTensor& hidden_states,
                                          uint32_t token_id,
                                          uint32_t position,
                                          IosurfaceMetalTensor* draft_hidden_out,
                                          IosurfaceMetalTensor* draft_logits_out,
                                          uint32_t row_index) const {
        if (!hidden_states.impl_ || hidden_states.impl_->surface == nullptr) {
            throw std::logic_error("Cannot invoke CoreMlAneDrafter with moved-from hidden_states");
        }
        PreparedInvocation prep;
        prep.hidden_in_storage = hidden_states.impl_;
        MLModelDescription* desc = primary_model.modelDescription;

        NSString* ns_hidden_in =
            [NSString stringWithUTF8String:config.hidden_input_name.c_str()];
        MLFeatureDescription* hidden_in_desc = desc.inputDescriptionsByName[ns_hidden_in];
        if (hidden_in_desc == nil) {
            throw std::invalid_argument("Core ML model missing hidden input feature: " +
                                        config.hidden_input_name);
        }

        MLMultiArray* raw_in_view = hidden_states.create_row_multi_array_view(row_index);
        MLFeatureValue* raw_in_fv = [MLFeatureValue featureValueWithMultiArray:raw_in_view];

        NSMutableDictionary<NSString*, id>* features = [NSMutableDictionary dictionary];
        if ([hidden_in_desc isAllowedValue:raw_in_fv]) {
            features[ns_hidden_in] = raw_in_fv;
            prep.zero_copy_input = true;
        } else {
            MLMultiArrayConstraint* c = hidden_in_desc.multiArrayConstraint;
            NSError* alloc_err = nil;
            MLMultiArray* converted = [[MLMultiArray alloc] initWithShape:c.shape
                                                                 dataType:c.dataType
                                                                    error:&alloc_err];
            if (converted == nil) {
                throw std::runtime_error(
                    ns_error_message(alloc_err, "Failed to allocate adapted input MLMultiArray"));
            }
            if ([raw_in_view.shape isEqualToArray:c.shape]) {
                [raw_in_view transferToMultiArray:converted];
            } else if (static_cast<uint64_t>(converted.count) == hidden_states.cols()) {
                auto guard = hidden_states.cpu_read_guard();
                for (uint32_t i = 0; i < hidden_states.cols(); ++i) {
                    converted[static_cast<NSInteger>(i)] = @(guard.read_f32(row_index, i));
                }
            } else {
                throw std::invalid_argument("Incompatible hidden_states dimension for Core ML model");
            }
            features[ns_hidden_in] = [MLFeatureValue featureValueWithMultiArray:converted];
        }

        NSString* ns_tp_in =
            [NSString stringWithUTF8String:config.token_position_input_name.c_str()];
        MLFeatureDescription* tp_desc = desc.inputDescriptionsByName[ns_tp_in];
        if (tp_desc != nil && tp_desc.multiArrayConstraint != nil) {
            MLMultiArrayConstraint* tc = tp_desc.multiArrayConstraint;
            NSError* tp_err = nil;
            MLMultiArray* tp_arr = [[MLMultiArray alloc] initWithShape:tc.shape
                                                              dataType:tc.dataType
                                                                 error:&tp_err];
            if (tp_arr == nil || tp_arr.count < 2) {
                throw std::runtime_error(
                    ns_error_message(tp_err, "Failed to allocate token_position MLMultiArray"));
            }
            if (tc.dataType == MLMultiArrayDataTypeInt32) {
                tp_arr[0] = @(static_cast<int32_t>(token_id));
                tp_arr[1] = @(static_cast<int32_t>(position));
            } else {
                const auto encoded =
                    AneSyntheticDrafterSpec::encode_token_position_features(token_id, position);
                tp_arr[0] = @(encoded[0]);
                tp_arr[1] = @(encoded[1]);
            }
            features[ns_tp_in] = [MLFeatureValue featureValueWithMultiArray:tp_arr];
        }

        NSError* prov_err = nil;
        prep.input_provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&prov_err];
        if (prep.input_provider == nil) {
            throw std::runtime_error(
                ns_error_message(prov_err, "Failed to construct MLDictionaryFeatureProvider"));
        }

        prep.options = [[MLPredictionOptions alloc] init];
        NSMutableDictionary<NSString*, id>* backings = [NSMutableDictionary dictionary];

        if (draft_hidden_out != nullptr) {
            if (!draft_hidden_out->impl_ || draft_hidden_out->impl_->surface == nullptr) {
                throw std::logic_error("Cannot invoke CoreMlAneDrafter with moved-from draft_hidden_out");
            }
            prep.hidden_out_storage = draft_hidden_out->impl_;
            prep.ns_hidden_out =
                [NSString stringWithUTF8String:config.hidden_output_name.c_str()];
            MLFeatureDescription* out_desc = desc.outputDescriptionsByName[prep.ns_hidden_out];
            if (out_desc == nil) {
                throw std::invalid_argument("Core ML model missing hidden output feature: " +
                                            config.hidden_output_name);
            }
            prep.hidden_out_view = draft_hidden_out->create_row_multi_array_view(row_index);
            if ([out_desc isAllowedValue:[MLFeatureValue featureValueWithMultiArray:prep.hidden_out_view]]) {
                backings[prep.ns_hidden_out] = prep.hidden_out_view;
                prep.hidden_backing_proposed = true;
            }
        }

        if (draft_logits_out != nullptr) {
            if (!draft_logits_out->impl_ || draft_logits_out->impl_->surface == nullptr) {
                throw std::logic_error("Cannot invoke CoreMlAneDrafter with moved-from draft_logits_out");
            }
            prep.logits_out_storage = draft_logits_out->impl_;
            prep.ns_logits_out =
                [NSString stringWithUTF8String:config.logits_output_name.c_str()];
            MLFeatureDescription* out_desc = desc.outputDescriptionsByName[prep.ns_logits_out];
            if (out_desc == nil) {
                throw std::invalid_argument("Core ML model missing logits output feature: " +
                                            config.logits_output_name);
            }
            prep.logits_out_view = draft_logits_out->create_row_multi_array_view(row_index);
            if ([out_desc isAllowedValue:[MLFeatureValue featureValueWithMultiArray:prep.logits_out_view]]) {
                backings[prep.ns_logits_out] = prep.logits_out_view;
                prep.logits_backing_proposed = true;
            }
        }

        if (backings.count > 0u) {
            prep.options.outputBackings = backings;
        }
        return prep;
    }

    static bool materialise_output_feature(
        id<MLFeatureProvider> prediction,
        NSString* feature_name,
        MLMultiArray* dest_row_view,
        const std::shared_ptr<IosurfaceMetalTensor::Impl>& dest_storage,
        uint32_t row_index,
        bool backing_proposed) {
        if (!dest_storage || dest_storage->surface == nullptr || feature_name == nil) {
            return false;
        }
        MLFeatureValue* fv = [prediction featureValueForName:feature_name];
        if (fv == nil || fv.multiArrayValue == nil) {
            throw std::runtime_error("Core ML prediction omitted expected output multiArray");
        }
        MLMultiArray* produced = fv.multiArrayValue;
        if (backing_proposed && produced == dest_row_view) {
            return true;
        }
        if ([produced.shape isEqualToArray:dest_row_view.shape]) {
            [produced transferToMultiArray:dest_row_view];
        } else if (static_cast<uint64_t>(produced.count) == dest_storage->cols) {
            if (row_index >= dest_storage->rows) {
                throw std::out_of_range("Row index out of bounds during output materialisation");
            }
            if (IOSurfaceLock(dest_storage->surface, 0, nullptr) != kIOReturnSuccess) {
                throw std::runtime_error("IOSurfaceLock(read-write) failed during output materialisation");
            }
            struct UnlockGuard {
                IOSurfaceRef surface;
                ~UnlockGuard() { (void)IOSurfaceUnlock(surface, 0, nullptr); }
            } unlock_guard{dest_storage->surface};
            auto* base = static_cast<std::byte*>(IOSurfaceGetBaseAddress(dest_storage->surface));
            if (base == nullptr) {
                throw std::runtime_error("IOSurfaceGetBaseAddress returned null during output materialisation");
            }
            void* rptr = base + static_cast<size_t>(row_index) * static_cast<size_t>(dest_storage->bytes_per_row);
            for (uint32_t c = 0; c < dest_storage->cols; ++c) {
                const float val = produced[static_cast<NSInteger>(c)].floatValue;
                if (dest_storage->dtype == AneTensorDType::fp32) {
                    static_cast<float*>(rptr)[c] = val;
                } else {
                    static_cast<uint16_t*>(rptr)[c] = fp32_to_fp16_bits(val);
                }
            }
        } else {
            throw std::runtime_error("Core ML output multiArray count mismatch against destination");
        }
        return false;
    }

    void record_telemetry(AneDrafterPhase phase,
                          bool is_async,
                          const AnePredictResult& res) {
        std::lock_guard<std::mutex> lock(mutex);
        ++telemetry.total_requests;
        if (!res.executed) {
            ++telemetry.mode_skips;
            return;
        }
        if (phase == AneDrafterPhase::prime) {
            ++telemetry.prime_predictions;
        } else {
            ++telemetry.draft_predictions;
        }
        if (is_async) {
            ++telemetry.async_predictions;
        }
        if (res.used_cpu_fallback) {
            ++telemetry.cpu_fallbacks;
        }
        if (res.used_zero_copy_input) {
            ++telemetry.input_zero_copy_views;
        }
        if (res.used_zero_copy_output_backing) {
            ++telemetry.output_backing_zero_copy_hits;
        }
        telemetry.last_ane_predict_ms = res.ane_predict_ms;
        telemetry.total_ane_predict_ms += res.ane_predict_ms;
        if (telemetry.min_ane_predict_ms == 0.0 ||
            res.ane_predict_ms < telemetry.min_ane_predict_ms) {
            telemetry.min_ane_predict_ms = res.ane_predict_ms;
        }
        if (res.ane_predict_ms > telemetry.max_ane_predict_ms) {
            telemetry.max_ane_predict_ms = res.ane_predict_ms;
        }
    }

    struct PreparedOutputTensor {
        NSString* ns_name = nil;
        MLMultiArray* view = nil;
        std::shared_ptr<IosurfaceMetalTensor::Impl> storage;
        bool backing_proposed = false;
    };

    struct PreparedTensorInvocation {
        id<MLFeatureProvider> input_provider = nil;
        MLPredictionOptions* options = nil;
        std::vector<std::shared_ptr<IosurfaceMetalTensor::Impl>> input_storages;
        std::vector<PreparedOutputTensor> outputs;
        bool all_zero_copy_inputs = true;
    };

    PreparedTensorInvocation prepare_tensor_invocation(
        std::span<const AneNamedTensorBinding> inputs,
        std::span<const AneNamedMutableTensorBinding> outputs) const {
        if (inputs.empty()) {
            throw std::invalid_argument("CoreMlAneDrafter predict_tensors requires at least one input");
        }
        PreparedTensorInvocation prep;
        prep.input_storages.reserve(inputs.size());
        prep.outputs.reserve(outputs.size());

        MLModelDescription* desc = primary_model.modelDescription;
        NSMutableDictionary<NSString*, id>* features =
            [NSMutableDictionary dictionaryWithCapacity:inputs.size()];

        for (const auto& binding : inputs) {
            if (binding.tensor == nullptr || !binding.tensor->impl_ ||
                binding.tensor->impl_->surface == nullptr) {
                throw std::logic_error("CoreMlAneDrafter input tensor is null or moved-from: " +
                                       std::string(binding.name));
            }
            prep.input_storages.push_back(binding.tensor->impl_);
            const std::string name_str(binding.name);
            NSString* ns_name = [NSString stringWithUTF8String:name_str.c_str()];
            MLFeatureDescription* in_desc = desc.inputDescriptionsByName[ns_name];
            if (in_desc == nil) {
                throw std::invalid_argument("Core ML model missing input feature: " + name_str);
            }
            MLMultiArray* view = binding.tensor->create_multi_array_view();
            MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:view];
            if ([in_desc isAllowedValue:fv]) {
                features[ns_name] = fv;
            } else {
                prep.all_zero_copy_inputs = false;
                MLMultiArrayConstraint* c = in_desc.multiArrayConstraint;
                NSError* alloc_err = nil;
                MLMultiArray* converted = [[MLMultiArray alloc] initWithShape:c.shape
                                                                     dataType:c.dataType
                                                                        error:&alloc_err];
                if (converted == nil || ![view.shape isEqualToArray:c.shape]) {
                    throw std::runtime_error(ns_error_message(
                        alloc_err, "Failed to adapt full input MLMultiArray for " + name_str));
                }
                [view transferToMultiArray:converted];
                features[ns_name] = [MLFeatureValue featureValueWithMultiArray:converted];
            }
        }

        NSError* prov_err = nil;
        prep.input_provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&prov_err];
        if (prep.input_provider == nil) {
            throw std::runtime_error(ns_error_message(
                prov_err, "Failed to construct MLDictionaryFeatureProvider for predict_tensors"));
        }

        prep.options = [[MLPredictionOptions alloc] init];
        NSMutableDictionary<NSString*, id>* backings =
            [NSMutableDictionary dictionaryWithCapacity:outputs.size()];

        for (const auto& out_bind : outputs) {
            if (out_bind.tensor == nullptr || !out_bind.tensor->impl_ ||
                out_bind.tensor->impl_->surface == nullptr) {
                throw std::logic_error("CoreMlAneDrafter output tensor is null or moved-from: " +
                                       std::string(out_bind.name));
            }
            const std::string name_str(out_bind.name);
            NSString* ns_name = [NSString stringWithUTF8String:name_str.c_str()];
            MLFeatureDescription* out_desc = desc.outputDescriptionsByName[ns_name];
            if (out_desc == nil) {
                throw std::invalid_argument("Core ML model missing output feature: " + name_str);
            }
            PreparedOutputTensor item;
            item.ns_name = ns_name;
            item.view = out_bind.tensor->create_multi_array_view();
            item.storage = out_bind.tensor->impl_;
            if ([out_desc isAllowedValue:[MLFeatureValue featureValueWithMultiArray:item.view]]) {
                backings[ns_name] = item.view;
                item.backing_proposed = true;
            }
            prep.outputs.push_back(std::move(item));
        }

        if (backings.count > 0u) {
            prep.options.outputBackings = backings;
        }
        return prep;
    }

    static bool materialise_full_tensor_outputs(
        id<MLFeatureProvider> prediction,
        const std::vector<PreparedOutputTensor>& outputs) {
        if (outputs.empty()) return false;
        bool all_zero_copy = true;
        for (const auto& out : outputs) {
            MLFeatureValue* fv = [prediction featureValueForName:out.ns_name];
            if (fv == nil || fv.multiArrayValue == nil) {
                throw std::runtime_error("Core ML prediction omitted expected output feature");
            }
            MLMultiArray* produced = fv.multiArrayValue;
            if (out.backing_proposed && produced == out.view) {
                continue;
            }
            all_zero_copy = false;
            if (![produced.shape isEqualToArray:out.view.shape]) {
                throw std::runtime_error("Core ML output tensor shape mismatch against IOSurface");
            }
            [produced transferToMultiArray:out.view];
        }
        return all_zero_copy;
    }
};

CoreMlAneDrafter::CoreMlAneDrafter(const std::filesystem::path& model_path,
                                   const AneDrafterConfig& config)
    : impl_(std::make_shared<Impl>(model_path, config)) {}

CoreMlAneDrafter::CoreMlAneDrafter(std::span<const std::byte> mlprogram_spec,
                                   std::span<const std::byte> weight_blob,
                                   const AneDrafterConfig& config)
    : impl_(std::make_shared<Impl>(mlprogram_spec, weight_blob, config)) {}

CoreMlAneDrafter::~CoreMlAneDrafter() = default;
CoreMlAneDrafter::CoreMlAneDrafter(CoreMlAneDrafter&&) noexcept = default;
CoreMlAneDrafter& CoreMlAneDrafter::operator=(CoreMlAneDrafter&&) noexcept = default;

void CoreMlAneDrafter::set_mode(AneOffloadMode mode) noexcept {
    if (impl_) impl_->mode.store(mode, std::memory_order_relaxed);
}

AneOffloadMode CoreMlAneDrafter::mode() const noexcept {
    return impl_ ? impl_->mode.load(std::memory_order_relaxed) : AneOffloadMode::off;
}

AneComputeUnits CoreMlAneDrafter::configured_compute_units() const noexcept {
    return impl_ ? impl_->config.compute_units : AneComputeUnits::cpu_only;
}

AneComputeUnits CoreMlAneDrafter::active_compute_units() const noexcept {
    return impl_ ? impl_->active_units : AneComputeUnits::cpu_only;
}

bool CoreMlAneDrafter::should_execute(AneDrafterPhase phase) const noexcept {
    return impl_ ? impl_->should_run_phase(phase) : false;
}

AneResidencyReport CoreMlAneDrafter::inspect_residency() const {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    if (impl_->in_memory_asset != nil) {
        return inspect_compute_plan_for_asset(impl_->in_memory_asset, impl_->config.compute_units);
    }
    return inspect_ane_residency(impl_->compiled_path, impl_->config.compute_units);
}

AnePredictResult CoreMlAneDrafter::predict_tensors(
    AneDrafterPhase phase,
    std::span<const AneNamedTensorBinding> inputs,
    std::span<const AneNamedMutableTensorBinding> outputs,
    uint32_t rows_hint) {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    AnePredictResult result{};
    if (!impl_->should_run_phase(phase)) {
        impl_->record_telemetry(phase, false, result);
        return result;
    }

    @autoreleasepool {
        auto prep = impl_->prepare_tensor_invocation(inputs, outputs);
        const auto t0 = std::chrono::steady_clock::now();
        NSError* pred_err = nil;
        id<MLFeatureProvider> prediction =
            [impl_->primary_model predictionFromFeatures:prep.input_provider
                                                 options:prep.options
                                                   error:&pred_err];
        if (prediction == nil) {
            if (impl_->config.allow_cpu_fallback &&
                impl_->active_units != AneComputeUnits::cpu_only) {
                MLModel* cpu_model = impl_->ensure_cpu_fallback_model();
                NSError* cpu_err = nil;
                prediction = [cpu_model predictionFromFeatures:prep.input_provider
                                                       options:prep.options
                                                         error:&cpu_err];
                if (prediction == nil) {
                    throw std::runtime_error(ns_error_message(
                        cpu_err, "Core ML predict_tensors failed on ANE and CPU"));
                }
                result.used_cpu_fallback = true;
            } else {
                throw std::runtime_error(ns_error_message(
                    pred_err, "Core ML synchronous predict_tensors failed"));
            }
        }
        const auto t1 = std::chrono::steady_clock::now();

        result.used_zero_copy_output_backing =
            Impl::materialise_full_tensor_outputs(prediction, prep.outputs);
        result.executed = true;
        result.used_zero_copy_input = prep.all_zero_copy_inputs;
        result.rows_processed = rows_hint;
        result.ane_predict_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    impl_->record_telemetry(phase, false, result);
    return result;
}

std::future<AnePredictResult> CoreMlAneDrafter::predict_tensors_async(
    AneDrafterPhase phase,
    std::span<const AneNamedTensorBinding> inputs,
    std::span<const AneNamedMutableTensorBinding> outputs,
    uint32_t rows_hint) {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    auto promise = std::make_shared<std::promise<AnePredictResult>>();
    std::future<AnePredictResult> future = promise->get_future();

    std::shared_ptr<Impl> retained_impl = impl_;
    if (!retained_impl->should_run_phase(phase)) {
        AnePredictResult skipped{};
        retained_impl->record_telemetry(phase, true, skipped);
        promise->set_value(skipped);
        return future;
    }

    @autoreleasepool {
        auto prep = retained_impl->prepare_tensor_invocation(inputs, outputs);
        MLModel* model = retained_impl->primary_model;
        const auto t0 = std::chrono::steady_clock::now();

        [model
            predictionFromFeatures:prep.input_provider
                           options:prep.options
                 completionHandler:^(id<MLFeatureProvider> _Nullable output,
                                     NSError* _Nullable error) {
                     try {
                         AnePredictResult res{};
                         id<MLFeatureProvider> resolved = output;
                         if (resolved == nil) {
                             if (retained_impl->config.allow_cpu_fallback &&
                                 retained_impl->active_units != AneComputeUnits::cpu_only) {
                                 MLModel* cpu_model = retained_impl->ensure_cpu_fallback_model();
                                 NSError* cpu_err = nil;
                                 resolved = [cpu_model predictionFromFeatures:prep.input_provider
                                                                      options:prep.options
                                                                        error:&cpu_err];
                                 if (resolved == nil) {
                                     throw std::runtime_error(ns_error_message(
                                         cpu_err, "Async Core ML predict_tensors fallback failed"));
                                 }
                                 res.used_cpu_fallback = true;
                             } else {
                                 throw std::runtime_error(ns_error_message(
                                     error, "Async Core ML predict_tensors failed"));
                             }
                         }
                         const auto t1 = std::chrono::steady_clock::now();
                         res.used_zero_copy_output_backing =
                             Impl::materialise_full_tensor_outputs(resolved, prep.outputs);
                         res.executed = true;
                         res.used_zero_copy_input = prep.all_zero_copy_inputs;
                         res.rows_processed = rows_hint;
                         res.ane_predict_ms =
                             std::chrono::duration<double, std::milli>(t1 - t0).count();
                         retained_impl->record_telemetry(phase, true, res);
                         promise->set_value(res);
                     } catch (...) {
                         promise->set_exception(std::current_exception());
                     }
                 }];
    }
    return future;
}

AneDrafterTelemetry CoreMlAneDrafter::telemetry() const {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->telemetry;
}

void CoreMlAneDrafter::reset_telemetry() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->telemetry = AneDrafterTelemetry{};
}

AnePredictResult CoreMlAneDrafter::predict(AneDrafterPhase phase,
                                           const IosurfaceMetalTensor& hidden_states,
                                           uint32_t token_id,
                                           uint32_t position,
                                           IosurfaceMetalTensor* draft_hidden_out,
                                           IosurfaceMetalTensor* draft_logits_out,
                                           uint32_t row_index) {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    AnePredictResult result{};
    if (!impl_->should_run_phase(phase)) {
        impl_->record_telemetry(phase, false, result);
        return result;
    }

    @autoreleasepool {
        auto prep = impl_->prepare_invocation(
            hidden_states, token_id, position, draft_hidden_out, draft_logits_out, row_index);

        const auto t0 = std::chrono::steady_clock::now();
        NSError* pred_err = nil;
        id<MLFeatureProvider> prediction =
            [impl_->primary_model predictionFromFeatures:prep.input_provider
                                                 options:prep.options
                                                   error:&pred_err];
        if (prediction == nil) {
            if (impl_->config.allow_cpu_fallback &&
                impl_->active_units != AneComputeUnits::cpu_only) {
                MLModel* cpu_model = impl_->ensure_cpu_fallback_model();
                NSError* cpu_err = nil;
                prediction = [cpu_model predictionFromFeatures:prep.input_provider
                                                       options:prep.options
                                                         error:&cpu_err];
                if (prediction == nil) {
                    throw std::runtime_error(
                        ns_error_message(cpu_err, "Core ML prediction failed on ANE and CPU"));
                }
                result.used_cpu_fallback = true;
            } else {
                throw std::runtime_error(
                    ns_error_message(pred_err, "Core ML synchronous prediction failed"));
            }
        }
        const auto t1 = std::chrono::steady_clock::now();

        const bool zc_hidden = Impl::materialise_output_feature(
            prediction, prep.ns_hidden_out, prep.hidden_out_view,
            prep.hidden_out_storage, row_index, prep.hidden_backing_proposed);
        const bool zc_logits = Impl::materialise_output_feature(
            prediction, prep.ns_logits_out, prep.logits_out_view,
            prep.logits_out_storage, row_index, prep.logits_backing_proposed);

        result.executed = true;
        result.used_zero_copy_input = prep.zero_copy_input;
        result.used_zero_copy_output_backing = zc_hidden || zc_logits;
        result.rows_processed = 1u;
        result.ane_predict_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    impl_->record_telemetry(phase, false, result);
    return result;
}

AnePredictResult CoreMlAneDrafter::prime_context(const IosurfaceMetalTensor& hidden_states,
                                                 std::span<const uint32_t> token_ids,
                                                 uint32_t start_position,
                                                 IosurfaceMetalTensor* draft_hidden_out,
                                                 IosurfaceMetalTensor* draft_logits_out) {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    if (token_ids.empty() || token_ids.size() > hidden_states.rows()) {
        throw std::invalid_argument("prime_context token_ids count exceeds hidden_states rows");
    }
    AnePredictResult aggregate{};
    if (!impl_->should_run_phase(AneDrafterPhase::prime)) {
        impl_->record_telemetry(AneDrafterPhase::prime, false, aggregate);
        return aggregate;
    }

    for (uint32_t r = 0; r < static_cast<uint32_t>(token_ids.size()); ++r) {
        const AnePredictResult step = predict(
            AneDrafterPhase::prime, hidden_states, token_ids[r], start_position + r,
            draft_hidden_out, draft_logits_out, r);
        aggregate.executed = aggregate.executed || step.executed;
        aggregate.used_cpu_fallback = aggregate.used_cpu_fallback || step.used_cpu_fallback;
        aggregate.used_zero_copy_input =
            aggregate.used_zero_copy_input || step.used_zero_copy_input;
        aggregate.used_zero_copy_output_backing =
            aggregate.used_zero_copy_output_backing || step.used_zero_copy_output_backing;
        aggregate.rows_processed += step.rows_processed;
        aggregate.ane_predict_ms += step.ane_predict_ms;
    }
    return aggregate;
}

AnePredictResult CoreMlAneDrafter::draft_step(const IosurfaceMetalTensor& hidden_states,
                                              uint32_t token_id,
                                              uint32_t position,
                                              IosurfaceMetalTensor* draft_hidden_out,
                                              IosurfaceMetalTensor* draft_logits_out,
                                              uint32_t row_index) {
    return predict(AneDrafterPhase::draft, hidden_states, token_id, position,
                   draft_hidden_out, draft_logits_out, row_index);
}

std::future<AnePredictResult> CoreMlAneDrafter::predict_async(
    AneDrafterPhase phase,
    const IosurfaceMetalTensor& hidden_states,
    uint32_t token_id,
    uint32_t position,
    IosurfaceMetalTensor* draft_hidden_out,
    IosurfaceMetalTensor* draft_logits_out,
    uint32_t row_index) {
    if (!impl_) throw std::logic_error("CoreMlAneDrafter is moved-from");
    auto promise = std::make_shared<std::promise<AnePredictResult>>();
    std::future<AnePredictResult> future = promise->get_future();

    std::shared_ptr<Impl> retained_impl = impl_;
    if (!retained_impl->should_run_phase(phase)) {
        AnePredictResult skipped{};
        retained_impl->record_telemetry(phase, true, skipped);
        promise->set_value(skipped);
        return future;
    }

    @autoreleasepool {
        auto prep = retained_impl->prepare_invocation(
            hidden_states, token_id, position, draft_hidden_out, draft_logits_out, row_index);
        MLModel* model = retained_impl->primary_model;
        const auto t0 = std::chrono::steady_clock::now();

        [model
            predictionFromFeatures:prep.input_provider
                           options:prep.options
                 completionHandler:^(id<MLFeatureProvider> _Nullable output,
                                     NSError* _Nullable error) {
                     try {
                         AnePredictResult res{};
                         id<MLFeatureProvider> resolved = output;
                         if (resolved == nil) {
                             if (retained_impl->config.allow_cpu_fallback &&
                                 retained_impl->active_units != AneComputeUnits::cpu_only) {
                                 MLModel* cpu_model = retained_impl->ensure_cpu_fallback_model();
                                 NSError* cpu_err = nil;
                                 resolved = [cpu_model predictionFromFeatures:prep.input_provider
                                                                      options:prep.options
                                                                        error:&cpu_err];
                                 if (resolved == nil) {
                                     throw std::runtime_error(ns_error_message(
                                         cpu_err, "Async Core ML fallback failed"));
                                 }
                                 res.used_cpu_fallback = true;
                             } else {
                                 throw std::runtime_error(ns_error_message(
                                     error, "Async Core ML prediction failed"));
                             }
                         }
                         const auto t1 = std::chrono::steady_clock::now();
                         const bool zc_h = Impl::materialise_output_feature(
                             resolved, prep.ns_hidden_out, prep.hidden_out_view,
                             prep.hidden_out_storage, row_index, prep.hidden_backing_proposed);
                         const bool zc_l = Impl::materialise_output_feature(
                             resolved, prep.ns_logits_out, prep.logits_out_view,
                             prep.logits_out_storage, row_index, prep.logits_backing_proposed);

                         res.executed = true;
                         res.used_zero_copy_input = prep.zero_copy_input;
                         res.used_zero_copy_output_backing = zc_h || zc_l;
                         res.rows_processed = 1u;
                         res.ane_predict_ms =
                             std::chrono::duration<double, std::milli>(t1 - t0).count();
                         retained_impl->record_telemetry(phase, true, res);
                         promise->set_value(res);
                     } catch (...) {
                         promise->set_exception(std::current_exception());
                     }
                 }];
    }
    return future;
}

// ============================================================================
// Exact 2^53 Integer-Grid CDF Lossless Speculative Rejection Sampler
// ============================================================================

namespace {

void validate_sampling_params(const AneSamplingParams& params) {
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
        throw std::invalid_argument("AneSamplingParams temperature must be finite and >= 0");
    }
    if (!std::isfinite(params.top_p) || params.top_p <= 0.0f || params.top_p > 1.0f) {
        throw std::invalid_argument("AneSamplingParams top_p must lie in (0, 1]");
    }
}

[[nodiscard]] uint32_t argmax_f32_tie_lowest(std::span<const float> row) {
    if (row.empty()) {
        throw std::invalid_argument("Cannot compute argmax of empty logit row");
    }
    uint32_t best_id = 0u;
    float best_val = row[0];
    if (!std::isfinite(best_val)) {
        throw std::invalid_argument("Non-finite logit encountered in argmax");
    }
    for (uint32_t v = 1u; v < static_cast<uint32_t>(row.size()); ++v) {
        const float val = row[v];
        if (!std::isfinite(val)) {
            throw std::invalid_argument("Non-finite logit encountered in argmax");
        }
        if (val > best_val) {
            best_val = val;
            best_id = v;
        }
    }
    return best_id;
}

[[nodiscard]] uint32_t argmax_f64_tie_lowest(std::span<const double> row) {
    if (row.empty()) {
        throw std::invalid_argument("Cannot compute argmax of empty probability row");
    }
    uint32_t best_id = 0u;
    double best_val = row[0];
    if (!std::isfinite(best_val) || best_val < 0.0) {
        throw std::invalid_argument("Invalid probability encountered in argmax");
    }
    for (uint32_t v = 1u; v < static_cast<uint32_t>(row.size()); ++v) {
        const double val = row[v];
        if (!std::isfinite(val) || val < 0.0) {
            throw std::invalid_argument("Invalid probability encountered in argmax");
        }
        if (val > best_val) {
            best_val = val;
            best_id = v;
        }
    }
    if (best_val <= 0.0) {
        throw std::invalid_argument("Target probability row has zero total mass");
    }
    return best_id;
}

// Quantises normalised or positive unnormalised weights onto the exact 2^53 integer grid
// using Hamilton's largest-remainder method so sum_v units[v] == 2^53 bit-exactly.
void quantise_weights_to_grid53(std::span<const double> weights,
                                double weight_sum,
                                std::span<uint64_t> out_units,
                                bool allow_all_zero) {
    const size_t vocab = weights.size();
    std::fill(out_units.begin(), out_units.end(), 0ULL);
    if (weight_sum <= 0.0) {
        if (allow_all_zero) {
            return;
        }
        throw std::invalid_argument("Probability distribution must have positive total mass");
    }

    struct RemainderEntry {
        double frac = 0.0;
        uint32_t id = 0;
    };
    std::vector<RemainderEntry> remainders;
    remainders.reserve(vocab);

    uint64_t floor_sum = 0ULL;
    const double scale = static_cast<double>(kAneCdf53GridSize) / weight_sum;
    for (uint32_t v = 0; v < static_cast<uint32_t>(vocab); ++v) {
        const double w = weights[v];
        if (w <= 0.0) continue;
        const double scaled = w * scale;
        const double fl = std::floor(scaled);
        const auto units = static_cast<uint64_t>(fl);
        out_units[v] = units;
        floor_sum += units;
        remainders.push_back(RemainderEntry{scaled - fl, v});
    }

    if (floor_sum < kAneCdf53GridSize) {
        const uint64_t deficit = kAneCdf53GridSize - floor_sum;
        std::sort(remainders.begin(), remainders.end(),
                  [](const RemainderEntry& a, const RemainderEntry& b) {
                      if (a.frac != b.frac) return a.frac > b.frac;
                      return a.id < b.id;
                  });
        for (uint64_t i = 0; i < deficit && i < remainders.size(); ++i) {
            out_units[remainders[i].id] += 1ULL;
        }
    } else if (floor_sum > kAneCdf53GridSize) {
        uint64_t excess = floor_sum - kAneCdf53GridSize;
        for (size_t i = remainders.size(); i > 0 && excess > 0; --i) {
            const uint32_t id = remainders[i - 1u].id;
            if (out_units[id] > 0ULL) {
                --out_units[id];
                --excess;
            }
        }
    }
}

void quantise_logits_row_cdf53(std::span<const float> logits,
                               const AneSamplingParams& params,
                               std::span<uint64_t> out_units) {
    const size_t vocab = logits.size();
    if (vocab == 0u || out_units.size() != vocab) {
        throw std::invalid_argument("Invalid vocabulary geometry in quantise_logits_row_cdf53");
    }
    validate_sampling_params(params);

    if (params.temperature == 0.0f) {
        std::fill(out_units.begin(), out_units.end(), 0ULL);
        out_units[argmax_f32_tie_lowest(logits)] = kAneCdf53GridSize;
        return;
    }

    for (float val : logits) {
        if (!std::isfinite(val)) {
            throw std::invalid_argument("Non-finite logit encountered during softmax quantisation");
        }
    }

    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    const size_t keep_k =
        (params.top_k > 0u && params.top_k < vocab) ? static_cast<size_t>(params.top_k) : vocab;

    auto cmp = [&](uint32_t a, uint32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    };
    if (keep_k < vocab) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep_k),
                          order.end(), cmp);
    } else {
        std::sort(order.begin(), order.end(), cmp);
    }

    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    const double max_logit = static_cast<double>(logits[order[0]]);

    std::vector<double> kept_weights(keep_k, 0.0);
    double sum_k = 0.0;
    for (size_t i = 0; i < keep_k; ++i) {
        const double w = std::exp((static_cast<double>(logits[order[i]]) - max_logit) * inv_temp);
        kept_weights[i] = w;
        sum_k += w;
    }

    size_t nucleus_count = keep_k;
    if (params.top_p < 1.0f && sum_k > 0.0) {
        const double threshold = static_cast<double>(params.top_p) * sum_k;
        double cum = 0.0;
        for (size_t i = 0; i < keep_k; ++i) {
            cum += kept_weights[i];
            if (cum >= threshold) {
                nucleus_count = i + 1u;
                // Retain exact logit ties at the nucleus boundary.
                while (nucleus_count < keep_k &&
                       logits[order[nucleus_count]] == logits[order[i]]) {
                    cum += kept_weights[nucleus_count];
                    ++nucleus_count;
                }
                break;
            }
        }
    }

    std::vector<double> dense_weights(vocab, 0.0);
    double final_sum = 0.0;
    for (size_t i = 0; i < nucleus_count; ++i) {
        dense_weights[order[i]] = kept_weights[i];
        final_sum += kept_weights[i];
    }
    quantise_weights_to_grid53(dense_weights, final_sum, out_units, false);
}

// Samples from an arbitrary positive integer-weight distribution (sum S <= 2^53)
// on the exact 2^53 dyadic grid using pure 128-bit integer products:
// picks unique v where cum_{v-1} * 2^53 <= u_53 * S < cum_v * 2^53.
[[nodiscard]] uint32_t sample_weighted_grid53(std::span<const uint64_t> units,
                                              uint64_t total_units,
                                              SplitMix64Rng& rng) {
    if (total_units == 0ULL || units.empty()) {
        throw std::logic_error("Cannot sample from empty or zero-mass grid distribution");
    }
    const uint64_t u53 = rng.next_grid_u53();
    if (total_units == kAneCdf53GridSize) {
        uint64_t cum = 0ULL;
        uint32_t last_nonzero = 0u;
        for (uint32_t v = 0; v < static_cast<uint32_t>(units.size()); ++v) {
            const uint64_t m = units[v];
            if (m == 0ULL) continue;
            last_nonzero = v;
            cum += m;
            if (u53 < cum) {
                return v;
            }
        }
        return last_nonzero;
    }

    const UInt128 rhs = mul_u64_u64(u53, total_units);
    uint64_t cum = 0ULL;
    uint32_t last_nonzero = 0u;
    for (uint32_t v = 0; v < static_cast<uint32_t>(units.size()); ++v) {
        const uint64_t m = units[v];
        if (m == 0ULL) continue;
        last_nonzero = v;
        cum += m;
        const UInt128 lhs = mul_u64_u64(cum, kAneCdf53GridSize);
        if (rhs < lhs) {
            return v;
        }
    }
    return last_nonzero;
}

[[nodiscard]] AneVerifyResult verify_quantised_grid53(
    std::span<const uint32_t> draft_tokens,
    const std::vector<std::vector<uint64_t>>& q_rows,
    const std::vector<std::vector<uint64_t>>& p_rows,
    uint32_t vocab_size,
    uint64_t seed,
    uint64_t step_offset) {
    const size_t k = draft_tokens.size();
    SplitMix64Rng rng(seed, step_offset);
    AneVerifyResult res{};

    std::vector<uint64_t> residual(vocab_size, 0ULL);

    for (size_t t = 0; t < k; ++t) {
        const uint32_t d_t = draft_tokens[t];
        if (d_t >= vocab_size) {
            throw std::out_of_range("Draft token ID exceeds vocabulary size");
        }

        const auto& q_t = q_rows[t];
        const auto& p_t = p_rows[t];
        const uint64_t q_mass = q_t[d_t];
        const uint64_t p_mass = p_t[d_t];

        // Zero-division safety: if q_t(d_t) == 0, d_t lies outside q_t's support (never accept
        // an off-support or zero-target-mass token via 0 >= 0; reject and draw directly from p_t).
        if (q_mass == 0ULL) {
            const uint32_t replacement =
                sample_weighted_grid53(p_t, kAneCdf53GridSize, rng);
            res.emitted_tokens[res.accepted_count] = replacement;
            res.bonus_or_replacement_token = replacement;
            res.emitted_count = res.accepted_count + 1u;
            res.all_accepted = false;
            res.rng_draws_consumed = rng.draws_consumed();
            res.final_rng_state = rng.state();
            return res;
        }

        bool accepted = false;
        if (p_mass >= q_mass) {
            accepted = true;
        } else {
            // Accept iff u_53 / 2^53 < p_mass / q_mass <=> u_53 * q_mass < p_mass * 2^53.
            const uint64_t u_acc = rng.next_grid_u53();
            accepted = mul_u64_u64(u_acc, q_mass) < mul_u64_u64(p_mass, kAneCdf53GridSize);
        }

        if (accepted) {
            res.emitted_tokens[res.accepted_count] = d_t;
            ++res.accepted_count;
            continue;
        }

        // First rejection at step t: sample replacement from max(0, p_t(v) - q_t(v)).
        uint64_t residual_sum = 0ULL;
        for (uint32_t v = 0; v < vocab_size; ++v) {
            const uint64_t diff = p_t[v] > q_t[v] ? (p_t[v] - q_t[v]) : 0ULL;
            residual[v] = diff;
            residual_sum += diff;
        }

        const uint32_t replacement =
            residual_sum > 0ULL
                ? sample_weighted_grid53(residual, residual_sum, rng)
                : sample_weighted_grid53(p_t, kAneCdf53GridSize, rng);

        res.emitted_tokens[res.accepted_count] = replacement;
        res.bonus_or_replacement_token = replacement;
        res.emitted_count = res.accepted_count + 1u;
        res.all_accepted = false;
        res.rng_draws_consumed = rng.draws_consumed();
        res.final_rng_state = rng.state();
        return res;
    }

    // All K draft tokens accepted: sample bonus token K from p_K.
    const uint32_t bonus = sample_weighted_grid53(p_rows[k], kAneCdf53GridSize, rng);
    res.emitted_tokens[k] = bonus;
    res.bonus_or_replacement_token = bonus;
    res.emitted_count = static_cast<uint32_t>(k) + 1u;
    res.all_accepted = true;
    res.rng_draws_consumed = rng.draws_consumed();
    res.final_rng_state = rng.state();
    return res;
}

} // namespace

std::vector<uint64_t> quantise_logits_cdf53(
    std::span<const float> logits,
    const AneSamplingParams& params) {
    if (logits.empty()) {
        throw std::invalid_argument("quantise_logits_cdf53 requires non-empty logits");
    }
    std::vector<uint64_t> units(logits.size(), 0ULL);
    quantise_logits_row_cdf53(logits, params, units);
    return units;
}

uint32_t sample_token_cdf53(std::span<const uint64_t> cdf53_mass_units, SplitMix64Rng& rng) {
    uint64_t total = 0ULL;
    for (uint64_t m : cdf53_mass_units) {
        total += m;
    }
    return sample_weighted_grid53(cdf53_mass_units, total, rng);
}

uint32_t sample_logits_cdf53(std::span<const float> logits,
                             const AneSamplingParams& params,
                             SplitMix64Rng& rng) {
    validate_sampling_params(params);
    if (params.temperature == 0.0f) {
        return argmax_f32_tie_lowest(logits);
    }
    const auto units = quantise_logits_cdf53(logits, params);
    return sample_weighted_grid53(units, kAneCdf53GridSize, rng);
}

AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    std::span<const float> draft_logits,
    std::span<const float> target_logits,
    uint32_t vocab_size,
    const AneSamplingParams& draft_params,
    const AneSamplingParams& target_params,
    uint64_t seed,
    uint64_t step_offset) {
    const size_t k = draft_tokens.size();
    if (k == 0u || k > kMaxAneDraftTokens) {
        throw std::invalid_argument("verify_ane_draft_tokens_cdf53 requires 0 < K <= 16");
    }
    if (vocab_size == 0u) {
        throw std::invalid_argument("verify_ane_draft_tokens_cdf53 requires vocab_size > 0");
    }
    if (draft_logits.size() != k * static_cast<size_t>(vocab_size)) {
        throw std::invalid_argument("draft_logits size must equal K * vocab_size");
    }
    if (target_logits.size() != (k + 1u) * static_cast<size_t>(vocab_size)) {
        throw std::invalid_argument("target_logits size must equal (K + 1) * vocab_size");
    }
    validate_sampling_params(draft_params);
    validate_sampling_params(target_params);

    // Deterministic greedy fast path: exact argmax parity without consuming PRNG words.
    if (target_params.temperature == 0.0f) {
        SplitMix64Rng rng(seed, step_offset);
        AneVerifyResult res{};
        res.final_rng_state = rng.state();
        for (size_t t = 0; t < k; ++t) {
            const uint32_t d_t = draft_tokens[t];
            if (d_t >= vocab_size) {
                throw std::out_of_range("Draft token ID exceeds vocabulary size");
            }
            const auto p_row = target_logits.subspan(t * vocab_size, vocab_size);
            const uint32_t greedy_tok = argmax_f32_tie_lowest(p_row);
            if (d_t == greedy_tok) {
                res.emitted_tokens[res.accepted_count] = d_t;
                ++res.accepted_count;
            } else {
                res.emitted_tokens[res.accepted_count] = greedy_tok;
                res.bonus_or_replacement_token = greedy_tok;
                res.emitted_count = res.accepted_count + 1u;
                res.all_accepted = false;
                return res;
            }
        }
        const uint32_t bonus_tok =
            argmax_f32_tie_lowest(target_logits.subspan(k * vocab_size, vocab_size));
        res.emitted_tokens[k] = bonus_tok;
        res.bonus_or_replacement_token = bonus_tok;
        res.emitted_count = static_cast<uint32_t>(k) + 1u;
        res.all_accepted = true;
        return res;
    }

    std::vector<std::vector<uint64_t>> q_rows(k, std::vector<uint64_t>(vocab_size, 0ULL));
    std::vector<std::vector<uint64_t>> p_rows(k + 1u, std::vector<uint64_t>(vocab_size, 0ULL));
    for (size_t t = 0; t < k; ++t) {
        quantise_logits_row_cdf53(
            draft_logits.subspan(t * vocab_size, vocab_size), draft_params, q_rows[t]);
    }
    for (size_t t = 0; t <= k; ++t) {
        quantise_logits_row_cdf53(
            target_logits.subspan(t * vocab_size, vocab_size), target_params, p_rows[t]);
    }

    return verify_quantised_grid53(draft_tokens, q_rows, p_rows, vocab_size, seed, step_offset);
}

AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    const IosurfaceMetalTensor& draft_logits_tensor,
    const IosurfaceMetalTensor& target_logits_tensor,
    const AneSamplingParams& params,
    uint64_t seed,
    uint64_t step_offset) {
    const size_t k = draft_tokens.size();
    if (k == 0u || k > kMaxAneDraftTokens) {
        throw std::invalid_argument("verify_ane_draft_tokens_cdf53 requires 0 < K <= 16");
    }
    const uint32_t vocab_size = target_logits_tensor.cols();
    if (vocab_size == 0u || draft_logits_tensor.cols() != vocab_size) {
        throw std::invalid_argument("Draft and target logit tensors must share vocabulary width");
    }
    if (draft_logits_tensor.rows() < k || target_logits_tensor.rows() < k + 1u) {
        throw std::invalid_argument("Insufficient rows in draft or target IOSurface logit tensor");
    }

    std::vector<float> host_draft(k * vocab_size);
    std::vector<float> host_target((k + 1u) * vocab_size);
    {
        auto d_guard = draft_logits_tensor.cpu_read_guard();
        for (uint32_t r = 0; r < static_cast<uint32_t>(k); ++r) {
            d_guard.read_row_as_f32(
                r, std::span<float>(host_draft.data() + static_cast<size_t>(r) * vocab_size,
                                    vocab_size));
        }
    }
    {
        auto t_guard = target_logits_tensor.cpu_read_guard();
        for (uint32_t r = 0; r <= static_cast<uint32_t>(k); ++r) {
            t_guard.read_row_as_f32(
                r, std::span<float>(host_target.data() + static_cast<size_t>(r) * vocab_size,
                                    vocab_size));
        }
    }
    return verify_ane_draft_tokens_cdf53(
        draft_tokens, host_draft, host_target, vocab_size, params, seed, step_offset);
}

AneVerifyResult verify_ane_draft_tokens_cdf53(
    std::span<const uint32_t> draft_tokens,
    std::span<const double> draft_probabilities,
    std::span<const double> target_probabilities,
    uint32_t vocab_size,
    uint64_t seed,
    uint64_t step_offset,
    bool greedy) {
    const size_t k = draft_tokens.size();
    if (k == 0u || k > kMaxAneDraftTokens) {
        throw std::invalid_argument("verify_ane_draft_tokens_cdf53 requires 0 < K <= 16");
    }
    if (vocab_size == 0u) {
        throw std::invalid_argument("verify_ane_draft_tokens_cdf53 requires vocab_size > 0");
    }
    if (draft_probabilities.size() != k * static_cast<size_t>(vocab_size)) {
        throw std::invalid_argument("draft_probabilities size must equal K * vocab_size");
    }
    if (target_probabilities.size() != (k + 1u) * static_cast<size_t>(vocab_size)) {
        throw std::invalid_argument("target_probabilities size must equal (K + 1) * vocab_size");
    }

    if (greedy) {
        SplitMix64Rng rng(seed, step_offset);
        AneVerifyResult res{};
        res.final_rng_state = rng.state();
        for (size_t t = 0; t < k; ++t) {
            const uint32_t d_t = draft_tokens[t];
            if (d_t >= vocab_size) {
                throw std::out_of_range("Draft token ID exceeds vocabulary size");
            }
            const uint32_t greedy_tok = argmax_f64_tie_lowest(
                target_probabilities.subspan(t * vocab_size, vocab_size));
            if (d_t == greedy_tok) {
                res.emitted_tokens[res.accepted_count] = d_t;
                ++res.accepted_count;
            } else {
                res.emitted_tokens[res.accepted_count] = greedy_tok;
                res.bonus_or_replacement_token = greedy_tok;
                res.emitted_count = res.accepted_count + 1u;
                res.all_accepted = false;
                return res;
            }
        }
        const uint32_t bonus_tok = argmax_f64_tie_lowest(
            target_probabilities.subspan(k * vocab_size, vocab_size));
        res.emitted_tokens[k] = bonus_tok;
        res.bonus_or_replacement_token = bonus_tok;
        res.emitted_count = static_cast<uint32_t>(k) + 1u;
        res.all_accepted = true;
        return res;
    }

    std::vector<std::vector<uint64_t>> q_rows(k, std::vector<uint64_t>(vocab_size, 0ULL));
    std::vector<std::vector<uint64_t>> p_rows(k + 1u, std::vector<uint64_t>(vocab_size, 0ULL));

    for (size_t t = 0; t < k; ++t) {
        const auto row = draft_probabilities.subspan(t * vocab_size, vocab_size);
        double sum = 0.0;
        for (double val : row) {
            if (!std::isfinite(val) || val < 0.0) {
                throw std::invalid_argument("Draft probabilities must be finite and non-negative");
            }
            sum += val;
        }
        quantise_weights_to_grid53(row, sum, q_rows[t], true);
    }

    for (size_t t = 0; t <= k; ++t) {
        const auto row = target_probabilities.subspan(t * vocab_size, vocab_size);
        double sum = 0.0;
        for (double val : row) {
            if (!std::isfinite(val) || val < 0.0) {
                throw std::invalid_argument("Target probabilities must be finite and non-negative");
            }
            sum += val;
        }
        quantise_weights_to_grid53(row, sum, p_rows[t], false);
    }

    return verify_quantised_grid53(draft_tokens, q_rows, p_rows, vocab_size, seed, step_offset);
}

} // namespace tokspur

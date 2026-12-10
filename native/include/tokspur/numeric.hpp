#pragma once

#include "tokspur/cpu_features.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tokspur {

struct DequantizeRowSlice {
    const std::byte* src = nullptr;
    float* dst = nullptr;
};

float binary16(uint16_t bits);
bool can_decode(uint32_t type);
void dequantize(uint32_t type, std::span<const std::byte> bytes, std::span<float> output);
void dequantize_with_backend(
    uint32_t type,
    std::span<const std::byte> bytes,
    std::span<float> output,
    CpuSimdBackend backend);

// Batch dequantiser for non-contiguous row gathers (such as PleAsyncGatherer).
// Enters SME2 streaming mode (and loads ZT0 when applicable) once per thread
// batch rather than once per row.
void dequantize_batch_contiguous_rows(
    uint32_t type,
    size_t row_bytes,
    size_t row_width,
    std::span<const DequantizeRowSlice> rows,
    CpuSimdBackend backend = CpuSimdBackend::auto_detect);

// Vectorised BF16 -> Q8_0 direct-to-lanes (`q8_lanes_v1`) quantiser using
// round-ties-to-even and in-register 16 x 32 -> 32 x 16 byte transpose
// (SME2 ZA0.B on M4/M5, 4-stage NEON vtrn on M1-M3).
void quantize_bf16_rows_to_q8_lanes_chunk(
    const uint16_t* src_bf16,
    uint32_t rows,
    uint32_t cols,
    std::span<std::byte> dst_packed,
    CpuSimdBackend backend = CpuSimdBackend::auto_detect);

// AMX-backed dense FP32 matrix multiply (Accelerate cblas_sgemm on Darwin):
// C[m, n] = alpha * A[m, k] * op(B) + beta * C[m, n], where op(B) is B[k, n]
// when `b_transposed == false` or B[n, k]^T when `b_transposed == true`.
void cpu_dense_gemm_f32(
    uint32_t m,
    uint32_t n,
    uint32_t k,
    std::span<const float> a,
    std::span<const float> b,
    std::span<float> c,
    bool b_transposed = false,
    float alpha = 1.0f,
    float beta = 0.0f);

// Deliberately scalar and double-accumulating: this is a numerical reference,
// not the production fast path or an inference-speed comparator.
std::vector<double> reference_gemv(uint32_t type, std::span<const std::byte> matrix,
                                  uint32_t columns, uint32_t rows, std::span<const float> input);
std::vector<double> reference_gemv_doubleinput(uint32_t type, std::span<const std::byte> matrix,
                                             uint32_t columns, uint32_t rows, std::span<const double> input);

} // namespace tokspur

// SPDX-License-Identifier: Apache-2.0
// Cooperative 4-simdgroup (128-thread) Metal 3.2 simdgroup_matrix GEMM tile helpers.
#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

namespace tokspur_m32 {

struct Acc16x16 {
    metal::simdgroup_float8x8 c[2][2];
};

struct Acc16x8 {
    metal::simdgroup_float8x8 c[2];
};

inline Acc16x16 zero_16x16() {
    Acc16x16 acc;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            acc.c[i][j] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    return acc;
}

inline Acc16x8 zero_16x8() {
    Acc16x8 acc;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        acc.c[i] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    return acc;
}

// Computes C[16, 64] += B[16, 32] * A[64, 32]^T across 4 simdgroups (sg in 0..3).
// Each simdgroup sg owns rows [0..16) and columns [sg * 16 .. sg * 16 + 16).
inline void mma_16x64x32_nt_f32(thread Acc16x16& acc,
                                const threadgroup float* b,
                                const threadgroup float* a,
                                ushort sg,
                                uint b_stride = 32,
                                uint a_stride = 32) {
    const uint col_base = uint(sg) * 16u;
    #pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        metal::simdgroup_float8x8 b0, b1, a0, a1;
        metal::simdgroup_load(b0, b + 0u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(b1, b + 8u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(a0, a + (col_base + 0u) * a_stride + k, a_stride, ulong2(0, 0), true);
        metal::simdgroup_load(a1, a + (col_base + 8u) * a_stride + k, a_stride, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc.c[0][0], b0, a0, acc.c[0][0]);
        metal::simdgroup_multiply_accumulate(acc.c[0][1], b0, a1, acc.c[0][1]);
        metal::simdgroup_multiply_accumulate(acc.c[1][0], b1, a0, acc.c[1][0]);
        metal::simdgroup_multiply_accumulate(acc.c[1][1], b1, a1, acc.c[1][1]);
    }
}

// Computes C[16, 64] += B[16, 32] * A[64, 32]^T with FP16 staged operands and FP32 accumulation.
inline void mma_16x64x32_nt_f16_f32(thread Acc16x16& acc,
                                    const threadgroup half* b,
                                    const threadgroup half* a,
                                    ushort sg,
                                    uint b_stride = 32,
                                    uint a_stride = 32) {
    const uint col_base = uint(sg) * 16u;
    #pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        metal::simdgroup_half8x8 b0, b1, a0, a1;
        metal::simdgroup_load(b0, b + 0u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(b1, b + 8u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(a0, a + (col_base + 0u) * a_stride + k, a_stride, ulong2(0, 0), true);
        metal::simdgroup_load(a1, a + (col_base + 8u) * a_stride + k, a_stride, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc.c[0][0], b0, a0, acc.c[0][0]);
        metal::simdgroup_multiply_accumulate(acc.c[0][1], b0, a1, acc.c[0][1]);
        metal::simdgroup_multiply_accumulate(acc.c[1][0], b1, a0, acc.c[1][0]);
        metal::simdgroup_multiply_accumulate(acc.c[1][1], b1, a1, acc.c[1][1]);
    }
}

inline void store_16x64_f32(const thread Acc16x16& acc,
                            threadgroup float* dst,
                            ushort sg,
                            uint dst_stride = 64) {
    const uint col_base = uint(sg) * 16u;
    metal::simdgroup_store(acc.c[0][0], dst + 0u * dst_stride + col_base + 0u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[0][1], dst + 0u * dst_stride + col_base + 8u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[1][0], dst + 8u * dst_stride + col_base + 0u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[1][1], dst + 8u * dst_stride + col_base + 8u, dst_stride, ulong2(0, 0), false);
}

// Computes C[16, 32] += B[16, 32] * A[32, 32]^T across 4 simdgroups (sg in 0..3),
// preserving exact 8x8 tile alignment and k-accumulation order with mma_16x64x32_nt_f32.
inline void mma_16x32x32_nt_f32(thread Acc16x8& acc,
                                const threadgroup float* b,
                                const threadgroup float* a,
                                ushort sg,
                                uint b_stride = 32,
                                uint a_stride = 32) {
    const uint col_base = uint(sg) * 8u;
    #pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        metal::simdgroup_float8x8 b0, b1, a0;
        metal::simdgroup_load(b0, b + 0u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(b1, b + 8u * b_stride + k, b_stride, ulong2(0, 0), false);
        metal::simdgroup_load(a0, a + col_base * a_stride + k, a_stride, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc.c[0], b0, a0, acc.c[0]);
        metal::simdgroup_multiply_accumulate(acc.c[1], b1, a0, acc.c[1]);
    }
}

inline void store_16x32_f32(const thread Acc16x8& acc,
                            threadgroup float* dst,
                            ushort sg,
                            uint dst_stride = 32) {
    const uint col_base = uint(sg) * 8u;
    metal::simdgroup_store(acc.c[0], dst + 0u * dst_stride + col_base, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[1], dst + 8u * dst_stride + col_base, dst_stride, ulong2(0, 0), false);
}

// Computes C[32, 32] += R[32, 32]^T * L[32, 32]^T across 4 simdgroups in a 2x2 grid,
// where R is [k, token] and L is [row, k], producing C[token, row].
inline void mma_32x32x32_tt_f32(thread Acc16x16& acc,
                                const threadgroup float* r,
                                const threadgroup float* l,
                                ushort sg,
                                uint r_stride = 32,
                                uint l_stride = 32) {
    const uint tok_base = (uint(sg) / 2u) * 16u;
    const uint row_base = (uint(sg) % 2u) * 16u;
    #pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        metal::simdgroup_float8x8 r0, r1, l0, l1;
        metal::simdgroup_load(r0, r + k * r_stride + tok_base + 0u, r_stride, ulong2(0, 0), true);
        metal::simdgroup_load(r1, r + k * r_stride + tok_base + 8u, r_stride, ulong2(0, 0), true);
        metal::simdgroup_load(l0, l + (row_base + 0u) * l_stride + k, l_stride, ulong2(0, 0), true);
        metal::simdgroup_load(l1, l + (row_base + 8u) * l_stride + k, l_stride, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc.c[0][0], r0, l0, acc.c[0][0]);
        metal::simdgroup_multiply_accumulate(acc.c[0][1], r0, l1, acc.c[0][1]);
        metal::simdgroup_multiply_accumulate(acc.c[1][0], r1, l0, acc.c[1][0]);
        metal::simdgroup_multiply_accumulate(acc.c[1][1], r1, l1, acc.c[1][1]);
    }
}

inline void store_32x32_f32(const thread Acc16x16& acc,
                            threadgroup float* dst,
                            ushort sg,
                            uint dst_stride = 32) {
    const uint tok_base = (uint(sg) / 2u) * 16u;
    const uint row_base = (uint(sg) % 2u) * 16u;
    metal::simdgroup_store(acc.c[0][0], dst + (tok_base + 0u) * dst_stride + row_base + 0u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[0][1], dst + (tok_base + 0u) * dst_stride + row_base + 8u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[1][0], dst + (tok_base + 8u) * dst_stride + row_base + 0u, dst_stride, ulong2(0, 0), false);
    metal::simdgroup_store(acc.c[1][1], dst + (tok_base + 8u) * dst_stride + row_base + 8u, dst_stride, ulong2(0, 0), false);
}

} // namespace tokspur_m32

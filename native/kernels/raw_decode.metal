// Copyright (c) 2023-2026 The ggml authors
// Adapted from llama.cpp 6050b467 mul_mv.metal under the MIT licence in native/third_party/llama-cpp/LICENSE.
// Tokspur owns the buffers, route IDs, dispatches and error flag. Raw GGUF only.
#include <metal_stdlib>
using namespace metal;

struct DecodeArgs {
    uint columns, rows, experts, selected;
    uint row_bytes, broadcast, reserved0, reserved1;
    ulong input_stride, output_stride, expert_stride, matrix_bytes;
};
static_assert(sizeof(DecodeArgs) == 64, "decode argument ABI");

inline bool decode_valid(constant DecodeArgs& a, uint block_columns, uint block_bytes) {
    return a.columns && a.columns <= 65536 && !(a.columns % block_columns) && a.rows && a.rows <= 1000000 &&
        a.experts && a.experts <= 4096 && a.selected && a.selected <= 64 && a.broadcast <= 1 &&
        !a.reserved0 && !a.reserved1 && a.row_bytes == (a.columns / block_columns) * block_bytes &&
        a.expert_stride == ulong(a.row_bytes) * a.rows && a.matrix_bytes == a.expert_stride * a.experts &&
        a.matrix_bytes <= (2ul << 30) && a.input_stride >= ulong(a.columns) * 4 && !(a.input_stride % 4) &&
        a.output_stride >= ulong(a.rows) * 4 && !(a.output_stride % 4);
}

inline void decode_write(float sum, device float* output, device atomic_uint* error, ushort lane) {
    if (!lane) {
        if (!isfinite(sum)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        *output = sum;
    }
}

template<ushort Lanes>
static inline float q4_k_sum(float value, ushort lane) {
    if (Lanes == 16u) {
        // Reduce each dot in the same SIMD order as the full-width projection.
        const float2 sums = simd_sum(lane < 16u ? float2(value, 0.0f) : float2(0.0f, value));
        return lane < 16u ? sums.x : sums.y;
    }
    return simd_sum(value);
}

// The reference dispatch uses NSG=2 and NR0=2 for Q4_K at this pin.
template<bool GateUp, ushort Lanes = 32, bool UseFma = false>
static inline void raw_q4_k_rows(device const uchar* weights, device const uchar* up_weights, device const float* input, device float* output,
    constant DecodeArgs& a, device const uint* indices, device atomic_uint* error, uint2 group,
    ushort subgroup, ushort lane) {
    if (!decode_valid(a, 256, 144)) {
        if (!lane) atomic_fetch_or_explicit(error, 8u, memory_order_relaxed);
        return;
    }
    if (group.y >= a.selected) return;
    constexpr ushort Outputs = 2;
    const ushort dot_lane = lane % Lanes;
    const uint first_row = ((group.x * 2 + subgroup) * (32u / Lanes) + lane / Lanes) * Outputs;
    if (first_row >= a.rows) return;
    device float* out = reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(output) + ulong(group.y) * a.output_stride);
    const uint expert = indices[group.y];
    if (expert >= a.experts) {
        if (!dot_lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            for (uint row = 0; row < Outputs && first_row + row < a.rows; ++row) out[first_row + row] = 0;
        }
        return;
    }
    const ulong expert_offset = ulong(expert) * a.expert_stride;
    device const float* y = reinterpret_cast<device const float*>(reinterpret_cast<device const uchar*>(input) + (a.broadcast ? 0 : ulong(group.y) * a.input_stride));
    const ushort ix = dot_lane / 8, iq = (dot_lane % 8) / 4, ir = dot_lane % 4;
    const uint nb = a.columns / 256;
    constexpr ushort Rows = Outputs * (GateUp ? 2u : 1u);
    float sumf[Rows] = {};
    for (uint ib = ix; ib < nb; ib += Lanes / 8u) {
        device const float* y4 = y + ib * 256 + 64 * iq + 8 * ir;
        float yl[16], yh[16];
        float4 sumy = 0;
        for (ushort i = 0; i < 8; ++i) {
            yl[i] = y4[i]; sumy[0] += yl[i]; yl[i + 8] = y4[i + 32]; sumy[1] += yl[i + 8];
            yh[i] = y4[i + 128]; sumy[2] += yh[i]; yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        #pragma unroll
        for (ushort row = 0; row < Rows; ++row) {
            // The upstream padded-row assumption is replaced by an in-bounds inactive-row load.
            const uint physical_row = min(first_row + (row % Outputs), a.rows - 1);
            device const uchar* matrix = GateUp && row >= Outputs ? up_weights : weights;
            device const uchar* block = matrix + expert_offset + ulong(physical_row) * a.row_bytes + ib * 144;
            device const ushort* sc = reinterpret_cast<device const ushort*>(block + 4) + iq;
            device const ushort* q1 = reinterpret_cast<device const ushort*>(block + 16) + 16 * iq + 4 * ir;
            device const ushort* q2 = q1 + 32;
            const float d = float(*reinterpret_cast<device const half*>(block));
            const float minimum = float(*reinterpret_cast<device const half*>(block + 2));
            ushort sc16[4] = {ushort(sc[0] & 0x3f3f), ushort(sc[2] & 0x3f3f),
                ushort((sc[4] & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2)),
                ushort(((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2))};
            thread const uchar* sc8 = reinterpret_cast<thread const uchar*>(sc16);
            float4 acc1 = 0, acc2 = 0;
            if (UseFma) {
                acc1.x = fma(yl[6], float(q1[3] & 0x000fu), fma(yl[4], float(q1[2] & 0x000fu), fma(yl[2], float(q1[1] & 0x000fu), yl[0] * float(q1[0] & 0x000fu))));
                acc1.y = fma(yl[7], float(q1[3] & 0x0f00u), fma(yl[5], float(q1[2] & 0x0f00u), fma(yl[3], float(q1[1] & 0x0f00u), yl[1] * float(q1[0] & 0x0f00u))));
                acc1.z = fma(yl[14], float(q1[3] & 0x00f0u), fma(yl[12], float(q1[2] & 0x00f0u), fma(yl[10], float(q1[1] & 0x00f0u), yl[8] * float(q1[0] & 0x00f0u))));
                acc1.w = fma(yl[15], float(q1[3] & 0xf000u), fma(yl[13], float(q1[2] & 0xf000u), fma(yl[11], float(q1[1] & 0xf000u), yl[9] * float(q1[0] & 0xf000u))));
                acc2.x = fma(yh[6], float(q2[3] & 0x000fu), fma(yh[4], float(q2[2] & 0x000fu), fma(yh[2], float(q2[1] & 0x000fu), yh[0] * float(q2[0] & 0x000fu))));
                acc2.y = fma(yh[7], float(q2[3] & 0x0f00u), fma(yh[5], float(q2[2] & 0x0f00u), fma(yh[3], float(q2[1] & 0x0f00u), yh[1] * float(q2[0] & 0x0f00u))));
                acc2.z = fma(yh[14], float(q2[3] & 0x00f0u), fma(yh[12], float(q2[2] & 0x00f0u), fma(yh[10], float(q2[1] & 0x00f0u), yh[8] * float(q2[0] & 0x00f0u))));
                acc2.w = fma(yh[15], float(q2[3] & 0xf000u), fma(yh[13], float(q2[2] & 0xf000u), fma(yh[11], float(q2[1] & 0xf000u), yh[9] * float(q2[0] & 0xf000u))));
                const float term1 = fma(fma(1.0f / 256.0f, acc1.y, acc1.x), float(sc8[0]),
                    fma(1.0f / 256.0f, acc1.w, acc1.z) * float(sc8[1]) * (1.0f / 16.0f));
                const float term2 = fma(fma(1.0f / 256.0f, acc2.y, acc2.x), float(sc8[4]),
                    fma(1.0f / 256.0f, acc2.w, acc2.z) * float(sc8[5]) * (1.0f / 16.0f));
                const float min_term = fma(sumy[3], float(sc8[7]),
                    fma(sumy[2], float(sc8[6]), fma(sumy[1], float(sc8[3]), sumy[0] * float(sc8[2]))));
                sumf[row] = fma(d, term1 + term2, sumf[row] - minimum * min_term);
            } else {
                for (ushort i = 0; i < 4; ++i) {
                    acc1[0] += yl[2*i] * (q1[i] & 0x000f); acc1[1] += yl[2*i+1] * (q1[i] & 0x0f00);
                    acc1[2] += yl[2*i+8] * (q1[i] & 0x00f0); acc1[3] += yl[2*i+9] * (q1[i] & 0xf000);
                    acc2[0] += yh[2*i] * (q2[i] & 0x000f); acc2[1] += yh[2*i+1] * (q2[i] & 0x0f00);
                    acc2[2] += yh[2*i+8] * (q2[i] & 0x00f0); acc2[3] += yh[2*i+9] * (q2[i] & 0xf000);
                }
                sumf[row] += d * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                    (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                    (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                    (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                    minimum * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);
            }
        }
    }
    for (ushort row = 0; row < Outputs && first_row + row < a.rows; ++row) {
        float value = q4_k_sum<Lanes>(sumf[row], lane);
        if (GateUp) {
            const float up = q4_k_sum<Lanes>(sumf[row + Outputs], lane);
            const float gate = value;
            const float e = exp(-abs(gate));
            value = up * (gate * (gate >= 0.0f ? 1.0f : e) / (1.0f + e));
        }
        decode_write(value, out + first_row + row, error, dot_lane);
    }
}

kernel void raw_decode_q4_k(device const uchar* weights [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant DecodeArgs& a [[buffer(3)]], device const uint* indices [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort subgroup [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    raw_q4_k_rows<false>(weights, weights, input, output, a, indices, error, group, subgroup, lane);
}

template<bool GateUp, ushort Lanes = 32>
static inline void verify_q4_k_batch(device const uchar* weights, device const uchar* up, device const float* input,
    device float* output, constant DecodeArgs& a, device const uint* indices, uint tokens, device atomic_uint* error,
    uint3 group, ushort subgroup, ushort lane) {
    if (group.z >= tokens) return;
    const ulong route = ulong(group.z) * a.selected;
    const ulong input_row = a.broadcast ? ulong(group.z) : route;
    input += input_row * (a.input_stride / sizeof(float));
    output += route * (a.output_stride / sizeof(float));
    raw_q4_k_rows<GateUp, Lanes, true>(weights, up, input, output, a, indices + route, error, group.xy, subgroup, lane);
}

kernel void verify_raw_q4_k_rows(device const uchar* weights [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant DecodeArgs& a [[buffer(3)]], device const uint* indices [[buffer(4)]],
    constant uint& tokens [[buffer(5)]], device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
    ushort subgroup [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // Each half of a SIMD group covers both 256-column blocks of a complete 512-column dot.
    if (a.columns == 512u)
        verify_q4_k_batch<false, 16>(weights, weights, input, output, a, indices, tokens, error, group, subgroup, lane);
    else
        verify_q4_k_batch<false>(weights, weights, input, output, a, indices, tokens, error, group, subgroup, lane);
}

kernel void verify_raw_q4_k_gate_up(device const uchar* gate [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant DecodeArgs& a [[buffer(3)]], device const uint* indices [[buffer(4)]],
    constant uint& tokens [[buffer(5)]], device const uchar* up [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], ushort subgroup [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    verify_q4_k_batch<true>(gate, up, input, output, a, indices, tokens, error, group, subgroup, lane);
}

inline float decode_q5_1_dot(device const uchar* b, float sumy, thread const float* yl, ushort il) {
    const float d = float(*reinterpret_cast<device const half*>(b));
    const float m = float(*reinterpret_cast<device const half*>(b + 2));
    device const ushort* qs = reinterpret_cast<device const ushort*>(b + 8) + il / 2;
    const uint qh = *reinterpret_cast<device const uint*>(b + 4);
    float4 acc = 0;
    for (ushort i = 0; i < 8; i += 2) {
        acc[0] += yl[i] * ((qs[i/2] & 0x000f) | ((qh >> (i+il) << 4) & 0x10));
        acc[1] += yl[i+1] * ((qs[i/2] & 0x0f00) | ((qh >> (i+1+il) << 12) & 0x1000));
        acc[2] += yl[i+8] * ((qs[i/2] & 0x00f0) | ((qh >> (i+il+16) << 8) & 0x100));
        acc[3] += yl[i+9] * ((qs[i/2] & 0xf000) | ((qh >> (i+1+il+16) << 16) & 0x10000));
    }
    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// The reference dispatch uses NSG=2 and NR0=4 for Q5_1 at this pin.
kernel void raw_decode_q5_1(device const uchar* weights [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant DecodeArgs& a [[buffer(3)]], device const uint* indices [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort subgroup [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (!decode_valid(a, 32, 24)) {
        if (!lane) atomic_fetch_or_explicit(error, 8u, memory_order_relaxed);
        return;
    }
    if (group.y >= a.selected) return;
    const uint first_row = (group.x * 2 + subgroup) * 4;
    if (first_row >= a.rows) return;
    device float* out = reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(output) + ulong(group.y) * a.output_stride);
    const uint expert = indices[group.y];
    if (expert >= a.experts) {
        if (!lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            for (uint row = 0; row < 4 && first_row + row < a.rows; ++row) out[first_row + row] = 0;
        }
        return;
    }
    device const uchar* matrix = weights + ulong(expert) * a.expert_stride;
    device const float* y = reinterpret_cast<device const float*>(reinterpret_cast<device const uchar*>(input) + (a.broadcast ? 0 : ulong(group.y) * a.input_stride));
    const ushort ix = lane / 2, il = (lane % 2) * 8;
    float sumf[4] = {0, 0, 0, 0};
    for (uint ib = ix; ib < a.columns / 32; ib += 16) {
        device const float* yb = y + ib * 32 + il;
        float yl[16], sumy[2] = {0, 0};
        for (ushort i = 0; i < 8; i += 2) {
            sumy[0] += yb[i] + yb[i+1]; yl[i] = yb[i]; yl[i+1] = yb[i+1]/256.f;
            sumy[1] += yb[i+16] + yb[i+17]; yl[i+8] = yb[i+16]/16.f; yl[i+9] = yb[i+17]/4096.f;
        }
        for (ushort row = 0; row < 4; ++row) {
            const uint physical_row = min(first_row + row, a.rows - 1);
            device const uchar* b = matrix + ulong(physical_row) * a.row_bytes + ib * 24;
            sumf[row] += decode_q5_1_dot(b, sumy[0] + sumy[1], yl, il);
        }
    }
    for (ushort row = 0; row < 4 && first_row + row < a.rows; ++row)
        decode_write(simd_sum(sumf[row]), out + first_row + row, error, lane);
}

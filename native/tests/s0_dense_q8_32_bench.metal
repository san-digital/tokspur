#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct S0QuantizeQ8Args {
    uint columns;
    uint rows;
    uint padded_rows;
    uint input_stride_floats;
};

struct S0DenseQ832Args {
    uint columns;
    uint rows;
    uint tokens;
    uint padded_tokens;
    uint output_stride_floats;
};

// Dynamic per-32 (or per-64) symmetric signed-byte quantisation: 8 threads cooperatively quantise 32 floats (1 float4/thread).
kernel void s0_quantize_f32_to_q8_32(
    device const float* input [[buffer(0)]],
    device int8_t* x_q8 [[buffer(1)]],
    device float* x_scale [[buffer(2)]],
    constant S0QuantizeQ8Args& p [[buffer(3)]],
    uint tid_grid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint blocks_per_row = p.columns / 32u;
    const uint group8 = tid_grid >> 3u;
    const uint total_blocks = p.padded_rows * blocks_per_row;
    if (group8 >= total_blocks) return;

    const uint row = group8 / blocks_per_row;
    const uint g = group8 % blocks_per_row;
    const ushort sub = lane & 7u;
    const ulong q_off = ulong(row) * p.columns + ulong(g) * 32ul + ulong(sub) * 4ul;

    if (row >= p.rows) {
        *reinterpret_cast<device char4*>(x_q8 + q_off) = char4(0);
        if (sub == 0u) x_scale[ulong(g) * p.padded_rows + row] = 0.0f;
        return;
    }

    const float4 v = *reinterpret_cast<device const float4*>(
        input + ulong(row) * p.input_stride_floats + ulong(g) * 32ul + ulong(sub) * 4ul);
    float amax = fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(4)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(1)));

    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int4 qi = clamp(int4(rint(v * inv)), int4(-127), int4(127));
    *reinterpret_cast<device char4*>(x_q8 + q_off) = char4(qi);
    if (sub == 0u) x_scale[ulong(g) * p.padded_rows + row] = scale;
}

// Per-64 diagnostic probe quantiser (16 threads per 64-float block) to separate TensorOp limit from per-32 scale overhead.
kernel void s0_quantize_f32_to_q8_64(
    device const float* input [[buffer(0)]],
    device int8_t* x_q8 [[buffer(1)]],
    device float* x_scale [[buffer(2)]],
    constant S0QuantizeQ8Args& p [[buffer(3)]],
    uint tid_grid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint blocks_per_row = p.columns / 64u;
    const uint group16 = tid_grid >> 4u;
    const uint total_blocks = p.padded_rows * blocks_per_row;
    if (group16 >= total_blocks) return;

    const uint row = group16 / blocks_per_row;
    const uint g = group16 % blocks_per_row;
    const ushort sub = lane & 15u;
    const ulong q_off = ulong(row) * p.columns + ulong(g) * 64ul + ulong(sub) * 4ul;

    if (row >= p.rows) {
        *reinterpret_cast<device char4*>(x_q8 + q_off) = char4(0);
        if (sub == 0u) x_scale[ulong(g) * p.padded_rows + row] = 0.0f;
        return;
    }

    const float4 v = *reinterpret_cast<device const float4*>(
        input + ulong(row) * p.input_stride_floats + ulong(g) * 64ul + ulong(sub) * 4ul);
    float amax = fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(8)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(4)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(1)));

    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int4 qi = clamp(int4(rint(v * inv)), int4(-127), int4(127));
    *reinterpret_cast<device char4*>(x_q8 + q_off) = char4(qi);
    if (sub == 0u) x_scale[ulong(g) * p.padded_rows + row] = scale;
}

// Repack Q8_0 GGUF rows (34 bytes per 32-element block: half d + char qs[32]) into the production Q8Tile64 layout.
kernel void s0_repack_q8_tile64(
    device const uchar* src [[buffer(0)]],
    device int8_t* plane0 [[buffer(1)]],
    device half* meta [[buffer(2)]],
    constant S0DenseQ832Args& a [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const uint G = a.columns / 32u;
    const uint NT = (a.rows + 63u) / 64u;
    const uint g = group.x;
    const uint t = group.y;
    const uint c = uint(tid);
    if (g >= G || t >= NT || c >= 64u) return;

    const uint row = t * 64u + c;
    device uchar* dst_q = reinterpret_cast<device uchar*>(plane0) + ((ulong(t) * ulong(G) + ulong(g)) * 64ul + ulong(c)) * 32ul;
    device half* dst_m = meta + (ulong(t) * ulong(G) + ulong(g)) * 64ul + ulong(c);
    if (row >= a.rows) {
        device uint4* dq = reinterpret_cast<device uint4*>(dst_q);
        dq[0] = uint4(0u);
        dq[1] = uint4(0u);
        *dst_m = half(0.0h);
        return;
    }
    const ulong row_bytes = ulong(G) * 34ul;
    device const uchar* blk = src + ulong(row) * row_bytes + ulong(g) * 34ul;
    *dst_m = *reinterpret_cast<device const half*>(blk);
    device const packed_ushort4* sq = reinterpret_cast<device const packed_ushort4*>(blk + 2ul);
    device ushort4* dq = reinterpret_cast<device ushort4*>(dst_q);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) dq[i] = ushort4(sq[i]);
}

// Repack Q8Tile64 plane0 into K=64 contiguous panels [NT, G/2, 64, 64] for the K=64 upper-bound probe.
kernel void s0_repack_q8_tile64_k64(
    device const uchar* src [[buffer(0)]],
    device int8_t* plane0_k64 [[buffer(1)]],
    device half* meta_k64 [[buffer(2)]],
    constant S0DenseQ832Args& a [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const uint G64 = a.columns / 64u;
    const uint NT = (a.rows + 63u) / 64u;
    const uint g64 = group.x;
    const uint t = group.y;
    const uint c = uint(tid);
    if (g64 >= G64 || t >= NT || c >= 64u) return;

    const uint row = t * 64u + c;
    device uchar* dst_q = reinterpret_cast<device uchar*>(plane0_k64) + ((ulong(t) * ulong(G64) + ulong(g64)) * 64ul + ulong(c)) * 64ul;
    device half* dst_m = meta_k64 + (ulong(t) * ulong(G64) + ulong(g64)) * 64ul + ulong(c);
    if (row >= a.rows) {
        device uint4* dq = reinterpret_cast<device uint4*>(dst_q);
        for (ushort i = 0; i < 4; ++i) dq[i] = uint4(0u);
        *dst_m = half(0.0h);
        return;
    }
    const ulong row_bytes = ulong(a.columns / 32u) * 34ul;
    device const uchar* blk0 = src + ulong(row) * row_bytes + ulong(2u * g64) * 34ul;
    device const uchar* blk1 = blk0 + 34ul;
    const half d0 = *reinterpret_cast<device const half*>(blk0);
    const half d1 = *reinterpret_cast<device const half*>(blk1);
    *dst_m = half(0.5f * (float(d0) + float(d1)));
    device const packed_ushort4* sq0 = reinterpret_cast<device const packed_ushort4*>(blk0 + 2ul);
    device const packed_ushort4* sq1 = reinterpret_cast<device const packed_ushort4*>(blk1 + 2ul);
    device ushort4* dq = reinterpret_cast<device ushort4*>(dst_q);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) dq[i] = ushort4(sq0[i]);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) dq[4 + i] = ushort4(sq1[i]);
}

// Variant A (Primary Q8_32 x Q8_0): Production 128x64 threadgroup geometry (4 SIMD groups x 32x64),
// automatic cooperative-tensor layout, int8_t x int8_t -> int32_t per K=32 block + FP32 scale accumulate.
kernel void s0_dense_q8_32_m32_auto(
    device int8_t* plane0 [[buffer(0)]],
    device const half* meta [[buffer(1)]],
    device int8_t* x_q8 [[buffer(2)]],
    device const float* x_scale [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant S0DenseQ832Args& a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 64, K = 32;
    const uint gx = (a.rows + N - 1u) / N;
    const uint gy = (a.tokens + 127u) / 128u;
    if (group.x >= gx || group.y >= gy) return;

    const uint linear = group.y * gx + group.x;
    const uint tile_n = linear / gy;
    const uint tile_m = linear % gy;
    const uint first_col = tile_n * N;
    const uint row = tile_m * 128u + uint(sg) * M;
    if (row >= a.padded_tokens || first_col >= a.rows) return;

    const uint G = a.columns / 32u;
    auto at = tensor(x_q8 + ulong(row) * a.columns, dextents<int, 2>{int(a.columns), M}, array<int, 2>{1, int(a.columns)});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    static_assert(!desc.relaxed_precision);
    matmul2d<desc, execution_simdgroups<1>> op;

    auto bt0 = tensor(plane0 + (ulong(tile_n) * ulong(G)) * (64ul * 32ul), dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto a0 = at.slice<K, M>(0, 0);
    auto b0 = bt0.slice<K, N>(0, 0);
    auto iacc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    auto facc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < facc.get_capacity(); ++i) facc[i] = 0.0f;

    for (uint g = 0; g < G; ++g) {
        auto lhs = at.slice<K, M>(int(g * K), 0);
        auto bt_g = tensor(plane0 + (ulong(tile_n) * ulong(G) + ulong(g)) * (64ul * 32ul),
                           dextents<int, 2>{K, N}, array<int, 2>{1, K});
        auto rhs = bt_g.slice<K, N>(0, 0);
        op.run(lhs, rhs, iacc);

        device const float* sx_base = x_scale + ulong(g) * a.padded_tokens + row;
        device const half* dw_base = meta + (ulong(tile_n) * ulong(G) + ulong(g)) * 64ul;
        #pragma unroll
        for (ushort i = 0; i < iacc.get_capacity(); ++i) {
            if (iacc.is_valid_element(i)) {
                const auto idx = iacc.get_multidimensional_index(i);
                const float s = sx_base[uint(idx[1])] * float(dw_base[uint(idx[0])]);
                facc[i] = fma(float(iacc[i]), s, facc[i]);
            }
        }
    }

    #pragma unroll
    for (ushort i = 0; i < iacc.get_capacity(); ++i) {
        if (!iacc.is_valid_element(i)) continue;
        const auto idx = iacc.get_multidimensional_index(i);
        const uint out_r = row + uint(idx[1]);
        const uint out_c = first_col + uint(idx[0]);
        if (out_r < a.tokens && out_c < a.rows) {
            output[ulong(out_r) * a.output_stride_floats + out_c] = facc[i];
        }
    }
}

// Variant B (Cooperative 4-SIMD-group M=128xN=64xK=32 tile): all 4 SIMD groups in the 128-thread
// threadgroup execute one cooperative matmul2d<..., execution_simdgroups<4>>, sharing the 64x32 weight slice.
kernel void s0_dense_q8_32_m128_sg4(
    device int8_t* plane0 [[buffer(0)]],
    device const half* meta [[buffer(1)]],
    device int8_t* x_q8 [[buffer(2)]],
    device const float* x_scale [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant S0DenseQ832Args& a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr ushort M = 128, N = 64, K = 32;
    const uint gx = (a.rows + N - 1u) / N;
    const uint gy = (a.tokens + 127u) / 128u;
    if (group.x >= gx || group.y >= gy) return;

    const uint linear = group.y * gx + group.x;
    const uint tile_n = linear / gy;
    const uint tile_m = linear % gy;
    const uint first_col = tile_n * N;
    const uint row = tile_m * 128u;
    if (row >= a.padded_tokens || first_col >= a.rows) return;

    const uint G = a.columns / 32u;
    auto at = tensor(x_q8 + ulong(row) * a.columns, dextents<int, 2>{int(a.columns), M}, array<int, 2>{1, int(a.columns)});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    static_assert(!desc.relaxed_precision);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto bt0 = tensor(plane0 + (ulong(tile_n) * ulong(G)) * (64ul * 32ul), dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto a0 = at.slice<K, M>(0, 0);
    auto b0 = bt0.slice<K, N>(0, 0);
    auto iacc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    auto facc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < facc.get_capacity(); ++i) facc[i] = 0.0f;

    for (uint g = 0; g < G; ++g) {
        auto lhs = at.slice<K, M>(int(g * K), 0);
        auto bt_g = tensor(plane0 + (ulong(tile_n) * ulong(G) + ulong(g)) * (64ul * 32ul),
                           dextents<int, 2>{K, N}, array<int, 2>{1, K});
        auto rhs = bt_g.slice<K, N>(0, 0);
        op.run(lhs, rhs, iacc);

        device const float* sx_base = x_scale + ulong(g) * a.padded_tokens + row;
        device const half* dw_base = meta + (ulong(tile_n) * ulong(G) + ulong(g)) * 64ul;
        #pragma unroll
        for (ushort i = 0; i < iacc.get_capacity(); ++i) {
            if (iacc.is_valid_element(i)) {
                const auto idx = iacc.get_multidimensional_index(i);
                const float s = sx_base[uint(idx[1])] * float(dw_base[uint(idx[0])]);
                facc[i] = fma(float(iacc[i]), s, facc[i]);
            }
        }
    }

    #pragma unroll
    for (ushort i = 0; i < iacc.get_capacity(); ++i) {
        if (!iacc.is_valid_element(i)) continue;
        const auto idx = iacc.get_multidimensional_index(i);
        const uint out_r = row + uint(idx[1]);
        const uint out_c = first_col + uint(idx[0]);
        if (out_r < a.tokens && out_c < a.rows) {
            output[ulong(out_r) * a.output_stride_floats + out_c] = facc[i];
        }
    }
}

// Variant C (Diagnostic K=64 upper-bound probe): halves inner-loop count & scale FMA frequency,
// isolating M5 NAX int8xint8->int32 peak TensorOp rate vs K=32 block-scale re-accumulation cost.
kernel void s0_dense_q8_64_m32_auto(
    device int8_t* plane0_k64 [[buffer(0)]],
    device const half* meta_k64 [[buffer(1)]],
    device int8_t* x_q8 [[buffer(2)]],
    device const float* x_scale_k64 [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant S0DenseQ832Args& a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 64, K = 64;
    const uint gx = (a.rows + N - 1u) / N;
    const uint gy = (a.tokens + 127u) / 128u;
    if (group.x >= gx || group.y >= gy) return;

    const uint linear = group.y * gx + group.x;
    const uint tile_n = linear / gy;
    const uint tile_m = linear % gy;
    const uint first_col = tile_n * N;
    const uint row = tile_m * 128u + uint(sg) * M;
    if (row >= a.padded_tokens || first_col >= a.rows) return;

    const uint G64 = a.columns / 64u;
    auto at = tensor(x_q8 + ulong(row) * a.columns, dextents<int, 2>{int(a.columns), M}, array<int, 2>{1, int(a.columns)});
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;

    auto bt0 = tensor(plane0_k64 + (ulong(tile_n) * ulong(G64)) * (64ul * 64ul), dextents<int, 2>{K, N}, array<int, 2>{1, K});
    auto a0 = at.slice<K, M>(0, 0);
    auto b0 = bt0.slice<K, N>(0, 0);
    auto iacc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    auto facc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < facc.get_capacity(); ++i) facc[i] = 0.0f;

    for (uint g = 0; g < G64; ++g) {
        auto lhs = at.slice<K, M>(int(g * K), 0);
        auto bt_g = tensor(plane0_k64 + (ulong(tile_n) * ulong(G64) + ulong(g)) * (64ul * 64ul),
                           dextents<int, 2>{K, N}, array<int, 2>{1, K});
        auto rhs = bt_g.slice<K, N>(0, 0);
        op.run(lhs, rhs, iacc);

        device const float* sx_base = x_scale_k64 + ulong(g) * a.padded_tokens + row;
        device const half* dw_base = meta_k64 + (ulong(tile_n) * ulong(G64) + ulong(g)) * 64ul;
        #pragma unroll
        for (ushort i = 0; i < iacc.get_capacity(); ++i) {
            if (iacc.is_valid_element(i)) {
                const auto idx = iacc.get_multidimensional_index(i);
                const float s = sx_base[uint(idx[1])] * float(dw_base[uint(idx[0])]);
                facc[i] = fma(float(iacc[i]), s, facc[i]);
            }
        }
    }

    #pragma unroll
    for (ushort i = 0; i < iacc.get_capacity(); ++i) {
        if (!iacc.is_valid_element(i)) continue;
        const auto idx = iacc.get_multidimensional_index(i);
        const uint out_r = row + uint(idx[1]);
        const uint out_c = first_col + uint(idx[0]);
        if (out_r < a.tokens && out_c < a.rows) {
            output[ulong(out_r) * a.output_stride_floats + out_c] = facc[i];
        }
    }
}

// Variant D (Hardware Speed-of-Light Probe: pure int8xint8->int32 multiply_accumulate across full K,
// contiguous [N, K] int8 weights, zero inner-loop block rescaling — exact int8 twin of nax_prefill_dense_expanded_m32).
kernel void s0_dense_int8_sol_m32(
    device int8_t* weights_nk [[buffer(0)]],
    device const half* col_scale [[buffer(1)]],
    device int8_t* x_q8 [[buffer(2)]],
    device const float* row_scale [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant S0DenseQ832Args& a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 64, K = 64;
    const uint gx = a.rows / N, gy = a.padded_tokens / 128u;
    if (group.x >= gx || group.y >= gy) return;
    const uint linear = group.y * gx + group.x;
    const uint first_col = (linear / gy) * N;
    const uint row = (linear % gy) * 128u + uint(sg) * M;
    auto at = tensor(x_q8 + ulong(row) * a.columns, dextents<int, 2>{int(a.columns), M}, array<int, 2>{1, int(a.columns)});
    auto bt = tensor(weights_nk + ulong(first_col) * a.columns, dextents<int, 2>{int(a.columns), N}, array<int, 2>{1, int(a.columns)});
    constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision);
    matmul2d<descriptor, execution_simdgroups<1>> op;
    auto a0 = at.slice<K, M>(0, 0);
    auto b0 = bt.slice<K, N>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    for (uint step = 0; step < a.columns / K; ++step) {
        auto lhs = at.slice<K, M>(int(step * K), 0);
        auto rhs = bt.slice<K, N>(int(step * K), 0);
        op.run(lhs, rhs, acc);
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint out_r = row + uint(idx[1]);
        const uint out_c = first_col + uint(idx[0]);
        if (out_r < a.tokens && out_c < a.rows) {
            const float s = row_scale[out_r] * float(col_scale[out_c]);
            output[ulong(out_r) * a.output_stride_floats + out_c] = float(acc[i]) * s;
        }
    }
}

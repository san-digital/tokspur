// Bounded Metal 3.2 DFlash2 speculative draft kernels (universal Apple7-Apple10, zero hardware bfloat).
// Dynamic convolution, ring KV attention and sharded top-16 candidate selector adapted from Splash 1.4.0 runtime/metal/kernels under the Apache License 2.0 (see NOTICE).
// Tokspur owns graph state, FP32 row views, finite error reporting, RNG laws and speculative verification.
#pragma clang fp reassociate(off)
#include <metal_stdlib>

using namespace metal;

constant uint dflash2_q8_encoding [[function_constant(0)]];
constant uint dflash2_q8_layout [[function_constant(1)]];
constant uint dflash2_q8_bf16_in_fc [[function_constant(2)]];
constant bool dflash2_q8_has_bf16_in_fc = is_function_constant_defined(dflash2_q8_bf16_in_fc);
constant bool dflash2_q8_bf16_in = dflash2_q8_has_bf16_in_fc ? (dflash2_q8_bf16_in_fc != 0u) : false;

namespace dflash2_detail {

struct DFlash2StreamMeanArgs {
    uint rows, width, slot_index, total_slots;
    ulong input_stride_bytes, output_stride_bytes;
};
static_assert(sizeof(DFlash2StreamMeanArgs) == 32, "DFlash2 stream mean ABI");

struct DFlash2ContextKvArgs {
    uint rows, start_pos, window, heads;
    float eps;
};
static_assert(sizeof(DFlash2ContextKvArgs) == 20, "DFlash2 context KV ABI");

struct DFlash2ConvArgs {
    uint hidden, finish, rows, group_size;
};
static_assert(sizeof(DFlash2ConvArgs) == 16, "DFlash2 conv ABI");

struct DFlash2QkvArgs {
    uint cache_len, rows;
    float eps; uint heads;
};
static_assert(sizeof(DFlash2QkvArgs) == 16, "DFlash2 QKV ABI");

struct DFlash2AttnArgs {
    uint cache_len, window, splits, reserved;
};
static_assert(sizeof(DFlash2AttnArgs) == 16, "DFlash2 attention ABI");

struct DFlash2SelectArgs {
    uint positions, vocabulary, anchor, reserved;
};
static_assert(sizeof(DFlash2SelectArgs) == 16, "DFlash2 selector ABI");

struct DFlash2DenseBf16Args {
    uint columns, rows, row_bytes, experts, selected, tokens, broadcast, swiglu;
    ulong matrix_bytes, input_stride_bytes, output_stride_bytes;
};
static_assert(sizeof(DFlash2DenseBf16Args) == 56, "DFlash2 dense BF16 ABI");

struct DFlash2ConvRmsArgs {
    uint hidden, rows, group_size;
    float eps;
};
static_assert(sizeof(DFlash2ConvRmsArgs) == 16, "DFlash2 conv+RMS ABI");

struct DFlash2PackTapsNchwArgs {
    uint rows, channels, bucket_n, reserved;
    ulong input_stride_bytes;
};
static_assert(sizeof(DFlash2PackTapsNchwArgs) == 24, "DFlash2 pack taps NCHW ABI");

static inline float sigmoid_f32(float v) {
    return v >= 0.0f ? 1.0f / (1.0f + exp(-v)) : exp(v) / (1.0f + exp(v));
}

static inline uint nonfinite_bit(float v) {
    return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u ? 1u : 0u;
}

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline ushort f32_to_bf16_bits(float v) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16u) | 0x0040u);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static inline ushort4 f32x4_to_bf16_bits(float4 v) {
    return ushort4(f32_to_bf16_bits(v.x), f32_to_bf16_bits(v.y),
                   f32_to_bf16_bits(v.z), f32_to_bf16_bits(v.w));
}

static inline uint nonfinite_bf16_bit(ushort bits) {
    return (bits & 0x7f80u) == 0x7f80u ? 1u : 0u;
}

static inline uint nonfinite_f16_bit(half v) {
    return (as_type<ushort>(v) & 0x7c00u) == 0x7c00u ? 1u : 0u;
}

static inline float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : max(a, b);
}

static inline bool top_beats(float value, uint id, float other_val, uint other_id) {
    return value > other_val || (value == other_val && id < other_id);
}

template <uint Count>
static inline void top_insert(thread float (&values)[Count], thread uint (&ids)[Count], float value, uint id) {
    #pragma unroll
    for (uint i = 0; i < Count; ++i) {
        if (top_beats(value, id, values[i], ids[i])) {
            const float prev_v = values[i];
            const uint prev_i = ids[i];
            values[i] = value;
            ids[i] = id;
            value = prev_v;
            id = prev_i;
        }
    }
}

template <uint Count>
static inline void top_pop(thread float (&values)[Count], thread uint (&ids)[Count]) {
    #pragma unroll
    for (uint i = 0; i + 1u < Count; ++i) {
        values[i] = values[i + 1u];
        ids[i] = ids[i + 1u];
    }
    values[Count - 1u] = -INFINITY;
    ids[Count - 1u] = 0xffffffffu;
}

static inline void simd_best_head(float value, uint token, thread float& best, thread uint& best_token) {
    best = simd_max(value);
    best_token = simd_min(value == best ? token : 0xffffffffu);
}

static inline void top16_merge_shards(device const uint* partial_ids, device const float* partial_values,
    uint row, uint lane, thread float& value, thread uint& token) {
    constexpr uint K = 16u, Shards = 8u, Entries = 4u;
    const uint origin = row * Shards * K + lane * Entries;
    float values[Entries];
    uint ids[Entries];
    #pragma unroll
    for (uint i = 0; i < Entries; ++i) {
        values[i] = partial_values[origin + i];
        ids[i] = partial_ids[origin + i];
    }
    value = -INFINITY;
    token = 0xffffffffu;
    for (uint rank = 0; rank < K; ++rank) {
        float best;
        uint best_id;
        simd_best_head(values[0], ids[0], best, best_id);
        if (lane == rank) {
            value = best;
            token = best_id;
        }
        if (values[0] == best && ids[0] == best_id) top_pop<Entries>(values, ids);
    }
}

} // namespace dflash2_detail

kernel void dflash2_stream_mean(device const float* streams [[buffer(0)]], device float* captured [[buffer(1)]],
    constant dflash2_detail::DFlash2StreamMeanArgs& a [[buffer(2)]], device atomic_uint* error [[buffer(7)]],
    uint idx [[thread_position_in_grid]]) {
    if (!a.rows || !a.width || (a.width % 4u) != 0u || a.slot_index >= a.total_slots ||
        (a.input_stride_bytes % 4ul) != 0ul || (a.output_stride_bytes % 4ul) != 0ul) {
        if (!idx) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint quads = a.width / 4u;
    const uint total = a.rows * quads;
    if (idx >= total) return;
    const uint row = idx / quads, col4 = (idx % quads) * 4u;
    const ulong in_stride = a.input_stride_bytes / sizeof(float);
    const ulong out_stride = a.output_stride_bytes / sizeof(float);
    device const float* src = streams + ulong(row) * in_stride;
    const float4 s0 = float4(*reinterpret_cast<device const packed_float4*>(src + 0u * a.width + col4));
    const float4 s1 = float4(*reinterpret_cast<device const packed_float4*>(src + 1u * a.width + col4));
    const float4 s2 = float4(*reinterpret_cast<device const packed_float4*>(src + 2u * a.width + col4));
    const float4 s3 = float4(*reinterpret_cast<device const packed_float4*>(src + 3u * a.width + col4));
    const float4 mean = 0.25f * ((s0 + s1) + (s2 + s3));
    *reinterpret_cast<device packed_float4*>(captured + ulong(row) * out_stride + ulong(a.slot_index) * a.width + col4) = mean;
}

kernel void dflash2_stream_mean_bf16(device const float* streams [[buffer(0)]], device ushort* captured [[buffer(1)]],
    constant dflash2_detail::DFlash2StreamMeanArgs& a [[buffer(2)]], device atomic_uint* error [[buffer(7)]],
    uint idx [[thread_position_in_grid]]) {
    if (!a.rows || !a.width || (a.width % 4u) != 0u || a.slot_index >= a.total_slots ||
        (a.input_stride_bytes % 4ul) != 0ul || (a.output_stride_bytes % 2ul) != 0ul) {
        if (!idx) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint quads = a.width / 4u;
    const uint total = a.rows * quads;
    if (idx >= total) return;
    const uint row = idx / quads, col4 = (idx % quads) * 4u;
    const ulong in_stride = a.input_stride_bytes / sizeof(float);
    const ulong out_stride = a.output_stride_bytes / sizeof(ushort);
    device const float* src = streams + ulong(row) * in_stride;
    const float4 s0 = float4(*reinterpret_cast<device const packed_float4*>(src + 0u * a.width + col4));
    const float4 s1 = float4(*reinterpret_cast<device const packed_float4*>(src + 1u * a.width + col4));
    const float4 s2 = float4(*reinterpret_cast<device const packed_float4*>(src + 2u * a.width + col4));
    const float4 s3 = float4(*reinterpret_cast<device const packed_float4*>(src + 3u * a.width + col4));
    const float4 mean = 0.25f * ((s0 + s1) + (s2 + s3));
    const ushort4 out_bf = dflash2_detail::f32x4_to_bf16_bits(mean);
    const uint bad = dflash2_detail::nonfinite_bit(mean.x) | dflash2_detail::nonfinite_bit(mean.y) |
                     dflash2_detail::nonfinite_bit(mean.z) | dflash2_detail::nonfinite_bit(mean.w) |
                     dflash2_detail::nonfinite_bf16_bit(out_bf.x) | dflash2_detail::nonfinite_bf16_bit(out_bf.y) |
                     dflash2_detail::nonfinite_bf16_bit(out_bf.z) | dflash2_detail::nonfinite_bf16_bit(out_bf.w);
    if (bad) {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    *reinterpret_cast<device ushort4*>(captured + ulong(row) * out_stride + ulong(a.slot_index) * a.width + col4) = out_bf;
}

kernel void dflash2_context_kv_write(device const float* context_kv [[buffer(0)]],
    device const float* qk_norm_freq [[buffer(1)]], device ushort* ring_k [[buffer(2)]],
    device ushort* ring_v [[buffer(3)]], constant dflash2_detail::DFlash2ContextKvArgs& a [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HeadDim = 128u;
    const uint KVHeads = a.heads, KWidth = KVHeads * HeadDim, RowWidth = 2u * KWidth;
    if (!a.rows || a.window != 2048u || !(a.eps > 0.0f)) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint row = group / KVHeads;
    if (row >= a.rows) return;
    const uint head = group % KVHeads;
    const uint position = a.start_pos + row;
    const uint slot = position % a.window;
    device const float* k_norm = qk_norm_freq + HeadDim;
    device const float* inv_freq = qk_norm_freq + 2u * HeadDim;
    device const float* src = context_kv + ulong(row) * RowWidth + head * HeadDim;

    uint bad = 0u;
    const float el = tid < HeadDim ? src[tid] : 0.0f;
    const float v_el = tid < HeadDim ? src[KWidth + tid] : 0.0f;

    threadgroup float reductions[4];
    threadgroup ushort normalized[HeadDim];
    const float sq = simd_sum(el * el);
    if (!lane && sg < 4u) reductions[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mean_sq = (reductions[0] + reductions[1] + reductions[2] + reductions[3]) * (1.0f / float(HeadDim));
    const float denom = mean_sq + a.eps;
    const float inv_rms = isfinite(denom) ? rsqrt(denom) : NAN;
    if (tid < HeadDim) {
        normalized[tid] = dflash2_detail::f32_to_bf16_bits(el * inv_rms * k_norm[tid]);
        const ushort vb = dflash2_detail::f32_to_bf16_bits(v_el);
        bad |= dflash2_detail::nonfinite_bf16_bit(vb);
        if (KVHeads == 2u) {
            ring_v[(ulong(head) * a.window + slot) * HeadDim + tid] = vb;
        } else {
            ring_v[(ulong(head) * HeadDim + tid) * a.window + slot] = vb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HeadDim / 2u) {
        const float first = dflash2_detail::bf16_to_f32(normalized[tid]);
        const float second = dflash2_detail::bf16_to_f32(normalized[tid + HeadDim / 2u]);
        const float angle = float(position) * inv_freq[tid];
        const float c = cos(angle), s = sin(angle);
        device ushort* key = ring_k + (ulong(head) * a.window + slot) * HeadDim;
        const ushort k0 = dflash2_detail::f32_to_bf16_bits(first * c - second * s);
        const ushort k1 = dflash2_detail::f32_to_bf16_bits(second * c + first * s);
        bad |= dflash2_detail::nonfinite_bf16_bit(k0) | dflash2_detail::nonfinite_bf16_bit(k1);
        key[tid] = k0;
        key[tid + HeadDim / 2u] = k1;
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

static inline float dflash2_tap_to_f32(float v) { return v; }
static inline float dflash2_tap_to_f32(ushort bits) { return dflash2_detail::bf16_to_f32(bits); }

template <typename InElem>
static inline void dflash2_pack_taps_nchw_f16_impl(device const InElem* taps, device half* nchw_out,
    constant dflash2_detail::DFlash2PackTapsNchwArgs& a, device atomic_uint* error,
    uint2 group, ushort2 tid, threadgroup float (&tile)[32][33]) {
    if (!a.rows || a.rows > a.bucket_n || !a.channels || (a.channels % 4u) != 0u ||
        (a.bucket_n % 32u) != 0u || (a.input_stride_bytes % sizeof(InElem)) != 0ul) {
        if (!group.x && !group.y && !tid.x && !tid.y) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        }
        return;
    }
    const ulong in_stride = a.input_stride_bytes / sizeof(InElem);
    const uint c_base = group.x * 32u;
    const uint n_base = group.y * 32u;
    const uint c_load = c_base + uint(tid.x);
    uint bad = 0u;
    #pragma unroll
    for (uint r = 0u; r < 32u; r += 8u) {
        const uint n_load = n_base + uint(tid.y) + r;
        float val = 0.0f;
        if (n_load < a.rows && c_load < a.channels) {
            val = dflash2_tap_to_f32(taps[ulong(n_load) * in_stride + c_load]);
            bad |= dflash2_detail::nonfinite_bit(val);
            val = clamp(val, -65504.0f, 65504.0f);
        }
        tile[tid.x][tid.y + r] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_store = n_base + uint(tid.x);
    #pragma unroll
    for (uint r = 0u; r < 32u; r += 8u) {
        const uint c_store = c_base + uint(tid.y) + r;
        if (c_store < a.channels && n_store < a.bucket_n) {
            nchw_out[ulong(c_store) * a.bucket_n + n_store] = half(tile[tid.y + r][tid.x]);
        }
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

kernel void dflash2_pack_taps_nchw_f16(device const float* taps [[buffer(0)]], device half* nchw_out [[buffer(1)]],
    constant dflash2_detail::DFlash2PackTapsNchwArgs& a [[buffer(2)]], device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], ushort2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    dflash2_pack_taps_nchw_f16_impl<float>(taps, nchw_out, a, error, group, tid, tile);
}

kernel void dflash2_pack_taps_nchw_f16_bf16in(device const ushort* taps [[buffer(0)]], device half* nchw_out [[buffer(1)]],
    constant dflash2_detail::DFlash2PackTapsNchwArgs& a [[buffer(2)]], device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], ushort2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    dflash2_pack_taps_nchw_f16_impl<ushort>(taps, nchw_out, a, error, group, tid, tile);
}

kernel void dflash2_context_kv_write_f16(device const half* context_kv [[buffer(0)]],
    device const float* qk_norm_freq [[buffer(1)]], device ushort* ring_k [[buffer(2)]],
    device ushort* ring_v [[buffer(3)]], constant dflash2_detail::DFlash2ContextKvArgs& a [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HeadDim = 128u;
    const uint KVHeads = a.heads, KWidth = KVHeads * HeadDim, RowWidth = 2u * KWidth;
    if (!a.rows || a.window != 2048u || !(a.eps > 0.0f)) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint row = group / KVHeads;
    if (row >= a.rows) return;
    const uint head = group % KVHeads;
    const uint position = a.start_pos + row;
    const uint slot = position % a.window;
    device const float* k_norm = qk_norm_freq + HeadDim;
    device const float* inv_freq = qk_norm_freq + 2u * HeadDim;
    device const half* src = context_kv + ulong(row) * RowWidth + head * HeadDim;

    uint bad = 0u;
    const half el_h = tid < HeadDim ? src[tid] : half(0.0h);
    const half v_h = tid < HeadDim ? src[KWidth + tid] : half(0.0h);
    bad |= dflash2_detail::nonfinite_f16_bit(el_h) | dflash2_detail::nonfinite_f16_bit(v_h);
    const float el = float(el_h);
    const float v_el = float(v_h);

    threadgroup float reductions[4];
    threadgroup ushort normalized[HeadDim];
    const float sq = simd_sum(el * el);
    if (!lane && sg < 4u) reductions[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mean_sq = (reductions[0] + reductions[1] + reductions[2] + reductions[3]) * (1.0f / float(HeadDim));
    const float denom = mean_sq + a.eps;
    const float inv_rms = isfinite(denom) ? rsqrt(denom) : NAN;
    if (tid < HeadDim) {
        normalized[tid] = dflash2_detail::f32_to_bf16_bits(el * inv_rms * k_norm[tid]);
        const ushort vb = dflash2_detail::f32_to_bf16_bits(v_el);
        bad |= dflash2_detail::nonfinite_bf16_bit(vb);
        if (KVHeads == 2u) {
            ring_v[(ulong(head) * a.window + slot) * HeadDim + tid] = vb;
        } else {
            ring_v[(ulong(head) * HeadDim + tid) * a.window + slot] = vb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HeadDim / 2u) {
        const float first = dflash2_detail::bf16_to_f32(normalized[tid]);
        const float second = dflash2_detail::bf16_to_f32(normalized[tid + HeadDim / 2u]);
        const float angle = float(position) * inv_freq[tid];
        const float c = cos(angle), s = sin(angle);
        device ushort* key = ring_k + (ulong(head) * a.window + slot) * HeadDim;
        const ushort k0 = dflash2_detail::f32_to_bf16_bits(first * c - second * s);
        const ushort k1 = dflash2_detail::f32_to_bf16_bits(second * c + first * s);
        bad |= dflash2_detail::nonfinite_bf16_bit(k0) | dflash2_detail::nonfinite_bf16_bit(k1);
        key[tid] = k0;
        key[tid + HeadDim / 2u] = k1;
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

kernel void dflash2_context_kv_write_f16_ring(device const half* context_kv [[buffer(0)]],
    device const float* qk_norm_freq [[buffer(1)]], device half* ring_k [[buffer(2)]],
    device half* ring_v [[buffer(3)]], constant dflash2_detail::DFlash2ContextKvArgs& a [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HeadDim = 128u;
    const uint KVHeads = a.heads, KWidth = KVHeads * HeadDim, RowWidth = 2u * KWidth;
    if (!a.rows || a.window != 2048u || !(a.eps > 0.0f)) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint row = group / KVHeads;
    if (row >= a.rows) return;
    const uint head = group % KVHeads;
    const uint position = a.start_pos + row;
    const uint slot = position % a.window;
    device const float* k_norm = qk_norm_freq + HeadDim;
    device const float* inv_freq = qk_norm_freq + 2u * HeadDim;
    device const half* src = context_kv + ulong(row) * RowWidth + head * HeadDim;

    uint bad = 0u;
    const half el_h = tid < HeadDim ? src[tid] : half(0.0h);
    const half v_h = tid < HeadDim ? src[KWidth + tid] : half(0.0h);
    bad |= dflash2_detail::nonfinite_f16_bit(el_h) | dflash2_detail::nonfinite_f16_bit(v_h);
    const float el = float(el_h);

    threadgroup float reductions[4];
    threadgroup float normalized[HeadDim];
    const float sq = simd_sum(el * el);
    if (!lane && sg < 4u) reductions[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mean_sq = (reductions[0] + reductions[1] + reductions[2] + reductions[3]) * (1.0f / float(HeadDim));
    const float denom = mean_sq + a.eps;
    const float inv_rms = isfinite(denom) ? rsqrt(denom) : NAN;
    if (tid < HeadDim) {
        const float norm_val = el * inv_rms * k_norm[tid];
        bad |= dflash2_detail::nonfinite_bit(norm_val);
        normalized[tid] = norm_val;
        ring_v[(ulong(head) * a.window + slot) * HeadDim + tid] = v_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HeadDim / 2u) {
        const float first = normalized[tid];
        const float second = normalized[tid + HeadDim / 2u];
        const float angle = float(position) * inv_freq[tid];
        const float c = cos(angle), s = sin(angle);
        device half* key = ring_k + (ulong(head) * a.window + slot) * HeadDim;
        const float k0_f = first * c - second * s;
        const float k1_f = second * c + first * s;
        bad |= dflash2_detail::nonfinite_bit(k0_f) | dflash2_detail::nonfinite_bit(k1_f);
        key[tid] = half(clamp(k0_f, -65504.0f, 65504.0f));
        key[tid + HeadDim / 2u] = half(clamp(k1_f, -65504.0f, 65504.0f));
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

kernel void dflash2_conv_f32(device const float* input [[buffer(0)]], device const float* dynamic [[buffer(1)]],
    device const float* base [[buffer(2)]], device const float* residual [[buffer(3)]],
    device float* output [[buffer(4)]], constant dflash2_detail::DFlash2ConvArgs& a [[buffer(5)]],
    device atomic_uint* error [[buffer(7)]], uint idx [[thread_position_in_grid]]) {
    if (!a.hidden || !a.rows || a.group_size != 16u || (a.hidden % a.group_size) != 0u) {
        if (!idx) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint quads_per_row = a.hidden >> 2u;
    const uint total_quads = a.rows * quads_per_row;
    if (idx >= total_quads) return;
    const uint row = idx / quads_per_row;
    const uint q_in_row = idx % quads_per_row;
    const uint ch = q_in_row << 2u;
    const uint conv_groups = a.hidden >> 4u;
    const uint dyn_width = 4u * conv_groups;
    const uint cg = q_in_row >> 2u;
    const uint kind = a.finish ? 1u : 0u;

    const float4 x0 = float4(reinterpret_cast<device const packed_float4*>(input)[idx]);
    const float4 b0 = float4(*reinterpret_cast<device const packed_float4*>(base + (kind * 2u) * a.hidden + ch));
    const float d0 = dynamic[row * dyn_width + (kind * 2u) * conv_groups + cg];
    float4 val = x0 * (b0 + d0);
    if (row > 0u) {
        const float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(input + ulong(row - 1u) * a.hidden + ch));
        const float4 b1 = float4(*reinterpret_cast<device const packed_float4*>(base + (kind * 2u + 1u) * a.hidden + ch));
        const float d1 = dynamic[row * dyn_width + (kind * 2u + 1u) * conv_groups + cg];
        val += x1 * (b1 + d1);
    }
    if (a.finish) {
        const float4 res = float4(reinterpret_cast<device const packed_float4*>(residual)[idx]);
        val += res;
    }
    reinterpret_cast<device packed_float4*>(output)[idx] = val;
}

template <uint MaxRows>
static inline void dflash2_qkv_prepare_impl(device const float* proposal_qkv,
    device const float* qk_norm_freq, device ushort* queries,
    device ushort* query_keys, device ushort* query_values,
    constant dflash2_detail::DFlash2QkvArgs& a, device atomic_uint* error,
    uint group, ushort tid, ushort lane, ushort sg,
    threadgroup float (&reductions)[4], threadgroup ushort (&head_buf)[128]) {
    constexpr uint HeadDim = 128u;
    const uint KVHeads = a.heads, QHeads = KVHeads == 2u ? 16u : 32u;
    const uint QWidth = QHeads * HeadDim, KWidth = KVHeads * HeadDim, PackedWidth = QWidth + 2u * KWidth;
    const uint Rows = a.heads == 2u ? a.rows : MaxRows;
    const uint QueryTasks = Rows * QHeads, TotalTasks = QueryTasks + Rows * KVHeads;
    if (!Rows || Rows > MaxRows || a.rows != Rows || !(a.eps > 0.0f)) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint elem = group * 128u + uint(tid);
    if (elem < Rows * KWidth) {
        const uint row = elem / KWidth;
        const uint rem = elem % KWidth;
        const uint head = rem / HeadDim;
        const uint dim = rem % HeadDim;
        const float v = proposal_qkv[ulong(row) * PackedWidth + QWidth + KWidth + rem];
        if (KVHeads == 2u) {
            query_values[(head * Rows + row) * HeadDim + dim] = dflash2_detail::f32_to_bf16_bits(v);
        } else {
            query_values[(head * HeadDim + dim) * Rows + row] = dflash2_detail::f32_to_bf16_bits(v);
        }
    }

    if (group < TotalTasks) {
        const bool is_q = group < QueryTasks;
        const uint local_task = is_q ? group : (group - QueryTasks);
        const uint heads = is_q ? QHeads : KVHeads;
        const uint row = local_task / heads;
        const uint head = local_task % heads;
        device const float* src = is_q ? (proposal_qkv + ulong(row) * PackedWidth + head * HeadDim)
                                       : (proposal_qkv + ulong(row) * PackedWidth + QWidth + head * HeadDim);
        device const float* norm_w = is_q ? qk_norm_freq : (qk_norm_freq + HeadDim);
        device const float* inv_freq = qk_norm_freq + 2u * HeadDim;
        device ushort* dst = (is_q ? queries : query_keys) + (head * Rows + row) * HeadDim;

        const float val = tid < HeadDim ? src[tid] : 0.0f;
        const float sq = simd_sum(val * val);
        if (!lane && sg < 4u) reductions[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float denom = (reductions[0] + reductions[1] + reductions[2] + reductions[3]) * (1.0f / float(HeadDim)) + a.eps;
        const float inv_rms = isfinite(denom) ? rsqrt(denom) : NAN;
        if (tid < HeadDim) head_buf[tid] = dflash2_detail::f32_to_bf16_bits(val * inv_rms * norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < HeadDim / 2u) {
            const float first = dflash2_detail::bf16_to_f32(head_buf[tid]);
            const float second = dflash2_detail::bf16_to_f32(head_buf[tid + HeadDim / 2u]);
            const float angle = float(a.cache_len + row) * inv_freq[tid];
            const float c = cos(angle), s = sin(angle);
            dst[tid] = dflash2_detail::f32_to_bf16_bits(first * c - second * s);
            dst[tid + HeadDim / 2u] = dflash2_detail::f32_to_bf16_bits(second * c + first * s);
        }
    }
}

kernel void dflash2_qkv_prepare(device const float* proposal_qkv [[buffer(0)]],
    device const float* qk_norm_freq [[buffer(1)]], device ushort* queries [[buffer(2)]],
    device ushort* query_keys [[buffer(3)]], device ushort* query_values [[buffer(4)]],
    constant dflash2_detail::DFlash2QkvArgs& a [[buffer(5)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float reductions[4];
    threadgroup ushort head_buf[128];
    dflash2_qkv_prepare_impl<8u>(proposal_qkv, qk_norm_freq, queries, query_keys, query_values, a, error, group, tid, lane, sg, reductions, head_buf);
}

kernel void dflash2_qkv_prepare_16(device const float* proposal_qkv [[buffer(0)]],
    device const float* qk_norm_freq [[buffer(1)]], device ushort* queries [[buffer(2)]],
    device ushort* query_keys [[buffer(3)]], device ushort* query_values [[buffer(4)]],
    constant dflash2_detail::DFlash2QkvArgs& a [[buffer(5)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float reductions[4];
    threadgroup ushort head_buf[128];
    dflash2_qkv_prepare_impl<16u>(proposal_qkv, qk_norm_freq, queries, query_keys, query_values, a, error, group, tid, lane, sg, reductions, head_buf);
}

kernel void dflash2_attention_reduce(device const float* partials_all [[buffer(0)]],
    device float* output [[buffer(1)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(2)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint M = 32u, D = 128u, Splits = 16u, Rows = 8u, QHeads = 32u, Chunk = 16u;
    constexpr ulong Stride = ulong(M) * D + 2ul * M;
    if (a.splits != Splits) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint kv_head = group;
    device const float* partials = partials_all + ulong(kv_head) * Splits * Stride;
    const uint m_row = uint(tid) / 8u;
    const uint dim = (uint(tid) % 8u) * Chunk;

    float maximum = -INFINITY;
    for (uint s = 0u; s < Splits; ++s) maximum = dflash2_detail::max_nan(maximum, partials[ulong(s) * Stride + M * D + m_row]);

    float total = 0.0f;
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (maximum != -INFINITY) {
        for (uint s = 0u; s < Splits; ++s) {
            device const float* p = partials + ulong(s) * Stride;
            const float split_max = p[M * D + m_row];
            if (split_max == -INFINITY) continue;
            const float scale = exp(split_max - maximum);
            total += scale * p[M * D + M + m_row];
            device const packed_float4* pv4 = reinterpret_cast<device const packed_float4*>(p + m_row * D + dim);
            acc0 += scale * float4(pv4[0]);
            acc1 += scale * float4(pv4[1]);
            acc2 += scale * float4(pv4[2]);
            acc3 += scale * float4(pv4[3]);
        }
    }

    const uint local_q = m_row / Rows;
    const uint prop_row = m_row % Rows;
    const uint global_q = kv_head * 4u + local_q;
    device packed_float4* dst4 = reinterpret_cast<device packed_float4*>(output + (ulong(prop_row) * QHeads + global_q) * D + dim);
    const uint inv_ok = isfinite(total) ? 1u : 0u;
    const float inv_total = inv_ok ? (total > 0.0f ? (1.0f / total) : 0.0f) : NAN;
    dst4[0] = acc0 * inv_total;
    dst4[1] = acc1 * inv_total;
    dst4[2] = acc2 * inv_total;
    dst4[3] = acc3 * inv_total;
}

kernel void dflash2_attention_reduce_16(device const float* partials_all [[buffer(0)]],
    device float* output [[buffer(1)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(2)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint M = 32u, D = 128u, Splits = 16u, Rows = 16u, QHeads = 32u, Chunk = 16u;
    constexpr ulong Stride = ulong(M) * D + 2ul * M;
    if (a.splits != Splits) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint q_pair = group;
    device const float* partials = partials_all + ulong(q_pair) * Splits * Stride;
    const uint m_row = uint(tid) / 8u;
    const uint dim = (uint(tid) % 8u) * Chunk;

    float maximum = -INFINITY;
    for (uint s = 0u; s < Splits; ++s) maximum = dflash2_detail::max_nan(maximum, partials[ulong(s) * Stride + M * D + m_row]);

    float total = 0.0f;
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (maximum != -INFINITY) {
        for (uint s = 0u; s < Splits; ++s) {
            device const float* p = partials + ulong(s) * Stride;
            const float split_max = p[M * D + m_row];
            if (split_max == -INFINITY) continue;
            const float scale = exp(split_max - maximum);
            total += scale * p[M * D + M + m_row];
            device const packed_float4* pv4 = reinterpret_cast<device const packed_float4*>(p + m_row * D + dim);
            acc0 += scale * float4(pv4[0]);
            acc1 += scale * float4(pv4[1]);
            acc2 += scale * float4(pv4[2]);
            acc3 += scale * float4(pv4[3]);
        }
    }

    const uint local_q = m_row / Rows;
    const uint prop_row = m_row % Rows;
    const uint global_q = q_pair * 2u + local_q;
    device packed_float4* dst4 = reinterpret_cast<device packed_float4*>(output + (ulong(prop_row) * QHeads + global_q) * D + dim);
    const float inv_total = isfinite(total) ? (total > 0.0f ? (1.0f / total) : 0.0f) : NAN;
    dst4[0] = acc0 * inv_total;
    dst4[1] = acc1 * inv_total;
    dst4[2] = acc2 * inv_total;
    dst4[3] = acc3 * inv_total;
}

kernel void dflash2_top16_sharded(device const float* logits [[buffer(0)]],
    device uint* partial_ids [[buffer(1)]], device float* partial_values [[buffer(2)]],
    constant dflash2_detail::DFlash2SelectArgs& a [[buffer(3)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Shards = 8u, K = 16u, VectorTokens = 4u;
    if (!a.positions || a.positions > 15u || !a.vocabulary) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint position = group / Shards;
    const uint shard = group % Shards;
    if (position >= a.positions) return;

    const ulong row_start = ulong(position) * a.vocabulary;
    const uint shard_tokens = (a.vocabulary + Shards - 1u) / Shards;
    const uint begin = min(shard * shard_tokens, a.vocabulary);
    const uint end = min(begin + shard_tokens, a.vocabulary);
    uint head = uint((VectorTokens - (row_start + begin) % VectorTokens) % VectorTokens);
    head = min(head, end - begin);
    const uint vectors = (end - begin - head) / VectorTokens;
    const uint vector_begin = begin + head;
    const uint tail_begin = vector_begin + vectors * VectorTokens;
    device const float* row = logits + row_start;
    device const packed_float4* vector_row = reinterpret_cast<device const packed_float4*>(row + vector_begin);

    float values[K];
    uint ids[K];
    #pragma unroll
    for (uint i = 0u; i < K; ++i) {
        values[i] = -INFINITY;
        ids[i] = 0xffffffffu;
    }
    uint bad = 0u;
    if (tid < head) {
        const uint tok = begin + tid;
        const float val = row[tok];
        bad |= dflash2_detail::nonfinite_bit(val);
        if (dflash2_detail::top_beats(val, tok, values[K - 1u], ids[K - 1u]))
            dflash2_detail::top_insert<K>(values, ids, val, tok);
    }
    if (tid < (end - tail_begin)) {
        const uint tok = tail_begin + tid;
        const float val = row[tok];
        bad |= dflash2_detail::nonfinite_bit(val);
        if (dflash2_detail::top_beats(val, tok, values[K - 1u], ids[K - 1u]))
            dflash2_detail::top_insert<K>(values, ids, val, tok);
    }

    for (uint idx = uint(tid); idx < vectors; idx += 256u) {
        const float4 loaded = float4(vector_row[idx]);
        bad |= dflash2_detail::nonfinite_bit(loaded.x) | dflash2_detail::nonfinite_bit(loaded.y) |
               dflash2_detail::nonfinite_bit(loaded.z) | dflash2_detail::nonfinite_bit(loaded.w);
        const uint tok = vector_begin + idx * VectorTokens;
        #pragma unroll
        for (uint j = 0u; j < VectorTokens; ++j) {
            const float val = loaded[j];
            if (dflash2_detail::top_beats(val, tok + j, values[K - 1u], ids[K - 1u]))
                dflash2_detail::top_insert<K>(values, ids, val, tok + j);
        }
    }

    threadgroup float sg_vals[8][K];
    threadgroup uint sg_ids[8][K];
    for (uint r = 0u; r < K; ++r) {
        const float head_val = values[0];
        const uint head_id = ids[0];
        float simd_val;
        uint simd_id;
        dflash2_detail::simd_best_head(head_val, head_id, simd_val, simd_id);
        const ushort win_lane = simd_min((head_id != 0xffffffffu && head_id == simd_id) ? lane : ushort(32));
        if (win_lane < 32u) simd_val = simd_shuffle(head_val, win_lane);
        if (!lane) {
            sg_vals[sg][r] = simd_val;
            sg_ids[sg][r] = simd_id;
        }
        if (simd_id == 0xffffffffu) {
            if (!lane) {
                for (uint rem = r + 1u; rem < K; ++rem) {
                    sg_vals[sg][rem] = -INFINITY;
                    sg_ids[sg][rem] = 0xffffffffu;
                }
            }
            break;
        }
        if (head_id == simd_id) dflash2_detail::top_pop<K>(values, ids);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint cur = 0u;
        float out_v = -INFINITY;
        uint out_i = 0xffffffffu;
        for (uint rank = 0u; rank < K; ++rank) {
            const bool active = (lane < 8u) && (cur < K);
            const float v = active ? sg_vals[lane][cur] : -INFINITY;
            const uint id = active ? sg_ids[lane][cur] : 0xffffffffu;
            float best;
            uint best_id;
            dflash2_detail::simd_best_head(v, id, best, best_id);
            const ushort win_lane = simd_min((id != 0xffffffffu && id == best_id) ? lane : ushort(32));
            if (win_lane < 8u) best = simd_shuffle(v, win_lane);
            if (uint(lane) == rank) {
                out_i = best_id;
                out_v = best;
            }
            if (active && best_id != 0xffffffffu && id == best_id) ++cur;
        }
        if (uint(lane) < K) {
            partial_ids[group * K + uint(lane)] = out_i;
            partial_values[group * K + uint(lane)] = out_v;
        }
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

// Gathered draft vocabulary only: rewrites each shard's top-16 slice row indices as token IDs before the selector reads them. reserved carries the full vocabulary. The table is strictly ascending, so equal logits keep their order; empty entries stay 0xffffffff.
kernel void dflash2_remap_top16(device uint* partial_ids [[buffer(0)]], device const uint* row_token_ids [[buffer(1)]],
    constant dflash2_detail::DFlash2SelectArgs& a [[buffer(2)]], device atomic_uint* error [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    if (!a.positions || a.positions > 15u || !a.vocabulary || a.reserved < a.vocabulary) {
        if (!index) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (index >= a.positions * 8u * 16u) return;
    const uint row = partial_ids[index];
    if (row == 0xffffffffu) return;
    const uint token = row < a.vocabulary ? row_token_ids[row] : 0xffffffffu;
    if (token >= a.reserved) {
        atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    partial_ids[index] = token;
}

// Writes packed selector_out layout: uint candidates[max_pos*16], float unary[max_pos*16], float edges[max_pos*16*16].
kernel void dflash2_select_edges(device const uint* partial_ids [[buffer(0)]],
    device const float* partial_values [[buffer(1)]], device uchar* selector_out [[buffer(2)]],
    device const float* selector_hidden [[buffer(3)]], device const ushort* predecessor_codebook [[buffer(4)]],
    device const ushort* successor_codebook [[buffer(5)]], constant dflash2_detail::DFlash2SelectArgs& a [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Candidates = 16u, Rank = 256u, TaskCandidates = 8u, Dims = Rank / 32u;
    const uint max_pos = (a.positions <= 7u) ? 7u : 15u;
    const uint cb_vocab = a.reserved ? a.reserved : a.vocabulary;
    if (!a.positions || a.positions > 15u || !a.vocabulary || cb_vocab < a.vocabulary || a.anchor >= cb_vocab) {
        if (!row && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (row >= a.positions) return;

    device uint* candidates = reinterpret_cast<device uint*>(selector_out);
    device float* unary = reinterpret_cast<device float*>(selector_out + max_pos * Candidates * sizeof(uint));
    device float* tables = reinterpret_cast<device float*>(selector_out + max_pos * Candidates * (sizeof(uint) + sizeof(float)));

    threadgroup uint successors[Candidates];
    threadgroup uint predecessors[Candidates];
    if (sg == 0u) {
        float val;
        uint tok;
        dflash2_detail::top16_merge_shards(partial_ids, partial_values, row, lane, val, tok);
        if (lane < Candidates) {
            candidates[row * Candidates + lane] = tok;
            unary[row * Candidates + lane] = val;
            successors[lane] = tok;
        }
    } else if (sg == 1u) {
        uint tok = a.anchor;
        if (row > 0u) {
            float val;
            dflash2_detail::top16_merge_shards(partial_ids, partial_values, row - 1u, lane, val, tok);
        }
        if (lane < Candidates) predecessors[lane] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tasks = (row > 0u ? Candidates : 1u) * (Candidates / TaskCandidates);
    device float* table = tables + ulong(row) * Candidates * Candidates;
    device const float* row_hidden = selector_hidden + ulong(row) * Rank;
    for (uint task = sg; task < tasks; task += 8u) {
        const uint pred_idx = task / (Candidates / TaskCandidates);
        const uint first_cand = (task % (Candidates / TaskCandidates)) * TaskCandidates;
        const uint safe_pred = min(predecessors[pred_idx], cb_vocab - 1u);
        float ctx[Dims];
        float succ[TaskCandidates][Dims];
        #pragma unroll
        for (uint i = 0u; i < Dims; ++i) {
            const uint dim = uint(lane) + i * 32u;
            const float h = row_hidden[dim];
            const float p = dflash2_detail::bf16_to_f32(predecessor_codebook[ulong(safe_pred) * Rank + dim]);
            ctx[i] = p * h;
        }
        #pragma unroll
        for (uint j = 0u; j < TaskCandidates; ++j) {
            const uint safe_cand = min(successors[first_cand + j], cb_vocab - 1u);
            #pragma unroll
            for (uint i = 0u; i < Dims; ++i) {
                succ[j][i] = dflash2_detail::bf16_to_f32(successor_codebook[ulong(safe_cand) * Rank + uint(lane) + i * 32u]);
            }
        }
        #pragma unroll
        for (uint j = 0u; j < TaskCandidates; ++j) {
            float sc = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < Dims; ++i) sc += ctx[i] * succ[j][i];
            sc = simd_sum(sc);
            if (!lane) {
                table[pred_idx * Candidates + first_cand + j] = sc;
            }
        }
    }
}

namespace dflash2_dense_detail {

static inline float stored_half_q8(device const uchar* p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8u))));
}

static inline void write_dense_epilogue(float tot, device float* out, uint row, uint swiglu) {
    if (swiglu) {
        const float g0 = out[row];
        out[row] = (g0 * dflash2_detail::sigmoid_f32(g0)) * tot;
    } else {
        out[row] = tot;
    }
}

static inline void write_swiglu_pair_epilogue(float g0, float u0, device float* out, uint row) {
    out[row] = (g0 * dflash2_detail::sigmoid_f32(g0)) * u0;
}

template <uint RowsPerSG>
static inline void dense_bf16_staged(device const ushort* matrix, device const float* input, device float* output,
    constant dflash2_detail::DFlash2DenseBf16Args& a, device atomic_uint* error, uint2 group,
    ushort tid, ushort sg, ushort lane, threadgroup float (&sx)[8][256]) {
    if (!a.columns || (a.columns % 32u) != 0u || !a.rows || !a.tokens || a.tokens > 2048u ||
        a.row_bytes != a.columns * 2u || (a.input_stride_bytes % 4ul) != 0ul || (a.output_stride_bytes % 4ul) != 0ul) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint t0 = group.y * 8u;
    if (t0 >= a.tokens) return;
    const uint nt = min(8u, a.tokens - t0);
    const uint row0 = (group.x * 8u + uint(sg)) * RowsPerSG;
    const ulong in_stride = a.input_stride_bytes / sizeof(float);
    const ulong out_stride = a.output_stride_bytes / sizeof(float);

    float sums[RowsPerSG][8];
    #pragma unroll
    for (uint r = 0u; r < RowsPerSG; ++r) {
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) sums[r][t] = 0.0f;
    }

    for (uint col0 = 0u; col0 < a.columns; col0 += 256u) {
        const uint cnt = min(256u, a.columns - col0);
        for (uint t = 0u; t < nt; ++t) {
            if (tid < cnt) {
                sx[t][tid] = input[ulong(t0 + t) * in_stride + col0 + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 < a.rows) {
            for (uint k = lane; k < cnt; k += 32u) {
                const uint col = col0 + k;
                #pragma unroll
                for (uint r = 0u; r < RowsPerSG; ++r) {
                    if (row0 + r < a.rows) {
                        const float w = dflash2_detail::bf16_to_f32(matrix[ulong(row0 + r) * a.columns + col]);
                        for (uint t = 0u; t < nt; ++t) sums[r][t] += w * sx[t][k];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 < a.rows) {
        #pragma unroll
        for (uint r = 0u; r < RowsPerSG; ++r) {
            if (row0 + r < a.rows) {
                for (uint t = 0u; t < nt; ++t) {
                    const float tot = simd_sum(sums[r][t]);
                    if (!lane) write_dense_epilogue(tot, output + ulong(t0 + t) * out_stride, row0 + r, a.swiglu);
                }
            }
        }
    }
}

template <uint T, uint RowsPerSG, bool Bf16In = false>
static inline void dense_q8_staged(device const uchar* weights, device const uchar* input_bytes, device float* output,
    constant dflash2_detail::DFlash2DenseBf16Args& a, device atomic_uint* error, uint group_x,
    ushort tid, ushort sg, ushort lane, threadgroup float (&sx)[8][256]) {
    const uint row0 = (group_x * 8u + uint(sg)) * RowsPerSG;
    const ulong out_stride = a.output_stride_bytes / sizeof(float);
    float sums[RowsPerSG][T];
    #pragma unroll
    for (uint r = 0u; r < RowsPerSG; ++r) {
        #pragma unroll
        for (uint t = 0u; t < T; ++t) sums[r][t] = 0.0f;
    }
    const uint blocks = a.columns / 32u;
    const uint full = blocks / 16u;
    uint bad = 0u;

    for (uint b0 = 0u; b0 < blocks; b0 += 8u) {
        const uint cnt = min(8u, blocks - b0);
        const uint elems = cnt * 32u;
        if (uint(tid) < elems) {
            const ulong col_idx = ulong(b0) * 32ul + uint(tid);
            #pragma unroll
            for (uint t = 0u; t < T; ++t) {
                if (Bf16In) {
                    device const ushort* row_bf16 = reinterpret_cast<device const ushort*>(input_bytes + ulong(t) * a.input_stride_bytes);
                    const ushort bits = row_bf16[col_idx];
                    bad |= dflash2_detail::nonfinite_bf16_bit(bits);
                    sx[t][tid] = dflash2_detail::bf16_to_f32(bits);
                } else {
                    device const float* row_f32 = reinterpret_cast<device const float*>(input_bytes + ulong(t) * a.input_stride_bytes);
                    sx[t][tid] = row_f32[col_idx];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 < a.rows) {
            const uint active_rows = min(RowsPerSG, a.rows - row0);
            if (dflash2_q8_layout == 0u) {
                for (uint k = 0u; k < cnt; ++k) {
                    const uint b = b0 + k;
                    const uint col_local = k * 32u + uint(lane);
                    float xv[T];
                    #pragma unroll
                    for (uint t = 0u; t < T; ++t) xv[t] = sx[t][col_local];
                    #pragma unroll
                    for (uint r = 0u; r < RowsPerSG; ++r) {
                        if (r < active_rows) {
                            device const uchar* enc = weights + ulong(row0 + r) * a.row_bytes + ulong(b) * 34ul;
                            const float sc = stored_half_q8(enc);
                            const float w = sc * float(as_type<char>(enc[2u + lane]));
                            #pragma unroll
                            for (uint t = 0u; t < T; ++t) sums[r][t] += w * xv[t];
                        }
                    }
                }
            } else if (b0 < full * 16u) {
                const uint run = b0 >> 4u;
                const uint half_run = (b0 >> 3u) & 1u;
                const ulong q_base = ulong(blocks) * 2ul + ulong(run) * 512ul + ulong(lane) * 16ul + ulong(half_run) * 8ul;
                #pragma unroll
                for (uint part = 0u; part < 2u; ++part) {
                    uint word_r[RowsPerSG];
                    half4 sc4_r[RowsPerSG];
                    #pragma unroll
                    for (uint r = 0u; r < RowsPerSG; ++r) {
                        if (r < active_rows) {
                            device const uchar* data = weights + ulong(row0 + r) * a.row_bytes;
                            device const half* scales = reinterpret_cast<device const half*>(data);
                            word_r[r] = *reinterpret_cast<device const uint*>(data + q_base + ulong(part) * 4ul);
                            sc4_r[r] = half4(*reinterpret_cast<device const packed_half4*>(scales + b0 + part * 4u));
                        }
                    }
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint col_local = (part * 4u + k) * 32u + uint(lane);
                        float xv[T];
                        #pragma unroll
                        for (uint t = 0u; t < T; ++t) xv[t] = sx[t][col_local];
                        #pragma unroll
                        for (uint r = 0u; r < RowsPerSG; ++r) {
                            if (r < active_rows) {
                                const float sc = float(sc4_r[r][k]);
                                const float w = sc * float(as_type<char>(uchar((word_r[r] >> (8u * k)) & 255u)));
                                #pragma unroll
                                for (uint t = 0u; t < T; ++t) sums[r][t] += w * xv[t];
                            }
                        }
                    }
                }
            } else {
                const uint tail_blocks = blocks - full * 16u;
                const uint tail_off = b0 - full * 16u;
                #pragma unroll
                for (uint r = 0u; r < RowsPerSG; ++r) {
                    if (r < active_rows) {
                        device const uchar* data = weights + ulong(row0 + r) * a.row_bytes;
                        device const half* scales = reinterpret_cast<device const half*>(data);
                        device const uchar* tail = data + ulong(blocks) * 2ul + ulong(full) * 512ul + ulong(lane) * tail_blocks + tail_off;
                        for (uint k = 0u; k < cnt; ++k) {
                            const float sc = float(scales[b0 + k]);
                            const float w = sc * float(as_type<char>(tail[k]));
                            const uint col_local = k * 32u + uint(lane);
                            #pragma unroll
                            for (uint t = 0u; t < T; ++t) sums[r][t] += w * sx[t][col_local];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 < a.rows) {
        #pragma unroll
        for (uint r = 0u; r < RowsPerSG; ++r) {
            if (row0 + r < a.rows) {
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    const float tot = simd_sum(sums[r][t]);
                    if (!lane) write_dense_epilogue(tot, output + ulong(t) * out_stride, row0 + r, a.swiglu);
                }
            }
        }
    }
    if (Bf16In && bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

template <uint T>
static inline void gate_up_swiglu_q8_staged(device const uchar* gate_w, device const uchar* up_w,
    device const float* input, device float* output, constant dflash2_detail::DFlash2DenseBf16Args& a,
    uint group_x, ushort tid, ushort sg, ushort lane, threadgroup float (&sx)[8][512]) {
    constexpr uint RowsPerSG = 2u;
    const uint row0 = (group_x * 8u + uint(sg)) * RowsPerSG;
    const ulong in_stride = a.input_stride_bytes / sizeof(float);
    const ulong out_stride = a.output_stride_bytes / sizeof(float);
    float g_sums[RowsPerSG][T];
    float u_sums[RowsPerSG][T];
    #pragma unroll
    for (uint r = 0u; r < RowsPerSG; ++r) {
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            g_sums[r][t] = 0.0f;
            u_sums[r][t] = 0.0f;
        }
    }
    const uint blocks = a.columns / 32u;
    const uint full = blocks / 16u;

    for (uint b0 = 0u; b0 < blocks; b0 += 16u) {
        const uint cnt = min(16u, blocks - b0);
        const uint elems = cnt * 32u;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            device const float* x_t = input + ulong(t) * in_stride + ulong(b0) * 32ul;
            if (uint(tid) < elems) {
                sx[t][tid] = x_t[tid];
            }
            if (uint(tid) + 256u < elems) {
                sx[t][uint(tid) + 256u] = x_t[uint(tid) + 256u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 < a.rows) {
            const uint active_rows = min(RowsPerSG, a.rows - row0);
            if (dflash2_q8_layout == 0u) {
                for (uint k = 0u; k < cnt; ++k) {
                    const uint b = b0 + k;
                    const uint col_local = k * 32u + uint(lane);
                    float xv[T];
                    #pragma unroll
                    for (uint t = 0u; t < T; ++t) xv[t] = sx[t][col_local];
                    #pragma unroll
                    for (uint r = 0u; r < RowsPerSG; ++r) {
                        if (r < active_rows) {
                            device const uchar* g_enc = gate_w + ulong(row0 + r) * a.row_bytes + ulong(b) * 34ul;
                            device const uchar* u_enc = up_w + ulong(row0 + r) * a.row_bytes + ulong(b) * 34ul;
                            const float g_sc = stored_half_q8(g_enc), u_sc = stored_half_q8(u_enc);
                            const float gw = g_sc * float(as_type<char>(g_enc[2u + lane]));
                            const float uw = u_sc * float(as_type<char>(u_enc[2u + lane]));
                            #pragma unroll
                            for (uint t = 0u; t < T; ++t) {
                                g_sums[r][t] += gw * xv[t];
                                u_sums[r][t] += uw * xv[t];
                            }
                        }
                    }
                }
            } else if (cnt == 16u) {
                const uint run = b0 / 16u;
                const ulong q_off = ulong(blocks) * 2ul + ulong(run) * 512ul + ulong(lane) * 16ul;
                uint4 g_words[RowsPerSG];
                uint4 u_words[RowsPerSG];
                #pragma unroll
                for (uint r = 0u; r < RowsPerSG; ++r) {
                    if (r < active_rows) {
                        g_words[r] = uint4(*reinterpret_cast<device const packed_uint4*>(gate_w + ulong(row0 + r) * a.row_bytes + q_off));
                        u_words[r] = uint4(*reinterpret_cast<device const packed_uint4*>(up_w + ulong(row0 + r) * a.row_bytes + q_off));
                    }
                }
                #pragma unroll
                for (uint part = 0u; part < 4u; ++part) {
                    half4 g_sc4[RowsPerSG];
                    half4 u_sc4[RowsPerSG];
                    #pragma unroll
                    for (uint r = 0u; r < RowsPerSG; ++r) {
                        if (r < active_rows) {
                            device const half* g_scales = reinterpret_cast<device const half*>(gate_w + ulong(row0 + r) * a.row_bytes);
                            device const half* u_scales = reinterpret_cast<device const half*>(up_w + ulong(row0 + r) * a.row_bytes);
                            g_sc4[r] = half4(*reinterpret_cast<device const packed_half4*>(g_scales + b0 + part * 4u));
                            u_sc4[r] = half4(*reinterpret_cast<device const packed_half4*>(u_scales + b0 + part * 4u));
                        }
                    }
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint col_local = (part * 4u + k) * 32u + uint(lane);
                        float xv[T];
                        #pragma unroll
                        for (uint t = 0u; t < T; ++t) xv[t] = sx[t][col_local];
                        #pragma unroll
                        for (uint r = 0u; r < RowsPerSG; ++r) {
                            if (r < active_rows) {
                                const float g_sc = float(g_sc4[r][k]), u_sc = float(u_sc4[r][k]);
                                const float gw = g_sc * float(as_type<char>(uchar((g_words[r][part] >> (8u * k)) & 255u)));
                                const float uw = u_sc * float(as_type<char>(uchar((u_words[r][part] >> (8u * k)) & 255u)));
                                #pragma unroll
                                for (uint t = 0u; t < T; ++t) {
                                    g_sums[r][t] += gw * xv[t];
                                    u_sums[r][t] += uw * xv[t];
                                }
                            }
                        }
                    }
                }
            } else {
                const ulong t_off = ulong(blocks) * 2ul + ulong(full) * 512ul + ulong(lane) * cnt;
                for (uint k = 0u; k < cnt; ++k) {
                    const uint col_local = k * 32u + uint(lane);
                    float xv[T];
                    #pragma unroll
                    for (uint t = 0u; t < T; ++t) xv[t] = sx[t][col_local];
                    #pragma unroll
                    for (uint r = 0u; r < RowsPerSG; ++r) {
                        if (r < active_rows) {
                            device const uchar* g_data = gate_w + ulong(row0 + r) * a.row_bytes;
                            device const uchar* u_data = up_w + ulong(row0 + r) * a.row_bytes;
                            device const half* g_scales = reinterpret_cast<device const half*>(g_data);
                            device const half* u_scales = reinterpret_cast<device const half*>(u_data);
                            const float g_sc = float(g_scales[b0 + k]), u_sc = float(u_scales[b0 + k]);
                            const float gw = g_sc * float(as_type<char>((g_data + t_off)[k]));
                            const float uw = u_sc * float(as_type<char>((u_data + t_off)[k]));
                            #pragma unroll
                            for (uint t = 0u; t < T; ++t) {
                                g_sums[r][t] += gw * xv[t];
                                u_sums[r][t] += uw * xv[t];
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 < a.rows) {
        #pragma unroll
        for (uint r = 0u; r < RowsPerSG; ++r) {
            if (row0 + r < a.rows) {
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    const float g0 = simd_sum(g_sums[r][t]);
                    const float u0 = simd_sum(u_sums[r][t]);
                    if (!lane) write_swiglu_pair_epilogue(g0, u0, output + ulong(t) * out_stride, row0 + r);
                }
            }
        }
    }
}

} // namespace dflash2_dense_detail

// Multi-row BF16 dense projection (1..2048 token rows, 8 or 32 output rows per 256-thread threadgroup with staged input).
kernel void dflash2_dense_bf16_m8(
    device const ushort* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    dflash2_dense_detail::dense_bf16_staged<1u>(matrix, input, output, a, error, group, tid, sg, lane, sx);
}

kernel void dflash2_dense_bf16_r4_m8(
    device const ushort* matrix [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    dflash2_dense_detail::dense_bf16_staged<4u>(matrix, input, output, a, error, group, tid, sg, lane, sx);
}

kernel void dflash2_gate_up_swiglu_bf16_m8(
    device const ushort* gate_matrix [[buffer(0)]],
    device const ushort* up_matrix [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (!a.columns || (a.columns % 32u) != 0u || !a.rows || !a.tokens || a.tokens > 16u ||
        a.row_bytes != a.columns * 2u || (a.input_stride_bytes % 4ul) != 0ul || (a.output_stride_bytes % 4ul) != 0ul) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint t0 = group.y * 8u;
    if (t0 >= a.tokens) return;
    constexpr uint RowsPerSG = 2u;
    const uint nt = min(8u, a.tokens - t0);
    const uint row0 = (group.x * 8u + uint(sg)) * RowsPerSG;
    const ulong in_stride = a.input_stride_bytes / sizeof(float);
    const ulong out_stride = a.output_stride_bytes / sizeof(float);
    input += ulong(t0) * in_stride;
    output += ulong(t0) * out_stride;
    threadgroup float sx[8][256];
    float g_sums[RowsPerSG][8];
    float u_sums[RowsPerSG][8];
    #pragma unroll
    for (uint r = 0u; r < RowsPerSG; ++r) {
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) { g_sums[r][t] = 0.0f; u_sums[r][t] = 0.0f; }
    }
    for (uint col0 = 0u; col0 < a.columns; col0 += 256u) {
        const uint cnt = min(256u, a.columns - col0);
        for (uint t = 0u; t < nt; ++t) {
            if (tid < cnt) {
                sx[t][tid] = input[ulong(t) * in_stride + col0 + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 < a.rows) {
            for (uint k = lane; k < cnt; k += 32u) {
                const uint col = col0 + k;
                #pragma unroll
                for (uint r = 0u; r < RowsPerSG; ++r) {
                    if (row0 + r < a.rows) {
                        const float gw = dflash2_detail::bf16_to_f32(gate_matrix[ulong(row0 + r) * a.columns + col]);
                        const float uw = dflash2_detail::bf16_to_f32(up_matrix[ulong(row0 + r) * a.columns + col]);
                        for (uint t = 0u; t < nt; ++t) {
                            const float xv = sx[t][k];
                            g_sums[r][t] += gw * xv;
                            u_sums[r][t] += uw * xv;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 < a.rows) {
        #pragma unroll
        for (uint r = 0u; r < RowsPerSG; ++r) {
            if (row0 + r < a.rows) {
                for (uint t = 0u; t < nt; ++t) {
                    const float g0 = simd_sum(g_sums[r][t]);
                    const float u0 = simd_sum(u_sums[r][t]);
                    if (!lane) dflash2_dense_detail::write_swiglu_pair_epilogue(g0, u0, output + ulong(t) * out_stride, row0 + r);
                }
            }
        }
    }
}

namespace dflash2_dense_detail {

template <uint RowsPerSG, bool Bf16In>
static inline void dispatch_dense_q8_entry(
    device const uchar* weights,
    device const uchar* input_bytes,
    device float* output,
    constant dflash2_detail::DFlash2DenseBf16Args& a,
    device atomic_uint* error,
    uint2 group,
    ushort tid,
    ushort sg,
    ushort lane,
    threadgroup float (&sx)[8][256]) {
    const ulong in_align = Bf16In ? 2ul : 4ul;
    if (dflash2_q8_encoding != 8u || dflash2_q8_layout > 1u || !a.columns || (a.columns % 32u) != 0u ||
        !a.rows || !a.tokens || a.tokens > 2048u || a.row_bytes != (a.columns / 32u) * 34u ||
        (a.input_stride_bytes % in_align) != 0ul || (a.output_stride_bytes % 4ul) != 0ul) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint t0 = group.y * 8u;
    if (t0 >= a.tokens) return;
    const uint nt = min(8u, a.tokens - t0);
    input_bytes += ulong(t0) * a.input_stride_bytes;
    output += ulong(t0) * (a.output_stride_bytes / sizeof(float));
    switch (nt) {
        case 1u: dense_q8_staged<1u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 2u: dense_q8_staged<2u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 3u: dense_q8_staged<3u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 4u: dense_q8_staged<4u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 5u: dense_q8_staged<5u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 6u: dense_q8_staged<6u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        case 7u: dense_q8_staged<7u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
        default: dense_q8_staged<8u, RowsPerSG, Bf16In>(weights, input_bytes, output, a, error, group.x, tid, sg, lane, sx); break;
    }
}

} // namespace dflash2_dense_detail

kernel void dflash2_dense_q8_m8(
    device const uchar* weights [[buffer(0)]],
    device const uchar* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    if (dflash2_q8_bf16_in) {
        dflash2_dense_detail::dispatch_dense_q8_entry<1u, true>(weights, input, output, a, error, group, tid, sg, lane, sx);
    } else {
        dflash2_dense_detail::dispatch_dense_q8_entry<1u, false>(weights, input, output, a, error, group, tid, sg, lane, sx);
    }
}

kernel void dflash2_dense_q8_r4_m8(
    device const uchar* weights [[buffer(0)]],
    device const uchar* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    if (dflash2_q8_bf16_in) {
        dflash2_dense_detail::dispatch_dense_q8_entry<4u, true>(weights, input, output, a, error, group, tid, sg, lane, sx);
    } else {
        dflash2_dense_detail::dispatch_dense_q8_entry<4u, false>(weights, input, output, a, error, group, tid, sg, lane, sx);
    }
}

kernel void dflash2_dense_q8_bf16in_m8(
    device const uchar* weights [[buffer(0)]],
    device const uchar* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    dflash2_dense_detail::dispatch_dense_q8_entry<1u, true>(weights, input, output, a, error, group, tid, sg, lane, sx);
}

kernel void dflash2_dense_q8_bf16in_r4_m8(
    device const uchar* weights [[buffer(0)]],
    device const uchar* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[8][256];
    dflash2_dense_detail::dispatch_dense_q8_entry<4u, true>(weights, input, output, a, error, group, tid, sg, lane, sx);
}

kernel void dflash2_gate_up_swiglu_q8_m8(
    device const uchar* gate_w [[buffer(0)]],
    device const uchar* up_w [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant dflash2_detail::DFlash2DenseBf16Args& a [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (dflash2_q8_encoding != 8u || dflash2_q8_layout > 1u || !a.columns || (a.columns % 32u) != 0u ||
        !a.rows || !a.tokens || a.tokens > 16u || a.row_bytes != (a.columns / 32u) * 34u ||
        (a.input_stride_bytes % 4ul) != 0ul || (a.output_stride_bytes % 4ul) != 0ul) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint t0 = group.y * 8u;
    if (t0 >= a.tokens) return;
    const uint nt = min(8u, a.tokens - t0);
    input += ulong(t0) * (a.input_stride_bytes / sizeof(float));
    output += ulong(t0) * (a.output_stride_bytes / sizeof(float));
    threadgroup float sx[8][512];
    switch (nt) {
        case 1u: dflash2_dense_detail::gate_up_swiglu_q8_staged<1u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 2u: dflash2_dense_detail::gate_up_swiglu_q8_staged<2u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 3u: dflash2_dense_detail::gate_up_swiglu_q8_staged<3u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 4u: dflash2_dense_detail::gate_up_swiglu_q8_staged<4u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 5u: dflash2_dense_detail::gate_up_swiglu_q8_staged<5u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 6u: dflash2_dense_detail::gate_up_swiglu_q8_staged<6u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        case 7u: dflash2_dense_detail::gate_up_swiglu_q8_staged<7u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
        default: dflash2_dense_detail::gate_up_swiglu_q8_staged<8u>(gate_w, up_w, input, output, a, group.x, tid, sg, lane, sx); break;
    }
}

kernel void dflash2_conv_finish_rms_f32(
    device const float* input [[buffer(0)]],
    device const float* dynamic [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device const float* gains [[buffer(4)]],
    device float* residual_out [[buffer(5)]],
    device float* norm_out [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    constant dflash2_detail::DFlash2ConvRmsArgs& a [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if ((a.hidden != 2560u && a.hidden != 2048u) || !a.rows || a.rows > 16u || a.group_size != 16u || !(a.eps > 0.0f)) {
        if (!row && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (row >= a.rows) return;
    const uint Hidden = a.hidden, GroupSize = 16u, ConvGroups = Hidden / GroupSize, DynWidth = 4u * ConvGroups;
    alignas(16) threadgroup float row_buf[2560];
    threadgroup float s_inv;
    const ulong row_off = ulong(row) * Hidden;
    device const packed_float4* in4_cur = reinterpret_cast<device const packed_float4*>(input + row_off);
    device const packed_float4* in4_prev = row > 0u ? reinterpret_cast<device const packed_float4*>(input + ulong(row - 1u) * Hidden) : nullptr;
    device const packed_float4* base4_0 = reinterpret_cast<device const packed_float4*>(base + 2u * Hidden);
    device const packed_float4* base4_1 = reinterpret_cast<device const packed_float4*>(base + 3u * Hidden);
    device const packed_float4* res4 = reinterpret_cast<device const packed_float4*>(residual + row_off);
    device packed_float4* rout4 = reinterpret_cast<device packed_float4*>(residual_out + row_off);
    threadgroup packed_float4* rbuf4 = reinterpret_cast<threadgroup packed_float4*>(row_buf);

    float4 rv[5];
    #pragma unroll
    for (uint step = 0u; step < Hidden / 512u; ++step) {
        const uint q = step * 128u + uint(tid);
        const uint cg = q >> 2u;
        const float4 x0 = float4(in4_cur[q]);
        const float4 b0 = float4(base4_0[q]);
        const float d0 = dynamic[row * DynWidth + 2u * ConvGroups + cg];
        float4 val = x0 * (b0 + d0);
        if (row > 0u) {
            const float4 x1 = float4(in4_prev[q]);
            const float4 b1 = float4(base4_1[q]);
            const float d1 = dynamic[row * DynWidth + 3u * ConvGroups + cg];
            val += x1 * (b1 + d1);
        }
        const float4 res = float4(res4[q]);
        val += res;
        rout4[q] = val;
        rbuf4[q] = val;
        rv[step] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sum = 0.0f;
        for (uint j = lane; j < Hidden; j += 32u) {
            const float v = row_buf[j];
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float denom = sum / float(Hidden) + a.eps;
        if (!lane) {
            s_inv = isfinite(denom) ? rsqrt(denom) : NAN;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float inv = s_inv;
        device const packed_float4* gains4 = reinterpret_cast<device const packed_float4*>(gains);
        device packed_float4* nout4 = reinterpret_cast<device packed_float4*>(norm_out + row_off);
        #pragma unroll
        for (uint step = 0u; step < Hidden / 512u; ++step) {
            const uint q = step * 128u + uint(tid);
            const float4 g = float4(gains4[q]);
            nout4[q] = (rv[step] * inv) * g;
        }
    }
}

kernel void dflash2_mixed_tap(device const float* input [[buffer(0)]], device float* tap [[buffer(1)]],
                              constant uint4& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.x * s.y) tap[ulong(i / s.y) * s.z + i % s.y] = input[i];
}

// Qwen4's trained block attends to committed context and proposal rows through the current position.
kernel void dflash2_causal_attention(device const ushort* queries [[buffer(0)]], device const ushort* keys [[buffer(1)]],
    device const ushort* values [[buffer(2)]], device const ushort* block_keys [[buffer(3)]],
    device const ushort* block_values [[buffer(4)]], device float* output [[buffer(5)]],
    constant uint4& s [[buffer(6)]], device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint dim = 128, num_sg = 4;
    const uint head = group.x, kv = head / 8, row = group.y;
    if (head >= s.w || row >= s.z) return;
    const uint position = s.x + row, begin = position + 1 > s.y ? position + 1 - s.y : 0;
    float q[4], accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint i = 0; i < 4; ++i) q[i] = dflash2_detail::bf16_to_f32(queries[(head * s.z + row) * dim + i * 32 + lane]);
    float maximum = -INFINITY, denominator = 0.0f;
    bool has_tok = false;
    const float scale = rsqrt(float(dim));
    for (uint pos = begin + uint(sg); pos <= position; pos += num_sg) {
        has_tok = true;
        const bool committed = pos < s.x;
        const uint slot = committed ? pos % s.y : pos - s.x, length = committed ? s.y : s.z;
        device const ushort* k = (committed ? keys : block_keys) + (kv * length + slot) * dim;
        device const ushort* v = (committed ? values : block_values) + (kv * length + slot) * dim;
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) dot += q[i] * dflash2_detail::bf16_to_f32(k[i * 32 + lane]);
        const float score = simd_sum(dot) * scale;
        const float next_max = isnan(score) ? NAN : max(maximum, score);
        const float old_weight = (maximum == -INFINITY && !isnan(next_max)) ? 0.0f : exp(maximum - next_max);
        const float weight = exp(score - next_max);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) accum[i] = accum[i] * old_weight + weight * dflash2_detail::bf16_to_f32(v[i * 32 + lane]);
        denominator = denominator * old_weight + weight;
        maximum = next_max;
    }
    threadgroup float red_m[num_sg];
    threadgroup float red_d[num_sg];
    threadgroup float red_v[num_sg][dim];
    if (!lane) {
        red_m[sg] = has_tok ? maximum : -INFINITY;
        red_d[sg] = has_tok ? denominator : 0.0f;
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) red_v[sg][i * 32 + lane] = has_tok ? accum[i] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float g_max = -INFINITY;
        #pragma unroll
        for (uint w = 0; w < num_sg; ++w) {
            g_max = isnan(red_m[w]) ? NAN : (isnan(g_max) ? NAN : max(g_max, red_m[w]));
        }
        float g_den = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint w = 0; w < num_sg; ++w) {
            if (red_d[w] == 0.0f && !isnan(red_m[w])) continue;
            const float sw = exp(red_m[w] - g_max);
            g_den += red_d[w] * sw;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) g_acc[i] += red_v[w][i * 32 + lane] * sw;
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const float x = g_acc[i] / g_den;
            if (!isfinite(x)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            output[(row * s.w + head) * dim + i * 32 + lane] = x;
        }
    }
}

kernel void dflash2_causal_attention_reduce(device const float* partials_all [[buffer(0)]],
    device float* output [[buffer(1)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(2)]],
    device atomic_uint* error [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint M = 32u, D = 128u, Splits = 16u, Rows = 8u, QHeads = 16u, Chunk = 16u;
    constexpr ulong Stride = ulong(M) * D + 2ul * M;
    if (a.splits != Splits || group >= 4u) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    device const float* partials = partials_all + ulong(group) * Splits * Stride;
    const uint m_row = uint(tid) / 8u;
    const uint dim = (uint(tid) % 8u) * Chunk;

    float maximum = -INFINITY;
    for (uint s = 0u; s < Splits; ++s) maximum = dflash2_detail::max_nan(maximum, partials[ulong(s) * Stride + M * D + m_row]);

    float total = 0.0f;
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (isnan(maximum)) {
        total = NAN;
    } else if (maximum != -INFINITY) {
        for (uint s = 0u; s < Splits; ++s) {
            device const float* p = partials + ulong(s) * Stride;
            const float split_max = p[M * D + m_row];
            if (split_max == -INFINITY) continue;
            const float scale = exp(split_max - maximum);
            total += scale * p[M * D + M + m_row];
            device const packed_float4* pv4 = reinterpret_cast<device const packed_float4*>(p + m_row * D + dim);
            acc0 += scale * float4(pv4[0]);
            acc1 += scale * float4(pv4[1]);
            acc2 += scale * float4(pv4[2]);
            acc3 += scale * float4(pv4[3]);
        }
    }

    const uint local_q = m_row / Rows;
    const uint prop_row = m_row % Rows;
    const uint global_q = group * 4u + local_q;
    device packed_float4* dst4 = reinterpret_cast<device packed_float4*>(output + (ulong(prop_row) * QHeads + global_q) * D + dim);
    const uint inv_ok = isfinite(total) ? 1u : 0u;
    const float inv_total = inv_ok ? (total > 0.0f ? (1.0f / total) : 0.0f) : NAN;
    const float4 o0 = acc0 * inv_total;
    const float4 o1 = acc1 * inv_total;
    const float4 o2 = acc2 * inv_total;
    const float4 o3 = acc3 * inv_total;
    if (!all(isfinite(o0)) || !all(isfinite(o1)) || !all(isfinite(o2)) || !all(isfinite(o3))) {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    }
    dst4[0] = o0;
    dst4[1] = o1;
    dst4[2] = o2;
    dst4[3] = o3;
}

// Metal 3.2 online-softmax fallback for Flash-Next non-causal block-8 / block-16 DFlash2 attention
// (kv_heads == 8, q_heads == 32, ring_k [8, 2048, 128], transposed ring_v [8, 128, 2048], block_keys [8, rows, 128], transposed block_values [8, 128, rows]).
kernel void dflash2_noncausal_attention(device const ushort* queries [[buffer(0)]], device const ushort* keys [[buffer(1)]],
    device const ushort* values [[buffer(2)]], device const ushort* block_keys [[buffer(3)]],
    device const ushort* block_values [[buffer(4)]], device float* output [[buffer(5)]],
    constant uint4& s [[buffer(6)]], device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint dim = 128u, num_sg = 4u;
    const uint cache_len = s.x, window = s.y, rows = s.z, q_heads = s.w;
    if (window != 2048u || (rows != 8u && rows != 16u) || q_heads != 32u) {
        if (!group.x && !group.y && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint head = group.x, kv = head >> 2u, row = group.y;
    if (head >= q_heads || row >= rows) return;

    const uint query_pos = cache_len + row;
    const uint row_start = query_pos >= (window - 1u) ? (query_pos - (window - 1u)) : 0u;
    const uint ctx_count = cache_len - row_start;
    const uint total_count = ctx_count + rows;

    float q[4], accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        q[i] = dflash2_detail::bf16_to_f32(queries[(ulong(head) * rows + row) * dim + i * 32u + lane]);
    }
    float maximum = -INFINITY, denominator = 0.0f;
    bool has_tok = false;
    constexpr float scale = 0.08838834765f;

    for (uint idx = uint(sg); idx < total_count; idx += num_sg) {
        has_tok = true;
        float k_vec[4], v_vec[4];
        if (idx < ctx_count) {
            const uint slot = (row_start + idx) % window;
            device const ushort* k_ptr = keys + (ulong(kv) * window + slot) * dim;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = i * 32u + uint(lane);
                k_vec[i] = dflash2_detail::bf16_to_f32(k_ptr[d]);
                v_vec[i] = dflash2_detail::bf16_to_f32(values[(ulong(kv) * dim + d) * window + slot]);
            }
        } else {
            const uint b_slot = idx - ctx_count;
            device const ushort* k_ptr = block_keys + (ulong(kv) * rows + b_slot) * dim;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = i * 32u + uint(lane);
                k_vec[i] = dflash2_detail::bf16_to_f32(k_ptr[d]);
                v_vec[i] = dflash2_detail::bf16_to_f32(block_values[(ulong(kv) * dim + d) * rows + b_slot]);
            }
        }
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) dot += q[i] * k_vec[i];
        const float score = simd_sum(dot) * scale;
        const float next_max = isnan(score) ? NAN : max(maximum, score);
        const float old_weight = (maximum == -INFINITY && !isnan(next_max)) ? 0.0f : exp(maximum - next_max);
        const float weight = exp(score - next_max);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) accum[i] = accum[i] * old_weight + weight * v_vec[i];
        denominator = denominator * old_weight + weight;
        maximum = next_max;
    }

    threadgroup float red_m[num_sg];
    threadgroup float red_d[num_sg];
    threadgroup float red_v[num_sg][dim];
    if (!lane) {
        red_m[sg] = has_tok ? maximum : -INFINITY;
        red_d[sg] = has_tok ? denominator : 0.0f;
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) red_v[sg][i * 32u + lane] = has_tok ? accum[i] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = -INFINITY;
        #pragma unroll
        for (uint w = 0u; w < num_sg; ++w) {
            g_max = isnan(red_m[w]) ? NAN : (isnan(g_max) ? NAN : max(g_max, red_m[w]));
        }
        float g_den = 0.0f;
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint w = 0u; w < num_sg; ++w) {
            if (red_d[w] == 0.0f && !isnan(red_m[w])) continue;
            const float sw = exp(red_m[w] - g_max);
            g_den += red_d[w] * sw;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) g_acc[i] += red_v[w][i * 32u + lane] * sw;
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float x = g_acc[i] / g_den;
            output[(ulong(row) * q_heads + head) * dim + i * 32u + lane] = x;
        }
    }
}

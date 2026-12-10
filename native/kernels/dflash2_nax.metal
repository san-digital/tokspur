// Bounded Metal 4.0 NAX TensorOps DFlash2 split-KV attention kernels.
// Ring KV attention adapted from Splash 1.4.0 runtime/metal/kernels under the Apache License 2.0 (see NOTICE).
// Tokspur owns graph state, FP32 row views, finite error reporting, RNG laws and speculative verification.
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace dflash2_detail {

struct DFlash2AttnArgs {
    uint cache_len, window, splits, reserved;
};
static_assert(sizeof(DFlash2AttnArgs) == 16, "DFlash2 attention ABI");

static inline float max_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : max(a, b);
}

static inline float simd_max_nan(float v) {
    return simd_any(isnan(v)) ? NAN : simd_max(v);
}

} // namespace dflash2_detail

kernel void dflash2_attention_split(device bfloat* queries_all [[buffer(0)]],
    device bfloat* keys_all [[buffer(1)]], device bfloat* values_all [[buffer(2)]],
    device bfloat* query_keys_all [[buffer(3)]], device bfloat* query_values_all [[buffer(4)]],
    device float* partials_all [[buffer(5)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 128, D = 128, TileK = 64;
    constexpr uint Rows = 8u, Window = 2048u, Splits = 16u;
    constexpr ulong PartialFloats = ulong(M) * D + 2ul * M;
    if (a.window != Window || a.splits != Splits) {
        if (!group.x && !group.z && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint kv_head = group.x, split = group.z;
    device bfloat* queries = queries_all + ulong(kv_head) * M * D;
    device bfloat* keys = keys_all + ulong(kv_head) * Window * D;
    device bfloat* values = values_all + ulong(kv_head) * D * Window;
    device bfloat* query_keys = query_keys_all + ulong(kv_head) * Rows * D;
    device bfloat* query_values = query_values_all + ulong(kv_head) * D * Rows;
    device float* partial = partials_all + (ulong(kv_head) * Splits + split) * PartialFloats;

    const uint cache_length = a.cache_len;
    const uint common_start = cache_length >= (Window - 1u) ? (cache_length - (Window - 1u)) : 0u;
    const uint old_count = cache_length - common_start;
    const uint physical_start = common_start % Window;
    const uint physical_end = physical_start + old_count;
    const uint wrapped = physical_end > Window ? (physical_end - Window + N - 1u) / N : 0u;
    const uint tail_end = (min(physical_end, Window) + N - 1u) / N;
    const uint resume = max(physical_start / uint(N), wrapped);
    const uint live_tiles = wrapped + tail_end - resume;

    if (split >= live_tiles && split + 1u != Splits) {
        if (tid < M) {
            partial[M * D + tid] = -INFINITY;
            partial[M * D + M + tid] = 0.0f;
        }
        return;
    }

    // 16,384 B exact (<= 16 KiB -> 2 TGs / 512 threads per M5 Max GPU core, 2.0x occupancy vs 16,768 B).
    threadgroup float score_storage[uint(M) * uint(N)];
    float my_row_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float my_row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_desc = matmul2d_descriptor(M, N, TileK, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    auto q0 = qt.slice<TileK, M>(0, 0);
    auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.slice<TileK, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, int(Window)});
    auto first_v0 = first_v.slice<TileK, D>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, TileK, false, true, false);
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) running[i] = 0.0f;

    for (uint tile = split; tile < live_tiles; tile += Splits) {
        const uint slot = (tile < wrapped ? tile : (resume + tile - wrapped)) * uint(N);
        auto kt = tensor(keys + ulong(slot) * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.slice<TileK, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
            auto ps_acc = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] += ps_acc[i];
        }
        scores.store(pt.slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_scale[4];
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const uint proposal_row = uint(matrix_row) % Rows;
            const uint query_pos = cache_length + proposal_row;
            const uint row_start = query_pos >= (Window - 1u) ? (query_pos - (Window - 1u)) : 0u;
            const uint hidden_prefix = row_start - common_start;
            float local_scores[4];
            float tile_max = -INFINITY;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                const uint col = uint(lane) + uint(i) * 32u;
                const uint key = slot + col;
                const uint logical_key = key >= physical_start ? (key - physical_start) : (key + Window - physical_start);
                const bool valid = logical_key < old_count && logical_key >= hidden_prefix;
                const float sc = score_storage[uint(matrix_row) * N + col] * 0.08838834765f;
                local_scores[i] = valid ? sc : -INFINITY;
                tile_max = dflash2_detail::max_nan(tile_max, local_scores[i]);
            }
            tile_max = dflash2_detail::simd_max_nan(tile_max);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const bool empty = (next_max == -INFINITY);
            const float scale = empty ? 1.0f : (prev_max == -INFINITY ? 0.0f : exp(prev_max - next_max));
            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                local_scores[i] = (empty || local_scores[i] == -INFINITY) ? 0.0f : exp(local_scores[i] - next_max);
                tile_sum += local_scores[i];
            }
            tile_sum = simd_sum(tile_sum);
            my_scale[b] = scale;
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                score_storage[uint(matrix_row) * N + uint(lane) + uint(i) * 32u] = local_scores[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto vt = tensor(values + slot, dextents<int, 2>{N, D}, array<int, 2>{1, int(Window)});
        auto v0 = vt.slice<TileK, D>(0, 0);
        auto partial_out = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
        #pragma unroll
        for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
            auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
            auto vs = vt.slice<TileK, D>(chunk * TileK, 0);
            auto pv_acc = pv.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
            pv.run(ps, vs, pv_acc);
            #pragma unroll
            for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] += pv_acc[i];
        }
        if (tile == split) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                running[i] = 0.0f + partial_out[i];
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!lane) {
                #pragma unroll
                for (ushort b = 0; b < 4; ++b) score_storage[b * 8u + sg] = my_scale[b];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                const auto idx = running.get_multidimensional_index(i);
                running[i] = running[i] * score_storage[idx[1]] + partial_out[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split + 1u == Splits) {
        constexpr ushort CurrentN = 8, CurrentValueTile = 16;
        threadgroup float* current_raw_scores = score_storage + uint(M) * CurrentValueTile;
        threadgroup bfloat* current_values = reinterpret_cast<threadgroup bfloat*>(score_storage + uint(M) * CurrentValueTile + uint(M) * CurrentN);
        threadgroup float* cur_prev_scale = score_storage + (uint(M) * uint(N) - uint(M));
        auto current_scores = tensor(current_raw_scores, dextents<int, 2>{CurrentN, M}, array<int, 2>{1, CurrentN});
        constexpr auto cur_qk_desc = matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
        matmul2d<cur_qk_desc, execution_simdgroups<8>> cur_qk;
        auto cur_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN}, array<int, 2>{1, D});
        auto cur_k0 = cur_kt.slice<TileK, CurrentN>(0, 0);
        auto cur = cur_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(cur_k0), float>();
        #pragma unroll
        for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = cur_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
            auto ps_acc = cur_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            cur_qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] += ps_acc[i];
        }
        cur.store(current_scores.slice<CurrentN, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const float sc = lane < CurrentN ? (current_raw_scores[uint(matrix_row) * CurrentN + lane] * 0.08838834765f) : -INFINITY;
            const float tile_max = dflash2_detail::simd_max_nan(sc);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const float scale = (prev_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp(prev_max - next_max);
            const float prob = (lane < CurrentN && next_max != -INFINITY) ? exp(sc - next_max) : 0.0f;
            const float tile_sum = simd_sum(prob);
            if (!lane) {
                cur_prev_scale[matrix_row] = scale;
            }
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            if (lane < CurrentValueTile) {
                score_storage[uint(matrix_row) * CurrentValueTile + lane] = lane < CurrentN ? prob : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < uint(D) * CurrentValueTile; idx += 256u) {
            const uint dim = idx / CurrentValueTile;
            const uint tok = idx % CurrentValueTile;
            current_values[idx] = tok < CurrentN ? query_values[dim * CurrentN + tok] : as_type<bfloat>(ushort(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cur_probs = tensor(score_storage, dextents<int, 2>{CurrentValueTile, M}, array<int, 2>{1, CurrentValueTile});
        auto cur_p0 = cur_probs.slice<CurrentValueTile, M>(0, 0);
        auto cur_vt = tensor(current_values, dextents<int, 2>{CurrentValueTile, D}, array<int, 2>{1, int(CurrentValueTile)});
        auto cur_v0 = cur_vt.slice<CurrentValueTile, D>(0, 0);
        constexpr auto cur_pv_desc = matmul2d_descriptor(M, D, CurrentValueTile, false, true, false);
        matmul2d<cur_pv_desc, execution_simdgroups<8>> cur_pv;
        auto cur_out = cur_pv.template get_destination_cooperative_tensor<decltype(cur_p0), decltype(cur_v0), float>();
        cur_pv.run(cur_p0, cur_v0, cur_out);
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            const auto idx = running.get_multidimensional_index(i);
            running[i] = running[i] * cur_prev_scale[idx[1]] + cur_out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto acc_tensor = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(acc_tensor.slice<D, M>(0, 0));
    if (!lane) {
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const uint matrix_row = uint(b) * 8u + uint(sg);
            partial[M * D + matrix_row] = my_row_max[b];
            partial[M * D + M + matrix_row] = my_row_sum[b];
        }
    }
}

kernel void dflash2_attention_split_16(device bfloat* queries_all [[buffer(0)]],
    device bfloat* keys_all [[buffer(1)]], device bfloat* values_all [[buffer(2)]],
    device bfloat* query_keys_all [[buffer(3)]], device bfloat* query_values_all [[buffer(4)]],
    device float* partials_all [[buffer(5)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 128, D = 128, TileK = 64;
    constexpr uint Rows = 16u, Window = 2048u, Splits = 16u;
    constexpr ulong PartialFloats = ulong(M) * D + 2ul * M;
    if (a.window != Window || a.splits != Splits || group.y >= 2u) {
        if (!group.x && !group.y && !group.z && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint kv_head = group.x, q_sub = group.y, split = group.z;
    const uint q_pair = kv_head * 2u + q_sub;
    device bfloat* queries = queries_all + ulong(q_pair) * M * D;
    device bfloat* keys = keys_all + ulong(kv_head) * Window * D;
    device bfloat* values = values_all + ulong(kv_head) * D * Window;
    device bfloat* query_keys = query_keys_all + ulong(kv_head) * Rows * D;
    device bfloat* query_values = query_values_all + ulong(kv_head) * D * Rows;
    device float* partial = partials_all + (ulong(q_pair) * Splits + split) * PartialFloats;

    const uint cache_length = a.cache_len;
    const uint common_start = cache_length >= (Window - 1u) ? (cache_length - (Window - 1u)) : 0u;
    const uint old_count = cache_length - common_start;
    const uint physical_start = common_start % Window;
    const uint physical_end = physical_start + old_count;
    const uint wrapped = physical_end > Window ? (physical_end - Window + N - 1u) / N : 0u;
    const uint tail_end = (min(physical_end, Window) + N - 1u) / N;
    const uint resume = max(physical_start / uint(N), wrapped);
    const uint live_tiles = wrapped + tail_end - resume;

    if (split >= live_tiles && split + 1u != Splits) {
        if (tid < M) {
            partial[M * D + tid] = -INFINITY;
            partial[M * D + M + tid] = 0.0f;
        }
        return;
    }

    // 16,384 B exact (<= 16 KiB -> 2 TGs / 512 threads per M5 Max GPU core).
    threadgroup float score_storage[uint(M) * uint(N)];
    float my_row_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float my_row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_desc = matmul2d_descriptor(M, N, TileK, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    auto q0 = qt.slice<TileK, M>(0, 0);
    auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.slice<TileK, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, int(Window)});
    auto first_v0 = first_v.slice<TileK, D>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, TileK, false, true, false);
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) running[i] = 0.0f;

    for (uint tile = split; tile < live_tiles; tile += Splits) {
        const uint slot = (tile < wrapped ? tile : (resume + tile - wrapped)) * uint(N);
        auto kt = tensor(keys + ulong(slot) * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.slice<TileK, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
            auto ps_acc = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] += ps_acc[i];
        }
        scores.store(pt.slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_scale[4];
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const uint proposal_row = uint(matrix_row) % Rows;
            const uint query_pos = cache_length + proposal_row;
            const uint row_start = query_pos >= (Window - 1u) ? (query_pos - (Window - 1u)) : 0u;
            const uint hidden_prefix = row_start - common_start;
            float local_scores[4];
            float tile_max = -INFINITY;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                const uint col = uint(lane) + uint(i) * 32u;
                const uint key = slot + col;
                const uint logical_key = key >= physical_start ? (key - physical_start) : (key + Window - physical_start);
                const bool valid = logical_key < old_count && logical_key >= hidden_prefix;
                const float sc = score_storage[uint(matrix_row) * N + col] * 0.08838834765f;
                local_scores[i] = valid ? sc : -INFINITY;
                tile_max = dflash2_detail::max_nan(tile_max, local_scores[i]);
            }
            tile_max = dflash2_detail::simd_max_nan(tile_max);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const bool empty = (next_max == -INFINITY);
            const float scale = empty ? 1.0f : (prev_max == -INFINITY ? 0.0f : exp(prev_max - next_max));
            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                local_scores[i] = (empty || local_scores[i] == -INFINITY) ? 0.0f : exp(local_scores[i] - next_max);
                tile_sum += local_scores[i];
            }
            tile_sum = simd_sum(tile_sum);
            my_scale[b] = scale;
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                score_storage[uint(matrix_row) * N + uint(lane) + uint(i) * 32u] = local_scores[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto vt = tensor(values + slot, dextents<int, 2>{N, D}, array<int, 2>{1, int(Window)});
        auto v0 = vt.slice<TileK, D>(0, 0);
        auto partial_out = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
        #pragma unroll
        for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
            auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
            auto vs = vt.slice<TileK, D>(chunk * TileK, 0);
            auto pv_acc = pv.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
            pv.run(ps, vs, pv_acc);
            #pragma unroll
            for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] += pv_acc[i];
        }
        if (tile == split) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                running[i] = 0.0f + partial_out[i];
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!lane) {
                #pragma unroll
                for (ushort b = 0; b < 4; ++b) score_storage[b * 8u + sg] = my_scale[b];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                const auto idx = running.get_multidimensional_index(i);
                running[i] = running[i] * score_storage[idx[1]] + partial_out[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split + 1u == Splits) {
        constexpr ushort CurrentN = 16, CurrentValueTile = 16;
        threadgroup float* current_raw_scores = score_storage + uint(M) * CurrentValueTile;
        threadgroup bfloat* current_values = reinterpret_cast<threadgroup bfloat*>(score_storage + uint(M) * CurrentValueTile + uint(M) * CurrentN);
        threadgroup float* cur_prev_scale = score_storage + (uint(M) * uint(N) - uint(M));
        auto current_scores = tensor(current_raw_scores, dextents<int, 2>{CurrentN, M}, array<int, 2>{1, CurrentN});
        constexpr auto cur_qk_desc = matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
        matmul2d<cur_qk_desc, execution_simdgroups<8>> cur_qk;
        auto cur_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN}, array<int, 2>{1, D});
        auto cur_k0 = cur_kt.slice<TileK, CurrentN>(0, 0);
        auto cur = cur_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(cur_k0), float>();
        #pragma unroll
        for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = cur_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
            auto ps_acc = cur_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            cur_qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] += ps_acc[i];
        }
        cur.store(current_scores.slice<CurrentN, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const float sc = lane < CurrentN ? (current_raw_scores[uint(matrix_row) * CurrentN + lane] * 0.08838834765f) : -INFINITY;
            const float tile_max = dflash2_detail::simd_max_nan(sc);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const float scale = (prev_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp(prev_max - next_max);
            const float prob = (lane < CurrentN && next_max != -INFINITY) ? exp(sc - next_max) : 0.0f;
            const float tile_sum = simd_sum(prob);
            if (!lane) {
                cur_prev_scale[matrix_row] = scale;
            }
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            if (lane < CurrentValueTile) {
                score_storage[uint(matrix_row) * CurrentValueTile + lane] = prob;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < uint(D) * CurrentValueTile; idx += 256u) {
            current_values[idx] = query_values[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cur_probs = tensor(score_storage, dextents<int, 2>{CurrentValueTile, M}, array<int, 2>{1, CurrentValueTile});
        auto cur_p0 = cur_probs.slice<CurrentValueTile, M>(0, 0);
        auto cur_vt = tensor(current_values, dextents<int, 2>{CurrentValueTile, D}, array<int, 2>{1, int(CurrentValueTile)});
        auto cur_v0 = cur_vt.slice<CurrentValueTile, D>(0, 0);
        constexpr auto cur_pv_desc = matmul2d_descriptor(M, D, CurrentValueTile, false, true, false);
        matmul2d<cur_pv_desc, execution_simdgroups<8>> cur_pv;
        auto cur_out = cur_pv.template get_destination_cooperative_tensor<decltype(cur_p0), decltype(cur_v0), float>();
        cur_pv.run(cur_p0, cur_v0, cur_out);
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            const auto idx = running.get_multidimensional_index(i);
            running[i] = running[i] * cur_prev_scale[idx[1]] + cur_out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto acc_tensor = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(acc_tensor.slice<D, M>(0, 0));
    if (!lane) {
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const uint matrix_row = uint(b) * 8u + uint(sg);
            partial[M * D + matrix_row] = my_row_max[b];
            partial[M * D + M + matrix_row] = my_row_sum[b];
        }
    }
}

kernel void dflash2_causal_attention_split(device bfloat* queries_all [[buffer(0)]],
    device bfloat* keys_all [[buffer(1)]], device bfloat* values_all [[buffer(2)]],
    device bfloat* query_keys_all [[buffer(3)]], device bfloat* query_values_all [[buffer(4)]],
    device float* partials_all [[buffer(5)]], constant dflash2_detail::DFlash2AttnArgs& a [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 128, D = 128, TileK = 64;
    constexpr uint Rows = 8u, Window = 2048u, Splits = 16u;
    constexpr ulong PartialFloats = ulong(M) * D + 2ul * M;
    if (a.window != Window || a.splits != Splits || a.reserved != Rows) {
        if (!group.x && !group.z && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint q_group = group.x, kv_head = q_group >> 1u, split = group.z;
    if (q_group >= 4u || split >= Splits) return;

    device bfloat* queries = queries_all + ulong(q_group) * M * D;
    device bfloat* keys = keys_all + ulong(kv_head) * Window * D;
    device bfloat* values = values_all + ulong(kv_head) * Window * D;
    device bfloat* query_keys = query_keys_all + ulong(kv_head) * Rows * D;
    device bfloat* query_values = query_values_all + ulong(kv_head) * Rows * D;
    device float* partial = partials_all + (ulong(q_group) * Splits + split) * PartialFloats;

    const uint cache_length = a.cache_len;
    const uint common_start = cache_length >= (Window - 1u) ? (cache_length - (Window - 1u)) : 0u;
    const uint old_count = cache_length - common_start;
    const uint physical_start = common_start % Window;
    const uint physical_end = physical_start + old_count;
    const uint wrapped = physical_end > Window ? (physical_end - Window + N - 1u) / N : 0u;
    const uint tail_end = (min(physical_end, Window) + N - 1u) / N;
    const uint resume = max(physical_start / uint(N), wrapped);
    const uint live_tiles = wrapped + tail_end - resume;

    if (split >= live_tiles && split + 1u != Splits) {
        if (tid < M) {
            partial[M * D + tid] = -INFINITY;
            partial[M * D + M + tid] = 0.0f;
        }
        return;
    }

    // 16,384 B exact (<= 16 KiB -> 2 TGs / 512 threads per M5 Max GPU core).
    threadgroup float score_storage[uint(M) * uint(N)];
    float my_row_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float my_row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float inv_sqrt_d = rsqrt(float(D));

    auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_desc = matmul2d_descriptor(M, N, TileK, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    auto q0 = qt.slice<TileK, M>(0, 0);
    auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.slice<TileK, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto first_v0 = first_v.slice<D, TileK>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, TileK, false, false, false);
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) running[i] = 0.0f;

    for (uint tile = split; tile < live_tiles; tile += Splits) {
        const uint slot = (tile < wrapped ? tile : (resume + tile - wrapped)) * uint(N);
        auto kt = tensor(keys + ulong(slot) * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.slice<TileK, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
            auto ps_acc = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] += ps_acc[i];
        }
        scores.store(pt.slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_scale[4];
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const uint proposal_row = uint(matrix_row) % Rows;
            const uint query_pos = cache_length + proposal_row;
            const uint row_start = query_pos >= (Window - 1u) ? (query_pos - (Window - 1u)) : 0u;
            const uint hidden_prefix = row_start - common_start;
            float local_scores[4];
            float tile_max = -INFINITY;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                const uint col = uint(lane) + uint(i) * 32u;
                const uint key = slot + col;
                const uint logical_key = key >= physical_start ? (key - physical_start) : (key + Window - physical_start);
                const bool valid = logical_key < old_count && logical_key >= hidden_prefix;
                const float sc = score_storage[uint(matrix_row) * N + col] * inv_sqrt_d;
                local_scores[i] = valid ? sc : -INFINITY;
                tile_max = dflash2_detail::max_nan(tile_max, local_scores[i]);
            }
            tile_max = dflash2_detail::simd_max_nan(tile_max);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const bool empty = (next_max == -INFINITY);
            const float scale = empty ? 1.0f : (prev_max == -INFINITY ? 0.0f : exp(prev_max - next_max));
            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                local_scores[i] = (empty || local_scores[i] == -INFINITY) ? 0.0f : exp(local_scores[i] - next_max);
                tile_sum += local_scores[i];
            }
            tile_sum = simd_sum(tile_sum);
            my_scale[b] = scale;
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                score_storage[uint(matrix_row) * N + uint(lane) + uint(i) * 32u] = local_scores[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto vt = tensor(values + ulong(slot) * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto v0 = vt.slice<D, TileK>(0, 0);
        auto partial_out = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
        #pragma unroll
        for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
            auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
            auto vs = vt.slice<D, TileK>(0, chunk * TileK);
            auto pv_acc = pv.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
            pv.run(ps, vs, pv_acc);
            #pragma unroll
            for (ushort i = 0; i < partial_out.get_capacity(); ++i) partial_out[i] += pv_acc[i];
        }
        if (tile == split) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                running[i] = 0.0f + partial_out[i];
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!lane) {
                #pragma unroll
                for (ushort b = 0; b < 4; ++b) score_storage[b * 8u + sg] = my_scale[b];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                const auto idx = running.get_multidimensional_index(i);
                running[i] = running[i] * score_storage[idx[1]] + partial_out[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split + 1u == Splits) {
        constexpr ushort CurrentN = 8, CurrentValueTile = 16;
        threadgroup float* current_raw_scores = score_storage + uint(M) * CurrentValueTile;
        threadgroup bfloat* current_values = reinterpret_cast<threadgroup bfloat*>(score_storage + uint(M) * CurrentValueTile + uint(M) * CurrentN);
        threadgroup float* cur_prev_scale = score_storage + (uint(M) * uint(N) - uint(M));
        auto current_scores = tensor(current_raw_scores, dextents<int, 2>{CurrentN, M}, array<int, 2>{1, CurrentN});
        constexpr auto cur_qk_desc = matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
        matmul2d<cur_qk_desc, execution_simdgroups<8>> cur_qk;
        auto cur_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN}, array<int, 2>{1, D});
        auto cur_k0 = cur_kt.slice<TileK, CurrentN>(0, 0);
        auto cur = cur_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(cur_k0), float>();
        #pragma unroll
        for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] = 0.0f;
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = cur_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
            auto ps_acc = cur_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            cur_qk.run(qs, ks, ps_acc);
            #pragma unroll
            for (ushort i = 0; i < cur.get_capacity(); ++i) cur[i] += ps_acc[i];
        }
        cur.store(current_scores.slice<CurrentN, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const ushort matrix_row = b * 8u + sg;
            const uint proposal_row = uint(matrix_row) % Rows;
            const bool causal_valid = uint(lane) < CurrentN && uint(lane) <= proposal_row;
            const float sc = causal_valid ? (current_raw_scores[uint(matrix_row) * CurrentN + lane] * inv_sqrt_d) : -INFINITY;
            const float tile_max = dflash2_detail::simd_max_nan(sc);
            const float prev_max = my_row_max[b];
            const float next_max = dflash2_detail::max_nan(prev_max, tile_max);
            const float scale = (prev_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp(prev_max - next_max);
            const float prob = (causal_valid && next_max != -INFINITY) ? exp(sc - next_max) : 0.0f;
            const float tile_sum = simd_sum(prob);
            if (!lane) {
                cur_prev_scale[matrix_row] = scale;
            }
            my_row_sum[b] = my_row_sum[b] * scale + tile_sum;
            my_row_max[b] = next_max;
            if (lane < CurrentValueTile) {
                score_storage[uint(matrix_row) * CurrentValueTile + lane] = causal_valid ? prob : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < uint(CurrentValueTile) * uint(D); idx += 256u) {
            const uint tok = idx / uint(D);
            const uint d_col = idx % uint(D);
            current_values[idx] = tok < CurrentN ? query_values[tok * uint(D) + d_col] : as_type<bfloat>(ushort(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cur_probs = tensor(score_storage, dextents<int, 2>{CurrentValueTile, M}, array<int, 2>{1, CurrentValueTile});
        auto cur_p0 = cur_probs.slice<CurrentValueTile, M>(0, 0);
        auto cur_vt = tensor(current_values, dextents<int, 2>{D, CurrentValueTile}, array<int, 2>{1, int(D)});
        auto cur_v0 = cur_vt.slice<D, CurrentValueTile>(0, 0);
        constexpr auto cur_pv_desc = matmul2d_descriptor(M, D, CurrentValueTile, false, false, false);
        matmul2d<cur_pv_desc, execution_simdgroups<8>> cur_pv;
        auto cur_out = cur_pv.template get_destination_cooperative_tensor<decltype(cur_p0), decltype(cur_v0), float>();
        cur_pv.run(cur_p0, cur_v0, cur_out);
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            const auto idx = running.get_multidimensional_index(i);
            running[i] = running[i] * cur_prev_scale[idx[1]] + cur_out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto acc_tensor = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(acc_tensor.slice<D, M>(0, 0));
    if (!lane) {
        #pragma unroll
        for (ushort b = 0; b < 4; ++b) {
            const uint matrix_row = uint(b) * 8u + uint(sg);
            partial[M * D + matrix_row] = my_row_max[b];
            partial[M * D + M + matrix_row] = my_row_sum[b];
        }
    }
}

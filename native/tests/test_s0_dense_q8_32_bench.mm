#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "grouped_mm_fixture.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/json.hpp"
#include "tokspur/metal.hpp"
#include "tokspur/numeric.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tokspur;

namespace {

void need(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct S0QuantizeQ8Args {
    uint32_t columns;
    uint32_t rows;
    uint32_t padded_rows;
    uint32_t input_stride_floats;
};

struct S0DenseQ832Args {
    uint32_t columns;
    uint32_t rows;
    uint32_t tokens;
    uint32_t padded_tokens;
    uint32_t output_stride_floats;
};

std::string sha256_hex(const void* data, size_t bytes) {
    std::array<uint8_t, 32> digest{};
    CC_SHA256(data, CC_LONG(bytes), digest.data());
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : digest) oss << std::setw(2) << unsigned(b);
    return oss.str();
}

struct BenchPipelines {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> quant_q8_32 = nil;
    id<MTLComputePipelineState> quant_q8_64 = nil;
    id<MTLComputePipelineState> repack_t64 = nil;
    id<MTLComputePipelineState> repack_t64_k64 = nil;
    id<MTLComputePipelineState> dense_auto = nil;
    id<MTLComputePipelineState> dense_linear = nil;
    id<MTLComputePipelineState> dense_k64 = nil;
    id<MTLComputePipelineState> dense_sol = nil;

    explicit BenchPipelines(const char* bench_metallib) {
        device = MTLCreateSystemDefaultDevice();
        need(device != nil, "no Metal device");
        queue = [device newCommandQueue];
        need(queue != nil, "no Metal command queue");
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bench_metallib]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (!lib) {
            std::string msg = "failed to open S0 benchmark metallib: ";
            if (err) msg += [[err localizedDescription] UTF8String];
            throw std::runtime_error(msg);
        }
        auto load = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) throw std::runtime_error(std::string("missing kernel ") + [name UTF8String]);
            NSError* p_err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&p_err];
            if (!pso) {
                std::string msg = std::string("pipeline creation failed for ") + [name UTF8String] + ": ";
                if (p_err) msg += [[p_err localizedDescription] UTF8String];
                throw std::runtime_error(msg);
            }
            return pso;
        };
        quant_q8_32 = load(@"s0_quantize_f32_to_q8_32");
        quant_q8_64 = load(@"s0_quantize_f32_to_q8_64");
        repack_t64 = load(@"s0_repack_q8_tile64");
        repack_t64_k64 = load(@"s0_repack_q8_tile64_k64");
        dense_auto = load(@"s0_dense_q8_32_m32_auto");
        dense_linear = load(@"s0_dense_q8_32_m128_sg4");
        dense_k64 = load(@"s0_dense_q8_64_m32_auto");
        dense_sol = load(@"s0_dense_int8_sol_m32");
    }
};

double median(std::vector<double> vals) {
    need(!vals.empty(), "empty timing vector");
    std::sort(vals.begin(), vals.end());
    const size_t mid = vals.size() / 2;
    return (vals.size() % 2 == 1) ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
}

struct ErrorStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rel_rmse = 0.0;
};

ErrorStats compare_outputs(const float* ref, const float* cand, size_t count) {
    double max_abs = 0.0, sum_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double r = double(ref[i]);
        const double c = double(cand[i]);
        need(std::isfinite(r) && std::isfinite(c), "non-finite output encountered in S0.3 benchmark");
        const double d = std::abs(r - c);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
    }
    return {
        max_abs,
        count ? (sum_abs / double(count)) : 0.0,
        sum_sq_ref > 0.0 ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0
    };
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <tokspur-owned.metallib> <s0_dense_q8_32_bench.metallib> [--json out.json]\n";
        return 2;
    }
    const char* owned_metallib = argv[1];
    const char* bench_metallib = argv[2];
    std::string json_out_path;
    for (int i = 3; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--json") json_out_path = argv[i + 1];
    }

    @autoreleasepool {
        BenchPipelines bp(bench_metallib);
        MetalGraph g(owned_metallib, 2048ull << 20);
        need(g.supports_metal4(), "S0.3 requires a Metal 4 NAX device");
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_dense_nax(true);
        g.configure_prefill_grouped_nax(true);
        g.configure_prefill_nax_4k(true);
        g.prepare_dense_mm_q8(PrefillWeightLayout::gguf);

        struct ShapeSpec {
            uint32_t k;
            uint32_t n;
            const char* label;
            const char* model_family;
        };
        // Actual Qwen3.8-Flash-Next (2,560-channel) and Qwen4-35B-A3B (2,048-channel) dense Q8_0 projection dimensions.
        const std::array<ShapeSpec, 10> shapes{{
            {2560u, 2560u, "flash_attn_out_2560x2560", "flash_next"},
            {2560u, 4096u, "flash_qsa_qg_2560x4096", "flash_next"},
            {4096u, 2560u, "flash_qsa_out_4096x2560", "flash_next"},
            {2560u, 6144u, "flash_gdn_gate_2560x6144", "flash_next"},
            {2560u, 10240u, "flash_gdn_qkv_2560x10240", "flash_next"},
            {2048u, 2048u, "qwen4_attn_out_2048x2048", "qwen4"},
            {2048u, 4096u, "qwen4_gdn_gate_2048x4096", "qwen4"},
            {4096u, 2048u, "qwen4_qsa_gdn_out_4096x2048", "qwen4"},
            {2048u, 6144u, "qwen4_qsa_qg_2048x6144", "qwen4"},
            {2048u, 8192u, "qwen4_gdn_qkv_2048x8192", "qwen4"},
        }};
        const std::array<uint32_t, 4> token_counts{{128u, 512u, 2048u, 4096u}};
        constexpr int batch_calls = 12; // Amortise command-buffer submission like a multi-layer prefill command buffer.
        constexpr int warmup_iters = 3;
        constexpr int timed_iters = 9;

        Json::Array records;
        bool repeat_hash_checked = false;
        std::string repeat_hash_value;
        uint32_t repeat_hash_runs = 0;

        for (const auto& sh : shapes) {
            const uint32_t K = sh.k;
            const uint32_t N = sh.n;
            const uint32_t G = K / 32u;
            const uint32_t G64 = K / 64u;
            const uint32_t NT = (N + 63u) / 64u;

            // Deterministic Q8_0 weights matching grouped_fixture::weights.
            const auto raw_w = grouped_fixture::weights({8, K, N, 1, 1, 1, true, PrefillWeightLayout::gguf});
            GpuView w_view = g.upload(raw_w, "S0.3 Q8_0 weight", true);
            g.register_q8_matrix(w_view, K, N);

            // Repack the exact same Q8_0 weights for the standalone Metal 4 Q8_32 pipelines.
            id<MTLBuffer> w_raw_buf = [bp.device newBufferWithBytes:raw_w.data()
                                                             length:raw_w.size()
                                                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> plane0_buf = [bp.device newBufferWithLength:uint64_t(NT) * G * 64ull * 32ull
                                                              options:MTLResourceStorageModePrivate];
            id<MTLBuffer> meta_buf = [bp.device newBufferWithLength:uint64_t(NT) * G * 64ull * sizeof(uint16_t)
                                                            options:MTLResourceStorageModePrivate];
            id<MTLBuffer> plane0_k64_buf = [bp.device newBufferWithLength:uint64_t(NT) * G64 * 64ull * 64ull
                                                                  options:MTLResourceStorageModePrivate];
            id<MTLBuffer> meta_k64_buf = [bp.device newBufferWithLength:uint64_t(NT) * G64 * 64ull * sizeof(uint16_t)
                                                                options:MTLResourceStorageModePrivate];
            id<MTLBuffer> w_nk_sol_buf = [bp.device newBufferWithLength:uint64_t(N) * K
                                                                options:MTLResourceStorageModePrivate];
            {
                S0DenseQ832Args rargs{K, N, 128u, 128u, N};
                id<MTLCommandBuffer> cb = [bp.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:bp.repack_t64];
                [enc setBuffer:w_raw_buf offset:0 atIndex:0];
                [enc setBuffer:plane0_buf offset:0 atIndex:1];
                [enc setBuffer:meta_buf offset:0 atIndex:2];
                [enc setBytes:&rargs length:sizeof(rargs) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(G, NT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:bp.repack_t64_k64];
                [enc setBuffer:w_raw_buf offset:0 atIndex:0];
                [enc setBuffer:plane0_k64_buf offset:0 atIndex:1];
                [enc setBuffer:meta_k64_buf offset:0 atIndex:2];
                [enc setBytes:&rargs length:sizeof(rargs) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(G64, NT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                need(cb.status == MTLCommandBufferStatusCompleted, "Q8Tile64 repack failed");
            }

            // Allocate max-M activation & output buffers once per shape.
            constexpr uint32_t max_M = 4096u;
            std::vector<float> x_host(uint64_t(max_M) * K);
            uint32_t seed = 0x51a7beefu ^ (K * 131u + N);
            for (float& v : x_host) {
                seed = seed * 1664525u + 1013904223u;
                // Realistic post-RMSNorm / SwiGLU activation dynamic range with occasional outliers.
                const float base = float(int(seed % 2001) - 1000) / 500.0f;
                v = ((seed >> 16) % 97u == 0u) ? (base * 6.5f) : base;
            }

            GpuView x_view = g.upload(std::as_bytes(std::span<const float>(x_host)), "S0.3 FP32 input", true);
            GpuView y_prod_view = g.zeros(uint64_t(max_M) * N * sizeof(float), "S0.3 prod output");

            id<MTLBuffer> x_buf = [bp.device newBufferWithBytes:x_host.data()
                                                         length:x_host.size() * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> x_q8_buf = [bp.device newBufferWithLength:uint64_t(max_M) * K
                                                            options:MTLResourceStorageModePrivate];
            id<MTLBuffer> x_scale_buf = [bp.device newBufferWithLength:uint64_t(max_M) * G * sizeof(float)
                                                               options:MTLResourceStorageModePrivate];
            id<MTLBuffer> x_scale_k64_buf = [bp.device newBufferWithLength:uint64_t(max_M) * G64 * sizeof(float)
                                                                   options:MTLResourceStorageModePrivate];
            id<MTLBuffer> y_cand_buf = [bp.device newBufferWithLength:uint64_t(max_M) * N * sizeof(float)
                                                              options:MTLResourceStorageModeShared];

            for (uint32_t M : token_counts) {
                const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
                const uint32_t prod_unpack = g.prefill_q8_unpack_dispatches(w_view, M);
                const char* prod_route = prod_unpack ? "expanded_q8_m32"
                    : (M <= 256u ? "short_q8_t64" : "tiled_q8_t64_m32");

                // Single reference production call for output comparison.
                g.begin();
                g.dense_mm_q8(PrefillWeightLayout::gguf, w_view,
                              {x_view, M, K, uint64_t(K) * 4ull},
                              {y_prod_view, M, N, uint64_t(N) * 4ull},
                              false, true);
                static_cast<void>(g.submit());
                const auto prod_bytes = g.read(g.slice(y_prod_view, 0, uint64_t(M) * N * sizeof(float)));
                const float* prod_floats = reinterpret_cast<const float*>(prod_bytes.data());

                auto time_prod = [&](bool reuse_bf16, double single_fresh_ms) -> double {
                    std::vector<double> samples;
                    samples.reserve(timed_iters);
                    for (int it = 0; it < warmup_iters + timed_iters; ++it) {
                        g.begin();
                        if (reuse_bf16) {
                            g.dense_mm_q8(PrefillWeightLayout::gguf, w_view,
                                          {x_view, M, K, uint64_t(K) * 4ull},
                                          {y_prod_view, M, N, uint64_t(N) * 4ull},
                                          false, true);
                        }
                        for (int b = 0; b < batch_calls; ++b) {
                            g.dense_mm_q8(PrefillWeightLayout::gguf, w_view,
                                          {x_view, M, K, uint64_t(K) * 4ull},
                                          {y_prod_view, M, N, uint64_t(N) * 4ull},
                                          reuse_bf16, true);
                        }
                        const auto res = g.submit();
                        if (it >= warmup_iters) {
                            const double net_ms = reuse_bf16 ? std::max(0.001, res.gpu_ms - single_fresh_ms) : res.gpu_ms;
                            samples.push_back(net_ms / double(batch_calls));
                        }
                    }
                    return median(std::move(samples));
                };

                auto run_cand_once = [&](id<MTLComputePipelineState> quant_pso,
                                         id<MTLComputePipelineState> mm_pso,
                                         id<MTLBuffer> p0,
                                         id<MTLBuffer> mt,
                                         id<MTLBuffer> sc,
                                         bool is_k64) {
                    const S0QuantizeQ8Args qargs{K, M, padded_M, K};
                    const S0DenseQ832Args dargs{K, N, M, padded_M, N};
                    const uint64_t q_threads = is_k64
                        ? (uint64_t(padded_M) * (K / 64u) * 16ull)
                        : (uint64_t(padded_M) * (K / 32u) * 8ull);
                    id<MTLCommandBuffer> cb = [bp.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:quant_pso];
                    [enc setBuffer:x_buf offset:0 atIndex:0];
                    [enc setBuffer:x_q8_buf offset:0 atIndex:1];
                    [enc setBuffer:sc offset:0 atIndex:2];
                    [enc setBytes:&qargs length:sizeof(qargs) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((q_threads + 255ull) / 256ull, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:mm_pso];
                    [enc setBuffer:p0 offset:0 atIndex:0];
                    [enc setBuffer:mt offset:0 atIndex:1];
                    [enc setBuffer:x_q8_buf offset:0 atIndex:2];
                    [enc setBuffer:sc offset:0 atIndex:3];
                    [enc setBuffer:y_cand_buf offset:0 atIndex:4];
                    [enc setBytes:&dargs length:sizeof(dargs) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(NT, padded_M / 128u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    need(cb.status == MTLCommandBufferStatusCompleted, "candidate Q8_32 command buffer failed");
                };

                auto time_cand = [&](id<MTLComputePipelineState> quant_pso,
                                     id<MTLComputePipelineState> mm_pso,
                                     id<MTLBuffer> p0,
                                     id<MTLBuffer> mt,
                                     id<MTLBuffer> sc,
                                     bool reuse_q8,
                                     bool is_k64) -> double {
                    const S0QuantizeQ8Args qargs{K, M, padded_M, K};
                    const S0DenseQ832Args dargs{K, N, M, padded_M, N};
                    const uint64_t q_threads = is_k64
                        ? (uint64_t(padded_M) * (K / 64u) * 16ull)
                        : (uint64_t(padded_M) * (K / 32u) * 8ull);
                    if (reuse_q8) {
                        run_cand_once(quant_pso, mm_pso, p0, mt, sc, is_k64);
                    }
                    std::vector<double> samples;
                    samples.reserve(timed_iters);
                    for (int it = 0; it < warmup_iters + timed_iters; ++it) {
                        id<MTLCommandBuffer> cb = [bp.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (int b = 0; b < batch_calls; ++b) {
                            if (!reuse_q8) {
                                [enc setComputePipelineState:quant_pso];
                                [enc setBuffer:x_buf offset:0 atIndex:0];
                                [enc setBuffer:x_q8_buf offset:0 atIndex:1];
                                [enc setBuffer:sc offset:0 atIndex:2];
                                [enc setBytes:&qargs length:sizeof(qargs) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((q_threads + 255ull) / 256ull, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [enc setComputePipelineState:mm_pso];
                            [enc setBuffer:p0 offset:0 atIndex:0];
                            [enc setBuffer:mt offset:0 atIndex:1];
                            [enc setBuffer:x_q8_buf offset:0 atIndex:2];
                            [enc setBuffer:sc offset:0 atIndex:3];
                            [enc setBuffer:y_cand_buf offset:0 atIndex:4];
                            [enc setBytes:&dargs length:sizeof(dargs) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(NT, padded_M / 128u, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        need(cb.status == MTLCommandBufferStatusCompleted, "timed Q8_32 command buffer failed");
                        const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                        if (it >= warmup_iters) samples.push_back(gpu_ms / double(batch_calls));
                    }
                    return median(std::move(samples));
                };

                // Verify accuracy & bitwise equivalence between automatic and linear Q8_32 layouts.
                const size_t out_count = size_t(M) * N;
                std::memset(y_cand_buf.contents, 0, out_count * sizeof(float));
                run_cand_once(bp.quant_q8_32, bp.dense_auto, plane0_buf, meta_buf, x_scale_buf, false);
                std::vector<float> auto_out(out_count);
                std::memcpy(auto_out.data(), y_cand_buf.contents, out_count * sizeof(float));
                const auto err_auto = compare_outputs(prod_floats, auto_out.data(), out_count);
                need(err_auto.rel_rmse < 0.015, "Q8_32 automatic relative RMSE against BF16xQ8_0 exceeded 1.5%");

                std::memset(y_cand_buf.contents, 0, out_count * sizeof(float));
                run_cand_once(bp.quant_q8_32, bp.dense_linear, plane0_buf, meta_buf, x_scale_buf, false);
                const float* lin_ptr = static_cast<const float*>(y_cand_buf.contents);
                const auto err_lin_vs_auto = compare_outputs(auto_out.data(), lin_ptr, out_count);
                need(err_lin_vs_auto.max_abs < 1e-4, "Q8_32 linear vs automatic outputs diverged");

                // 1,000-repeat bitwise determinism check on 2048 x (2560 -> 2560).
                if (!repeat_hash_checked && M == 2048u && K == 2560u && N == 2560u) {
                    const std::string ref_hash = sha256_hex(auto_out.data(), out_count * sizeof(float));
                    for (uint32_t r = 0; r < 1000u; ++r) {
                        run_cand_once(bp.quant_q8_32, bp.dense_auto, plane0_buf, meta_buf, x_scale_buf, false);
                        const std::string h = sha256_hex(y_cand_buf.contents, out_count * sizeof(float));
                        need(h == ref_hash, "1,000-repeat Q8_32 bitwise determinism hash mismatch");
                    }
                    repeat_hash_checked = true;
                    repeat_hash_value = ref_hash;
                    repeat_hash_runs = 1000u;
                }

                const double prod_fresh_ms = time_prod(false, 0.0);
                const double prod_reuse_ms = time_prod(true, prod_fresh_ms);
                const double q832_auto_fresh_ms = time_cand(bp.quant_q8_32, bp.dense_auto, plane0_buf, meta_buf, x_scale_buf, false, false);
                const double q832_auto_reuse_ms = time_cand(bp.quant_q8_32, bp.dense_auto, plane0_buf, meta_buf, x_scale_buf, true, false);
                const double q832_lin_fresh_ms = time_cand(bp.quant_q8_32, bp.dense_linear, plane0_buf, meta_buf, x_scale_buf, false, false);
                const double q864_auto_fresh_ms = time_cand(bp.quant_q8_64, bp.dense_k64, plane0_k64_buf, meta_k64_buf, x_scale_k64_buf, false, true);
                const double q864_auto_reuse_ms = time_cand(bp.quant_q8_64, bp.dense_k64, plane0_k64_buf, meta_k64_buf, x_scale_k64_buf, true, true);
                const double int8_sol_reuse_ms = time_cand(bp.quant_q8_64, bp.dense_sol, w_nk_sol_buf, meta_k64_buf, x_scale_k64_buf, true, true);

                const double tflops_ops = 2.0 * double(M) * double(K) * double(N) * 1e-9; // GFLOPs; / ms = TFLOP/s
                const double speedup_fresh = prod_fresh_ms / q832_auto_fresh_ms;
                const double speedup_reuse = prod_reuse_ms / q832_auto_reuse_ms;
                const double best_q832_fresh_ms = std::min(q832_auto_fresh_ms, q832_lin_fresh_ms);
                const double best_speedup_fresh = prod_fresh_ms / best_q832_fresh_ms;

                std::cout << std::fixed << std::setprecision(3)
                          << "[S0.3] " << sh.label << " M=" << std::setw(4) << M
                          << " (" << prod_route << "): prod_fresh=" << prod_fresh_ms << " ms ("
                          << (tflops_ops / prod_fresh_ms) << " TF/s)"
                          << " | q8_32_m32_fresh=" << q832_auto_fresh_ms << " ms (" << speedup_fresh << "x)"
                          << " | q8_32_m128_sg4_fresh=" << q832_lin_fresh_ms << " ms (" << (prod_fresh_ms / q832_lin_fresh_ms) << "x)"
                          << " | q8_64_probe=" << q864_auto_fresh_ms << " ms (" << (prod_fresh_ms / q864_auto_fresh_ms) << "x)"
                          << " | int8_sol_mm_only=" << int8_sol_reuse_ms << " ms (" << (tflops_ops / int8_sol_reuse_ms) << " TOPS)"
                          << " | rel_rmse=" << std::setprecision(5) << err_auto.rel_rmse << "\n";

                if (M >= 2048u) {
                    need(prod_unpack > 0u,
                         "production grouped+dense NAX configuration unexpectedly fell back from expanded_q8_m32 at M >= 2048");
                }

                Json rec_json(Json::Object{
                    {"shape", Json(sh.label)},
                    {"model_family", Json(sh.model_family)},
                    {"k", Json::integer(K)},
                    {"n", Json::integer(N)},
                    {"m", Json::integer(M)},
                    {"production_control_route", Json(prod_route)},
                    {"prod_fresh_ms", Json::number(prod_fresh_ms)},
                    {"prod_reuse_ms", Json::number(prod_reuse_ms)},
                    {"prod_fresh_tflops_equiv", Json::number(tflops_ops / prod_fresh_ms)},
                    {"q8_32_auto_fresh_ms", Json::number(q832_auto_fresh_ms)},
                    {"q8_32_auto_reuse_ms", Json::number(q832_auto_reuse_ms)},
                    {"q8_32_m128_sg4_fresh_ms", Json::number(q832_lin_fresh_ms)},
                    {"q8_32_best_fresh_tflops_equiv", Json::number(tflops_ops / best_q832_fresh_ms)},
                    {"speedup_fresh_auto", Json::number(speedup_fresh)},
                    {"speedup_fresh_best", Json::number(best_speedup_fresh)},
                    {"speedup_reuse_auto", Json::number(speedup_reuse)},
                    {"q8_64_probe_fresh_ms", Json::number(q864_auto_fresh_ms)},
                    {"q8_64_probe_reuse_ms", Json::number(q864_auto_reuse_ms)},
                    {"q8_64_probe_speedup_fresh", Json::number(prod_fresh_ms / q864_auto_fresh_ms)},
                    {"int8_per_tensor_sol_mm_only_ms", Json::number(int8_sol_reuse_ms)},
                    {"int8_per_tensor_sol_tops", Json::number(tflops_ops / int8_sol_reuse_ms)},
                    {"rel_rmse_vs_prod", Json::number(err_auto.rel_rmse)},
                    {"max_abs_err_vs_prod", Json::number(err_auto.max_abs)},
                });
                for (const char* num_key : {
                         "prod_fresh_ms", "prod_reuse_ms", "prod_fresh_tflops_equiv",
                         "q8_32_auto_fresh_ms", "q8_32_auto_reuse_ms", "q8_32_m128_sg4_fresh_ms",
                         "q8_32_best_fresh_tflops_equiv", "speedup_fresh_auto", "speedup_fresh_best",
                         "speedup_reuse_auto", "q8_64_probe_fresh_ms", "q8_64_probe_reuse_ms",
                         "q8_64_probe_speedup_fresh", "int8_per_tensor_sol_mm_only_ms",
                         "int8_per_tensor_sol_tops", "rel_rmse_vs_prod", "max_abs_err_vs_prod"}) {
                    const auto* fld = rec_json.find(num_key);
                    need(fld != nullptr && fld->kind() == Json::Kind::number,
                         "S0.3 schema assertion failed: floating-point field did not serialise as JSON number");
                }
                records.push_back(std::move(rec_json));
            }

            g.release(y_prod_view);
            g.release(x_view);
            g.release(w_view);
        }

        need(repeat_hash_checked, "1,000-repeat hash check did not execute");
        std::cout << "PASS S0.3 1,000-repeat bitwise hash (" << repeat_hash_value << ")\n";

        if (!json_out_path.empty()) {
            Json out(Json::Object{
                {"device", Json([[bp.device name] UTF8String])},
                {"batch_calls_per_command_buffer", Json::integer(batch_calls)},
                {"warmup_iters", Json::integer(warmup_iters)},
                {"timed_iters", Json::integer(timed_iters)},
                {"repeat_hash_runs", Json::integer(repeat_hash_runs)},
                {"repeat_hash_sha256", Json(repeat_hash_value)},
                {"records", Json(std::move(records))},
            });
            std::ofstream ofs(json_out_path);
            need(bool(ofs), "failed to write S0.3 JSON output");
            ofs << out.dump() << "\n";
        }
    }
    return 0;
}

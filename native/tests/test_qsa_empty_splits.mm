#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> scan,
           id<MTLComputePipelineState> reduce, uint32_t heads, uint32_t prefix) {
    constexpr uint32_t splits = 8, width = 256, stride = width + 2;
    const auto buffer = [&](size_t bytes) {
        auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("QSA split test allocation failed");
        return b;
    };
    const size_t elements = splits * heads * stride;
    auto queries = buffer(heads * width * sizeof(float));
    auto keys = buffer(prefix * 2 * width * sizeof(uint16_t));
    auto values = buffer(keys.length);
    auto ids = buffer(512 * sizeof(uint32_t));
    auto partials = buffer(elements * sizeof(float));
    auto output = buffer(queries.length);
    auto error = buffer(sizeof(uint32_t));
    // Zero scores and unit values give every active row a weighted mean of one.
    std::fill_n(static_cast<float*>(queries.contents), heads * width, 0.0f);
    std::fill_n(static_cast<uint16_t*>(keys.contents), prefix * 2 * width, 0);
    std::fill_n(static_cast<uint16_t*>(values.contents), prefix * 2 * width, 0x3f80u);
    std::fill_n(static_cast<uint32_t*>(ids.contents), 512, 0);
    std::fill_n(static_cast<float*>(partials.contents), elements, std::numeric_limits<float>::quiet_NaN());
    std::fill_n(static_cast<float*>(output.contents), heads * width, std::numeric_limits<float>::quiet_NaN());
    *static_cast<uint32_t*>(error.contents) = 0;
    const uint32_t args[]{1, prefix - 1, heads, 2, width, 512, heads * width, 512, 0};
    const uint32_t branches[18]{};
    auto command = [queue commandBuffer];
    auto enc = [command computeCommandEncoder];
    [enc setComputePipelineState:scan];
    [enc setBuffer:queries offset:0 atIndex:0];
    [enc setBuffer:keys offset:0 atIndex:1];
    [enc setBuffer:values offset:0 atIndex:2];
    [enc setBuffer:ids offset:0 atIndex:3];
    [enc setBuffer:partials offset:0 atIndex:4];
    [enc setBytes:args length:sizeof(args) atIndex:5];
    [enc setBytes:branches length:sizeof(branches) atIndex:6];
    [enc setBuffer:error offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(2, 1, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    const uint32_t reduction[]{1, heads, splits, heads * width};
    [enc setComputePipelineState:reduce];
    [enc setBuffer:partials offset:0 atIndex:0];
    [enc setBuffer:output offset:0 atIndex:1];
    [enc setBytes:reduction length:sizeof(reduction) atIndex:2];
    [enc setBuffer:partials offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted || *static_cast<uint32_t*>(error.contents))
        throw std::runtime_error("short split attention failed");
    const uint32_t tiles = (prefix + 31u) / 32u;
    for (uint32_t split = 0; split < splits; ++split) {
        if (tiles * split / splits != tiles * (split + 1u) / splits) continue;
        for (uint32_t h = 0; h < heads; ++h) {
            const auto* part = static_cast<float*>(partials.contents) + (split * heads + h) * stride;
            if (!std::all_of(part, part + width, [](float x) { return x == 0; }) ||
                part[width] != -std::numeric_limits<float>::infinity() || part[width + 1] != 0)
                throw std::runtime_error("empty split left stale partials");
        }
    }
    const auto* out = static_cast<float*>(output.contents);
    if (!std::all_of(out, out + heads * width, [](float x) { return std::abs(x - 1.0f) < 1e-5f; }))
        throw std::runtime_error("short split reduction differs from the expected mean");
}
}

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc != 2) return 2;
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyMetal4]) return 77;
        auto queue = [device newCommandQueue];
        auto path = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSError* error = nil;
        auto library = [device newLibraryWithURL:path error:&error];
        const auto pipeline = [&](NSString* name) {
            auto fn = [library newFunctionWithName:name];
            if (!fn) throw std::runtime_error("missing QSA kernel");
            auto state = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!state) throw std::runtime_error("QSA pipeline creation failed");
            return state;
        };
        try {
            auto scan = pipeline(@"nax_qsa_attention"), reduce = pipeline(@"nax_qsa_attention_reduce_splits");
            for (uint32_t heads : {16u, 24u}) for (uint32_t prefix : {1u, 32u, 33u, 224u, 225u})
                check(device, queue, scan, reduce, heads, prefix);
            std::cout << "Short QSA split checks passed for both models\n";
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}

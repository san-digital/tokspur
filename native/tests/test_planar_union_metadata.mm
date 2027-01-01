#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint32_t poison = 0xbaadf00d;
using Metadata = std::array<uint32_t, 2320>;
struct Shape {
    uint32_t experts, selected, tokens, hidden, channels;
    uint32_t reserved[3]{};
};

#if defined(TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS) && TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS
constexpr uint32_t gate_tile = 4, down_tile = 8;
#else
constexpr uint32_t gate_tile = 8, down_tile = 16;
#endif

// Independent row-major reference. New records appear on first use, including
// a later use of an expert whose previous record reached capacity.
Metadata reference(Shape s, const std::vector<uint32_t>& ids, bool valid) {
    Metadata meta;
    meta.fill(poison);
    std::fill_n(meta.begin(), 8, 0u);
    if (!valid) return meta;
    uint32_t records = 0;
    const uint32_t capacity = s.tokens <= 4 ? 4 : 8;
    for (uint32_t flat = 0; flat < s.tokens * s.selected; ++flat) {
        uint32_t slot = 0;
        while (slot < records && (meta[8 + slot] != ids[flat] || meta[136 + slot] == capacity)) ++slot;
        if (slot == records) {
            ++records;
            meta[8 + slot] = ids[flat];
            meta[136 + slot] = 0;
            std::fill_n(meta.begin() + 264 + 8 * slot, 8, flat / s.selected);
            std::fill_n(meta.begin() + 1288 + 8 * slot, 8, flat);
        }
        const uint32_t offset = 8 * slot + meta[136 + slot]++;
        meta[264 + offset] = flat / s.selected;
        meta[1288 + offset] = flat;
    }
    const std::array<uint32_t, 8> header{
        (s.hidden + gate_tile - 1) / gate_tile, records, 1,
        (s.channels + down_tile - 1) / down_tile, records, 1, records, 0
    };
    std::copy(header.begin(), header.end(), meta.begin());
    return meta;
}

struct Fixture {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    id<MTLComputePipelineState> kernel;
    size_t checks = 0;

    explicit Fixture(const char* path) {
        NSError* error = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&error];
        auto function = [library newFunctionWithName:@"planar_moe_build_union_m8"];
        if (!function || !queue) throw std::runtime_error("planar union kernel or queue unavailable");
        kernel = [device newComputePipelineStateWithFunction:function error:&error];
        if (!kernel || kernel.threadExecutionWidth != 32) throw std::runtime_error("expected SIMD32 union kernel");
    }

    void check_consumer(uint32_t tokens, bool gate, uint32_t encoding) {
        const uint32_t limit = tokens == 16 ? 256 : 128;
        auto name = [NSString stringWithFormat:@"planar_moe_%@_m%u", gate ? @"gate_up_swiglu" : @"down", tokens];
        auto constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&encoding type:MTLDataTypeUInt atIndex:0];
        NSError* error = nil;
        auto function = [library newFunctionWithName:name constantValues:constants error:&error];
        if (!function) throw std::runtime_error("planar union consumer unavailable");
        auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || pipeline.threadExecutionWidth != 32) throw std::runtime_error("expected SIMD32 consumer");
        struct Args {
            uint32_t columns, rows, experts, selected, tokens, use_union, reserved0, reserved1;
            uint64_t bytes, qs, qh, sm, dm, input_stride, output_stride;
        };
        static_assert(sizeof(Args) == 88);
        const Args args{256, 4, 256, 16, tokens, 1, 0, 0, 4096, 0, 1024, 2048, 3072, 1024, 16};
        const uint32_t live = tokens * args.selected, output_words = live * 4 + 8;
        auto zeros = [device newBufferWithLength:args.experts * args.bytes options:MTLResourceStorageModeShared];
        auto output = [device newBufferWithLength:output_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        auto metadata = [device newBufferWithLength:(8 + 18 * limit) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        auto flag = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!zeros || !output || !metadata || !flag) throw std::runtime_error("consumer buffers unavailable");
        auto* words = static_cast<uint32_t*>(metadata.contents);
        auto* bits = static_cast<uint32_t*>(flag.contents);
        auto* result = static_cast<uint32_t*>(output.contents);
        // The maximal distinct shape reaches the last legal M8 and M16 record. Dispatch one surplus group too.
        for (uint32_t u = 0; u < live; ++u) {
            words[8 + u] = u;
            words[8 + limit + u] = 1;
            words[8 + 2 * limit + 8 * u] = u / args.selected;
            words[8 + 10 * limit + 8 * u] = u;
        }
        const auto submit = [&](uint32_t count, uint32_t size, bool invalid) {
            words[6] = count;
            words[8 + limit] = size;
            words[8 + limit + 1] = count == live ? 1 : UINT32_MAX;
            *bits = 8;
            std::fill_n(result, output_words, poison);
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            const NSUInteger dest = gate ? 3 : 2;
            for (NSUInteger i = 0; i < dest; ++i) [encoder setBuffer:zeros offset:0 atIndex:i];
            [encoder setBuffer:output offset:0 atIndex:dest];
            [encoder setBuffer:metadata offset:0 atIndex:dest + 1];
            [encoder setBytes:&args length:sizeof(args) atIndex:dest + 2];
            [encoder setBuffer:flag offset:0 atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(1, count == live ? live + 1 : 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted || *bits != (invalid ? 12u : 8u)) {
                std::cerr << name.UTF8String << " count " << count << " flags " << *bits << '\n';
                throw std::runtime_error("union consumer sticky error differs");
            }
            for (uint32_t i = 0; i < output_words; ++i)
                if (result[i] != (!invalid && i < 4 * count ? 0u : poison)) throw std::runtime_error("unexpected union consumer output");
            ++checks;
        };
        for (uint32_t count : {1u, 0u, live, limit + 1u, UINT32_MAX})
            submit(count, 1, count > limit);
        // At M4 the layout has room for more records than there are routes.
        if (live < limit) submit(live + 1, 1, true);
        const uint32_t capacity = tokens == 8 ? 8 : 4;
        for (uint32_t k = 1; k < std::min(8u, capacity + 1); ++k)
            words[8 + 10 * limit + k] = k;
        submit(1, capacity + 1, true);
    }

    void check(Shape s, const std::vector<uint32_t>& ids, bool valid = true) {
        @autoreleasepool {
            auto input = [device newBufferWithBytes:ids.data() length:ids.size() * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
            auto meta = [device newBufferWithLength:sizeof(Metadata) options:MTLResourceStorageModeShared];
            const uint32_t initial_error = 8;
            auto flag = [device newBufferWithBytes:&initial_error length:sizeof(initial_error)
                                     options:MTLResourceStorageModeShared];
            if (!input || !meta || !flag) throw std::runtime_error("planar union test buffers unavailable");
            auto* words = static_cast<uint32_t*>(meta.contents);
            std::fill_n(words, Metadata{}.size(), poison);
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:kernel];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder setBuffer:meta offset:0 atIndex:1];
            [encoder setBytes:&s length:sizeof(s) atIndex:2];
            [encoder setBuffer:flag offset:0 atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            auto expected = reference(s, ids, valid);
            if (command.status != MTLCommandBufferStatusCompleted ||
                *static_cast<uint32_t*>(flag.contents) != (valid ? initial_error : initial_error | 4u) ||
                !std::equal(expected.begin(), expected.end(), words)) {
                std::cerr << "case " << checks << " failed for " << s.tokens << " rows, " << s.selected << " selected\n";
                throw std::runtime_error("ordered planar union metadata or sticky error differs");
            }
            ++checks;
        }
    }
};
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        try {
            Fixture fixture(argv[1]);
            for (uint32_t tokens : {4u, 8u, 16u}) {
                for (uint32_t encoding : {12u, 13u}) fixture.check_consumer(tokens, true, encoding);
                for (uint32_t encoding : {7u, 8u}) fixture.check_consumer(tokens, false, encoding);
            }
            std::mt19937 rng(1729);
            for (uint32_t tokens = 1; tokens <= 8; ++tokens) {
                for (uint32_t selected = 1; selected <= 16; ++selected) {
                    Shape s{512, selected, tokens, 639, 2559};
                    std::vector<uint32_t> ids(tokens * selected, 511);
                    fixture.check(s, ids); // Overflow from repeated occurrences within one token.
                    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<uint32_t>((511 - i) % 512);
                    fixture.check(s, ids); // Unique records across SIMD block boundaries.
                    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i % 3 ? static_cast<uint32_t>(rng() % 7) : 511;
                    fixture.check(s, ids); // Interleaved new, partial and full records.
                    ids.back() = s.experts;
                    fixture.check(s, ids, false);
                }
            }
            fixture.check({3, 1, 1, 640, 2560}, {0}, false);
            fixture.check({2, 3, 1, 640, 2560}, {0, 1, 0}, false);
            std::cout << fixture.checks << " ordered planar union metadata cases passed\n";
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}

#include "tokspur/shared_prefix_eviction.hpp"
#include <array>
#include <iostream>
#include <random>

using namespace tokspur;

void steps(uint32_t pos, uint32_t maximum, std::mt19937& rng) {
    const uint32_t rows = std::array{0u, 1u, 92u, 512u, 1116u, 2048u, 4096u}[rng() % 7];
    const uint32_t window = std::array{0u, 512u, 2048u, 4096u}[rng() % 4];
    const uint32_t remaining = rows + (rng() % 2 ? 0 : 512);
    const uint32_t last = pos > 4096 ? pos - rng() % 4097 : rng() % 4097;
    const bool shutdown = rng() % 2;
    std::cout << "0 " << pos << ' ' << rows << ' ' << remaining << ' ' << maximum << ' ' << window << ' ' << last << ' ' << shutdown
              << ' ' << is_sqrt_checkpoint_milestone(pos) << ' ' << next_ssd_milestone(pos, maximum)
              << ' ' << sqrt_milestone_window_target(pos, pos + rows, maximum, window) << ' ' << clamp_chunk_to_ssd_milestone(pos, rows, remaining)
              << ' ' << ssd_turn_due(pos, last, shutdown) << ' ' << superseded_ssd_leaf(last, pos, shutdown)
              << ' ' << should_spill_ssd_tail(pos, last) << '\n';
}

int main() {
    std::ios::sync_with_stdio(false);
    std::mt19937 rng(354);
    for (uint32_t pos = 0; pos <= 131072; ++pos) steps(pos, 131072, rng);
    for (unsigned trial = 0; trial < 8192; ++trial) steps(rng() % 1048577, 1048576, rng);
    for (unsigned trial = 0; trial < 4096; ++trial) {
        std::array<uint32_t, 16> pos{};
        std::array<uint64_t, 16> epochs{};
        const auto n = 1 + rng() % pos.size();
        std::cout << "1 " << n;
        for (size_t i = 0; i < n; ++i) {
            pos[i] = (i ? pos[i-1] : 0) + 512 * (1 + rng() % 3);
            std::cout << ' ' << pos[i];
        }
        for (size_t i = 0; i < n; ++i) {
            epochs[i] = rng() % 4;
            std::cout << ' ' << epochs[i];
        }
        std::cout << ' ' << sqrt_thinning_victim(std::span(pos).first(n), std::span(epochs).first(n)) << '\n';
    }
    constexpr uint64_t values[]{0, 1, 2, 3, 4096, UINT64_MAX / 2, UINT64_MAX / 2 + 1, UINT64_MAX - 1, UINT64_MAX};
    for (auto a : values) for (auto b : values) for (auto c : values) {
        std::cout << "2 " << a << ' ' << b << ' ' << c << ' ' << ssd_lineage_limit(a,b,c) << '\n';
        for (auto d : values)
            std::cout << "3 " << a << ' ' << b << ' ' << c << ' ' << d << ' ' << ssd_packet_aligned(a,b,c,d) << '\n';
    }
    return std::cout.flush() ? 0 : 1;
}

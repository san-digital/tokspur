#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tokspur::fresh_turns {
inline constexpr std::array<uint32_t, 10> qwen{2, 4, 6, 9, 15, 21, 27, 33, 39, 40};
inline constexpr std::array<uint32_t, 11> flash{5, 10, 15, 20, 25, 30, 35, 39, 43, 47, 48};

constexpr std::span<const uint32_t> ends(size_t layers) {
    if (layers == 40) return qwen;
    if (layers == 48) return flash;
    return {};
}

constexpr bool eligible(size_t layers, size_t rows, size_t groups) {
    return groups > 6 && groups == ends(layers).size() && rows == 2048;
}

// A peer can overwrite a fused normalisation before the next turn starts.
constexpr bool boundary(size_t layers, size_t next) {
    const auto cuts = ends(layers);
    return next < layers && std::find(cuts.begin(), cuts.end(), next) != cuts.end();
}
}

// SPDX-License-Identifier: Apache-2.0
#pragma once

// Cached runtime CPU capability and cluster-topology probe for Apple Silicon
// (M1-M5) with safe portable fallbacks on Linux and non-Apple hosts.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__unix__) || defined(__linux__)
#include <unistd.h>
#endif

namespace tokspur {

enum class CpuSimdBackend : uint8_t {
    auto_detect = 0,
    scalar = 1,
    neon = 2,
    sme2 = 3,
};

struct CpuFeatures {
    bool has_neon = false;
    bool has_dotprod = false;
    bool has_bf16 = false;
    bool has_i8mm = false;
    bool has_sme = false;
    bool has_sme2 = false;
    bool has_accelerate_amx = false;

    uint32_t logical_cpus = 0;
    uint32_t physical_cpus = 0;
    uint32_t nperflevels = 0;

    uint32_t perflevel0_physical_cpus = 0;
    uint32_t perflevel0_logical_cpus = 0;
    std::array<char, 32> perflevel0_name{};

    uint32_t perflevel1_physical_cpus = 0;
    uint32_t perflevel1_logical_cpus = 0;
    std::array<char, 32> perflevel1_name{};

    [[nodiscard]] std::string_view primary_cluster_name() const noexcept {
        return std::string_view(perflevel0_name.data(), ::strnlen(perflevel0_name.data(), perflevel0_name.size()));
    }
    [[nodiscard]] std::string_view secondary_cluster_name() const noexcept {
        return std::string_view(perflevel1_name.data(), ::strnlen(perflevel1_name.data(), perflevel1_name.size()));
    }
};

namespace detail {

#if defined(__APPLE__)
inline bool sysctl_bool_flag(const char* key) noexcept {
    int32_t val = 0;
    size_t sz = sizeof(val);
    if (::sysctlbyname(key, &val, &sz, nullptr, 0) == 0 && sz == sizeof(val)) {
        return val != 0;
    }
    return false;
}

inline uint32_t sysctl_u32_value(const char* key) noexcept {
    int32_t val = 0;
    size_t sz = sizeof(val);
    if (::sysctlbyname(key, &val, &sz, nullptr, 0) == 0 && sz == sizeof(val) && val > 0) {
        return static_cast<uint32_t>(val);
    }
    return 0;
}

inline void sysctl_short_string(const char* key, std::array<char, 32>& out) noexcept {
    out.fill('\0');
    char buf[64]{};
    size_t sz = sizeof(buf) - 1;
    if (::sysctlbyname(key, buf, &sz, nullptr, 0) == 0 && sz > 0) {
        const size_t n = ::strnlen(buf, out.size() - 1);
        std::memcpy(out.data(), buf, n);
        out[n] = '\0';
    }
}
#endif

[[nodiscard]] inline CpuFeatures probe_cpu_features() noexcept {
    CpuFeatures f{};
#if defined(__aarch64__)
    f.has_neon = true;
#endif
#if defined(__APPLE__)
    f.has_dotprod = sysctl_bool_flag("hw.optional.arm.FEAT_DotProd");
    f.has_bf16 = sysctl_bool_flag("hw.optional.arm.FEAT_BF16");
    f.has_i8mm = sysctl_bool_flag("hw.optional.arm.FEAT_I8MM");
    f.has_sme = sysctl_bool_flag("hw.optional.arm.FEAT_SME");
    f.has_sme2 = sysctl_bool_flag("hw.optional.arm.FEAT_SME2");
#if defined(__aarch64__)
    f.has_accelerate_amx = true;
#endif
    f.logical_cpus = sysctl_u32_value("hw.logicalcpu");
    f.physical_cpus = sysctl_u32_value("hw.physicalcpu");
    f.nperflevels = sysctl_u32_value("hw.nperflevels");
    if (f.nperflevels >= 1) {
        f.perflevel0_physical_cpus = sysctl_u32_value("hw.perflevel0.physicalcpu");
        f.perflevel0_logical_cpus = sysctl_u32_value("hw.perflevel0.logicalcpu");
        sysctl_short_string("hw.perflevel0.name", f.perflevel0_name);
    }
    if (f.nperflevels >= 2) {
        f.perflevel1_physical_cpus = sysctl_u32_value("hw.perflevel1.physicalcpu");
        f.perflevel1_logical_cpus = sysctl_u32_value("hw.perflevel1.logicalcpu");
        sysctl_short_string("hw.perflevel1.name", f.perflevel1_name);
    }
#elif defined(__unix__) || defined(__linux__)
    const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 0 && online <= 4096) {
        f.logical_cpus = static_cast<uint32_t>(online);
        f.physical_cpus = static_cast<uint32_t>(online);
        f.nperflevels = 1;
        f.perflevel0_logical_cpus = static_cast<uint32_t>(online);
        f.perflevel0_physical_cpus = static_cast<uint32_t>(online);
        std::memcpy(f.perflevel0_name.data(), "Primary", 7);
    }
#endif
    return f;
}

} // namespace detail

[[nodiscard]] inline const CpuFeatures& cpu_features() noexcept {
    static const CpuFeatures cached = detail::probe_cpu_features();
    return cached;
}

[[nodiscard]] inline bool cpu_has_sme2() noexcept {
#if defined(__aarch64__) && defined(__APPLE__)
    return cpu_features().has_sme2;
#else
    return false;
#endif
}

[[nodiscard]] inline bool cpu_has_i8mm() noexcept { return cpu_features().has_i8mm; }
[[nodiscard]] inline bool cpu_has_bf16() noexcept { return cpu_features().has_bf16; }
[[nodiscard]] inline bool cpu_has_dotprod() noexcept { return cpu_features().has_dotprod; }

} // namespace tokspur

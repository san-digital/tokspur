// SPDX-License-Identifier: Apache-2.0
#pragma once

// Verdict-separated silent-DVFS, V/F power-shift, CPU frequency-droop, and
// secondary-cluster-spill detector. Deliberately separated from raw
// `host_telemetry` collection so raw counter observations remain verdict-free.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tokspur {

struct DvfsGateConfig {
    uint32_t max_verify_rows_bucket = 32;
    uint32_t calibration_rounds_per_bucket = 4;
    uint32_t hysteresis_rounds = 2;

    double max_bandwidth_droop_fraction = 0.08;         // > 8% drop below bucket baseline GB/s
    double max_vf_power_shift_fraction = 0.12;          // > 12% shift in mJ/GB from bucket baseline
    double max_cpu_frequency_droop_fraction = 0.10;     // > 10% drop below bucket baseline primary GHz
    double max_secondary_cluster_spill_fraction = 0.15; // > 15% of active CPU time on secondary cluster
    uint64_t min_cpu_active_ns = 25'000;                // Minimum active CPU ns to score frequency/spill
};

struct DvfsRoundInput {
    uint32_t verify_rows = 1;
    int32_t thermal_state = 0; // 0 == nominal; silent DVFS can occur even when thermal_state == 0

    // Raw round measurements (used whenever the explicit derived overrides below are 0):
    uint64_t bytes_transferred = 0;
    double duration_ms = 0.0;
    uint64_t energy_nj = 0;
    uint64_t primary_cycles = 0;
    uint64_t user_primary_ns = 0;
    uint64_t system_primary_ns = 0;
    uint64_t user_secondary_ns = 0;
    uint64_t system_secondary_ns = 0;

    // Optional pre-computed metrics (if > 0, take precedence over raw fields):
    double achieved_gbps = 0.0;
    double energy_per_gb_mj = 0.0;
    double achieved_primary_ghz = 0.0;
    double secondary_cluster_fraction = -1.0; // < 0 means derive from *_ns fields
};

struct DvfsBucketBaseline {
    uint32_t verify_rows = 0;
    uint32_t observations = 0;
    bool calibrated = false;
    double achieved_gbps = 0.0;
    double energy_per_gb_mj = 0.0;
    double achieved_primary_ghz = 0.0;
};

struct DvfsVerdict {
    uint32_t verify_rows = 0;
    uint32_t bucket = 0;
    int32_t thermal_state = 0;
    bool bucket_calibrated = false;

    double achieved_gbps = 0.0;
    double baseline_gbps = 0.0;
    double energy_per_gb_mj = 0.0;
    double baseline_energy_per_gb_mj = 0.0;
    double achieved_primary_ghz = 0.0;
    double baseline_primary_ghz = 0.0;
    double secondary_cluster_fraction = 0.0;

    // Instantaneous (1-round) threshold crossings:
    bool raw_bandwidth_droop = false;
    bool raw_vf_power_shift = false;
    bool raw_cpu_frequency_droop = false;
    bool raw_secondary_cluster_spill = false;

    // Hysteresis-latched verdicts (default 2 consecutive rounds to set / clear):
    bool bandwidth_droop = false;
    bool vf_power_shift = false;
    bool cpu_frequency_droop = false;
    bool secondary_cluster_spill = false;

    [[nodiscard]] constexpr bool degraded() const noexcept {
        return bandwidth_droop || vf_power_shift || cpu_frequency_droop || secondary_cluster_spill;
    }

    [[nodiscard]] constexpr bool silent_dvfs() const noexcept {
        return degraded() && (thermal_state == 0);
    }
};

class DvfsGate {
public:
    explicit DvfsGate(DvfsGateConfig config = {})
        : config_(sanitise_config(config)),
          buckets_(size_t(config_.max_verify_rows_bucket) + 1u) {
        for (uint32_t b = 0; b <= config_.max_verify_rows_bucket; ++b) {
            buckets_[b].baseline.verify_rows = b;
        }
    }

    [[nodiscard]] const DvfsGateConfig& config() const noexcept { return config_; }

    void reset() noexcept {
        for (uint32_t b = 0; b <= config_.max_verify_rows_bucket; ++b) {
            auto& st = buckets_[b];
            st.baseline = DvfsBucketBaseline{b, 0, false, 0.0, 0.0, 0.0};
            st.gbps_samples.clear();
            st.energy_samples.clear();
            st.ghz_samples.clear();
        }
        bw_hyst_ = {};
        vf_hyst_ = {};
        cpu_hyst_ = {};
        spill_hyst_ = {};
    }

    [[nodiscard]] DvfsBucketBaseline bucket_baseline(uint32_t verify_rows) const noexcept {
        const uint32_t idx = clamp_bucket(verify_rows);
        return buckets_[idx].baseline;
    }

    [[nodiscard]] DvfsVerdict observe(const DvfsRoundInput& in) {
        const uint32_t bucket_idx = clamp_bucket(in.verify_rows);
        auto& bucket = buckets_[bucket_idx];

        const double gbps = derive_gbps(in);
        const double mj_per_gb = derive_energy_per_gb_mj(in);
        const double primary_ghz = derive_primary_ghz(in);
        const double spill_frac = derive_secondary_spill(in);

        DvfsVerdict out{};
        out.verify_rows = in.verify_rows;
        out.bucket = bucket_idx;
        out.thermal_state = in.thermal_state;
        out.achieved_gbps = gbps;
        out.energy_per_gb_mj = mj_per_gb;
        out.achieved_primary_ghz = primary_ghz;
        out.secondary_cluster_fraction = spill_frac;

        if (!bucket.baseline.calibrated) {
            if (gbps > 0.0) bucket.gbps_samples.push_back(gbps);
            if (mj_per_gb > 0.0) bucket.energy_samples.push_back(mj_per_gb);
            if (primary_ghz > 0.0) bucket.ghz_samples.push_back(primary_ghz);
            ++bucket.baseline.observations;

            if (bucket.baseline.observations >= config_.calibration_rounds_per_bucket) {
                bucket.baseline.achieved_gbps = median_of(bucket.gbps_samples);
                bucket.baseline.energy_per_gb_mj = median_of(bucket.energy_samples);
                bucket.baseline.achieved_primary_ghz = median_of(bucket.ghz_samples);
                bucket.baseline.calibrated = true;
            }

            out.bucket_calibrated = bucket.baseline.calibrated;
            out.baseline_gbps = bucket.baseline.achieved_gbps;
            out.baseline_energy_per_gb_mj = bucket.baseline.energy_per_gb_mj;
            out.baseline_primary_ghz = bucket.baseline.achieved_primary_ghz;
            out.bandwidth_droop = bw_hyst_.latched;
            out.vf_power_shift = vf_hyst_.latched;
            out.cpu_frequency_droop = cpu_hyst_.latched;
            out.secondary_cluster_spill = spill_hyst_.latched;
            return out;
        }

        ++bucket.baseline.observations;
        out.bucket_calibrated = true;
        out.baseline_gbps = bucket.baseline.achieved_gbps;
        out.baseline_energy_per_gb_mj = bucket.baseline.energy_per_gb_mj;
        out.baseline_primary_ghz = bucket.baseline.achieved_primary_ghz;

        if (out.baseline_gbps > 0.0 && gbps > 0.0) {
            out.raw_bandwidth_droop =
                gbps < out.baseline_gbps * (1.0 - config_.max_bandwidth_droop_fraction);
            out.bandwidth_droop = bw_hyst_.step(out.raw_bandwidth_droop, config_.hysteresis_rounds);
        } else {
            out.bandwidth_droop = bw_hyst_.latched;
        }

        if (out.baseline_energy_per_gb_mj > 0.0 && mj_per_gb > 0.0) {
            out.raw_vf_power_shift =
                std::fabs(mj_per_gb - out.baseline_energy_per_gb_mj) >
                out.baseline_energy_per_gb_mj * config_.max_vf_power_shift_fraction;
            out.vf_power_shift = vf_hyst_.step(out.raw_vf_power_shift, config_.hysteresis_rounds);
        } else {
            out.vf_power_shift = vf_hyst_.latched;
        }

        if (out.baseline_primary_ghz > 0.0 && primary_ghz > 0.0) {
            out.raw_cpu_frequency_droop =
                primary_ghz < out.baseline_primary_ghz * (1.0 - config_.max_cpu_frequency_droop_fraction);
            out.cpu_frequency_droop = cpu_hyst_.step(out.raw_cpu_frequency_droop, config_.hysteresis_rounds);
        } else {
            out.cpu_frequency_droop = cpu_hyst_.latched;
        }

        if (spill_frac >= 0.0) {
            out.raw_secondary_cluster_spill =
                spill_frac > config_.max_secondary_cluster_spill_fraction;
            out.secondary_cluster_spill =
                spill_hyst_.step(out.raw_secondary_cluster_spill, config_.hysteresis_rounds);
        } else {
            out.secondary_cluster_spill = 0.0;
            out.secondary_cluster_spill = spill_hyst_.latched;
        }

        if (out.secondary_cluster_fraction < 0.0) out.secondary_cluster_fraction = 0.0;
        return out;
    }

private:
    struct HysteresisChannel {
        uint32_t fault_streak = 0;
        uint32_t clean_streak = 0;
        bool latched = false;

        bool step(bool raw_fault, uint32_t threshold) noexcept {
            if (raw_fault) {
                ++fault_streak;
                clean_streak = 0;
                if (fault_streak >= threshold) latched = true;
            } else {
                ++clean_streak;
                fault_streak = 0;
                if (clean_streak >= threshold) latched = false;
            }
            return latched;
        }
    };

    struct BucketState {
        DvfsBucketBaseline baseline{};
        std::vector<double> gbps_samples;
        std::vector<double> energy_samples;
        std::vector<double> ghz_samples;
    };

    [[nodiscard]] static DvfsGateConfig sanitise_config(DvfsGateConfig c) noexcept {
        if (c.max_verify_rows_bucket == 0) c.max_verify_rows_bucket = 1;
        if (c.max_verify_rows_bucket > 256) c.max_verify_rows_bucket = 256;
        if (c.calibration_rounds_per_bucket == 0) c.calibration_rounds_per_bucket = 1;
        if (c.hysteresis_rounds == 0) c.hysteresis_rounds = 1;
        return c;
    }

    [[nodiscard]] uint32_t clamp_bucket(uint32_t verify_rows) const noexcept {
        if (verify_rows == 0) return 0;
        return std::min(verify_rows, config_.max_verify_rows_bucket);
    }

    [[nodiscard]] static double median_of(std::vector<double> values) noexcept {
        if (values.empty()) return 0.0;
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2;
        return (values.size() % 2 == 1)
            ? values[mid]
            : 0.5 * (values[mid - 1] + values[mid]);
    }

    [[nodiscard]] static double derive_gbps(const DvfsRoundInput& in) noexcept {
        if (std::isfinite(in.achieved_gbps) && in.achieved_gbps > 0.0) return in.achieved_gbps;
        if (in.bytes_transferred > 0 && std::isfinite(in.duration_ms) && in.duration_ms > 0.0) {
            return (static_cast<double>(in.bytes_transferred) * 1.0e-9) / (in.duration_ms * 1.0e-3);
        }
        return 0.0;
    }

    [[nodiscard]] static double derive_energy_per_gb_mj(const DvfsRoundInput& in) noexcept {
        if (std::isfinite(in.energy_per_gb_mj) && in.energy_per_gb_mj > 0.0) return in.energy_per_gb_mj;
        if (in.energy_nj > 0 && in.bytes_transferred > 0) {
            // 1 nJ = 1e-6 mJ; 1 GB = 1e9 B -> (energy_nj * 1e-6) / (bytes * 1e-9) = energy_nj * 1e3 / bytes
            return (static_cast<double>(in.energy_nj) * 1.0e3) / static_cast<double>(in.bytes_transferred);
        }
        return 0.0;
    }

    [[nodiscard]] double derive_primary_ghz(const DvfsRoundInput& in) const noexcept {
        if (std::isfinite(in.achieved_primary_ghz) && in.achieved_primary_ghz > 0.0) {
            return in.achieved_primary_ghz;
        }
        const uint64_t primary_ns = in.user_primary_ns + in.system_primary_ns;
        if (in.primary_cycles > 0 && primary_ns >= config_.min_cpu_active_ns) {
            return static_cast<double>(in.primary_cycles) / static_cast<double>(primary_ns);
        }
        return 0.0;
    }

    [[nodiscard]] double derive_secondary_spill(const DvfsRoundInput& in) const noexcept {
        if (std::isfinite(in.secondary_cluster_fraction) && in.secondary_cluster_fraction >= 0.0) {
            return in.secondary_cluster_fraction;
        }
        const uint64_t primary_ns = in.user_primary_ns + in.system_primary_ns;
        const uint64_t secondary_ns = in.user_secondary_ns + in.system_secondary_ns;
        const uint64_t total_ns = primary_ns + secondary_ns;
        if (total_ns >= config_.min_cpu_active_ns) {
            return static_cast<double>(secondary_ns) / static_cast<double>(total_ns);
        }
        return -1.0;
    }

    DvfsGateConfig config_;
    std::vector<BucketState> buckets_;
    HysteresisChannel bw_hyst_{};
    HysteresisChannel vf_hyst_{};
    HysteresisChannel cpu_hyst_{};
    HysteresisChannel spill_hyst_{};
};

} // namespace tokspur

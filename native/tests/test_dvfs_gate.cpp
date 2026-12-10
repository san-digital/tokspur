// SPDX-License-Identifier: Apache-2.0
#include "tokspur/dvfs_gate.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using namespace tokspur;

size_t checks = 0;

void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

bool near(double a, double b, double eps = 1.0e-6) {
    return std::fabs(a - b) <= eps;
}

DvfsRoundInput make_raw_round(
    uint32_t rows,
    uint64_t bytes,
    double duration_ms,
    uint64_t energy_nj,
    uint64_t primary_cycles,
    uint64_t primary_ns,
    uint64_t secondary_ns,
    int32_t thermal_state = 0) {
    DvfsRoundInput r{};
    r.verify_rows = rows;
    r.thermal_state = thermal_state;
    r.bytes_transferred = bytes;
    r.duration_ms = duration_ms;
    r.energy_nj = energy_nj;
    r.primary_cycles = primary_cycles;
    r.user_primary_ns = primary_ns;
    r.user_secondary_ns = secondary_ns;
    return r;
}

void test_per_bucket_calibration_and_unit_derivation() {
    DvfsGate gate;
    // Bucket 8: 4.0 GB in 8.0 ms -> 500 GB/s; 600,000,000 nJ (600 mJ) / 4 GB -> 150 mJ/GB;
    // 4,400,000 cycles in 1,000,000 ns -> 4.4 GHz; 20,000 ns secondary -> ~1.96% spill.
    const auto nominal8 = make_raw_round(8, 4'000'000'000ULL, 8.0, 600'000'000ULL, 4'400'000ULL, 1'000'000ULL, 20'000ULL);
    // Inject one outlier on calibration round 2 to verify median robustness.
    auto outlier8 = nominal8;
    outlier8.duration_ms = 12.0; // 333.3 GB/s outlier

    require(!gate.observe(nominal8).bucket_calibrated, "round 1 not yet calibrated");
    require(!gate.observe(outlier8).bucket_calibrated, "round 2 not yet calibrated");
    require(!gate.observe(nominal8).bucket_calibrated, "round 3 not yet calibrated");
    const auto cal4 = gate.observe(nominal8);
    require(cal4.bucket_calibrated && !cal4.degraded(), "round 4 completes bucket-8 calibration");
    require(near(cal4.baseline_gbps, 500.0) && near(cal4.baseline_energy_per_gb_mj, 150.0) &&
            near(cal4.baseline_primary_ghz, 4.4),
            "median calibration resists single startup outlier");

    // Bucket 2 has lower natural bandwidth (320 GB/s) and higher mJ/GB (210 mJ/GB) without triggering bucket-8 droop!
    const auto nominal2 = make_raw_round(2, 1'600'000'000ULL, 5.0, 336'000'000ULL, 4'400'000ULL, 1'000'000ULL, 10'000ULL);
    for (int i = 0; i < 4; ++i) {
        const auto v = gate.observe(nominal2);
        require(!v.degraded(), "bucket-2 calibration does not false-trigger against bucket-8 baseline");
    }
    const auto b2 = gate.bucket_baseline(2);
    const auto b8 = gate.bucket_baseline(8);
    require(b2.calibrated && b8.calibrated && near(b2.achieved_gbps, 320.0) && near(b8.achieved_gbps, 500.0),
            "distinct per-verify_rows baselines stored");
}

void test_silent_dvfs_channels_and_two_round_hysteresis() {
    DvfsGate gate;
    const auto nominal8 = make_raw_round(8, 4'000'000'000ULL, 8.0, 600'000'000ULL, 4'400'000ULL, 1'000'000ULL, 10'000ULL, 0);
    const auto nominal4 = make_raw_round(4, 2'400'000'000ULL, 6.0, 432'000'000ULL, 4'400'000ULL, 1'000'000ULL, 10'000ULL, 0);
    for (int i = 0; i < 4; ++i) {
        (void)gate.observe(nominal8);
        (void)gate.observe(nominal4);
    }

    // 1. Single-round bandwidth droop glitch must NOT latch under 2-round hysteresis.
    auto bw_droop8 = nominal8;
    bw_droop8.duration_ms = 9.5; // ~421 GB/s (-15.8% < -8%)
    {
        const auto r1 = gate.observe(bw_droop8);
        require(r1.raw_bandwidth_droop && !r1.bandwidth_droop && !r1.degraded(),
                "1-round bandwidth glitch withheld by 2-round hysteresis");
        const auto r2 = gate.observe(nominal8);
        require(!r2.raw_bandwidth_droop && !r2.bandwidth_droop, "clean round resets 1-round streak");
    }

    // 2. Two consecutive rounds of bandwidth droop across bucket 8 -> bucket 4 at thermal_state == 0 MUST latch!
    auto bw_droop4 = nominal4;
    bw_droop4.duration_ms = 7.0; // ~342.9 GB/s vs 400 GB/s baseline (-14.3%)
    {
        const auto r1 = gate.observe(bw_droop8);
        require(r1.raw_bandwidth_droop && !r1.bandwidth_droop, "first droop round");
        const auto r2 = gate.observe(bw_droop4);
        require(r2.raw_bandwidth_droop && r2.bandwidth_droop && r2.degraded() && r2.silent_dvfs(),
                "2-round silent bandwidth_droop flagged at thermal_state == 0");

        // 1 clean round keeps latch; 2nd consecutive clean round clears latch.
        const auto c1 = gate.observe(nominal8);
        require(c1.bandwidth_droop, "1 clean round retains hysteresis latch");
        const auto c2 = gate.observe(nominal4);
        require(!c2.bandwidth_droop && !c2.degraded(), "2 clean rounds clear hysteresis latch");
    }

    // 3. V/F power shift (+20% mJ/GB at thermal_state == 0).
    auto vf_shift = nominal8;
    vf_shift.energy_nj = 730'000'000ULL; // 182.5 mJ/GB vs 150 mJ/GB (+21.7% > 12%)
    require(!gate.observe(vf_shift).vf_power_shift, "vf_power_shift round 1");
    {
        const auto v2 = gate.observe(vf_shift);
        require(v2.vf_power_shift && v2.silent_dvfs() && !v2.bandwidth_droop && !v2.cpu_frequency_droop,
                "vf_power_shift isolated and latched at thermal_state == 0");
    }
    (void)gate.observe(nominal8);
    require(!gate.observe(nominal8).vf_power_shift, "vf_power_shift recovers");

    // 4. Primary CPU frequency droop (4.4 GHz -> 3.6 GHz = -18.2% at thermal_state == 0).
    auto cpu_droop = nominal8;
    cpu_droop.primary_cycles = 3'600'000ULL;
    require(!gate.observe(cpu_droop).cpu_frequency_droop, "cpu_frequency_droop round 1");
    {
        const auto v2 = gate.observe(cpu_droop);
        require(v2.cpu_frequency_droop && v2.silent_dvfs() && !v2.bandwidth_droop,
                "cpu_frequency_droop isolated and latched at thermal_state == 0");
    }
    (void)gate.observe(nominal8);
    require(!gate.observe(nominal8).cpu_frequency_droop, "cpu_frequency_droop recovers");

    // 5. Secondary cluster spill (Super -> Performance on M5, or Performance -> Efficiency on M1-M4).
    auto spill = nominal8;
    spill.user_primary_ns = 700'000ULL;
    spill.user_secondary_ns = 300'000ULL; // 30% > 15%
    spill.primary_cycles = uint64_t(4.4 * 700'000.0); // primary GHz stays nominal 4.4 GHz!
    require(!gate.observe(spill).secondary_cluster_spill, "secondary_cluster_spill round 1");
    {
        const auto v2 = gate.observe(spill);
        require(v2.secondary_cluster_spill && v2.silent_dvfs() && !v2.cpu_frequency_droop,
                "secondary_cluster_spill isolated and latched at thermal_state == 0");
    }

    // Reset clears all calibration and hysteresis state.
    gate.reset();
    require(!gate.bucket_baseline(8).calibrated && !gate.observe(nominal8).degraded(), "reset clears baselines and latches");
}

} // namespace

int main() {
    try {
        test_per_bucket_calibration_and_unit_derivation();
        test_silent_dvfs_channels_and_two_round_hysteresis();
        std::cout << "Owned DVFS gate checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Owned DVFS gate check failed: " << e.what() << '\n';
        return 1;
    }
}

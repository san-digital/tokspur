#pragma once

#include "tokspur/gguf.hpp"
#include "tokspur/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif

namespace tokspur {

enum class CarrierDiagnosticMode : uint8_t { off, batch, dispatch, replay, staircase };

enum class CarrierStaircaseSite : uint8_t { post_early_commit, pre_wait };

inline bool carrier_single_action_yield(uint32_t before, uint32_t current) {
    if (current < before || current - before > 1)
        throw FormatError("single-action diagnostic observed an invalid action frontier");
    return current != before;
}

inline uint32_t carrier_ordinary_history_steps(const Json& value, uint32_t rows) {
    if (!value.boolean() || !rows || rows > 7) throw FormatError("ordinary diagnostic history requires one to seven fixed inputs");
    return rows;
}

inline uint32_t carrier_component_prefix(const Json& value, uint32_t rows) {
    const auto* prefix = value.find("accepted_prefix");
    if (value.kind() != Json::Kind::object || value.object().size() != 1 || !prefix || !rows || rows > 8)
        throw FormatError("invalid carrier target-component case");
    const auto accepted = prefix->unsigned_integer();
    if (!accepted || accepted > rows) throw FormatError("carrier component accepted prefix exceeds its width");
    return uint32_t(accepted);
}

inline CarrierDiagnosticMode carrier_diagnostic_mode(std::string_view value) {
    if (value == "off") return CarrierDiagnosticMode::off;
    if (value == "batch") return CarrierDiagnosticMode::batch;
    if (value == "dispatch") return CarrierDiagnosticMode::dispatch;
    if (value == "replay") return CarrierDiagnosticMode::replay;
    if (value == "staircase") return CarrierDiagnosticMode::staircase;
    throw FormatError("carrier diagnostic mode must be off, batch, dispatch, replay or staircase");
}

inline CarrierStaircaseSite carrier_staircase_site(std::string_view value) {
    if (value == "post-early-commit") return CarrierStaircaseSite::post_early_commit;
    if (value == "pre-wait") return CarrierStaircaseSite::pre_wait;
    throw FormatError("carrier staircase site must be post-early-commit or pre-wait");
}

inline std::string_view carrier_staircase_site_name(CarrierStaircaseSite site) noexcept {
    switch (site) {
        case CarrierStaircaseSite::post_early_commit: return "post-early-commit";
        case CarrierStaircaseSite::pre_wait: return "pre-wait";
    }
    return "post-early-commit";
}

// Lifetime bounds never reset on a new packet, request, prompt or checkpoint.
class CarrierDiagnosticWindow {
public:
    static constexpr uint32_t maximum_actions = 4;
    static constexpr uint32_t maximum_staircase_actions = 32;
    static constexpr uint32_t maximum_staircase_step_us = 5000;
    static constexpr uint32_t maximum_batches = 8;
    static constexpr uint32_t maximum_dispatch_records = 8192;
    static constexpr uint32_t maximum_dispatches = maximum_dispatch_records;

    void prepare(CarrierDiagnosticMode mode, uint32_t limit, bool record_dispatches = true) {
        const uint32_t action_bound = (mode == CarrierDiagnosticMode::staircase)
            ? maximum_staircase_actions
            : maximum_actions;
        const bool allows_batch_only = (mode == CarrierDiagnosticMode::batch || mode == CarrierDiagnosticMode::staircase);
        if (prepared_ || mode == CarrierDiagnosticMode::off || !limit || limit > action_bound ||
            (!record_dispatches && !allows_batch_only))
            fail("carrier diagnostic requires an immutable lifetime budget within mode bounds");
        mode_ = mode; limit_ = limit; prepared_ = true; record_dispatches_ = record_dispatches;
    }
    bool begin(bool generation_v2, bool component = false) {
        if (invalid_ || active_ || (!generation_v2 && !component)) fail("carrier diagnostic requires a non-overlapping v2 generation action");
        if (!prepared_) return false;
        if (actions_ == limit_) fail("carrier diagnostic action budget exhausted");
        ++actions_; batches_ = 0; active_ = true; component_ = component; return true;
    }
    void batch(uint64_t dispatches, uint64_t records) {
        if (invalid_ || !active_ || !dispatches || records > maximum_dispatch_records ||
            records != (record_dispatches_ ? dispatches : 0) || batches_ == maximum_batches)
            fail("carrier diagnostic batch or dispatch budget exhausted");
        ++batches_;
    }
    void batch(uint64_t dispatches) { batch(dispatches, record_dispatches_ ? dispatches : 0); }
    void before_batch() {
        if (invalid_ || !active_ || batches_ == maximum_batches) fail("carrier diagnostic batch budget exhausted before encoding");
    }
    void end() { if (invalid_ || !active_ || !batches_) fail("invalid or empty carrier diagnostic action"); active_ = false; }
    void invalidate() noexcept { invalid_ = true; }
    [[nodiscard]] bool valid() const noexcept { return !invalid_; }
    [[nodiscard]] bool component() const noexcept { return component_; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] CarrierDiagnosticMode mode() const noexcept { return mode_; }
    [[nodiscard]] uint32_t actions() const noexcept { return actions_; }
    [[nodiscard]] uint32_t batches() const noexcept { return batches_; }
    [[nodiscard]] bool records_dispatches() const noexcept { return record_dispatches_; }
private:
    [[noreturn]] void fail(const char* message) { invalid_ = true; throw FormatError(message); }
    CarrierDiagnosticMode mode_ = CarrierDiagnosticMode::off;
    uint32_t limit_ = 0, actions_ = 0, batches_ = 0;
    bool prepared_ = false, active_ = false, invalid_ = false, component_ = false, record_dispatches_ = true;
};

// Monotonic Mach timebase spin-wait with ARM `yield` hint (never `sleep_for`,
// which invokes kernel timer coalescing and destroys sub-millisecond slack precision).
// Returns the actual elapsed spin duration in microseconds.
inline double carrier_spin_delay_us(double target_delay_us) {
    if (!std::isfinite(target_delay_us) || target_delay_us < 0.0 ||
        target_delay_us > double(CarrierDiagnosticWindow::maximum_staircase_actions) *
                          double(CarrierDiagnosticWindow::maximum_staircase_step_us)) {
        throw FormatError("carrier staircase host delay out of bounds");
    }
    if (target_delay_us == 0.0) return 0.0;
#if defined(__APPLE__)
    static const mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        if (mach_timebase_info(&info) != KERN_SUCCESS || info.numer == 0 || info.denom == 0) {
            throw FormatError("mach_timebase_info unavailable for carrier staircase spin");
        }
        return info;
    }();
    const double target_ns = target_delay_us * 1000.0;
    const uint64_t target_ticks = static_cast<uint64_t>(
        std::ceil(target_ns * static_cast<double>(tb.denom) / static_cast<double>(tb.numer)));
    const uint64_t start = mach_absolute_time();
    while (mach_absolute_time() - start < target_ticks) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }
    const uint64_t elapsed_ticks = mach_absolute_time() - start;
    const double elapsed_ns =
        static_cast<double>(elapsed_ticks) * static_cast<double>(tb.numer) / static_cast<double>(tb.denom);
    return elapsed_ns * 1.0e-3;
#else
    const auto start = std::chrono::steady_clock::now();
    const auto target_ns = std::chrono::nanoseconds(static_cast<int64_t>(std::ceil(target_delay_us * 1000.0)));
    while (std::chrono::steady_clock::now() - start < target_ns) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    return elapsed.count();
#endif
}

struct StaircaseSample {
    double delay_us = 0.0;
    double wall_us = 0.0;
};

struct StaircaseKneeEstimate {
    double estimated_slack_us = 0.0;
    double baseline_wall_us = 0.0;
    double rmse_us = 0.0;
    bool saturated = false; // True when no rising knee was reached within [0, max_delay_us]
};

// Closed-form least-squares hinge estimator for W(d) = W_0 + max(0, d - S),
// finding the global-minimum-RSS hidden GPU-overlap host slack S >= 0.
[[nodiscard]] inline StaircaseKneeEstimate estimate_staircase_knee(std::span<const StaircaseSample> samples) {
    if (samples.size() < 2) {
        throw FormatError("carrier staircase knee estimation requires at least two rungs");
    }
    std::vector<StaircaseSample> sorted(samples.begin(), samples.end());
    for (const auto& s : sorted) {
        if (!std::isfinite(s.delay_us) || s.delay_us < 0.0 || !std::isfinite(s.wall_us) || s.wall_us <= 0.0) {
            throw FormatError("invalid carrier staircase sample");
        }
    }
    std::sort(sorted.begin(), sorted.end(), [](const StaircaseSample& a, const StaircaseSample& b) {
        return a.delay_us != b.delay_us ? a.delay_us < b.delay_us : a.wall_us < b.wall_us;
    });

    const size_t n = sorted.size();
    const double max_delay = sorted.back().delay_us;
    if (max_delay <= sorted.front().delay_us) {
        throw FormatError("carrier staircase samples require distinct injected delays");
    }

    auto eval_rss = [&](double w0, double slack) noexcept -> double {
        double rss = 0.0;
        for (const auto& pt : sorted) {
            const double pred = w0 + std::max(0.0, pt.delay_us - slack);
            const double err = pt.wall_us - pred;
            rss += err * err;
        }
        return rss;
    };

    // Baseline candidate: pure flat line across the entire probed window (S = max_delay).
    double sum_all_w = 0.0;
    for (const auto& pt : sorted) sum_all_w += pt.wall_us;
    double best_w0 = sum_all_w / static_cast<double>(n);
    double best_slack = max_delay;
    double best_rss = eval_rss(best_w0, best_slack);
    bool best_saturated = true;

    double prefix_w = 0.0;
    double suffix_w_minus_d = 0.0;
    for (const auto& pt : sorted) suffix_w_minus_d += (pt.wall_us - pt.delay_us);

    for (size_t k = 0; k + 1 < n; ++k) {
        prefix_w += sorted[k].wall_us;
        suffix_w_minus_d -= (sorted[k].wall_us - sorted[k].delay_us);
        const double d_lo = sorted[k].delay_us;
        const double d_hi = sorted[k + 1].delay_us;
        if (d_hi <= d_lo) continue;

        const size_t m = k + 1;
        const size_t r_cnt = n - m;
        const double w0_free = prefix_w / static_cast<double>(m);
        const double u_free = suffix_w_minus_d / static_cast<double>(r_cnt);
        const double s_cand = std::clamp(w0_free - u_free, d_lo, d_hi);

        // Given fixed knot `s_cand`, optimal W_0 is mean(W_i - max(0, d_i - s_cand)).
        double sum_adj = prefix_w;
        for (size_t j = m; j < n; ++j) sum_adj += (sorted[j].wall_us - (sorted[j].delay_us - s_cand));
        const double w0_opt = sum_adj / static_cast<double>(n);
        const double rss = eval_rss(w0_opt, s_cand);

        // Prefer a strict RSS improvement (beyond floating-point noise) over the saturated flat fit.
        if (rss + 1.0e-9 < best_rss) {
            best_rss = rss;
            best_w0 = w0_opt;
            best_slack = s_cand;
            best_saturated = (s_cand >= max_delay - 1.0e-9);
        }
    }

    StaircaseKneeEstimate out{};
    out.estimated_slack_us = std::max(0.0, best_slack);
    out.baseline_wall_us = best_w0;
    out.rmse_us = std::sqrt(best_rss / static_cast<double>(n));
    out.saturated = best_saturated;
    return out;
}

[[nodiscard]] inline double estimated_slack_us(std::span<const StaircaseSample> samples) {
    return estimate_staircase_knee(samples).estimated_slack_us;
}

} // namespace tokspur

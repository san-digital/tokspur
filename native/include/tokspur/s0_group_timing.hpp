#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace tokspur {

struct S0GroupDecodeTiming {
    uint64_t lane_group_rounds = 0;
    uint64_t lane_packed_rounds = 0;
    uint64_t lane_packed_2lane_rounds = 0;
    uint64_t lane_packed_3lane_rounds = 0;
    uint64_t lane_packed_4lane_rounds = 0;
    uint64_t lane_multi_subpass_rounds = 0;
    uint64_t lane_solo_overflow_rounds = 0;
    uint64_t lane_unpaired_solo_rounds = 0;
    uint64_t lane_single_token_rounds = 0;
    std::array<uint64_t, 17> lane_logical_width_hist{};
    // The first wire member owns command costs. Each leader call counts one fresh verification round, so a command that only drains overflow has none.
    uint64_t leader_commands = 0;
    uint64_t leader_drain_only_commands = 0;
    uint64_t leader_calls = 0;
    double leader_wall_ms = 0.0;
    double leader_draft_prep_wall_ms = 0.0;
    uint64_t leader_packed_subpasses = 0;
    double leader_packed_subpass_wall_ms = 0.0;
    double leader_packed_subpass_gpu_ms = 0.0;
    std::array<uint64_t, 17> leader_packed_total_rows_hist{};
    std::array<uint64_t, 5> leader_subpasses_per_call_hist{};
    uint64_t leader_solo_overflow_subpasses = 0;
    double leader_solo_overflow_wall_ms = 0.0;
    double leader_solo_overflow_gpu_ms = 0.0;
    uint64_t leader_unpaired_solo_subpasses = 0;
    double leader_unpaired_solo_wall_ms = 0.0;
    double leader_unpaired_solo_gpu_ms = 0.0;
    uint64_t leader_single_subpasses = 0;
    double leader_single_wall_ms = 0.0;
    uint64_t leader_target_switches = 0;
    double leader_target_switch_wall_ms = 0.0;
    uint64_t leader_target_switch_copied_bytes = 0;
    std::vector<std::vector<uint8_t>> leader_call_widths;

    void record_round(uint32_t passes, double prep_ms) {
        ++leader_calls;
        leader_draft_prep_wall_ms += prep_ms;
        ++leader_subpasses_per_call_hist.at(passes);
    }

    void record_lane(uint32_t width, uint32_t passes) {
        ++lane_group_rounds;
        if (passes >= 2) ++lane_multi_subpass_rounds;
        ++lane_logical_width_hist.at(width);
    }

    void record_solo(S0GroupDecodeTiming& lane, uint32_t verifiers, double wall_ms, double gpu_ms) {
        if (verifiers >= 2) {
            ++lane.lane_solo_overflow_rounds;
            ++leader_solo_overflow_subpasses;
            leader_solo_overflow_wall_ms += wall_ms;
            leader_solo_overflow_gpu_ms += gpu_ms;
        } else {
            ++lane.lane_unpaired_solo_rounds;
            ++leader_unpaired_solo_subpasses;
            leader_unpaired_solo_wall_ms += wall_ms;
            leader_unpaired_solo_gpu_ms += gpu_ms;
        }
    }

    void record_single(S0GroupDecodeTiming& lane, double wall_ms) {
        ++lane.lane_single_token_rounds;
        ++leader_single_subpasses;
        leader_single_wall_ms += wall_ms;
    }

    void finish_command(double wall_ms) {
        ++leader_commands;
        if (!leader_calls) ++leader_drain_only_commands;
        leader_wall_ms += wall_ms;
    }

    [[nodiscard]] bool balanced() const {
        const auto count = [](const auto& histogram) {
            return std::accumulate(histogram.begin() + 1, histogram.end(), uint64_t{0});
        };
        uint64_t passes = 0;
        for (size_t i = 1; i < leader_subpasses_per_call_hist.size(); ++i)
            passes += i * leader_subpasses_per_call_hist[i];
        return count(leader_subpasses_per_call_hist) == leader_calls &&
            passes == leader_packed_subpasses + leader_solo_overflow_subpasses + leader_unpaired_solo_subpasses + leader_single_subpasses &&
            (leader_calls == 0 ? leader_drain_only_commands == leader_commands :
                leader_drain_only_commands < leader_commands && leader_commands - leader_drain_only_commands <= leader_calls) &&
            count(leader_packed_total_rows_hist) == leader_packed_subpasses &&
            count(lane_logical_width_hist) == lane_group_rounds &&
            lane_group_rounds == lane_packed_rounds + lane_solo_overflow_rounds + lane_unpaired_solo_rounds + lane_single_token_rounds &&
            lane_packed_rounds == lane_packed_2lane_rounds + lane_packed_3lane_rounds + lane_packed_4lane_rounds &&
            (leader_call_widths.empty() || leader_call_widths.size() == leader_calls);
    }

    void merge(const S0GroupDecodeTiming& src) {
        lane_group_rounds += src.lane_group_rounds;
        lane_packed_rounds += src.lane_packed_rounds;
        lane_packed_2lane_rounds += src.lane_packed_2lane_rounds;
        lane_packed_3lane_rounds += src.lane_packed_3lane_rounds;
        lane_packed_4lane_rounds += src.lane_packed_4lane_rounds;
        lane_multi_subpass_rounds += src.lane_multi_subpass_rounds;
        lane_solo_overflow_rounds += src.lane_solo_overflow_rounds;
        lane_unpaired_solo_rounds += src.lane_unpaired_solo_rounds;
        lane_single_token_rounds += src.lane_single_token_rounds;
        for (size_t i = 0; i < lane_logical_width_hist.size(); ++i)
            lane_logical_width_hist[i] += src.lane_logical_width_hist[i];
        leader_commands += src.leader_commands;
        leader_drain_only_commands += src.leader_drain_only_commands;
        leader_calls += src.leader_calls;
        leader_wall_ms += src.leader_wall_ms;
        leader_draft_prep_wall_ms += src.leader_draft_prep_wall_ms;
        leader_packed_subpasses += src.leader_packed_subpasses;
        leader_packed_subpass_wall_ms += src.leader_packed_subpass_wall_ms;
        leader_packed_subpass_gpu_ms += src.leader_packed_subpass_gpu_ms;
        for (size_t i = 0; i < leader_packed_total_rows_hist.size(); ++i)
            leader_packed_total_rows_hist[i] += src.leader_packed_total_rows_hist[i];
        for (size_t i = 0; i < leader_subpasses_per_call_hist.size(); ++i)
            leader_subpasses_per_call_hist[i] += src.leader_subpasses_per_call_hist[i];
        leader_solo_overflow_subpasses += src.leader_solo_overflow_subpasses;
        leader_solo_overflow_wall_ms += src.leader_solo_overflow_wall_ms;
        leader_solo_overflow_gpu_ms += src.leader_solo_overflow_gpu_ms;
        leader_unpaired_solo_subpasses += src.leader_unpaired_solo_subpasses;
        leader_unpaired_solo_wall_ms += src.leader_unpaired_solo_wall_ms;
        leader_unpaired_solo_gpu_ms += src.leader_unpaired_solo_gpu_ms;
        leader_single_subpasses += src.leader_single_subpasses;
        leader_single_wall_ms += src.leader_single_wall_ms;
        leader_target_switches += src.leader_target_switches;
        leader_target_switch_wall_ms += src.leader_target_switch_wall_ms;
        leader_target_switch_copied_bytes += src.leader_target_switch_copied_bytes;
        if (!src.leader_call_widths.empty()) {
            leader_call_widths.insert(leader_call_widths.end(), src.leader_call_widths.begin(), src.leader_call_widths.end());
        }
    }
};

} // namespace tokspur

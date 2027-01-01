#pragma once

#include "tokspur/graph.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace tokspur {

struct S0GroupPass {
    double wall_ms = 0;
    BatchResult verification{}, recovery{};
    uint32_t lanes = 0;
    std::array<uint8_t, 4> indices{}, committed{};

    void add_lane(uint32_t index, uint32_t rows) {
        indices.at(lanes) = uint8_t(index);
        committed.at(lanes++) = uint8_t(rows);
    }
};

struct S0GroupWidths {
    std::array<uint8_t, 4> widths{};
    uint8_t lanes = 0;
};

struct S0GroupCall {
    // Bound and pass indices refer to this call's active lanes, even after an earlier lane drains its packet.
    uint32_t expected_passes = 0;
    std::array<uint8_t, 4> slots{};
    int bound = -1;
    bool can_pack = false;
    std::vector<S0GroupPass> passes;

    [[nodiscard]] bool balanced(const S0GroupWidths& row) const {
        const auto& [widths, lanes] = row;
        if (!lanes || lanes > widths.size() || passes.size() != expected_passes) return false;
        if (bound < -1 || bound >= lanes) return false;
        uint32_t active = 0;
        for (uint32_t i = 0; i < lanes; ++i) {
            if (slots[i] >= slots.size() || (active & (1u << slots[i])) || !widths[i] || widths[i] > 16) return false;
            active |= 1u << slots[i];
        }
        uint32_t seen = 0;
        for (const auto& pass : passes) {
            if (!pass.lanes || pass.lanes > lanes || (!can_pack && pass.lanes > 1)) return false;
            for (uint32_t i = 0; i < pass.lanes; ++i) {
                const uint32_t a = pass.indices[i];
                if (a >= lanes || (seen & (1u << a)) || !pass.committed[i] || pass.committed[i] > widths[a]) return false;
                if (pass.lanes > 1 && (widths[a] == 1 || widths[a] > 8)) return false;
                seen |= 1u << a;
            }
        }
        return seen == (1u << lanes) - 1;
    }
};

struct S0GroupDecodeTiming {
    uint64_t lane_packets = 0;
    double lane_finish_wall_ms = 0.0;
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
    // Keep per-pass detail bounded on the worker wire. Widths and aggregate counters cover the full turn.
    static constexpr size_t trace_limit = 256;
    std::vector<S0GroupWidths> leader_call_widths;
    std::vector<S0GroupCall> leader_call_records;

    void record_round(uint32_t passes, double prep_ms, bool can_pack) {
        ++leader_calls;
        leader_draft_prep_wall_ms += prep_ms;
        ++leader_subpasses_per_call_hist.at(passes);
        leader_call_widths.emplace_back();
        if (leader_calls > trace_limit) return;
        auto& call = leader_call_records.emplace_back();
        call.expected_passes = passes;
        call.can_pack = can_pack;
        call.passes.reserve(passes);
    }

    void record_leader_lane(uint32_t width, uint32_t slot, bool selected) {
        auto& row = leader_call_widths.back();
        const auto index = row.lanes++;
        row.widths.at(index) = uint8_t(width);
        if (leader_calls > trace_limit) return;
        auto& call = leader_call_records.back();
        if (selected) call.bound = index;
        call.slots.at(index) = uint8_t(slot);
    }

    void record_pass(const S0GroupPass& pass) {
        if (leader_calls <= trace_limit) leader_call_records.back().passes.push_back(pass);
    }

    void record_packed(uint32_t rows, const S0GroupPass& pass) {
        ++leader_packed_subpasses;
        leader_packed_subpass_wall_ms += pass.wall_ms;
        leader_packed_subpass_gpu_ms += pass.verification.gpu_ms + pass.recovery.gpu_ms;
        ++leader_packed_total_rows_hist.at(rows);
        record_pass(pass);
    }

    void record_lane(uint32_t width, uint32_t passes) {
        ++lane_group_rounds;
        if (passes >= 2) ++lane_multi_subpass_rounds;
        ++lane_logical_width_hist.at(width);
    }

    void record_solo(S0GroupDecodeTiming& lane, uint32_t verifiers, uint32_t index, uint32_t committed,
                     double wall_ms, BatchResult verification, BatchResult recovery) {
        S0GroupPass pass{wall_ms, verification, recovery};
        pass.add_lane(index, committed);
        record_pass(pass);
        const double gpu_ms = verification.gpu_ms + recovery.gpu_ms;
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

    void record_single(S0GroupDecodeTiming& lane, uint32_t index, double wall_ms) {
        S0GroupPass pass{wall_ms};
        pass.add_lane(index, 1);
        record_pass(pass);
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
        if (leader_call_widths.size() != leader_calls ||
            leader_call_records.size() != std::min(leader_call_widths.size(), trace_limit)) return false;
        for (size_t i = 0; i < leader_call_records.size(); ++i)
            if (!leader_call_records[i].balanced(leader_call_widths[i])) return false;
        return count(leader_subpasses_per_call_hist) == leader_calls &&
            passes == leader_packed_subpasses + leader_solo_overflow_subpasses + leader_unpaired_solo_subpasses + leader_single_subpasses &&
            (leader_calls == 0 ? leader_drain_only_commands == leader_commands :
                leader_drain_only_commands < leader_commands && leader_commands - leader_drain_only_commands <= leader_calls) &&
            count(leader_packed_total_rows_hist) == leader_packed_subpasses &&
            count(lane_logical_width_hist) == lane_group_rounds &&
            lane_group_rounds == lane_packed_rounds + lane_solo_overflow_rounds + lane_unpaired_solo_rounds + lane_single_token_rounds &&
            lane_packed_rounds == lane_packed_2lane_rounds + lane_packed_3lane_rounds + lane_packed_4lane_rounds;
    }

    void merge(const S0GroupDecodeTiming& src) {
        lane_packets += src.lane_packets;
        lane_finish_wall_ms += src.lane_finish_wall_ms;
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
        leader_call_widths.insert(leader_call_widths.end(), src.leader_call_widths.begin(), src.leader_call_widths.end());
        const auto keep = std::min(trace_limit - leader_call_records.size(), src.leader_call_records.size());
        leader_call_records.insert(leader_call_records.end(), src.leader_call_records.begin(), src.leader_call_records.begin() + keep);
    }
};

} // namespace tokspur

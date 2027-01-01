#include "tokspur/s0_group_timing.hpp"
#include "tokspur/stack.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace tokspur;

namespace {

void need(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void test_limits() {
    static_assert(live_group_row_limit == 16 && live_group_lane_limit == 8);
    for (uint32_t cap : {8u, 12u, 16u}) {
        for (uint32_t scratch = 0; scratch <= 16; ++scratch) {
            const LiveGroupCapacity limits{cap, scratch};
            for (uint32_t offset = 0; offset <= 17; ++offset) {
                for (uint32_t steps = 0; steps <= 17; ++steps) {
                    const uint32_t tile = steps < 3 ? 2 : steps < 5 ? 4 : 8;
                    const bool ok = steps >= 2 && steps <= 8 && offset + steps <= cap && offset + tile <= scratch;
                    need(limits.fits(offset, steps) == ok, "logical capacity and padded scratch disagree");
                    if (cap == scratch) need(live_group_tile_fits(offset, steps, scratch) == ok, "live row policy changed");
                }
            }
            need(!limits.fits(UINT32_MAX, 2) && !limits.fits(0, SIZE_MAX), "row bounds must reject wraparound");
        }
    }
    for (uint32_t cap : {0u, 7u, 9u, 13u, 17u, UINT32_MAX})
        need(!LiveGroupCapacity{cap, 16}.fits(0, 2), "unknown aggregate limit");
    need(live_group_tile_fits(2, 5, 16) && !live_group_tile_fits(2, 5, 8), "logical rows and prepared scratch differ");
    need(!LiveGroupCapacity{8, 16}.fits(4, 5), "solo scratch cannot raise the live aggregate limit");
    need(live_group_bank_fits(8, 4, 12, 12, 20), "exact host and GPU fit");
    need(!live_group_bank_fits(8, 5, 12, 12, 20) && !live_group_bank_fits(8, 4, 12, 13, 20), "one byte over");
    need(!live_group_bank_fits(1, UINT64_MAX, UINT64_MAX, 1, 2) &&
         !live_group_bank_fits(1, 1, 2, UINT64_MAX, 1), "admission must reject arithmetic wraparound");
}

void test_policy() {
    constexpr LiveGroupAdmission qualified{true, true, true, true, true};
    for (bool qwen4 : {true, false}) {
        for (uint32_t flags = 0; flags <= 31; ++flags) {
            const LiveGroupAdmission admission{bool(flags & 1), bool(flags & 2), bool(flags & 4), bool(flags & 8), bool(flags & 16)};
            need(admission.prepare16(false) == (flags == 31), "optional scratch requires each group gate");
            need(admission.prepare16(true), "group eligibility changed solo burst capacity");
            for (uint32_t prepared : {0u, 8u, 12u, 16u}) {
                const auto policy = live_group_policy({}, qwen4, admission, prepared);
                const bool wide = flags == 31 && prepared == 16;
                need(policy.rows == (wide ? 16u : 8u), "a solo burst cannot widen an unqualified group");
                need(policy.unrelated_lanes == (wide || !qwen4 ? 4u : 2u), "incorrect cohort on fallback");
            }
        }
    }
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    const auto defaults = live_group_controls(nullptr, nullptr);
    need(defaults.rows == 16 && defaults.unrelated_lanes == 4, "diagnostic and carrier defaults differ");
    for (const char* rows : {"8", "12", "16"}) {
        for (const char* lanes : {"2", "3", "4"}) {
            const auto request = live_group_controls(rows, lanes);
            const auto qwen = live_group_policy(request, true, qualified, 16);
            const auto flash = live_group_policy(request, false, qualified, 16);
            need(std::to_string(qwen.rows) == rows && std::to_string(qwen.unrelated_lanes) == lanes,
                "grouped rows and unrelated Qwen4 lanes must be independent");
            need(qualified.prepare16(false), "the eight-row control also prepares sixteen rows");
            need(live_group_tile_fits(2, 5, qwen.rows) == (qwen.rows > 8),
                "prepared solo storage leaked into the grouped scratch limit");
            need(qwen.rows == flash.rows && flash.unrelated_lanes == 4, "Qwen4 cohort affected Flash-Next");
        }
    }
    auto refused = [](const char* rows, const char* lanes) {
        try { (void)live_group_controls(rows, lanes); }
        catch (const FormatError&) { return true; }
        return false;
    };
    for (const char* bad : {"", "4", "9", "012", "16 ", "16x"}) need(refused(bad, nullptr), "invalid row override");
    for (const char* bad : {"", "1", "5", "03", "4 ", "4x"}) need(refused(nullptr, bad), "invalid lane override");
#else
    need(live_group_policy({12, 3}, true, qualified, 16).rows == 8, "diagnostic limit leaked into carrier");
#endif
}

void test_layout() {
    std::array<uint32_t, 9> tokens{};
    std::array<StackLiveGroupedVerifyInput, 4> inputs{};
    for (uint32_t i = 0; i < inputs.size(); ++i) {
        inputs[i].slot = 3 - i;
        inputs[i].tokens = std::span(tokens).first(2);
    }
    const auto pair = std::span(inputs).first(2);
    need(!live_group_layout({}, 4, 3, {8, 8}) && !live_group_layout(pair.first(1), 4, 3, {8, 8}) &&
         !live_group_layout(pair, 4, 2, {8, 8}) && !live_group_layout(pair, 3, 3, {8, 8}),
         "require at least two live lanes with the active slot first");
    inputs[1].slot = 3;
    need(!live_group_layout(pair, 4, 3, {8, 8}), "duplicate slot");
    inputs[1].slot = UINT32_MAX;
    need(!live_group_layout(pair, 4, 3, {8, 8}), "out-of-range slot");
    inputs[1].slot = 2;
    inputs[0].tokens = tokens;
    need(!live_group_layout(pair, 4, 3, {16, 16}), "a nine-row solo draft must stay solo");

    // Every ordered layout, including the padded endpoint of the last lane and all partial commits.
    for (uint32_t cap : {8u, 12u, 16u}) {
        for (size_t count = 2; count <= 4; ++count) {
            for (size_t combination = 0, limit = count == 2 ? 49 : count == 3 ? 343 : 2401; combination < limit; ++combination) {
                size_t code = combination;
                uint32_t offset = 0;
                bool fits = true;
                for (size_t i = 0; i < count; ++i) {
                    const uint32_t width = 2 + uint32_t(code % 7);
                    code /= 7;
                    inputs[i].tokens = std::span(tokens).first(width);
                    if (offset + (width < 3 ? 2 : width < 5 ? 4 : 8) > cap) fits = false;
                    offset += width;
                }
                const auto layout = live_group_layout(std::span(inputs).first(count), 4, 3, {cap, cap});
                need(layout.has_value() == fits, "layout must respect every padded endpoint");
                if (!layout) continue;
                need(layout->total_steps == offset, "padding must not consume a logical row");
                need(layout->slot_mask == (0xfu & (0xfu << (4 - count))), "wrong suspended banks");
                uint32_t rows = 0, prefixes = 0;
                for (size_t i = 0; i < count; ++i) {
                    const auto& lane = layout->lanes[i];
                    need(lane.row_offset == rows && lane.prefix_offset == prefixes &&
                         lane.steps == inputs[i].tokens.size(), "logical and recovery rows must be contiguous");
                    for (uint32_t k = 0; k <= lane.steps + 1; ++k) {
                        need(lane.accepts(k) == (k && k <= lane.steps), "invalid consumed prefix");
                        if (k && k < lane.steps)
                            need(lane.prefix_offset + k - 1 < layout->total_steps - count, "recovery row out of range");
                    }
                    rows += lane.steps;
                    prefixes += lane.steps - 1;
                }
            }
        }
    }
}

struct PackedGroup {
    std::vector<uint32_t> lane_indices;
    std::vector<uint32_t> lane_steps;
    uint32_t total_steps = 0;
    uint32_t max_gdn_endpoint = 0;
};

bool sequence_fits(const std::vector<uint32_t>& steps_seq, uint32_t capacity, uint32_t* out_max_endpoint = nullptr) {
    uint32_t offset = 0;
    uint32_t max_ep = 0;
    for (uint32_t s : steps_seq) {
        const uint32_t ep = offset + live_group_tile_capacity(s);
        max_ep = std::max(max_ep, ep);
        const bool ok = LiveGroupCapacity{capacity, capacity}.fits(offset, s);
        if (!ok) {
            if (out_max_endpoint) *out_max_endpoint = max_ep;
            return false;
        }
        offset += s;
    }
    if (out_max_endpoint) *out_max_endpoint = max_ep;
    return true;
}

// Schedule-invariant multi-group packer: preserves every request's logical draft width
// without truncation, sorting larger GDN tile capacities ahead of narrower tails inside each group.
std::vector<PackedGroup> schedule_invariant_pack(const std::vector<uint32_t>& logical_steps, uint32_t capacity) {
    std::vector<uint32_t> order(logical_steps.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = uint32_t(i);
    // Descending by GDN tile padding (tile_capacity - steps), breaking ties by descending
    // tile_capacity then descending steps. Across all 7^4 = 2,401 4-lane combinations in {2..8}^4,
    // this achieves 465/2,401 single-group 16-row fits, matching exhaustive permutation search.
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t sa = logical_steps[a], sb = logical_steps[b];
        const uint32_t ca = live_group_tile_capacity(sa), cb = live_group_tile_capacity(sb);
        const uint32_t pa = ca - sa, pb = cb - sb;
        if (pa != pb) return pa > pb;
        if (ca != cb) return ca > cb;
        return sa > sb;
    });

    std::vector<bool> assigned(logical_steps.size(), false);
    std::vector<PackedGroup> groups;
    size_t remaining = logical_steps.size();
    while (remaining > 0) {
        PackedGroup g;
        uint32_t offset = 0;
        for (uint32_t idx : order) {
            if (assigned[idx]) continue;
            const uint32_t s = logical_steps[idx];
            need(s >= 2u && s <= 8u, "logical verify step width out of 2..8 range");
            const bool fits = LiveGroupCapacity{capacity, capacity}.fits(offset, s);
            if (fits) {
                g.lane_indices.push_back(idx);
                g.lane_steps.push_back(s);
                g.max_gdn_endpoint = std::max(g.max_gdn_endpoint, offset + live_group_tile_capacity(s));
                offset += s;
                g.total_steps = offset;
                assigned[idx] = true;
                --remaining;
            }
        }
        need(!g.lane_indices.empty(), "failed to pack at least one lane into verification group");
        groups.push_back(std::move(g));
    }
    return groups;
}

void test_group_timing() {
    // One verifier and a single-token sibling. Only the verifier is active in the second round.
    S0GroupDecodeTiming first, second;
    first.record_round(2, 1.0, true);
    first.record_leader_lane(1, 3, false);
    first.record_leader_lane(16, 1, true);
    first.record_lane(1, 2);
    second.record_lane(16, 2);
    first.record_solo(second, 1, 1, 5, 4.0, {10, 2.5, 2.0}, {2, 1.25, 1.0});
    first.record_single(first, 0, 1.5);
    first.record_round(1, 0.5, true);
    first.record_leader_lane(9, 1, false);
    second.record_lane(9, 1);
    first.record_solo(second, 1, 0, 9, 2.0, {10, 1.75, 1.0}, {});
    first.finish_command(10.0);
    need(first.balanced() && second.balanced(), "mixed round counts must balance on each wire member");
    need(first.leader_commands == 1 && first.leader_calls == 2 && !second.leader_commands &&
         second.lane_unpaired_solo_rounds == 2, "leader must own all rounds after draining its own packet");
    auto missing = first;
    --missing.leader_unpaired_solo_subpasses;
    need(!missing.balanced(), "weighted histogram must detect a missing unpaired pass");
    auto wrong_bin = first;
    --wrong_bin.leader_subpasses_per_call_hist[2];
    ++wrong_bin.leader_subpasses_per_call_hist[1];
    need(!wrong_bin.balanced(), "equal call counts must not hide unequal subpass counts");

    S0GroupDecodeTiming drain;
    drain.finish_command(0.25);
    need(drain.balanced() && !drain.leader_calls && drain.leader_drain_only_commands == 1,
         "draining overflow records command time without a verification pass");

    // Two eight-row drafts cannot share an eight-row tile.
    S0GroupDecodeTiming left, right;
    left.record_round(2, 0.25, false);
    left.record_leader_lane(8, 0, true);
    left.record_leader_lane(8, 1, false);
    left.record_lane(8, 2);
    right.record_lane(8, 2);
    left.record_solo(left, 2, 0, 8, 2.0, {10, 1.75, 1.5}, {});
    left.record_solo(right, 2, 1, 8, 3.0, {10, 2.5, 2.0}, {});
    left.finish_command(6.0);
    S0GroupDecodeTiming total;
    for (const auto* lane : {&first, &second, &drain, &left, &right}) total.merge(*lane);
    need(total.balanced() && total.leader_commands == 3 && total.leader_drain_only_commands == 1 &&
         total.leader_wall_ms == 16.25 && total.leader_single_subpasses == 1 && total.leader_single_wall_ms == 1.5,
         "merged commands must preserve drain and single-token timings");
    need(total.leader_unpaired_solo_subpasses == 2 && total.leader_unpaired_solo_wall_ms == 6.0 &&
         total.leader_unpaired_solo_gpu_ms == 4.0 && total.leader_solo_overflow_subpasses == 2 &&
         total.leader_solo_overflow_wall_ms == 5.0 && total.leader_solo_overflow_gpu_ms == 3.5,
         "unpaired and overflow timings must remain separate");
    const auto& calls = total.leader_call_records;
    need(calls.size() == 3 && calls[0].bound == 1 && calls[0].slots[1] == 1 && calls[0].passes[0].indices[0] == 1 &&
         calls[1].bound == -1 && calls[1].slots[0] == 1 && calls[1].passes[0].indices[0] == 0 && !calls[2].can_pack,
         "the same slot can move to a different index or lose the binding");
    need(calls[0].passes[0].recovery.dispatches == 2 && calls[0].passes[0].verification.gpu_ms == 2.0 &&
         calls[0].passes[1].verification.dispatches == 0 && calls[1].passes[0].recovery.dispatches == 0,
         "each phase belongs to the pass that ran it");
    need(total.lane_logical_width_hist[8] == 2 && total.lane_logical_width_hist[9] == 1 &&
         total.lane_logical_width_hist[16] == 1, "wide drafts must keep their exact width");

    S0GroupDecodeTiming packed, many;
    packed.record_round(1, 0.5, true);
    packed.record_leader_lane(2, 2, false);
    packed.record_leader_lane(5, 1, true);
    S0GroupPass pass{4.0, {10, 2.5, 2.0}, {2, 1.0, 0.75}};
    pass.add_lane(1, 4);
    pass.add_lane(0, 2);
    packed.record_packed(7, pass);
    packed.finish_command(5.0);
    need(packed.balanced() && packed.leader_packed_subpass_gpu_ms == 2.75 && packed.leader_packed_total_rows_hist[7] == 1,
         "a rejected suffix counts the shared verification and recovery once");
    auto bad = packed;
    bad.leader_call_records[0].passes[0].indices[1] = 1;
    need(!bad.balanced(), "duplicate lanes must fail reconciliation");
    bad = packed;
    bad.leader_call_records[0].passes[0].committed[0] = 6;
    need(!bad.balanced(), "a lane cannot commit more rows than it proposed");
    bad = packed;
    bad.leader_call_records[0].slots[0] = 1;
    need(!bad.balanced(), "two active lanes cannot occupy the same worker slot");
    bad = packed;
    bad.leader_call_records[0].bound = 2;
    need(!bad.balanced(), "the bound position must be active or absent");
    bad = packed;
    bad.leader_call_widths[0].widths[1] = 9;
    need(!bad.balanced(), "a wide solo burst cannot join a packed pass");

    constexpr auto limit = S0GroupDecodeTiming::trace_limit;
    // A leader can make one call per output token in a 192-token trial.
    for (size_t i = 0; i < 192; ++i) many.merge(packed);
    need(many.balanced() && many.leader_call_records.size() == 192 &&
         many.leader_call_records.back().passes.size() == 1, "keep a full 192-token leader trace");
    for (size_t i = 192; i <= limit; ++i) many.merge(packed);
    need(many.balanced() && many.leader_calls == limit + 1 && many.leader_call_records.size() == limit &&
         many.leader_call_records.back().passes.size() == 1 && many.leader_call_widths.back().widths[1] == 5 &&
         many.leader_packed_subpass_gpu_ms == many.leader_calls * 2.75,
         "trace truncation preserves all logical widths and aggregate counters");

    S0GroupDecodeTiming direct;
    for (size_t i = 0; i <= limit; ++i) {
        direct.record_round(1, 0.5, true);
        direct.record_leader_lane(1, 3, false);
        direct.record_lane(1, 1);
        direct.record_single(direct, 0, 1.0);
    }
    direct.finish_command(200.0);
    need(direct.balanced() && direct.leader_call_records.size() == limit && direct.leader_call_widths.size() == limit + 1,
         "recording calls within one command must bound the detailed records");
    total.merge(direct);
    total.merge(many);
    need(total.balanced() && total.leader_call_records.size() == limit && total.leader_call_widths.size() == 2 * limit + 5 &&
         total.leader_call_records.back().slots[0] == 3 && total.leader_call_widths.back().widths[1] == 5,
         "keep the first detailed calls and every width when merging truncated commands");
}

} // namespace

int main() {
    test_group_timing();
    test_limits();
    test_policy();
    test_layout();
    // Eight-row controls.
    need(live_group_tile_capacity(2) == 2u, "tile capacity for 2");
    need(live_group_tile_capacity(3) == 4u && live_group_tile_capacity(4) == 4u, "tile capacity for 3..4");
    need(live_group_tile_capacity(5) == 8u && live_group_tile_capacity(8) == 8u, "tile capacity for 5..8");

    need(sequence_fits({4, 4}, 8u), "4+4 must fit 8-row capacity");
    need(sequence_fits({2, 2, 2, 2}, 8u), "2+2+2+2 must fit 8-row capacity");
    need(sequence_fits({5, 2}, 8u), "5+2 (endpoints 8, 7) must fit 8-row capacity");
    need(sequence_fits({6, 2}, 8u), "6+2 reaches the final row twice and remains legal");
    need(sequence_fits({8, 4}, 12u) && !sequence_fits({8, 5}, 12u), "12-row boundary");
    need(!sequence_fits({2, 5}, 8u), "2+5 (endpoint 2+8=10 > 8) must be rejected in 8-row capacity");
    need(!sequence_fits({3, 5}, 8u), "3+5 (endpoint 3+8=11 > 8) must be rejected in 8-row capacity");

    // 2. ReviewerO S0.2 irregular 16-row examples: 3+5+2+6 vs 3+5+6+2.
    uint32_t ep_bad = 0, ep_good = 0;
    need(!sequence_fits({3, 5, 2, 6}, 16u, &ep_bad) && ep_bad == 18u,
         "3+5+2+6 requires endpoint 18 > 16 and must be safely rejected in that order");
    need(sequence_fits({3, 5, 6, 2}, 16u, &ep_good) && ep_good == 16u,
         "reordered 3+5+6+2 requires endpoint 16 <= 16 and must fit cleanly");

    // Repacker turns {3, 5, 2, 6} into a single 16-row group {5, 6, 3, 2} (endpoints 8, 13, 15, 16 <= 16) with 0 truncation!
    const auto repacked = schedule_invariant_pack({3, 5, 2, 6}, 16u);
    need(repacked.size() == 1u && repacked[0].total_steps == 16u && repacked[0].max_gdn_endpoint <= 16u,
         "schedule_invariant_pack must pack {3,5,2,6} into one 16-row group without truncation");

    // Four requests that independently choose 8 rows (32 logical rows) schedule into two 16-row groups without truncation.
    const auto four_eights = schedule_invariant_pack({8, 8, 8, 8}, 16u);
    need(four_eights.size() == 2u &&
         four_eights[0].total_steps == 16u && four_eights[0].max_gdn_endpoint == 16u &&
         four_eights[1].total_steps == 16u && four_eights[1].max_gdn_endpoint == 16u,
         "8+8+8+8 must split into two exact 16-row groups without shortening any request's draft");

    size_t checked_combos = 0;
    std::array<size_t, 17> single_group{};
    for (uint32_t a = 2; a <= 8; ++a) {
        for (uint32_t b = 2; b <= 8; ++b) {
            for (uint32_t c = 2; c <= 8; ++c) {
                for (uint32_t d = 2; d <= 8; ++d) {
                    const std::vector<uint32_t> reqs{a, b, c, d};
                    for (uint32_t cap : {8u, 12u, 16u}) {
                        auto permutation = reqs;
                        std::sort(permutation.begin(), permutation.end());
                        bool any_fit = false;
                        do {
                            if (sequence_fits(permutation, cap)) {
                                any_fit = true;
                                break;
                            }
                        } while (std::next_permutation(permutation.begin(), permutation.end()));
                        const auto groups = schedule_invariant_pack(reqs, cap);
                        std::array<uint32_t, 4> seen_steps{};
                        std::array<uint32_t, 4> seen_count{};
                        for (const auto& grp : groups) {
                            need(grp.total_steps <= cap && grp.max_gdn_endpoint <= cap,
                                 "packed group exceeded total_steps or GDN tile endpoint capacity");
                            need(sequence_fits(grp.lane_steps, cap), "packed group failed sequence_fits");
                            for (size_t i = 0; i < grp.lane_indices.size(); ++i) {
                                const uint32_t lane = grp.lane_indices[i];
                                seen_steps[lane] = grp.lane_steps[i];
                                ++seen_count[lane];
                            }
                        }
                        for (size_t lane = 0; lane < 4; ++lane) {
                            need(seen_count[lane] == 1u && seen_steps[lane] == reqs[lane],
                                 "packer truncated or duplicated a lane's logical draft width");
                        }
                        need((groups.size() == 1u) == any_fit, "greedy and exhaustive one-pass checks differ");
                        if (any_fit) ++single_group[cap];
                    }
                    ++checked_combos;
                }
            }
        }
    }
    need(checked_combos == 2401u, "expected 2,401 exhaustive 4-lane combinations");
    need(single_group[8] == 1 && single_group[12] == 69 && single_group[16] == 465,
         "unexpected number of legal single-group layouts");
    std::cout << "PASS S0 capacity & schedule-invariant repacking checks: " << checked_combos
              << " 4-lane combinations verified (3+5+2+6 rejected at endpoint=" << ep_bad
              << ", 3+5+6+2 admitted at endpoint=" << ep_good
              << ", single groups at 8/12/16 rows=" << single_group[8] << "/" << single_group[12] << "/" << single_group[16] << ")\n";
    return 0;
}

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

// Proposed 16-row generalisation of live_group_tile_fits (held until S0.5 blockers are lifted).
[[nodiscard]] constexpr bool live_group_tile_fits_general(uint32_t offset, uint32_t steps, uint32_t capacity) noexcept {
    return (capacity == 8u || capacity == 16u) &&
        steps >= 2u && steps <= 8u &&
        offset <= capacity - steps &&
        offset + live_group_tile_capacity(steps) <= capacity;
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
        const bool ok = capacity == 8u
            ? live_group_tile_fits(offset, s, 8u)
            : live_group_tile_fits_general(offset, s, capacity);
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
            const bool fits = capacity == 8u
                ? live_group_tile_fits(offset, s, 8u)
                : live_group_tile_fits_general(offset, s, capacity);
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
    first.record_round(2, 1.0);
    first.record_lane(1, 2);
    second.record_lane(16, 2);
    first.record_solo(second, 1, 4.0, 3.0);
    first.record_single(first, 1.5);
    first.record_round(1, 0.5);
    second.record_lane(9, 1);
    first.record_solo(second, 1, 2.0, 1.0);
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
    left.record_round(2, 0.25);
    left.record_lane(8, 2);
    right.record_lane(8, 2);
    left.record_solo(left, 2, 2.0, 1.5);
    left.record_solo(right, 2, 3.0, 2.0);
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
    need(total.lane_logical_width_hist[8] == 2 && total.lane_logical_width_hist[9] == 1 &&
         total.lane_logical_width_hist[16] == 1, "wide drafts must keep their exact width");
}

} // namespace

int main() {
    test_group_timing();
    // 1. Existing 8-row production contract checks.
    need(live_group_tile_capacity(2) == 2u, "tile capacity for 2");
    need(live_group_tile_capacity(3) == 4u && live_group_tile_capacity(4) == 4u, "tile capacity for 3..4");
    need(live_group_tile_capacity(5) == 8u && live_group_tile_capacity(8) == 8u, "tile capacity for 5..8");

    need(sequence_fits({4, 4}, 8u), "4+4 must fit 8-row capacity");
    need(sequence_fits({2, 2, 2, 2}, 8u), "2+2+2+2 must fit 8-row capacity");
    need(sequence_fits({5, 2}, 8u), "5+2 (endpoints 8, 7) must fit 8-row capacity");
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

    // 3. Exhaustive check over all 7^4 = 2,401 4-lane combinations in {2..8}^4 for both cap=8 and cap=16.
    size_t checked_combos = 0;
    size_t single_group_16 = 0;
    size_t exhaustive_single_group_16 = 0;
    for (uint32_t a = 2; a <= 8; ++a) {
        for (uint32_t b = 2; b <= 8; ++b) {
            for (uint32_t c = 2; c <= 8; ++c) {
                for (uint32_t d = 2; d <= 8; ++d) {
                    const std::vector<uint32_t> reqs{a, b, c, d};
                    std::array<uint32_t, 4> perm{0, 1, 2, 3};
                    bool any_perm_fits_16 = false;
                    do {
                        if (sequence_fits({reqs[perm[0]], reqs[perm[1]], reqs[perm[2]], reqs[perm[3]]}, 16u)) {
                            any_perm_fits_16 = true;
                            break;
                        }
                    } while (std::next_permutation(perm.begin(), perm.end()));
                    if (any_perm_fits_16) ++exhaustive_single_group_16;

                    for (uint32_t cap : {8u, 16u}) {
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
                        if (cap == 16u && groups.size() == 1u) ++single_group_16;
                    }
                    ++checked_combos;
                }
            }
        }
    }
    need(checked_combos == 2401u, "expected 2,401 exhaustive 4-lane combinations");
    need(exhaustive_single_group_16 == 465u && single_group_16 == 465u,
         "descending padding sort must match all 465/2,401 exhaustive single-group 16-row fits");
    std::cout << "PASS S0 capacity & schedule-invariant repacking checks: " << checked_combos
              << " 4-lane combinations verified (3+5+2+6 rejected at endpoint=" << ep_bad
              << ", 3+5+6+2 admitted at endpoint=" << ep_good
              << ", " << single_group_16 << "/2401 fit a single 16-row group)\n";
    return 0;
}

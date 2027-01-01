#include "tokspur/stack.hpp"
#include "tokspur/dflash2_checkpoint.hpp"
#include "tokspur/prefill_partition.hpp"
#include "tokspur/shared_prefix_eviction.hpp"
#include <iostream>
#include <random>

namespace {
using namespace tokspur;
#include "stores.inc"

template<class... T> void fields(T... values) { ((std::cout << ' ' << values), ...); }
template<class... T> void finish(T... values) { fields(values...); std::cout << '\n'; }

void group(std::span<const uint32_t> widths, uint32_t capacity, uint32_t bound, bool enabled) {
    const uint32_t active_cnt = uint32_t(widths.size());
    struct Prep { uint32_t slot, k; bool is_ordinary; };
    std::array<Prep, 4> preps{};
    fields("group", capacity, bound, enabled);
    for (uint32_t a = 0; a < active_cnt; ++a) {
        fields(widths[a]);
        preps[a] = {a, widths[a] - 1, widths[a] == 1};
    }
    const auto live_index = &bound;
    const bool live_grouped_decode = enabled;
    const struct { uint32_t group, fresh_groups; } live_suffix{};
    [[maybe_unused]] const struct { uint32_t rows; } group_policy{capacity};
    [[maybe_unused]] const struct {
        uint32_t rows;
        uint32_t sampled_verification_capacity() const { return rows; }
    } stack{capacity};
#include "packing.inc"
    fields("|", packed_group_cnt);
    for (uint32_t i = 0; i < packed_group_cnt; ++i) {
        fields(packed_groups[i].count);
        for (uint32_t j = 0; j < packed_groups[i].count; ++j) fields(packed_groups[i].lanes[j]);
    }
    fields(solo_verify_cnt);
    for (uint32_t i = 0; i < solo_verify_cnt; ++i) fields(solo_verify_order[i]);
    for (uint32_t i = 0; i < single_cnt; ++i) fields(single_order[i]);
    finish();
}

void groups() {
    std::array<uint32_t, 4> widths{};
    for (size_t n = 1, cases = 16; n <= 4; ++n, cases *= 16) {
        for (size_t code = 0; code < cases; ++code) {
            size_t rest = code;
            for (size_t i = 0; i < n; ++i, rest /= 16) widths[i] = 1 + rest % 16;
            for (uint32_t cap : {8, 12, 16}) {
                if (cap == 12 && !live_group_tile_fits(0, 2, cap)) continue;
                for (uint32_t bound = 0; bound <= n; ++bound)
                    group(std::span(widths).first(n), cap, bound, true);
            }
            group(std::span(widths).first(n), 8, 0, false);
        }
    }
}

void checkpoints() {
    for (size_t n : {2047, 2111, 2112, 4096, 8193, 25591, 25605, 25663, 25664, 25692, 32766, 131070})
        for (size_t page : {0, 256, 512, 1024, 2048}) for (size_t root : {0, 2048, 24576})
            for (size_t budget : {0, 2047, 2048, 25088, 25599, 25600, 131072})
                finish("cut", n, page, root, budget, "|", first_prompt_boundary(n, page, root, [=](size_t k){ return k <= budget; }));

    for (size_t n : {511, 513, 1023, 1024, 1025, 2112, 4097, 8193, 25591, 25605, 25692, 32766, 131070})
        for (size_t cap : {512, 2048, 4096}) for (size_t packet : {512, 8192})
            for (unsigned flags = 0; flags < 8; ++flags) for (size_t inherited : {0, 513, 4096}) {
                if (inherited >= n || (inherited && n > 32766)) continue;
                const PrefillPartition grid{cap, 512, bool(flags & 1), bool(flags & 2), bool(flags & 4)};
                const auto cut = first_prompt_boundary(n, 512, 0, [](size_t){ return true; });
                const auto lcp = inherited ? 0 : n / 2;
                std::vector<uint32_t> ids(n, 6);
                LivePrefillPlan plan;
                if (inherited) plan.prepare_child(grid, std::span(ids).first(inherited), ids, packet, cut);
                else if (n > 32766) plan.prepare_streamed(grid, std::move(ids), packet, cut, lcp);
                else plan.prepare_prompt(grid, std::move(ids), packet, cut, lcp, false, false);
                fields("prefill", n, cap, packet, flags, inherited, cut, lcp, "|");
                for (auto part : plan.chunks()) fields(part.rows, part.remaining_after);
                if (!inherited) {
                    const auto page = plan.page_widths(std::min<size_t>(cut, 4096));
                    const auto edit = plan.edit_widths(cut);
                    fields(bool(page), bool(edit));
                    if (page) for (auto width : *page) fields(width);
                    if (edit) for (auto width : *edit) fields(width);
                }
                finish();
            }
}

void admission() {
    struct Anchor {
        std::vector<uint32_t> tokens;
        uint64_t bytes, last_access_tick;
        uint64_t ram_bytes() const { return bytes; }
    };
    std::mt19937 rng(354);
    for (size_t i = 0; i < 2048; ++i) {
        const std::vector<uint32_t> prefix(4, 1);
        std::vector<Anchor> entries(1 + rng() % 6);
        uint64_t occupied = 0;
        for (auto& e : entries) {
            e.tokens.assign(1 + rng() % 6, 1 + rng() % 2);
            e.bytes = rng() % 16;
            e.last_access_tick = rng() % 4;
            occupied += e.bytes;
        }
        if (i % 9 == 0) occupied = 1;
        const auto budget = rng() % 64, small = rng() % 32, need = rng() % 16;
        fields("admit", occupied, budget, small, need);
        for (const auto& e : entries) fields(e.tokens.size(), e.tokens.front(), e.bytes, e.last_access_tick);
        const auto policy = short_prompt_admission(entries, 4, 6, occupied, budget, small, need);
        const auto index = shared_prefix_victim(SharedPrefixEvictionPolicy::lru, entries, prefix,
            [](const auto& e) -> const auto& { return e.tokens; }, [](const auto& e){ return e.last_access_tick; });
        finish("|", index, policy.admit, policy.victim.value_or(entries.size()));
    }
}

void drafter() {
    for (auto name : {"all", "auto", "budget", "auto8", "budget8", "auto7", "AUTO8", "all8"})
        for (unsigned k : {1, 7, 15}) for (bool measured : {false, true}) for (unsigned streak : {0, 1, 4}) {
            fields("rows", name, k, measured, streak, "|");
            try {
                const auto mode = parse_dflash2_verify_rows(name);
                mode.validate(k, measured);
                finish(mode.adaptive, mode.anchor_gate, mode.capped, mode.draft_limit(k, 15, streak));
            } catch (const FormatError&) { finish(); }
        }
    for (unsigned cap : {0, 8, 512, 1024, 2048, 4096, 4097}) for (unsigned rows : {8, 12, 16})
        for (unsigned width : {0, 2560, 2561, 4096}) for (unsigned slots : {0, 5, 16, 17}) for (bool bf : {false, true}) {
            fields("taps", cap, slots, width, rows, bf, "|");
            try {
                const auto budget = dflash2_tap_budget(cap, rows);
                fields(budget);
                const auto plan = dflash2_tap_plan(cap, slots, width, budget, rows, DFlash2TapDtype(bf));
                fields(plan.known_capacity, plan.known_bytes, plan.verify_bytes);
            } catch (const FormatError&) {}
            finish();
        }
    for (unsigned n : {1, 512, 1116, 2048, 4096}) for (unsigned rest : {0, 1, 2047, 2048, 8192})
        for (unsigned frontier : {0, 2048, 4096, 24576, 25600}) for (unsigned fork : {0, 2047, 4097, 25601}) {
            const auto future = dflash2_rows_until_capture(rest, frontier, 2048, fork, 24576, 25600);
            const auto plan = dflash2_context_commit_plan(n, future, 2048);
            finish("commit", n, rest, frontier, fork, "|", plan.keep_from, plan.discard_pending);
        }
}

void ownership() {
    ResidentFamily family;
    std::mt19937 rng(306);
    for (unsigned i = 0; i < 4096; ++i) {
        const uint32_t slot = rng() % 9;
        const bool acquire = (i % 64 < 48 && rng() % 2);
        const uint32_t cut = 2048 * (rng() % 3);
        bool ok = true;
        try {
            if (acquire) family.acquire(slot, cut);
            else family.release(slot, family.root.epoch);
        } catch (const std::logic_error&) { ok = false; }
        finish("lease", slot, acquire, cut, "|", ok, family.root.epoch, family.root.rows, family.borrowers);
    }
    for (bool empty : {false, true}) for (unsigned read : {0, 1, 2})
        for (unsigned code = 0; code < 81; ++code) {
            Stack target;
            Mtp draft;
            seed(target, draft, empty);
            target.state.refuse_read = read == 1;
            draft.state.refuse_read = read == 2;
            target.state.faults = {Fault(code % 3), Fault(code / 3 % 3)};
            draft.state.faults = {Fault(code / 9 % 3), Fault(code / 27)};
            unsigned status = 0;
            try {
                if (!restore_shared_prefix_checkpoint(target, 512, anchor_stack, &draft, 1, 511, anchor_mtp)) status = 1;
            } catch (const FormatError&) { status = 2; }
              catch (const SharedPrefixRollbackError&) { status = 3; }
            fields("restore", empty, read, code, "|", status, target.state.writes, draft.state.writes,
                   target.state.resets, draft.state.resets, target.prefix, draft.first, draft.rows);
            for (auto b : target.state.bytes) fields(unsigned(b));
            for (auto b : draft.state.bytes) fields(unsigned(b));
            finish();
        }
}
}

int main() {
    std::ios::sync_with_stdio(false);
    groups();
    checkpoints();
    admission();
    drafter();
    ownership();
    return std::cout.flush() ? 0 : 1;
}

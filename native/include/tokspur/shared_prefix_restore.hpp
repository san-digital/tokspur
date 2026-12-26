#pragma once

#include "tokspur/gguf.hpp"
#include "tokspur/resident_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tokspur {

// Leave a private suffix for the question and logits. Select just one
// checkpoint per new document, even if the input spans several packets.
template<class Fits>
[[nodiscard]] size_t first_prompt_boundary(size_t length, size_t page, size_t resident_root, Fits fits) {
    constexpr size_t tail = 64;
    if (page < 512 || length <= tail) return 0;
    const size_t floor = std::max<size_t>(2047, resident_root);
    size_t high = (length - tail) / page;
    if (high * page <= floor) return 0;
    if (fits(high * page)) return high * page;
    // Checkpoint storage grows monotonically. Find the last affordable page
    // without copying the prefix, changing the RAM budget or probing the GPU.
    size_t low = floor / page;
    --high;
    while (low < high) {
        const size_t mid = low + (high - low + 1) / 2;
        if (fits(mid * page)) low = mid;
        else high = mid - 1;
    }
    return low * page > floor ? low * page : 0;
}

// Choose the GPU-resident root for cooperative ordinary slots. Models with
// 4K prefill chunks keep the exact one-slot chunk boundaries by pinning only
// full physical chunks below the 512-row document checkpoint.
[[nodiscard]] inline uint32_t ordinary_shared_root(size_t length, size_t slice_cap, size_t page,
                                                   size_t max_prefix_tokens, bool metal4, bool one_slot_split) {
    if (one_slot_split && metal4 && slice_cap > 2048) {
        const size_t ideal = first_prompt_boundary(std::min(length, max_prefix_tokens), page, 0,
                                                   [](size_t) { return true; });
        return uint32_t(ideal / slice_cap * slice_cap);
    }
    return ResidentRows::boundary(length, metal4);
}

[[nodiscard]] inline uint32_t ordinary_shared_predecessor(size_t length, uint32_t root, size_t slice_cap) {
    const uint32_t pred = ResidentRows::predecessor(length, root);
    return (slice_cap && pred % slice_cap == 0) ? pred : 0;
}

// Materialise abbreviated checkpoints before retiring a resident GPU lineage.
// Evicted entries are cleared in place and marked for ResidentRows::retire so
// vector indices and references held by an active lookup remain valid.
template<class Anchor, class FullStackBytes, class AdmitMemory, class Materialize, class OnEvict>
void detach_resident_entries(const ResidentRows& resident, uint32_t keep,
                             std::vector<Anchor>& entries, uint64_t& occupied, uint64_t budget,
                             bool is_parked, const Anchor* pinned,
                             uint64_t& detached_retries, uint64_t& parked_skips,
                             FullStackBytes&& full_stack_bytes, AdmitMemory&& admit_memory,
                             Materialize&& materialize, OnEvict&& on_evict) {
    if (resident.rows <= keep) return;
    std::vector<size_t> order;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (&e == pinned || e.resident <= keep || !resident.valid(e, uint32_t(e.tokens.size()))) continue;
        order.push_back(i);
    }
    if (order.empty()) return;
    const auto tier = [&](const Anchor& e) -> int {
        if (e.retry_root && e.has_logits) return 2;
        if (is_parked && e.prompt_boundary && e.has_logits) return 1;
        return 0;
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto& ea = entries[a];
        const auto& eb = entries[b];
        const int ta = tier(ea), tb = tier(eb);
        if (ta != tb) return ta > tb;
        if (ea.last_access_tick != eb.last_access_tick) return ea.last_access_tick > eb.last_access_tick;
        return ea.tokens.size() > eb.tokens.size();
    });

    std::vector<size_t> detached;
    detached.reserve(order.size());
    for (const size_t idx : order) {
        auto& item = entries[idx];
        const uint32_t n = uint32_t(item.tokens.size());
        if (!n || item.resident <= keep || !resident.valid(item, n) || item.ram_bytes() == 0) continue;
        const uint64_t full = full_stack_bytes(n);
        if (full < item.stack_bytes || full > UINT64_MAX - item.mtp_bytes) {
            if (is_parked) ++parked_skips;
            continue;
        }
        const uint64_t required = full + item.mtp_bytes;
        const uint64_t extra = full - item.stack_bytes;
        if (extra > UINT64_MAX - item.ram_bytes() || item.ram_bytes() + extra > budget) {
            if (is_parked) ++parked_skips;
            continue;
        }
        bool secondary = false;
        for (const size_t prev_idx : detached) {
            const auto& prev = entries[prev_idx];
            if (is_parked) {
                if (!item.retry_root && !item.prompt_boundary &&
                    prev.tokens.size() <= item.tokens.size() &&
                    std::equal(prev.tokens.begin(), prev.tokens.end(), item.tokens.begin())) {
                    secondary = true;
                    break;
                }
            } else {
                if (item.tokens.size() <= prev.tokens.size() &&
                    std::equal(item.tokens.begin(), item.tokens.end(), prev.tokens.begin())) {
                    secondary = true;
                    break;
                }
            }
        }
        std::vector<size_t> victims;
        uint64_t freed = 0;
        if (occupied > budget || extra > budget - occupied) {
            if (secondary) {
                if (is_parked) ++parked_skips;
                continue;
            }
            const int my_tier = tier(item);
            const auto retiring_secondary = [&](size_t v) -> bool {
                const auto& cv = entries[v];
                if (cv.resident <= keep || cv.retry_root) return false;
                if (is_parked) {
                    return !cv.prompt_boundary && item.prompt_boundary &&
                        item.tokens.size() <= cv.tokens.size() &&
                        std::equal(item.tokens.begin(), item.tokens.end(), cv.tokens.begin());
                }
                return cv.tokens.size() <= item.tokens.size() &&
                    std::equal(cv.tokens.begin(), cv.tokens.end(), item.tokens.begin());
            };
            std::vector<size_t> pool;
            for (size_t v = 0; v < entries.size(); ++v) {
                const auto& cand = entries[v];
                if (v == idx || &cand == pinned || cand.ram_bytes() == 0) continue;
                // Earlier copies in this pass won priority even though they no longer borrow resident rows.
                if (std::find(detached.begin(), detached.end(), v) != detached.end()) continue;
                if (cand.resident > keep && !retiring_secondary(v)) continue;
                if (cand.retry_root && my_tier < 2) continue;
                pool.push_back(v);
            }
            const auto victim_redundant = [&](size_t v) -> bool {
                if (retiring_secondary(v)) return true;
                const auto& cv = entries[v];
                if (cv.retry_root) return false;
                for (size_t other = 0; other < entries.size(); ++other) {
                    if (other == v || entries[other].resident > keep || entries[other].ram_bytes() == 0) continue;
                    const auto& co = entries[other];
                    if (is_parked) {
                        if (!cv.prompt_boundary && co.prompt_boundary && co.tokens.size() < cv.tokens.size() &&
                            std::equal(co.tokens.begin(), co.tokens.end(), cv.tokens.begin())) return true;
                    } else {
                        if (cv.tokens.size() < co.tokens.size() &&
                            std::equal(cv.tokens.begin(), cv.tokens.end(), co.tokens.begin())) return true;
                    }
                }
                return false;
            };
            std::sort(pool.begin(), pool.end(), [&](size_t a, size_t b) {
                const bool sa = retiring_secondary(a), sb = retiring_secondary(b);
                if (sa != sb) return sa > sb;
                const bool ra = victim_redundant(a), rb = victim_redundant(b);
                if (ra != rb) return ra > rb;
                const int va = tier(entries[a]), vb = tier(entries[b]);
                if (va != vb) return va < vb;
                return entries[a].last_access_tick < entries[b].last_access_tick;
            });
            for (const size_t v : pool) {
                victims.push_back(v);
                freed += entries[v].ram_bytes();
                if (occupied - freed <= budget && extra <= budget - (occupied - freed)) break;
            }
            if (occupied - freed > budget || extra > budget - (occupied - freed)) {
                if (is_parked) ++parked_skips;
                continue;
            }
        }
        const uint64_t net_needed = required > freed ? required - freed : 0;
        if (!admit_memory(net_needed)) {
            if (is_parked) ++parked_skips;
            continue;
        }
        for (const size_t v : victims) {
            auto& victim = entries[v];
            const bool was_detached = victim.resident <= keep;
            occupied -= victim.ram_bytes();
            victim.payload = {};
            std::vector<float>().swap(victim.logits);
            std::vector<uint32_t>().swap(victim.tokens);
            victim.stack_bytes = victim.mtp_bytes = 0;
            victim.has_logits = false;
            victim.resident = UINT32_MAX;
            victim.lineage = 0;
            if (was_detached) on_evict();
        }
        if (!victims.empty() && !admit_memory(required)) {
            if (is_parked) ++parked_skips;
            continue;
        }
        decltype(item.payload) bytes;
        bytes.allocate(size_t(required));
        if (!materialize(n, item.resident,
                         item.payload.view().first(size_t(item.stack_bytes)),
                         bytes.view().first(size_t(full)))) {
            if (is_parked) ++parked_skips;
            continue;
        }
        if (item.mtp_bytes) {
            std::memcpy(bytes.view().data() + full,
                        item.payload.view().data() + item.stack_bytes,
                        size_t(item.mtp_bytes));
        }
        item.payload = std::move(bytes);
        item.stack_bytes = full;
        item.resident = 0;
        item.lineage = 0;
        occupied += extra;
        if (is_parked && item.retry_root && item.has_logits) ++detached_retries;
        detached.push_back(idx);
    }
}

// Maximum exact common prefix length (capped at max_prefix_tokens) shared with any recent session, or 0 when below boundary_tokens.
template<class RecentPrefixes>
[[nodiscard]] inline size_t shared_prefix_best_lcp(const RecentPrefixes& recent_prefixes, std::span<const uint32_t> prefix,
    size_t boundary_tokens, size_t max_prefix_tokens, std::span<const uint32_t> continuation = {}) noexcept {
    const size_t split = std::min(prefix.size(), max_prefix_tokens);
    const size_t limit = split + std::min(continuation.size(), max_prefix_tokens - split);
    if (!boundary_tokens || limit < boundary_tokens) return 0;
    size_t best = 0;
    for (const auto& prev : recent_prefixes) {
        const size_t bound = std::min(limit, prev.size());
        if (bound <= best || bound < boundary_tokens) continue;
        const size_t first = std::min(split, bound);
        size_t lcp = 0;
        while (lcp < first && prev[lcp] == prefix[lcp]) ++lcp;
        if (lcp == split) {
            while (lcp < bound && prev[lcp] == continuation[lcp - split]) ++lcp;
        }
        best = std::max(best, lcp);
        if (best == limit) break;
    }
    return best >= boundary_tokens ? best : 0;
}

// Clamps a prefill slice of length `chunk_count` starting at `abs_pos` so wide NAX prefill slices (up to 2,048 rows) do not step over a shared-prefix boundary eligible for capture.
[[nodiscard]] inline size_t clamp_chunk_to_shared_prefix_boundary(size_t chunk_count, size_t abs_pos, size_t lcp_boundary,
    size_t boundary_tokens) noexcept {
    if (!chunk_count || !boundary_tokens || lcp_boundary <= abs_pos) return chunk_count;
    const size_t target = (lcp_boundary / boundary_tokens) * boundary_tokens;
    if (target <= abs_pos || abs_pos + chunk_count <= target) return chunk_count;
    return target - abs_pos;
}

// A short prompt can occupy a spare slot, but may only evict another short
// prompt. Keep the bytes inside the ordinary shared cache budget.
struct ShortPromptAdmission {
    bool admit = false;
    std::optional<size_t> victim;
};

template<class Anchors>
[[nodiscard]] inline ShortPromptAdmission short_prompt_admission(const Anchors& anchors, size_t boundary,
        size_t capacity, uint64_t occupied, uint64_t budget, uint64_t short_budget, uint64_t needed) {
    constexpr size_t short_slots = 4;
    if (needed > budget || needed > short_budget || occupied > budget) return {};
    uint64_t used = 0;
    size_t count = 0;
    std::optional<size_t> oldest;
    for (size_t i = 0; i < anchors.size(); ++i) {
        if (anchors[i].tokens.size() >= boundary) continue;
        if (anchors[i].ram_bytes() > occupied - used) return {};
        used += anchors[i].ram_bytes();
        ++count;
        if (!oldest || anchors[i].last_access_tick < anchors[*oldest].last_access_tick) oldest = i;
    }
    if (count < short_slots && anchors.size() < capacity && occupied <= budget - needed &&
        used <= short_budget - needed) return {true, {}};
    if (!oldest) return {};
    const uint64_t freed = anchors[*oldest].ram_bytes();
    if (occupied - freed > budget - needed || used - freed > short_budget - needed) return {};
    return {true, oldest};
}

// Learn a recurring stem from an earlier prompt. Avoid a second prefill
// dispatch for short greetings or a single unmatched token at the end.
template<class Anchors>
[[nodiscard]] inline size_t short_prompt_split(const Anchors& anchors, std::span<const uint32_t> prompt,
                                              size_t boundary) noexcept {
    constexpr size_t min_prefix = 128, alignment = 32, min_tail = 8;
    if (prompt.size() < min_prefix + min_tail || prompt.size() >= boundary) return 0;
    size_t best = 0;
    for (const auto& old : anchors) {
        if (old.tokens.size() >= boundary || old.tokens.size() < min_prefix) continue;
        const size_t limit = std::min(old.tokens.size(), prompt.size());
        size_t same = 0;
        while (same < limit && old.tokens[same] == prompt[same]) ++same;
        if (same == prompt.size()) return 0;
        best = std::max(best, same);
    }
    best = std::min(best, prompt.size() - min_tail) / alignment * alignment;
    return best >= min_prefix ? best : 0;
}

// A failed rollback is fatal: the target must not continue from an uncertain target/drafter pair.
class SharedPrefixRollbackError final : public std::runtime_error {
public:
    SharedPrefixRollbackError() : std::runtime_error("shared prefix rollback failed; target state is invalid") {}
};

// Snapshot the actual checkpoint interfaces before either write. A false result permits cold prefill only after both prior states have been restored.
template<class Stack, class Mtp = std::nullptr_t>
bool restore_shared_prefix_checkpoint(Stack& stack, uint32_t target_prefix, std::span<const std::byte> stack_payload,
    Mtp* mtp = nullptr, uint32_t target_mtp_first = 1, uint32_t target_mtp_rows = 0, std::span<const std::byte> mtp_payload = {}) {
    if (stack.ssd_checkpoint_payload_bytes(target_prefix) != stack_payload.size()) return false;
    if constexpr (!std::is_same_v<Mtp, std::nullptr_t>) {
        if ((mtp ? mtp->ssd_cache_bytes(target_mtp_rows) : 0) != mtp_payload.size()) return false;
    } else if (!mtp_payload.empty()) return false;

    const uint32_t previous_prefix = stack.position();
    std::vector<std::byte> previous_stack;
    if (previous_prefix) {
        previous_stack.resize(size_t(stack.ssd_checkpoint_payload_bytes(previous_prefix)));
        if (!stack.read_ssd_checkpoint_span(0, previous_stack)) return false;
    }
    [[maybe_unused]] uint32_t previous_mtp_first = 1, previous_mtp_rows = 0;
    [[maybe_unused]] std::vector<std::byte> previous_mtp;
    if constexpr (!std::is_same_v<Mtp, std::nullptr_t>) {
        if (mtp) {
            previous_mtp_first = mtp->first_absolute_position();
            previous_mtp_rows = mtp->cache_rows();
            if (previous_mtp_rows) {
                previous_mtp.resize(size_t(mtp->ssd_cache_bytes(previous_mtp_rows)));
                if (!mtp->read_ssd_cache_span(0, previous_mtp)) return false;
            }
        }
    }
    const auto rollback = [&]() {
        bool restored = true;
        try {
            if (!previous_prefix) stack.reset();
            else restored = stack.write_ssd_checkpoint_span(previous_prefix, 0, previous_stack);
        } catch (...) { restored = false; }
        if constexpr (!std::is_same_v<Mtp, std::nullptr_t>) {
            if (mtp) {
                try {
                    if (!previous_mtp_rows) mtp->reset(previous_mtp_first);
                    else if (!mtp->write_ssd_cache_span(previous_mtp_first, previous_mtp_rows, 0, previous_mtp)) restored = false;
                } catch (...) { restored = false; }
            }
        }
        if (!restored) throw SharedPrefixRollbackError();
    };
    bool restored = false;
    try {
        restored = stack.write_ssd_checkpoint_span(target_prefix, 0, stack_payload);
        if constexpr (!std::is_same_v<Mtp, std::nullptr_t>) {
            if (restored && mtp) restored = mtp->write_ssd_cache_span(target_mtp_first, target_mtp_rows, 0, mtp_payload);
        }
    } catch (...) {
        const auto failure = std::current_exception();
        rollback();
        std::rethrow_exception(failure);
    }
    if (!restored) rollback();
    return restored;
}

} // namespace tokspur

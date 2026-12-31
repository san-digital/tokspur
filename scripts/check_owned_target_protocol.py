#!/usr/bin/env python3
"""Check the actual owned target's CPU-only request/result/entropy protocol.

This extracts a deliberately marked region from target.cpp, rather than keeping a
second validator implementation. It never loads Metal, a model or another engine.
The resulting checks do not qualify real-stack continuation or cancellation.
"""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract(source, *, include_prefill_timing=False):
    def between(start, end):
        at = source.index(start)
        return source[at : source.index(end, at)]

    parts = [
        between("void require(bool ok,", "\nJson number("),
        between("const Json& field(", "\nuint32_t choice("),
        between("void keys(", "\nJson policy_file("),
        between("// BEGIN owned target protocol:", "// END owned target protocol."),
    ]
    if include_prefill_timing:
        parts.extend(
            (
                between("using Clock =", "\ndouble milliseconds("),
                between(
                    "// BEGIN S0 width audit helpers.", "// END S0 width audit helpers."
                ),
                between("Json number(", "\n#ifdef TOKSPUR_PRIVATE_GROUPED_MM"),
                between(
                    "Json prefill_timing_json(", "\nJson verify_nax_batch_metadata("
                ),
            )
        )
    return "\n".join(parts)


PREFILL_TIMING_CHECKS = r"""
void check_saved_prefill_timing() {
    SavedPrefillTiming saved;
    const auto empty = prefill_timing_json(PrefillTiming{}).dump();
    require(prefill_timing_record(saved).dump() == empty, "initial prefill timing differs");
    PrefillTiming sample;
    for (size_t i = 0; i <= PrefillTiming::max_recorded_chunks; ++i) {
        PrefillChunkTiming chunk{};
        chunk.tokens = 512;
        chunk.wall_ms = 0.25 + i;
        if (i == 1) chunk.stack_command = CommandTiming{1, 2, 3, 4, 0.5};
        sample.add(chunk);
    }
    const auto expected = prefill_timing_json(sample).dump();
    saved = std::move(sample);
    const auto& first = prefill_timing_record(saved);
    require(first.dump() == expected, "replacement prefill timing differs");
    const auto& chunks = field(first, "recorded_chunks").array();
    require(chunks.size() == PrefillTiming::max_recorded_chunks && field(chunks[0], "stack_command").is_null(), "missing command timing or chunk bound differs");
    const auto& command = field(chunks[1], "stack_command");
    require(field(command, "host_record_ms").unsigned_integer() == 1 && field(command, "host_flush_ms").unsigned_integer() == 2 &&
        field(command, "host_commit_ms").unsigned_integer() == 3 && field(command, "host_wait_and_check_ms").unsigned_integer() == 4 &&
        field(command, "metal_schedule_ms").number_lexeme() == "0.5", "prefill command clocks differ");
    require(!chunks[2].find("stack_command"), "later chunks reported command clocks");
    PrefillTiming missing_clock;
    PrefillChunkTiming only_host;
    only_host.stack_command.emplace();
    missing_clock.add(only_host);
    const auto host_record = prefill_timing_json(missing_clock);
    require(field(field(field(host_record, "recorded_chunks").array().front(), "stack_command"), "metal_schedule_ms").is_null(), "missing Metal scheduling clock reported as zero");
    const auto* entries = first.object().data();
    require(prefill_timing_record(saved).object().data() == entries, "continuation rebuilt the prefill timing");
    saved = PrefillTiming{};
    require(prefill_timing_record(saved).dump() == empty, "reset retained a previous prefill timing");
}
"""


# Only the standalone protocol harness runs the S0 checks. The lookup and HC fixtures reuse CHECKS.
S0_DIAGNOSTIC_CHECKS = r"""
void check_s0_widths() {
    constexpr uint32_t context = 32768u, prefix = context - 16u;
    uint32_t position = prefix, last_token = 19u;
    for (const uint32_t width : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u}) {
        uint32_t staged = 0;
        for (uint32_t it = 0; it < 18; ++it) {
            s0_prepare_bench_sample(it, [&] { position = prefix; last_token = 19u; return true; }, [&] {
                require(position + width <= context && last_token == 19u, "staging used the previous width's prefix");
                ++staged;
            });
            require(position == prefix && staged == 1, "timed input was restaged or not restored");
            position += width;
            last_token = 23u + width;
        }
    }
    refuses([] { s0_prepare_bench_sample(0, [] { return false; }, [] { throw std::runtime_error("staged after failed restore"); }); },
        "width benchmark accepted a failed restore");

    const QsaShape flash{2560, 24, 2, 256, 4, 128, 64, 4, 2048, context};
    const QsaShape qwen{2048, 16, 2, 256, 4, 128, 64, 4, 2048, context};
    const Json g12("g12"), one("per_row_splits1"), eight("per_row_splits8");
    auto smaller = flash;
    smaller.query_heads = 12;
    smaller.kv_heads = 1;
    refuses([&] { S0WidthQsa(smaller, &one).route(2048, 4, true); }, "12x1 geometry accepted a Flash control");
    auto short_budget = flash;
    short_budget.token_budget = 1024;
    refuses([&] { S0WidthQsa(short_budget, &eight).route(2048, 4, true); }, "unsupported budget silently fell back to one split");
    const auto check_route = [](const Json& route, const char* mode, uint32_t splits, bool fused) {
        require(field(route, "mode").string() == mode && field(route, "gate_fused").boolean() == fused &&
            (splits ? field(route, "splits").unsigned_integer() == splits : field(route, "splits").is_null()), "incorrect QSA route");
    };
    {
        const S0WidthQsa qsa(flash, nullptr);
        check_route(qsa.route(2048, 8, true), "g12", 16, false);
        check_route(qsa.route(2048, 16, true), "g12", 8, false);
        check_route(qsa.route(2048, 4, false), "non_nax", 0, false);
        require(qsa.flash_mode(qsa.route(2048, 4, false)).is_null(), "reported G12 without a NAX verifier");
    }
    {
        const S0WidthQsa qsa(qwen, nullptr);
        check_route(qsa.route(2047, 4, false), "non_nax", 0, false);
        check_route(qsa.route(2048, 4, true), "per_row_splits8", 8, true);
        require(qsa.flash_mode(qsa.route(2048, 4, true)).is_null(), "reported Flash mode for Qwen4");
    }
    {
        const S0WidthQsa qsa(flash, &one);
        check_route(qsa.route(2048, 4, true), "per_row_splits1", 1, false);
        require(qsa_nax_attention_dispatches(2048, 4, flash, true) == 1, "single-split launch count");
    }
    {
        const S0WidthQsa qsa(flash, &eight);
        check_route(qsa.route(2048, 1, true), "non_nax", 0, false);
        check_route(qsa.route(2048, 4, true), "per_row_splits8", 8, true);
        require(qsa.flash_mode(qsa.route(2048, 4, true)).string() == eight.string() &&
            qsa_nax_attention_dispatches(2048, 4, flash, true) == 2, "split reduction route");
        refuses([&] { qsa.route(2047, 4, true); }, "short grouped lane silently fell back to one split");
    }
    for (const auto& shape : {flash, qwen}) {
        const S0WidthQsa canonical(shape, nullptr, true);
        for (const auto prefix : {1u, 32u, 33u, 224u, 225u}) {
            check_route(canonical.route(prefix - 1, 1, true), "per_row_splits8", 8, true);
            require(qsa_nax_attention_dispatches(prefix - 1, 1, shape, true, true) == 2, "canonical short split reduction skipped");
        }
    }
    for (const auto* mode : {&g12, &one, &eight}) {
        refuses([&] { S0WidthQsa(flash, mode).route(2048, 4, false); }, "forced mode accepted without verifier support");
        refuses([&] { S0WidthQsa(qwen, mode).route(2048, 4, true); }, "Qwen4 accepted a Flash control");
        require(flash_verify_per_row_qsa_diag() == FlashVerifyPerRowQsaDiag::off, "diagnostic mode leaked after refusal");
    }
}
void check_post_reply() {
    const std::string done = R"({"event":"done"})";
    std::ostringstream wire;
    TargetReply first;
    first.finish(wire, done);
    require(first.closed && wire.str() == done + "\n", "command still open during prefetch");
    require(!optional_cache_copy([]() -> bool { throw FormatError("unexpected EOF during embedding tensor pread"); }),
            "failed optional read published");
    require(!optional_cache_copy([]() -> bool { throw std::bad_alloc(); }), "failed snapshot allocation published");
    require(!optional_cache_copy([] { return false; }), "incomplete snapshot published");
    refuses([&] { first.finish(wire, "error"); }, "diagnostic cleanup sent a second terminal event");
    require(wire.str() == done + "\n", "post-reply failure changed the wire");
    TargetReply second;
    require(!second.closed && optional_cache_copy([] { return true; }), "next command could not prepare a snapshot");
    second.finish(wire, done);
    require(second.closed && wire.str() == done + "\n" + done + "\n", "subsequent command did not finish cleanly");

    TargetReply failed;
    std::ostringstream broken;
    broken.setstate(std::ios::badbit);
    refuses([&] { failed.finish(broken, done); }, "broken terminal write succeeded");
    require(failed.closed, "failed terminal write allowed an error reply");
    bool driver_failed = false;
    try {
        static_cast<void>(optional_cache_copy([]() -> bool { throw std::runtime_error("driver failure"); }));
    } catch (const std::runtime_error&) {
        driver_failed = true;
    }
    require(driver_failed, "worker reused after driver failure");

    constexpr uint64_t mib = 1ull << 20, budget = 384 * mib;
    const ParkedUsage full{300 * mib, 0};
    require(!full.can_stage(budget, 200 * mib), "snapshot overcommitted a nearly full cache");
    require(full.can_stage(budget, 84 * mib) && !full.can_stage(budget, 84 * mib + 1), "snapshot admission boundary changed");
    require(!ParkedUsage{budget + 1, 0}.can_stage(budget, 1), "over-budget lane charge wrapped");
    const ParkedUsage on_entry{300 * mib, 84 * mib};
    require(on_entry.total() == budget && !on_entry.can_stage(budget, 1), "idle snapshot missing from parking charge");
    require(ParkedUsage{budget, 0}.total() == on_entry.total(), "snapshot transfer charged the payload twice");
}

void check_s0_diagnostics() {
    check_s0_widths();
    S0LogitTotals boundary, rollback;
    boundary.add(0, 0);
    rollback.add(1, 1);
    rollback.add(0, 0);
    boundary.add(rollback.bit_mismatches, rollback.max_ulp);
    require(boundary.bit_mismatches == 1 && boundary.max_ulp == 1, "rollback-only logit drift missing from boundary audit");
    boundary.add(2, 3);
    boundary.add(1, 1);
    require(boundary.bit_mismatches == 4 && boundary.max_ulp == 3, "boundary audit lost an earlier maximum");
    require(!s0_layer_mask_control(true, nullptr, nullptr), "ordinary SSD worker enabled mask changes");
    for (const char* mask : {"0xff", "0x00"}) {
        refuses([&] { s0_layer_mask_control(true, mask, nullptr); }, "persistent prefix accepted with an explicit initial mask");
        require(!s0_layer_mask_control(false, mask, nullptr), "initial mask enabled runtime changes");
        require(s0_layer_mask_control(false, mask, "1"), "RAM-only mask sweep refused");
    }
    for (const char* opt_in : {"1", "0", ""}) {
        refuses([&] { s0_layer_mask_control(true, nullptr, opt_in); }, "persistent prefix accepted with a runtime mask control");
    }
    for (const size_t capacity : {8, 512, 4096}) {
        for (size_t total = 1; total <= 3 * capacity + 2; ++total) {
            for (size_t off = 0; off < total; off += capacity) {
                require(known_score_rows(capacity, total - off) == std::min(capacity, total - off),
                        "scoring changed the serving chunk boundary");
            }
        }
    }
    refuses([&] { known_score_rows(4096, 0); }, "empty prefill score accepted");
    refuses([&] { known_score_rows(0, 1); }, "zero scoring capacity accepted");
    const auto solo = parse_json(R"({"s0_width_audit":true})");
    const auto short_plan = s0_width_plan(solo, 2, 18, 0, 10, false);
    require(!short_plan.slots && short_plan.reference_steps == 16 && !short_plan.run_boundary && !short_plan.only_boundary,
        "ordinary width-eight audit plan changed");
    refuses([&] { s0_width_plan(solo, 3, 18, 8, 10, false); }, "serial reference past context accepted");
    refuses([&] { s0_width_plan(solo, 2, 18, 8, 10, true); }, "full width-16 probe past context accepted");
    require(s0_width_plan(solo, 2, 19, 8, 10, true).reference_steps == 17, "width-16 post-commit reference missing");
    const auto sweep = parse_json(R"({"packet_boundary_2033_2052":true})");
    const auto only = parse_json(R"({"only_packet_boundary":true})");
    const auto both = parse_json(R"({"packet_boundary_2033_2052":true,"only_packet_boundary":true})");
    for (const auto* body : {&sweep, &only, &both}) {
        const auto plan = s0_width_plan(*body, 2032, 2068, 8, 10, true);
        require(plan.run_boundary && plan.only_boundary == (body != &sweep), "packet sweep selection differs");
        refuses([&] { s0_width_plan(*body, 2048, 8192, 8, 10, true); }, "wrong sweep prefix accepted");
        refuses([&] { s0_width_plan(*body, 2032, 2067, 8, 10, true); }, "sweep past context accepted");
    }
    for (const char* request : {R"({"only_packet_boundary":true,"packet_boundary_2033_2052":false})",
                                R"({"only_packet_boundary":true,"live_group_prompts":[[0],[1],[2],[3]]})",
                                R"({"packet_boundary_2033_2052":1})", R"({"only_packet_boundary":"yes"})"}) {
        refuses([&] { s0_width_plan(parse_json(request), 2032, 8192, 8, 10, true); }, "invalid packet sweep accepted");
    }
    const auto group = parse_json(R"({"s0_width_audit":true,"live_group_prompts":[[0,9],[1],[2],[3]]})");
    const auto slots = s0_width_plan(group, 2, 18, 8, 10, false).slots;
    require(slots && (*slots)[0] == std::vector<uint32_t>({0, 9}) && (*slots)[3].front() == 3, "grouped prompt order or bounds changed");
    refuses([&] { s0_width_plan(group, 2, 18, 0, 10, false); }, "grouped audit accepted a zero prefill stride");
    for (const char* prompts : {"[[1],[2],[3]]", "[[1],[2],[3],[]]", "[[1],[2],[3],[1,2,3]]", "[[1],[2],[3],[10]]", "[[1],[2],[3],[4294967296]]"}) {
        const auto bad = parse_json(std::string(R"({"live_group_prompts":)") + prompts + "}");
        refuses([&] { s0_width_plan(bad, 2, 18, 8, 10, false); }, "invalid grouped audit prompt accepted");
    }
}
"""

CHECKS = r"""
struct FakeResult { std::vector<float> logits; };
int checks = 0, parked_checks = 0;
void check(bool condition, const char* label) {
    ++checks; if (!condition) throw std::runtime_error(label);
}
template<class F> void refuses(F action, const char* label) {
    bool refused = false;
    try { action(); } catch (const FormatError&) { refused = true; }
    check(refused, label);
}
Request parse(std::string_view body, uint32_t prefix = 0, bool has_logits = false,
              bool continuable = false, bool allow = false, uint32_t small = 0,
              uint32_t block = 0, bool sampling_matches = true) {
    return request(parse_json(body), prefix, small, block, allow, has_logits, continuable, sampling_matches);
}
struct FakeParkedLane { std::vector<uint32_t> tokens; bool has_logits; TargetSampling lane_sampling;
    bool retry_boundary = false, retry_root = false;
    uint64_t last_access_tick = 0;
    bool prompt_boundary = false;
    uint64_t bytes = 10;
    uint64_t ram_bytes() const { return bytes; }
};
void check_parked_lanes() {
    const auto input = [](std::string_view body, bool enabled = true, bool ssd_enabled = false) {
        return request(parse_json(body), 0, 0, 0, false, false, false, true, 0, false, false,
            8, false, false, 0, false, false, false, false, 65536, enabled, 0, ssd_enabled);
    };
    auto short_job = input(R"({"tokens":[2,4,6,8],"generate":0,"reset":true,"seed":7})");
    auto long_job = input(R"({"tokens":[2,4],"lane_prompt":[2,4,6,8],"generate":0,"reset":true,"seed":7})");
    const auto ssd_only_long = input(R"({"tokens":[2,4],"lane_prompt":[2,4,6,8],"generate":0,"reset":true,"seed":7})", false, true);
    check(ssd_only_long.lane_prompt == std::vector<uint32_t>({2, 4, 6, 8}), "SSD-only worker accepts lane_prompt");
    refuses([&] { input(R"({"tokens":[2,4],"lane_prompt":[2,4,6,8],"generate":0,"reset":true,"seed":7})", false, false); }, "lane_prompt requires parked or SSD consent");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":true,"lane_inherit_seed":true})", false, true); }, "SSD-only worker refuses seed inheritance");
    const auto inherited = input(R"({"tokens":[2,4,6,8],"generate":0,"reset":true,"seed":9,"lane_inherit_seed":true})");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":true,"lane_inherit_seed":false})"); }, "false seed inheritance was accepted");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":true,"lane_inherit_seed":true})", false); }, "seed inheritance requires parked worker");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":false,"lane_inherit_seed":true})"); }, "append cannot adopt parked entropy");
    const auto same = short_job.sampling;
    auto other = same; other.seed = 99;
    auto retuned = same; retuned.policy.top_k = 3;
    constexpr size_t unlimited = std::numeric_limits<size_t>::max();
    ParkedLanes<FakeParkedLane> parked;
    parked.lanes = {{{2,4}, false, same}, {{2,4,6}, true, retuned}};
    check(parked.find(short_job, unlimited) == std::pair<size_t, ParkedMatch>{0, ParkedMatch::without_logits}, "one-packet hit with a longer retuned neighbor");
    short_job.lane_inherit_seed = true;
    check(parked.find(short_job, unlimited).first == 0, "seed inheritance cannot match a changed policy");
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    check(parked.find(long_job, unlimited).second == ParkedMatch::miss, "packet boundary must retain required logits");
    parked.lanes[0].has_logits = true;
    check(parked.find(long_job, unlimited).second == ParkedMatch::with_logits, "packet boundary publishes saved logits");
    parked.lanes[0].has_logits = false; long_job.final_logits = true; long_job.prefill_final = false;
    check(parked.find(long_job, unlimited).second == ParkedMatch::without_logits, "deferred packet boundary requires no logits");
#endif
    parked.lanes.push_back({{2,4,6}, false, same});
    check(parked.find(long_job, unlimited) == std::pair<size_t, ParkedMatch>{2, ParkedMatch::without_logits}, "past-packet restoration defers logits");
    // A live point may be inside the longest matching parked history.
    check(parked.find(short_job, 1).second == ParkedMatch::miss, "no match below the first parked prefix");
    check(parked.find(short_job, 2).first == 0, "a live cut must skip the longer parked history");
    check(parked.find(short_job, 3).first == 2, "the prefix ending exactly at the live cut is eligible");
    parked.lanes.push_back({{2,4,6}, false, other});
    check(parked.find(long_job, unlimited).first == 2, "explicit seed selects its own stream");
    check(parked.find(inherited, unlimited).second == ParkedMatch::miss, "ambiguous identical histories cannot adopt a seed");
    parked.lanes.pop_back();
    check(parked.find(inherited, unlimited).first == 2, "unique longest history can adopt its seed");
    parked.lanes.push_back({{2,4,6,8}, true, same});
    check(parked.find(long_job, unlimited).first == 2, "a parked conversation cannot consume the final input");
    auto retry = input(R"({"tokens":[2,4],"lane_prompt":[2,4,6,8],"generate":0,"reset":true,"seed":9,"retry_prompt":false})");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":true,"retry_prompt":true})", false); }, "unnegotiated retry");
    refuses([&] { input(R"({"tokens":[2],"generate":0,"reset":false,"retry_prompt":true})"); }, "retry on append");
    auto& root = parked.lanes.back();
    check(!retry.exact_retry_match(root), "unrelated boundary");
    auto repeat = retry;
    auto prompt = root;
    repeat.sampling.policy.temperature = 0;
    prompt.lane_sampling.policy.temperature = 0;
    check(!repeat.exact_retry_match(prompt), "continuation cannot supply prompt logits");
    prompt.prompt_boundary = true;
    check(repeat.exact_retry_match(prompt), "greedy prompt hit with a fresh seed");
    check(!repeat.exact_retry_match(prompt, prompt.tokens.size() - 1), "repeat crossed the live restore ceiling");
    auto capture = repeat;
    capture.retry_prompt = true;
    check(!capture.exact_retry_match(prompt), "an explicit retry root cannot use an ordinary boundary");
    auto packet = repeat;
    packet.tokens = packet.lane_prompt;
    packet.lane_prompt.clear();
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    packet.final_logits = true;
    packet.prefill_final = false;
    check(!packet.exact_retry_match(prompt), "a non-final packet needs the rest of the prompt");
    packet.prefill_final = true;
    check(packet.exact_retry_match(prompt), "single packet prompt hit");
    packet.tokens.back() = 11;
    check(!packet.exact_retry_match(prompt), "different last token");
    packet.tokens = prompt.tokens;
#else
    check(!packet.exact_retry_match(prompt), "legacy prefill does not emit logits");
#endif
    packet = repeat;
    packet.retry_prompt.reset();
    check(!packet.exact_retry_match(prompt), "exact prompt restore needs negotiation");
    prompt.has_logits = false;
    check(!repeat.exact_retry_match(prompt), "greedy repeat needs saved logits");
    prompt.has_logits = true;
    prompt.lane_sampling.policy.top_k += 1;
    check(!repeat.exact_retry_match(prompt), "retuned policy");
    prompt.lane_sampling.policy.top_k = repeat.sampling.policy.top_k;
    repeat.sampling.policy.temperature = prompt.lane_sampling.policy.temperature = 0.7;
    check(!repeat.exact_retry_match(prompt), "ordinary sampled request");
    root.retry_boundary = root.retry_root = true;
    check(retry.exact_retry_match(root) && !long_job.exact_retry_match(root), "retry requires explicit opt-in");
    root.has_logits = false;
    check(!retry.exact_retry_match(root), "retry requires cached logits");
    root.has_logits = true;
    retry.lane_prompt.back() = 9;
    check(!retry.exact_retry_match(root), "partial prompt incorrectly matched");
    const std::vector<FakeParkedLane> active{root, {{2,4,6,8,10}, true, same}};
    const std::vector<uint32_t> next{2,4,6,8,10,12};
    auto plan = plan_parked_lane_admission(active, 20, 20, next, true, same, 10);
    check(plan.pre_copy_evictions == std::vector<size_t>{1}, "a tool call must retain the retry root");
    auto competing = active;
    competing[1].last_access_tick = root.last_access_tick + 1;
    const std::vector<uint32_t> unrelated{8,4,2};
    plan = plan_parked_lane_admission(competing, 20, 20, unrelated, true, same, 10);
    check(plan.pre_copy_evictions == std::vector<size_t>{1}, "a different template preserves the last retry root");
    competing[1].retry_root = true;
    plan = plan_parked_lane_admission(competing, 20, 20, unrelated, true, same, 10);
    check(plan.pre_copy_evictions == std::vector<size_t>{0}, "older retries still yield space");
    plan = plan_parked_lane_admission(competing, 20, 20, unrelated, true, same, 20);
    check(plan.pre_copy_evictions == std::vector<size_t>({0,1}), "retry retention may not exceed the cache budget");
    FakeParkedLane old_unrelated{{9,9}, true, same};
    old_unrelated.last_access_tick = 1;
    FakeParkedLane pb_prefix{{2,4,6,8}, true, same};
    pb_prefix.prompt_boundary = true;
    pb_prefix.last_access_tick = 5;
    const std::vector<FakeParkedLane> with_pb{old_unrelated, pb_prefix};
    plan = plan_parked_lane_admission(with_pb, 20, 20, next, false, same, 10, nullptr, {.is_prompt_boundary = false});
    check(plan.pre_copy_evictions == std::vector<size_t>{0}, "turn tail preserves prompt-boundary checkpoint by evicting older unrelated lane");
    plan = plan_parked_lane_admission(with_pb, 20, 20, next, true, same, 10, nullptr, {.is_prompt_boundary = true});
    check(plan.pre_copy_evictions == std::vector<size_t>{1}, "later prompt boundary supersedes earlier non-root prompt boundary");
    plan = plan_parked_lane_admission(std::vector<FakeParkedLane>{pb_prefix}, 10, 10, next, false, same, 10, nullptr, {.is_prompt_boundary = false});
    check(plan.pre_copy_evictions == std::vector<size_t>{0}, "prompt-boundary checkpoint still yields when no older lane exists");
    parked.bytes = 237;
    check(parked.reclaim() == 237 && parked.bytes == 0 && parked.lanes.empty() && parked.evictions == 4, "parked reclaim must release every accounted entry");
    check(parked.reclaim() == 0 && parked.evictions == 4, "repeated parked reclaim must be idempotent");

    // sync_parked_lane_tokens lifecycle checks: cold, SSD restore, RAM restore, continuation, and overflow guard.
    const std::vector<Json> gen_one{Json::integer(99)};
    // (a) Cold prefill -> gen
    std::vector<uint32_t> lt_cold;
    bool lt_cold_valid = true;
    const std::vector<uint32_t> prompt_a{10, 20, 30, 40};
    sync_parked_lane_tokens(lt_cold, lt_cold_valid, prompt_a, gen_one, 0, 0, 5);
    check(lt_cold_valid && lt_cold == (std::vector<uint32_t>{10, 20, 30, 40, 99}), "cold prefill lane_tokens sync mismatch");

    // (b) job.reset SSD restore (prefix 3 tokens, suffix 2 tokens) -> gen
    std::vector<uint32_t> lt_ssd{10, 20, 30};
    bool lt_ssd_valid = true;
    const std::vector<uint32_t> prompt_b{10, 20, 30, 41, 42};
    sync_parked_lane_tokens(lt_ssd, lt_ssd_valid, prompt_b, gen_one, 0, 3, 6);
    check(lt_ssd_valid && lt_ssd == (std::vector<uint32_t>{10, 20, 30, 41, 42, 99}), "SSD restore double-appended or dropped suffix tokens");

    // (c) RAM restore (prefix 3 tokens, suffix 2 tokens) -> gen
    std::vector<uint32_t> lt_ram{10, 20, 30};
    bool lt_ram_valid = true;
    sync_parked_lane_tokens(lt_ram, lt_ram_valid, prompt_b, gen_one, 3, 0, 6);
    check(lt_ram_valid && lt_ram == (std::vector<uint32_t>{10, 20, 30, 41, 42, 99}), "RAM restore lane_tokens sync mismatch");

    // (d) Continuation (!job.reset): appends only new turn tokens + generated
    const std::vector<uint32_t> turn_2{50, 51};
    sync_parked_lane_tokens(lt_ssd, lt_ssd_valid, turn_2, gen_one, 0, 0, 9);
    check(lt_ssd_valid && lt_ssd == (std::vector<uint32_t>{10, 20, 30, 41, 42, 99, 50, 51, 99}), "continuation lane_tokens sync mismatch");

    // Overflow guard: lane_tokens.size() > stack_position clears lane_tokens and invalidates
    std::vector<uint32_t> lt_over{10, 20, 30};
    bool lt_over_valid = true;
    sync_parked_lane_tokens(lt_over, lt_over_valid, turn_2, gen_one, 0, 0, 5);
    check(!lt_over_valid && lt_over.empty(), "overflow guard failed to clear oversized lane_tokens");
}
// Which saved conversations a park may evict once the budget is short.
// These lanes hold ten bytes a token.
void check_parked_lane_victims() {
    const auto job = [](std::string_view body) {
        return request(parse_json(body), 0, 0, 0, false, false, false, true, 0, false, false,
            8, false, false, 0, false, false, false, false, 65536, true);
    };
    const auto same = job(R"({"tokens":[2],"generate":0,"reset":true,"seed":7})").sampling;
    const auto lane = [&](std::vector<uint32_t> tokens, uint64_t tick) {
        FakeParkedLane out{std::move(tokens), true, same};
        out.last_access_tick = tick;
        out.bytes = 10 * out.tokens.size();
        return out;
    };
    const auto plan = [&](const std::vector<FakeParkedLane>& lanes, uint64_t budget, const std::vector<uint32_t>& live,
                          const Request* incoming = nullptr,
                          size_t ceiling = std::numeric_limits<size_t>::max()) {
        uint64_t parked_bytes = 0;
        for (const auto& saved : lanes) parked_bytes += saved.ram_bytes();
        return plan_parked_lane_admission(lanes, parked_bytes, budget, live, true, same, 10 * live.size(), incoming,
            {.restore_ceiling = ceiling});
    };
    const auto evicts = [](const ParkedLanePlan& made, std::vector<size_t> victims) {
        return !made.budget_exceeded && !made.skip_without_penalty && !made.refresh_exact_index &&
            made.pre_copy_evictions == victims;
    };
    // The one refusal the worker knows: it falls back to the SSD and counts a skip.
    const auto refuses_park = [](const ParkedLanePlan& made) {
        return made.budget_exceeded && !made.skip_without_penalty && !made.refresh_exact_index &&
            made.pre_copy_evictions.empty() && !made.pre_copy_reclaimed_bytes;
    };
    // A conversation saved at the end of its prompt and after its turn, the
    // requests that return to it, and unrelated lanes.
    const std::vector<uint32_t> head{1,3,5}, prompt{1,3,5,7,9,11}, turn{1,3,5,7,9,11,13,15};
    const std::vector<uint32_t> other{21,23,25,27}, spare{31,33,35,37,39,41};
    const std::vector<uint32_t> short_live{2,4,6}, mid_live{2,4,6,8,10}, long_live{2,4,6,8,10,12,14,16,18};
    const auto returning = job(R"({"tokens":[1,3],"lane_prompt":[1,3,5,7,9,11,13,15,17,19],"generate":0,"reset":true,"seed":7})");
    const auto edited = job(R"({"tokens":[1,3],"lane_prompt":[1,3,5,7,9,11,14,16,18],"generate":0,"reset":true,"seed":7})");
    const auto stranger = job(R"({"tokens":[40,42],"generate":0,"reset":true,"seed":7})");
    const auto direct = request(parse_json(R"({"tokens":[1,3,5,7,9,11,13,15,17],"generate":0,"reset":true,"seed":7})"),
        0, 0, 0, false, false, false);
    const auto verifier = job(R"({"tokens":[1,3],"lane_prompt":[1,3,5,7,9,11,13,15,17,19],"generate":0,"reset":true,"seed":7,"transient_verifier":true})");

    // The incoming job's resume point makes no room, even as the oldest lane.
    std::vector<FakeParkedLane> saved{lane(turn, 1)};
    check(refuses_park(plan({}, 50, long_live)), "a lane larger than the budget is refused");
    check(refuses_park(plan(saved, 100, long_live, &returning)), "a park may not evict the lane its incoming job resumes");
    saved = {lane(turn, 1), lane(other, 2)};
    check(evicts(plan(saved, 170, long_live, &returning), {1}), "a newer lane makes room in place of the resumed one");
    check(evicts(plan(saved, 170, long_live, &verifier), {0}), "a transient verifier keeps nothing");
    saved = {lane(prompt, 1), lane(other, 2), lane(turn, 3)};
    check(evicts(plan(saved, 240, long_live, &edited), {1}), "an edited turn resumes from its prompt, which stays");
    check(evicts(plan(saved, 240, long_live, &returning), {0}), "the resumed conversation's other lane is not kept");
    check(evicts(plan(saved, 240, long_live, &returning, 7), {1}), "a restore ceiling moves the resume point to the earlier lane");
    check(evicts(plan(saved, 240, long_live, &returning, 8), {0}), "a lane exactly at the restore ceiling is still the resume point");
    saved = {lane(mid_live, 1), lane(turn, 2)};
    check(refuses_park(plan(saved, 160, long_live, &returning)), "a refused park leaves the outgoing conversation its earlier point");

    // Only a refusal that keeping the resume point caused is counted as one.
    saved = {lane(turn, 1)};
    check(plan(saved, 100, long_live, &returning).refused_for_resume, "a park refused for the resume point says so");
    check(!plan(saved, 50, long_live, &returning).refused_for_resume, "a lane larger than the budget is not refused for the resume point");
    check(!plan(saved, 100, long_live, &verifier).refused_for_resume && evicts(plan(saved, 100, long_live, &direct), {0}),
        "a transient verifier and a request without known prefill leave the old lane available for eviction");
    saved = {lane(turn, 1), lane(other, 2)};
    check(!plan(saved, 170, long_live, &returning).refused_for_resume, "a park that finds room is not refused");

    // Keeping the resumed lane may not free more bytes than giving it up.
    saved = {lane(prompt, 1), lane(turn, 2)};
    check(evicts(plan(saved, 220, long_live, &edited), {0}), "the resumed lane goes when keeping it would free more bytes");
    saved = {lane(prompt, 1), lane(spare, 2)};
    check(evicts(plan(saved, 200, long_live, &edited), {1}), "a lane of equal size makes room for the resumed one");

    // A negotiated retry resumes from its whole saved prompt.
    saved = {lane(prompt, 1), lane(other, 2)};
    saved[0].retry_boundary = true;
    const auto retry = job(R"({"tokens":[1,3],"lane_prompt":[1,3,5,7,9,11],"generate":0,"reset":true,"seed":7,"retry_prompt":false})");
    check(retry.exact_retry_match(saved[0]) && evicts(plan(saved, 150, long_live, &retry), {1}), "a prompt about to be retried stays");
    check(evicts(plan(saved, 150, long_live, &retry, 5), {0}), "a retry cannot keep a prompt above the restore ceiling");
    check(evicts(plan(saved, 120, {1,3,5,7}, &retry), {1}), "a prompt about to be retried stays under a live lane it extends");
    saved = {lane(head, 1), lane(prompt, 2), lane(other, 3)};
    saved[1].retry_boundary = true;
    check(evicts(plan(saved, 200, long_live, &retry), {0}), "a retry keeps its whole saved prompt and not the prefix beside it");
    saved = {lane(head, 1), lane({51,53}, 2), lane(prompt, 3)};
    saved[2].retry_boundary = true;
    check(evicts(plan(saved, 190, long_live, &retry, 5), {1}), "a retry above the restore ceiling resumes from the prefix under it");

    // The job restores the lane being parked in place of a shorter prefix.
    saved = {lane(prompt, 1)};
    saved[0].retry_boundary = saved[0].retry_root = true;
    check(evicts(plan(saved, 100, turn, &returning), {0}), "a capped root yields to the longer live lane its job restores");
    check(refuses_park(plan(saved, 100, turn, &returning, 7)), "a root below the restore ceiling stays when the live lane is above it");
    check(evicts(plan(saved, 100, turn, &returning, 8), {0}), "a live lane exactly at the restore ceiling still replaces the root");
    saved = {lane(turn, 1), lane(other, 2)};
    check(evicts(plan(saved, 150, prompt, &returning), {1}), "a live lane shorter than the resume point does not replace it");
    saved[0].lane_sampling.seed = 99;
    const auto inheriting = job(R"({"tokens":[1,3],"lane_prompt":[1,3,5,7,9,11,13,15,17,19],"generate":0,"reset":true,"seed":7,"lane_inherit_seed":true})");
    check(evicts(plan(saved, 160, turn, &inheriting), {0}), "an equal lane of another stream is not kept beside the live one");
    check(evicts(plan({lane(other, 1)}, 100, turn, &returning), {0}), "a lane its job extends parks over an unrelated one");

    // Everything else keeps the order it had: superseded lanes, then age.
    saved = {lane(turn, 1), lane(other, 2)};
    check(evicts(plan(saved, 210, short_live, &returning), {}), "nothing changes while everything fits");
    check(evicts(plan(saved, 130, short_live), {0}), "with no incoming job the oldest lane goes, whatever its size");
    check(evicts(plan(saved, 130, short_live, &stranger), {0}), "an unrelated incoming job keeps nothing");
    saved = {lane(other, 1), lane(prompt, 2), lane(turn, 3)};
    check(evicts(plan(saved, 200, short_live), {0}), "a conversation's earlier point waits its turn by age");
    saved = {lane(prompt, 1)};
    const auto abandoned = plan(saved, 100, turn, &edited);
    check(abandoned.skip_without_penalty && !abandoned.budget_exceeded && abandoned.pre_copy_evictions.empty(),
        "an abandoned turn is not parked over the prompt its edit resumes");
    check(evicts(plan(saved, 100, turn, &returning), {0}), "a turn the incoming job extends replaces its prompt");
}
void run() {
    const int before_parking = checks;
    check_parked_lanes();
    check_parked_lane_victims();
    parked_checks = checks - before_parking;
    hc_down_f32_preparation(false, false, false, false, false, false, true);
    hc_down_f32_preparation(true, true, true, true, true, true, false);
    for (uint32_t missing = 0; missing < 5; ++missing) refuses([&] { hc_down_f32_preparation(true, missing != 0, missing != 1, missing != 2, missing != 3, missing != 4, false); }, "HC down startup refuses incompatible input/precision/scheduling/carry");
    refuses([&] { hc_down_f32_preparation(true, true, true, true, true, true, true); }, "HC down startup refuses mutable kernel/stack/prefill experiments");
    gdn_old_order_packet(false, 65536); gdn_old_order_packet(true, 512);
    refuses([&] { gdn_old_order_packet(true, 513); }, "old-order GDN refuses oversized native input packets before state mutation");
    final_input_trace_preparation(false, false); final_input_trace_preparation(false, true); final_input_trace_preparation(true, false);
    refuses([&] { final_input_trace_preparation(true, true); }, "deferred final-input logits refuse full-logit tracing before model setup");
    CommittedResult<FakeResult> state;
    check(!state.matches(0) && !state.matches(7) && !state.continuable(7), "empty retained state");
    refuses([&] { static_cast<void>(state.get(7)); }, "empty state get refusal");
    state.commit(FakeResult{}, 6, false);
    check(!state.matches(6) && !state.continuable(6), "committed trunk without logits cannot generate");
    refuses([&] { static_cast<void>(state.get(6)); }, "unready committed result cannot expose logits");
    FakeResult first{{1.0f, 3.0f, 2.0f}}; const auto* original = first.logits.data();
    state.commit(std::move(first), 7);
    check(state.matches(7) && state.continuable(7), "committed result available");
    check(state.get(7).logits.data() == original, "retention moves rather than copies logits");
    check(!state.matches(6) && !state.matches(8), "retention is exact-prefix only");
    refuses([&] { static_cast<void>(state.get(8)); }, "stale result refused");
    state.stopped(0);
    check(state.matches(7) && !state.continuable(7), "zero-valued stop is terminal");
    state.commit(FakeResult{{2.0f}}, 8);
    check(state.continuable(8) && !state.matches(7), "new committed input clears terminal status");
    // A failure before publication keeps the matching result. A future executor
    // that advances then throws must be treated as a mismatch and invalidated.
    check(state.matches(8), "failed step before commit retains exact state");
    if (!state.matches(9)) state.clear();
    check(!state.matches(8) && !state.continuable(9), "advanced-prefix mismatch invalidates logits");
    state.commit(FakeResult{{4.0f}}, 8); state.clear();
    check(!state.matches(8) && !state.matches(0), "reset clears retained results");

    // Retained verified publication checks finiteness, not subnormality. A
    // later nonfinite value must still win, before any entropy is published.
    for (bool invalid : {false, true}) {
        TargetLookup<FakeResult> lookup(3, 3, 3, 8ull << 20);
        lookup.reset(); const std::array<uint32_t, 1> input{0}; lookup.committed(1, input);
        auto random = TargetSampler::fresh_branch({}, 1);
        const auto before = random.random();
        CommittedResult<FakeResult> published; published.commit(FakeResult{{1, 2, 3}}, 1);
        lookup.prepare(published, random, 1);
        LookupProposal proposal{}; proposal.epoch = lookup.epoch(); proposal.base_prefix = 1;
        proposal.count = 1; proposal.tokens[0] = 0;
        const std::array<float, 3> row{std::numeric_limits<float>::denorm_min(), 1,
            invalid ? std::numeric_limits<float>::quiet_NaN() : 0};
        bool refused = false;
        try { lookup.publish(proposal, 1, 2, row, published, random, [](uint32_t, std::span<const uint32_t>) {}); }
        catch (const FormatError& error) {
            check(invalid && std::string_view(error.what()) == "nonfinite verified retained logits", "retained publication error precedence");
            refused = true;
        }
        check(refused == invalid && random.random() == before, "retained publication preserves RNG ownership");
        if (invalid) check(!lookup.matches(1) && !published.matches(1) && !random.matches(1), "failed publication revokes stale state");
        else check(published.matches(2) && std::fpclassify(published.get(2).logits[0]) == FP_SUBNORMAL, "retained publication preserves finite subnormals");
    }

#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    const auto final_parse = [&](std::string_view body, bool ready = false) {
        return request(parse_json(body), 512, 16, 3, false, ready, ready, true, 0, false, false, 512, false, true, 0, false, false, false, true);
    };
    auto deferred = final_parse(R"({"tokens":[1],"generate":0,"reset":false,"prefill_final":false})");
    check(deferred.final_logits && !deferred.prefill_final && deferred.known_prefill, "explicit intermediate known input remains admissible without logits");
    check(final_parse(R"({"tokens":[1],"generate":0,"reset":false,"prefill_final":true})").prefill_final, "explicit final input accepted");
    refuses([&] { final_parse(R"({"tokens":[1],"generate":0,"reset":false})"); }, "selected input requires final flag");
    refuses([&] { final_parse(R"({"tokens":[1],"generate":0,"reset":false,"prefill_final":1})"); }, "final flag must be boolean");
    refuses([&] { final_parse(R"({"tokens":[],"generate":1,"reset":false})"); }, "generation before final logits refused");
    refuses([&] { final_parse(R"({"tokens":[],"generate":1,"reset":false,"prefill_final":true})", true); }, "generation cannot carry final-input flag");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"prefill_final":false})"); }, "unselected final-input flag refused");
    check(final_parse(R"({"tokens":[],"generate":1,"reset":false})", true).generate == 1, "ordinary continuation after final logits accepted");
#endif
    const auto fresh = parse(R"({"tokens":[1],"generate":4096,"reset":true})");
    check(fresh.generate == 4096 && fresh.reset && fresh.tokens == std::vector<uint32_t>{1}, "raised bounded output budget");
    refuses([&] { parse(R"({"tokens":[1],"generate":4097,"reset":true})"); }, "output budget still bounded");
    refuses([&] { parse(R"({"tokens":[1],"generate":-1,"reset":true})"); }, "negative output budget");
    refuses([&] { parse(R"({"tokens":[248320],"generate":0,"reset":true})"); }, "vocabulary bound");
    refuses([&] { parse(R"({"tokens":[-1],"generate":0,"reset":true})"); }, "negative token");
    refuses([&] { parse(R"({"tokens":[],"generate":1,"reset":false})"); }, "initial empty continuation");
    refuses([&] { parse(R"({"tokens":[],"generate":1,"reset":true})", 7, true, true); }, "empty reset is not continuation");
    refuses([&] { parse(R"({"tokens":[],"generate":0,"reset":true})", 7, true, true); }, "empty reset without generation refused");
    refuses([&] { parse(R"({"tokens":[],"generate":1,"reset":false})", 7, false, true); }, "missing exact-prefix logits");
    const auto continuation = parse(R"({"tokens":[],"generate":300,"reset":false})", 7, true, true);
    check(continuation.tokens.empty() && continuation.generate == 300 && !continuation.reset, "empty valid continuation accepted");
    const auto peek = parse(R"({"tokens":[],"generate":0,"reset":false})", 7, true, true);
    check(peek.generate == 0 && peek.tokens.empty(), "zero-work retained-result query");
    refuses([&] { parse(R"({"tokens":[],"generate":1,"reset":false})", 7, true, false); }, "no generation after stopped completion");
    check(parse(R"({"tokens":[],"generate":0,"reset":false})", 7, true, false).generate == 0, "terminal logits may be queried without reevaluation");
    check(parse(R"({"tokens":[1],"generate":1,"reset":false})", 7, true, false).tokens.size() == 1, "new input can begin another turn after stop");
    check(parse(R"({"tokens":[],"generate":1,"reset":false})", 65535, true, true).generate == 1, "last context slot can be committed once");
    refuses([&] { parse(R"({"tokens":[],"generate":2,"reset":false})", 65535, true, true); }, "continuation includes output reservation");
    check(parse(R"({"tokens":[],"generate":0,"reset":false})", 65536, true, true).generate == 0, "full prefix no-work query");
    refuses([&] { parse(R"({"tokens":[],"generate":1,"reset":false})", 65536, true, true); }, "full prefix cannot generate");
    check(parse(R"({"tokens":[1],"generate":4096,"reset":false})", 61439, true, true).generate == 4096, "input and full output reservation boundary");
    refuses([&] { parse(R"({"tokens":[1],"generate":4096,"reset":false})", 61440, true, true); }, "input counted in reservation");
    check(parse(R"({"tokens":[1],"generate":4096,"reset":true})", 65536, true, false).generate == 4096, "reset uses empty-prefix capacity");

    for (uint32_t formats = 0; formats <= 3; ++formats) {
        const auto body = std::string(R"({"tokens":[1],"generate":0,"reset":true,"block_gemv_formats":)") + std::to_string(formats) + "}";
        check(parse(body, 7, true, true, true).block_formats == formats, "fresh-prefix block format mask accepted");
        refuses([&] { parse(body, 7, true, true, false); }, "block override requires startup consent");
    }
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":false,"block_gemv_formats":0})", 7, true, true, true); }, "even identical block append override refused");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"block_gemv_formats":4})", 7, true, true, true); }, "invalid block format mask refused");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"block_gemv_formats":-1})", 7, true, true, true); }, "negative block format mask refused");
    for (uint32_t splits : {0u, 1u, 4u, 8u, 16u, 32u}) {
        const auto body = std::string(R"({"tokens":[1],"generate":0,"reset":true,"small_gemv_splits":)") + std::to_string(splits) + "}";
        check(parse(body, 7, true, true, true).small_splits == splits, "fresh-prefix small split accepted");
        refuses([&] { parse(body, 7, true, true, false); }, "small override requires startup consent");
    }
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":false,"small_gemv_splits":0})", 7, true, true, true); }, "even identical small append override refused");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"small_gemv_splits":2})", 7, true, true, true); }, "invalid small split refused");
    const auto inherited = parse(R"({"tokens":[],"generate":1,"reset":false})", 7, true, true, false, 16, 3);
    check(inherited.small_splits == 16 && inherited.block_formats == 3, "continuation inherits kernel policy unchanged");
    const auto both = parse(R"({"tokens":[1],"generate":0,"reset":true,"small_gemv_splits":16,"block_gemv_formats":3,"stop_ids":[0,248319]})", 7, true, true, true);
    check(both.small_splits == 16 && both.block_formats == 3 && both.stops == std::vector<uint32_t>({0, 248319}), "combined validated policy and stop range");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"stop_ids":[248320]})"); }, "stop vocabulary limit");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":true,"unknown":true})"); }, "unknown request field refused");
    Json::Array many(65537, Json::integer(0));
    const auto large = Json(Json::Object{{"tokens", Json(std::move(many))}, {"generate", Json::integer(0)}, {"reset", Json(true)}});
    refuses([&] { request(large, 0, 0, 0, false, false, false); }, "input token count bounded");
    Json::Array stops(17, Json::integer(0));
    const auto too_many_stops = Json(Json::Object{{"tokens", Json(Json::Array{Json::integer(0)})}, {"generate", Json::integer(0)}, {"reset", Json(true)}, {"stop_ids", Json(std::move(stops))}});
    refuses([&] { request(too_many_stops, 0, 0, 0, false, false, false); }, "stop list bounded");

    const auto stochastic = parse(R"({"tokens":[1],"generate":4,"reset":true,"sampling":{"temperature":0.75,"top_k":20,"top_p":0.9,"min_p":0.03},"seed":18446744073709551615})");
    check(stochastic.sampling.policy.temperature == 0.75 && stochastic.sampling.policy.top_k == 20 &&
          stochastic.sampling.policy.top_p == 0.9 && stochastic.sampling.policy.min_p == 0.03 &&
          stochastic.sampling.seed == std::numeric_limits<uint64_t>::max(), "explicit sampling policy and full uint64 seed");
    check(fresh.sampling.policy.temperature == 0 && fresh.sampling.policy.top_k == 0 &&
          fresh.sampling.policy.top_p == 1 && fresh.sampling.policy.min_p == 0 && fresh.sampling.seed == 0,
          "omitted reset sampling returns to original greedy defaults");
    check(parse(R"({"tokens":[1],"generate":0,"reset":true,"seed":17})").sampling.seed == 17,
          "explicit seed may accompany greedy reset without consuming entropy");
    for (const auto body : {
        R"({"tokens":[1],"generate":1,"reset":true,"sampling":{"temperature":1,"top_k":0,"top_p":1,"min_p":0}})",
        R"({"tokens":[1],"generate":1,"reset":false,"seed":0})",
        R"({"tokens":[],"generate":1,"reset":false,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0}})",
        R"({"tokens":[1],"generate":0,"reset":true,"sampling":{}})",
        R"({"tokens":[1],"generate":0,"reset":true,"sampling":null})",
        R"({"tokens":[1],"generate":0,"reset":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0,"unknown":1}})",
        R"({"tokens":[1],"generate":0,"reset":true,"seed":-1})",
        R"({"tokens":[1],"generate":0,"reset":true,"seed":18446744073709551616})",
        R"({"tokens":[1],"generate":0,"reset":true,"seed":1.0})",
        R"({"tokens":[1],"generate":0,"reset":true,"seed":"1"})"})
        refuses([&] { parse(body, 7, true, true); }, "malformed or append sampling override refused");
    const auto with_sampling = [](const std::string& temperature, const std::string& k,
                                  const std::string& p, const std::string& m) {
        return std::string(R"({"tokens":[1],"generate":0,"reset":true,"seed":0,"sampling":{"temperature":)") +
            temperature + ",\"top_k\":" + k + ",\"top_p\":" + p + ",\"min_p\":" + m + "}}";
    };
    for (const auto value : {"-1", "100.01", "1e999", "1e-999", "true", "null", "\"1\""})
        refuses([&] { parse(with_sampling(value, "0", "1", "0")); }, "sampling temperature is finite typed and bounded");
    for (const auto value : {"-1", "248321", "1.0", "true"})
        refuses([&] { parse(with_sampling("0", value, "1", "0")); }, "top-k integer vocabulary bound");
    for (const auto value : {"-1", "0", "1.01", "1e999", "false"})
        refuses([&] { parse(with_sampling("0", "0", value, "0")); }, "top-p strict positive bound");
    for (const auto value : {"-0.01", "1.01", "1e999", "false"})
        refuses([&] { parse(with_sampling("0", "0", "1", value)); }, "min-p closed unit interval");
    refuses([&] { parse(with_sampling("0." + std::string(70, '0'), "0", "1", "0")); }, "sampling numeric lexeme bound");
    check(parse(with_sampling("100", "248320", "1", "1")).sampling.policy.temperature == 100, "sampling upper endpoints");
    refuses([&] { parse(R"({"tokens":[1],"generate":0,"reset":false})", 7, true, true, false, 0, 0, false); },
            "new input cannot resurrect invalidated entropy");
    refuses([&] { parse(R"({"tokens":[],"generate":0,"reset":false})", 7, true, true, false, 0, 0, false); },
            "no-work query cannot hide invalidated entropy");
    check(parse(R"({"tokens":[1],"generate":0,"reset":true})", 7, true, true, false, 0, 0, false).reset,
          "validated reset may replace invalidated entropy");

    const std::vector<float> logits{1, 3, 3, 0};
    TargetSampler greedy;
    const auto greedy_random = greedy.random();
    check(greedy.committed_input(1) && greedy.random() == greedy_random, "prefill consumes no entropy");
    const auto greedy_id = sampled_step(greedy, logits, 1, [&](uint32_t id) {
        check(id == 1, "default greedy preserves lowest-ID tie");
        check(greedy.random().words_consumed() == 0, "no entropy publication before greedy commit");
        check(greedy.committed_input(2), "greedy model commit");
    });
    check(greedy_id == 1 && greedy.matches(2) && greedy.random() == greedy_random, "greedy default byte selection and entropy");
    const TargetSampling options{{0.8, 0, 1, 0}, 938};
    TargetSampler sampled(options);
    check(sampled.committed_input(1), "stochastic prefill prefix");
    auto reference = sampled.random();
    const auto expected = sample(sampling_distribution(logits, options.policy), reference);
    const auto actual = sampled_step(sampled, logits, 1, [&](uint32_t id) {
        check(id == expected && sampled.random().words_consumed() == 0, "tentative stochastic draw not yet published");
        check(sampled.committed_input(2), "stochastic model commit");
        check(sampled.random().words_consumed() == 0, "prefix publication precedes entropy publication");
    });
    check(actual == expected && sampled.random() == reference && sampled.random().words_consumed() == 1,
          "successful token publishes exactly its tentative entropy");
    const auto after_token = sampled.random();
    check(sampled.committed_input(3) && sampled.random() == after_token, "new turn input inherits exact stream without reseeding");
    CommittedResult<FakeResult> held;
    held.commit(FakeResult{{1}}, 3);
    const auto before_refusal = sampled.random();
    refuses([&] { parse(R"({"tokens":[1],"generate":4097,"reset":true,"seed":999})"); }, "refused reset request");
    check(sampled.random() == before_refusal && sampled.matches(3), "refused request does not mutate entropy");
    refuses([&] { reset_session(held, sampled, TargetSampling{}, [] { throw FormatError("fake reset refusal"); }); },
            "executor reset refusal");
    check(sampled.random() == before_refusal && sampled.matches(3) && held.matches(3), "refused stack reset preserves session");
    reset_session(held, sampled, TargetSampling{}, [] {});
    check(sampled.matches(0) && sampled.random().words_consumed() == 0 && sampled.options().policy.temperature == 0 &&
          sampled.random().seed() == 0 && !held.matches(3), "successful reset installs fresh greedy session");

    TargetSampler failed(options);
    check(failed.committed_input(1), "failure test prefill");
    const auto untouched = failed.random();
    refuses([&] { sampled_step(failed, logits, 1, [](uint32_t) { throw FormatError("before commit"); }); }, "precommit refusal");
    check(failed.matches(1) && failed.random() == untouched, "precommit failure consumes no entropy");
    refuses([&] { sampled_step(failed, logits, 1, [&](uint32_t) {
        check(failed.committed_input(2), "fake committed prefix"); throw FormatError("after commit");
    }); }, "postcommit callback failure");
    check(!failed.valid() && failed.random() == untouched, "commit-then-throw invalidates unpublished draw");
    refuses([&] { sampled_step(failed, logits, 2, [](uint32_t) {}); }, "invalidated draw cannot be silently reused");
    TargetSampler hidden_commit(options);
    check(hidden_commit.committed_input(1), "hidden commit prefill");
    held.commit(FakeResult{{1}}, 1);
    uint32_t fake_model_prefix = 1;
    refuses([&] { sampled_step(hidden_commit, logits, 1, [&](uint32_t) { ++fake_model_prefix; throw FormatError("GPU committed before host publication"); }); },
            "GPU commit before prefix publication");
    reconcile_failure(held, hidden_commit, fake_model_prefix, false);
    check(!hidden_commit.valid() && !held.matches(1) && hidden_commit.random().words_consumed() == 0,
          "outer actual mismatch recovery invalidates hidden commit entropy and logits");
    TargetSampler callback_missing(options); check(callback_missing.committed_input(1), "missing commit prefill");
    refuses([&] { sampled_step(callback_missing, logits, 1, [](uint32_t) {}); }, "callback cannot omit prefix publication");
    check(!callback_missing.valid(), "missing commit invalidates session");
    TargetSampler harmless(options); check(harmless.committed_input(1), "recovery prefix");
    held.commit(FakeResult{{1}}, 1);
    reconcile_failure(held, harmless, 1, false);
    check(harmless.matches(1) && held.matches(1), "precommit format refusal preserves exact session");
    reconcile_failure(held, harmless, 1, true);
    check(!harmless.valid() && !held.matches(1), "fatal errors invalidate even matching state");

    TargetSampler whole(options), chunked(options);
    check(whole.committed_input(1) && chunked.committed_input(1), "paired replay prefill");
    const auto generate = [&](TargetSampler& owner, uint32_t count) {
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < count; ++i) {
            const auto prefix = owner.prefix();
            ids.push_back(sampled_step(owner, logits, prefix, [&](uint32_t) { check(owner.committed_input(prefix + 1), "paired token commit"); }));
        }
        return ids;
    };
    const auto all_ids = generate(whole, 30);
    auto split_ids = generate(chunked, 11);
    const auto rest = generate(chunked, 19); split_ids.insert(split_ids.end(), rest.begin(), rest.end());
    check(all_ids == split_ids && whole.random() == chunked.random() && whole.matches(31) && chunked.matches(31),
          "one-shot and chunked stochastic continuation share exact entropy and IDs");
    reset_session(held, chunked, options, [] {}); check(chunked.committed_input(1), "reset replay prefill");
    check(generate(chunked, 30) == all_ids && chunked.random() == whole.random(), "seeded reset replay exact");
    TargetSampler point({{1, 1, 1, 0}, 1}); check(point.committed_input(1), "point mass prefill");
    static_cast<void>(sampled_step(point, logits, 1, [&](uint32_t) { check(point.committed_input(2), "point mass commit"); }));
    check(point.random().words_consumed() == 0, "stochastic point mass consumes no entropy");
}
// Separate extension counter keeps the frozen historical base cohort legible.
// Every extension check still runs before either success message is emitted.
int stack_checks = 0;
void stack_check(bool condition, const char* label) {
    ++stack_checks; if (!condition) throw std::runtime_error(label);
}
template<class F> void stack_refuses(F action, const char* label) {
    bool refused = false;
    try { action(); } catch (const FormatError&) { refused = true; }
    stack_check(refused, label);
}
Request stack_parse(std::string_view body, uint32_t current = 2, bool allow = true,
                    bool prepared = true, bool allow_kernel = false) {
    return request(parse_json(body), 7, 16, 3, allow_kernel, true, true, true, current, allow, prepared);
}
void run_stack_experiments() {
    const std::array<std::string_view, 3> names{"direct", "indirect-compatible", "recurrent-replay"};
    for (uint32_t current = 0; current < names.size(); ++current) {
        const auto inherited = stack_parse(R"({"tokens":[1],"generate":0,"reset":false})", current);
        stack_check(inherited.execution == current && !inherited.reset && inherited.small_splits == 16 && inherited.block_formats == 3,
            "same-resident append inherits current execution and startup kernels");
        for (uint32_t next = 0; next < names.size(); ++next) {
            const auto body = std::string(R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":")") + std::string(names[next]) + R"("})";
            const auto chosen = stack_parse(body, current);
            stack_check(chosen.execution == next && chosen.reset && chosen.small_splits == 16 && chosen.block_formats == 3,
                "every same-resident arm switch requires fresh prefix and preserves kernel identity");
            stack_refuses([&] { stack_parse(body, current, false); }, "stack override requires separate startup consent");
            stack_refuses([&] { stack_parse(body, current, true, false); }, "stack override requires startup replay preparation");
            const auto append = std::string(R"({"tokens":[1],"generate":0,"reset":false,"stack_execution":")") + std::string(names[next]) + R"("})";
            stack_refuses([&] { stack_parse(append, current); }, "even identical stack append override refused");
        }
        for (const auto key : {"small_gemv_splits", "block_gemv_formats"}) {
            const auto body = std::string(R"({"tokens":[1],"generate":0,"reset":true,")") + key + R"(":0})";
            stack_refuses([&] { stack_parse(body, current, true, true, true); },
                "prepared captures freeze request kernels even in direct/compatible arms");
        }
    }
    stack_check(stack_parse(R"({"tokens":[1],"generate":0,"reset":false})", 0, false, false).execution == 0,
        "ordinary direct default still works without stack experiment consent");
    stack_check(stack_parse(R"({"tokens":[1],"generate":0,"reset":true})", 1, false, false).execution == 1,
        "startup compatible still works without preparing captures");
    stack_refuses([&] { stack_parse(R"({"tokens":[1],"generate":0,"reset":true})", 3); }, "invalid inherited execution refused");
    stack_refuses([&] { stack_parse(R"({"tokens":[1],"generate":0,"reset":true})", 2, false, false); }, "replay inheritance needs preparation");
    stack_refuses([&] { stack_parse(R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":"other"})"); }, "invalid stack string refused");
    stack_refuses([&] { stack_parse(R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":2})"); }, "numeric stack override refused");
    stack_refuses([&] { stack_parse(R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":null})"); }, "null stack override refused");
    const auto sampled = stack_parse(R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":"direct","sampling":{"temperature":0.7,"top_k":4,"top_p":0.9,"min_p":0.1},"seed":99})");
    stack_check(sampled.execution == 0 && sampled.sampling.policy.temperature == 0.7 && sampled.sampling.seed == 99,
        "same-resident mode switch preserves allowed fresh-prefix sampling changes");
    uint32_t resets = 0;
    TargetSampler sampler; CommittedResult<FakeResult> retained;
    bool advanced = true;
    for (uint32_t prefix = 1; prefix <= 7; ++prefix) advanced = sampler.committed_input(prefix) && advanced;
    stack_check(advanced, "refused reset fixture starts with exact entropy prefix");
    retained.commit(FakeResult{{1}}, 7); const auto entropy = sampler.random();
    const auto attempt = [&](std::string_view body) {
        const auto parsed = stack_parse(body);
        if (parsed.reset) reset_session(retained, sampler, parsed.sampling, [&] { ++resets; });
    };
    for (const auto body : {
        R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":"direct","stop_ids":[248320]})",
        R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":"direct","seed":-1})",
        R"({"tokens":[1],"generate":4097,"reset":true,"stack_execution":"direct"})",
        R"({"tokens":[1],"generate":0,"reset":true,"stack_execution":"direct","small_gemv_splits":16})"})
        stack_refuses([&] { attempt(body); }, "all malformed options must refuse before reset publication");
    stack_check(!resets && retained.matches(7) && sampler.matches(7) && sampler.random() == entropy,
        "invalid same-resident options do not publish reset, retained-logit or entropy changes");
    const auto parse128 = [&](std::string_view body, uint32_t prefix = 0, bool ready = true, uint32_t ctx = 131072) {
        return request(parse_json(body), prefix, 0, 0, false, ready, ready, true, 0, false, false, 0, false, false, 0, false, false, false, false, ctx);
    };
    stack_check(parse128(R"({"tokens":[1],"generate":4096,"reset":false})", 70000).generate == 4096,
        "128K target request admits >64K prefix plus full 4096 generation budget");
    stack_check(parse128(R"({"tokens":[],"generate":1,"reset":false})", 131071).generate == 1,
        "128K target request admits final context slot");
    stack_refuses([&] { parse128(R"({"tokens":[],"generate":2,"reset":false})", 131071); },
        "128K target request refuses overflow past 131072");
    stack_refuses([&] { parse128(R"({"tokens":[],"generate":1,"reset":false})", 131072); },
        "128K full prefix cannot generate");
    stack_refuses([&] { parse128(R"({"tokens":[1],"generate":0,"reset":true})", 0, false, 100000); },
        "unsupported target context length refused");
    Json::Array exact128(131072, Json::integer(1));
    stack_check(request(Json(Json::Object{{"tokens", Json(std::move(exact128))}, {"generate", Json::integer(0)}, {"reset", Json(true)}}),
        0, 0, 0, false, false, false, true, 0, false, false, 0, false, false, 0, false, false, false, false, 131072).tokens.size() == 131072,
        "128K target input token count upper bound accepted");
    Json::Array over128(131073, Json::integer(1));
    stack_refuses([&] { request(Json(Json::Object{{"tokens", Json(std::move(over128))}, {"generate", Json::integer(0)}, {"reset", Json(true)}}),
        0, 0, 0, false, false, false, true, 0, false, false, 0, false, false, 0, false, false, false, false, 131072); },
        "128K target input token count overflow refused");
    stack_refuses([&] { static_cast<void>(TargetSampler::fresh_branch({}, 70000)); },
        "default 64K sampler refuses >64K branch prefix");
    const auto branch128 = TargetSampler::fresh_branch({}, 70000, 131072);
    stack_check(branch128.matches(70000), "128K sampler admits >64K branch prefix");
    stack_refuses([&] { static_cast<void>(TargetSampler::fresh_branch({}, 131073, 131072)); },
        "128K sampler refuses >128K branch prefix");
    BranchSession<uint32_t, FakeResult> bs128(2, 8, 131072);
    std::vector<uint32_t> hist70k(70000, 1u);
    stack_check(bs128.committed(70000, hist70k) && bs128.matches(70000), "128K branch session tracks >64K history");
    TargetBroker broker128(7, 131072);
    Json::Array broker_prompt70k(70000, Json::integer(1));
    const Json broker_begin128(Json::Object{
        {"broker_epoch", Json::integer(7)}, {"command_id", Json::integer(1)}, {"lease_id", Json::integer(1)},
        {"expected_prefix", Json::integer(0)}, {"op", Json("branch_begin")}, {"prompt_ids", Json(std::move(broker_prompt70k))},
        {"generation_requested", Json(true)}, {"allow_restore", Json(false)},
        {"sampling", parse_json(R"({"temperature":0,"top_k":0,"top_p":1,"min_p":0})")}, {"seed", Json::integer(0)}});
    stack_check(broker128.admit(broker_begin128, 0).begin, "128K broker admits >64K prompt_ids");
    const auto parse_overflow = [&](std::string_view body, uint32_t prefix, uint32_t overflow, uint32_t ctx = 65536) {
        return request(parse_json(body), prefix, 0, 0, false, true, true, true, 0, false, false, 0, false, false, 0, false, false, false, false, ctx, false, overflow);
    };
    stack_check(parse_overflow(R"({"tokens":[],"generate":1,"reset":false})", 65536, 1).generate == 1,
        "output packet draining 1 pending overflow token at 64K limit admitted");
    stack_check(parse_overflow(R"({"tokens":[],"generate":4,"reset":false})", 131072, 4, 131072).generate == 4,
        "output packet draining 4 pending overflow tokens at 128K limit admitted");
    stack_refuses([&] { parse_overflow(R"({"tokens":[],"generate":2,"reset":false})", 65536, 1); },
        "output packet exceeding pending overflow at 64K limit refused");
    stack_refuses([&] { parse_overflow(R"({"tokens":[1],"generate":0,"reset":false})", 65536, 1); },
        "input packet ignores pending overflow at 64K limit");
    stack_check(parse_overflow(R"({"tokens":[],"generate":1,"reset":false})", 1, 7).generate == 1,
        "pending overflow clamped safely to prefix without underflow");
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="c++")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Verify extraction only; do not compile or claim executed checks.",
    )
    parser.add_argument(
        "--input512",
        action="store_true",
        help="Also compile the explicit final-input512 request controls.",
    )
    args = parser.parse_args()
    source = (ROOT / "native/src/target.cpp").read_text()
    protocol = extract(source, include_prefill_timing=True)
    fingerprint = hashlib.sha256(protocol.encode()).hexdigest()
    if args.source_only:
        print(f"CPU protocol extracted, not compiled or executed: {fingerprint}")
        return
    unit = (
        '#include "tokspur/context_length.hpp"\n'
        '#include "tokspur/qsa_prefill_plan.hpp"\n'
        '#include "tokspur/graph.hpp"\n#include "tokspur/json.hpp"\n#include "tokspur/gguf.hpp"\n#include "tokspur/sampling.hpp"\n#include "tokspur/prompt_lookup.hpp"\n'
        "#include <algorithm>\n#include <array>\n#include <charconv>\n#include <cmath>\n#include <limits>\n"
        "#include <chrono>\n#include <iostream>\n#include <sstream>\n#include <optional>\n#include <set>\n#include <variant>\n"
        "#include <type_traits>\n#include <utility>\n"
        "namespace tokspur { namespace {\n"
        + (
            "#define TOKSPUR_PRIVATE_HTTP_PREFILL512 1\n#define TOKSPUR_PRIVATE_PREFILL_CHUNK 1\n"
            if args.input512
            else ""
        )
        + protocol
        + PREFILL_TIMING_CHECKS
        + CHECKS
        + S0_DIAGNOSTIC_CHECKS
        + "\n} }\nint main() { try { tokspur::check_saved_prefill_timing(); tokspur::run(); tokspur::run_stack_experiments(); "
        + "const int core = tokspur::checks; tokspur::check_s0_diagnostics(); tokspur::check_post_reply(); "
        + 'std::cout << "Owned CPU target protocol checks passed: " << core - tokspur::parked_checks << "\\n" '
        + '<< "Owned CPU S0 diagnostic refusals passed: " << tokspur::checks - core << "\\n" '
        + '<< "Owned CPU parked conversation checks passed: " << tokspur::parked_checks << "\\n" '
        + '<< "Owned CPU target stack-experiment protocol checks passed: " << tokspur::stack_checks << "\\n"; return 0; } '
        + 'catch (const std::exception& error) { std::cerr << error.what() << "\\n"; return 1; } }\n'
    )
    with tempfile.TemporaryDirectory(prefix="tokspur target protocol ") as directory:
        unit_path = Path(directory) / "target protocol.cpp"
        executable = Path(directory) / "target protocol"
        unit_path.write_text(unit)
        subprocess.run(
            [
                args.cxx,
                "-std=c++20",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-I" + str(ROOT / "native/include"),
                str(unit_path),
                str(ROOT / "native/src/json.cpp"),
                str(ROOT / "native/src/qsa_prefill_plan.cpp"),
                str(ROOT / "native/src/unicode.cpp"),
                str(ROOT / "native/src/sampling.cpp"),
                str(ROOT / "native/src/prompt_lookup.cpp"),
                "-o",
                str(executable),
            ],
            check=True,
            timeout=120,
        )
        subprocess.run([str(executable)], check=True, timeout=60)
    print(f"Extracted owned CPU protocol SHA256: {fingerprint}")
    print(
        "Scope: request/result/entropy publication with fake commits; not real-model continuation or stochastic quality."
    )


if __name__ == "__main__":
    main()

// Internal identities are scoped to one worker. Client capabilities never
// cross this boundary. Match all fields, including on release after cancellation.
struct LiveRoot {
    uint32_t slot, cut;
    uint64_t epoch, generation;
    bool operator==(const LiveRoot&) const = default;
    bool same_parent(const LiveRoot& other) const {
        return slot == other.slot && epoch == other.epoch && generation == other.generation;
    }
};
const auto parse_live_root = [&](const Json& value) {
    const auto slot = field(value, "slot").unsigned_integer();
    const auto cut = field(value, "cut").unsigned_integer();
    const auto epoch = field(value, "epoch").unsigned_integer();
    const auto generation = field(value, "generation").unsigned_integer();
    require(value.object().size() == 4 && slot < live_gpu_lanes && cut && cut < target_context_length &&
            epoch && generation, "invalid live root identity");
    return LiveRoot{uint32_t(slot), uint32_t(cut), epoch, generation};
};
// One CPU protocol state per target/drafter bank. Only related branches
// exchange committed tail rows when binding the contiguous root bank.
struct LivePacketImage {
    // Unlike the swapped worker state, this plan is always indexed by slot.
    LivePrefillPlan prefill;
    std::optional<LiveRoot> binding;
    // Keep the last released parent identity on its owner slot, including
    // across later uses of this slot as a child of a different parent.
    std::pair<uint64_t, uint64_t> retired{};
    // Remain indexed by logical slot across switches. A plan reserves an
    // identity but cannot publish any prefix until its prefill is committed.
    std::vector<uint32_t> bound_ids;
    bool attached = false, sealed = false, aborted = false;
    uint32_t page_cut = 0;
    LivePageWidths page_widths{};
    bool page_hit = false;
    // The last complete prompt supplies the edit IDs and policy. Planning a
    // replacement must not commit it, even if the client cancels before reset.
    uint32_t edit_cut = 0;
    LiveEditWidths edit_widths{};
    uint32_t planned_cut = 0;
    LiveEditWidths planned_widths{};
    bool edit_hit = false;
    LiveEditWidths earlier_widths{}, proposed_earlier{};
    bool earlier_valid = false, earlier_hit = false, plan_earlier = false;
    bool child(uint32_t slot) const { return binding && binding->slot != slot; }
    // The owner's binding retains the pre-header cut. Only a successful
    // seal extends its immutable ID prefix beyond the original input.
    bool owns(const LiveRoot& point) const {
        return binding && sealed && binding->same_parent(point) &&
               (binding->cut == point.cut ||
                (point.cut > prefill.length() && point.cut == bound_ids.size()));
    }
    // An exact repeat borrows this slot's own KV, never a
    // peer's. The sealed recurrent and draft snapshots live in its point
    // banks. Retaining a forkable marker takes precedence over this cache.
    bool long_repeat = false;
    FlashReferenceRows repeat_reference{};
    std::vector<uint32_t> repeat_ids;
    std::vector<float> repeat_logits;
    std::array<uint32_t, 2> repeat_policy{};
    uint32_t repeat_execution = 0;
    bool repeat_residual = false;
    uint32_t position = 0;
    uint32_t cut = 0, freeze = 0, fork = 0, predecessor = 0;
    size_t first_prompt = 0;
    bool root = false;
    FlashReferenceRows reference{};
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    uint32_t first = 0, rows = 0;
    std::vector<std::byte> target, draft;
    std::vector<uint32_t> prompt;
    DFlash2ControllerState controller;
#endif
    TargetSampler sampler;
    CommittedResult<StackResult> retained;
    MtpGenerationCarry generation;
    std::unique_ptr<PromptLookup> lookup;
    std::vector<uint32_t> published, prefix;
    bool published_valid = false, prefix_valid = false, lookup_valid = false;
    bool generated = false, retry = false;
    uint32_t prefilled = 0;
    S0TurnTiming s0_turn{};
    AuthoritativePrefillAnchor prefill_anchor{};
    // Native V2 replies use cumulative, per-session counter deltas.
    uint64_t head_calls = 0, proposed = 0, prime_calls = 0, rounds = 0, accepted = 0, recoveries = 0;
    uint64_t lookup_rounds = 0, lookup_accepted = 0, carried = 0, discarded = 0, submits = 0;
    double head_gpu = 0, head_wall = 0, prime_gpu = 0, prime_wall = 0;
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
    double prefill_wall = 0;
    uint64_t prefill_dispatches = 0;
    PrefillTop10MixtureTelemetry mixture{};
    SavedPrefillTiming timing{};
#endif
};
std::array<std::unique_ptr<LivePacketImage>, 8> live_images;
const auto s0_pending_plans = s0_timing ? std::make_unique<std::array<double, 8>>() : nullptr;
std::optional<size_t> live_index;
FlashReferenceRows live_reference{};
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
std::vector<uint32_t> live_test_prompt;
#endif
uint64_t live_target_bytes = 0, live_draft_bytes = 0;
uint32_t live_earlier_slots = 0;
uint64_t live_lane_host_bytes = 0;
// These banks are preallocated. Retaining a prompt and any children must
// leave the same Metal charge after the last reference drains.
std::optional<uint64_t> live_before_roots;
// Include plans whose first packet hasn't reached the GPU. Any such
// reservation prevents resealing the parent, even with no KV borrower yet.
const auto live_points_compatible = [&](const LiveRoot& point, bool allow_siblings) {
    for (uint32_t i = 0; i < live_gpu_lanes; ++i) {
        const auto& peer = live_images[i]->binding;
        if (i != point.slot && peer && peer->same_parent(point) &&
            (!allow_siblings || *peer != point)) return false;
    }
    return true;
};
// One physical prefill packet owns the shared known-input buffers. Each
// stage drains its command buffer. Only the ordinary reset packet
// may finish the final group, publish taps, prime DFlash2 and advance IDs.
constexpr uint32_t live_suffix_groups = 6;
struct LiveSuffix {
    uint32_t slot = 0, group = 0, marker = 0;
    uint64_t target_bytes = 0, draft_bytes = 0, dispatches = 0;
    double setup_ms = 0, advance_ms = 0, inherit_ms = 0;
    uint32_t fresh_groups = 0;
} live_suffix;
// The worker owns one immutable document image, including the attention
// rows. A matching plan pins it until the reset packet drains. After that
// each active lane owns a private copy and the image can be replaced.
struct LivePage {
    LivePageWidths widths{};
    std::vector<uint32_t> ids;
    uint32_t slot = 0;
    std::array<uint32_t, 2> policy{};
    uint32_t execution = 0;
    bool residual = false;
    FlashReferenceRows reference{};
    bool published = false;

    bool matches(const std::array<uint32_t, 2>& kernels, uint32_t mode, bool reuse,
                 const FlashReferenceRows& rows) const {
        return policy == kernels && execution == mode && residual == reuse &&
               reference.bits == rows.bits && reference.end == rows.end;
    }
} live_page;
const auto live_page_reserved = [&] {
    return std::any_of(live_images.begin(), live_images.end(), [](const auto& image) {
        return image && image->page_hit;
    });
};
const auto discard_live_page = [&] {
    require(!live_page_reserved(), "cannot replace a reserved live document");
    if (live_page.ids.empty()) return;
    stack.discard_live_page();
    dflash2->discard_live_page();
    live_page.ids.clear();
    live_page.published = false;
};
const auto live_command = [&](const Json& body) -> Json {
    const auto* prepare = body.find("live_gpu_lanes");
    const auto* request = body.find("live_prefill_plan");
    const auto* release = body.find("live_release");
    const auto* root = body.find("live_root");
    const auto* stage = body.find("live_suffix_stage");
    const auto* cancel_page = body.find("live_cancel_page");
    const auto* seal = body.find("live_seal_latest");
    const auto* long_repeat = body.find("live_repeat_restore");
    const auto* edit = body.find("live_edit_restore");
    const auto* group_round = body.find("live_group_round");
    require(!edit || (long_repeat && edit->boolean()), "invalid live edit negotiation");
    require(!long_repeat || (request && !root && !prepare && !stage && !release && !cancel_page && !seal && !group_round &&
            !body.find("live_switch") && long_repeat->boolean()), "invalid live repeat negotiation");
    require(!streamed_arrivals || (!root && !release && !cancel_page && !seal && !stage && !group_round && !long_repeat),
            "streamed arrivals require independent prompts");
    const bool valid_shape = group_round
        ? body.object().size() == 1
        : stage
            ? root && body.find("slot") && body.object().size() == 3
            : (!root || request) && body.object().size() == ((prepare || request) ? (edit ? 4u : root || long_repeat ? 3u : 2u) : 1u);
    require(valid_shape && live_prompt_marker && dflash2 && !mtp && !broker && !branches &&
            !ssd_manager && !measured_controller && !lookup && mtp_request_carry && checkpoint_owner &&
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
            carrier_mode == CarrierDiagnosticMode::off &&
#endif
            !pressure_reset_required && !resident.rows && !transient_lane && parked_lane_budget_bytes && !agent_batch,
            "live switching requires an independent DFlash2 lane");
    if (seal) {
        const auto key = parse_live_root(*seal);
        const auto& generation = mtp_generation;
        const auto active = stack.position();
        require(body.object().size() == 1 && live_index && *live_index == key.slot &&
                !live_cut && !live_suffix.group && session_generated_since_reset &&
                lane_tokens_valid && lane_tokens.size() == active && active == key.cut &&
                retained.matches(active) && sampler.matches(active) && utf8_mask.enabled() && !sampler.utf8_state() &&
                !sampler.options().policy.temperature && dflash2->context_len() == active &&
                !generation.pending_overflow() &&
                (!generation.active() || (generation.is_v2() && !generation.stop_queued() &&
                    generation.committed() == generation.emitted())) &&
                (!mtp_lookup || (mtp_lookup_valid && mtp_lookup->committed_length() == active)),
                "latest requires a fully published live frontier");
        auto& owner = *live_images[key.slot];
        require(owner.binding && owner.binding->same_parent(key) && owner.sealed && !owner.aborted &&
                !owner.prefill.pending() && active > owner.prefill.length() &&
                owner.bound_ids.size() <= active &&
                std::equal(owner.bound_ids.begin(), owner.bound_ids.end(), lane_tokens.begin()) &&
                live_points_compatible(key, false) && !stack.live_prompt_children(key.slot),
                "unavailable or pinned latest frontier");
        files.assert_unchanged();
        own_memory_guard();
        const auto deferred = dflash2->deferred_context_rows();
        require(deferred <= 16, "invalid pending draft frontier");
        if (owner.bound_ids.size() != active) {
            // Only flush already committed taps. The pending speculative
            // anchor, verification policy and parent logits are untouched.
            static_cast<void>(gpu.last_profile());
            stack.capture_live_latest_point();
            dflash2->capture_live_latest_point();
        }
        require(stack.live_latest_point_position() == active && dflash2->live_latest_point_position() == active &&
                stack.prefill_point_position() == owner.binding->cut &&
                dflash2->prefill_point_position() == owner.binding->cut &&
                stack.position() == active && dflash2->context_len() == active &&
                !dflash2->deferred_context_rows() && retained.matches(active),
                "incomplete live answer capture");
        owner.bound_ids.assign(lane_tokens.begin(), lane_tokens.end());
        return Json(Json::Object{{"event", Json("live_seal_latest")}, {"slot", Json::integer(key.slot)},
            {"live_root", *seal}, {"position", Json::integer(active)}, {"deferred_rows", Json::integer(deferred)}});
    }
    if (cancel_page) {
        // Cancellation can arrive while a different lane is decoding. Drop
        // only this unconsumed plan, without binding or touching GPU state.
        const auto slot = cancel_page->unsigned_integer();
        require(body.object().size() == 1 && slot < live_gpu_lanes, "invalid live page cancellation");
        auto& image = *live_images[slot];
        require(((image.page_hit && live_page.published) || image.edit_hit) &&
                !image.binding && image.prefill.pending(),
                "no pending live page reservation");
        image.prefill = {};
        image.page_hit = false;
        image.earlier_hit = image.plan_earlier = false;
        image.edit_hit = false;
        image.planned_cut = 0;
        image.page_cut = 0;
        image.prefill_anchor = {};
        return Json(Json::Object{{"event", Json("live_cancel_page")}, {"slot", Json::integer(slot)}});
    }
    if (group_round) {
#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2) && defined(TOKSPUR_PRIVATE_NATIVE_MTP)
        const auto group_started = Clock::now();
        require(live_index && live_gpu_lanes >= 2 && mtp_depth == 7 && dflash2 && mtp_request_carry &&
                mtp_spare && mtp_spare->logits.size() == shape.vocabulary,
                "grouped live decode requires prepared independent DFlash2 GPU lanes");
        const auto& items = group_round->array();
        require(items.size() >= 2 && items.size() <= group_policy.unrelated_lanes && items.size() <= live_gpu_lanes,
                "grouped live decode exceeds the negotiated slot limit");
        files.assert_unchanged();
        if (mtp_binding) mtp_binding->assert_unchanged();
        own_memory_guard();
        if (parked_weight_residency) gpu.note_weight_activity();

#ifdef TOKSPUR_PRIVATE_PREFILL_HC_DOWN_F32
        hc_down_f32_request_before = gpu.prefill_hc_down_f32_encoded_calls();
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_HC_ROWS
        hc_rows_request_before = gpu.hc_rows_encoded();
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_ROUTER_WINDOW
        router_window_request_before = gpu.router_window_encoded();
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_HC_DOWN_WINDOW
        hc_down_window_request_before = gpu.hc_down_window_encoded();
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_QSA_SPARSE
        qsa_sparse_request_before = {gpu.qsa_sparse_decode_calls(), gpu.qsa_sparse_verify_calls()};
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_GDN_PORTED
        gdn_ported_request_before = gpu.gdn_ported_routes();
#endif
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
        if (native_raw_decode.has_value()) raw_decode_request_before = gpu.raw_decode_routes();
#endif
#ifdef TOKSPUR_PRIVATE_GDN_LEGACY_BATCH
        gdn_old_order_request_before = gpu.gdn_legacy_batch_encoded_calls();
#endif
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
        const auto stage_request_before = gpu.qsa_stage_v8_calls();
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_FAST_MATH
        const auto channel_request_before = gpu.qsa_channel_calls();
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
        const auto hc_request_before = gpu.hc_exact_routes();
#endif
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
        const auto q8_three_request_before = gpu.q8_three_rows_routes();
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
        const auto wide_request_before = gpu.wide_q8_exact_routes();
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
        const auto wide_many_request_before = gpu.wide_q8_many_routes();
#endif

        const auto swap_slot_cpu = [&](LivePacketImage& image) {
            using std::swap;
            swap(sampler, image.sampler); swap(retained, image.retained);
            swap(mtp_generation, image.generation); swap(mtp_lookup, image.lookup);
            swap(mtp_lookup_valid, image.lookup_valid);
            swap(lane_tokens, image.published); swap(lane_tokens_valid, image.published_valid);
            swap(shared_prefix_cache.active_tokens, image.prefix);
            swap(shared_prefix_cache.active_valid, image.prefix_valid);
            swap(live_cut, image.cut); swap(first_prompt_at, image.first_prompt);
            swap(freeze_at, image.freeze); swap(fork_at, image.fork);
            swap(predecessor_at, image.predecessor); swap(root_restored, image.root);
            swap(live_reference, image.reference);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
            swap(live_test_prompt, image.prompt);
#endif
            swap(session_generated_since_reset, image.generated);
            swap(save_retry_boundary, image.retry);
            swap(prefilled_prompt_tokens_this_turn, image.prefilled);
            if (s0_timing) swap(s0_turn, image.s0_turn);
            swap(prefill_anchor, image.prefill_anchor);
            swap(mtp_head_calls, image.head_calls); swap(mtp_proposed, image.proposed);
            swap(mtp_prime_calls, image.prime_calls); swap(mtp_rounds, image.rounds);
            swap(mtp_accepted, image.accepted); swap(mtp_recoveries, image.recoveries);
            swap(mtp_lookup_rounds, image.lookup_rounds); swap(mtp_lookup_accepted, image.lookup_accepted);
            swap(mtp_carried_anchors, image.carried); swap(mtp_discarded_anchors, image.discarded);
            swap(mtp_priming_batch_submits, image.submits);
            swap(mtp_head_gpu_ms, image.head_gpu); swap(mtp_head_wall_ms, image.head_wall);
            swap(mtp_prime_gpu_ms, image.prime_gpu); swap(mtp_prime_wall_ms, image.prime_wall);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
            swap(last_prefill_wall_ms, image.prefill_wall); swap(last_prefill_dispatches, image.prefill_dispatches);
            swap(last_prefill_top10_mixture_stats, image.mixture); swap(last_prefill_timing, image.timing);
#endif
        };

        // Store the currently bound slot's CPU state back into live_images so every slot is uniformly indexed.
        live_images[*live_index]->position = stack.position();
        swap_slot_cpu(*live_images[*live_index]);

        // Keep timings by wire index while slot state moves between the active worker and its image.
        std::optional<std::array<S0GroupDecodeTiming, 4>> s0_jobs;
        if (s0_timing) s0_jobs.emplace();
        const auto select_target_lane = [&](uint32_t slot) {
            if (*live_index == slot) return;
            const auto sw_started = s0_timing ? Clock::now() : Clock::time_point{};
            const auto& previous = live_images[*live_index]->generation;
            const auto copied = stack.select_live_lane(slot, previous.active() && !previous.stop_queued());
            live_index = slot;
            if (s0_timing) {
                auto& leader = (*s0_jobs)[0];
                ++leader.leader_target_switches;
                leader.leader_target_switch_wall_ms += milliseconds(sw_started);
                leader.leader_target_switch_copied_bytes += copied;
            }
        };

        struct GroupLaneJob {
            uint32_t slot = 0;
            uint32_t generate = 0;
            uint32_t max_verify_rows = 4;
            bool fixed_verify_rows = false;
            bool preserve_solo_width = true;
            bool has_plain_start = false;
            std::array<uint32_t, 4> start_frames{};
            std::vector<uint32_t> stops;
            MtpGenerationCommand command{};
            Json::Array generated;
            Json::Array events;
            std::optional<uint32_t> stop_id;
            double batch_wall = 0.0;
            double batch_gpu = 0.0;
            Clock::time_point started{};
        };
        std::array<GroupLaneJob, 4> jobs{};
        uint32_t seen_slots = 0;
        const uint32_t n_lanes = uint32_t(items.size());
        for (uint32_t u = 0; u < n_lanes; ++u) {
            const auto& item = items[u];
            keys(item, {"slot", "generate", "stop_ids", "mtp_generation", "max_verify_rows",
                        "fixed_verify_rows", "plain_start_frames", "preserve_solo_width"});
            auto& jb = jobs[u];
            jb.started = Clock::now();
            const auto sl = field(item, "slot").unsigned_integer();
            require(sl < live_gpu_lanes && (seen_slots & (1u << sl)) == 0u,
                    "grouped live decode requires distinct valid GPU slots");
            require(!live_suffix.group || live_suffix.slot != sl,
                    "cannot decode on a live slot with an incomplete staged suffix");
            seen_slots |= (1u << sl);
            jb.slot = uint32_t(sl);
            const auto gen_cnt = field(item, "generate").unsigned_integer();
            require(gen_cnt >= 1 && gen_cnt <= 4096 &&
                    (!mtp_output_packet_limit || gen_cnt <= *mtp_output_packet_limit),
                    "grouped live decode generate count exceeds packet bound");
            jb.generate = uint32_t(gen_cnt);
            if (const auto* st = item.find("stop_ids")) {
                for (const auto& sid : st->array()) {
                    const auto tok = sid.unsigned_integer();
                    require(tok < shape.vocabulary, "grouped live decode stop token outside vocabulary");
                    jb.stops.push_back(uint32_t(tok));
                }
            }
            jb.command = mtp_generation_command(field(item, "mtp_generation"));
            require(!jb.command.abort && jb.command.v2,
                    "grouped live decode requires active V2 generation commands");
            const auto& img = *live_images[jb.slot];
            if (const auto* fvr = item.find("fixed_verify_rows")) {
                jb.fixed_verify_rows = fvr->boolean();
            }
            // Schedule-independent drafting: default preserve_solo_width to true for all lanes
            // unless fixed_verify_rows is explicitly requested or preserve_solo_width is overridden.
            jb.preserve_solo_width = !jb.fixed_verify_rows;
            if (const auto* psw = item.find("preserve_solo_width")) {
                jb.preserve_solo_width = psw->boolean();
            }
            const uint32_t default_cap = n_lanes == 2 ? 4u : (n_lanes == 3 ? (u == 0 ? 4u : 2u) : 2u);
            if (const auto* mvr = item.find("max_verify_rows")) {
                const auto v = mvr->unsigned_integer();
                require(v >= 2 && v <= 8, "grouped live decode max_verify_rows must be 2..8");
                jb.max_verify_rows = uint32_t(v);
                if (!item.find("preserve_solo_width")) {
                    jb.preserve_solo_width = false;
                }
            } else {
                jb.max_verify_rows = default_cap;
            }
            require(!jb.fixed_verify_rows || !jb.preserve_solo_width,
                    "cannot combine fixed_verify_rows with preserve_solo_width");
            if (const auto* psf = item.find("plain_start_frames")) {
                require(share_rows && jb.command.begin && !jb.command.abort && jb.generate &&
                        img.sampler.options().policy.temperature == 0.0 &&
                        psf->array().size() == jb.start_frames.size(),
                        "grouped plain start requires a fresh greedy DFlash2 generation");
                for (size_t i = 0; i < jb.start_frames.size(); ++i) {
                    const auto id = psf->array()[i].unsigned_integer();
                    require(id < shape.vocabulary &&
                            std::find(jb.stops.begin(), jb.stops.end(), id) == jb.stops.end() &&
                            std::find(jb.start_frames.begin(), jb.start_frames.begin() + i, id) ==
                                jb.start_frames.begin() + i,
                            "invalid grouped plain start frame");
                    jb.start_frames[i] = uint32_t(id);
                }
                jb.has_plain_start = true;
            }

            const uint32_t pos = stack.live_lane_position(jb.slot);
            require(pos != 0 && img.position == pos && !img.prefill.pending(),
                    "grouped live decode requires a prefilled idle or continuable live slot");
            require(!jb.command.begin || img.retained.continuable(pos), "grouped live decode requires a continuable prefix");
        }

        // Validate every frontier and every authoritative first-token anchor before admitting any lane or draining overflow.
        for (uint32_t u = 0; u < n_lanes; ++u) {
            const auto& jb = jobs[u];
            const auto& img = *live_images[jb.slot];
            const uint32_t pos = img.position;
            dflash2->select_live_lane(jb.slot);
            require(dflash2->context_len() == pos && img.sampler.matches(pos),
                    "grouped live decode target/drafter/sampler frontier mismatch");
            if (jb.command.authoritative_anchor.has_value()) {
                const uint64_t expected_epoch = img.binding ? img.binding->epoch : resident.epoch;
                require(jb.command.begin && !jb.has_plain_start &&
                        img.generation.pending_overflow() == 0 &&
                        !img.generation.carry().peek(pos) &&
                        img.sampler.options().policy.temperature == 0.0 &&
                        img.prefill_anchor.valid &&
                        img.prefill_anchor.prefix == pos &&
                        img.prefill_anchor.lane_epoch == expected_epoch &&
                        img.prefill_anchor.sampler_seed == img.sampler.options().seed &&
                        img.prefill_anchor.entropy_words == img.sampler.random().words_consumed() &&
                        img.prefill_anchor.utf8_state == img.sampler.utf8_state() &&
                        img.prefill_anchor.token_id == *jb.command.authoritative_anchor,
                        "grouped authoritative first-token anchor invalidated or mismatched on Packet 0");
            }
        }

        // Check every requested prefix before admitting a peer or draining its overflow.
        for (uint32_t u = 0; u < n_lanes; ++u) {
            auto& jb = jobs[u];
            auto& img = *live_images[jb.slot];
            const uint32_t pos = img.position;
            dflash2->select_live_lane(jb.slot);
            require(dflash2->context_len() == pos && img.sampler.matches(pos),
                    "grouped live decode target/drafter/sampler frontier mismatch");
            if (jb.command.begin) {
                img.retry = false;
                if (img.sampler.options().policy.temperature == 0.0) {
                    dflash2->reset_controller_state();
                }
            }
            img.generation.admit(jb.command, jb.generate, pos, jb.stops
#ifdef TOKSPUR_PRIVATE_MTP_OUTPUT64
                , mtp_output_packet_limit.value_or(8)
#endif
                );
            while (img.generation.pending_overflow() > 0 && jb.generated.size() < jb.generate) {
                const auto token = img.generation.pop_overflow();
                jb.generated.push_back(Json::integer(token.id));
                swap_slot_cpu(img);
                jb.events.push_back(decorate(Json(Json::Object{
                    {"event", Json("token")},
                    {"id", Json::integer(token.id)},
                    {"source_logit", number(token.score)},
                    {"committed_prefix", Json::integer(token.committed_prefix)},
                    {"token_prefix", Json::integer(token.token_prefix)},
                    {"round_committed_prefix", Json::integer(token.committed_prefix)},
                    {"entropy_words", Json::integer(sampler.random().words_consumed())},
                    {"gpu_profile", Json()}}), pos));
                swap_slot_cpu(img);
                if (std::find(jb.stops.begin(), jb.stops.end(), token.id) != jb.stops.end()) {
                    jb.stop_id = token.id;
                    img.retained.stopped(token.id);
                    img.generation.mark_stop_drained();
                    break;
                }
            }
        }

        require(channels <= 2560 && shape.memory.embedding == channels,
                "grouped live decode scratch expects matching <= 2560 channels");
        std::array<std::vector<float>, 4> lane_rows_buf;
        std::array<std::vector<float>, 4> lane_mem_buf;
        for (uint32_t u = 0; u < n_lanes; ++u) {
            lane_rows_buf[u].resize(16ull * channels);
            lane_mem_buf[u].resize(16ull * channels);
        }

        const uint32_t max_overflow_cap = dflash2_verify16 ? 15u : 7u;
        while (true) {
            std::array<uint32_t, 4> active_jobs{};
            uint32_t active_cnt = 0;
            for (uint32_t u = 0; u < n_lanes; ++u) {
                if (!jobs[u].stop_id && jobs[u].generated.size() < jobs[u].generate) {
                    active_jobs[active_cnt++] = u;
                }
            }
            if (active_cnt == 0) break;

            const auto round_started = Clock::now();
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
            const auto round_dispatches_before = gpu.lifetime_dispatches();
            const auto round_commands_before = gpu.lifetime_command_buffers();
            const auto round_barriers_before = gpu.lifetime_barriers();
#endif

            struct RoundPrep {
                uint32_t job_idx = 0, slot = 0, base = 0, anchor = 0, max_k = 0, cap_verify_rows = 0, k = 0;
                float anchor_score = 0.0f;
                uint8_t utf8_after_anchor = 0;
                bool pending_used = false, anchor_stop = false, is_ordinary = false, lookup_round = false;
                SamplingRng random{};
                DFlash2DraftResult draft{};
                double draft_wall = 0.0, draft_gpu = 0.0;
                std::array<uint32_t, 16> candidates{};
            };
            std::array<RoundPrep, 4> preps{};
            for (uint32_t a = 0; a < active_cnt; ++a) {
                const uint32_t u = active_jobs[a];
                const auto& jb = jobs[u];
                auto& img = *live_images[jb.slot];
                auto& pr = preps[a];
                pr.job_idx = u;
                pr.slot = jb.slot;
                pr.base = stack.live_lane_position(jb.slot);
                dflash2->select_live_lane(jb.slot);
                require(img.sampler.matches(pr.base) && dflash2->context_len() == pr.base,
                        "grouped DFlash2 frontier differs");
                const auto* pending = img.generation.carry().peek(pr.base);
                pr.pending_used = pending != nullptr;
                pr.random = img.sampler.random();
                const auto& current = img.retained.get(pr.base);
                AnchorEntropyMetrics anchor_metrics{};
                if (jb.command.begin && jb.generated.empty() && jb.command.authoritative_anchor.has_value()) {
                    const uint64_t expected_epoch = img.binding ? img.binding->epoch : resident.epoch;
                    require(!jb.has_plain_start && !pr.pending_used &&
                            img.sampler.options().policy.temperature == 0.0 &&
                            img.prefill_anchor.valid &&
                            img.prefill_anchor.prefix == pr.base &&
                            img.prefill_anchor.lane_epoch == expected_epoch &&
                            img.prefill_anchor.sampler_seed == img.sampler.options().seed &&
                            img.prefill_anchor.entropy_words == img.sampler.random().words_consumed() &&
                            img.prefill_anchor.utf8_state == img.sampler.utf8_state() &&
                            img.prefill_anchor.token_id == *jb.command.authoritative_anchor,
                            "grouped authoritative first-token anchor invalidated or mismatched on Packet 0");
                    pr.anchor = img.prefill_anchor.token_id;
                    pr.anchor_score = img.prefill_anchor.source_logit;
                    anchor_metrics = img.prefill_anchor.metrics;
                    img.prefill_anchor = {};
                } else {
                    img.prefill_anchor = {};
                    pr.anchor = pending
                        ? pending->id
                        : sample(sampling_distribution(current.logits, img.sampler.options().policy,
                                                       img.sampler.utf8_mask_view()), pr.random);
                    if (jb.has_plain_start && jb.generated.empty()) {
                        ++agent_plain_starts;
                        require(!pr.pending_used && current.logits.size() == shape.vocabulary,
                                "grouped plain start requires target logits");
                        if (std::find(jb.start_frames.begin(), jb.start_frames.end(), pr.anchor) !=
                            jb.start_frames.end()) {
                            pr.anchor = agent_plain_token(current.logits, jb.start_frames);
                            ++agent_start_reselections;
                        }
                    }
                    pr.anchor_score = pending ? pending->source_logit : current.logits[pr.anchor];
                    const auto* carried_metrics = pending ? img.generation.carry().peek_metrics(pr.base) : nullptr;
                    anchor_metrics = carried_metrics
                        ? *carried_metrics
                        : ((!pending && !current.logits.empty())
                            ? compute_anchor_entropy_metrics(current.logits, img.sampler.options().policy)
                            : AnchorEntropyMetrics{});
                }
                pr.utf8_after_anchor = utf8_mask.advance_committed(img.sampler.utf8_state(), pr.anchor);
                pr.anchor_stop = std::find(jb.stops.begin(), jb.stops.end(), pr.anchor) != jb.stops.end();

                const uint32_t share_cap = active_cnt == 1 ? 8u
                    : (active_cnt == 2 ? 4u
                    : (active_cnt == 3 ? (geometry.fused_projections ? (a == 0 ? 4u : 2u) : (a < 2 ? 3u : 2u)) : 2u));
                const uint32_t lane_row_budget = jb.fixed_verify_rows
                    ? jb.max_verify_rows
                    : std::min(jb.max_verify_rows, share_cap);

                const uint32_t compute_rem = img.generation.compute_remaining();
                const uint32_t max_ctx_steps = pr.base < shape.attention.capacity
                    ? (shape.attention.capacity - pr.base) : 0u;
                pr.is_ordinary = compute_rem < 2 || max_ctx_steps < 2 || pr.anchor_stop;
                if (pr.is_ordinary) continue;

                if (img.lookup && img.lookup_valid) {
                    require(img.lookup->committed_length() == pr.base,
                            "grouped DFlash2 lookup prefix differs from target frontier");
                    img.lookup->append(img.lookup->epoch(), pr.base, std::span(&pr.anchor, 1));
                }
                if (jb.fixed_verify_rows) {
                    require(lane_row_budget >= 2 && lane_row_budget <= 8 &&
                            compute_rem >= lane_row_budget && max_ctx_steps >= lane_row_budget,
                            "fixed_verify_rows exceeds remaining compute or context");
                    pr.max_k = lane_row_budget - 1u;
                    pr.cap_verify_rows = lane_row_budget;
                } else {
                    const uint32_t burst_cap_k = jb.preserve_solo_width
                        ? dflash2->effective_max_drafts()
                        : std::min(7u, dflash2->effective_max_drafts());
                    const AnchorWidthGate width_gate = decide_anchor_width_gate(
                        anchor_metrics, mtp_depth, mtp_lookup_mode != MtpLookupMode::off,
                        (jb.preserve_solo_width && dflash2_verify16 && burst_cap_k > 7u) ? 16u : 8u);
                    const bool apply_gate = dflash2_rows.anchor_gate;
                    const uint32_t gated_k = ((apply_gate && width_gate.max_dflash2_verify_rows <= 8u) || !dflash2_verify16)
                        ? std::min(7u, burst_cap_k)
                        : std::min(15u, burst_cap_k);
                    pr.max_k = jb.preserve_solo_width
                        ? std::min({gated_k, compute_rem - 1u, max_ctx_steps - 1u})
                        : std::min({lane_row_budget - 1u, std::min(7u, burst_cap_k), compute_rem - 1u, max_ctx_steps - 1u});
                    pr.cap_verify_rows = jb.preserve_solo_width
                        ? (apply_gate ? width_gate.max_dflash2_verify_rows : (1u + pr.max_k))
                        : std::min(lane_row_budget, apply_gate ? width_gate.max_dflash2_verify_rows : (1u + pr.max_k));
                    const uint32_t lookup_max_k = std::min(7u, pr.max_k);

                    if (img.lookup && img.lookup_valid) {
                        const bool allow_lkp = !apply_gate || (width_gate.allow_lookup && width_gate.max_lookup_width >= 1);
                        const uint32_t max_lkp_w = !apply_gate ? lookup_max_k : std::min(lookup_max_k, width_gate.max_lookup_width);
                        if (pr.max_k <= 7u && allow_lkp && max_lkp_w >= 1) {
                            const auto prop = img.lookup->propose(img.lookup->epoch(), pr.base + 1);
                            if (prop.outcome == LookupOutcome::proposed && prop.count >= 1) {
                                const uint32_t limit = std::min(prop.count, max_lkp_w);
                                uint32_t usable = 0;
                                uint8_t lkp_utf8 = pr.utf8_after_anchor;
                                std::array<uint32_t, 7> lkp_toks{};
                                for (uint32_t t = 0; t < limit; ++t) {
                                    if (img.sampler.options().policy.temperature > 0 && utf8_mask.enabled() &&
                                        !utf8_mask.allows(lkp_utf8, prop.tokens[t])) break;
                                    lkp_toks[t] = prop.tokens[t];
                                    usable = t + 1;
                                    lkp_utf8 = utf8_mask.advance_committed(lkp_utf8, prop.tokens[t]);
                                    if (std::find(jb.stops.begin(), jb.stops.end(), prop.tokens[t]) != jb.stops.end()) break;
                                }
                                if (usable >= 2 || (usable == 1 && lookup_max_k == 1)) {
                                    pr.lookup_round = true;
                                    pr.k = usable;
                                    if (dflash2->deferred_context()) {
                                        const auto fl_started = Clock::now();
                                        img.prime_gpu += dflash2->flush_context().gpu_ms;
                                        img.prime_wall += milliseconds(fl_started);
                                    }
                                    const auto h_started = Clock::now();
                                    pr.draft.count = usable;
                                    pr.draft.evaluated_proposals = usable;
                                    pr.draft.proposal_begin_words = pr.random.words_consumed();
                                    pr.draft.random_after = pr.random;
                                    for (uint32_t t = 0; t < usable; ++t) {
                                        const uint32_t tok = lkp_toks[t];
                                        pr.draft.proposals[t] = SampledProposalRow{
                                            pr.base + 1u + t,
                                            t == 0u ? pr.anchor : lkp_toks[t - 1u],
                                            tok,
                                            SampledSparseLaw::from_grid_units(
                                                shape.vocabulary, std::span(&tok, 1), std::span(&sampled_path_grid_size, 1)),
                                        };
                                        pr.draft.confidences[t] = 1.0f;
                                    }
                                    pr.draft_wall = milliseconds(h_started);
                                }
                            }
                        }
                    }
                }
            }

            // Run DFlash2 draft_block across lanes needing drafting, overlapping CPU PLE gathers with GPU draft_block.
            PleAsyncScopeGuard ple_guard;
            bool ple_in_flight = false;
            std::array<bool, 4> ple_done{};
            for (uint32_t a = 0; a < active_cnt; ++a) {
                auto& pr = preps[a];
                if (pr.is_ordinary) continue;
                dequantize(token_table.type,
                    files.tensor_bytes(token_table.name).subspan(uint64_t(pr.anchor) * row_bytes, row_bytes),
                    std::span<float>(lane_rows_buf[a]).first(channels));
                if (pr.lookup_round) continue;

                auto& img = *live_images[pr.slot];
                const auto& jb = jobs[pr.job_idx];
                NgramHistory anchor_hist{};
                bool anchor_ple_started = false;
                if (ple_async && !ple_in_flight) {
                    anchor_hist = stack.live_lane_committed_history(pr.slot);
                    ple_guard.start(*ple_async, anchor_hist, std::span(&pr.anchor, 1),
                        std::span<float>(lane_mem_buf[a]).first(channels));
                    ple_in_flight = true;
                    anchor_ple_started = true;
                }
                dflash2->select_live_lane(pr.slot);
                const auto h_started = Clock::now();
                pr.draft = dflash2->draft_block(
                    pr.max_k, pr.base, pr.anchor,
                    std::span<const float>(lane_rows_buf[a]).first(channels),
                    img.sampler.options().policy, pr.random,
                    !jb.fixed_verify_rows && dflash2->adaptive_budget(),
                    pr.cap_verify_rows,
                    {&utf8_mask, pr.utf8_after_anchor});
                pr.draft_wall = milliseconds(h_started);
                pr.draft_gpu = pr.draft.batch.gpu_ms;
                pr.k = pr.draft.count;
                if (ple_in_flight) {
                    const auto after_hist = ple_guard.finish();
                    if (anchor_ple_started) anchor_hist = after_hist;
                    ple_in_flight = false;
                }
                pr.candidates[0] = pr.anchor;
                for (uint32_t t = 0; t < pr.k; ++t) pr.candidates[1 + t] = pr.draft.proposals[t].selected;
                if (ple_async) {
                    if (anchor_ple_started) {
                        if (pr.k > 0) {
                            ple_guard.start(*ple_async, anchor_hist,
                                std::span<const uint32_t>(pr.candidates).subspan(1, pr.k),
                                std::span<float>(lane_mem_buf[a]).subspan(channels, uint64_t(pr.k) * channels));
                            ple_in_flight = true;
                        }
                        ple_done[a] = true;
                    } else if (pr.k > 0) {
                        const auto hist_a = stack.live_lane_committed_history(pr.slot);
                        ple_guard.start(*ple_async, hist_a,
                            std::span<const uint32_t>(pr.candidates).first(1 + pr.k),
                            std::span<float>(lane_mem_buf[a]).first(uint64_t(1 + pr.k) * channels));
                        ple_in_flight = true;
                        ple_done[a] = true;
                    }
                }
            }

            // Dequantise drafted token rows on CPU while the final lane's PLE gather completes in background.
            for (uint32_t a = 0; a < active_cnt; ++a) {
                auto& pr = preps[a];
                if (pr.is_ordinary) continue;
                auto& img = *live_images[pr.slot];
                if (!pr.lookup_round) {
                    img.head_calls += pr.k;
                    img.head_gpu += pr.draft_gpu;
                    img.head_wall += pr.draft_wall;
                }
                img.proposed += pr.k;
                if (pr.k == 0) continue;

                pr.candidates[0] = pr.anchor;
                for (uint32_t t = 0; t < pr.k; ++t) pr.candidates[1 + t] = pr.draft.proposals[t].selected;
                for (uint32_t t = 1; t <= pr.k; ++t) {
                    dequantize(token_table.type,
                        files.tensor_bytes(token_table.name).subspan(uint64_t(pr.candidates[t]) * row_bytes, row_bytes),
                        std::span<float>(lane_rows_buf[a]).subspan(uint64_t(t) * channels, channels));
                }
            }
            if (ple_in_flight) {
                static_cast<void>(ple_guard.finish());
                ple_in_flight = false;
            }
            for (uint32_t a = 0; a < active_cnt; ++a) {
                auto& pr = preps[a];
                if (pr.is_ordinary || pr.k == 0 || ple_done[a]) continue;
                const auto cand_span = std::span<const uint32_t>(pr.candidates).first(1 + pr.k);
                if (ple_async) {
                    ple_guard.start(*ple_async, stack.live_lane_committed_history(pr.slot), cand_span,
                        std::span<float>(lane_mem_buf[a]).first(uint64_t(1 + pr.k) * channels));
                    static_cast<void>(ple_guard.finish());
                } else if (1u + pr.k <= 8u) {
                    std::array<uint64_t, 128> batch_ple{};
                    const auto staged = stack.sampled_verification8_live_lookups(pr.slot, cand_span);
                    for (uint32_t t = 0; t <= pr.k; ++t) {
                        std::copy(staged[t].rows.begin(), staged[t].rows.end(), batch_ple.begin() + ptrdiff_t(t * 16));
                    }
                    cache.gather(std::span<const uint64_t>(batch_ple).first(size_t(1 + pr.k) * 16),
                                 std::span<float>(lane_mem_buf[a]).first(uint64_t(1 + pr.k) * channels));
                } else {
                    select_target_lane(pr.slot);
                    std::array<uint64_t, 256> batch_ple{};
                    const auto staged = stack.sampled_verification16_lookups(cand_span);
                    for (uint32_t t = 0; t <= pr.k; ++t) {
                        std::copy(staged[t].rows.begin(), staged[t].rows.end(), batch_ple.begin() + ptrdiff_t(t * 16));
                    }
                    cache.gather(std::span<const uint64_t>(batch_ple).first(size_t(1 + pr.k) * 16),
                                 std::span<float>(lane_mem_buf[a]).first(uint64_t(1 + pr.k) * channels));
                }
            }

            // Partition into multi-row speculative lanes (k >= 1) and 1-token ordinary/k==0 lanes.
            std::array<uint32_t, 4> verify_order{};
            uint32_t verify_cnt = 0;
            std::array<uint32_t, 4> single_order{};
            uint32_t single_cnt = 0;
            for (uint32_t a = 0; a < active_cnt; ++a) {
                if (!preps[a].is_ordinary && preps[a].k >= 1) {
                    verify_order[verify_cnt++] = a;
                } else {
                    single_order[single_cnt++] = a;
                }
            }

            const bool trace_group_draft = std::getenv("TOKSPUR_DFLASH2_TREE_TRACE") != nullptr;
            const auto append_group_draft_trace = [&](Json::Object& round_obj, const RoundPrep& pr) {
                if (!trace_group_draft) return;
                dflash2->select_live_lane(pr.slot);
                Json::Array confs, prop_ids, costs_arr;
                for (uint32_t t = 0; t <= pr.k; ++t)
                    prop_ids.push_back(Json::integer(pr.candidates[t]));
                for (uint32_t t = 0; t < pr.draft.evaluated_proposals; ++t)
                    confs.push_back(number(pr.draft.confidences[t]));
                for (const double c_val : dflash2->verify_budget().costs(dflash2->cost_profile()))
                    costs_arr.push_back(number(c_val));
                round_obj.emplace_back("slot", Json::integer(pr.slot));
                round_obj.emplace_back("proposed_ids", Json(std::move(prop_ids)));
                round_obj.emplace_back("logical_width", Json::integer(1u + pr.k));
                round_obj.emplace_back("max_k", Json::integer(pr.max_k));
                round_obj.emplace_back("cap_verify_rows", Json::integer(pr.cap_verify_rows));
                round_obj.emplace_back("controller_costs", Json(std::move(costs_arr)));
                round_obj.emplace_back("post_optimistic_burst", Json(dflash2->optimistic_burst()));
                round_obj.emplace_back("post_consecutive_full_accepts", Json::integer(dflash2->consecutive_full_accepts()));
                round_obj.emplace_back("lookup_round", Json(pr.lookup_round));
                round_obj.emplace_back("evaluated_proposals", Json::integer(pr.draft.evaluated_proposals));
                round_obj.emplace_back("optimistic_burst", Json(pr.draft.optimistic_burst));
                round_obj.emplace_back("consecutive_full_accepts", Json::integer(pr.draft.consecutive_full_accepts));
                round_obj.emplace_back("confidences", Json(std::move(confs)));
            };

            struct PackedVerifyGroup {
                std::array<uint32_t, 4> lanes{};
                uint32_t count = 0;
            };
            std::array<PackedVerifyGroup, 2> packed_groups{};
            uint32_t packed_group_cnt = 0;
            std::array<uint32_t, 4> solo_verify_order{};
            uint32_t solo_verify_cnt = 0;
            // A paused suffix owns the shared scratch. The admitted group limit can be smaller than the solo store.
            if (verify_cnt >= 2 && live_grouped_decode && (!live_suffix.group || live_suffix.fresh_groups)) {
                const uint32_t scratch_cap = group_policy.rows;
                constexpr uint32_t max_lane_steps = live_group_lane_limit;
                std::stable_sort(verify_order.begin(), verify_order.begin() + verify_cnt,
                    [&](uint32_t a, uint32_t b) {
                        const uint32_t sa = 1u + preps[a].k, sb = 1u + preps[b].k;
                        const bool fa = sa <= max_lane_steps && sa <= scratch_cap;
                        const bool fb = sb <= max_lane_steps && sb <= scratch_cap;
                        if (fa != fb) return fa > fb;
                        if (!fa) return sa > sb;
                        const uint32_t ca = live_group_tile_capacity(sa), cb = live_group_tile_capacity(sb);
                        const uint32_t pa = ca - sa, pb = cb - sb;
                        if (pa != pb) return pa > pb;
                        if (ca != cb) return ca > cb;
                        if (sa != sb) return sa > sb;
                        return (preps[a].slot == *live_index) > (preps[b].slot == *live_index);
                    });
                std::array<bool, 4> assigned{};
                for (uint32_t i = 0; i < verify_cnt; ++i) {
                    const uint32_t steps_i = 1u + preps[verify_order[i]].k;
                    if (steps_i > max_lane_steps || steps_i > scratch_cap) {
                        assigned[i] = true;
                        solo_verify_order[solo_verify_cnt++] = verify_order[i];
                    }
                }
                while (packed_group_cnt < packed_groups.size()) {
                    uint32_t first_unassigned = verify_cnt;
                    for (uint32_t i = 0; i < verify_cnt; ++i) {
                        if (!assigned[i]) { first_unassigned = i; break; }
                    }
                    if (first_unassigned >= verify_cnt) break;
                    PackedVerifyGroup grp{};
                    uint32_t offset = 0;
                    for (uint32_t i = first_unassigned; i < verify_cnt; ++i) {
                        if (assigned[i]) continue;
                        const uint32_t a = verify_order[i];
                        const uint32_t steps = 1u + preps[a].k;
                        if (live_group_tile_fits(offset, steps, scratch_cap)) {
                            grp.lanes[grp.count++] = a;
                            assigned[i] = true;
                            offset += steps;
                        }
                    }
                    if (grp.count >= 2) {
                        // If the currently bound slot is inside this packed group and switching it
                        // to position 0 preserves all GDN tile endpoints, place it first to save a switch.
                        for (uint32_t g_i = 1; g_i < grp.count; ++g_i) {
                            if (preps[grp.lanes[g_i]].slot == *live_index) {
                                auto trial = grp.lanes;
                                std::swap(trial[0], trial[g_i]);
                                uint32_t t_off = 0;
                                bool ok = true;
                                for (uint32_t k_i = 0; k_i < grp.count; ++k_i) {
                                    const uint32_t st = 1u + preps[trial[k_i]].k;
                                    if (!live_group_tile_fits(t_off, st, scratch_cap)) { ok = false; break; }
                                    t_off += st;
                                }
                                if (ok) grp.lanes = trial;
                                break;
                            }
                        }
                        packed_groups[packed_group_cnt++] = grp;
                    } else {
                        // The anchor lane could not pair with any remaining lane; run it solo and continue packing remaining lanes.
                        solo_verify_order[solo_verify_cnt++] = grp.lanes[0];
                    }
                }
                for (uint32_t i = 0; i < verify_cnt; ++i) {
                    if (!assigned[i]) solo_verify_order[solo_verify_cnt++] = verify_order[i];
                }
            } else {
                solo_verify_cnt = verify_cnt;
                for (uint32_t i = 0; i < verify_cnt; ++i) solo_verify_order[i] = verify_order[i];
            }
            if (s0_timing) {
                const uint32_t passes = packed_group_cnt + solo_verify_cnt + single_cnt;
                auto& leader = (*s0_jobs)[0];
                leader.record_round(passes, milliseconds(round_started), live_grouped_decode && (!live_suffix.group || live_suffix.fresh_groups));
                for (uint32_t a = 0; a < active_cnt; ++a) {
                    const auto& pr = preps[a];
                    const uint32_t lw = pr.is_ordinary ? 1u : 1u + pr.k;
                    (*s0_jobs)[pr.job_idx].record_lane(lw, passes);
                    leader.record_leader_lane(lw, pr.slot, pr.slot == *live_index);
                }
            }
            for (uint32_t g_idx = 0; g_idx < packed_group_cnt; ++g_idx) {
                const auto& grp = packed_groups[g_idx];
                const uint32_t grouped_cnt = grp.count;
                const auto& grouped_order = grp.lanes;
                const auto group_verify_started = Clock::now();
                select_target_lane(preps[grouped_order[0]].slot);

                std::array<StackLiveGroupedVerifyInput, 4> gin{};
                std::array<std::optional<TargetDFlash2Selection>, 4> selectors{};
                double group_draft_wall_sum = 0.0;
                for (uint32_t v_i = 0; v_i < grouped_cnt; ++v_i) {
                    const uint32_t a = grouped_order[v_i];
                    auto& pr = preps[a];
                    group_draft_wall_sum += pr.draft_wall;
                    const auto& jb = jobs[pr.job_idx];
                    auto& img = *live_images[pr.slot];
                    const bool allow_topk = stack.sampled_logit_topk() &&
                        sampling_topk_eligible(img.sampler.options().policy, shape.vocabulary);
                    selectors[v_i].emplace(TargetDFlash2Selection{
                        pr.base, pr.anchor, pr.draft, img.sampler.options().policy, jb.stops,
                        {}, {}, shape.attention.capacity, hc_width, &utf8_mask, pr.utf8_after_anchor});
                    const uint32_t steps_a = 1u + pr.k;
                    gin[v_i] = {
                        pr.slot,
                        std::span<const uint32_t>(pr.candidates).first(steps_a),
                        std::span<const float>(lane_rows_buf[a].data(), uint64_t(steps_a) * channels),
                        std::span<const float>(lane_mem_buf[a]).first(uint64_t(steps_a) * channels),
                        pr.base,
                        {TargetDFlash2Selection::choose, &(*selectors[v_i]), allow_topk}
                    };
                }

                const auto gres = stack.verify_sampled8_live_group(std::span(gin).first(grouped_cnt), {}, group_policy.rows);
                const double packed_subpass_wall = milliseconds(group_verify_started);
                if (s0_timing) {
                    S0GroupPass pass{packed_subpass_wall, gres.verification, gres.recovery};
                    for (uint32_t v_i = 0; v_i < grouped_cnt; ++v_i) {
                        pass.add_lane(grouped_order[v_i], gres.lanes[v_i].committed);
                        auto& sg = (*s0_jobs)[preps[grouped_order[v_i]].job_idx];
                        ++sg.lane_packed_rounds;
                        if (grouped_cnt == 2u) ++sg.lane_packed_2lane_rounds;
                        else if (grouped_cnt == 3u) ++sg.lane_packed_3lane_rounds;
                        else if (grouped_cnt >= 4u) ++sg.lane_packed_4lane_rounds;
                    }
                    (*s0_jobs)[0].record_packed(gres.total_steps, pass);
                }
                const double shared_round_wall = (packed_group_cnt == 1 && solo_verify_cnt == 0 && single_cnt == 0)
                    ? milliseconds(round_started)
                    : (group_draft_wall_sum + packed_subpass_wall);

                for (uint32_t v_i = 0; v_i < grouped_cnt; ++v_i) {
                    const uint32_t a = grouped_order[v_i];
                    auto& pr = preps[a];
                    auto& jb = jobs[pr.job_idx];
                    auto& img = *live_images[pr.slot];
                    auto& sel = *selectors[v_i];
                    const auto& lr = gres.lanes[v_i];
                    const uint32_t new_pos = stack.live_lane_position(pr.slot);
                    require(sel.decision && sel.publication &&
                            lr.committed == 1u + sel.decision->accepted &&
                            sel.publication->prefix == new_pos,
                            "grouped DFlash2 target/decision publication differs");
                    auto& decision = *sel.decision;
                    const auto cand_span = std::span<const uint32_t>(pr.candidates).first(1u + pr.k);
                    if (img.lookup && img.lookup_valid && decision.accepted > 0) {
                        img.lookup->append(img.lookup->epoch(), pr.base + 1, cand_span.subspan(1, decision.accepted));
                    }
                    const uint32_t rem_packet = jb.generate - uint32_t(jb.generated.size());
                    const bool need_logits = (lr.committed >= rem_packet) ||
                        sel.publication->stopped || !sel.publication->pending.has_value()
#ifdef TOKSPUR_PRIVATE_LOGIT_TRACE
                        || bool(logit_trace)
#endif
                        ;
                    if (!lr.logits.empty()) {
                        std::copy(lr.logits.begin(), lr.logits.end(), mtp_spare->logits.begin());
                    } else if (need_logits) {
                        stack.read_verified_row_logits(lr.row_offset + lr.committed - 1u, mtp_spare->logits);
                    }
                    mtp_spare->position = pr.base;
                    mtp_spare->batch = gres.verification;
                    mtp_spare->batch.gpu_ms += gres.recovery.gpu_ms;
                    mtp_spare->batch.wall_ms += gres.recovery.wall_ms;
                    img.retained.exchange(mtp_spare, new_pos, {});
                    for (uint32_t t = 1; t <= lr.committed; ++t) {
                        require(img.sampler.committed_input(pr.base + t, cand_span[t - 1]),
                                "grouped DFlash2 publication invalidated entropy");
                    }

                    dflash2->select_live_lane(pr.slot);
                    const double prime_before_l = img.prime_gpu;
                    const auto p_started = Clock::now();
                    if (dflash2->deferred_context()) {
                        dflash2->stage_context_commit(lr.dflash_capture.rows, lr.committed, pr.base);
                    } else {
                        img.prime_gpu += dflash2->commit_context(lr.dflash_capture.rows, lr.committed, pr.base).gpu_ms;
                    }
                    img.prime_calls += lr.committed;
                    img.prime_wall += milliseconds(p_started);

                    img.sampler.publish(std::move(decision.random_after));
                    if (pr.pending_used) ++img.carried;
                    img.generation.carry().publish(*sel.publication);
                    ++img.rounds;
                    if (pr.lookup_round) {
                        ++img.lookup_rounds;
                        img.lookup_accepted += decision.accepted;
                    }
                    img.accepted += decision.accepted;
                    img.recoveries += decision.accepted < pr.k;
                    img.position = new_pos;
                    require(new_pos == pr.base + lr.committed &&
                            img.sampler.matches(new_pos) && dflash2->context_len() == new_pos,
                            "grouped DFlash2 visible/physical/drafter frontier differs");

                    const double obs_ms = dflash2_observation_ms(shared_round_wall, img.sampler.options().policy);
                    if (!pr.lookup_round) {
                        dflash2->observe_verify_round_any(
                            pr.draft.confidences, 1u + pr.k, decision.accepted, obs_ms, !decision.stopped);
                    } else {
                        dflash2->note_lookup_round(pr.k, decision.accepted, decision.stopped);
                    }

                    jb.batch_wall += shared_round_wall / double(grouped_cnt);
                    jb.batch_gpu += (gres.verification.gpu_ms + gres.recovery.gpu_ms) / double(grouped_cnt)
                        + pr.draft_gpu + (img.prime_gpu - prime_before_l);

                    std::array<uint32_t, 8> round_ids{};
                    std::array<float, 8> round_scores{};
                    for (uint32_t t = 0; t < lr.committed; ++t) {
                        round_ids[t] = t ? decision.tokens[t - 1].id : pr.anchor;
                        round_scores[t] = t ? decision.tokens[t - 1].source_logit : pr.anchor_score;
                    }
                    const uint32_t emitted_now = std::min(lr.committed, rem_packet);
                    img.generation.commit_round(
                        lr.committed, std::span(round_ids).first(lr.committed),
                        std::span(round_scores).first(lr.committed),
                        pr.base, new_pos, emitted_now,
                        sel.publication->stopped, max_overflow_cap);

                    swap_slot_cpu(img);
                    Json::Object round_obj{
                        {"event", Json("mtp_round")}, {"base", Json::integer(pr.base)},
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                        {"gpu_counters_before", Json(Json::Object{
                            {"dispatches", Json::integer(round_dispatches_before)},
                            {"command_buffers", Json::integer(round_commands_before)},
                            {"barriers", Json::integer(round_barriers_before)}})},
#endif
                        {"committed_prefix", Json::integer(new_pos)},
                        {"count", Json::integer(lr.committed)},
                        {"accepted", Json::integer(decision.accepted)},
                        {"proposed", Json::integer(pr.k)},
                        {"grouped_lanes", Json::integer(grouped_cnt)},
                        {"grouped_total_rows", Json::integer(gres.total_steps)}};
                    if (mtp_lookup) {
                        round_obj.emplace_back("head_calls", Json::integer(pr.lookup_round ? 0u : pr.k));
                        round_obj.emplace_back("prime_extra", Json::integer(0));
                    }
                    append_group_draft_trace(round_obj, pr);
                    round_obj.emplace_back("draft_wall_ms", number(pr.draft_wall));
                    round_obj.emplace_back("draft_gpu_ms", number(pr.draft_gpu));
                    round_obj.emplace_back("verification_wall_ms", number(gres.verification.wall_ms));
                    round_obj.emplace_back("verification_gpu_ms", number(gres.verification.gpu_ms));
                    round_obj.emplace_back("recovery_wall_ms", number(gres.recovery.wall_ms));
                    round_obj.emplace_back("recovery_gpu_ms", number(gres.recovery.gpu_ms));
                    round_obj.emplace_back("materialization_wall_ms", number(0));
                    round_obj.emplace_back("lookahead_anchor", Json(true));
                    round_obj.emplace_back("used_carried_anchor", Json(pr.pending_used));
                    round_obj.emplace_back("pending_anchor", Json(bool(mtp_generation.carry().peek(new_pos))));
                    round_obj.emplace_back("round_wall_ms", number(shared_round_wall));
                    round_obj.emplace_back("timings_qualified", Json(false));
                    jb.events.push_back(decorate(Json(std::move(round_obj)), new_pos));

                    for (uint32_t t = 0; t < emitted_now; ++t) {
                        const auto id = round_ids[t];
                        const auto score = round_scores[t];
                        jb.generated.push_back(Json::integer(id));
                        jb.events.push_back(decorate(Json(Json::Object{
                            {"event", Json("token")},
                            {"id", Json::integer(id)},
                            {"source_logit", number(score)},
                            {"committed_prefix", Json::integer(new_pos)},
                            {"token_prefix", Json::integer(pr.base + t + 1)},
                            {"round_committed_prefix", Json::integer(new_pos)},
                            {"entropy_words", Json::integer(sampler.random().words_consumed())},
                            {"gpu_profile", Json()}}), new_pos));
                        if (sel.publication->stopped && t == lr.committed - 1) {
                            jb.stop_id = id;
                            retained.stopped(id);
                            mtp_generation.mark_stop_drained();
                        }
                    }
                    swap_slot_cpu(img);
                }
            }

            // Reuse the drafts for independent verification of any lanes that did not fit the group scratch.
            for (uint32_t i = 0; i < solo_verify_cnt; ++i) {
                const uint32_t a = solo_verify_order[i];
                auto& pr = preps[a];
                auto& jb = jobs[pr.job_idx];
                auto& img = *live_images[pr.slot];
                select_target_lane(pr.slot);
                dflash2->select_live_lane(pr.slot);
                swap_slot_cpu(img);

                const auto solo_started = Clock::now();
                const bool allow_topk = stack.sampled_logit_topk() &&
                    sampling_topk_eligible(sampler.options().policy, shape.vocabulary);
                TargetDFlash2Selection selector{
                    pr.base, pr.anchor, pr.draft, sampler.options().policy, jb.stops,
                    {}, {}, shape.attention.capacity, hc_width, &utf8_mask, pr.utf8_after_anchor};
                const uint32_t steps_a = 1u + pr.k;
                const auto cand_span = std::span<const uint32_t>(pr.candidates).first(steps_a);
                const auto verified = dflash2_verify16
                    ? stack.verify_sampled16(
                        cand_span,
                        std::span<const float>(lane_rows_buf[a].data(), uint64_t(steps_a) * channels),
                        std::span<const float>(lane_mem_buf[a]).first(uint64_t(steps_a) * channels),
                        pr.base, {TargetDFlash2Selection::choose, &selector, allow_topk})
                    : stack.verify_sampled8(
                        cand_span,
                        std::span<const float>(lane_rows_buf[a].data(), uint64_t(steps_a) * channels),
                        std::span<const float>(lane_mem_buf[a]).first(uint64_t(steps_a) * channels),
                        pr.base, {TargetDFlash2Selection::choose, &selector, allow_topk});
                require(selector.decision && selector.publication &&
                        verified.committed == 1u + selector.decision->accepted &&
                        selector.publication->prefix == stack.position(),
                        "single-tail grouped DFlash2 publication differs");
                auto& decision = *selector.decision;
                if (mtp_lookup && mtp_lookup_valid && decision.accepted > 0) {
                    mtp_lookup->append(mtp_lookup->epoch(), pr.base + 1, cand_span.subspan(1, decision.accepted));
                }
                const uint32_t rem_packet = jb.generate - uint32_t(jb.generated.size());
                const bool need_logits = (verified.committed >= rem_packet) ||
                    selector.publication->stopped || !selector.publication->pending.has_value()
#ifdef TOKSPUR_PRIVATE_LOGIT_TRACE
                    || bool(logit_trace)
#endif
                    ;
                if (!verified.logits.empty()) {
                    std::copy(verified.logits.begin(), verified.logits.end(), mtp_spare->logits.begin());
                } else if (need_logits) {
                    stack.read_verified_committed_logits(verified.committed, mtp_spare->logits);
                }
                mtp_spare->position = pr.base;
                mtp_spare->batch = verified.verification;
                mtp_spare->batch.gpu_ms += verified.recovery.gpu_ms;
                mtp_spare->batch.wall_ms += verified.recovery.wall_ms;
                retained.exchange(mtp_spare, stack.position(), {});
                for (uint32_t t = 1; t <= verified.committed; ++t) {
                    require(sampler.committed_input(pr.base + t, cand_span[t - 1]),
                            "single-tail grouped DFlash2 publication invalidated entropy");
                }
                const auto cap = stack.last_dflash_capture();
                const double prime_before_l = mtp_prime_gpu_ms;
                const auto p_started = Clock::now();
                if (dflash2->deferred_context()) dflash2->stage_context_commit(cap.rows, verified.committed, pr.base);
                else mtp_prime_gpu_ms += dflash2->commit_context(cap.rows, verified.committed, pr.base).gpu_ms;
                mtp_prime_calls += verified.committed;
                mtp_prime_wall_ms += milliseconds(p_started);

                sampler.publish(std::move(decision.random_after));
                if (pr.pending_used) ++mtp_carried_anchors;
                mtp_generation.carry().publish(*selector.publication);
                ++mtp_rounds;
                if (pr.lookup_round) { ++mtp_lookup_rounds; mtp_lookup_accepted += decision.accepted; }
                mtp_accepted += decision.accepted;
                mtp_recoveries += decision.accepted < pr.k;
                const double solo_wall = milliseconds(solo_started);
                const double r_wall = pr.draft_wall + solo_wall;
                if (s0_timing) {
                    (*s0_jobs)[0].record_solo((*s0_jobs)[pr.job_idx], verify_cnt, a, verified.committed,
                        solo_wall, verified.verification, verified.recovery);
                }
                const double obs_ms = dflash2_observation_ms(r_wall, sampler.options().policy);
                if (!pr.lookup_round) {
                    dflash2->observe_verify_round_any(pr.draft.confidences, 1u + pr.k, decision.accepted, obs_ms, !decision.stopped);
                } else {
                    dflash2->note_lookup_round(pr.k, decision.accepted, decision.stopped);
                }
                jb.batch_wall += r_wall;
                jb.batch_gpu += verified.verification.gpu_ms + verified.recovery.gpu_ms + pr.draft_gpu + (mtp_prime_gpu_ms - prime_before_l);

                std::array<uint32_t, 16> round_ids{};
                std::array<float, 16> round_scores{};
                for (uint32_t t = 0; t < verified.committed; ++t) {
                    round_ids[t] = t ? decision.tokens[t - 1].id : pr.anchor;
                    round_scores[t] = t ? decision.tokens[t - 1].source_logit : pr.anchor_score;
                }
                const uint32_t emitted_now = std::min(verified.committed, rem_packet);
                mtp_generation.commit_round(verified.committed, std::span(round_ids).first(verified.committed),
                    std::span(round_scores).first(verified.committed), pr.base, stack.position(),
                    emitted_now, selector.publication->stopped, max_overflow_cap);

                Json::Object round_obj{
                    {"event", Json("mtp_round")}, {"base", Json::integer(pr.base)},
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                    {"gpu_counters_before", Json(Json::Object{
                        {"dispatches", Json::integer(round_dispatches_before)},
                        {"command_buffers", Json::integer(round_commands_before)},
                        {"barriers", Json::integer(round_barriers_before)}})},
#endif
                    {"committed_prefix", Json::integer(stack.position())},
                    {"count", Json::integer(verified.committed)},
                    {"accepted", Json::integer(decision.accepted)},
                    {"proposed", Json::integer(pr.k)}};
                if (mtp_lookup) {
                    round_obj.emplace_back("head_calls", Json::integer(pr.lookup_round ? 0u : pr.k));
                    round_obj.emplace_back("prime_extra", Json::integer(0));
                }
                append_group_draft_trace(round_obj, pr);
                round_obj.emplace_back("draft_wall_ms", number(pr.draft_wall));
                round_obj.emplace_back("draft_gpu_ms", number(pr.draft_gpu));
                round_obj.emplace_back("verification_wall_ms", number(verified.verification.wall_ms));
                round_obj.emplace_back("verification_gpu_ms", number(verified.verification.gpu_ms));
                round_obj.emplace_back("recovery_wall_ms", number(verified.recovery.wall_ms));
                round_obj.emplace_back("recovery_gpu_ms", number(verified.recovery.gpu_ms));
                round_obj.emplace_back("materialization_wall_ms", number(0));
                round_obj.emplace_back("lookahead_anchor", Json(true));
                round_obj.emplace_back("used_carried_anchor", Json(pr.pending_used));
                round_obj.emplace_back("pending_anchor", Json(bool(mtp_generation.carry().peek(stack.position()))));
                round_obj.emplace_back("round_wall_ms", number(r_wall));
                round_obj.emplace_back("timings_qualified", Json(false));
                jb.events.push_back(decorate(Json(std::move(round_obj)), stack.position()));

                for (uint32_t t = 0; t < emitted_now; ++t) {
                    const auto id = round_ids[t];
                    const auto score = round_scores[t];
                    jb.generated.push_back(Json::integer(id));
                    jb.events.push_back(decorate(Json(Json::Object{
                        {"event", Json("token")}, {"id", Json::integer(id)},
                        {"source_logit", number(score)},
                        {"committed_prefix", Json::integer(stack.position())},
                        {"token_prefix", Json::integer(pr.base + t + 1)},
                        {"round_committed_prefix", Json::integer(stack.position())},
                        {"entropy_words", Json::integer(sampler.random().words_consumed())},
                        {"gpu_profile", Json()}}), stack.position()));
                    if (selector.publication->stopped && t == verified.committed - 1) {
                        jb.stop_id = id;
                        retained.stopped(id);
                        mtp_generation.mark_stop_drained();
                    }
                }
                img.position = stack.position();
                swap_slot_cpu(img);
            }

            // Handle any 1-token ordinary/k==0 terminal steps via the exact singleton path.
            for (uint32_t s_i = 0; s_i < single_cnt; ++s_i) {
                const uint32_t a = single_order[s_i];
                auto& pr = preps[a];
                auto& jb = jobs[pr.job_idx];
                auto& img = *live_images[pr.slot];
                select_target_lane(pr.slot);
                dflash2->select_live_lane(pr.slot);
                swap_slot_cpu(img);
                const auto single_started = Clock::now();
                const double prime_before_l = mtp_prime_gpu_ms;
                if (pr.is_ordinary) {
                    dflash2->reset_burst_streak();
                    struct OrdinaryStepFlagGuard {
                        bool& flag;
                        ~OrdinaryStepFlagGuard() { flag = false; }
                    } flag_guard{dflash2_ordinary_step};
                    dflash2_ordinary_step = geometry.fused_projections;
                    advance(pr.anchor, true);
                } else {
                    if (mtp_lookup && mtp_lookup_valid) {
                        static_cast<void>(mtp_lookup->truncate(mtp_lookup->epoch(), pr.base));
                    }
                    advance(pr.anchor, true);
                }
                sampler.publish(std::move(pr.random));
                if (pr.pending_used) ++mtp_carried_anchors;
                static_cast<void>(mtp_generation.carry().clear());
                jb.generated.push_back(Json::integer(pr.anchor));
                const auto& committed = retained.get(stack.position());
                const double single_wall = milliseconds(single_started);
                const double s_wall = pr.draft_wall + single_wall;
                if (s0_timing) (*s0_jobs)[0].record_single((*s0_jobs)[pr.job_idx], a, single_wall);
                if (!pr.is_ordinary) {
                    const double obs_ms = dflash2_observation_ms(s_wall, sampler.options().policy);
                    dflash2->observe_verify_round_any(pr.draft.confidences, 1u, 0u, obs_ms, true);
                    if (trace_group_draft) {
                        pr.candidates[0] = pr.anchor;
                        Json::Object round_obj{
                            {"event", Json("mtp_round")}, {"base", Json::integer(pr.base)},
                            {"committed_prefix", Json::integer(stack.position())},
                            {"count", Json::integer(1u)},
                            {"accepted", Json::integer(0u)},
                            {"proposed", Json::integer(0u)},
                            {"lookahead_anchor", Json(true)},
                            {"used_carried_anchor", Json(pr.pending_used)},
                            {"pending_anchor", Json(false)},
                            {"round_wall_ms", number(s_wall)},
                            {"timings_qualified", Json(false)}};
                        append_group_draft_trace(round_obj, pr);
                        jb.events.push_back(decorate(Json(std::move(round_obj)), stack.position()));
                    }
                }
                jb.batch_wall += s_wall;
                jb.batch_gpu += committed.batch.gpu_ms + pr.draft_gpu + (mtp_prime_gpu_ms - prime_before_l);
                jb.events.push_back(decorate(Json(Json::Object{
                    {"event", Json("token")},
                    {"id", Json::integer(pr.anchor)},
                    {"source_logit", number(pr.anchor_score)},
                    {"committed_prefix", Json::integer(stack.position())},
                    {"entropy_words", Json::integer(sampler.random().words_consumed())},
                    {"gpu_profile", Json()}}), stack.position()));
                mtp_generation.commit_round(
                    1, std::span(&pr.anchor, 1), std::span(&pr.anchor_score, 1),
                    pr.base, stack.position(), 1, pr.anchor_stop, max_overflow_cap);
                if (pr.anchor_stop) {
                    jb.stop_id = pr.anchor;
                    retained.stopped(pr.anchor);
                    mtp_generation.mark_stop_drained();
                }
                img.position = stack.position();
                swap_slot_cpu(img);
            }
        }

        if (s0_timing) {
            (*s0_jobs)[0].finish_command(milliseconds(group_started));
            for (uint32_t u = 0; u < n_lanes; ++u)
                live_images[jobs[u].slot]->s0_turn.group.merge((*s0_jobs)[u]);
        }

        // Finalise per-lane V2 packet state and emit each lane's standard done record.
        const auto resume_slot = uint32_t(*live_index);
        Json::Array lane_replies;
        for (uint32_t u = 0; u < n_lanes; ++u) {
            auto& jb = jobs[u];
            auto& img = *live_images[jb.slot];
            const uint32_t pos = stack.live_lane_position(jb.slot);
            img.position = pos;
            if (concurrent_state_proof) select_target_lane(jb.slot);
            dflash2->select_live_lane(jb.slot);
            swap_slot_cpu(img);

            const auto finish_started = s0_timing ? Clock::now() : Clock::time_point{};
            const bool lane_live_round = !jb.stop_id && jb.generated.size() < mtp_generation.remaining() &&
                !concurrent_state_proof && !profiling && counter_sampling == ProfileMode::disabled;
            if (dflash2->deferred_context() && (!lane_live_round || mtp_generation.stop_queued())) {
                const auto fl_started = Clock::now();
                const auto fl = dflash2->flush_context();
                const double fl_wall = milliseconds(fl_started);
                jb.batch_wall += fl_wall;
                jb.batch_gpu += fl.gpu_ms;
                mtp_prime_wall_ms += fl_wall;
                mtp_prime_gpu_ms += fl.gpu_ms;
            }
            if (mtp_generation.finish(uint32_t(jb.generated.size()), pos, jb.stop_id.has_value())) {
                ++mtp_discarded_anchors;
            }
            if (!jb.generated.empty()) {
                session_generated_since_reset = true;
                prefilled_prompt_tokens_this_turn = 0;
                sync_parked_lane_tokens(lane_tokens, lane_tokens_valid, {}, jb.generated, 0, 0, pos);
            }

            if (s0_timing) {
                ++s0_turn.group.lane_packets;
                s0_turn.group.lane_finish_wall_ms += milliseconds(finish_started);
            }
            Json lane_done;
            if (lane_live_round) {
                static_cast<void>(gpu.last_profile());
                Json::Object fields{
                    {"event", Json("done")}, {"live_round", Json(true)},
                    {"generated_ids", Json(std::move(jb.generated))},
                    {"committed_prefix", Json::integer(pos)},
                    {"status", Json("length")}, {"finish_reason", Json("length")}, {"stop_id", Json()},
                    {"continuation_allowed", Json(retained.continuable(pos))},
                    {"sampling", sampling_json(sampler, pos)},
                    {"small_gemv_column_splits", Json::integer(small_gemv_splits)},
                    {"block_gemv_formats", Json::integer(block_gemv_formats)},
                    {"mapped_weight_region_limit_bytes", Json::integer(pack_region_limit)},
                    {"stack_execution", Json(execution_name(stack.execution()))},
                    {"recurrent_replay_captures", Json::integer(stack.replay_capture_count())},
                    {"replay_prepared", Json(stack.replay_prepared())},
                    {"request_wall_ms", number(milliseconds(jb.started))},
                    {"generation_batch_wall_ms", number(jb.batch_wall)},
                    {"generation_batch_gpu_ms", number(jb.batch_gpu)}};
                lane_done = math_envelope(Json(std::move(fields)), true, pos);
            } else {
                const auto stats = cache.stats();
                Json::Object fields{
                    {"event", Json("done")},
                    {"generated_ids", Json(std::move(jb.generated))},
                    {"committed_prefix", Json::integer(pos)},
                    {"status", Json(jb.stop_id ? "stopped" : "length")},
                    {"finish_reason", jb.stop_id ? Json("stop") : Json("length")},
                    {"stop_id", jb.stop_id ? Json::integer(*jb.stop_id) : Json()},
                    {"continuation_allowed", Json(retained.continuable(pos))},
                    {"prefill_wall_ms", number(0)},
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
                    {"last_prefill_wall_ms", number(last_prefill_wall_ms)},
                    {"last_prefill_timing", prefill_timing_record(last_prefill_timing)},
#endif
                    {"request_wall_ms", number(milliseconds(jb.started))},
                    {"generation_batch_wall_ms", number(jb.batch_wall)},
                    {"generation_batch_gpu_ms", number(jb.batch_gpu)},
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
                    {"prefill_batch_top10_enabled", Json(gpu.prefill_batch_top10())},
                    {"prefill_batch_mixture_enabled", Json(gpu.prefill_batch_mixture())},
                    {"prefill_dispatches", Json::integer(last_prefill_dispatches)},
                    {"prefill_moe_batch_calls", Json::integer(last_prefill_top10_mixture_stats.moe_batch_calls)},
                    {"prefill_moe_batch_rows", Json::integer(last_prefill_top10_mixture_stats.moe_batch_rows)},
                    {"prefill_moe_batch_min_rows", Json::integer(last_prefill_top10_mixture_stats.moe_batch_min_rows)},
                    {"prefill_moe_batch_max_rows", Json::integer(last_prefill_top10_mixture_stats.moe_batch_max_rows)},
                    {"prefill_top10_batched_calls", Json::integer(last_prefill_top10_mixture_stats.top10_batched_calls)},
                    {"prefill_top10_batched_rows", Json::integer(last_prefill_top10_mixture_stats.top10_batched_rows)},
                    {"prefill_top10_scalar_calls", Json::integer(last_prefill_top10_mixture_stats.top10_scalar_calls)},
                    {"prefill_top10_fallbacks", Json::integer(last_prefill_top10_mixture_stats.top10_fallbacks)},
                    {"prefill_mixture_batched_calls", Json::integer(last_prefill_top10_mixture_stats.mixture_batched_calls)},
                    {"prefill_mixture_batched_rows", Json::integer(last_prefill_top10_mixture_stats.mixture_batched_rows)},
                    {"prefill_mixture_scalar_calls", Json::integer(last_prefill_top10_mixture_stats.mixture_scalar_calls)},
                    {"prefill_mixture_fallbacks", Json::integer(last_prefill_top10_mixture_stats.mixture_fallbacks)},
#endif
                    {"prefill_generation_overlap", Json("none")},
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
                    {"qsa_stage_v8_prepared", Json(qsa_stage_policy.prepared)},
                    {"qsa_stage_v8_enabled", Json(qsa_stage_policy.enabled)},
                    {"qsa_stage_v8_scratch_logical_bytes", Json::integer(qsa_stage_policy.scratch_logical_bytes)},
                    {"qsa_stage_v8_scratch_charged_bytes", Json::integer(qsa_stage_policy.scratch_charged_bytes)},
                    {"qsa_stage_v8_calls", Json::integer(gpu.qsa_stage_v8_calls())},
                    {"qsa_stage_v8_physical_dispatches", Json::integer(2 * gpu.qsa_stage_v8_calls())},
                    {"qsa_stage_v8_extra_dispatches", Json::integer(gpu.qsa_stage_v8_calls())},
                    {"qsa_stage_v8_request_calls", Json::integer(gpu.qsa_stage_v8_calls() - stage_request_before)},
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_FAST_MATH
                    {"qsa_channel_request_calls", Json::integer(gpu.qsa_channel_calls() - channel_request_before)},
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
                    {"verification_max_tokens", Json::integer(8)},
                    {"verification_head_many", Json(verification_max_tokens == 8)},
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
                    {"verification8_branch_reuse", Json(verification8_branch_reuse)},
#endif
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
                    {"hc_exact_mode", Json(hc_exact_name(hc_exact))},
                    {"hc_exact_rows_per_group", Json::integer(1)},
                    {"hc_exact_unroll", Json::integer(16)},
                    {"hc_exact_scratch_logical_bytes", Json::integer(0)},
                    {"hc_exact_scratch_charged_bytes", Json::integer(0)},
                    {"hc_exact_routes", hc_routes_json(gpu.hc_exact_routes())},
                    {"hc_exact_request_routes", hc_routes_json(hc_routes_delta(gpu.hc_exact_routes(), hc_request_before))},
                    {"hc_exact_final_logit_sha256", retained.matches(pos) ? Json(hc_exact_logits_hash(retained.get(pos).logits)) : Json()},
#endif
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
                    {"q8_three_rows_request_routes", q8_three_routes_json(q8_three_routes_delta(gpu.q8_three_rows_routes(), q8_three_request_before))},
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
                    {"wide_q8_exact_enabled", Json(wide_q8_exact)},
                    {"wide_q8_exact_rows_per_group", Json::integer(4)},
                    {"wide_q8_exact_unroll", Json::integer(16)},
                    {"wide_q8_exact_scratch_logical_bytes", Json::integer(0)},
                    {"wide_q8_exact_scratch_charged_bytes", Json::integer(0)},
                    {"wide_q8_exact_routes", wide_routes_json(gpu.wide_q8_exact_routes())},
                    {"wide_q8_exact_request_routes", wide_routes_json(wide_routes_delta(gpu.wide_q8_exact_routes(), wide_request_before))},
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
                    {"wide_q8_many_enabled", Json(wide_q8_many)},
                    {"wide_q8_many_rows_per_group", Json::integer(4)},
                    {"wide_q8_many_unroll", Json::integer(4)},
                    {"wide_q8_many_scratch_logical_bytes", Json::integer(0)},
                    {"wide_q8_many_scratch_charged_bytes", Json::integer(0)},
                    {"wide_q8_many_routes", wide_many_routes_json(gpu.wide_q8_many_routes())},
                    {"wide_q8_many_request_routes", wide_many_routes_json(wide_many_routes_delta(gpu.wide_q8_many_routes(), wide_many_request_before))},
#endif
                    {"checkpoint_reuse", Json("off")},
                    {"checkpoint_ssd_restored", Json(false)},
                    {"checkpoint_restored_tokens", Json::integer(0)},
                    {"replayed_input_tokens", Json::integer(0)},
                    {"checkpoint_capture_wall_ms", number(0)},
                    {"checkpoint_restore_wall_ms", number(0)},
                    {"checkpoint_retained", Json::integer(0)},
                    {"checkpoint_slots", Json::integer(checkpoint_slots)},
                    {"checkpoint_combined_budget_bytes", Json::integer(checkpoint_budget)},
                    {"checkpoint_host_bytes", Json::integer(0)},
                    {"checkpoint_store_host_bytes", Json::integer(stack.checkpoint_memory().host_metadata_bytes)},
                    {"checkpoint_gpu_bytes", Json::integer(stack.checkpoint_memory().gpu_charged_bytes)},
                    {"final_logit_top8", retained.matches(pos) ? top_logits(retained.get(pos).logits) : Json()},
                    {"cache_hits", Json::integer(stats.hits)},
                    {"cache_misses", Json::integer(stats.misses)},
                    {"cache_evictions", Json::integer(stats.evictions)},
                    {"small_gemv_column_splits", Json::integer(small_gemv_splits)},
                    {"hc_q8_splits", Json::integer(hc_q8.splits)},
                    {"hc_q8_scratch_logical_bytes", Json::integer(hc_q8.scratch_logical_bytes)},
                    {"hc_q8_scratch_charged_bytes", Json::integer(hc_q8.scratch_charged_bytes)},
                    {"hc_q8_numerical_tier", Json(hc_q8_numerical_tier(hc_q8.splits))},
                    {"known_token_capacity", Json::integer(use_prefill_nax_4k ? known_token_capacity : stack.known_token_capacity())},
                    {"known_residual_reuse", Json(stack.known_residual_reuse())},
                    {"known_token_prefill", Json(true)},
                    {"stack_execution", Json(execution_name(stack.execution()))},
                    {"recurrent_replay_captures", Json::integer(stack.replay_capture_count())},
                    {"replay_prepared", Json(stack.replay_prepared())},
                    {"capture_resource_bytes", Json::integer(gpu.memory().capture_resource_bytes)},
                    {"capture_binding_aliases", Json::integer(gpu.memory().capture_binding_aliases)},
                    {"capture_binding_alias_span_bytes", Json::integer(gpu.memory().capture_binding_alias_span_bytes)},
                    {"capture_binding_alias_resource_bytes", Json::integer(gpu.memory().capture_binding_alias_resource_bytes)},
                    {"tracked_metal_buffer_bytes", Json::integer(gpu.memory().live_bytes)},
                    {"peak_metal_buffer_bytes", Json::integer(gpu.memory().peak_bytes)},
                    {"gpu_allocation_count", Json::integer(gpu.memory().allocations)},
                    {"gpu_buffer_limit_bytes", Json::integer(gpu.memory().budget)},
                    {"live_captures", Json::integer(gpu.memory().live_captures)},
                    {"imported_weight_backing_bytes", Json::integer(gpu.memory().imported_backing_bytes)},
                    {"native_limit_bytes", Json::integer(native_limit)},
                    {"profile_counter_payload_bytes", Json::integer(gpu.memory().profile_counter_payload_bytes)},
                    {"mapped_weight_region_limit_bytes", Json::integer(pack_region_limit)},
                    {"block_gemv_formats", Json::integer(block_gemv_formats)},
                    {"sampling", sampling_json(sampler, pos)},
                    {"thermal_state", Json::integer(host_thermal_state())},
                    {"ple_cache", Json(Json::Object{
                        {"hits", Json::integer(stats.hits)},
                        {"misses", Json::integer(stats.misses)},
                        {"evictions", Json::integer(stats.evictions)},
                        {"failures", Json::integer(stats.failures)}})},
                    {"stateless_prefill_ple_rows", Json::integer(stateless_prefill_ple_rows)},
                    {"memory", describe(memory())},
                    {"gpu_profile", profile_json(gpu.last_profile())},
                    {"timings_qualified", Json(false)},
                    {"parked_lanes", Json(Json::Object{
                        {"count", Json::integer(parked.lanes.size())},
                        {"bytes", Json::integer(parked_usage().total())},
                        {"budget_bytes", Json::integer(parked_lane_budget_bytes)},
                        {"parks", Json::integer(parked.parks)},
                        {"restores", Json::integer(parked.restores)},
                        {"restored_tokens", Json::integer(parked.restored_tokens)},
                        {"evictions", Json::integer(parked.evictions)},
                        {"skips", Json::integer(parked.skips)}})}};
                if (agent_plain_starts) {
                    fields.emplace_back("agent_plain_starts", Json::integer(agent_plain_starts));
                    fields.emplace_back("agent_start_reselections", Json::integer(agent_start_reselections));
                }
                lane_done = decorate(attach_s0(Json(std::move(fields))), pos);
            }
            swap_slot_cpu(img);
            lane_replies.push_back(Json(Json::Object{
                {"slot", Json::integer(jb.slot)},
                {"events", Json(std::move(jb.events))},
                {"done", std::move(lane_done)}}));
        }

        // Proof collection may have switched the target bank to a different lane.
        if (concurrent_state_proof) select_target_lane(resume_slot);
        auto& final_active = *live_images[*live_index];
        final_active.position = stack.live_lane_position(uint32_t(*live_index));
        dflash2->select_live_lane(uint32_t(*live_index));
        if (references) gpu.configure_flash_reference(final_active.reference);
        swap_slot_cpu(final_active);
        own_memory_guard();
        pressure_reset_required = false;
        if (parked_weight_residency) gpu.note_weight_activity();
        return Json(Json::Object{
            {"event", Json("live_group_round")},
            {"active_slot", Json::integer(*live_index)},
            {"wall_ms", number(milliseconds(group_started))},
            {"lanes", Json(std::move(lane_replies))}});
#else
        throw FormatError("grouped live decode is not compiled in this target build");
#endif
    }
    if (stage && root && root->find("fresh_input")) {
        const auto cuts = fresh_turns::ends(geometry.layers);
        require(geometry.fused_projections && gpu.supports_metal4() && !cuts.empty() && root->object().size() == 1 &&
                root->find("fresh_input")->boolean(), "invalid independent prefill turn");
        const auto started = Clock::now();
        const auto group = stage->unsigned_integer();
        const auto dispatches = gpu.lifetime_dispatches();
        require(live_index && live_gpu_lanes && field(body, "slot").unsigned_integer() == *live_index &&
                !stack.position() && !dflash2->context_len() && !mtp_generation.active() && !overlap_prefill && native_prefill_final_logits &&
                shared_prefix_cache_enabled && ple_overlap && !references && !dflash2->deferred_context_rows() &&
                (!live_suffix.group || (live_suffix.fresh_groups && live_suffix.slot == *live_index)), "expected empty independent lane");
        const auto slot = uint32_t(*live_index);
        auto& image = *live_images[slot];
        const auto& plan = image.prefill;
        require(!image.binding && !image.page_hit && !image.edit_hit && !image.long_repeat &&
                plan.pending() && !plan.restored() && plan.chunks().size() == 1 &&
                !plan.inherited() && !stack.live_prompt_children(slot) && plan.length() == 2048 && plan.length() <= ple_host_cap, "invalid independent packet");
        if (!group && live_suffix.group) {
            stack.reset();
            dflash2->reset();
            live_suffix = {};
            image.prefill = {};
            return Json(Json::Object{{"event", Json("input_cancelled")}, {"slot", Json::integer(slot)}, {"position", Json::integer(stack.position())}});
        }
        require(group == live_suffix.group + 1 && group < cuts.size(), "invalid independent order");
        const auto ids = plan.next_chunk_tokens();
        require(ids.size() == 2048, "invalid independent length");
        files.assert_unchanged();
        own_memory_guard();
        if (parked_weight_residency) gpu.note_weight_activity();
        if (!live_suffix.group) {
            const auto marker = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
            require(marker != ids.rend() && marker.base() - ids.begin() > 1, "invalid marker");
            live_suffix.fresh_groups = uint32_t(cuts.size());
            live_suffix.slot = slot;
            live_suffix.marker = uint32_t(marker.base() - ids.begin() - 1);
            gpu.reset_prefill_top10_mixture_telemetry();
            stack.reset();
            dflash2->reset();
            const auto history = stack.committed_history();
            static_cast<void>(gather_known_dedup(ids, history, ple_chunk_ids, ple_gather_scratch, known_rows, known_embeddings, true, true));
            require(history == stack.committed_history(), "paused gather moved token history");
            if (ple_async) cache.seed_from_dedup(ple_gather_scratch, std::span(known_embeddings).first(ids.size() * channels));
            stateless_prefill_ple_rows += ids.size() * 16;
        }
        const size_t elements = live_suffix.group ? 0 : ids.size() * channels;
        const auto advance = Clock::now();
        const auto result = stack.step_live_suffix(ids, std::span(known_rows).first(elements),
                std::span(known_embeddings).first(elements), live_suffix.fresh_groups, live_suffix.marker);
        require(!result && !stack.position() && !stack.prefill_point_position() && !dflash2->context_len(), "early publication");
        live_suffix.setup_ms += milliseconds_between(started, advance);
        live_suffix.advance_ms += milliseconds(advance);
        live_suffix.dispatches += gpu.lifetime_dispatches() - dispatches;
        ++live_suffix.group;
        return Json(Json::Object{{"event", Json("input_paused")}, {"slot", Json::integer(slot)},
                         {"group", Json::integer(group)}, {"end_layer", Json::integer(cuts[group - 1])},
                         {"position", Json::integer(stack.position())}});
    }
    if (stage) {
        const auto started = Clock::now();
        const auto dispatches = gpu.lifetime_dispatches();
        const auto group = stage->unsigned_integer();
        require(live_index && live_gpu_lanes && field(body, "slot").unsigned_integer() == *live_index &&
                group == live_suffix.group + 1 && group < live_suffix_groups &&
                (!live_suffix.group || live_suffix.slot == *live_index) && !mtp_generation.active() &&
                !overlap_prefill && native_prefill_final_logits && ple_overlap && shared_prefix_cache_enabled,
                "unexpected live suffix stage");
        const auto slot = uint32_t(*live_index);
        const auto& image = *live_images[slot];
        const auto key = parse_live_root(*root);
        const auto& source = *live_images[key.slot];
        const auto& plan = image.prefill;
        require(image.child(slot) && !image.attached && image.binding == key && source.owns(key) &&
                plan.pending() && !plan.restored() && plan.chunks().size() == 1 &&
                plan.inherited() == key.cut && plan.length() == image.bound_ids.size() && plan.length() > key.cut &&
                source.bound_ids.size() >= key.cut &&
                std::equal(source.bound_ids.begin(), source.bound_ids.begin() + key.cut, image.bound_ids.begin()),
                "unavailable live suffix plan");
        const auto ids = std::span(image.bound_ids).subspan(key.cut);
        require(ids.size() == plan.chunks().front().rows && ids.size() >= 2 && ids.size() <= 32 &&
                ids.size() <= ple_host_cap, "live suffix requires one short packet");
        files.assert_unchanged();
        own_memory_guard();
        if (parked_weight_residency) gpu.note_weight_activity();
        if (!live_suffix.group) {
            const auto marker = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
            require(marker != ids.rend() && marker.base() - ids.begin() > 1,
                    "live suffix requires an interior marker");
            live_suffix.slot = slot;
            live_suffix.marker = uint32_t(marker.base() - ids.begin() - 1);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
            gpu.reset_prefill_top10_mixture_telemetry();
#endif
            if (references) {
                live_reference = references->rows(image.bound_ids);
                gpu.configure_flash_reference(live_reference);
            }
            stack.reset();
            dflash2->reset();
            const bool latest = key.cut != source.binding->cut;
            const auto inherit_started = s0_timing ? Clock::now() : Clock::time_point{};
            live_suffix.target_bytes = stack.inherit_live_prompt(key.slot, key.cut, latest);
            live_suffix.draft_bytes = dflash2->inherit_live_prompt(key.slot, key.cut, latest);
            if (s0_timing) live_suffix.inherit_ms = milliseconds(inherit_started);
            const auto history = stack.committed_history();
            static_cast<void>(gather_known_dedup(ids, history, ple_chunk_ids, ple_gather_scratch,
                                                 known_rows, known_embeddings, true, true));
            require(history == stack.committed_history(), "paused gather moved token history");
            if (ple_async) cache.seed_from_dedup(ple_gather_scratch, std::span(known_embeddings).first(ids.size() * channels));
            stateless_prefill_ple_rows += ids.size() * 16;
        }
        require(stack.position() == key.cut && dflash2->context_len() == key.cut && !dflash2->deferred_context_rows(),
                "invalid live suffix frontier");
        const size_t elements = live_suffix.group ? 0 : ids.size() * channels;
        const auto advance = Clock::now();
        const auto result = stack.step_live_suffix(ids, std::span(known_rows).first(elements),
            std::span(known_embeddings).first(elements), live_suffix_groups, live_suffix.marker);
        require(!result && stack.position() == key.cut && !stack.prefill_point_position(),
                "premature live suffix publication");
        live_suffix.setup_ms += milliseconds_between(started, advance);
        live_suffix.advance_ms += milliseconds(advance);
        live_suffix.dispatches += gpu.lifetime_dispatches() - dispatches;
        ++live_suffix.group;
        if (parked_weight_residency) gpu.note_weight_activity();
        return Json(Json::Object{{"event", Json("live_suffix_stage")}, {"slot", Json::integer(slot)},
            {"group", Json::integer(group)}, {"position", Json::integer(key.cut)},
            {"rows", Json::integer(ids.size())}, {"live_root", *root}});
    }
    if (request) {
        const auto plan_started = s0_timing ? Clock::now() : Clock::time_point{};
        require(!live_suffix.group && live_gpu_lanes && live_index && !overlap_prefill && native_prefill_final_logits &&
                shared_prefix_cache_enabled && !mtp_generation.active(),
                "live plans require a selected, idle DFlash2 slot");
        const bool retain = field(body, "retain_live_prompt").boolean();
        require(!streamed_arrivals || !retain, "streamed arrivals cannot retain a fork");
        const auto length = request->array().size();
        require(length > 0 && length <= target_context_length - 2, "invalid live prompt length");
        std::vector<uint32_t> ids;
        ids.reserve(length);
        for (const auto& token : request->array()) {
            const auto id = token.unsigned_integer();
            require(id < shape.vocabulary, "invalid live prompt token");
            ids.push_back(uint32_t(id));
        }
        auto& image = *live_images[*live_index];
        require(!image.binding, "release the previous live root before reusing this lane");
        // Replanning supersedes an abandoned generation on this slot only.
        cross_packet_ple_prefetch.clear_live_slot(uint32_t(*live_index));
        prefill_anchor = {};
        image.page_hit = false;
        image.earlier_hit = image.plan_earlier = false;
        image.edit_hit = false;
        image.planned_cut = 0;
        if (!live_page.published && live_page.slot == *live_index) discard_live_page();
        std::optional<LiveRoot> binding;
        if (root) {
            binding = parse_live_root(*root);
            require((binding->slot == *live_index) == retain && binding->cut < length,
                    "wrong live prompt owner or retention");
            if (retain)
                require(std::pair{binding->epoch, binding->generation} > image.retired,
                        "retired live prompt identity");
            const auto it = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
            require(it != ids.rend(), "missing live assistant marker");
            const auto marker = size_t(it.base() - ids.begin()) - 1;
            require((retain ? marker == binding->cut : marker > binding->cut) && length - marker <= 7,
                    "wrong live prompt cut or suffix");
        }
        require(!long_repeat || (!retain && length > mtp_input_packet_max), "unexpected long repeat plan");
        image.long_repeat = long_repeat != nullptr;
        const auto rows = references ? references->rows(ids) : FlashReferenceRows{};
        const bool compatible = !streamed_arrivals && !root && !retain && (length <= mtp_input_packet_max || image.long_repeat) &&
            image.repeat_reference.bits == rows.bits && image.repeat_reference.end == rows.end &&
            image.repeat_logits.size() == shape.vocabulary && image.repeat_policy == gpu.kernel_policy() &&
            image.repeat_execution == uint32_t(stack.execution()) && image.repeat_residual == stack.known_residual_reuse();
        const bool hit = compatible && image.repeat_ids == ids &&
            stack.live_repeat_point_position() == length && dflash2->live_repeat_point_position() == length;
        const auto lcp = shared_prefix_best_lcp(shared_prefix_cache.recent_prefixes, ids,
            SharedPrefixCacheState::boundary_tokens, shared_prefix_cache.max_prefix_tokens);
        // The shared page stays inside the first packet. A slot's own point
        // can span packets, with the same physical grid through the cut.
        const auto checkpoint = prompt_checkpoint(length, 0);
        const auto marker = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
        const auto ideal = first_prompt_boundary(length, 512, 0, [](size_t) { return true; });
        require(!edit || (ideal && marker != ids.rend() && marker - ids.rbegin() < 7 &&
                         size_t(marker.base() - ids.begin()) > ideal + 1),
                "invalid live edit boundary");
        const bool boundary = !streamed_arrivals && !root && !retain && checkpoint >= 2048 && checkpoint % 512 == 0 &&
            checkpoint + 64 <= length && marker != ids.rend() &&
            size_t(marker.base() - ids.begin()) > checkpoint + 1;
        const bool candidate = boundary && (!edit || checkpoint == ideal) &&
            checkpoint <= mtp_input_packet_max && checkpoint <= TextStack::live_page_capacity(target_context_length);
        const bool owner = boundary && (edit || length <= mtp_input_packet_max);
        const bool same_prefix = *live_index < live_earlier_slots && owner && edit && compatible && image.earlier_valid &&
            ids.size() > 24576 && image.repeat_ids.size() > 24576 &&
            std::equal(ids.begin(), ids.begin() + 24576, image.repeat_ids.begin());
        const bool local = owner && compatible && image.edit_cut == checkpoint &&
            image.repeat_ids.size() > checkpoint &&
            std::equal(ids.begin(), ids.begin() + checkpoint, image.repeat_ids.begin()) &&
            stack.live_edit_point_position() == checkpoint && dflash2->live_edit_point_position() == checkpoint;
        const bool match = candidate && !hit && live_page.published &&
            live_page.ids.size() == checkpoint && std::equal(live_page.ids.begin(), live_page.ids.end(), ids.begin()) &&
            live_page.matches(gpu.kernel_policy(), uint32_t(stack.execution()), stack.known_residual_reuse(), rows) &&
            stack.live_page_position() == checkpoint && dflash2->live_page_position() == checkpoint;
        auto& plan = image.prefill;
        if (binding) {
            if (!live_before_roots) {
                require(retain, "live child has no charged root");
                live_before_roots = gpu.memory().live_bytes;
            }
            image.bound_ids.assign(ids.begin(), ids.end());
            image.attached = image.sealed = image.aborted = false;
            image.binding = binding;
        }
        if (binding && !retain) {
            const auto& source = *live_images[binding->slot];
            require(source.owns(*binding) && source.bound_ids.size() >= binding->cut &&
                    live_points_compatible(*binding, true),
                    "unavailable live prompt parent");
            plan.prepare_child(prefill_partition, std::span(source.bound_ids).first(binding->cut),
                               std::move(ids), mtp_input_packet_max, checkpoint);
        } else if (streamed_arrivals) {
            plan.prepare_streamed(prefill_partition, std::move(ids), mtp_input_packet_max, checkpoint, lcp);
        } else {
            plan.prepare_prompt(prefill_partition, std::move(ids), mtp_input_packet_max,
                                checkpoint, lcp, retain, hit, image.long_repeat);
        }
        auto widths = candidate ? plan.page_widths(checkpoint) : std::nullopt;
        if (candidate && hit && local) {
            widths = LivePrefillPlan::saved_page(checkpoint, image.edit_widths);
            if (widths) {
                image.planned_cut = image.edit_cut;
                image.planned_widths = image.edit_widths;
            }
        }
        image.page_cut = widths ? uint32_t(checkpoint) : 0;
        image.page_widths = widths.value_or(LivePageWidths{});
        if (owner && !hit) {
            if (const auto prefix = plan.edit_widths(checkpoint)) {
                image.planned_cut = uint32_t(checkpoint);
                image.planned_widths = *prefix;
            }
        }
        if (!hit) {
            const auto spare = (*live_index < live_earlier_slots && owner && edit &&
                                checkpoint == ideal && checkpoint > 24576 && checkpoint < 28672)
                ? plan.earlier_widths() : std::nullopt;
            const bool saved = spare && same_prefix &&
                image.earlier_widths == *spare && stack.live_edit_point_position(true) == 24576 &&
                dflash2->live_edit_point_position(true) == 24576;
            image.edit_hit = local && plan.restore_edit(checkpoint, image.edit_widths);
            if (spare && (!image.edit_hit || saved)) {
                image.plan_earlier = true;
                image.proposed_earlier = *spare;
                if (!image.edit_hit && saved) {
                    image.earlier_hit = plan.restore_earlier(image.earlier_widths);
                    image.edit_hit = image.earlier_hit;
                }
            }
            image.page_hit = !image.edit_hit && match && plan.restore_page(checkpoint, live_page.widths);
        }
        Json::Array chunks;
        for (const auto& chunk : plan.chunks()) chunks.emplace_back(Json::integer(chunk.rows));
        Json::Object reply{{"event", Json("live_prefill_plan")}, {"slot", Json::integer(*live_index)},
            {"length", Json::integer(length)}, {"chunks", Json(std::move(chunks))},
            {"restored", Json::integer(hit ? length : image.earlier_hit ? 24576 : image.edit_hit ? image.planned_cut :
                                       image.page_hit ? image.page_cut : 0)}};
        if (root) {
            reply.emplace_back("live_root", *root);
            reply.emplace_back("inherited", Json::integer(plan.inherited()));
        }
        if (s0_timing) (*s0_pending_plans)[*live_index] = milliseconds(plan_started);
        return Json(std::move(reply));
    }
    // Ordinary commands already enforce file identity and memory guards.
    // Also check before incurring the one-time allocation or digest cost.
    if (prepare || !live_gpu_lanes || !body.find("live_switch")) {
        files.assert_unchanged();
        own_memory_guard();
    }
    const auto active = stack.position();
    const auto* select = body.find("live_switch");
    const size_t index = select ? select->unsigned_integer() : 0;
    require(!select || (index < live_images.size() && live_index != index), "invalid live isolation slot");
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    const auto* prompt = body.find("live_prompt_digest");
    const auto* frontier = body.find("live_frontier_digest");
    // The carrier probe consumes both pre-header checkpoints. Restoring the
    // outer state afterwards cannot re-seal them for a subsequent child.
    require(!prompt || !live_gpu_lanes || (live_index && !live_images[*live_index]->binding),
            "cannot probe a bound live prompt");
    if (frontier) {
        // Inspect only an ordinary input on its own lane, including an
        // interior chunk without logits. Never flush a missing draft row.
        require(live_gpu_lanes == 2 && live_index && !live_images[*live_index]->binding &&
                !live_suffix.group && !mtp_generation.active() && !session_generated_since_reset &&
                active && active <= target_context_length - 2 && active == frontier->unsigned_integer() &&
                active <= live_images[*live_index]->prefill.length() &&
                shared_prefix_cache.active_valid && shared_prefix_cache.active_tokens.size() == active &&
                lane_tokens_valid && lane_tokens == shared_prefix_cache.active_tokens &&
                dflash2->context_len() == active && !sampler.options().policy.temperature,
                "invalid two-lane input frontier");
        if (dflash2->deferred_context_rows() || !dflash2->ring_window_clean()) {
            return Json(Json::Object{{"event", Json("live_frontier_digest")}, {"position", Json::integer(active)},
                {"complete", Json(false)}, {"pending", Json::integer(dflash2->deferred_context_rows())}});
        }
    } else if (!release && (!select || (!prepare && !live_gpu_lanes))) {
        require(!live_cut && (select || ((prompt ? prompt : body.find("live_digest"))->boolean() && live_index && active)),
                "expected a complete prompt and active digest");
        require(live_index ? active != 0 : !active && select, "unexpected live isolation transition");
        if (active) {
            if (dflash2->deferred_context()) static_cast<void>(dflash2->flush_context());
            require(active <= 4096 && retained.matches(active) && sampler.matches(active) &&
                    !sampler.options().policy.temperature && dflash2->context_len() == active &&
                    dflash2->ring_window_clean() && lane_tokens_valid && !live_test_prompt.empty() &&
                    lane_tokens.size() + mtp_generation.pending_overflow() == active &&
                    (!mtp_lookup || (mtp_lookup_valid && mtp_lookup->committed_length() == active)),
                    "incomplete live packet boundary");
        }
    }
#else
    require(release || (select && (prepare || live_gpu_lanes)), "expected a negotiated live slot");
#endif
    const auto initialize = [&](LivePacketImage& image) {
        image.sampler = TargetSampler({}, target_context_length, &utf8_mask);
        image.generation.configure_controller_policy(mtp_generation.controller_policy());
        if (mtp_lookup) {
            image.lookup = std::make_unique<PromptLookup>(mtp_lookup->config());
            image.lookup_valid = true;
        }
    };
    const auto exchange = [&](LivePacketImage& image) {
        using std::swap;
        swap(sampler, image.sampler); swap(retained, image.retained);
        swap(mtp_generation, image.generation); swap(mtp_lookup, image.lookup);
        swap(mtp_lookup_valid, image.lookup_valid);
        swap(lane_tokens, image.published); swap(lane_tokens_valid, image.published_valid);
        swap(shared_prefix_cache.active_tokens, image.prefix);
        swap(shared_prefix_cache.active_valid, image.prefix_valid);
        swap(live_cut, image.cut); swap(first_prompt_at, image.first_prompt);
        swap(freeze_at, image.freeze); swap(fork_at, image.fork);
        swap(predecessor_at, image.predecessor); swap(root_restored, image.root);
        swap(live_reference, image.reference);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        swap(live_test_prompt, image.prompt);
#endif
        swap(session_generated_since_reset, image.generated);
        swap(save_retry_boundary, image.retry);
        swap(prefilled_prompt_tokens_this_turn, image.prefilled);
        if (s0_timing) swap(s0_turn, image.s0_turn);
        swap(prefill_anchor, image.prefill_anchor);
        swap(mtp_head_calls, image.head_calls); swap(mtp_proposed, image.proposed);
        swap(mtp_prime_calls, image.prime_calls); swap(mtp_rounds, image.rounds);
        swap(mtp_accepted, image.accepted); swap(mtp_recoveries, image.recoveries);
        swap(mtp_lookup_rounds, image.lookup_rounds); swap(mtp_lookup_accepted, image.lookup_accepted);
        swap(mtp_carried_anchors, image.carried); swap(mtp_discarded_anchors, image.discarded);
        swap(mtp_priming_batch_submits, image.submits);
        swap(mtp_head_gpu_ms, image.head_gpu); swap(mtp_head_wall_ms, image.head_wall);
        swap(mtp_prime_gpu_ms, image.prime_gpu); swap(mtp_prime_wall_ms, image.prime_wall);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
        swap(last_prefill_wall_ms, image.prefill_wall); swap(last_prefill_dispatches, image.prefill_dispatches);
        swap(last_prefill_top10_mixture_stats, image.mixture); swap(last_prefill_timing, image.timing);
#endif
    };

    if (release) {
        require(live_index && live_gpu_lanes && !mtp_generation.active(), "live branch still generating");
        auto& image = *live_images[*live_index];
        const auto key = parse_live_root(*release);
        require(image.binding == key, "wrong live release identity");
        if (key.slot == *live_index) {
            require(live_points_compatible(key, false), "live parent still in use");
        }
        static_cast<void>(gpu.last_profile());
        const auto copied = stack.release_live_lane();
        cross_packet_ple_prefetch.clear_live_slot(uint32_t(*live_index));
        if (live_suffix.group && live_suffix.slot == *live_index) live_suffix = {};
        prefill_anchor = {};
        dflash2->reset();
        // Reset counters to the same ready frontier as the wire peer. Reuse
        // the per-slot lookup allocation instead of allocating a fifth lane.
        LivePacketImage fresh;
        fresh.sampler = TargetSampler({}, target_context_length, &utf8_mask);
        fresh.generation.configure_controller_policy(mtp_generation.controller_policy());
        if (mtp_lookup) {
            static_cast<void>(mtp_lookup->reset());
            fresh.lookup = std::move(mtp_lookup);
            fresh.lookup_valid = true;
        }
        exchange(fresh);
        if (references) gpu.configure_flash_reference(live_reference);
        if (key.slot == *live_index) image.retired = {key.epoch, key.generation};
        image.binding.reset();
        image.bound_ids.clear();
        image.attached = image.sealed = image.aborted = false;
        image.prefill = {};
        image.long_repeat = false;
        image.earlier_hit = image.plan_earlier = image.earlier_valid = false;
        image.edit_cut = image.planned_cut = image.page_cut = 0;
        image.page_hit = image.edit_hit = false;
        image.repeat_ids.clear();
        image.repeat_logits.clear();
        image.position = 0;
        require(!stack.position() && !dflash2->context_len() && live_before_roots &&
                !stack.prefill_point_position() && !dflash2->prefill_point_position() &&
                !stack.live_latest_point_position() && !dflash2->live_latest_point_position() &&
                !dflash2->deferred_context_rows(), "live release did not drain");
        // A staged suffix already borrows its root even before the first
        // DONE. A planned but unstarted child has no physical reference yet.
        std::array<uint32_t, 4> borrowers{};
        bool bound = false;
        for (uint32_t i = 0; i < live_gpu_lanes; ++i) {
            const auto& peer = *live_images[i];
            if (!peer.binding) continue;
            bound = true;
            if (peer.child(i) && (peer.attached || (live_suffix.group && live_suffix.slot == i)))
                ++borrowers[peer.binding->slot];
        }
        for (uint32_t i = 0; i < live_gpu_lanes; ++i)
            require(stack.live_prompt_children(i) == borrowers[i], "live prompt reference count mismatch");
        if (!bound) {
            static_cast<void>(gpu.last_profile());
            require(gpu.memory().live_bytes == *live_before_roots, "live release changed the Metal charge");
            live_before_roots.reset();
        }
        return Json(Json::Object{{"event", Json("live_release")}, {"slot", Json::integer(*live_index)},
            {"live_root", *release}, {"position", Json::integer(0)}, {"copied_state_bytes", Json::integer(copied)}});
    }

    // Reserve all banks before the first prompt. The existing lane
    // allowance is used exclusively, with RAM parking disabled.
    if (prepare) {
        const auto n = prepare->unsigned_integer();
        require(select && !live_index && !active && !live_gpu_lanes && index == 0 &&
                ((n >= 2 && n <= 4 && target_context_length == 32768) || (n == 2 && streamed_arrivals)) &&
                !use_prompt_delta &&
                parked.lanes.empty() && shared_prefix_cache.anchors.empty(),
                "expected an empty private worker and 2-4 independent GPU lanes");
        const auto count = uint32_t(n);
        // Each extra lane retains its own lookup, sampler, history and logits.
        const auto extra = checked_add(mtp_lookup ? mtp_lookup->charged_bytes() : 0, 4ull << 20);
        const auto repeat = checked_add(checked_mul(shape.vocabulary, sizeof(float)),
                                        checked_mul(target_context_length, sizeof(uint32_t)));
        const auto recent = checked_mul(SharedPrefixCacheState::max_recent_sessions,
                                        checked_mul(shared_prefix_cache.max_prefix_tokens, sizeof(uint32_t)));
        const auto ids = checked_mul(target_context_length, sizeof(uint32_t));
        const auto page = checked_add(sizeof(LivePage), checked_mul(mtp_input_packet_max, sizeof(uint32_t)));
        const auto metadata = checked_add(sizeof(LivePacketImage), checked_mul(2, ids));
        const auto host = checked_add(checked_add(recent, page), checked_mul(count,
            checked_add(metadata, checked_add(extra, checked_add(repeat, ids)))));
        const auto before = gpu.memory();
        // Each earlier cut owns both snapshots. Keep the existing slot count even if only some fit.
        uint32_t earlier = use_prefill_nax_4k && !streamed_arrivals && target_context_length == 32768 ? count : 0;
        uint64_t draft = 0;
        for (;;) {
            draft = dflash2->live_lane_bytes(count, earlier);
            const auto banks = checked_add(stack.live_lane_bytes(count, earlier), draft);
            if (live_group_bank_fits(banks, host, parked_lane_budget_bytes, before.live_bytes, before.budget) &&
                cache_allocation_admitted(memory(), checked_add(banks, host))) break;
            require(earlier != 0, "independent GPU lanes exceed the worker or lane budget");
            --earlier;
        }
        const auto budget = parked_lane_budget_bytes - host;
        live_page.ids.reserve(mtp_input_packet_max);
        for (uint32_t i = 0; i < count; ++i) {
            live_images[i] = std::make_unique<LivePacketImage>();
            initialize(*live_images[i]);
            live_images[i]->bound_ids.reserve(target_context_length);
            live_images[i]->repeat_ids.reserve(target_context_length);
            live_images[i]->repeat_logits.reserve(shape.vocabulary);
        }
        live_target_bytes = stack.prepare_live_lanes(count, budget - draft, earlier);
        live_draft_bytes = dflash2->prepare_live_lanes(count, budget - live_target_bytes, earlier);
        live_earlier_slots = earlier;
        live_lane_host_bytes = host;
        own_memory_guard();
        live_gpu_lanes = count;
    }
    if (select && live_gpu_lanes) {
        // Incomplete prefill need not have logits or a complete draft window.
        // An aborted generation may have committed KV beyond its visible IDs.
        // Retain its physical frontier until a fresh reset of just this slot.
        // Staged taps belong to this generation. Their absolute interval
        // is checked against the draft position before the banks move.
        const auto valid_stage = [&]() {
            const auto rows = dflash2->deferred_context_rows();
            return !rows || (mtp_generation.active() && mtp_generation.is_v2() &&
                             !mtp_generation.stop_queued() && rows <= mtp_generation.committed());
        };
        require(index < live_gpu_lanes && valid_stage() &&
                dflash2->context_len() == active && !sampler.options().policy.temperature,
                "unknown GPU slot or invalid pending draft context");
        auto& next = *live_images[index];
        const bool restore = next.position != 0;
        const auto before = gpu.memory();
        const auto dispatches = gpu.lifetime_dispatches(), commands = gpu.lifetime_command_buffers();
        const auto start = Clock::now();
        static_cast<void>(gpu.last_profile());
        const auto drained = Clock::now();
        const auto copied = stack.select_live_lane(uint32_t(index), mtp_generation.active() && !mtp_generation.stop_queued());
        dflash2->select_live_lane(uint32_t(index));
        if (references) gpu.configure_flash_reference(next.reference);
        if (live_index) {
            auto& prev = *live_images[*live_index];
            prev.position = active;
            exchange(prev);
        }
        exchange(next);
        live_index = index;
        const auto bound = Clock::now();
        require(valid_stage() && stack.position() == next.position && dflash2->context_len() == next.position &&
                gpu.memory().allocations == before.allocations && gpu.memory().live_bytes == before.live_bytes &&
                (copied ? gpu.lifetime_dispatches() > dispatches && gpu.lifetime_command_buffers() > commands :
                          gpu.lifetime_dispatches() == dispatches && gpu.lifetime_command_buffers() == commands),
                "resident switch lost its position or unaccounted GPU work");
        return Json(Json::Object{{"event", Json("live_switch")}, {"slot", Json::integer(index)},
            {"restored", Json(restore)}, {"position", Json::integer(stack.position())},
            {"earlier_slots", Json::integer(live_earlier_slots)}, {"lane_host_bytes", Json::integer(live_lane_host_bytes)},
            {"lane_budget_bytes", Json::integer(parked_lane_budget_bytes)},
            {"gpu_lanes", Json::integer(live_gpu_lanes)}, {"target_bytes", Json::integer(live_target_bytes)},
            {"draft_bytes", Json::integer(live_draft_bytes)}, {"copied_state_bytes", Json::integer(copied)},
            {"drain_ns", Json::integer(std::chrono::duration_cast<std::chrono::nanoseconds>(drained-start).count())},
            {"bind_ns", Json::integer(std::chrono::duration_cast<std::chrono::nanoseconds>(bound-drained).count())}});
    }
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
#include "live_isolation.inc"
#else
    throw FormatError("resident GPU lanes have not been prepared");
#endif
};

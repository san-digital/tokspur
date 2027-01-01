#include "tokspur/fresh_turns.hpp"
#include "tokspur/prefill_partition.hpp"
#include "tokspur/operator_checkpoints.hpp"
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
#include "tokspur/moe_q8_three_rows.hpp"
#endif
#include "tokspur/stack.hpp"
#include "tokspur/agent_lookup.hpp"
#include "tokspur/model.hpp"
#include "tokspur/carrier_phase.hpp"
#if defined(TOKSPUR_PRIVATE_KNOWN_QSA_ROWS) && (!defined(TOKSPUR_PRIVATE_VERIFY_QSA_ROWS) || !defined(TOKSPUR_PRIVATE_VERIFY_EIGHT))
#error "known QSA row spike requires the isolated verifier-row build lineage"
#endif
#if defined(TOKSPUR_PRIVATE_VERIFICATION_COST) || defined(TOKSPUR_PRIVATE_SAMPLED_VERIFICATION_COST) || defined(TOKSPUR_PRIVATE_CONCURRENT_DISPATCH)
#include <CommonCrypto/CommonDigest.h>
#endif
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
#include "tokspur/qsa_stage_v8.hpp"
#endif
#include "tokspur/gguf.hpp"
#include "tokspur/speculative_controls.hpp"
#include "tokspur/recurrent_tile.hpp"
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
#include "tokspur/prefill_gdn.hpp"
#include "tokspur/prefill_attention.hpp"
#include "tokspur/resident_rows.hpp"
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
#include "tokspur/attention_tile.hpp"
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
#include "tokspur/verify_nax.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
#include <unistd.h>
#endif

namespace tokspur {
namespace {
struct RecurrentPair { GdnState current, next; };
struct AttentionPair { QsaCache cache; GpuView current, next; };
using LayerState = std::variant<RecurrentPair, AttentionPair>;
struct RecurrentRun {
    size_t begin, end; // Half-open, all recurrent; sparse attention is never recorded.
    uint32_t dispatches;
    std::array<GraphCapture, 2> captures{};
};
void require(bool ok, const char* message) { if (!ok) throw FormatError(message); }
void require_all_finite(std::span<const float> vals, const char* message) {
    size_t idx = 0;
#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (; idx + 16 <= vals.size(); idx += 16) {
        const float* fp = vals.data() + idx;
        const uint32x4_t c0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(fp)), exp_mask), exp_mask);
        const uint32x4_t c1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(fp + 4)), exp_mask), exp_mask);
        const uint32x4_t c2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(fp + 8)), exp_mask), exp_mask);
        const uint32x4_t c3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(fp + 12)), exp_mask), exp_mask);
        bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3)));
    }
    require(vmaxvq_u32(bad) == 0u, message);
#endif
    for (; idx < vals.size(); ++idx) require(std::isfinite(vals[idx]), message);
}
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
struct AgentState {
    std::vector<LayerState> layers;
    GpuView memory, next_memory;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    // Stays indexed by logical slot, even while layers are bound to the stack.
    ResidentFamily family{};
    uint32_t parent = 0;
    uint64_t borrowed_epoch = 0;
#endif
};
struct ChunkedPrefillStore {
    MetalGraph& g;
    std::vector<AgentState> agents;
    struct PrefillPoint {
        GpuView state{}, hc{}, memory{};
        // Matrix and convolution for recurrent layers, sum in slot 0 for attention.
        std::vector<std::array<GpuView, 2>> layers;
        // A sealed point is either a consuming cut or a repeatable full prompt.
        uint32_t capturing = 0, position = 0, repeat_position = 0;
        NgramHistory history{};
        bool empty() const { return !capturing && !position && !repeat_position; }
    } point;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    struct LiveLanes {
        struct Checkpoint {
            GpuView state{};
            NgramHistory history{};
            uint32_t cut = 0;
            bool edit = false;
        };
        struct Slot {
            AgentState state;
            PrefillPoint point;
            // Always indexed by logical slot. The accepted KV stays in
            // the parent's bank, as it does for an interior prompt point.
            Checkpoint latest, earlier;
            NgramHistory history{};
            uint32_t prefix = 0;
            bool suspended = false;
        };
        MetalGraph& g;
        // The active slot is held in Impl. Allocation ownership never moves.
        std::array<Slot, 4> slots{};
        std::array<GpuView, 3> banks{};
        GpuView latest_bank{};
        Checkpoint page;
        uint32_t count, active = 0;
        bool poisoned = false;
        struct PendingSuffix {
            uint32_t slot = 0, base = 0, steps = 0, marker = 0, groups = 0, completed = 0;
            size_t layers = 0;
            uint64_t epoch = 0;
            std::array<uint32_t, 2048> tokens{};
            BatchResult batch{};
        } suffix;
        bool staging() const { return suffix.steps && suffix.slot == active; }
        // A paused packet keeps its rollback image at the end of each
        // backup. Ordinary verification and tail exchange use the front.
        uint64_t reserved(size_t k, uint64_t stride, uint32_t compression) const {
            return stride * (k == 2 ? (suffix.base + suffix.steps) / compression - suffix.base / compression
                                    : suffix.steps);
        }
        LiveLanes(MetalGraph& graph, uint32_t n) : g(graph), count(n) {}
        void use_suspended_banks(uint32_t exclude_slot_mask = 0) const {
            // Slot zero uses the original stack allocations. Each additional
            // slot has one charged bank. Keep paused generations in the Metal
            // working set while another slot performs a long prefill or decode.
            for (uint32_t i = 1; i < count; ++i)
                if (slots[i].suspended && (exclude_slot_mask & (1u << i)) == 0u)
                    g.use_suspended_live_bank(banks[i - 1]);
        }
        ~LiveLanes() {
            if (latest_bank.owner) try { g.release(latest_bank); } catch (...) {}
            if (page.state.owner) try { g.release(page.state); } catch (...) {}
            for (auto v : banks) if (v.owner) try { g.release(v); } catch (...) {}
        }
    };
    std::unique_ptr<LiveLanes> live;
#endif
    GpuView agent_mixed, agent_logits;
    GdnChunkMode mode = GdnChunkMode::fused;
    bool legacy_order = false;
    PrefillLayerScratch layer{};
    GpuView prefill_core_arena{};
    GdnChunkScratch gdn{};
    GdnState gdn_work{};
    QsaPrefillScratch qsa{};
    MoeMmManyScratch moe{};
    std::vector<std::variant<GdnPrefillLayouts, AttentionPrefillLayouts>> layouts;
    std::vector<std::array<GpuView, 3>> cache_backup;
    std::vector<GpuView> owned;
    uint64_t charged = 0;
    explicit ChunkedPrefillStore(MetalGraph& graph) : g(graph) { owned.reserve(1024); }
    template<class Range> void keep(const Range& views) { for (auto v : views) if (v.owner) owned.push_back(v); }
    GpuView zeros(uint64_t bytes, const char* label = "prefill physical cache rollback") { const auto v = g.zeros(bytes, label); owned.push_back(v); return v; }
    ~ChunkedPrefillStore() { for (auto i = owned.rbegin(); i != owned.rend(); ++i) try { g.release(*i); } catch (...) {} }
};
#endif
std::atomic<uint64_t> next_checkpoint_owner{1};
uint64_t checkpoint_owner() {
    auto owner = next_checkpoint_owner.load(std::memory_order_relaxed);
    do {
        require(owner < std::numeric_limits<uint64_t>::max(), "checkpoint owner space exhausted");
    } while (!next_checkpoint_owner.compare_exchange_weak(owner, owner + 1, std::memory_order_relaxed));
    return owner;
}
struct CheckpointSlot {
    GpuView storage{};
    NgramHistory history{};
    uint64_t generation = 0;
    uint32_t prefix = 0;
    bool valid = false;
    std::atomic<uint64_t> reader_epoch{0};
    std::atomic<bool> cancel_spill{false};

    CheckpointSlot() = default;
    CheckpointSlot(const CheckpointSlot& other)
        : storage(other.storage), history(other.history), generation(other.generation),
          prefix(other.prefix), valid(other.valid),
          reader_epoch(other.reader_epoch.load(std::memory_order_relaxed)),
          cancel_spill(other.cancel_spill.load(std::memory_order_relaxed)) {}
    CheckpointSlot& operator=(const CheckpointSlot& other) {
        if (this != &other) {
            storage = other.storage;
            history = other.history;
            generation = other.generation;
            prefix = other.prefix;
            valid = other.valid;
            reader_epoch.store(other.reader_epoch.load(std::memory_order_relaxed), std::memory_order_relaxed);
            cancel_spill.store(other.cancel_spill.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }
};
struct CheckpointStore {
    std::array<CheckpointSlot, maximum_stack_checkpoint_slots> slots{};
    uint64_t owner = 0, generation = 0, payload_bytes = 0, gpu_charged_bytes = 0;
    uint32_t capacity = 0;
    std::array<uint32_t, 2> kernel_policy{};
    bool residual_reuse = false;
};
struct VerificationStore {
    RecurrentScratch recurrent{};
    GdnCoreReplayScratch replay{};
    std::vector<GdnCoreTape> tapes;
    std::vector<GpuView> first_sums, owned;
    GpuView streams{}, second{}, memory_streams{}, embeddings{}, first_memory{}, logits{};
    std::vector<float> host_streams;
    std::array<std::vector<float>, 3> host_logits; // pre-round, after first, after second
    std::array<std::vector<uint64_t>, 2> lookup_rows;
    uint64_t gpu_charged_bytes = 0, host_charged_bytes = 0, tape_payload_bytes = 0;
    std::array<uint32_t, 2> kernel_policy{};
    bool residual_reuse = false;
};
struct FinalHcTap {
    uint32_t capacity = 8;
    std::vector<float> current, candidate;
    uint32_t count = 0, width = 0;
    uint64_t charged_bytes = 0;
};
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
struct DFlashTap {
    std::vector<int32_t> slot_for_layer;
    uint32_t slot_count = 0, slot_width = 0, known_capacity = 0, verify_capacity = 8;
    DFlash2TapDtype tap_dtype = DFlash2TapDtype::fp32;
    GpuView known_gpu{}, verify_gpu{};
    std::vector<GpuView> owned;
    uint64_t gpu_charged_bytes = 0;
    StackDFlashCapture last_capture{};
};
inline void require_all_finite_dflash_tap(const DFlashTap& tap, const void* host_ptr, uint32_t rows, const char* what) {
    const uint64_t elems = uint64_t(rows) * tap.slot_count * tap.slot_width;
    if (tap.tap_dtype == DFlash2TapDtype::bf16) {
        const auto* raw = static_cast<const uint16_t*>(host_ptr);
        for (uint64_t i = 0; i < elems; ++i) {
            require((raw[i] & 0x7f80u) != 0x7f80u, what);
        }
    } else {
        require_all_finite(std::span<const float>(static_cast<const float*>(host_ptr), elems), what);
    }
}
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
struct VerificationStore8 {
    uint32_t capacity = 8;
    RecurrentScratch recurrent{};
    GdnCoreReplayScratch replay{};
    std::vector<GdnCoreTape> tapes;
    std::vector<GpuView> prefix_sums, owned;
    GpuView streams{}, second{}, memory_streams{}, embeddings{}, prefix_memory{}, mixed{}, logits{}, topk_scratch{}, topk_rows{};
    std::vector<float> host_streams, host_logits; // Capacity + 1 fixed rows: base, then 1..capacity.
    std::array<std::vector<uint64_t>, 16> lookup_rows;
    uint64_t gpu_charged_bytes = 0, host_charged_bytes = 0, tape_payload_bytes = 0;
    std::array<uint32_t, 2> kernel_policy{};
    bool residual_reuse = false;
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    QsaVerifyRowsMemory qsa_rows_memory{};
    QsaScratch qsa_rows{};
    GpuView qsa_scores{}, qsa_factors{};
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    VerifyNaxMoeScratch nax_moe{};
#endif
};
#endif
uint32_t greedy_id(std::span<const float> logits) {
    require(!logits.empty(), "empty greedy target logits");
    uint32_t best = 0;
#ifdef TOKSPUR_PRIVATE_M5_CPU_CANDIDATES
    float best_val = -std::numeric_limits<float>::infinity();
    size_t base = 0;
    for (; base + 64 <= logits.size(); base += 64) {
        const float* ptr = logits.data() + base;
        uint32_t bad = 0;
        float block_max = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < 64; ++j) {
            const float v = ptr[j];
            bad |= uint32_t((std::bit_cast<uint32_t>(v) & 0x7f800000u) == 0x7f800000u);
            block_max = v > block_max ? v : block_max;
        }
        require(!bad, "nonfinite greedy target logits");
        if (base == 0 || block_max > best_val) {
            for (size_t j = 0; j < 64; ++j) {
                if (base + j == 0 || ptr[j] > best_val) {
                    best_val = ptr[j];
                    best = uint32_t(base + j);
                }
            }
        }
    }
    for (size_t i = base; i < logits.size(); ++i) {
        require(std::isfinite(logits[i]), "nonfinite greedy target logits");
        if (i == 0 || logits[i] > best_val) {
            best_val = logits[i];
            best = uint32_t(i);
        }
    }
#else
    for (uint32_t i = 0; i < logits.size(); ++i) {
        require(std::isfinite(logits[i]), "nonfinite greedy target logits");
        if (logits[i] > logits[best]) best = i; // Strict comparison preserves lowest-ID ties.
    }
#endif
    return best;
}
bool same_view(GpuView a, GpuView b) {
    return a.owner == b.owner && a.slot == b.slot && a.offset == b.offset && a.bytes == b.bytes;
}
bool overlaps_view(GpuView a, GpuView b) noexcept {
    return a.owner != 0 && a.owner == b.owner && a.slot == b.slot &&
        a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
}
void shape_check(StackShape s, StackPolicy p, const NgramSpec& n, size_t layers) {
    validate_recurrent_shape({s.residual, s.recurrent, s.experts});
    validate_qsa_shape(s.attention); validate_qsa_policy(p.attention);
    validate_gdn_policy(p.recurrent); validate_ple_shape(s.memory); validate_ngram(n, p.ngram);
    require(layers && layers <= 128 && s.memory_layer < layers && s.vocabulary && s.vocabulary <= 1'048'576 &&
        s.vocabulary == n.token_limit && s.attention.channels == s.residual.channels &&
        s.memory.branches == s.residual.branches && s.memory.channels == s.residual.channels &&
        s.memory.embedding == uint64_t(n.order - 1) * n.heads * n.row_width && uint32_t(p.router) <= 1,
        "inconsistent full stack geometry/policy");
    require(p.recurrent.rms_epsilon == p.attention.rms_epsilon, "stack RMS policies differ");
}
}
struct TextStack::MaskedLane {
    GpuView streams[2], embedding, logits;
};

struct TextStack::Impl {
    MetalGraph& g;
    StackWeights weights;
    StackShape shape;
    StackPolicy policy;
    NgramSpec spec;
    NgramHistory history;
    StackExecution execution;
    const bool replay_prepared;
    const uint32_t known_capacity;
    bool residual_reuse;
    uint32_t prefix = 0;
    std::array<uint32_t, 2> kernel_policy{};
    uint32_t hc_q8_splits = 0;
    bool q8_three_rows = false;
    bool swiglu_fused = false;
    Q8GemvRg4Mode q8_gemv_rg4 = Q8GemvRg4Mode::off;
    Q8ThreeMsgMode q8_three_msg = Q8ThreeMsgMode::off;
    bool moe_three_union = false;
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
    QsaStageV8Policy qsa_stage_v8{};
#endif
#ifdef TOKSPUR_PRIVATE_QSA_CHANNEL_CHRONOLOGICAL
    QsaChannelPolicy qsa_channel{};
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
    bool qsa_sparse = false;
#endif
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
    bool gdn_ported = false;
    bool gdn_prefill_ported = false;
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
    HcExactMode hc_exact = HcExactMode::off;
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
    bool wide_q8_exact = false;
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
    bool wide_q8_many = false;
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    bool verify_nax = false;
    bool q8_matrices_registered = false;
    bool verify_hc_gdn_fused = false;
#endif
    uint32_t verify_early_commit =
#ifdef TOKSPUR_PRIVATE_VERIFY_EARLY_COMMIT
        uint32_t(TOKSPUR_PRIVATE_VERIFY_EARLY_COMMIT);
#else
        0u;
#endif
    const std::thread::id thread = std::this_thread::get_id();
    std::vector<LayerState> states;
    std::vector<GpuView> owned;
    std::vector<RecurrentRun> runs;
    std::vector<GraphCapture> captures;
    RecurrentScratch r{}, single_recurrent{};
    AttentionLayerScratch a{}, single_attention{};
    std::vector<uint32_t> joined_projection_savings;
    PleScratch p{};
    MixerScratch m{};
    GpuView current_memory{}, next_memory{}, token_streams{}, second_streams{}, memory_streams{}, embedding{}, logits{};
    RecurrentScratch known_recurrent{};
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
    AttentionTileScratch known_qsa_rows{};
    StackKnownQsaRowsMemory known_qsa_rows_memory{};
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
    MoeManyScratch known_grouped{};
    bool grouped_known_enabled = false;
    bool known_layer_submit = false;
    bool known_hc_rows = false;
#endif
    GpuView known_streams{}, known_second{}, known_memory_streams{}, known_embeddings{}, known_memory_work{}, known_index_work{};
    std::array<GpuView, 2> memory_orientations{};
    std::vector<float> host_streams, known_host_streams, zero;
    std::unique_ptr<CheckpointStore> checkpoints;
    std::unique_ptr<VerificationStore> verification;
    std::unique_ptr<FinalHcTap> final_hc_tap;
    GpuView final_hc_current_gpu{}, final_hc_candidate_gpu{};
    bool final_hc_gpu_mode = false, final_hc_gpu_valid = false, final_hc_candidate_host_valid = false;
    mutable bool final_hc_host_valid = false;
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
    std::unique_ptr<DFlashTap> dflash_tap;
#endif
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    std::unique_ptr<ChunkedPrefillStore> chunked;
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    std::unique_ptr<VerificationStore8> verification8;
    bool preparing_sampled_verification = false, sampled_verification_prepared = false, sampled_logit_views = false, sampled_logit_topk = false;
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
    bool verification8_branch_reuse = false;
#endif
    bool pending_verification = false;
    bool retain_known_final_streams = false;
    uint32_t last_known_final_streams_steps = 0, last_known_final_streams_prefix = 0;

    void check_thread() const {
        require(thread == std::this_thread::get_id(), "text stack used from another host thread");
        require(!pending_verification, "nested text stack operation during verification");
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        require(!chunked || !chunked->live || !chunked->live->poisoned, "failed live exchange requires worker reset");
#endif
        require(g.hc_q8_policy().splits == hc_q8_splits, "immutable stack HC Q8 policy changed");
        require(g.q8_three_rows_enabled() == q8_three_rows, "immutable stack three-row Q8 policy changed");
        require(g.swiglu_fused_enabled() == swiglu_fused, "immutable stack fused SwiGLU policy changed");
        require(g.q8_gemv_rg4_mode() == q8_gemv_rg4, "immutable stack multi-SG Q8 GEMV policy changed");
        require(g.q8_three_msg_mode() == q8_three_msg, "immutable stack multi-SG three-row Q8 policy changed");
        require(g.moe_three_union_enabled() == moe_three_union, "immutable stack unioned three-row MoE policy changed");
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
        require(g.qsa_stage_v8_policy() == qsa_stage_v8, "immutable stack staged QSA composition changed");
        require(!qsa_stage_v8.prepared || g.kernel_policy() == kernel_policy, "immutable staged QSA GEMV policy changed");
#endif
#ifdef TOKSPUR_PRIVATE_QSA_CHANNEL_CHRONOLOGICAL
        require(g.qsa_channel_policy() == qsa_channel, "immutable stack chronological QSA policy changed");
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
        require(g.qsa_sparse_enabled() == qsa_sparse, "immutable stack sparse QSA policy changed");
#endif
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
        require(g.gdn_ported_enabled() == gdn_ported, "immutable stack ported GDN policy changed");
        require(g.gdn_prefill_ported_enabled() == gdn_prefill_ported, "immutable stack prefill-only ported GDN policy changed");
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
        require(g.hc_exact_mode() == hc_exact, "immutable private exact-HC stack policy changed");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
        require(g.wide_q8_exact_enabled() == wide_q8_exact, "immutable private wide-Q8 stack policy changed");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
        require(g.wide_q8_many_enabled() == wide_q8_many, "immutable private wide-Q8-many stack policy changed");
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        require(g.verify_nax() == verify_nax, "immutable stack verify NAX policy changed");
        require(g.verify_hc_gdn_fused_enabled() == verify_hc_gdn_fused, "immutable stack verify fused HC/GDN policy changed");
#endif
    }
    template <class Range> void keep(const Range& views) { for (const auto v : views) owned.push_back(v); }
    GpuView zeros(uint64_t count, const char* label) { const auto v = g.zeros(checked_mul(count, 4), label); owned.push_back(v); return v; }
    void dispose() noexcept {
        // Captures lease every bound allocation, including immutable imported
        // weights. Drain those leases before attempting any owned-buffer release.
        for (auto i = captures.rbegin(); i != captures.rend(); ++i) { try { g.release_capture(*i); } catch (...) {} }
        captures.clear(); runs.clear();
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        chunked.reset();
#endif
        if (checkpoints) for (auto& slot : checkpoints->slots)
            if (slot.storage.owner) { try { g.release(slot.storage); } catch (...) {} }
        checkpoints.reset();
        if (verification) for (auto i = verification->owned.rbegin(); i != verification->owned.rend(); ++i)
            { try { g.release(*i); } catch (...) {} }
        verification.reset();
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
        if (verification8) for (auto i = verification8->owned.rbegin(); i != verification8->owned.rend(); ++i)
            { try { g.release(*i); } catch (...) {} }
        verification8.reset();
#endif
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (dflash_tap) for (auto i = dflash_tap->owned.rbegin(); i != dflash_tap->owned.rend(); ++i)
            { try { g.release(*i); } catch (...) {} }
        dflash_tap.reset();
#endif
        for (auto i = owned.rbegin(); i != owned.rend(); ++i) { try { g.release(*i); } catch (...) {} }
        owned.clear();
    }
    Impl(MetalGraph& graph, StackWeights w, StackShape s, StackPolicy pol, NgramSpec ns, StackExecution mode, uint32_t known, bool reuse)
        : g(graph), weights(std::move(w)), shape(s), policy(pol), spec(std::move(ns)), history(empty_ngram_history(spec)), execution(mode),
          replay_prepared(mode == StackExecution::recurrent_replay), known_capacity(known), residual_reuse(reuse) {
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
        grouped_known_enabled = known == 512;
#endif
        shape_check(s, pol, spec, weights.layers.size()); kernel_policy = g.kernel_policy();
        hc_q8_splits = g.hc_q8_policy().splits;
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
        qsa_stage_v8 = g.qsa_stage_v8_policy();
        if (qsa_stage_v8.prepared) {
            static_cast<void>(qsa_stage_v8_bytes(1, s.attention));
            require(mode == StackExecution::direct && !hc_q8_splits && kernel_policy == std::array<uint32_t, 2>{16, 3} &&
                (!g.memory().profile_counter_payload_bytes || std::getenv("TOKSPUR_ALLOW_KNOWN_PROFILE")) && !g.memory().live_captures &&
                qsa_stage_v8.scratch_logical_bytes == maximum_qsa_stage_v8_scores &&
                qsa_stage_v8.scratch_charged_bytes >= maximum_qsa_stage_v8_scores,
                "staged QSA composition requires bounded-shape fixed direct unprofiled HC0 startup");
        }
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
        hc_exact = g.hc_exact_mode();
        require(hc_exact == HcExactMode::off || mode == StackExecution::direct,
            "private exact-HC requires direct stack execution");
#endif
#ifdef TOKSPUR_PRIVATE_QSA_CHANNEL_CHRONOLOGICAL
        qsa_channel = g.qsa_channel_policy();
        require(!qsa_channel.prepared || (qsa_stage_v8.prepared && qsa_stage_v8.enabled &&
            hc_exact == HcExactMode::combined && mode == StackExecution::direct &&
            qsa_channel.factor_logical_bytes == maximum_qsa_channel_factors &&
            qsa_channel.factor_charged_bytes >= maximum_qsa_channel_factors),
            "chronological QSA stack requires its matched prepared Stage/HCcombined policy");
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
        qsa_sparse = g.qsa_sparse_enabled();
        require(!qsa_sparse || (qsa_channel.prepared && qsa_channel.enabled),
            "sparse QSA stack requires prepared chronological QSA policy");
#endif
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
        gdn_ported = g.gdn_ported_enabled();
        gdn_prefill_ported = g.gdn_prefill_ported_enabled();
        require((!gdn_ported && !gdn_prefill_ported) || (mode == StackExecution::direct && s.recurrent.key_width == 128),
            "ported GDN stack requires direct execution and key_width 128");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
        wide_q8_exact = g.wide_q8_exact_enabled();
        require(!wide_q8_exact || mode == StackExecution::direct, "private wide-Q8 requires direct stack execution");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
        wide_q8_many = g.wide_q8_many_enabled();
        require(!wide_q8_many || (mode == StackExecution::direct && known == 8),
            "private wide-Q8-many requires direct capacity-eight stack execution");
#endif
        q8_three_rows = g.q8_three_rows_enabled();
        swiglu_fused = g.swiglu_fused_enabled();
        q8_gemv_rg4 = g.q8_gemv_rg4_mode();
        q8_three_msg = g.q8_three_msg_mode();
        moe_three_union = g.moe_three_union_enabled();
        require(!q8_three_rows || mode == StackExecution::direct, "three-row Q8 requires direct stack execution");
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        verify_nax = g.verify_nax();
        verify_hc_gdn_fused = g.verify_hc_gdn_fused_enabled();
        require(!verify_nax || mode == StackExecution::direct, "verify NAX requires direct stack execution");
        require(!verify_hc_gdn_fused || verify_nax, "verify fused HC/GDN requires verify NAX");
#endif
        require(q8_gemv_rg4 == Q8GemvRg4Mode::off || mode == StackExecution::direct, "multi-SG Q8 GEMV requires direct stack execution");
        require(q8_three_msg == Q8ThreeMsgMode::off || (q8_three_rows && mode == StackExecution::direct), "multi-SG three-row Q8 requires direct three-row execution");
        require(!moe_three_union || (q8_three_rows && mode == StackExecution::direct), "unioned three-row MoE requires direct three-row execution");
        require(uint32_t(mode) <= uint32_t(StackExecution::recurrent_replay), "unsupported stack execution mode");
        require(!hc_q8_splits || (mode == StackExecution::direct && !reuse),
            "HC Q8 split policy requires direct execution without known residual reuse");
        [[maybe_unused]] const bool allow_known_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            g.prefill_nax_4k();
#else
            false;
#endif
        require(known == 0 || known == 8
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            || known == 512 || known == 1024 || known == 2048 || (allow_known_4k && known == 4096)
#endif
            , "unsupported explicit known-token capacity");
        require(!reuse || known == 8
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
            || known == 512 || known == 1024 || known == 2048 || (allow_known_4k && known == 4096)
#endif
            , "residual reuse requires a supported fixed known-token capacity");
        if (known) check_known_policy();
        owned.reserve(128 * 8 + 128); states.reserve(weights.layers.size());
        runs.reserve(weights.layers.size()); captures.reserve(weights.layers.size() * 2);
        const uint64_t memory_count = uint64_t(s.memory.branches) * s.memory.channels * (s.memory.kernel - 1) * s.memory.dilation;
        const uint64_t maximum = std::max({gdn_state_count(s.recurrent), gdn_qkv_count(s.recurrent) * (s.recurrent.kernel - 1), memory_count, uint64_t(s.attention.index_width)});
        require(maximum <= 16'777'216, "unsupported stack reset scratch");
        zero.resize(maximum, 0); host_streams.resize(uint64_t(s.residual.branches) * s.residual.channels);
        try {
            r = allocate_recurrent_scratch(g, {s.residual, s.recurrent, s.experts}); keep(r.views());
            a = allocate_attention_layer_scratch(g, {s.residual, s.attention, s.experts}); keep(a.views());
            single_recurrent = r;
            single_attention = a;
            if (mode == StackExecution::direct && std::visit([](const auto& layer) {
                    return layer.attention_read.down_inject.view.owner != 0;
                }, weights.layers.front())) {
                const auto pair = [&](GpuView& first, GpuView& second, const char* label) {
                    const auto first_bytes = first.bytes, second_bytes = second.bytes;
                    const auto full = zeros((first_bytes + second_bytes) / sizeof(float), label);
                    first = g.slice(full, 0, first_bytes);
                    second = g.slice(full, first_bytes, second_bytes);
                    return full;
                };
                auto& hc = single_recurrent.residual;
                hc.down_inject = pair(hc.bottleneck, hc.inject_logits, "combined HC projection");
                single_attention.residual.down_inject = hc.down_inject;
                single_attention.residual.bottleneck = hc.bottleneck;
                single_attention.residual.inject_logits = hc.inject_logits;
                auto& gdn = single_recurrent.gdn;
                gdn.qkv_gate = pair(gdn.projected, gdn.gate, "combined GDN QKV and gate");
                gdn.beta_alpha = pair(gdn.beta, gdn.alpha, "combined GDN beta and alpha");
                for (const auto& layer : weights.layers) {
                    const auto saved = [&](const GpuMatrix& joined, uint32_t cols, uint32_t first, uint32_t second) {
                        require(joined.view.owner, "missing combined projection in decoder layer");
                        return g.gemv_dispatches(joined.encoding, cols, first) + g.gemv_dispatches(joined.encoding, cols, second)
                             - g.gemv_dispatches(joined.encoding, cols, first + second);
                    };
                    const auto hc_saved = [&](const ResidualWeights& read) {
                        return saved(read.down_inject, s.residual.branches * s.residual.channels, s.residual.rank, s.residual.branches);
                    };
                    auto n = std::visit([&](const auto& block) { return hc_saved(block.attention_read) + hc_saved(block.ffn_read); }, layer);
                    if (const auto* block = std::get_if<RecurrentWeights>(&layer)) {
                        n += saved(block->attention.qkv_gate, s.recurrent.channels, uint32_t(gdn_qkv_count(s.recurrent)), s.recurrent.value_heads * s.recurrent.value_width);
                        n += saved(block->attention.beta_alpha, s.recurrent.channels, s.recurrent.value_heads, s.recurrent.value_heads);
                    }
                    joined_projection_savings.push_back(n);
                }
            }
            p = allocate_ple_scratch(g, s.memory); keep(p.views());
            m = allocate_mixer_scratch(g, s.residual); keep(m.views());
            current_memory = zeros(memory_count, "accepted PLE history"); next_memory = zeros(memory_count, "candidate PLE history");
            memory_orientations = {current_memory, next_memory};
            token_streams = zeros(host_streams.size(), "token branch streams"); second_streams = zeros(host_streams.size(), "alternating branch streams");
            memory_streams = zeros(host_streams.size(), "PLE branch streams"); embedding = zeros(s.memory.embedding, "lookup rows"); logits = zeros(s.vocabulary, "target logits");
            for (const auto& layer : weights.layers) {
                if (std::holds_alternative<RecurrentWeights>(layer)) {
                    const auto current = allocate_gdn_state(g, s.recurrent); keep(current.views());
                    const auto next = allocate_gdn_state(g, s.recurrent); keep(next.views());
                    states.emplace_back(RecurrentPair{current, next});
                } else {
                    const auto cache = allocate_qsa_cache(g, s.attention); keep(cache.views());
                    if (s.attention.compact_kv) keep(cache.staging);
                    const auto current = zeros(s.attention.index_width, "accepted index sum"), next = zeros(s.attention.index_width, "candidate index sum");
                    states.emplace_back(AttentionPair{cache, current, next});
                }
            }
            if (known_capacity) prepare_known(memory_count);
            std::vector<GpuView> protected_weights; protected_weights.reserve(weights.layers.size() * 32 + 16);
            const auto residual = [&](const ResidualWeights& w) { for (auto v : {w.gains, w.down.view, w.up.view, w.inject.view}) protected_weights.push_back(v); };
            const auto experts = [&](const MoeWeights& w) { for (auto v : {w.router.view, w.gate.view, w.up.view, w.down.view, w.shared_gate.view, w.shared_up.view, w.shared_down.view, w.shared_router.view}) protected_weights.push_back(v); };
            for (const auto& layer : weights.layers) {
                if (const auto* rw = std::get_if<RecurrentWeights>(&layer)) {
                    residual(rw->attention_read); residual(rw->ffn_read); experts(rw->ffn); const auto& w = rw->attention;
                    for (auto v : {w.qkv.view, w.gate.view, w.alpha.view, w.beta.view, w.output.view, w.convolution, w.negative_rates, w.dt_bias, w.gains}) protected_weights.push_back(v);
                } else {
                    const auto& aw = std::get<AttentionLayerWeights>(layer); residual(aw.attention_read); residual(aw.ffn_read); experts(aw.ffn); const auto& w = aw.attention;
                    for (auto v : {w.query_gate.view, w.key.view, w.value.view, w.output.view, w.index_query.view, w.index_key.view,
                        w.query_gains, w.key_gains, w.index_query_gains, w.index_key_gains, w.frequencies}) protected_weights.push_back(v);
                }
            }
            for (auto v : {weights.memory.key.view, weights.memory.value.view, weights.memory.key_gains, weights.memory.query_gains,
                weights.memory.conv_gains, weights.memory.convolution, weights.mixer.gains, weights.mixer.down.view, weights.mixer.up.view, weights.output.view}) protected_weights.push_back(v);
            // Protect every layer's accepted state from every supplied weight,
            // including a forged view of a later layer's future allocation.
            g.validate_disjoint(protected_weights, owned);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            register_nax_q8_matrices();
#endif
            if (replay_prepared) prepare_replay();
        } catch (...) { dispose(); throw; }
    }
    ~Impl() { dispose(); }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    void register_nax_q8_matrices() {
        if (q8_matrices_registered || !(g.prefill_dense_nax() || g.prefill_grouped_nax() || verify_nax)) return;
        const auto reg_q8 = [&](const GpuMatrix& mat, uint32_t cols) {
            if (mat.encoding != 8u || cols < 32u || (cols % 32u) != 0u) return;
            const uint64_t rb = uint64_t(cols / 32u) * 34ull;
            if (!rb || mat.view.bytes < rb || (mat.view.bytes % rb) != 0u) return;
            const uint64_t r64 = mat.view.bytes / rb;
            if (r64 == 0u || r64 > 1'000'000ull) return;
            g.register_q8_matrix(mat.view, cols, uint32_t(r64));
        };
        const uint32_t hc_width = shape.residual.branches * shape.residual.channels;
        const auto reg_res = [&](const ResidualWeights& rw_res) {
            reg_q8(rw_res.down, hc_width);
            reg_q8(rw_res.up, shape.residual.rank);
            reg_q8(rw_res.down_inject, hc_width);
        };
        const auto reg_moe = [&](const MoeWeights& mw) {
            reg_q8(mw.shared_gate, shape.residual.channels);
            reg_q8(mw.shared_up, shape.residual.channels);
            reg_q8(mw.shared_down, shape.experts.hidden);
        };
        for (const auto& layer : weights.layers) {
            if (const auto* rw = std::get_if<RecurrentWeights>(&layer)) {
                reg_res(rw->attention_read); reg_res(rw->ffn_read); reg_moe(rw->ffn);
                reg_q8(rw->attention.qkv, shape.residual.channels);
                reg_q8(rw->attention.gate, shape.residual.channels);
                reg_q8(rw->attention.output, shape.recurrent.value_heads * shape.recurrent.value_width);
            } else {
                const auto& aw = std::get<AttentionLayerWeights>(layer);
                reg_res(aw.attention_read); reg_res(aw.ffn_read); reg_moe(aw.ffn);
                reg_q8(aw.attention.query_gate, shape.residual.channels);
                reg_q8(aw.attention.key, shape.residual.channels);
                reg_q8(aw.attention.value, shape.residual.channels);
                reg_q8(aw.attention.output, shape.attention.query_heads * shape.attention.head_width);
                reg_q8(aw.attention.index_query, shape.residual.channels);
                reg_q8(aw.attention.index_key, shape.residual.channels);
            }
        }
        reg_q8(weights.memory.key, shape.memory.embedding);
        reg_q8(weights.memory.value, shape.memory.embedding);
        reg_q8(weights.mixer.down, hc_width);
        reg_q8(weights.mixer.up, shape.residual.rank);
        reg_q8(weights.output, shape.residual.channels);
        q8_matrices_registered = true;
    }
#endif

    void check_known_policy() const {
        const auto memory = g.memory();
        require(execution == StackExecution::direct && !replay_prepared &&
            (!memory.profile_counter_payload_bytes || std::getenv("TOKSPUR_ALLOW_KNOWN_PROFILE")
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
                || g.carrier_diagnostic_active()
#endif
#ifdef TOKSPUR_PRIVATE_MTP_DISPATCH_PROFILE
                || g.mtp_profile_reserved()
#endif
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
                || g.task4_profile_reserved()
#endif
            ) && !memory.live_captures &&
            g.kernel_policy() == kernel_policy &&
            (kernel_policy[0] == 0 || kernel_policy[0] == 16) && (kernel_policy[1] & 1),
            "known-token prefill requires immutable split0/16 block-Q8 direct execution without profiling or captures");
        // Also require exclusive idle graph ownership before staging any rows.
        static_cast<void>(g.last_profile());
    }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
    void check_large_known_selector() const {
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        require(!chunked, "prepared chunked prefill refuses legacy selectors");
#endif
        check_thread(); check_known_policy();
        require(known_capacity == 512 && !prefix && !checkpoints && !verification,
            "large-prefill selector requires prepared capacity512, empty prefix and no checkpoint/verifier");
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
        require(!verification8, "large-prefill selector refuses prepared verification8");
#endif
    }
#endif
    void check_checkpoint_policy() const {
        require(checkpoints && execution == StackExecution::direct && !replay_prepared &&
            g.kernel_policy() == checkpoints->kernel_policy && residual_reuse == checkpoints->residual_reuse,
            "checkpoint store requires its unchanged direct kernel/reuse policy");
        static_cast<void>(g.last_profile()); // Exclusive idle graph, no device work.
    }
    void check_verification_policy() const {
        require(verification && residual_reuse == verification->residual_reuse &&
            g.kernel_policy() == verification->kernel_policy, "verification requires its immutable kernel/reuse policy");
        check_known_policy();
    }
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    void check_verification8_policy() const {
        const bool history = !checkpoints
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
            || verification8_branch_reuse
#endif
            ;
        [[maybe_unused]] const bool allow_known_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            g.prefill_nax_4k();
#else
            false;
#endif
        require(verification8 && !verification && history && (known_capacity == 8
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
            || ((known_capacity == 512 || known_capacity == 1024 || known_capacity == 2048 || (allow_known_4k && known_capacity == 4096)) && chunked)
#endif
            ) &&
            residual_reuse == verification8->residual_reuse && g.kernel_policy() == verification8->kernel_policy,
            "verification8 requires its exclusive immutable kernel/reuse policy");
        check_known_policy();
        if (checkpoints) check_checkpoint_policy();
    }
#endif
    void invalidate_checkpoints() noexcept {
        if (checkpoints) for (auto& slot : checkpoints->slots) slot.valid = false;
    }
    uint64_t checkpoint_payload_bytes() const {
        uint64_t bytes = current_memory.bytes;
        for (const auto& state : states) {
            if (const auto* r = std::get_if<RecurrentPair>(&state)) {
                bytes = checked_add(bytes, r->current.matrix.bytes);
                bytes = checked_add(bytes, r->current.convolution.bytes);
            } else bytes = checked_add(bytes, std::get<AttentionPair>(state).current.bytes);
        }
        return bytes;
    }
    size_t checkpoint_copies(GpuView storage, bool restore, std::array<GraphCopy, 257>& copies) const {
        uint64_t offset = 0; size_t count = 0;
        const auto append = [&](GpuView current, GpuView next) {
            const auto packed = g.slice(storage, offset, current.bytes);
            copies[count++] = restore ? GraphCopy{packed, next} : GraphCopy{current, packed};
            offset = checked_add(offset, current.bytes);
        };
        append(current_memory, next_memory);
        for (const auto& state : states) {
            if (const auto* r = std::get_if<RecurrentPair>(&state)) {
                append(r->current.matrix, r->next.matrix); append(r->current.convolution, r->next.convolution);
            } else { const auto& a = std::get<AttentionPair>(state); append(a.current, a.next); }
        }
        require(offset == storage.bytes, "checkpoint packed-state geometry mismatch");
        return count;
    }
    void prepare_known_tile_scratch() {
        if (known_recurrent.residual.input.owner) return;
        owned.reserve(owned.size() + known_recurrent.views().size());
        known_recurrent = allocate_recurrent_tile_scratch(g, {shape.residual, shape.recurrent, shape.experts}, known_capacity);
        keep(known_recurrent.views());
    }
    void prepare_known(uint64_t memory_count) {
        const auto width = uint64_t(shape.residual.branches) * shape.residual.channels;
        const auto streams = checked_mul(known_capacity, width);
        const auto embeddings = checked_mul(known_capacity, shape.memory.embedding);
        const uint64_t max_known_floats =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            g.prefill_nax_4k() ? 67'108'864ull : 33'554'432ull;
#else
            33'554'432ull;
#endif
        require(streams <= max_known_floats && embeddings <= max_known_floats,
            "known-token row storage exceeds bounded scratch");
        known_host_streams.resize(streams, 0);
        known_streams = zeros(streams, "known-token branch streams");
        known_second = zeros(streams, "known-token alternating streams");
        known_memory_streams = zeros(streams, "known-token PLE output rows");
        known_embeddings = zeros(embeddings, "known-token lookup rows");
        known_memory_work = zeros(memory_count, "known-token temporary PLE history");
        known_index_work = zeros(shape.attention.index_width, "known-token temporary index sum");
        bool recurrent = false;
        for (const auto& layer : weights.layers) if (const auto* w = std::get_if<RecurrentWeights>(&layer)) {
            const auto& a = w->attention;
            require(a.qkv.encoding == 8 && a.gate.encoding == 8 && a.output.encoding == 8 &&
                (a.alpha.encoding == 0 || a.alpha.encoding == 30) && a.beta.encoding == a.alpha.encoding,
                "known-token recurrent prefill requires Q8 projections and F32 or BF16 gates");
            recurrent = true;
        }
        if (known_capacity < 512 && recurrent) prepare_known_tile_scratch();
        if (recurrent
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            || known_capacity >= 512
#endif
            ) {
            g.prepare_q8_matvec_many_all();
            g.prepare_gdn_tiles(32);
        }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
        if (known_capacity == 512
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
            && !residual_reuse
#endif
            ) {
            require(!residual_reuse, "grouped prefill cannot change the residual reuse policy");
            for (const auto& layer : weights.layers) std::visit([&](const auto& w) { prepare_moe_many(g, w.ffn); }, layer);
            known_grouped = allocate_moe_many_scratch(g, shape.experts, known_capacity);
            keep(known_grouped.views());
        }
#endif
    }
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    void bind_prefill_point(ChunkedPrefillStore::PrefillPoint& point, GpuView block) const {
        const auto payload = checkpoint_payload_bytes();
        const auto bytes = block.bytes;
        point.layers.resize(states.size());
        const auto storage = g.slice(block, 0, payload);
        std::array<GraphCopy, 257> spans{};
        const auto count = checkpoint_copies(storage, false, spans);
        size_t slot = 0;
        point.memory = spans[slot++].destination;
        for (size_t i = 0; i < states.size(); ++i) {
            point.layers[i][0] = spans[slot++].destination;
            if (std::holds_alternative<RecurrentPair>(states[i]))
                point.layers[i][1] = spans[slot++].destination;
        }
        require(slot == count, "prefill point packed-state layout mismatch");
        if (bytes > payload) point.hc = g.slice(block, payload, bytes - payload);
        point.state = storage;
    }
    ChunkedPrefillStore::PrefillPoint& point_for_capture() {
        check_thread(); check_known_policy();
        require(chunked && prefix, "capture requires an idle populated stack");
        auto& point = chunked->point;
        require(point.empty() && point.state.owner && bool(point.hc.owner) == bool(final_hc_tap),
                "missing or busy prefill point");
        return point;
    }
    // Both short shared-prefix tails and full independent contexts need
    // their own accepted and candidate state, including the unfinished pool.
    uint64_t layout_agent(uint32_t tail, GpuView bank, AgentState& lane) const {
        const auto& q = shape.attention;
        const uint64_t kv = uint64_t(tail) * q.kv_row_bytes();
        const uint64_t idx = ((uint64_t(tail) + q.compression - 1) / q.compression) * q.index_width * 2;
        uint64_t offset = 0;
        const auto take = [&](uint64_t bytes) {
            const auto start = offset;
            offset = checked_add(start, checked_add(bytes, 255) & ~uint64_t(255));
            return bank.owner ? g.slice(bank, start, bytes) : GpuView{};
        };
        lane.layers.clear();
        lane.memory = take(current_memory.bytes);
        lane.next_memory = take(current_memory.bytes);
        for (const auto& layer : states) {
            if (const auto* r = std::get_if<RecurrentPair>(&layer)) {
                const auto state = [&] {
                    return GdnState{take(r->current.matrix.bytes), take(r->current.convolution.bytes)};
                };
                lane.layers.emplace_back(RecurrentPair{state(), state()});
            } else {
                const auto bytes = std::get<AttentionPair>(layer).current.bytes;
                lane.layers.emplace_back(AttentionPair{{take(kv), take(kv), take(idx)}, take(bytes), take(bytes)});
            }
        }
        return offset;
    }
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    uint64_t live_page_bytes(const LivePageLayout& layout) const {
        uint64_t bytes = checkpoint_payload_bytes();
        for (const auto& state : states)
            if (std::holds_alternative<AttentionPair>(state)) bytes = checked_add(bytes, layout.layer_bytes);
        return bytes;
    }
    // Prompt checkpoints use the existing physical rows. A document page
    // appends its own immutable KV and complete pools after the packed state.
    void copy_live_state(GpuView storage, bool restore, uint32_t page_rows = 0, GpuView saved_prefix = {}) {
        std::array<GraphCopy, 257> copies{};
        const auto layout = page_rows ? live_page_layout(shape.attention, page_rows) : LivePageLayout{};
        const auto total = page_rows ? live_page_bytes(layout) : storage.bytes;
        require(total <= storage.bytes, "live page exceeds reserved storage");
        uint64_t offset = page_rows ? checkpoint_payload_bytes() : storage.bytes;
        const auto payload = page_rows ? g.slice(storage, 0, offset) : storage;
        // On a full repeat, the current GDN and open QSA pool already contain
        // the private suffix. Take those bytes from the earlier sealed point.
        size_t count = 0;
        if (saved_prefix.owner) {
            require(page_rows && !restore && saved_prefix.bytes == payload.bytes,
                    "invalid live edit page source");
            // A packed Flash-Next image exceeds copy_words' 2^24-word
            // limit, even though every individual layer fits.
            for (uint64_t at = 0; at < payload.bytes;) {
                const auto bytes = std::min<uint64_t>(64ull << 20, payload.bytes - at);
                require(count < copies.size(), "too many live edit page segments");
                copies[count++] = {g.slice(saved_prefix, at, bytes), g.slice(payload, at, bytes)};
                at += bytes;
            }
        } else {
            count = checkpoint_copies(payload, restore, copies);
        }
        g.begin();
        // A failed restore can partially overwrite the selected slot's KV.
        if (page_rows && restore) chunked->live->poisoned = true;
        try {
            for (const auto& copy : std::span(copies).first(count))
                g.copy_words(copy.source, copy.destination);
            if (page_rows) {
                const auto transfer = [&](GpuView bank, uint64_t bytes) {
                    if (!bytes) return;
                    const auto packed = g.slice(storage, offset, bytes);
                    const auto rows = g.slice(bank, 0, bytes);
                    if (restore) g.copy_words(packed, rows);
                    else g.copy_words(rows, packed);
                    offset = checked_add(offset, bytes);
                };
                for (const auto& state : states) {
                    if (const auto* a = std::get_if<AttentionPair>(&state)) {
                        transfer(a->cache.keys, layout.kv_bytes);
                        transfer(a->cache.values, layout.kv_bytes);
                        transfer(a->cache.index_keys, layout.index_bytes);
                    }
                }
                require(offset == total, "live page copy geometry mismatch");
            }
            static_cast<void>(g.submit());
            if (page_rows && restore) chunked->live->poisoned = false;
        } catch (...) {
            try { g.abort(); } catch (const FormatError&) {}
            throw;
        }
    }
    // Keep the single-sequence kernels and their original reduction order.
    // The parent's contiguous KV bank always owns [0,cut). While a child is
    // active, private tails trade places and it borrows that bank.
    // A suspended child also owns tentative rows in each finished layer.
    // The inverse exchange restores both bank bindings before another slot
    // runs. Scratch is the already charged prefill rollback allocation.
    uint64_t exchange_live_tail(uint32_t owner, uint32_t cut, uint32_t child_end, bool discard = false) {
        auto& live = *chunked->live;
        auto& parent = live.slots[owner];
        const auto& q = shape.attention;
        require(owner != live.active && cut && (parent.point.position == cut || (!parent.latest.edit && parent.latest.cut == cut)) &&
                parent.prefix >= cut && child_end >= cut && parent.state.layers.size() == states.size(),
                "invalid live prompt geometry");
        const auto committed = QsaBranches::tail(cut, child_end, q.compression);
        const auto staged = QsaBranches::tail(cut, child_end + (live.staging() && !discard ? live.suffix.steps : 0), q.compression);
        const auto b = QsaBranches::tail(cut, parent.prefix, q.compression);
        uint64_t bytes = 0;
        const auto exchange = [&](GpuView x, GpuView y, GpuView scratch, uint64_t offset,
                                  uint64_t left, uint64_t right) {
            const auto common = std::min(left, right);
            for (uint64_t at = 0; at < common;) {
                const auto n = std::min(scratch.bytes, common - at);
                require(n != 0, "missing live KV exchange scratch");
                const auto one = g.slice(x, offset + at, n);
                const auto two = g.slice(y, offset + at, n);
                const auto tmp = g.slice(scratch, 0, n);
                g.copy_words(one, tmp);
                g.copy_words(two, one);
                g.copy_words(tmp, two);
                bytes = checked_add(bytes, checked_mul(n, 3));
                at += n;
            }
            if (left == right) return;
            const auto n = std::max(left, right) - common;
            g.copy_words(g.slice(left > right ? x : y, offset + common, n),
                         g.slice(left > right ? y : x, offset + common, n));
            bytes = checked_add(bytes, n);
        };
        // At the current decode frontier neither side need have a tail.
        // Early suffix groups may also have finished only recurrent layers.
        // Exchange the views below but never submit an empty copy command.
        const bool move_rows = b.rows || committed.rows ||
            (staged.rows && std::ranges::any_of(std::span(states).first(live.suffix.layers),
                [](const LayerState& layer) { return std::holds_alternative<AttentionPair>(layer); }));
        // A failed submission may have already overwritten private rows.
        // Do not let the worker observe either lane again in that case.
        live.poisoned = true;
        if (move_rows) {
            g.begin();
            try {
                for (size_t i = 0; i < states.size(); ++i) {
                    auto* self = std::get_if<AttentionPair>(&states[i]);
                    if (!self) continue;
                    const auto x = self->cache.views();
                    const auto y = std::get<AttentionPair>(parent.state.layers[i]).cache.views();
                    for (size_t k = 0; k < x.size(); ++k) {
                        const auto stride = k == 2 ? uint64_t(q.index_width) * 2 : q.kv_row_bytes();
                        const auto& a = i < live.suffix.layers ? staged : committed;
                        auto scratch = chunked->cache_backup[i][k];
                        const auto reserved = live.reserved(k, stride, q.compression);
                        require(reserved < scratch.bytes, "live exchange backup exhausted");
                        if (reserved) scratch = g.slice(scratch, 0, scratch.bytes - reserved);
                        exchange(x[k], y[k], scratch,
                                 stride * (k == 2 ? a.first_pool : a.first),
                                 stride * (k == 2 ? a.pools : a.rows),
                                 stride * (k == 2 ? b.pools : b.rows));
                    }
                }
                static_cast<void>(g.submit());
            } catch (...) {
                try { g.abort(); } catch (const FormatError&) {}
                throw;
            }
        }
        for (size_t i = 0; i < states.size(); ++i)
            if (auto* self = std::get_if<AttentionPair>(&states[i]))
                std::swap(self->cache, std::get<AttentionPair>(parent.state.layers[i]).cache);
        live.poisoned = false;
        return bytes;
    }

    uint64_t bind_live_tail(bool discard = false) {
        auto& live = *chunked->live;
        auto& child = live.slots[live.active].state;
        if (!child.borrowed_epoch) return 0;
        auto& family = live.slots[child.parent].state.family;
        require(family.owns(live.active, child.borrowed_epoch), "stale live target branch");
        const auto cut = family.root.rows;
        const auto bytes = exchange_live_tail(child.parent, cut, discard ? cut : prefix, discard);
        if (discard) {
            family.release(live.active, child.borrowed_epoch);
            if (live.staging()) live.suffix = {};
            child.borrowed_epoch = 0;
            child.parent = 0;
        }
        return bytes;
    }
    struct LivePlan {
        uint64_t point_offset, point_bytes, bank_bytes, snapshot_bytes, latest_bytes, host_bytes, total;
    };
    LivePlan plan_live_lanes(uint32_t count, uint32_t extra_cuts) const {
        require(extra_cuts <= count, "extra checkpoints exceed live lanes");
        check_thread();
        check_verification8_policy();
        require(count >= 2 && count <= 4 && sampled_verification_prepared && !checkpoints &&
                chunked && chunked->point.state.owner && chunked->agents.empty() &&
                !shape.attention.compact_kv, "live lanes require 2-4 independent full KV slots and prepared prompt points");
        AgentState layout;
        layout.layers.reserve(states.size());
        const auto offset = layout_agent(shape.attention.capacity, {}, layout);
        const auto point_bytes = checked_add(chunked->point.state.bytes, chunked->point.hc.bytes);
        const auto page = uint64_t(getpagesize());
        const auto bytes = checked_mul(checked_add(checked_add(offset, point_bytes), page - 1) / page, page);
        const auto layer_bytes = checked_mul(states.size(), sizeof(LayerState) + sizeof(std::array<GpuView, 2>));
        const auto host = checked_add(sizeof(ChunkedPrefillStore::LiveLanes), checked_mul(count - 1, layer_bytes));
        const auto payload = live_page_bytes(live_page_layout(shape.attention, live_page_capacity(shape.attention.capacity)));
        const auto snapshot = checked_mul(checked_add(payload, page - 1) / page, page);
        const auto packed = checked_mul(count + extra_cuts, checkpoint_payload_bytes());
        const auto latest = checked_mul(checked_add(packed, page - 1) / page, page);
        return {offset, point_bytes, bytes, snapshot, latest, host,
                checked_add(checked_add(host, snapshot), checked_add(latest, checked_mul(count - 1, bytes)))};
    }
#endif
    // One independent bank per admitted branch, reused on subsequent
    // calls. No allocation here scales with the length of the shared prefix.
    void prepare_agents(size_t count, bool speculate) {
        auto& work = *chunked;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        require(!work.live, "shared agent tails cannot reuse independent live lanes");
#endif
        const uint64_t picks = speculate ? 32 : 8;
        if (work.agent_mixed.bytes < picks * shape.residual.channels * 4)
            work.agent_mixed = work.zeros(picks * shape.residual.channels * 4, "agent mixer");
        if (work.agent_logits.bytes < picks * shape.vocabulary * 4)
            work.agent_logits = work.zeros(picks * shape.vocabulary * 4, "agent logits");
        constexpr uint32_t tail = 256; // 128 suffix rows + at most 128 reply rows
        while (work.agents.size() < count) {
            AgentState lane;
            lane.layers.reserve(states.size());
            const auto bytes = layout_agent(tail, {}, lane);
            layout_agent(tail, work.zeros(bytes, "agent recurrent state and private KV tail"), lane);
            work.agents.push_back(std::move(lane));
        }
    }
    std::pair<GpuView, GpuView> project_ple_rows(GpuView input, uint32_t offset, uint32_t chunk) {
        const auto& w = weights.memory;
        const uint32_t c = shape.memory.channels, emb = shape.memory.embedding;
        const uint64_t width = uint64_t(c) * shape.memory.branches;
        const float eps = policy.attention.rms_epsilon;
        const uint64_t w_bytes = uint64_t(chunk) * width * 4, c_bytes = uint64_t(chunk) * c * 4;
        const auto buf0 = g.slice(chunked->prefill_core_arena, 0, w_bytes);
        const auto buf1 = g.slice(chunked->prefill_core_arena, w_bytes, w_bytes);
        const auto buf2 = g.slice(chunked->prefill_core_arena, 2 * w_bytes, w_bytes);
        const auto val_buf = g.slice(chunked->prefill_core_arena, 3 * w_bytes, c_bytes);
        const auto emb_slice = g.slice(known_embeddings, uint64_t(offset) * emb * 4, uint64_t(chunk) * emb * 4);
        const auto in_slice = g.slice(input, uint64_t(offset) * width * 4, w_bytes);
        const GpuRowsF32 emb_rows{emb_slice, chunk, emb, uint64_t(emb) * 4};
        const GpuRowsF32 in_rows{in_slice, chunk, uint32_t(width), width * 4};
        const GpuRowsF32 buf0_rows{buf0, chunk, uint32_t(width), width * 4};
        const GpuRowsF32 buf1_rows{buf1, chunk, uint32_t(width), width * 4};
        const GpuRowsF32 buf2_rows{buf2, chunk, uint32_t(width), width * 4};
        const GpuRowsF32 val_rows{val_buf, chunk, c, uint64_t(c) * 4};
        g.dense_mm_q8(g.prefill_weight_layout(w.key.view), w.key.view, emb_rows, buf0_rows);
        g.dense_mm_q8(g.prefill_weight_layout(w.value.view), w.value.view, emb_rows, val_rows, g.can_reuse_nax_dense_bf16(emb_rows));
        g.rms_rows(buf0_rows, w.key_gains, buf1_rows, c, eps, w.key_gains.bytes == uint64_t(c) * 4);
        g.rms_rows(in_rows, w.query_gains, buf0_rows, c, eps, w.query_gains.bytes == uint64_t(c) * 4);
        g.ple_gate_rows(buf0, buf1, val_buf, buf2, shape.memory.branches, c, chunk, shape.memory.gate_transform);
        g.rms_rows(buf2_rows, w.conv_gains, buf0_rows, c, eps, w.conv_gains.bytes == uint64_t(c) * 4);
        return {buf0, buf2};
    }
    struct AgentRun { uint32_t lane, rows, previous, offset; };
    void encode_agent_layer(size_t i, std::span<const AgentRun> runs, uint32_t steps, uint32_t pitch) {
        auto& work = *chunked;
        auto input = i % 2 ? known_second : known_streams;
        const auto output = i % 2 ? known_streams : known_second;
        const auto width = shape.residual.branches * shape.residual.channels;
        if (i == shape.memory_layer) {
            const bool grouped = chunked_batched_ple(steps) && steps <= chunked_ple_slice_cap();
            const auto [normalised, gated] = grouped ? project_ple_rows(input, 0, steps)
                : std::pair{GpuView{}, GpuView{}};
            for (const auto& run : runs) {
                auto& lane = work.agents[run.lane];
                auto history = run.previous ? lane.memory : current_memory;
                if (grouped) {
                    const uint64_t stride = uint64_t(width) * 4;
                    const auto take = [&](GpuView view) {
                        return g.slice(view, stride * run.offset, stride * run.rows);
                    };
                    g.ple_conv_write_rows(history, take(normalised), weights.memory.convolution, take(input),
                        take(gated), lane.next_memory, take(known_memory_streams), width, shape.memory.kernel,
                        shape.memory.dilation, run.rows, stride, stride);
                } else for (uint32_t t = 0; t < run.rows; ++t) {
                    const auto row = run.offset + t;
                    const auto next = known_destination(lane.next_memory, known_memory_work, t, run.rows);
                    encode_ple(g, weights.memory, p, known_row(known_embeddings, shape.memory.embedding, row),
                        known_row(input, width, row), history, next, known_row(known_memory_streams, width, row),
                        shape.memory, policy.attention.rms_epsilon);
                    history = next;
                }
                std::swap(lane.memory, lane.next_memory);
            }
            input = known_memory_streams;
        }
        const GpuRowsF32 in{input, steps, width, uint64_t(width)*4}, out{output, steps, width, uint64_t(width)*4};
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            std::array<GdnSequence,8> seq{};
            const auto root = std::get<RecurrentPair>(states[i]).current;
            size_t n = 0;
            for (const auto& run : runs) {
                auto& state = std::get<RecurrentPair>(work.agents[run.lane].layers[i]);
                seq[n++] = {run.rows, run.previous ? state.current : root, state.next};
                std::swap(state.current, state.next);
            }
            encode_gdn_prefill_layer(g, *w, work.layer, work.gdn, work.moe, seq[0].accepted, seq[0].candidate,
                in, out, {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router,
                policy.normalize_selected, work.mode, std::get<GdnPrefillLayouts>(work.layouts[i]),
                work.legacy_order, nullptr, {}, std::span(seq).first(n));
        } else {
            std::array<AttentionSequence,8> seq{};
            const auto& root = std::get<AttentionPair>(states[i]);
            size_t n = 0;
            for (const auto& run : runs) {
                auto& state = std::get<AttentionPair>(work.agents[run.lane].layers[i]);
                seq[n++] = {run.rows, run.previous, run.previous ? state.current : root.current, state.next, state.cache, run.lane, pitch};
                std::swap(state.current, state.next);
            }
            encode_attention_prefill(g, std::get<AttentionLayerWeights>(weights.layers[i]), work.layer,
                work.qsa, work.moe, root.cache, seq[0].accepted, seq[0].candidate, in, out, prefix,
                {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router,
                policy.normalize_selected, std::get<AttentionPrefillLayouts>(work.layouts[i]), {}, std::span(seq).first(n));
        }
    }
    size_t chunked_cache_copies(uint32_t steps, std::span<GraphCopy, 384> save, std::span<GraphCopy, 384> restore,
                                bool suffix = false) const {
        if (!chunked) return 0;
        require(steps && steps <= known_capacity && prefix < shape.attention.capacity && steps <= shape.attention.capacity - prefix,
            "QSA prefill cache backup step bound");
        const uint64_t kv_stride = shape.attention.kv_row_bytes();
        const uint64_t key_append_offset = uint64_t(prefix) * kv_stride;
        const uint64_t key_append_bytes = uint64_t(steps) * kv_stride;
        const uint32_t pool_count = (prefix + steps) / shape.attention.compression - prefix / shape.attention.compression;
        const uint64_t index_append_offset = uint64_t(prefix / shape.attention.compression) * shape.attention.index_width * 2;
        const uint64_t index_append_bytes = uint64_t(pool_count) * shape.attention.index_width * 2;
        size_t count = 0;
        for (size_t i = 0; i < states.size(); ++i) if (const auto* state = std::get_if<AttentionPair>(&states[i])) {
            const auto& backup = chunked->cache_backup[i];
            const std::array sources{g.slice(state->cache.keys, key_append_offset, key_append_bytes),
                g.slice(state->cache.values, key_append_offset, key_append_bytes),
                pool_count ? g.slice(state->cache.index_keys, index_append_offset, index_append_bytes) : GpuView{}};
            for (size_t k = 0; k < sources.size(); ++k) if (sources[k].owner) {
                const auto bytes = sources[k].bytes;
                require(bytes <= backup[k].bytes, "insufficient prefill backup");
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
                if (!suffix && chunked->live && chunked->live->suffix.steps) {
                    const auto stride = k == 2 ? uint64_t(shape.attention.index_width) * 2 : kv_stride;
                    require(bytes <= backup[k].bytes - chunked->live->reserved(k, stride, shape.attention.compression),
                            "verification would overwrite paused prefill");
                }
#endif
                const auto saved = g.slice(backup[k], suffix ? backup[k].bytes - bytes : 0, bytes);
                save[count] = {sources[k], saved}; restore[count++] = {saved, sources[k]};
            }
        }
        return count;
    }
    uint32_t chunked_ple_slice_cap() const {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        return (g.prefill_dense_nax() && g.prefill_grouped_nax()) ? 2048u : 512u;
#else
        return 512u;
#endif
    }
    bool chunked_batched_ple(uint32_t steps) const {
        const uint64_t width = uint64_t(shape.residual.branches) * shape.residual.channels;
        const uint32_t ple_cap = chunked_ple_slice_cap();
        return chunked && g.prefill_dense_nax() && steps >= 2 &&
            weights.memory.key.encoding == 8 && weights.memory.value.encoding == 8 &&
            shape.memory.embedding % 64 == 0 &&
            shape.memory.branches == shape.residual.branches && shape.memory.channels == shape.residual.channels &&
            chunked->prefill_core_arena.bytes >= checked_mul(checked_mul(uint64_t(std::min(steps, ple_cap)), 3 * width + shape.memory.channels), 4);
    }
#endif
    bool live_pinned() const {
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (chunked && chunked->live) {
            const auto& live = *chunked->live;
            const auto& state = live.slots[live.active].state;
            return state.family.borrowers || state.borrowed_epoch;
        }
#endif
        return false;
    }
    void invalidate_prefill_point([[maybe_unused]] bool keep_live_edit = false) noexcept {
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (chunked) chunked->point.position = chunked->point.repeat_position = 0;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        if (chunked && chunked->live) {
            auto& current = chunked->live->slots[chunked->live->active];
            if (!keep_live_edit) {
                current.earlier.cut = 0;
                current.earlier.edit = false;
            }
            auto& latest = current.latest;
            if (!keep_live_edit || !latest.edit) {
                latest.cut = 0;
                latest.edit = false;
            }
        }
#endif
#endif
    }
    void publish_pairs() noexcept {
        for (auto& state : states) {
            if (auto* pair = std::get_if<RecurrentPair>(&state)) std::swap(pair->current, pair->next);
            else { auto& attention = std::get<AttentionPair>(state); std::swap(attention.current, attention.next); }
        }
        std::swap(current_memory, next_memory);
    }
    void invalidate_output_taps() noexcept {
        if (final_hc_tap) final_hc_tap->count = 0;
        final_hc_current_gpu = {}; final_hc_candidate_gpu = {};
        final_hc_gpu_valid = false; final_hc_host_valid = false; final_hc_candidate_host_valid = false;
        last_known_final_streams_steps = 0; last_known_final_streams_prefix = 0;
        publish_dflash_tap({}, 0);
    }
    void capture_final_hc(GpuView rows, uint32_t count) {
        if (!final_hc_tap) return;
        auto& tap = *final_hc_tap;
        require(count && count <= tap.capacity, "final HC tap row bound");
        const auto byte_len = checked_mul(checked_mul(uint64_t(count), tap.width), sizeof(float));
        const auto candidate_gpu = g.slice(rows, 0, byte_len);
        auto out = std::span(tap.candidate).first(uint64_t(count) * tap.width);
        g.read(candidate_gpu, std::as_writable_bytes(out));
        for (auto value : out) require(std::isfinite(value), "nonfinite final HC residual tap");
        final_hc_candidate_gpu = candidate_gpu;
        final_hc_candidate_host_valid = true;
    }
    void capture_final_hc_gpu_only(GpuView rows, uint32_t count) {
        if (!final_hc_tap) return;
        auto& tap = *final_hc_tap;
        require(count && count <= tap.capacity, "final HC tap row bound");
        const auto byte_len = checked_mul(checked_mul(uint64_t(count), tap.width), sizeof(float));
        final_hc_candidate_gpu = g.slice(rows, 0, byte_len);
        final_hc_candidate_host_valid = false;
    }
    void clear_final_hc_candidate() noexcept {
        final_hc_candidate_gpu = {};
        final_hc_candidate_host_valid = false;
    }
    void invalidate_aliased_final_hc(GpuView a, GpuView b) noexcept {
        if (!final_hc_tap) return;
        clear_final_hc_candidate();
        if ((final_hc_gpu_valid || final_hc_current_gpu.owner != 0) &&
            (overlaps_view(final_hc_current_gpu, a) || overlaps_view(final_hc_current_gpu, b))) {
            final_hc_current_gpu = {};
            final_hc_gpu_valid = false;
            if (!final_hc_host_valid) final_hc_tap->count = 0;
        }
    }
    void publish_final_hc(uint32_t count) noexcept {
        if (final_hc_tap) {
            if (final_hc_candidate_host_valid) {
                final_hc_tap->current.swap(final_hc_tap->candidate);
            }
            final_hc_tap->count = count;
            final_hc_host_valid = final_hc_candidate_host_valid;
            if (count && final_hc_candidate_gpu.owner) {
                final_hc_current_gpu = g.slice(final_hc_candidate_gpu, 0, uint64_t(count) * final_hc_tap->width * sizeof(float));
                final_hc_gpu_valid = true;
            } else {
                final_hc_current_gpu = {};
                final_hc_gpu_valid = false;
            }
            final_hc_candidate_gpu = {};
            final_hc_candidate_host_valid = false;
        }
    }
    void ensure_final_hc_host() const {
        if (!final_hc_tap || final_hc_host_valid || final_hc_tap->count == 0) return;
        require(final_hc_gpu_valid && final_hc_current_gpu.owner, "final HC tap has no committed backing");
        auto out = std::span(final_hc_tap->current).first(uint64_t(final_hc_tap->count) * final_hc_tap->width);
        g.read(final_hc_current_gpu, std::as_writable_bytes(out));
        for (auto value : out) require(std::isfinite(value), "nonfinite final HC residual tap");
        final_hc_host_valid = true;
    }
    uint64_t dflash_tap_dispatches() const noexcept {
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        return dflash_tap ? dflash_tap->slot_count : 0;
#else
        return 0;
#endif
    }
    GpuRowsF32 mixed_attention_tap(size_t layer, uint32_t rows, bool known) {
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (dflash_tap && shape.residual.channels == qwen4_geometry.channels) {
            const int slot = dflash_tap->slot_for_layer[layer];
            if (slot < 0) return {};
            const auto dest = known ? dflash_tap->known_gpu : dflash_tap->verify_gpu;
            const auto width = shape.residual.channels;
            const auto offset = uint64_t(slot) * width * sizeof(float);
            return {g.slice(dest, offset, dest.bytes - offset), rows, width, uint64_t(dflash_tap->slot_count) * width * sizeof(float)};
        }
#else
        static_cast<void>(layer); static_cast<void>(rows); static_cast<void>(known);
#endif
        return {};
    }
    void encode_dflash_tap_layer(size_t i, GpuView layer_out, GpuView dest, uint32_t rows) {
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (!dflash_tap || i >= dflash_tap->slot_for_layer.size()) return;
        const int32_t slot = dflash_tap->slot_for_layer[i];
        if (slot < 0 || shape.residual.channels == qwen4_geometry.channels) return;
        const uint64_t width = uint64_t(shape.residual.branches) * shape.residual.channels;
        const uint64_t elem_bytes = dflash2_tap_element_bytes(dflash_tap->tap_dtype);
        const uint64_t out_stride = uint64_t(dflash_tap->slot_count) * dflash_tap->slot_width * elem_bytes;
        g.dflash2_stream_mean(layer_out, dest, rows, dflash_tap->slot_width, uint32_t(slot), dflash_tap->slot_count,
            width * sizeof(float), out_stride, dflash_tap->tap_dtype == DFlash2TapDtype::bf16);
#else
        static_cast<void>(i); static_cast<void>(layer_out); static_cast<void>(dest); static_cast<void>(rows);
#endif
    }
    void publish_dflash_tap(GpuView view, uint32_t rows) noexcept {
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (!dflash_tap) return;
        const uint64_t elem_bytes = dflash2_tap_element_bytes(dflash_tap->tap_dtype);
        const uint64_t stride = uint64_t(dflash_tap->slot_count) * dflash_tap->slot_width * elem_bytes;
        dflash_tap->last_capture = rows ? StackDFlashCapture{view, rows, dflash_tap->slot_count, dflash_tap->slot_width, stride}
            : StackDFlashCapture{};
#else
        static_cast<void>(view); static_cast<void>(rows);
#endif
    }
    uint64_t extra_dispatches(const GpuMatrix& w, uint32_t columns, uint32_t rows) const {
        return g.gemv_dispatches(w.encoding, columns, rows) - 1;
    }
    uint64_t residual_extra(const ResidualWeights& w) const {
        const auto width = shape.residual.branches * shape.residual.channels;
        return extra_dispatches(w.down, width, shape.residual.rank) + extra_dispatches(w.up, shape.residual.rank, width) +
            extra_dispatches(w.inject, width, shape.residual.branches);
    }
    uint64_t moe_extra(const MoeWeights& w) const {
        const auto s = shape.experts;
        return extra_dispatches(w.router, s.channels, s.experts) + extra_dispatches(w.shared_gate, s.channels, s.hidden) +
            extra_dispatches(w.shared_up, s.channels, s.hidden) + extra_dispatches(w.shared_down, s.hidden, s.channels) +
            extra_dispatches(w.shared_router, s.channels, 1);
    }
    uint64_t ple_dispatches() const {
        return 8 + extra_dispatches(weights.memory.key, shape.memory.embedding, shape.memory.branches * shape.memory.channels) +
            extra_dispatches(weights.memory.value, shape.memory.embedding, shape.memory.channels);
    }
    uint64_t layer_dispatches(size_t i, uint32_t position, std::optional<bool> ported_override = std::nullopt) const {
        if (const auto* rw = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& w = rw->attention; const auto s = shape.recurrent;
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
            const bool ported = ported_override.value_or(gdn_ported);
#else
            static_cast<void>(ported_override);
#endif
            const uint64_t planar_saved = is_planar_moe(g, rw->ffn, shape.experts) ? (swiglu_fused ? 2ull : 3ull) : 0ull;
            return 40 - (swiglu_fused ? 2ull : 0ull) - planar_saved
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
                - (ported ? 2ull : 0ull)
#endif
                + residual_extra(rw->attention_read) + residual_extra(rw->ffn_read) + moe_extra(rw->ffn) +
                extra_dispatches(w.qkv, s.channels, uint32_t(gdn_qkv_count(s))) +
                extra_dispatches(w.gate, s.channels, s.value_heads * s.value_width) +
                extra_dispatches(w.alpha, s.channels, s.value_heads) + extra_dispatches(w.beta, s.channels, s.value_heads) +
                extra_dispatches(w.output, s.value_heads * s.value_width, s.channels);
        }
        const auto& aw = std::get<AttentionLayerWeights>(weights.layers[i]); const auto& w = aw.attention; const auto s = shape.attention;
        const uint64_t planar_saved = is_planar_moe(g, aw.ffn, shape.experts) ? (swiglu_fused ? 2ull : 3ull) : 0ull;
        return 28 - (swiglu_fused ? 2ull : 0ull) - planar_saved + qsa_dispatches(shape.attention, position)
#ifdef TOKSPUR_PRIVATE_QSA_STAGE_V8
            + uint64_t(qsa_stage_v8.enabled)
#endif
#ifdef TOKSPUR_PRIVATE_QSA_CHANNEL_CHRONOLOGICAL
            + uint64_t(qsa_channel.enabled)
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
            - ((qsa_sparse || g.qwen4_dflash2_verify()) ? 2ull : 0ull)
#endif
#endif
            + residual_extra(aw.attention_read) + residual_extra(aw.ffn_read) + moe_extra(aw.ffn) +
            extra_dispatches(w.query_gate, s.channels, s.query_heads * s.head_width * 2) +
            extra_dispatches(w.key, s.channels, s.kv_heads * s.head_width) + extra_dispatches(w.value, s.channels, s.kv_heads * s.head_width) +
            extra_dispatches(w.index_query, s.channels, s.index_heads * s.index_width) + extra_dispatches(w.index_key, s.channels, s.index_width) +
            extra_dispatches(w.output, s.query_heads * s.head_width, s.channels);
    }
    uint64_t final_dispatches() const {
        return 6 +
            extra_dispatches(weights.mixer.down, shape.residual.branches * shape.residual.channels, shape.residual.rank) +
            extra_dispatches(weights.mixer.up, shape.residual.rank, shape.residual.branches * shape.residual.channels) +
            extra_dispatches(weights.output, shape.residual.channels, shape.vocabulary);
    }
    uint64_t diagnostic_route_dispatches(uint32_t rows = 1) const {
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        return g.carrier_route_snapshot_dispatches(uint32_t(weights.layers.size()), rows);
#else
        static_cast<void>(rows);
        return 0;
#endif
    }
    uint64_t expected_dispatches() const {
        // Compute from fixed geometry and the current QSA position before encode;
        // never bless the observed dispatch delta as its own expected result.
        uint64_t count = ple_dispatches() + final_dispatches();
        for (size_t i = 0; i < weights.layers.size(); ++i) {
            const auto dispatches = layer_dispatches(i, prefix) - (joined_projection_savings.empty() ? 0 : joined_projection_savings[i]);
            count += dispatches;
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
            if (g.qsa_route_attribution_enabled() && std::holds_alternative<AttentionLayerWeights>(weights.layers[i]))
                count += dispatches - 2;
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
            if (g.gdn_route_attribution_enabled() && std::holds_alternative<RecurrentWeights>(weights.layers[i]))
                count += dispatches - 2;
#endif
        }
        return count;
    }
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    bool chunked_interlayer_prenorm_boundary_ok(size_t i, uint32_t steps) const {
        if (!chunked || i == 0 || i >= weights.layers.size()) return false;
        if (i == shape.memory_layer && weights.memory.key.view.owner) return false;
        if (steps > chunked->moe.capacity || steps > chunked->layer.residual.capacity) return false;
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
        if (known_layer_submit) return false;
#endif
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (g.carrier_diagnostic_active() || g.carrier_capture_enabled()) return false;
#endif
#ifdef TOKSPUR_PRIVATE_ROUTE_ATTRIBUTION
        if (g.route_attribution_enabled() && prefix == 0 && steps >= 2) return false;
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
        if (g.qsa_route_attribution_enabled() &&
            (std::holds_alternative<AttentionLayerWeights>(weights.layers[i - 1]) ||
             std::holds_alternative<AttentionLayerWeights>(weights.layers[i]))) {
            return false;
        }
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
        if (chunked->mode == GdnChunkMode::fused && g.gdn_route_attribution_prefill(prefix, steps) &&
            (std::holds_alternative<RecurrentWeights>(weights.layers[i - 1]) ||
             std::holds_alternative<RecurrentWeights>(weights.layers[i]))) {
            return false;
        }
#endif
        return true;
    }
    bool chunked_flash_interlayer_prenorm_fused(size_t i, uint32_t steps) const {
        if (!chunked_interlayer_prenorm_boundary_ok(i, steps)) return false;
        if (shape.residual.branches != 4 || shape.residual.channels != 2560) return false;
        if (!can_fuse_moe_mixture_hc_write(g, shape.experts, 4, 2560, steps) ||
            !g.can_fuse_hc_rms_inject_bf16(10240, steps)) {
            return false;
        }
        const auto& next_read = std::visit([](const auto& lw) -> const ResidualWeights& { return lw.attention_read; }, weights.layers[i]);
        return next_read.inject.encoding == 0;
    }
    bool chunked_qwen4_interlayer_prenorm_fused(size_t i, uint32_t steps) const {
        if (!chunked_interlayer_prenorm_boundary_ok(i, steps)) return false;
        if (shape.residual.branches != 4 || shape.residual.channels != 2048 || shape.residual.rank != 256) {
            return false;
        }
        if (!can_fuse_moe_mixture_hc_write(g, shape.experts, 4, 2048, steps) ||
            !g.can_fuse_qwen4_mixture_hc_rms(steps)) {
            return false;
        }
        const auto& next_read = std::visit([](const auto& lw) -> const ResidualWeights& { return lw.attention_read; }, weights.layers[i]);
        return (next_read.down.encoding == 8 || next_read.down.encoding == 30) &&
            (next_read.inject.encoding == 8 || next_read.inject.encoding == 30);
    }
    bool chunked_interlayer_prenorm_fused(size_t i, uint32_t steps, bool split) const {
        if (split && fresh_turns::boundary(weights.layers.size(), i)) return false;
        return chunked_flash_interlayer_prenorm_fused(i, steps) ||
            chunked_qwen4_interlayer_prenorm_fused(i, steps);
    }
    bool can_cache_only_last_known_layer(uint32_t steps, bool emit_logits, uint32_t groups) const noexcept {
        if (!chunked || retain_known_final_streams || emit_logits || groups != 0 || steps < 2 ||
            weights.layers.empty() || !std::holds_alternative<AttentionLayerWeights>(weights.layers.back())) {
            return false;
        }
        if (final_hc_tap || (chunked->point.capturing && chunked->point.hc.owner)) return false;
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        const size_t last_idx = weights.layers.size() - 1;
        if (dflash_tap && last_idx < dflash_tap->slot_for_layer.size() && dflash_tap->slot_for_layer[last_idx] >= 0) {
            return false;
        }
#endif
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (g.carrier_diagnostic_active() || g.carrier_capture_enabled()) return false;
#endif
#ifdef TOKSPUR_PRIVATE_ROUTE_ATTRIBUTION
        if (g.route_attribution_enabled()) return false;
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
        if (g.qsa_route_attribution_enabled()) return false;
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
        if (g.gdn_route_attribution_enabled()) return false;
#endif
        return true;
    }
#endif
    uint64_t known_dispatches(uint32_t steps, [[maybe_unused]] bool last_layer_cache_only, [[maybe_unused]] bool split) const {
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (chunked) {
            const uint32_t ple_cap = chunked_ple_slice_cap();
            const uint64_t ple_total = chunked_batched_ple(steps)
                ? uint64_t((steps + ple_cap - 1) / ple_cap) * (g.dense_mm_q8_dispatches(shape.memory.embedding) + 6ull)
                : uint64_t(steps) * ple_dispatches();
            uint64_t count = ple_total + final_dispatches();
            const auto cut = chunked->point.capturing;
            if (cut) {
                const uint32_t depth = (shape.memory.kernel - 1) * shape.memory.dilation;
                count += 1 + uint64_t(chunked_batched_ple(steps) && (cut - 1) % ple_cap + 1 < depth);
                if (chunked->point.hc.owner) ++count;
            }
            for (size_t i = 0; i < weights.layers.size(); ++i) {
                const auto& layer = weights.layers[i];
                if (const auto* w = std::get_if<RecurrentWeights>(&layer)) {
                    const auto layer_count = gdn_prefill_layer_dispatches(g, *w, {shape.residual, shape.recurrent, shape.experts}, steps, chunked->mode, cut);
                    count += layer_count;
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
                    if (chunked->mode == GdnChunkMode::fused && g.gdn_route_attribution_prefill(prefix, steps))
                        count += layer_count;
#endif
                } else {
                    const bool layer_cache_only = last_layer_cache_only && (i + 1 == weights.layers.size());
                    count += attention_prefill_dispatches(g, std::get<AttentionLayerWeights>(layer),
                        {shape.residual, shape.attention, shape.experts}, prefix, steps, cut, layer_cache_only);
                }
                if (chunked_interlayer_prenorm_fused(i, steps, split)) {
                    const auto& next_read = std::visit([](const auto& lw) -> const ResidualWeights& { return lw.attention_read; }, layer);
                    count -= prefill_residual_prenormed_saved_dispatches(g, next_read, shape.residual, steps);
                }
            }
#ifdef TOKSPUR_PRIVATE_ROUTE_ATTRIBUTION
            if (g.route_attribution_enabled() && prefix == 0 && steps >= 2) {
                require(shape.residual.branches == 4 && shape.residual.channels == 2560 && shape.residual.rank == 320 && shape.experts.experts == 512 && shape.experts.selected == 10, "route attribution stack geometry");
                const auto layers = weights.layers.size();
                const auto layer_count = count - ple_total - final_dispatches();
                // Two HC-down scalar projections become staged in each shadow layer, then a separate router and n top-k calls inspect the exact layer input.
                count += layer_count - layers * 2 * (steps - 1) + layers * (1 + steps);
            }
#endif
            return count;
        }
#endif
        return legacy_known_dispatches(steps);
    }
    uint64_t recurrent_known_layer_dispatches(size_t i, uint32_t steps, bool verification_rows, bool ported) const {
        [[maybe_unused]] const uint32_t chunks = g.q8_many_chunks(steps);
        const auto& w = std::get<RecurrentWeights>(weights.layers[i]);
        const uint64_t saved = ported ? (steps ? uint64_t(steps - 1) * 3 : 0) : gdn_core_elementwise_saved_dispatches(steps);
        uint64_t count = uint64_t(steps) * layer_dispatches(i, prefix, ported) -
            2 * uint64_t(steps - 1) - 3 * uint64_t(steps - chunks) - saved;
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
        if (g.q8_three_rows_enabled() && steps == 3 && (verification_rows || known_capacity != 512))
            count -= moe_q8_three_rows_saved_dispatches(g, w.ffn, shape.experts);
#endif
        if (residual_reuse
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            || known_hc_rows
#endif
            ) for (const auto& read : {w.attention_read, w.ffn_read})
            count -= (uint64_t(read.down.encoding == 8) + uint64_t(read.up.encoding == 8)) * (steps - chunks);
        [[maybe_unused]] const uint32_t eff_cap = verification_rows
            ? (
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
                verification8 ? verification8->capacity :
#endif
                2u)
            : known_capacity;
#if defined(TOKSPUR_PRIVATE_GROUPED_MM) && defined(TOKSPUR_PRIVATE_GROUPED_MM_F32)
        if (!g.verify_nax_active() && g.qwen4_known_batch_ready() &&
            eff_cap <= 16u && steps >= 2u && steps <= 8u &&
            !(g.q8_three_rows_enabled() && steps == 3u)) {
            if (w.attention.alpha.encoding == 30u && w.attention.beta.encoding == 30u) {
                count -= 2ull * (steps - 1u);
            }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (!ported && verify_gdn_row_batch && gdn_core_batch_elementwise) {
                count -= 2ull * steps;
            }
#endif
            if (residual_reuse) {
                for (const auto& read : {w.attention_read, w.ffn_read}) {
                    count -= uint64_t(read.inject.encoding == 8u) * (steps - chunks);
                    count -= (3ull + uint64_t(read.down.encoding == 30u) +
                        uint64_t(read.up.encoding == 30u) + uint64_t(read.inject.encoding == 30u)) * (steps - 1u);
                }
                count -= 2ull * (steps - 1u);
                if (qwen4_known_moe_batch_supported(g, w.ffn, shape.experts, steps)) {
                    const uint64_t planar_saved = is_planar_moe(g, w.ffn, shape.experts) ? (swiglu_fused ? 2ull : 3ull) : 0ull;
                    const uint64_t direct_saved = (is_planar_moe(g, w.ffn, shape.experts) || qwen4_raw_direct_moe_supported(g, w.ffn, shape.experts, steps))
                        ? (swiglu_fused ? 2ull : 3ull) : 0ull;
                    count -= uint64_t(steps) * ((swiglu_fused ? 12ull : 14ull) - planar_saved + moe_extra(w.ffn));
                    count += (swiglu_fused ? 7ull : 9ull) - direct_saved + 3ull * chunks;
                }
            }
        }
#endif
        return count;
    }
    uint64_t legacy_known_dispatches(uint32_t steps, bool verification_rows = false) const {
        static_cast<void>(verification_rows); // Ordinary builds may omit both scheduling extensions.
        // Q8 projections and their estimates use the same admitted physical widths.
        // Verifier rows use their own capacity8 scalar/shared FFN schedule. Committed capacity512 rows retain their separate per-row/grouped encoder.
        [[maybe_unused]] const uint32_t chunks = g.q8_many_chunks(steps);
        uint64_t count = uint64_t(steps) * ple_dispatches() + final_dispatches();
        for (size_t i = 0; i < weights.layers.size(); ++i) {
            if (std::holds_alternative<RecurrentWeights>(weights.layers[i])) {
                const bool ported =
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
                    gdn_ported;
#else
                    false;
#endif
                count += recurrent_known_layer_dispatches(i, steps, verification_rows, ported);
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
                if (verification_rows && g.gdn_route_attribution_enabled())
                    count += recurrent_known_layer_dispatches(i, steps, verification_rows, true);
#endif
            } else {
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
                if (known_qsa_rows_memory.enabled) {
                    count += attention_tile_dispatches(g, std::get<AttentionLayerWeights>(weights.layers[i]), prefix,
                        steps, {shape.residual, shape.attention, shape.experts}, AttentionTileMode::core_and_q8,
                        AttentionTileHcMode::combined);
                    continue;
                }
#endif
                for (uint32_t t = 0; t < steps; ++t) count += layer_dispatches(i, prefix + t);
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
                if (known_hc_rows) {
                    const auto& w = std::get<AttentionLayerWeights>(weights.layers[i]);
                    for (const auto& read : {w.attention_read, w.ffn_read})
                        count -= (uint64_t(read.down.encoding == 8) + uint64_t(read.up.encoding == 8)) * (steps - chunks);
                }
#endif
            }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            if (grouped_known_enabled && !verification_rows) std::visit([&](const auto& w) {
                // Ordinary FFN: fourteen base dispatches (twelve with fused SwiGLU) plus split projections.
                const uint64_t planar_saved = is_planar_moe(g, w.ffn, shape.experts) ? (swiglu_fused ? 2ull : 3ull) : 0ull;
                count -= uint64_t(steps) * ((swiglu_fused ? 12ull : 14ull) - planar_saved + moe_extra(w.ffn));
                count += moe_many_dispatches(g, w.ffn, shape.experts, steps);
            }, weights.layers[i]);
#endif
        }
        return count;
    }
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    uint64_t verification8_dispatches(uint32_t steps) const {
        auto count = legacy_known_dispatches(steps, true);
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
        // Sampled verification may explicitly compose with known-QSA prefill.
        // Its encoding uses its OWN row policy/scratch, not that prefill route.
        if (known_qsa_rows_memory.enabled) for (size_t i = 0; i < weights.layers.size(); ++i)
            if (const auto* w = std::get_if<AttentionLayerWeights>(&weights.layers[i])) {
                count -= attention_tile_dispatches(g, *w, prefix, steps,
                    {shape.residual, shape.attention, shape.experts}, AttentionTileMode::core_and_q8,
                    AttentionTileHcMode::combined);
                for (uint32_t t = 0; t < steps; ++t) count += layer_dispatches(i, prefix + t);
            }
#endif
        const auto mode = verification8->qsa_rows_memory.config.mode;
        if (mode != QsaVerifyRowsMode::off) for (size_t i = 0; i < weights.layers.size(); ++i)
            if (const auto* w = std::get_if<AttentionLayerWeights>(&weights.layers[i])) {
                for (uint32_t t = 0; t < steps; ++t) count -= layer_dispatches(i, prefix + t);
                const auto tile_count = attention_tile_dispatches(g, *w, prefix, steps, {shape.residual, shape.attention, shape.experts},
                    mode == QsaVerifyRowsMode::core_only ? AttentionTileMode::core_only : AttentionTileMode::core_and_q8,
                    AttentionTileHcMode::combined);
                count += tile_count;
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
                if (g.qsa_route_attribution_enabled()) count += tile_count - 2;
#endif
            }
        return count;
    }
#endif
#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_GROUPED_MM_F32)
    void prepare_stack_verify_nax() {
        std::vector<std::pair<uint32_t, PrefillWeightLayout>> moe_layouts;
        const auto add_mat = [&](const GpuMatrix& mat) {
            if (g.planar_matrix_shape(mat.view).has_value()) return;
            const bool ok = mat.encoding == 7 || mat.encoding == 8 || mat.encoding == 12 || mat.encoding == 13;
            if (!ok) return;
            const auto pair = std::pair{mat.encoding, g.prefill_weight_layout(mat.view)};
            if (std::find(moe_layouts.begin(), moe_layouts.end(), pair) == moe_layouts.end()) moe_layouts.push_back(pair);
        };
        for (const auto& layer : weights.layers) {
            std::visit([&](const auto& w) { add_mat(w.ffn.gate); add_mat(w.ffn.up); add_mat(w.ffn.down); }, layer);
        }
        g.prepare_verify_nax(moe_layouts);
        if (g.verify_hc_gdn_fused_enabled()) g.prepare_verify_hc_gdn_fused();
    }
    struct Verify8BoundaryFusion {
        bool enabled = false;
        GpuView next_gains{};
        float next_epsilon = 0.0f;
    };
    Verify8BoundaryFusion verify8_boundary_fusion(size_t i, uint32_t steps) const {
        const uint32_t min_steps = g.verify_canonical() ? 1u : 2u;
        if (!verification8 || !g.verify_nax() || steps < min_steps || steps > verification8->capacity || weights.layers.empty() || i >= weights.layers.size()) {
            return {};
        }
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (g.carrier_diagnostic_active() || g.carrier_capture_enabled()) return {};
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
        if (g.gdn_route_attribution_enabled()) return {};
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
        if (g.qsa_route_attribution_enabled()) return {};
#endif
        const auto& v = *verification8;
        const auto layer_uses_verify_nax = [&](size_t idx) -> bool {
            if (std::holds_alternative<RecurrentWeights>(weights.layers[idx])) return true;
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
            return v.qsa_rows_memory.config.mode == QsaVerifyRowsMode::core_and_q8;
#else
            return false;
#endif
        };
        if (!layer_uses_verify_nax(i)) return {};
        if (i + 1 < weights.layers.size()) {
            if (i + 1 == shape.memory_layer || !layer_uses_verify_nax(i + 1)) return {};
            if (const auto* nw = std::get_if<RecurrentWeights>(&weights.layers[i + 1])) {
                if (!verify_nax_hc_write_rms_gains_supported(g, nw->attention_read.gains, shape.residual)) return {};
                return {true, nw->attention_read.gains, policy.recurrent.rms_epsilon};
            }
            const auto& naw = std::get<AttentionLayerWeights>(weights.layers[i + 1]);
            if (!verify_nax_hc_write_rms_gains_supported(g, naw.attention_read.gains, shape.residual)) return {};
            return {true, naw.attention_read.gains, policy.attention.rms_epsilon};
        }
        if (!verify_nax_final_supported(g, weights.mixer, weights.output, v.recurrent.residual, shape.residual, shape.vocabulary)) {
            return {};
        }
        if (!verify_nax_hc_write_rms_gains_supported(g, weights.mixer.gains, shape.residual)) {
            return {};
        }
        return {true, weights.mixer.gains, policy.attention.rms_epsilon};
    }
    uint64_t verify_nax_batch_dispatches(uint32_t steps) const {
        const auto& v = *verification8;
        uint64_t count = verify_nax_ple_supported(g, weights.memory, v.recurrent, shape.memory)
            ? verify_nax_ple_dispatches(g, weights.memory, v.recurrent, shape.memory, steps)
            : uint64_t(steps) * ple_dispatches();
        for (size_t i = 0; i < weights.layers.size(); ++i) {
            const auto bf = verify8_boundary_fusion(i, steps);
            if (const auto* rw = std::get_if<RecurrentWeights>(&weights.layers[i])) {
                const bool ported =
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
                    gdn_ported;
#else
                    false;
#endif
                count += verify_nax_recurrent_layer_dispatches(g, *rw, {shape.residual, shape.recurrent, shape.experts}, steps, ported);
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
                if (g.gdn_route_attribution_enabled())
                    count += verify_nax_recurrent_layer_dispatches(g, *rw, {shape.residual, shape.recurrent, shape.experts}, steps, true);
#endif
                if (i + 1 < weights.layers.size() && bf.enabled) --count;
                if (bf.enabled && verify_nax_fused_mixture_hc_write_rms_supported(g, rw->ffn, shape.experts, bf.next_gains, shape.residual, steps)) --count;
            } else {
                const auto& aw = std::get<AttentionLayerWeights>(weights.layers[i]);
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
                const auto mode = v.qsa_rows_memory.config.mode;
                if (mode != QsaVerifyRowsMode::off) {
                    const uint64_t tile_count = mode == QsaVerifyRowsMode::core_and_q8
                        ? verify_nax_attention_layer_dispatches(g, aw, {shape.residual, shape.attention, shape.experts}, prefix, steps)
                        : attention_tile_dispatches(g, aw, prefix, steps, {shape.residual, shape.attention, shape.experts},
                            AttentionTileMode::core_only, AttentionTileHcMode::combined);
                    count += tile_count;
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
                    if (g.qsa_route_attribution_enabled()) count += tile_count - 2;
#endif
                    if (i + 1 < weights.layers.size() && bf.enabled) --count;
                    if (bf.enabled && mode == QsaVerifyRowsMode::core_and_q8 &&
                        verify_nax_fused_mixture_hc_write_rms_supported(g, aw.ffn, shape.experts, bf.next_gains, shape.residual, steps)) --count;
                    continue;
                }
#endif
                for (uint32_t t = 0; t < steps; ++t) count += layer_dispatches(i, prefix + t);
                if (i + 1 < weights.layers.size() && bf.enabled) --count;
            }
        }
        if (verify_nax_final_supported(g, weights.mixer, weights.output, v.recurrent.residual, shape.residual, shape.vocabulary)) {
            const bool final_prenorm = !weights.layers.empty() && verify8_boundary_fusion(weights.layers.size() - 1, steps).enabled;
            count += verify_nax_final_dispatches(g, weights.mixer, weights.output, v.recurrent.residual, shape.residual, shape.vocabulary, steps, final_prenorm);
        } else {
            count += uint64_t(steps) * (final_dispatches() - 1ull) + g.q8_many_chunks(steps);
        }
        return count;
    }
#endif
    GpuView known_row(GpuView view, uint64_t width, uint32_t row) const {
        return g.slice(view, checked_mul(checked_mul(row, width), 4), checked_mul(width, 4));
    }
    static GpuView known_destination(GpuView next, GpuView work, uint32_t row, uint32_t steps) {
        // With either odd or even N, final state lands in next. Accepted state
        // is NEVER reused as scratch, even though ordinary steps swap pairs.
        return (row + steps) % 2 ? next : work;
    }
    void encode_known_layer(size_t i, uint32_t steps, [[maybe_unused]] bool cache_only, [[maybe_unused]] bool split) {
        TOKSPUR_OPERATOR_CONTEXT(g,"prefill_layer",int32_t(i),prefix,steps);
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
        g.set_task4_profile_tag({Task4ProfilePhase::prefill_layer, int32_t(i), prefix, steps});
#endif
        auto input = i % 2 ? known_second : known_streams;
        const auto output = i % 2 ? known_streams : known_second;
        const auto width = uint64_t(shape.residual.branches) * shape.residual.channels;
        if (i == shape.memory_layer) {
            auto history = current_memory;
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
            if (chunked_batched_ple(steps)) {
                const auto& w = weights.memory;
                const uint32_t ple_cap = chunked_ple_slice_cap();
                const uint32_t num_slices = (steps + ple_cap - 1) / ple_cap;
                for (uint32_t s_idx = 0; s_idx < num_slices; ++s_idx) {
                    const uint32_t offset = s_idx * ple_cap, chunk = std::min(ple_cap, steps - offset);
                    const auto [buf0, buf2] = project_ple_rows(input, offset, chunk);
                    const uint64_t w_bytes = uint64_t(chunk) * width * 4;
                    const auto in_slice = g.slice(input, uint64_t(offset) * width * 4, w_bytes);
                    const auto out_slice = g.slice(known_memory_streams, uint64_t(offset) * width * 4, w_bytes);
                    const auto next = known_destination(next_memory, known_memory_work, s_idx, num_slices);
                    g.ple_conv_write_rows(history, buf0, w.convolution, in_slice, buf2, next, out_slice,
                        uint32_t(width), shape.memory.kernel, shape.memory.dilation, chunk, width * 4, width * 4);
                    // The batched PLE appends normalized, gated rows to history.
                    // Capture the same trailing window before buf0 is reused.
                    if (const auto at = chunked->point.capturing; at > offset && at <= offset + chunk) {
                        const auto cut = at - offset;
                        const uint32_t depth = (shape.memory.kernel - 1) * shape.memory.dilation;
                        const auto keep = std::min(cut, depth);
                        const uint64_t stride = width * 4;
                        const auto dst = chunked->point.memory;
                        if (keep < depth)
                            g.copy_words(g.slice(history, keep * stride, (depth - keep) * stride),
                                         g.slice(dst, 0, (depth - keep) * stride));
                        g.copy_words(g.slice(buf0, (cut - keep) * stride, keep * stride),
                                     g.slice(dst, (depth - keep) * stride, keep * stride));
                    }
                    history = next;
                }
            } else
#endif
            for (uint32_t t = 0; t < steps; ++t) {
                const auto next = known_destination(next_memory, known_memory_work, t, steps);
                encode_ple(g, weights.memory, p, known_row(known_embeddings, shape.memory.embedding, t),
                    known_row(input, width, t), history, next, known_row(known_memory_streams, width, t),
                    shape.memory, policy.attention.rms_epsilon);
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
                if (chunked && chunked->point.capturing == t + 1)
                    g.copy_words(next, chunked->point.memory);
#endif
                history = next;
            }
            input = known_memory_streams;
        }
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (chunked) {
            const GpuRowsF32 in{input, steps, uint32_t(width), width * 4}, out{output, steps, uint32_t(width), width * 4};
            const bool prenormed_in = chunked_interlayer_prenorm_fused(i, steps, split);
            const bool fuse_next_out = (i + 1 < weights.layers.size()) && chunked_interlayer_prenorm_fused(i + 1, steps, split);
            NextLayerHcPrenorm next_hc{};
            if (fuse_next_out) {
                const auto& next_read = std::visit([](const auto& lw) -> const ResidualWeights& { return lw.attention_read; }, weights.layers[i + 1]);
                const float next_eps = std::holds_alternative<RecurrentWeights>(weights.layers[i + 1])
                    ? policy.recurrent.rms_epsilon : policy.attention.rms_epsilon;
                if (chunked_qwen4_interlayer_prenorm_fused(i + 1, steps)) {
                    next_hc = {
                        next_read.gains,
                        {},
                        g.slice(chunked->layer.residual.rows.normalized, 0, uint64_t(steps) * width * 4),
                        {},
                        next_eps,
                        false,
                        false,
                    };
                } else {
                    const bool next_bf16_only = prefill_residual_emits_input_bf16(g, next_read, shape.residual, steps);
                    next_hc = {
                        next_read.gains,
                        next_read.inject.view,
                        g.slice(chunked->layer.residual.rows.normalized, 0, uint64_t(steps) * width * 4),
                        g.slice(chunked->layer.residual.rows.inject_logits, 0, uint64_t(steps) * shape.residual.branches * 4),
                        next_eps,
                        next_bf16_only,
                        true,
                    };
                }
            }
            const NextLayerHcPrenorm* next_ptr = fuse_next_out ? &next_hc : nullptr;
            const auto encode_layer = [&] {
            const auto cut = chunked->point.capturing;
            const auto dst = cut ? chunked->point.layers[i] : std::array<GpuView, 2>{};
            if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
                const GdnSequence point{cut, {}, {dst[0], dst[1]}};
                const auto& state = std::get<RecurrentPair>(states[i]);
                encode_gdn_prefill_layer(g, *w, chunked->layer, chunked->gdn, chunked->moe, state.current, state.next, in, out,
                    {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router, policy.normalize_selected,
                    chunked->mode, std::get<GdnPrefillLayouts>(chunked->layouts[i]), chunked->legacy_order,
                    chunked->gdn_work.matrix.owner ? &chunked->gdn_work : nullptr, mixed_attention_tap(i, steps, true),
                    {}, prenormed_in, next_ptr, cut ? &point : nullptr);
            } else {
                const auto& state = std::get<AttentionPair>(states[i]);
                encode_attention_prefill(g, std::get<AttentionLayerWeights>(weights.layers[i]), chunked->layer, chunked->qsa,
                    chunked->moe, state.cache, state.current, state.next, in, out, prefix,
                    {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router, policy.normalize_selected,
                    std::get<AttentionPrefillLayouts>(chunked->layouts[i]), known_index_work,
                    {}, prenormed_in, next_ptr, cut, dst[0], cache_only);
            }
            };
#ifdef TOKSPUR_PRIVATE_ROUTE_ATTRIBUTION
            if (g.route_attribution_enabled() && prefix == 0 && steps >= 2) {
                std::array<GpuView,6> common{g.slice(input,0,uint64_t(steps)*width*4)};
                std::array<GraphCopy,3> restore{};size_t restore_count=0;
                if (const auto* state=std::get_if<RecurrentPair>(&states[i])) {common[1]=state->current.matrix;common[2]=state->current.convolution;}
                else {
                    const auto& attention_state=std::get<AttentionPair>(states[i]);common[1]=attention_state.current;
                    const uint64_t kv_stride = shape.attention.kv_row_bytes();
                    const uint64_t key_append_offset = uint64_t(prefix) * kv_stride, key_append_bytes = uint64_t(steps) * kv_stride;
                    const uint32_t pool_count = (prefix + steps) / shape.attention.compression - prefix / shape.attention.compression;
                    const uint64_t index_append_offset = uint64_t(prefix / shape.attention.compression) * shape.attention.index_width * 2;
                    const uint64_t index_append_bytes = uint64_t(pool_count) * shape.attention.index_width * 2;
                    const std::array parts{g.slice(attention_state.cache.keys,key_append_offset,key_append_bytes),g.slice(attention_state.cache.values,key_append_offset,key_append_bytes),pool_count?g.slice(attention_state.cache.index_keys,index_append_offset,index_append_bytes):GpuView{}};
                    for(size_t k=0;k<parts.size();++k)if(parts[k].owner){common[2+k]=parts[k];restore[restore_count++]={g.slice(chunked->cache_backup[i][k],0,parts[k].bytes),parts[k]};}
                }
                g.route_attribution_common(1,common);
                g.route_attribution_phase(2);encode_layer();
                g.route_attribution_common(5,common,std::span(restore).first(restore_count));
                g.route_attribution_phase(3);encode_layer();g.route_attribution_phase(0);
            } else
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
            if (chunked->mode == GdnChunkMode::fused && std::holds_alternative<RecurrentWeights>(weights.layers[i]) &&
                g.gdn_route_attribution_prefill(prefix, steps)) {
                encode_gdn_route_attribution(std::get<RecurrentPair>(states[i]),
                    g.slice(input, 0, uint64_t(steps) * width * 4), steps,
                    prefill_residual_input(chunked->layer.residual, shape.residual, steps).view,
                    g.slice(chunked->moe.rows.logits, 0, uint64_t(steps) * shape.experts.experts * 4),
                    g.slice(chunked->moe.rows.indices, 0, uint64_t(steps) * shape.experts.selected * 4),
                    g.slice(chunked->moe.rows.weights, 0, uint64_t(steps) * shape.experts.selected * 4), encode_layer);
            } else
#endif
            encode_layer();
            return;
        }
#endif
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& state = std::get<RecurrentPair>(states[i]);
            known_recurrent.mixed_tap = mixed_attention_tap(i, steps, true);
            encode_recurrent_layer_tile(g, *w, known_recurrent, state.current, state.next, input, output,
                {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router,
                policy.normalize_selected, {known_capacity, steps}, residual_reuse
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
                , grouped_known_enabled ? &known_grouped : nullptr, known_hc_rows
#endif
                );
        } else {
            const auto& state = std::get<AttentionPair>(states[i]);
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
            if (known_qsa_rows_memory.enabled) {
                // All input rows already exist. The tile writes each row's KV
                // and compression boundary chronologically, then selects blocks
                // separately for every query. No shared/borrowed selection IDs.
                encode_attention_layer_tile(g, std::get<AttentionLayerWeights>(weights.layers[i]), known_qsa_rows,
                    state.cache, state.current, state.next, input, output, prefix, steps,
                    {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router,
                    policy.normalize_selected, AttentionTileMode::core_and_q8, AttentionTileHcMode::combined);
                return;
            }
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            if (known_capacity == 512) {
                const auto& w = std::get<AttentionLayerWeights>(weights.layers[i]);
                auto sum = state.current;
                if (known_hc_rows) encode_known_residual_rows512(g, w.attention_read, known_recurrent, input,
                    {shape.residual, shape.recurrent, shape.experts}, {known_capacity, steps}, policy.attention.rms_epsilon);
                for (uint32_t t = 0; t < steps; ++t) {
                    const auto next = known_destination(state.next, known_index_work, t, steps);
                    const auto s = recurrent_tile_token(g, known_recurrent,
                        {shape.residual, shape.recurrent, shape.experts}, known_capacity, t);
                    if (!known_hc_rows) encode_residual_read(g, w.attention_read, s.residual, known_row(input, width, t),
                        shape.residual, policy.attention.rms_epsilon);
                    encode_qsa(g, w.attention, a.attention, state.cache, sum, next, s.residual.input,
                        s.attention_output, prefix + t, shape.attention, policy.attention);
                    g.residual_write(known_row(input, width, t), s.attention_output, s.residual.scales, s.intermediate_streams);
                    if (!known_hc_rows) encode_residual_read(g, w.ffn_read, s.residual, s.intermediate_streams,
                        shape.residual, policy.attention.rms_epsilon);
                    sum = next;
                }
                // The complete causal QSA loop above consumes every attention
                // scale. Only now may the FFN read reuse that capacity scratch.
                if (known_hc_rows) encode_known_residual_rows512(g, w.ffn_read, known_recurrent,
                    known_recurrent.intermediate_streams, {shape.residual, shape.recurrent, shape.experts},
                    {known_capacity, steps}, policy.attention.rms_epsilon);
                if (grouped_known_enabled) encode_moe_many(g, w.ffn, known_grouped, known_recurrent.residual.input,
                    known_recurrent.ffn_output, shape.experts, policy.router, policy.normalize_selected, steps);
                else for (uint32_t t = 0; t < steps; ++t) {
                    const auto s = recurrent_tile_token(g, known_recurrent,
                        {shape.residual, shape.recurrent, shape.experts}, known_capacity, t);
                    encode_moe(g, w.ffn, s.moe, s.residual.input, s.ffn_output, shape.experts, policy.router, policy.normalize_selected
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
                        , t
#endif
                        );
                }
                for (uint32_t t = 0; t < steps; ++t) {
                    const auto s = recurrent_tile_token(g, known_recurrent,
                        {shape.residual, shape.recurrent, shape.experts}, known_capacity, t);
                    g.residual_write(s.intermediate_streams, s.ffn_output, s.residual.scales, known_row(output, width, t));
                }
                return;
            }
#endif
            auto sum = state.current;
            for (uint32_t t = 0; t < steps; ++t) {
                const auto next = known_destination(state.next, known_index_work, t, steps);
                // Each call appends just its causal KV row/new compression
                // block. All accepted rows below the original prefix survive.
                encode_attention_layer(g, std::get<AttentionLayerWeights>(weights.layers[i]), a,
                    state.cache, sum, next, known_row(input, width, t), known_row(output, width, t),
                    prefix + t, {shape.residual, shape.attention, shape.experts}, policy.attention,
                    policy.router, policy.normalize_selected
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
                    , t
#endif
                    );
                sum = next;
            }
        }
    }
    void encode_verification_layer(size_t i) {
        TOKSPUR_OPERATOR_CONTEXT(g,"verification_layer",int32_t(i),prefix,2);
        auto& v = *verification;
        auto input = i % 2 ? v.second : v.streams;
        const auto output = i % 2 ? v.streams : v.second;
        const auto width = uint64_t(shape.residual.branches) * shape.residual.channels;
        if (i == shape.memory_layer) {
            encode_ple(g, weights.memory, p, known_row(v.embeddings, shape.memory.embedding, 0),
                known_row(input, width, 0), current_memory, v.first_memory, known_row(v.memory_streams, width, 0),
                shape.memory, policy.attention.rms_epsilon);
            encode_ple(g, weights.memory, p, known_row(v.embeddings, shape.memory.embedding, 1),
                known_row(input, width, 1), v.first_memory, next_memory, known_row(v.memory_streams, width, 1),
                shape.memory, policy.attention.rms_epsilon);
            input = v.memory_streams;
        }
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& state = std::get<RecurrentPair>(states[i]);
            auto scratch = v.recurrent; scratch.gdn = bind_gdn_core_tape(scratch.gdn, v.tapes[i]);
            encode_recurrent_layer_tile(g, *w, scratch, state.current, state.next, input, output,
                {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router,
                policy.normalize_selected, {2, 2}, residual_reuse);
        } else {
            const auto& state = std::get<AttentionPair>(states[i]);
            for (uint32_t t = 0; t < 2; ++t)
                encode_attention_layer(g, std::get<AttentionLayerWeights>(weights.layers[i]), a, state.cache,
                    t ? v.first_sums[i] : state.current, t ? state.next : v.first_sums[i],
                    known_row(input, width, t), known_row(output, width, t), prefix + t,
                    {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router, policy.normalize_selected
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
                    , t
#endif
                    );
        }
    }
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
    template<typename Fn>
    void encode_qsa_route_attribution(const AttentionPair& state, GpuView active_input, uint32_t steps,
        GpuView ffn_input, GpuView router_logits, GpuView selected_ids, GpuView selected_weights, Fn&& encode_pass) {
        const uint64_t kv_row = shape.attention.kv_row_bytes();
        const uint64_t index_row = uint64_t(shape.attention.index_width) * 2;
        const uint32_t compression = shape.attention.compression;
        const uint32_t first_block = prefix / compression, end_block = (prefix + steps) / compression, pool_blocks = end_block - first_block;
        const auto backup = g.qsa_route_attribution_backup();
        const std::array parts{
            g.slice(state.cache.keys, uint64_t(prefix) * kv_row, uint64_t(steps) * kv_row),
            g.slice(state.cache.values, uint64_t(prefix) * kv_row, uint64_t(steps) * kv_row),
            pool_blocks ? g.slice(state.cache.index_keys, uint64_t(first_block) * index_row, uint64_t(pool_blocks) * index_row) : GpuView{}
        };
        std::array<GpuView, 6> common{active_input, state.current};
        std::array<GraphCopy, 3> save{}, restore{}; size_t copy_count = 0;
        for (size_t k = 0; k < parts.size(); ++k) if (parts[k].owner) {
            require(parts[k].bytes <= backup[k].bytes, "QSA route attribution backup capacity");
            common[2 + k] = parts[k];
            const auto slot = g.slice(backup[k], 0, parts[k].bytes);
            save[copy_count] = {parts[k], slot}; restore[copy_count] = {slot, parts[k]}; ++copy_count;
        }
        QsaRouteAttributionRecord common_rec{1, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1, common};
        g.qsa_route_attribution_emit(common_rec, std::span(save).first(copy_count));
        g.qsa_route_attribution_phase(2); encode_pass();
        g.qsa_route_attribution_emit({2, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1,
            {ffn_input, router_logits, selected_ids, selected_weights, {}, {}}});
        common_rec.phase = 5; g.qsa_route_attribution_emit(common_rec, std::span(restore).first(copy_count));
        g.qsa_route_attribution_phase(3); encode_pass();
        g.qsa_route_attribution_emit({3, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1,
            {ffn_input, router_logits, selected_ids, selected_weights, {}, {}}});
        g.qsa_route_attribution_phase(0);
    }
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
    template<typename Fn>
    void encode_gdn_route_attribution(const RecurrentPair& state, GpuView active_input, uint32_t steps,
        GpuView ffn_input, GpuView router_logits, GpuView selected_ids, GpuView selected_weights, Fn&& encode_pass) {
        GdnRouteAttributionRecord common_rec{1, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1,
            {active_input, state.current.matrix, state.current.convolution, {}, {}, {}}};
        g.gdn_route_attribution_emit(common_rec);
        g.gdn_route_attribution_phase(2); encode_pass();
        g.gdn_route_attribution_emit({2, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1,
            {ffn_input, router_logits, selected_ids, selected_weights, {}, {}}});
        common_rec.phase = 5; g.gdn_route_attribution_emit(common_rec);
        g.gdn_route_attribution_phase(3); encode_pass();
        g.gdn_route_attribution_emit({3, steps, shape.experts.channels, shape.experts.experts, shape.experts.selected, 0, -1,
            {ffn_input, router_logits, selected_ids, selected_weights, {}, {}}});
        g.gdn_route_attribution_phase(0);
    }
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2) && defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    struct GroupedVerifyLaneContext {
        uint32_t slot = 0, root_slot = 0, base = 0, steps = 0, lane_cap = 0;
        uint32_t row_offset = 0, prefix_offset = 0, cut = 0;
        bool borrows_root = false;
        std::vector<LayerState>* layers = nullptr;
        GpuView* current_memory = nullptr;
        GpuView* next_memory = nullptr;
        NgramHistory* history = nullptr;
        uint32_t* prefix = nullptr;
    };
    uint64_t encode_grouped_qsa_tail_exchange(size_t layer_idx, const QsaCache& owner_cache,
                                              const QsaCache& borrower_cache, uint32_t cut,
                                              uint32_t owner_end, uint32_t borrower_end) {
        const auto& q = shape.attention;
        const auto a = QsaBranches::tail(cut, borrower_end, q.compression);
        const auto b = QsaBranches::tail(cut, owner_end, q.compression);
        if (!a.rows && !b.rows) return 0;
        const auto x = borrower_cache.views();
        const auto y = owner_cache.views();
        uint64_t dispatches = 0;
        for (size_t k = 0; k < x.size(); ++k) {
            const auto stride = k == 2 ? uint64_t(q.index_width) * 2ull : q.kv_row_bytes();
            const uint64_t left = stride * (k == 2 ? a.pools : a.rows);
            const uint64_t right = stride * (k == 2 ? b.pools : b.rows);
            if (!left && !right) continue;
            auto scratch = chunked->cache_backup[layer_idx][k];
            const auto reserved = chunked->live->reserved(k, stride, q.compression);
            require(reserved < scratch.bytes, "live grouped QSA exchange backup exhausted");
            if (reserved) scratch = g.slice(scratch, 0, scratch.bytes - reserved);
            const uint64_t offset = stride * (k == 2 ? a.first_pool : a.first);
            const uint64_t common = std::min(left, right);
            for (uint64_t at = 0; at < common;) {
                const uint64_t n = std::min(scratch.bytes, common - at);
                require(n != 0, "missing live grouped QSA exchange scratch");
                const auto one = g.slice(x[k], offset + at, n);
                const auto two = g.slice(y[k], offset + at, n);
                const auto tmp = g.slice(scratch, 0, n);
                g.copy_words(one, tmp);
                g.copy_words(two, one);
                g.copy_words(tmp, two);
                dispatches += 3;
                at += n;
            }
            if (left != right) {
                const uint64_t n = std::max(left, right) - common;
                g.copy_words(g.slice(left > right ? x[k] : y[k], offset + common, n),
                             g.slice(left > right ? y[k] : x[k], offset + common, n));
                ++dispatches;
            }
        }
        return dispatches;
    }
    uint64_t encode_grouped_verification8_layer(size_t i, std::span<const GroupedVerifyLaneContext> lanes,
                                                uint32_t total_steps) {
        TOKSPUR_OPERATOR_CONTEXT(g, "verification_layer", int32_t(i), lanes.front().base, total_steps);
        auto& v = *verification8;
        auto input = i % 2 ? v.second : v.streams;
        const auto output = i % 2 ? v.streams : v.second;
        const auto width = uint64_t(shape.residual.branches) * shape.residual.channels;
        uint64_t dispatches = 0;
        const auto slice_rows = [&](GpuView view, uint64_t cols, uint32_t row_off, uint32_t row_cnt) {
            return g.slice(view, checked_mul(checked_mul(row_off, cols), 4), checked_mul(checked_mul(row_cnt, cols), 4));
        };
        if (i == shape.memory_layer) {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (g.verify_nax_active() && verify_nax_ple_supported(g, weights.memory, v.recurrent, shape.memory)) {
                const uint32_t ple_w = shape.memory.branches * shape.memory.channels;
                const uint32_t ple_c = shape.memory.channels, ple_emb = shape.memory.embedding;
                const float eps = policy.attention.rms_epsilon;
                const GpuRowsF32 emb_rows{slice_rows(v.embeddings, ple_emb, 0, total_steps), total_steps, ple_emb, uint64_t(ple_emb) * 4};
                const GpuRowsF32 in_rows{slice_rows(input, ple_w, 0, total_steps), total_steps, ple_w, uint64_t(ple_w) * 4};
                const GpuRowsF32 buf0{slice_rows(v.recurrent.residual.normalized, ple_w, 0, total_steps), total_steps, ple_w, uint64_t(ple_w) * 4};
                const GpuRowsF32 buf1{slice_rows(v.recurrent.residual.scores, ple_w, 0, total_steps), total_steps, ple_w, uint64_t(ple_w) * 4};
                const GpuRowsF32 buf2{slice_rows(v.recurrent.intermediate_streams, ple_w, 0, total_steps), total_steps, ple_w, uint64_t(ple_w) * 4};
                const GpuRowsF32 val_rows{slice_rows(v.recurrent.residual.input, ple_c, 0, total_steps), total_steps, ple_c, uint64_t(ple_c) * 4};
                g.verify_nax_dense_q8(weights.memory.key.view, emb_rows, buf0, false);
                g.verify_nax_dense_q8(weights.memory.value.view, emb_rows, val_rows, false);
                g.rms_rows(buf0, weights.memory.key_gains, buf1, ple_c, eps, weights.memory.key_gains.bytes == uint64_t(ple_c) * 4);
                g.rms_rows(in_rows, weights.memory.query_gains, buf0, ple_c, eps, weights.memory.query_gains.bytes == uint64_t(ple_c) * 4);
                g.ple_gate_rows(buf0.view, buf1.view, val_rows.view, buf2.view, shape.memory.branches, ple_c, total_steps, shape.memory.gate_transform);
                g.rms_rows(buf2, weights.memory.conv_gains, buf0, ple_c, eps, weights.memory.conv_gains.bytes == uint64_t(ple_c) * 4);
                dispatches += verify_nax_ple_dispatches(g, weights.memory, v.recurrent, shape.memory, total_steps);
                for (const auto& lane : lanes) {
                    auto previous = *lane.current_memory;
                    for (uint32_t t = 0; t < lane.steps; ++t) {
                        const uint32_t row_idx = lane.row_offset + t;
                        const auto next = (t + 1 == lane.steps)
                            ? *lane.next_memory
                            : known_row(v.prefix_memory, current_memory.bytes / 4, lane.prefix_offset + t);
                        g.convolution(previous, known_row(buf0.view, ple_w, row_idx), weights.memory.convolution,
                            next, p.convolved, shape.memory.kernel, shape.memory.dilation);
                        g.ple_write(known_row(input, ple_w, row_idx), known_row(buf2.view, ple_w, row_idx),
                            p.convolved, known_row(v.memory_streams, ple_w, row_idx));
                        previous = next;
                    }
                }
            } else
#endif
            {
                dispatches += uint64_t(total_steps) * ple_dispatches();
                for (const auto& lane : lanes) {
                    auto previous = *lane.current_memory;
                    for (uint32_t t = 0; t < lane.steps; ++t) {
                        const uint32_t row_idx = lane.row_offset + t;
                        const auto next = (t + 1 == lane.steps)
                            ? *lane.next_memory
                            : known_row(v.prefix_memory, current_memory.bytes / 4, lane.prefix_offset + t);
                        encode_ple(g, weights.memory, p, known_row(v.embeddings, shape.memory.embedding, row_idx),
                            known_row(input, width, row_idx), previous, next, known_row(v.memory_streams, width, row_idx),
                            shape.memory, policy.attention.rms_epsilon);
                        previous = next;
                    }
                }
            }
            input = v.memory_streams;
        }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        require(g.verify_nax_active(), "grouped live verification requires active verify NAX scope");
        const bool in_prenorm = i > 0 && verify8_boundary_fusion(i - 1, total_steps).enabled;
        const auto out_fuse = verify8_boundary_fusion(i, total_steps);
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& s = v.recurrent;
            if (in_prenorm) {
                encode_verify_nax_residual_read_prenorm(g, w->attention_read, s.residual, shape.residual, total_steps);
                dispatches += verify_nax_residual_read_dispatches(g, w->attention_read, shape.residual, total_steps) - 1ull;
            } else {
                encode_verify_nax_residual_read(g, w->attention_read, s.residual, input, shape.residual, total_steps, policy.recurrent.rms_epsilon);
                dispatches += verify_nax_residual_read_dispatches(g, w->attention_read, shape.residual, total_steps);
            }
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
            const auto tap = mixed_attention_tap(i, total_steps, false);
            if (tap.view.owner) {
                g.dflash2_mixed_tap(s.residual.input, tap);
                ++dispatches;
            }
#endif
            const auto& tape = v.tapes[i];
            const uint32_t raw = static_cast<uint32_t>(gdn_qkv_count(shape.recurrent));
            const uint32_t qk = shape.recurrent.value_heads * 128u;
            const uint32_t value = shape.recurrent.value_heads * shape.recurrent.value_width;
            const uint32_t vh = shape.recurrent.value_heads;
            require(live_group_gdn_supported(g),
                "grouped live verification requires standard row-batched GDN core");
            if (verify_nax_dense_q8_seg2_supported(g, w->attention.qkv, w->attention.gate, shape.recurrent.channels, raw, value, total_steps)) {
                encode_verify_nax_dense_q8_seg2(g, w->attention.qkv, w->attention.gate, s.residual.input, tape.projected, s.gdn.gate, shape.recurrent.channels, raw, value, total_steps);
                dispatches += verify_nax_q8_passes(g, total_steps);
            } else {
                encode_verify_nax_projection(g, w->attention.qkv, s.residual.input, tape.projected, shape.recurrent.channels, raw, total_steps);
                encode_verify_nax_projection(g, w->attention.gate, s.residual.input, s.gdn.gate, shape.recurrent.channels, value, total_steps);
                dispatches += verify_nax_projection_dispatches(g, w->attention.qkv, shape.recurrent.channels, raw, total_steps) +
                              verify_nax_projection_dispatches(g, w->attention.gate, shape.recurrent.channels, value, total_steps);
            }
            const bool gdn_qwen4_fused = verify_nax_gdn_qwen4_fused_supported(g, w->attention, shape.recurrent, total_steps, false);
            if (gdn_qwen4_fused) {
                if (g.verify_canonical() && total_steps > 8u) {
                    const uint32_t tail = total_steps - 8u;
                    g.verify_nax_gdn_gates_decay_bf16(w->attention.alpha.view, w->attention.beta.view,
                        slice_rows(s.residual.input, shape.recurrent.channels, 0, 8u),
                        w->attention.negative_rates, w->attention.dt_bias,
                        slice_rows(tape.decay, vh, 0, 8u),
                        slice_rows(tape.write_gate, vh, 0, 8u),
                        shape.recurrent.channels, vh, 8u);
                    g.verify_nax_gdn_gates_decay_bf16(w->attention.alpha.view, w->attention.beta.view,
                        slice_rows(s.residual.input, shape.recurrent.channels, 8u, tail),
                        w->attention.negative_rates, w->attention.dt_bias,
                        slice_rows(tape.decay, vh, 8u, tail),
                        slice_rows(tape.write_gate, vh, 8u, tail),
                        shape.recurrent.channels, vh, tail);
                    dispatches += 2ull;
                } else {
                    g.verify_nax_gdn_gates_decay_bf16(w->attention.alpha.view, w->attention.beta.view,
                        slice_rows(s.residual.input, shape.recurrent.channels, 0, total_steps),
                        w->attention.negative_rates, w->attention.dt_bias,
                        slice_rows(tape.decay, vh, 0, total_steps),
                        slice_rows(tape.write_gate, vh, 0, total_steps),
                        shape.recurrent.channels, vh, total_steps);
                    ++dispatches;
                }
                for (const auto& lane : lanes) {
                    const auto& r_pair = std::get<RecurrentPair>((*lane.layers)[i]);
                    const StateTile lane_tile{lane.lane_cap, lane.steps};
                    const auto proj_l = slice_rows(tape.projected, raw, lane.row_offset, lane.lane_cap);
                    const auto q_l = slice_rows(tape.query, qk, lane.row_offset, lane.lane_cap);
                    const auto k_l = slice_rows(tape.key, qk, lane.row_offset, lane.lane_cap);
                    const auto v_l = slice_rows(tape.value, value, lane.row_offset, lane.lane_cap);
                    const auto decay_l = slice_rows(tape.decay, vh, lane.row_offset, lane.lane_cap);
                    const auto wg_l = slice_rows(tape.write_gate, vh, lane.row_offset, lane.lane_cap);
                    const auto raw_out_l = slice_rows(s.gdn.raw, value, lane.row_offset, lane.lane_cap);
                    g.gdn_conv_silu_prepare_qwen4(r_pair.current.convolution, proj_l, w->attention.convolution,
                        r_pair.next.convolution, q_l, k_l, v_l, shape.recurrent, policy.recurrent, lane_tile);
                    g.gdn_delta_tile(r_pair.current.matrix, q_l, k_l, v_l, decay_l, wg_l,
                        r_pair.next.matrix, raw_out_l, vh, shape.recurrent.value_width, lane_tile);
                    dispatches += 2ull;
                }
            } else {
                const uint64_t core_single = verify_nax_gdn_core_dispatches(g, w->attention, shape.recurrent, total_steps, false);
                const uint64_t proj_in = verify_nax_dense_q8_seg2_supported(g, w->attention.qkv, w->attention.gate, shape.recurrent.channels, raw, value, total_steps)
                    ? verify_nax_q8_passes(g, total_steps)
                    : (verify_nax_projection_dispatches(g, w->attention.qkv, shape.recurrent.channels, raw, total_steps) +
                       verify_nax_projection_dispatches(g, w->attention.gate, shape.recurrent.channels, value, total_steps));
                const uint64_t proj_out = verify_nax_projection_dispatches(g, w->attention.output, value, shape.recurrent.channels, total_steps);
                const uint64_t gates_f32 = core_single - proj_in - proj_out - 5ull;
                auto gdn_s = bind_gdn_core_tape(s.gdn, tape);
                encode_verify_nax_gdn_f32_gates(g, w->attention, gdn_s, s.residual.input, shape.recurrent, policy.recurrent, total_steps);
                g.gdn_gates_verify_rows(gdn_s.alpha, gdn_s.beta, w->attention.negative_rates, w->attention.dt_bias,
                    tape.decay, tape.write_gate, vh, {v.capacity, total_steps});
                dispatches += gates_f32 + 1ull;
                for (const auto& lane : lanes) {
                    const auto& r_pair = std::get<RecurrentPair>((*lane.layers)[i]);
                    const StateTile lane_tile{lane.lane_cap, lane.steps};
                    g.gdn_convolution_tile(r_pair.current.convolution,
                        slice_rows(tape.projected, raw, lane.row_offset, lane.lane_cap),
                        w->attention.convolution, r_pair.next.convolution,
                        slice_rows(s.gdn.convolved, raw, lane.row_offset, lane.lane_cap),
                        raw, lane_tile);
                    ++dispatches;
                }
                g.gdn_silu_prepare_verify_rows(s.gdn.convolved, tape.query, tape.key, tape.value,
                    shape.recurrent, policy.recurrent, {v.capacity, total_steps});
                ++dispatches;
                for (const auto& lane : lanes) {
                    const auto& r_pair = std::get<RecurrentPair>((*lane.layers)[i]);
                    const StateTile lane_tile{lane.lane_cap, lane.steps};
                    g.gdn_delta_tile(r_pair.current.matrix,
                        slice_rows(tape.query, qk, lane.row_offset, lane.lane_cap),
                        slice_rows(tape.key, qk, lane.row_offset, lane.lane_cap),
                        slice_rows(tape.value, value, lane.row_offset, lane.lane_cap),
                        slice_rows(tape.decay, vh, lane.row_offset, lane.lane_cap),
                        slice_rows(tape.write_gate, vh, lane.row_offset, lane.lane_cap),
                        r_pair.next.matrix,
                        slice_rows(s.gdn.raw, value, lane.row_offset, lane.lane_cap),
                        vh, shape.recurrent.value_width, lane_tile);
                    ++dispatches;
                }
            }
            g.rms_sigmoid_gate(slice_rows(s.gdn.raw, value, 0, total_steps), w->attention.gains,
                slice_rows(s.gdn.gate, value, 0, total_steps), slice_rows(s.gdn.gated, value, 0, total_steps),
                shape.recurrent.value_width, policy.recurrent.rms_epsilon);
            ++dispatches;
            encode_verify_nax_projection(g, w->attention.output, s.gdn.gated, s.attention_output, value, shape.recurrent.channels, total_steps);
            dispatches += verify_nax_projection_dispatches(g, w->attention.output, value, shape.recurrent.channels, total_steps);
            encode_verify_nax_residual_write_read(g, w->ffn_read, s.residual, input, s.attention_output, s.residual.scales,
                s.intermediate_streams, shape.residual, total_steps, policy.recurrent.rms_epsilon);
            dispatches += verify_nax_residual_write_read_dispatches(g, w->ffn_read, shape.residual, total_steps);
            const bool fuse_mix_write = out_fuse.enabled &&
                verify_nax_fused_mixture_hc_write_rms_supported(g, w->ffn, shape.experts, out_fuse.next_gains, shape.residual, total_steps);
            encode_verify_nax_moe(g, w->ffn, s.moe, v.nax_moe, s.residual.input, s.ffn_output, shape.experts,
                policy.router, policy.normalize_selected, total_steps, fuse_mix_write);
            dispatches += verify_nax_moe_dispatches(g, w->ffn, shape.experts, total_steps) - (fuse_mix_write ? 1ull : 0ull);
            if (fuse_mix_write) {
                encode_verify_nax_mixture_residual_write_rms(g, s.moe, s.intermediate_streams, s.ffn_output, s.residual.scales,
                    out_fuse.next_gains, output, s.residual.normalized, shape.experts, shape.residual, total_steps, out_fuse.next_epsilon);
                ++dispatches;
            } else if (out_fuse.next_gains.owner != 0) {
                encode_verify_nax_residual_write_rms(g, s.intermediate_streams, s.ffn_output, s.residual.scales,
                    out_fuse.next_gains, output, s.residual.normalized, shape.residual, total_steps, out_fuse.next_epsilon);
                ++dispatches;
            } else {
                encode_verify_nax_residual_write(g, s.intermediate_streams, s.ffn_output, s.residual.scales, output, shape.residual, total_steps);
                dispatches += verify_nax_residual_write_dispatches(g, shape.residual, total_steps);
            }
            return dispatches;
        }
#if defined(TOKSPUR_PRIVATE_VERIFY_QSA_ROWS) && defined(TOKSPUR_PRIVATE_QSA_PREFILL) && defined(TOKSPUR_PRIVATE_GDN_CHUNK)
        const auto& aw = std::get<AttentionLayerWeights>(weights.layers[i]);
        const auto& qsa = shape.attention;
        require(v.qsa_rows_memory.config.mode == QsaVerifyRowsMode::core_and_q8 &&
            verify_nax_qsa_batch_supported(qsa), "grouped live verification requires NAX QSA batch mode");
        const auto& s = v.recurrent;
        const auto& ar = v.qsa_rows;
        const uint32_t c = qsa.channels, q = qsa.query_heads * qsa.head_width, k = qsa.kv_heads * qsa.head_width;
        const uint32_t iq = qsa.index_heads * qsa.index_width, ik = qsa.index_width, pairs = qsa.rotary_width / 2u;
        if (in_prenorm) {
            encode_verify_nax_residual_read_prenorm(g, aw.attention_read, s.residual, shape.residual, total_steps);
            dispatches += verify_nax_residual_read_dispatches(g, aw.attention_read, shape.residual, total_steps) - 1ull;
        } else {
            encode_verify_nax_residual_read(g, aw.attention_read, s.residual, input, shape.residual, total_steps, policy.attention.rms_epsilon);
            dispatches += verify_nax_residual_read_dispatches(g, aw.attention_read, shape.residual, total_steps);
        }
        if (verify_nax_dense_q8_seg3_supported(g, aw.attention.query_gate, aw.attention.key, aw.attention.value, c, 2 * q, k, k, total_steps)) {
            encode_verify_nax_dense_q8_seg3(g, aw.attention.query_gate, aw.attention.key, aw.attention.value,
                s.residual.input, ar.packed, ar.raw_key, ar.raw_value, c, 2 * q, k, k, total_steps);
            dispatches += verify_nax_q8_passes(g, total_steps);
        } else {
            encode_verify_nax_projection(g, aw.attention.query_gate, s.residual.input, ar.packed, c, 2 * q, total_steps);
            encode_verify_nax_projection(g, aw.attention.key, s.residual.input, ar.raw_key, c, k, total_steps);
            encode_verify_nax_projection(g, aw.attention.value, s.residual.input, ar.raw_value, c, k, total_steps);
            dispatches += verify_nax_projection_dispatches(g, aw.attention.query_gate, c, 2 * q, total_steps) +
                          verify_nax_projection_dispatches(g, aw.attention.key, c, k, total_steps) +
                          verify_nax_projection_dispatches(g, aw.attention.value, c, k, total_steps);
        }
        if (verify_nax_bf16_seg2_supported(g, aw.attention.index_query, aw.attention.index_key, c, iq, ik, total_steps)) {
            encode_verify_nax_bf16_seg2(g, aw.attention.index_query, aw.attention.index_key,
                s.residual.input, ar.raw_index_query, ar.raw_index_key, c, iq, ik, total_steps);
            dispatches += (g.verify_canonical() && total_steps > 8u) ? 2ull : 1ull;
        } else {
            encode_verify_nax_projection(g, aw.attention.index_query, s.residual.input, ar.raw_index_query, c, iq, total_steps);
            encode_verify_nax_projection(g, aw.attention.index_key, s.residual.input, ar.raw_index_key, c, ik, total_steps);
            dispatches += verify_nax_projection_dispatches(g, aw.attention.index_query, c, iq, total_steps) +
                          verify_nax_projection_dispatches(g, aw.attention.index_key, c, ik, total_steps);
        }
        const uint32_t block_cap = qsa_block_capacity(qsa), budget = qsa_block_budget(qsa);
        const uint32_t slots = ((block_cap + 511u) / 512u) * budget;
        const uint32_t eps_bits = std::bit_cast<uint32_t>(policy.attention.rms_epsilon);
        auto& live = *chunked->live;
        std::array<uint32_t, 4> root_holder{};
        std::array<uint32_t, 4> root_holder_end{};
        for (uint32_t r = 0; r < live.count; ++r) {
            if (r == lanes.front().root_slot) {
                root_holder[r] = lanes.front().slot;
                root_holder_end[r] = lanes.front().base;
            } else {
                root_holder[r] = r;
                root_holder_end[r] = r == live.active ? prefix : live.slots[r].prefix;
            }
        }
        for (size_t l_idx = 0; l_idx < lanes.size(); ++l_idx) {
            const auto& lane = lanes[l_idx];
            const auto& a_pair = std::get<AttentionPair>((*lane.layers)[i]);
            const uint32_t holder_slot = root_holder[lane.root_slot];
            const uint32_t holder_end = root_holder_end[lane.root_slot];
            const bool need_swap = holder_slot != lane.slot;
            const auto& holder_layers = holder_slot == live.active ? states : live.slots[holder_slot].state.layers;
            const auto& active_cache = std::get<AttentionPair>(holder_layers[i]).cache;
            if (need_swap) {
                dispatches += encode_grouped_qsa_tail_exchange(
                    i, active_cache, a_pair.cache, lane.cut, holder_end, lane.base);
            }
            const auto kv_append = active_cache.append(g, qsa, lane.base, lane.steps);
            const uint32_t first_pool = lane.base / 4u, max_blocks = (lane.base + lane.steps) / 4u;
            const uint32_t pool_count = max_blocks - first_pool;
            const auto packed_l = slice_rows(ar.packed, 2u * q, lane.row_offset, lane.steps);
            const auto raw_k_l = slice_rows(ar.raw_key, k, lane.row_offset, lane.steps);
            const auto raw_v_l = slice_rows(ar.raw_value, k, lane.row_offset, lane.steps);
            const auto raw_iq_l = slice_rows(ar.raw_index_query, iq, lane.row_offset, lane.steps);
            const auto raw_ik_l = slice_rows(ar.raw_index_key, ik, lane.row_offset, lane.steps);
            const auto rot_q_l = slice_rows(ar.rotary_query, q, 0, lane.steps);
            const auto gate_l = slice_rows(ar.gate, q, 0, lane.steps);
            const auto rot_iq_l = slice_rows(ar.rotary_index_query, iq, 0, lane.steps);
            const auto prefix_sums_l = slice_rows(v.prefix_sums[i], ik, lane.prefix_offset, std::max(1u, lane.steps - 1u));
            const bool fuse_qsa_prep = g.verify_m8_fused() && g.verify_hc_gdn_fused_enabled() &&
                lane.steps >= (g.verify_canonical() ? 1u : 2u) && lane.steps <= 16u && qsa.compression == 4u && ik >= 32u && ik <= 128u &&
                aw.attention.query_gains.bytes == uint64_t(qsa.head_width) * 4ull &&
                aw.attention.key_gains.bytes == uint64_t(qsa.head_width) * 4ull &&
                aw.attention.index_query_gains.bytes == uint64_t(ik) * 4ull &&
                aw.attention.index_key_gains.bytes == uint64_t(ik) * 4ull;
            if (fuse_qsa_prep) {
                const auto ik_slice = pool_count
                    ? g.slice(active_cache.index_keys, uint64_t(first_pool) * ik * 2, uint64_t(pool_count) * ik * 2)
                    : g.slice(active_cache.index_keys, 0, 2);
                g.verify_fused_qsa_prep_qwen4(
                    packed_l, raw_k_l, raw_v_l, raw_iq_l, raw_ik_l,
                    a_pair.current, aw.attention.frequencies,
                    aw.attention.query_gains, aw.attention.key_gains,
                    aw.attention.index_query_gains, aw.attention.index_key_gains,
                    rot_q_l, gate_l,
                    kv_append[0], kv_append[1],
                    rot_iq_l, prefix_sums_l, a_pair.next, ar.pooled, ik_slice,
                    qsa, policy.attention, lane.base, lane.steps);
                ++dispatches;
            } else {
                auto qpf = [&](QsaPrefillOp operation, std::initializer_list<GpuView> bufs, const QsaPrefillParams& qp) {
                    g.qsa_prefill_dispatch(operation, std::span<const GpuView>(bufs.begin(), bufs.size()), qp);
                    ++dispatches;
                };
                qpf(QsaPrefillOp::prep_query, {packed_l, aw.attention.query_gains, aw.attention.frequencies, rot_q_l, gate_l},
                    {lane.steps, qsa.query_heads, qsa.head_width, pairs, lane.base, uint32_t(policy.attention.packing), 2u * q, q, uint32_t(policy.attention.rotary_pairs), eps_bits});
                qpf(QsaPrefillOp::prep_kv, {raw_k_l, raw_v_l, aw.attention.key_gains, aw.attention.frequencies, kv_append[0], kv_append[1]},
                    {lane.steps, qsa.kv_heads, qsa.head_width, pairs, lane.base, k, k, k, uint32_t(policy.attention.rotary_pairs), eps_bits});
                qpf(QsaPrefillOp::prep_index_query, {raw_iq_l, aw.attention.index_query_gains, aw.attention.frequencies, rot_iq_l},
                    {lane.steps, qsa.index_heads, ik, pairs, lane.base, iq, iq, uint32_t(policy.attention.rotary_pairs), eps_bits});
                qpf(QsaPrefillOp::verify_index_pool, {raw_ik_l, a_pair.current, ar.pooled, prefix_sums_l, a_pair.next},
                    {lane.steps, ik, lane.base, ik, ik, pool_count, 4u});
                if (pool_count) {
                    g.rms_rows({g.slice(ar.pooled, 0, uint64_t(pool_count) * ik * 4), pool_count, ik, uint64_t(ik) * 4},
                        aw.attention.index_key_gains, {g.slice(ar.normalized_index_key, 0, uint64_t(pool_count) * ik * 4), pool_count, ik, uint64_t(ik) * 4},
                        ik, policy.attention.rms_epsilon, true);
                    ++dispatches;
                    qpf(QsaPrefillOp::rope_rows, {ar.normalized_index_key, aw.attention.frequencies, ar.rotary_index_key},
                        {pool_count, 1u, ik, pairs, first_pool * 4u, 4u, ik, ik, uint32_t(policy.attention.rotary_pairs)});
                    qpf(QsaPrefillOp::store_bf16,
                        {ar.rotary_index_key, g.slice(active_cache.index_keys, uint64_t(first_pool) * ik * 2, uint64_t(pool_count) * ik * 2)},
                        {pool_count, ik, ik, ik});
                }
            }
            if (max_blocks > budget) {
                auto qpf = [&](QsaPrefillOp operation, std::initializer_list<GpuView> bufs, const QsaPrefillParams& qp) {
                    g.qsa_prefill_dispatch(operation, std::span<const GpuView>(bufs.begin(), bufs.size()), qp);
                    ++dispatches;
                };
                qpf(QsaPrefillOp::index_scores, {rot_iq_l, active_cache.index_keys, ar.scores},
                    {lane.steps, lane.base, qsa.index_heads, ik, block_cap, iq, budget});
                qpf(QsaPrefillOp::select_sort, {ar.scores, ar.selection.scores_a, ar.selection.ids_a},
                    {lane.steps, lane.base, block_cap, slots, budget});
                GpuView in_scores = ar.selection.scores_a, in_ids = ar.selection.ids_a;
                GpuView out_scores = ar.selection.scores_b, out_ids = ar.selection.ids_b;
                for (uint32_t span = 512u; span < max_blocks; span *= 2u) {
                    qpf(QsaPrefillOp::select_merge, {in_scores, in_ids, out_scores, out_ids},
                        {lane.steps, lane.base, slots, budget, span});
                    std::swap(in_scores, out_scores);
                    std::swap(in_ids, out_ids);
                }
                qpf(QsaPrefillOp::select_ids, {in_ids, ar.selected_ids},
                    {lane.steps, lane.base, slots, budget, budget});
            }
            active_cache.publish(g, qsa, lane.base, lane.steps);
            dispatches += qsa.compact_kv;
            const auto attn_l = slice_rows(ar.attention, q, 0, lane.steps);
            const auto gated_l = slice_rows(ar.gated, q, lane.row_offset, lane.steps);
            if (g.verify_nax_qsa_attention_supported(qsa, lane.base)) {
                const bool qsa_gate_fused = qsa_verify_attention_splits(lane.base, qsa, g.verify_canonical()) > 1u;
                g.nax_qsa_attention(
                    rot_q_l, active_cache.keys, active_cache.values,
                    g.slice(ar.selected_ids, 0, uint64_t(lane.steps) * budget * 4),
                    qsa_gate_fused ? gated_l : attn_l,
                    lane.base, lane.steps, qsa, budget,
                    qsa_gate_fused ? gate_l : GpuView{});
                dispatches += qsa_nax_attention_dispatches(lane.base, lane.steps, qsa, true, g.verify_canonical());
                if (!qsa_gate_fused) {
                    g.multiply(attn_l, gate_l, gated_l, true);
                    ++dispatches;
                }
            } else {
                g.sparse_attention_rows_chronological(ar.rotary_query, active_cache.keys, active_cache.values,
                    ar.selected_ids, ar.attention, v.qsa_scores, v.qsa_factors, lane.base, lane.steps, qsa);
                const uint64_t tiles = (lane.steps + qsa_verify_rows_capacity - 1u) / qsa_verify_rows_capacity;
                dispatches += (
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
                    (g.qsa_sparse_enabled() || g.qwen4_dflash2_verify()) ? tiles :
#endif
                    3ull * tiles);
                g.multiply(attn_l, gate_l, gated_l, true);
                ++dispatches;
            }
            if (need_swap) {
                dispatches += encode_grouped_qsa_tail_exchange(
                    i, active_cache, a_pair.cache, lane.cut, lane.base + lane.steps, holder_end);
            } else {
                root_holder_end[lane.root_slot] = lane.base + lane.steps;
            }
        }
        encode_verify_nax_projection(g, aw.attention.output, ar.gated, s.attention_output, q, c, total_steps);
        dispatches += verify_nax_projection_dispatches(g, aw.attention.output, q, c, total_steps);
        encode_verify_nax_residual_write_read(g, aw.ffn_read, s.residual, input, s.attention_output, s.residual.scales,
            s.intermediate_streams, shape.residual, total_steps, policy.attention.rms_epsilon);
        dispatches += verify_nax_residual_write_read_dispatches(g, aw.ffn_read, shape.residual, total_steps);
        const bool fuse_mix_write = out_fuse.enabled &&
            verify_nax_fused_mixture_hc_write_rms_supported(g, aw.ffn, shape.experts, out_fuse.next_gains, shape.residual, total_steps);
        encode_verify_nax_moe(g, aw.ffn, s.moe, v.nax_moe, s.residual.input, s.ffn_output, shape.experts,
            policy.router, policy.normalize_selected, total_steps, fuse_mix_write);
        dispatches += verify_nax_moe_dispatches(g, aw.ffn, shape.experts, total_steps) - (fuse_mix_write ? 1ull : 0ull);
        if (fuse_mix_write) {
            encode_verify_nax_mixture_residual_write_rms(g, s.moe, s.intermediate_streams, s.ffn_output, s.residual.scales,
                out_fuse.next_gains, output, s.residual.normalized, shape.experts, shape.residual, total_steps, out_fuse.next_epsilon);
            ++dispatches;
        } else if (out_fuse.next_gains.owner != 0) {
            encode_verify_nax_residual_write_rms(g, s.intermediate_streams, s.ffn_output, s.residual.scales,
                out_fuse.next_gains, output, s.residual.normalized, shape.residual, total_steps, out_fuse.next_epsilon);
            ++dispatches;
        } else {
            encode_verify_nax_residual_write(g, s.intermediate_streams, s.ffn_output, s.residual.scales, output, shape.residual, total_steps);
            dispatches += verify_nax_residual_write_dispatches(g, shape.residual, total_steps);
        }
        return dispatches;
#endif
#endif
        throw FormatError("grouped live verification is unavailable in this build configuration");
    }
#endif
    void encode_verification8_layer(size_t i, uint32_t steps) {
        TOKSPUR_OPERATOR_CONTEXT(g,"verification_layer",int32_t(i),prefix,steps);
        auto& v = *verification8;
        auto input = i % 2 ? v.second : v.streams;
        const auto output = i % 2 ? v.streams : v.second;
        const auto width = uint64_t(shape.residual.branches) * shape.residual.channels;
        if (i == shape.memory_layer) {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (g.verify_nax_active() && verify_nax_ple_supported(g, weights.memory, v.recurrent, shape.memory)) {
                encode_verify_nax_ple(g, weights.memory, p, v.recurrent, v.embeddings, input,
                    current_memory, v.prefix_memory, next_memory, v.memory_streams,
                    shape.memory, steps, policy.attention.rms_epsilon);
            } else
#endif
            {
                auto previous = current_memory;
                for (uint32_t t = 0; t < steps; ++t) {
                    const auto next = t + 1 == steps ? next_memory : known_row(v.prefix_memory, current_memory.bytes / 4, t);
                    encode_ple(g, weights.memory, p, known_row(v.embeddings, shape.memory.embedding, t),
                        known_row(input, width, t), previous, next, known_row(v.memory_streams, width, t),
                        shape.memory, policy.attention.rms_epsilon);
                    previous = next;
                }
            }
            input = v.memory_streams;
        }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        const bool in_prenorm = g.verify_nax_active() && i > 0 && verify8_boundary_fusion(i - 1, steps).enabled;
        const auto out_fuse = g.verify_nax_active() ? verify8_boundary_fusion(i, steps) : Verify8BoundaryFusion{};
#endif
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& state = std::get<RecurrentPair>(states[i]);
            auto scratch = v.recurrent; scratch.gdn = bind_gdn_core_tape(scratch.gdn, v.tapes[i]);
            scratch.mixed_tap = mixed_attention_tap(i, steps, false);
            const auto encode_tile = [&] {
                encode_recurrent_layer_tile(g, *w, scratch, state.current, state.next, input, output,
                    {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router,
                    policy.normalize_selected, {v.capacity, steps}, residual_reuse
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
                    , nullptr, false
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
                    , g.verify_nax_active() ? &v.nax_moe : nullptr,
                    in_prenorm, out_fuse.next_gains, out_fuse.next_epsilon
#endif
                    );
            };
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
            if (g.gdn_route_attribution_enabled()) {
                encode_gdn_route_attribution(state, g.slice(input, 0, uint64_t(steps) * width * 4), steps,
                    g.slice(v.recurrent.residual.input, 0, uint64_t(steps) * shape.experts.channels * 4),
                    g.slice(v.recurrent.moe.logits, 0, uint64_t(steps) * shape.experts.experts * 4),
                    g.slice(v.recurrent.moe.indices, 0, uint64_t(steps) * shape.experts.selected * 4),
                    g.slice(v.recurrent.moe.weights, 0, uint64_t(steps) * shape.experts.selected * 4), encode_tile);
                return;
            }
#endif
            encode_tile();
        } else {
            const auto& state = std::get<AttentionPair>(states[i]);
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
            if (v.qsa_rows_memory.config.mode != QsaVerifyRowsMode::off) {
                const AttentionTileScratch scratch{{v.recurrent.residual, v.qsa_rows, v.recurrent.moe,
                    v.recurrent.intermediate_streams, v.recurrent.attention_output, v.recurrent.ffn_output},
                    v.prefix_sums[i], v.qsa_scores, v.qsa_factors};
                const auto encode_tile = [&] {
                    const auto attn_mode = v.qsa_rows_memory.config.mode == QsaVerifyRowsMode::core_only
                        ? AttentionTileMode::core_only : AttentionTileMode::core_and_q8;
                    encode_attention_layer_tile(g, std::get<AttentionLayerWeights>(weights.layers[i]), scratch,
                        state.cache, state.current, state.next, input, output, prefix, steps,
                        {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router,
                        policy.normalize_selected, attn_mode, AttentionTileHcMode::combined
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
                        , (g.verify_nax_active() && attn_mode == AttentionTileMode::core_and_q8) ? &v.nax_moe : nullptr,
                        in_prenorm, out_fuse.next_gains, out_fuse.next_epsilon
#endif
                        );
                };
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
                if (g.qsa_route_attribution_enabled()) {
                    encode_qsa_route_attribution(state, g.slice(input, 0, uint64_t(steps) * width * 4), steps,
                        g.slice(v.recurrent.residual.input, 0, uint64_t(steps) * shape.experts.channels * 4),
                        g.slice(v.recurrent.moe.logits, 0, uint64_t(steps) * shape.experts.experts * 4),
                        g.slice(v.recurrent.moe.indices, 0, uint64_t(steps) * shape.experts.selected * 4),
                        g.slice(v.recurrent.moe.weights, 0, uint64_t(steps) * shape.experts.selected * 4), encode_tile);
                    return;
                }
#endif
                encode_tile();
                return;
            }
#endif
            auto previous = state.current;
            for (uint32_t t = 0; t < steps; ++t) {
                const auto next = t + 1 == steps ? state.next : known_row(v.prefix_sums[i], shape.attention.index_width, t);
                encode_attention_layer(g, std::get<AttentionLayerWeights>(weights.layers[i]), a, state.cache,
                    previous, next, known_row(input, width, t), known_row(output, width, t), prefix + t,
                    {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router, policy.normalize_selected
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
                    , t
#endif
                    );
                previous = next;
            }
        }
    }
#endif
    GpuView layer_input(size_t i) const { return i % 2 ? second_streams : token_streams; }
    GpuView layer_output(size_t i) const { return i % 2 ? token_streams : second_streams; }
    void encode_layer(size_t i, bool reverse = false, const MaskedLane* pad = nullptr) {
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        g.set_carrier_diagnostic_layer(uint32_t(i));
#endif
        TOKSPUR_OPERATOR_CONTEXT(g,"ordinary_layer",int32_t(i),prefix,1);
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
        g.set_task4_profile_tag({Task4ProfilePhase::decode_layer, int32_t(i), prefix, 1});
#endif
        auto input = pad ? pad->streams[i % 2] : layer_input(i);
        const auto output = pad ? pad->streams[(i + 1) % 2] : layer_output(i);
        if (i == shape.memory_layer) {
            encode_ple(g, weights.memory, p, pad ? pad->embedding : embedding, input, reverse ? next_memory : current_memory,
                reverse ? current_memory : next_memory, memory_streams, shape.memory, policy.attention.rms_epsilon);
            input = memory_streams;
        }
        if (const auto* w = std::get_if<RecurrentWeights>(&weights.layers[i])) {
            const auto& state = std::get<RecurrentPair>(states[i]);
            const auto encode_single = [&] {
                single_recurrent.mixed_tap = pad ? GpuRowsF32{} : mixed_attention_tap(i, 1, false);
                encode_recurrent_layer(g, *w, single_recurrent, reverse ? state.next : state.current, reverse ? state.current : state.next,
                    input, output, {shape.residual, shape.recurrent, shape.experts}, policy.recurrent, policy.router, policy.normalize_selected);
            };
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
            if (g.gdn_route_attribution_enabled()) {
                require(!reverse, "GDN route attribution cannot use static reversed bindings");
                encode_gdn_route_attribution(state, input, 1, r.residual.input, r.moe.logits, r.moe.indices, r.moe.weights, encode_single);
                return;
            }
#endif
            encode_single();
        } else {
            require(!reverse, "sparse attention cannot use static reversed bindings");
            const auto& state = std::get<AttentionPair>(states[i]);
            const auto encode_single = [&] {
                encode_attention_layer(g, std::get<AttentionLayerWeights>(weights.layers[i]), single_attention, state.cache, state.current, state.next,
                    input, output, prefix, {shape.residual, shape.attention, shape.experts}, policy.attention, policy.router, policy.normalize_selected);
            };
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
            if (g.qsa_route_attribution_enabled()) {
                encode_qsa_route_attribution(state, input, 1, a.residual.input, a.moe.logits, a.moe.indices, a.moe.weights, encode_single);
                return;
            }
#endif
            encode_single();
        }
    }
    void prepare_replay() {
        // One-time immutable command preparation. Chunk a longer generic run if
        // necessary to retain the graph's 1024-command cap; the 48-layer target
        // has twelve three-layer runs, with 143/135 commands at split16/block3.
        try {
            for (size_t i = 0; i < weights.layers.size();) {
                if (!std::holds_alternative<RecurrentWeights>(weights.layers[i])) { ++i; continue; }
                const auto begin = i; uint64_t count = 0;
                while (i < weights.layers.size() && std::holds_alternative<RecurrentWeights>(weights.layers[i])) {
                    const auto extra = layer_dispatches(i, prefix) + (i == shape.memory_layer ? ple_dispatches() : 0);
                    require(extra && extra <= 1024, "recurrent layer exceeds static command capacity");
                    if (count && extra > 1024 - count) break;
                    count += extra; ++i;
                }
                RecurrentRun run{begin, i, uint32_t(count), {}};
                for (uint32_t orientation = 0; orientation < 2; ++orientation) {
                    g.begin_capture(run.dispatches);
                    for (size_t layer = begin; layer < i; ++layer) encode_layer(layer, bool(orientation));
                    const auto capture = g.finish_capture();
                    // reserve() above makes publication nonallocating after the
                    // graph publishes a capture handle, including partial failure.
                    captures.push_back(capture); run.captures[orientation] = capture;
                }
                runs.push_back(run);
            }
        } catch (...) { try { g.abort(); } catch (const FormatError&) {} throw; }
    }
    uint32_t physical_orientation() const {
        // reset() swaps physical buffers even at position zero. Prefix parity
        // is therefore not a binding identity and must never select a capture.
        for (uint32_t i = 0; i < memory_orientations.size(); ++i)
            if (same_view(current_memory, memory_orientations[i]) && same_view(next_memory, memory_orientations[i ^ 1])) return i;
        throw FormatError("accepted physical stack orientation is invalid");
    }
};
TextStack::TextStack(MetalGraph& g, StackWeights w, StackShape s, StackPolicy p, NgramSpec n, StackExecution execution, uint32_t known_token_capacity, bool known_residual_reuse)
    : impl_(std::make_unique<Impl>(g, std::move(w), s, p, std::move(n), execution, known_token_capacity, known_residual_reuse)) {}
TextStack::~TextStack() = default;
uint32_t TextStack::position() const { impl_->check_thread(); return impl_->prefix; }
StackExecution TextStack::execution() const { impl_->check_thread(); return impl_->execution; }
bool TextStack::replay_prepared() const { impl_->check_thread(); return impl_->replay_prepared; }
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
uint64_t TextStack::prefill_point_bytes() const {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->mode == GdnChunkMode::fused && !p.chunked->legacy_order &&
            p.shape.recurrent.value_width == 128 && p.shape.memory.kernel > 1 &&
            p.shape.memory.dilation, "prefill point requires 128-wide fused chunked input");
    return checked_add(p.checkpoint_payload_bytes(), p.final_hc_tap ? uint64_t(p.final_hc_tap->width) * 4 : 0);
}

void TextStack::prepare_prefill_point(uint64_t budget) {
    auto& p = *impl_;
    const auto bytes = prefill_point_bytes();
    ChunkedPrefillStore::PrefillPoint point;
    require(!p.chunked->point.state.owner && !p.prefix && !p.pending_verification && bytes <= budget &&
            p.states.size() <= 128, "prefill point requires an empty stack and a sufficient budget");
    // Pack the same recurrence and unfinished index pools as ordinary P2
    // recovery. Only the optional final HC row follows that packed payload.
    const auto before = p.g.memory().live_bytes;
    const auto block = p.g.zeros(bytes, "interior prefill checkpoint");
    struct Release {
        MetalGraph& graph;
        GpuView view;
        ~Release() { if (view.owner) graph.release(view); }
    } rollback{p.g, block};
    const auto charged = p.g.memory().live_bytes - before;
    require(charged <= budget, "actual prefill checkpoint allocation exceeds budget");
    p.bind_prefill_point(point, block);
    const auto total = checked_add(p.chunked->charged, charged);
    p.chunked->owned.push_back(block);
    rollback.view = {};
    p.chunked->charged = total;
    p.chunked->point = std::move(point);
}

#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
TextStack::LivePageLayout TextStack::live_page_layout(QsaShape shape, uint32_t rows) {
    require(rows && rows <= live_page_capacity(shape.capacity) && shape.compression && !shape.compact_kv,
            "invalid live document page geometry");
    const auto kv = checked_mul(checked_mul(rows, shape.kv_heads), uint64_t(shape.head_width) * 2);
    const auto index = checked_mul(rows / shape.compression, uint64_t(shape.index_width) * 2);
    return {kv, index, checked_add(checked_mul(kv, 2), index)};
}

uint64_t TextStack::live_lane_bytes(uint32_t count, uint32_t extra_cuts) const {
    return impl_->plan_live_lanes(count, extra_cuts).total;
}

uint64_t TextStack::prepare_live_lanes(uint32_t count, uint64_t budget, uint32_t extra_cuts) {
    auto& p = *impl_;
    const auto plan = p.plan_live_lanes(count, extra_cuts);
    require(!p.chunked->live && !p.prefix && p.chunked->point.empty(),
            "live lane preparation requires an empty stack");
    const auto before = p.g.memory();
    require(std::max({plan.bank_bytes, plan.snapshot_bytes, plan.latest_bytes}) <= before.max_buffer_bytes &&
            live_group_bank_fits(plan.total - plan.host_bytes, plan.host_bytes, budget, before.live_bytes, before.budget),
            "live target lanes exceed budget");
    // Keep all allocations private until even the last slot has passed the
    // actual Metal charge check. A refusal leaves lane zero untouched.
    using Lanes = ChunkedPrefillStore::LiveLanes;
    auto live = std::make_unique<Lanes>(p.g, count);
    live->page.state = p.g.zeros(plan.snapshot_bytes, "live document checkpoint and KV");
    live->latest_bank = p.g.zeros(plan.latest_bytes, "live decode checkpoints");
    const auto payload = p.checkpoint_payload_bytes();
    for (uint32_t i = 0; i < count; ++i)
        live->slots[i].latest.state = p.g.slice(live->latest_bank, checked_mul(i, payload), payload);
    for (uint32_t i = 0; i < extra_cuts; ++i)
        live->slots[i].earlier.state = p.g.slice(live->latest_bank, checked_mul(i + count, payload), payload);
    uint64_t host = sizeof(Lanes);
    for (uint32_t i = 1; i < count; ++i) {
        auto& slot = live->slots[i];
        auto& bank = live->banks[i - 1];
        slot.history = empty_ngram_history(p.spec);
        slot.state.layers.reserve(p.states.size());
        bank = p.g.zeros(plan.bank_bytes, "live target state, KV and prompt point");
        require(p.layout_agent(p.shape.attention.capacity, bank, slot.state) == plan.point_offset,
                "live lane layout changed during preparation");
        p.bind_prefill_point(slot.point, p.g.slice(bank, plan.point_offset, plan.point_bytes));
        host = checked_add(host, checked_mul(slot.state.layers.capacity(), sizeof(LayerState)));
        host = checked_add(host, checked_mul(slot.point.layers.capacity(), sizeof(std::array<GpuView, 2>)));
        require(checked_add(host, p.g.memory().live_bytes - before.live_bytes) <= budget,
                "actual live target lane charge exceeds budget");
    }
    const auto charged = checked_add(host, p.g.memory().live_bytes - before.live_bytes);
    p.g.prepare_live_write_spans();
    p.chunked->live = std::move(live);
    return charged;
}

uint64_t TextStack::select_live_lane(uint32_t slot, bool suspend_generation) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && slot < p.chunked->live->count && !p.chunked->point.capturing,
            "invalid or busy live target lane");
    auto& live = *p.chunked->live;
    if (live.active == slot) return 0;
    const auto copied = p.bind_live_tail();
    // Direct execution binds views afresh. No captured command references
    // these buffers, and the accepted and candidate orientations move together.
    const auto exchange = [&](ChunkedPrefillStore::LiveLanes::Slot& lane) noexcept {
        using std::swap;
        swap(p.states, lane.state.layers);
        swap(p.current_memory, lane.state.memory);
        swap(p.next_memory, lane.state.next_memory);
        swap(p.history, lane.history);
        swap(p.prefix, lane.prefix);
        swap(p.chunked->point, lane.point);
    };
    exchange(live.slots[live.active]);
    exchange(live.slots[slot]);
    live.slots[live.active].suspended = suspend_generation || live.staging();
    live.slots[slot].suspended = false;
    live.active = slot;
    p.invalidate_output_taps();
    return checked_add(copied, p.bind_live_tail());
}

std::optional<StackResult> TextStack::step_live_suffix(std::span<const uint32_t> tokens,
        std::span<const float> rows, std::span<const float> memory, uint32_t groups, uint32_t marker) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const bool fresh = !p.prefix && fresh_turns::eligible(p.weights.layers.size(), tokens.size(), groups);
    require(p.chunked && p.chunked->live && ((groups >= 2 && groups <= 6 && tokens.size() <= 32) || fresh) && groups <= p.weights.layers.size() &&
            marker && marker < tokens.size() && tokens.size() <= p.chunked->gdn.capacity,
            "invalid live suffix geometry");
    auto& live = *p.chunked->live;
    auto& point = p.chunked->point;
    const auto& work = live.suffix;
    const auto& child = live.slots[live.active].state;
    require(tokens.size() <= work.tokens.size() && point.state.owner && point.empty() &&
            bool(point.hc.owner) == bool(p.final_hc_tap) &&
            (fresh ? !child.borrowed_epoch && !child.family.borrowers :
             child.borrowed_epoch && live.slots[child.parent].state.family.root.rows == p.prefix),
            "invalid live packet ownership");
    if (work.steps) {
        require(live.staging() && work.epoch == child.borrowed_epoch && work.base == p.prefix &&
                work.groups == groups && marker == work.marker && work.steps == tokens.size() &&
                std::equal(tokens.begin(), tokens.end(), work.tokens.begin()) && rows.empty() && memory.empty(),
                "live suffix resume does not match the paused packet");
    }
    struct Disarm {
        uint32_t& rows;
        ~Disarm() { rows = 0; }
    } guard{point.capturing};
    point.capturing = marker;
    return step_known_range(tokens, rows, memory, true, nullptr, groups);
}

uint64_t TextStack::release_live_lane() {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->live, "release requires a live lane");
    return reset_state();
}

uint32_t TextStack::live_prompt_children(uint32_t slot) const {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->live && slot < p.chunked->live->count, "invalid live root slot");
    return std::popcount(p.chunked->live->slots[slot].state.family.borrowers);
}

uint32_t TextStack::active_live_lane() const {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->live, "live lanes are not prepared");
    return p.chunked->live->active;
}

uint32_t TextStack::live_lane_position(uint32_t slot) const {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->live && slot < p.chunked->live->count, "invalid live target slot");
    const auto& live = *p.chunked->live;
    return slot == live.active ? p.prefix : live.slots[slot].prefix;
}

NgramHistory TextStack::live_lane_committed_history(uint32_t slot) const {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && p.chunked->live && slot < p.chunked->live->count, "invalid live target slot");
    const auto& live = *p.chunked->live;
    return slot == live.active ? p.history : live.slots[slot].history;
}

#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2)
std::array<StackVerificationLookup, 8> TextStack::sampled_verification8_live_lookups(
        uint32_t slot, std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && slot < p.chunked->live->count, "invalid live target slot");
    const uint32_t slot_prefix = live_lane_position(slot);
    require(p.sampled_verification_prepared && !tokens.empty() && tokens.size() <= 8 &&
        slot_prefix <= p.shape.attention.capacity && tokens.size() <= p.shape.attention.capacity - slot_prefix,
        "sampled live verification8 requires one to eight inputs within context");
    std::array<StackVerificationLookup, 8> out{};
    auto history = live_lane_committed_history(slot);
    for (size_t t = 0; t < tokens.size(); ++t) {
        history = ngram_step(p.spec, p.policy.ngram, history, tokens[t], p.verification8->lookup_rows[t]);
        out[t] = {history, p.verification8->lookup_rows[t]};
    }
    return out;
}

StackLiveGroupedVerifyResult TextStack::verify_sampled8_live_group(
        std::span<const StackLiveGroupedVerifyInput> inputs,
        StackVerificationCancellation cancellation, uint32_t row_limit) {
    const auto started = std::chrono::steady_clock::now();
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && (!p.chunked->live->suffix.steps ||
        (p.chunked->live->suffix.groups > 6 && !p.chunked->live->staging())) && !p.chunked->point.capturing,
        "grouped live verification requires idle prepared live lanes without paused suffix");
    auto& live = *p.chunked->live;
    const bool has_verify_tap = bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        || bool(p.dflash_tap)
#endif
        ;
    require(has_verify_tap && p.sampled_verification_prepared && !p.checkpoints,
        "grouped live verification requires prepared sampled verification8 and output tap");
    auto& v = *p.verification8;
    LiveGroupAdmission admission{};
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    require(p.g.verify_nax(), "grouped live verification requires active verify NAX capability");
    admission = {true, true, p.g.verify_nax_m8(),
        p.g.verify_canonical() && p.g.target_m8_split_digest().empty() && live_group_gdn_supported(p.g), true};
#else
    throw FormatError("grouped live verification requires verify NAX build");
#endif
    const auto admitted = live_group_policy({row_limit, 4}, false, admission, v.capacity);
    const auto layout = live_group_layout(inputs, live.count, live.active, {admitted.rows, admitted.rows});
    require(layout && layout->total_steps <= v.lookup_rows.size(),
        "grouped live verification requires 2..4 distinct slots, active first, with 2..8 rows each within grouped scratch");
    const uint32_t channels = p.shape.residual.channels, vocabulary = p.shape.vocabulary;
    const uint64_t width = uint64_t(p.shape.residual.branches) * channels;
    const uint32_t emb_width = p.shape.memory.embedding;

    std::array<Impl::GroupedVerifyLaneContext, 4> ctxs{};
    std::array<std::array<NgramHistory, live_group_lane_limit>, 4> next_histories{};
    const uint32_t total_steps = layout->total_steps;
    for (size_t l = 0; l < inputs.size(); ++l) {
        const auto& in = inputs[l];
        const auto& lane = layout->lanes[l];
        const uint32_t steps_l = lane.steps;
        auto& ctx = ctxs[l];
        ctx.slot = in.slot;
        ctx.steps = steps_l;
        ctx.lane_cap = live_group_tile_capacity(steps_l);
        ctx.row_offset = lane.row_offset;
        ctx.prefix_offset = lane.prefix_offset;
        if (in.slot == live.active) {
            ctx.layers = &p.states;
            ctx.current_memory = &p.current_memory;
            ctx.next_memory = &p.next_memory;
            ctx.history = &p.history;
            ctx.prefix = &p.prefix;
            require(!p.chunked->point.capturing, "active live slot is capturing a prefill point");
        } else {
            auto& sl = live.slots[in.slot];
            ctx.layers = &sl.state.layers;
            ctx.current_memory = &sl.state.memory;
            ctx.next_memory = &sl.state.next_memory;
            ctx.history = &sl.history;
            ctx.prefix = &sl.prefix;
            require(!sl.point.capturing, "inactive live slot is capturing a prefill point");
        }
        ctx.base = *ctx.prefix;
        const auto& sl_meta = live.slots[in.slot].state;
        require(!live.suffix.steps || (in.slot != live.suffix.slot && !sl_meta.borrowed_epoch && !sl_meta.family.borrowers),
            "group during fresh packet requires separate peer banks");
        if (sl_meta.borrowed_epoch) {
            const auto& family = live.slots[sl_meta.parent].state.family;
            require(family.owns(in.slot, sl_meta.borrowed_epoch), "stale borrowed live branch in grouped verify");
            ctx.borrows_root = true;
            ctx.root_slot = sl_meta.parent;
            ctx.cut = family.root.rows;
        } else {
            ctx.borrows_root = false;
            ctx.root_slot = in.slot;
            ctx.cut = sl_meta.family.borrowers ? sl_meta.family.root.rows : 0u;
        }
        require(in.committed_prefix == ctx.base && in.selector.choose,
            "grouped live verification requires matching committed prefix and selector on every lane");
        require(ctx.base <= p.shape.attention.capacity && steps_l <= p.shape.attention.capacity - ctx.base,
            "grouped live verification lane exceeds attention context capacity");
        require(in.token_rows.size() == uint64_t(steps_l) * channels &&
            in.memory_rows.size() == uint64_t(steps_l) * emb_width,
            "grouped live verification flattened input shape mismatch");
        require_all_finite(in.token_rows, "nonfinite grouped sampled token embedding");
        require_all_finite(in.memory_rows, "nonfinite grouped sampled lookup embedding");

        auto hist = *ctx.history;
        for (uint32_t t = 0; t < steps_l; ++t) {
            require(in.tokens[t] < vocabulary, "grouped verification token outside vocabulary");
            hist = ngram_step(p.spec, p.policy.ngram, hist, in.tokens[t], v.lookup_rows[lane.row_offset + t]);
            next_histories[l][t] = hist;
        }
    }

    StackLiveGroupedVerifyResult result;
    result.total_steps = total_steps;
    result.lane_count = uint32_t(inputs.size());
    for (size_t l = 0; l < inputs.size(); ++l) {
        auto& lr = result.lanes[l];
        lr.slot = ctxs[l].slot;
        lr.position = ctxs[l].base;
        lr.row_offset = ctxs[l].row_offset;
        lr.evaluated_count = ctxs[l].steps;
        lr.evaluated.position = ctxs[l].base;
        lr.evaluated.count = ctxs[l].steps;
        lr.evaluated.residual_width = uint32_t(width);
        lr.evaluated.vocabulary = vocabulary;
    }

    p.pending_verification = true;
    struct Pending { bool& value; ~Pending() { value = false; } } pending{p.pending_verification};
    const auto poll = [&] {
        require(!cancellation.requested || !cancellation.requested(cancellation.context),
            "grouped sampled verification cancelled before publication");
        p.check_verification8_policy();
    };

    try {
        poll();
        std::vector<float> combined_memory(uint64_t(total_steps) * emb_width);
        for (size_t l = 0; l < inputs.size(); ++l) {
            const auto& in = inputs[l];
            const uint32_t off = ctxs[l].row_offset, steps_l = ctxs[l].steps;
            for (uint32_t t = 0; t < steps_l; ++t) {
                for (uint32_t b = 0; b < p.shape.residual.branches; ++b) {
                    std::copy_n(in.token_rows.begin() + uint64_t(t) * channels, channels,
                        v.host_streams.begin() + uint64_t(off + t) * width + uint64_t(b) * channels);
                }
            }
            std::copy(in.memory_rows.begin(), in.memory_rows.end(),
                combined_memory.begin() + uint64_t(off) * emb_width);
        }

        p.invalidate_aliased_final_hc(v.streams, v.second);
        const uint64_t stream_floats = uint64_t(total_steps) * width;
        p.g.write(p.g.slice(v.streams, 0, stream_floats * sizeof(float)),
            std::as_bytes(std::span(v.host_streams).first(stream_floats)));
        p.g.write(p.g.slice(v.embeddings, 0, uint64_t(combined_memory.size()) * sizeof(float)),
            std::as_bytes(std::span(combined_memory)));

        const auto allocations = p.g.memory().allocations;
        bool any_topk = false;
        for (const auto& in : inputs) {
            if (p.sampled_logit_topk && in.selector.allow_topk) any_topk = true;
        }
#ifdef TOKSPUR_PRIVATE_MTP_DISPATCH_PROFILE
        p.g.set_mtp_profile_phase(MtpProfilePhase::verification);
#endif
        const auto streams = p.weights.layers.size() % 2 ? v.second : v.streams;
        const bool staged_verification = channels == qwen4_geometry.channels ||
            channels == flash_next_geometry.channels;
        const auto active_ctx_span = std::span<const Impl::GroupedVerifyLaneContext>(ctxs).first(inputs.size());
        uint64_t expected_dispatches = 0;
        {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            VerifyNaxScopeGuard scope_guard(p.g, true, true);
#endif
            p.g.begin();
            live.use_suspended_banks(layout->slot_mask);
            for (size_t i = 0; i < p.weights.layers.size(); ++i) {
                expected_dispatches += p.encode_grouped_verification8_layer(i, active_ctx_span, total_steps);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
                if (p.dflash_tap) {
                    p.encode_dflash_tap_layer(i, i % 2 ? v.streams : v.second, p.dflash_tap->verify_gpu, total_steps);
                    if (p.dflash_tap->slot_for_layer[i] >= 0 && channels != qwen4_geometry.channels) {
                        ++expected_dispatches;
                    }
                }
#endif
                const bool staged_split = staged_verification && (i + 1 == 8u || i + 1 == 20u);
                if (p.verify_early_commit > 0 &&
                    (i + 1 == size_t(p.verify_early_commit) || staged_split) &&
                    i + 1 < p.weights.layers.size()) {
                    static_cast<void>(p.g.commit_partial());
                }
            }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            require(verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual, p.shape.residual, vocabulary),
                "grouped live verification requires verify NAX final head");
            const bool final_prenorm = !p.weights.layers.empty() &&
                p.verify8_boundary_fusion(p.weights.layers.size() - 1, total_steps).enabled;
            encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                streams, v.mixed, v.logits, p.shape.residual, vocabulary, total_steps,
                p.policy.attention.rms_epsilon, final_prenorm);
            expected_dispatches += verify_nax_final_dispatches(p.g, p.weights.mixer, p.weights.output,
                v.recurrent.residual, p.shape.residual, vocabulary, total_steps, final_prenorm);
#endif
            if (any_topk) {
                p.g.logit_topk(
                    GpuRowsF32{p.g.slice(v.logits, 0, uint64_t(total_steps) * vocabulary * sizeof(float)),
                               total_steps, vocabulary, uint64_t(vocabulary) * sizeof(float)},
                    v.topk_scratch,
                    p.g.slice(v.topk_rows, 0, uint64_t(total_steps) * sizeof(GpuLogitTopKRow)));
                expected_dispatches += 2ull;
            }
            result.verification = p.g.submit();
        }
        require(result.verification.dispatches == expected_dispatches &&
            !result.verification.capture_executes &&
            p.g.memory().allocations == allocations,
            "grouped sampled verification dispatch/allocation invariant failed");

        std::array<GpuLogitTopKRow, live_group_row_limit> all_topk{};
        if (any_topk) {
            require(total_steps <= all_topk.size(), "grouped verification top-k host capacity exceeded");
            p.g.read(p.g.slice(v.topk_rows, 0, uint64_t(total_steps) * sizeof(GpuLogitTopKRow)),
                     std::as_writable_bytes(std::span(all_topk).first(total_steps)));
            for (uint32_t t = 0; t < total_steps; ++t) {
                require(all_topk[t].vocabulary == vocabulary, "GPU logit top-k vocabulary mismatch");
                require(all_topk[t].first_nonfinite_col == 0xffffffffu, "nonfinite grouped sampled target logits");
            }
        }

        const bool any_full_logits = std::any_of(inputs.begin(), inputs.end(), [&](const auto& in) {
            return !(p.sampled_logit_topk && in.selector.allow_topk);
        });
        const float* shared_logits = nullptr;
        if (any_full_logits) {
            if (p.sampled_logit_views) {
                shared_logits = p.g.host_floats(v.logits);
            } else {
                p.g.read(p.g.slice(v.logits, 0, uint64_t(total_steps) * vocabulary * sizeof(float)),
                    std::as_writable_bytes(std::span(v.host_logits).subspan(vocabulary, uint64_t(total_steps) * vocabulary)));
            }
        }

        if (p.final_hc_tap) {
            if (p.final_hc_gpu_mode) {
                require_all_finite(std::span<const float>(p.g.host_floats(streams), uint64_t(total_steps) * width),
                    "nonfinite final HC residual tap");
                p.capture_final_hc_gpu_only(streams, total_steps);
            } else {
                p.capture_final_hc(streams, total_steps);
            }
        }
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            require_all_finite_dflash_tap(*p.dflash_tap, p.g.host_floats(p.dflash_tap->verify_gpu), total_steps,
                "nonfinite DFlash2 tap");
        }
#endif

        struct GroupedTopkFallbackReader {
            Impl& p;
            VerificationStore8& v;
            uint32_t row_offset;
            uint32_t steps;
            uint32_t vocabulary;
            std::array<bool, live_group_lane_limit> loaded{};
            std::array<std::span<const float>, live_group_lane_limit> cached{};
            static std::span<const float> read(void* raw, uint32_t local_row) {
                auto& self = *static_cast<GroupedTopkFallbackReader*>(raw);
                require(local_row < self.steps, "out-of-bounds grouped verification logit row fallback");
                if (!self.loaded[local_row]) {
                    const uint32_t global_row = self.row_offset + local_row;
                    std::span<const float> row_span;
                    if (self.p.sampled_logit_views) {
                        const float* shared = self.p.g.host_floats(self.v.logits);
                        row_span = std::span<const float>(shared + uint64_t(global_row) * self.vocabulary, self.vocabulary);
                    } else {
                        auto dst = std::span<float>(self.v.host_logits).subspan(
                            uint64_t(global_row + 1u) * self.vocabulary, self.vocabulary);
                        self.p.g.read(
                            self.p.g.slice(self.v.logits, uint64_t(global_row) * self.vocabulary * sizeof(float),
                                           uint64_t(self.vocabulary) * sizeof(float)),
                            std::as_writable_bytes(dst));
                        row_span = dst;
                    }
                    require_all_finite(row_span, "nonfinite grouped sampled target logits");
                    self.cached[local_row] = row_span;
                    self.loaded[local_row] = true;
                }
                return self.cached[local_row];
            }
        };

        for (size_t l = 0; l < inputs.size(); ++l) {
            const auto& in = inputs[l];
            const auto& ctx = ctxs[l];
            auto& lr = result.lanes[l];
            const bool lane_topk = p.sampled_logit_topk && in.selector.allow_topk;
            if (p.final_hc_tap) {
                lr.evaluated.final_hc_gpu_rows = p.g.slice(
                    p.final_hc_candidate_gpu,
                    uint64_t(ctx.row_offset) * width * sizeof(float),
                    uint64_t(ctx.steps) * width * sizeof(float));
                if (!p.final_hc_gpu_mode) {
                    lr.evaluated.final_hc_rows = std::span<const float>(p.final_hc_tap->candidate).subspan(
                        uint64_t(ctx.row_offset) * width, uint64_t(ctx.steps) * width);
                }
            }
            GroupedTopkFallbackReader fallback{p, v, ctx.row_offset, ctx.steps, vocabulary};
            struct ClearFallbackGuard {
                StackSampledVerificationRows& rows;
                ~ClearFallbackGuard() {
                    rows.read_logit_row = nullptr;
                    rows.read_logit_row_context = nullptr;
                }
            } clear_fallback{lr.evaluated};
            if (lane_topk) {
                for (uint32_t t = 0; t < ctx.steps; ++t) {
                    lr.evaluated.topk[t] = all_topk[ctx.row_offset + t];
                }
                lr.evaluated.has_topk = true;
                lr.evaluated.read_logit_row = GroupedTopkFallbackReader::read;
                lr.evaluated.read_logit_row_context = &fallback;
            } else {
                for (uint32_t t = 0; t < ctx.steps; ++t) {
                    const uint32_t global_row = ctx.row_offset + t;
                    const auto row_logits = shared_logits
                        ? std::span<const float>(shared_logits + uint64_t(global_row) * vocabulary, vocabulary)
                        : std::span<const float>(v.host_logits).subspan(uint64_t(global_row + 1u) * vocabulary, vocabulary);
                    for (size_t base = 0; base < row_logits.size(); base += 4096) {
                        poll();
                        const size_t count = std::min<size_t>(4096, row_logits.size() - base);
                        require_all_finite(row_logits.subspan(base, count), "nonfinite grouped sampled target logits");
                    }
                    lr.evaluated.logits[t] = row_logits;
                }
            }
            poll();
            lr.committed = in.selector.choose(in.selector.context, lr.evaluated);
            require(layout->lanes[l].accepts(lr.committed),
                "grouped sampled selector returned an invalid consumed prefix");
            lr.logits = lr.evaluated.logits[lr.committed - 1u];
        }
        poll();

        uint32_t lanes_needing_recovery = 0;
        for (size_t l = 0; l < inputs.size(); ++l) {
            if (result.lanes[l].committed < ctxs[l].steps) ++lanes_needing_recovery;
        }
        if (lanes_needing_recovery) {
            uint64_t recurrent_layers = 0;
            for (const auto& state : p.states) recurrent_layers += std::holds_alternative<RecurrentPair>(state);
            if (recurrent_layers) {
#ifdef TOKSPUR_PRIVATE_MTP_DISPATCH_PROFILE
                p.g.set_mtp_profile_phase(MtpProfilePhase::recovery);
#endif
                const uint32_t raw = static_cast<uint32_t>(gdn_qkv_count(p.shape.recurrent));
                const uint32_t qk = p.shape.recurrent.value_heads * 128u;
                const uint32_t value = p.shape.recurrent.value_heads * p.shape.recurrent.value_width;
                const uint32_t vh = p.shape.recurrent.value_heads;
                const auto slice_rows = [&](GpuView view, uint64_t cols, uint32_t row_off, uint32_t row_cnt) {
                    return p.g.slice(view, checked_mul(checked_mul(row_off, cols), 4), checked_mul(checked_mul(row_cnt, cols), 4));
                };
                p.g.begin();
                uint64_t rec_encoded = 0;
                for (size_t i = 0; i < p.states.size(); ++i) {
                    if (!std::holds_alternative<RecurrentPair>(p.states[i])) continue;
                    const auto& conv_w = std::get<RecurrentWeights>(p.weights.layers[i]).attention.convolution;
                    const auto& full_tape = v.tapes[i];
                    for (size_t l = 0; l < inputs.size(); ++l) {
                        const auto& ctx = ctxs[l];
                        const uint32_t comm = result.lanes[l].committed;
                        if (comm >= ctx.steps) continue;
                        const auto& r_pair = std::get<RecurrentPair>((*ctx.layers)[i]);
                        const GdnCoreTape lane_tape{
                            slice_rows(full_tape.projected, raw, ctx.row_offset, ctx.lane_cap),
                            slice_rows(full_tape.query, qk, ctx.row_offset, ctx.lane_cap),
                            slice_rows(full_tape.key, qk, ctx.row_offset, ctx.lane_cap),
                            slice_rows(full_tape.value, value, ctx.row_offset, ctx.lane_cap),
                            slice_rows(full_tape.decay, vh, ctx.row_offset, ctx.lane_cap),
                            slice_rows(full_tape.write_gate, vh, ctx.row_offset, ctx.lane_cap),
                        };
                        const GdnCoreReplayScratch lane_replay{
                            slice_rows(v.replay.convolution_output, raw, 0, ctx.lane_cap),
                            slice_rows(v.replay.delta_output, value, 0, ctx.lane_cap),
                        };
                        encode_gdn_core_tape_prefix(p.g, conv_w, lane_tape, r_pair.current, r_pair.next,
                            lane_replay, p.shape.recurrent, {ctx.lane_cap, comm});
                    }
                    if (++rec_encoded == 6u && rec_encoded < recurrent_layers) {
                        static_cast<void>(p.g.commit_partial());
                    }
                }
                result.recovery = p.g.submit();
                require(result.recovery.dispatches == 2ull * recurrent_layers * lanes_needing_recovery &&
                    !result.recovery.capture_executes &&
                    p.g.memory().allocations == allocations,
                    "grouped sampled verification prefix recovery invariant failed");
            }
            std::array<GraphCopy, 513> copies{};
            size_t copy_count = 0;
            for (size_t l = 0; l < inputs.size(); ++l) {
                const auto& ctx = ctxs[l];
                const uint32_t comm = result.lanes[l].committed;
                if (comm >= ctx.steps) continue;
                copies[copy_count++] = {
                    p.known_row(v.prefix_memory, p.current_memory.bytes / 4, ctx.prefix_offset + comm - 1u),
                    *ctx.next_memory
                };
                for (size_t i = 0; i < p.states.size(); ++i) {
                    if (const auto* a = std::get_if<AttentionPair>(&(*ctx.layers)[i])) {
                        copies[copy_count++] = {
                            p.known_row(v.prefix_sums[i], p.shape.attention.index_width, ctx.prefix_offset + comm - 1u),
                            a->next
                        };
                    }
                }
            }
            if (copy_count) p.g.copy(std::span(copies).first(copy_count));
        }

        poll();
        require(p.g.memory().allocations == allocations,
            "grouped sampled selector changed prepared GPU allocation count");
        result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

        // Atomic publication across all participating live slots.
        for (size_t l = 0; l < inputs.size(); ++l) {
            auto& ctx = ctxs[l];
            auto& lr = result.lanes[l];
            for (auto& state : *ctx.layers) {
                if (auto* pair = std::get_if<RecurrentPair>(&state)) std::swap(pair->current, pair->next);
                else {
                    auto& attn = std::get<AttentionPair>(state);
                    std::swap(attn.current, attn.next);
                }
            }
            std::swap(*ctx.current_memory, *ctx.next_memory);
            *ctx.history = next_histories[l][lr.committed - 1u];
            *ctx.prefix += lr.committed;
            if (ctx.slot != live.active) live.slots[ctx.slot].suspended = true;
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
            if (p.dflash_tap) {
                const uint64_t elem_bytes = dflash2_tap_element_bytes(p.dflash_tap->tap_dtype);
                const uint64_t stride = uint64_t(p.dflash_tap->slot_count) * p.dflash_tap->slot_width * elem_bytes;
                lr.dflash_capture = StackDFlashCapture{
                    p.g.slice(p.dflash_tap->verify_gpu, uint64_t(ctx.row_offset) * stride, uint64_t(lr.committed) * stride),
                    lr.committed,
                    p.dflash_tap->slot_count,
                    p.dflash_tap->slot_width,
                    stride
                };
            }
#endif
        }
        p.publish_final_hc(result.lanes[0].committed);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            p.dflash_tap->last_capture = result.lanes[0].dflash_capture;
        }
#endif
        return result;
    } catch (...) {
        p.clear_final_hc_candidate();
        try { p.g.abort(); } catch (const FormatError&) {}
        throw;
    }
}
#endif

void TextStack::capture_live_latest_point() {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && !p.live_pinned() && !p.chunked->live->suffix.steps &&
            !p.chunked->point.capturing && p.chunked->point.position && p.chunked->point.position < p.prefix,
            "live decode capture requires an idle parent past its retained prompt");
    auto& live = *p.chunked->live;
    auto& latest = live.slots[live.active].latest;
    require(!latest.edit, "live edit occupies latest-answer bank");
    // A failed replacement must not expose a partially overwritten image.
    latest.cut = 0;
    p.copy_live_state(latest.state, false);
    latest.history = p.history;
    latest.cut = p.prefix;
}

uint32_t TextStack::live_latest_point_position() const {
    auto& p = *impl_; p.check_thread();
    if (!p.chunked || !p.chunked->live) return 0;
    const auto& live = *p.chunked->live;
    const auto& latest = live.slots[live.active].latest;
    return latest.edit ? 0 : latest.cut;
}

uint64_t TextStack::inherit_live_prompt(uint32_t parent_slot, uint32_t cut, bool latest) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && !p.prefix && p.chunked->point.empty() &&
            !p.live_pinned(), "live inheritance requires a reset target lane");
    auto& live = *p.chunked->live;
    require(parent_slot < live.count && parent_slot != live.active && cut, "invalid live target parent");
    auto& parent = live.slots[parent_slot];
    const auto& point = parent.point;
    const auto state = latest ? parent.latest.state : point.state;
    require(!parent.state.borrowed_epoch && point.position && !point.capturing && !point.repeat_position &&
            !parent.latest.edit && cut == (latest ? parent.latest.cut : point.position) && cut <= parent.prefix &&
            state.bytes == p.checkpoint_payload_bytes(),
            "missing or mismatched live target point");
    auto family = parent.state.family;
    require(!family.borrowers || family.root.rows == cut, "live siblings must share one cut");
    const auto epoch = family.acquire(live.active, cut);
    p.copy_live_state(state, true);
    const auto transferred = p.exchange_live_tail(parent_slot, cut, cut);
    parent.state.family = family;
    auto& child = live.slots[live.active].state;
    child.parent = parent_slot;
    child.borrowed_epoch = epoch;
    p.publish_pairs();
    p.history = latest ? parent.latest.history : point.history;
    p.prefix = cut;
    // Only suffix outputs are visible to the child. Its matching draft
    // point already contains every inherited tap, including the last row.
    p.invalidate_output_taps();
    return checked_add(transferred, state.bytes);
}

void TextStack::capture_live_edit_point(bool earlier) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && p.prefix && p.chunked->point.empty() &&
            !p.live_pinned() && !p.chunked->live->staging(), "invalid live edit capture");
    auto& live = *p.chunked->live;
    auto& edit = (earlier ? live.slots[live.active].earlier : live.slots[live.active].latest);
    if (earlier) {
        require(edit.state.owner && live.slots[live.active].latest.cut == 0, "inactive or occupied edit bank");
        edit.cut = 0;
        edit.edit = false;
    }
    require(!edit.cut, "occupied live edit bank");
    p.copy_live_state(edit.state, false);
    edit.history = p.history;
    edit.edit = true;
    edit.cut = p.prefix;
}

uint32_t TextStack::live_edit_point_position(bool earlier) const {
    auto& p = *impl_; p.check_thread();
    if (!p.chunked || !p.chunked->live || p.live_pinned()) return 0;
    const auto& live = *p.chunked->live;
    const auto& edit = (earlier ? live.slots[live.active].earlier : live.slots[live.active].latest);
    return edit.edit && edit.cut <= p.prefix ? edit.cut : 0;
}

void TextStack::discard_live_edit_point() {
    auto& p = *impl_; p.check_thread();
    if (!p.chunked || !p.chunked->live) return;
    auto& live = *p.chunked->live;
    auto& edit = live.slots[live.active].latest;
    if (edit.edit) {
        edit.cut = 0;
        edit.edit = false;
    }
}

uint32_t TextStack::restore_live_edit_point(bool earlier) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const auto cut = live_edit_point_position(earlier);
    require(cut && !p.chunked->point.capturing && !p.chunked->point.position &&
            !p.chunked->live->staging(), "missing or busy live edit point");
    const auto& live = *p.chunked->live;
    const auto& edit = (earlier ? live.slots[live.active].earlier : live.slots[live.active].latest);
    // Appends have not changed KV below the cut. Restore only the paired
    // recurrent buffers, unfinished index pool and n-gram history.
    if (earlier) discard_live_edit_point();
    p.copy_live_state(edit.state, true);
    p.publish_pairs();
    p.history = edit.history;
    p.prefix = cut;
    p.invalidate_prefill_point(true);
    p.invalidate_output_taps();
    return cut;
}

void TextStack::refresh_live_page_from_edit() {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const auto cut = live_edit_point_position();
    require(cut && !p.chunked->point.capturing && !p.chunked->point.position &&
            !p.chunked->live->staging() && !p.chunked->live->page.cut,
            "missing live edit point or busy page");
    auto& live = *p.chunked->live;
    const auto& edit = live.slots[live.active].latest;
    p.copy_live_state(live.page.state, false, cut, edit.state);
    live.page.history = edit.history;
    live.page.cut = cut;
}

void TextStack::capture_live_page() {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live && p.prefix && p.chunked->point.empty() &&
            !p.live_pinned() && !p.chunked->live->staging(), "invalid live page capture");
    auto& live = *p.chunked->live;
    auto& page = live.page;
    require(!page.cut, "live page still occupied");
    p.copy_live_state(page.state, false, p.prefix);
    page.history = p.history;
    page.cut = p.prefix;
}

uint32_t TextStack::live_page_position() const {
    auto& p = *impl_; p.check_thread();
    if (!p.chunked || !p.chunked->live) return 0;
    return p.chunked->live->page.cut;
}

void TextStack::discard_live_page() {
    impl_->check_thread();
    if (impl_->chunked && impl_->chunked->live) impl_->chunked->live->page.cut = 0;
}

uint32_t TextStack::restore_live_page() {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const auto cut = live_page_position();
    require(cut && !p.live_pinned() && !p.chunked->point.capturing && !p.chunked->live->staging(),
            "missing or pinned live page");
    const auto& page = p.chunked->live->page;
    p.copy_live_state(page.state, true, cut);
    p.publish_pairs();
    p.prefix = cut;
    p.history = page.history;
    p.invalidate_prefill_point();
    p.invalidate_output_taps();
    return cut;
}

void TextStack::capture_live_repeat_point() {
    auto& p = *impl_;
    auto& point = p.point_for_capture();
    require(p.chunked->live != nullptr, "repeat capture requires a live target lane");
    p.copy_live_state(point.state, false);
    point.history = p.history;
    point.repeat_position = p.prefix;
}

uint32_t TextStack::live_repeat_point_position() const {
    auto& p = *impl_; p.check_thread();
    return p.chunked && p.chunked->live ? p.chunked->point.repeat_position : 0;
}

uint32_t TextStack::restore_live_repeat_point() {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.chunked && p.chunked->live, "repeat restore requires a live target lane");
    const auto& point = p.chunked->point;
    const auto cut = point.repeat_position;
    require(!point.capturing && !point.position && cut && cut <= p.prefix, "missing or stale live repeat point");
    // Commit only after the entire packed point reached the candidate buffers.
    // No KV rows move. The previous reply's suffix becomes invisible at cut.
    p.copy_live_state(point.state, true);
    p.publish_pairs();
    p.history = point.history;
    p.prefix = cut;
    p.invalidate_output_taps();
    return cut;
}
#endif

StackResult TextStack::step_known_capture(std::span<const uint32_t> tokens, std::span<const float> rows,
        std::span<const float> memory, bool emit_logits, std::optional<CommandTiming>* timing, uint32_t cut) {
    auto& p = *impl_; p.check_thread();
    require(p.chunked && !p.pending_verification && cut && cut < tokens.size() && tokens.size() <=
                p.chunked->gdn.capacity,
            "prefill point requires an interior cut in a single fused packet");
    auto& point = p.chunked->point;
    require(point.state.owner && point.empty() &&
            bool(point.hc.owner) == bool(p.final_hc_tap), "missing, occupied or incompatible prefill point");
    struct Disarm {
        uint32_t& rows;
        ~Disarm() { rows = 0; }
    } guard{point.capturing};
    point.capturing = cut;
    return step_known(tokens, rows, memory, emit_logits, timing);
}

uint32_t TextStack::prefill_point_position() const {
    auto& p = *impl_; p.check_thread();
    return p.chunked ? p.chunked->point.position : 0;
}

void TextStack::discard_prefill_point(bool keep_live_edit) {
    auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    // Children may discard their own temporary marker. They never own the
    // parent checkpoint or the immutable prefix that it protects.
    if (p.chunked && p.chunked->live) {
        auto& live = *p.chunked->live;
        require(!live.slots[live.active].state.family.borrowers, "cannot discard a shared live point");
    }
#endif
    p.invalidate_prefill_point(keep_live_edit);
}

void TextStack::capture_current_prefill_point() {
    auto& p = *impl_;
    auto& point = p.point_for_capture();
    std::array<GraphCopy, 257> copies{};
    const auto count = p.checkpoint_copies(point.state, false, copies);
    p.g.copy(std::span(copies).first(count));
    if (point.hc.owner)
        p.g.write(point.hc, std::as_bytes(last_final_hc_residual()));
    point.history = p.history;
    point.position = p.prefix;
}

uint32_t TextStack::restore_prefill_point() {
    auto& p = *impl_; p.check_thread(); p.check_known_policy();
    require(p.chunked && !p.pending_verification && !p.live_pinned(), "prefill point requires an idle unshared stack");
    auto& point = p.chunked->point;
    const auto cut = point.position;
    require(!point.capturing && cut && cut < p.prefix, "missing or stale prefill point");
    std::array<GraphCopy, 257> copies{};
    const auto count = p.checkpoint_copies(point.state, true, copies);
    // These KV rows are still on the same lineage. Replace only the
    // non-append-only state and hide the parent's later KV and draft taps.
    p.g.copy(std::span(copies).first(count));
    if (point.hc.owner) p.capture_final_hc(point.hc, 1);
    p.publish_pairs();
    p.history = point.history;
    p.prefix = cut;
    p.invalidate_prefill_point();
    if (point.hc.owner) {
        p.publish_final_hc(1);
        // The packed slot may now be reused. Keep its host copy independent.
        p.final_hc_current_gpu = {};
        p.final_hc_gpu_valid = false;
    }
    p.publish_dflash_tap({}, 0);
    return cut;
}

bool TextStack::chunked_prefill_enabled() const { impl_->check_thread(); return bool(impl_->chunked); }
TextStack::AgentResult TextStack::greedy_agents(std::span<const std::vector<uint32_t>> suffixes,
        std::span<const uint32_t> stops, std::span<const uint32_t> frames, uint32_t limit, const AgentLookup& lookup,
        bool speculate) {
    auto& p = *impl_;
    p.check_thread(); p.check_known_policy();
    require(p.chunked && p.chunked->mode == GdnChunkMode::fused && p.prefix && p.weights.output.encoding == 8 &&
            suffixes.size() >= 2 && suffixes.size() <= 8 && limit && limit <= 128, "agent batch geometry");
    require(frames.size() == 4 && p.shape.vocabulary > frames.size(), "invalid agent response markers");
    const auto is_frame = [&](uint32_t token) {
        return std::find(frames.begin(), frames.end(), token) != frames.end();
    };
    for (const auto& ids : suffixes) {
        require(!ids.empty() && ids.size() <= 128 && p.prefix + ids.size() + limit <= p.shape.attention.capacity,
                "agent batch exceeds private tail or context");
        for (auto id : ids) require(id < p.shape.vocabulary, "agent token outside vocabulary");
    }
    // Slots remain stable even when individual clients finish early. Round to
    // complete pooled blocks, including a possible partial block at the fork.
    const auto& attn = p.shape.attention;
    uint32_t pitch = 0;
    if (p.g.nax_qsa_attention_supported(attn) && (attn.query_heads == 16 || attn.query_heads == 24) &&
        attn.kv_heads == 2 && attn.compression == 4 &&
        attn.index_width == 128 && attn.index_heads == 4) {
        for (const auto& ids : suffixes)
            pitch = std::max(pitch, (uint32_t(ids.size()) + limit + 3u) & ~3u);
        if (uint64_t(pitch) * suffixes.size() > attn.capacity - p.prefix) pitch = 0;
    }
    p.prepare_agents(suffixes.size(), speculate);
    std::array<NgramHistory,8> histories;
    histories.fill(p.history);
    bool replay = false;
    auto& work = *p.chunked;
    const auto c = p.shape.residual.channels, emb = p.shape.memory.embedding, vocab = p.shape.vocabulary;
    const auto width = uint64_t(c) * p.shape.residual.branches;
    const auto cap = std::min(work.gdn.capacity, work.qsa.capacity);
    const auto quota = uint32_t(cap / suffixes.size());
    require(quota && (!speculate || quota >= 4), "insufficient agent tile");
    AgentResult result;
    result.tokens.resize(suffixes.size());
    std::array<uint32_t,8> used{};
    std::array<bool,8> finished{};
    // The mixer scratch is free once the output projection has consumed it.
    // Keep the scalar path for geometries without room for stripe winners.
    const bool reduce = attn.query_heads == 24 && c >= MetalGraph::agent_stripes * 2;
    std::vector<float> rows(uint64_t(cap)*c), memory(uint64_t(cap)*emb), logits;
    for (;;) {
        const auto started = std::chrono::steady_clock::now();
        const auto prefill_before = result.prefill_rows;
        std::vector<Impl::AgentRun> runs;
        struct Pick { uint32_t lane, row; };
        std::vector<Pick> picking;
        auto candidate_history = histories;
        auto candidate_used = used;
        std::array<std::span<const uint32_t>,8> drafts{};
        const bool propose = speculate && !replay &&
            std::none_of(result.tokens.begin(), result.tokens.end(), [](const auto& t){return t.empty();});
        uint32_t steps = 0, proposed = 0;
        for (uint32_t lane = 0; lane < suffixes.size(); ++lane) {
            if (finished[lane]) continue;
            const auto& generated = result.tokens[lane];
            std::array<uint32_t,4> verify{};
            auto ids = std::span<const uint32_t>(suffixes[lane]);
            if (generated.empty()) ids = ids.subspan(used[lane]);
            else {
                if (propose)
                    drafts[lane] = agent_proposals(ids, generated, stops, frames, limit - generated.size());
                verify[0] = generated.back();
                std::copy(drafts[lane].begin(), drafts[lane].end(), verify.begin() + 1);
                proposed += uint32_t(drafts[lane].size());
                ids = std::span(verify).first(1 + drafts[lane].size());
            }
            const auto count = uint32_t(std::min<size_t>(ids.size(), quota));
            lookup(candidate_history[lane], ids.first(count), std::span(rows).subspan(uint64_t(steps)*c, uint64_t(count)*c),
                std::span(memory).subspan(uint64_t(steps)*emb, uint64_t(count)*emb));
            runs.push_back({lane, count, used[lane], steps});
            if (count == ids.size())
                for (uint32_t i = generated.empty() ? count - 1 : 0; i < count; ++i)
                    picking.push_back({lane, steps + i});
            steps += count;
            candidate_used[lane] += count;
        }
        if (!steps) break;
        const auto inputs = std::span(rows).first(uint64_t(steps)*c);
        const auto embeddings = std::span(memory).first(uint64_t(steps)*emb);
        require_all_finite(inputs, "nonfinite agent embedding");
        require_all_finite(embeddings, "nonfinite agent lookup");
        for (uint32_t t = 0; t < steps; ++t) for (uint32_t b = 0; b < p.shape.residual.branches; ++b)
            std::copy_n(inputs.begin() + uint64_t(t)*c, c, p.known_host_streams.begin() + uint64_t(t)*width + uint64_t(b)*c);
        const auto winners = reduce && !picking.empty() ?
            p.g.slice(work.agent_mixed, 0, picking.size() * MetalGraph::agent_stripes * 8) : GpuView{};
        p.invalidate_aliased_final_hc(p.known_streams, p.known_second);
        const auto streams = std::span(p.known_host_streams).first(uint64_t(steps)*width);
        p.g.write(p.g.slice(p.known_streams, 0, streams.size_bytes()), std::as_bytes(streams));
        p.g.write(p.g.slice(p.known_embeddings, 0, embeddings.size_bytes()), std::as_bytes(embeddings));
        try {
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_VERIFY_EIGHT)
            // Small batches use the verifier's narrow-row projections and
            // routed experts, without advancing speculative state.
            VerifyNaxScopeGuard scope(p.g, p.g.verify_nax() && steps >= 2 && steps <= 8, true);
#endif
            p.g.begin();
            for (size_t i = 0; i < p.weights.layers.size(); ++i) p.encode_agent_layer(i, runs, steps, pitch);
            const auto last = p.weights.layers.size() % 2 ? p.known_second : p.known_streams;
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_VERIFY_EIGHT)
            if (p.g.verify_nax_active() && steps == picking.size() && p.verification8 &&
                verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, p.verification8->recurrent.residual,
                    p.shape.residual, vocab)) {
                encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output,
                    p.verification8->recurrent.residual, last, work.agent_mixed, work.agent_logits,
                    p.shape.residual, vocab, steps, p.policy.attention.rms_epsilon);
            } else
#endif
            {
            for (uint32_t n = 0; n < picking.size(); ++n) {
                auto mixer = p.m;
                mixer.mixed = p.known_row(work.agent_mixed, c, n);
                encode_mixer(p.g, p.weights.mixer, mixer, p.known_row(last, width, picking[n].row),
                    p.shape.residual, p.policy.attention.rms_epsilon);
            }
            for (uint32_t at = 0; at < picking.size();) {
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
                const auto n = p.g.q8_many_width(uint32_t(picking.size()) - at);
                p.g.q8_matvec_many(p.weights.output.view,
                    p.g.slice(work.agent_mixed, uint64_t(at)*c*4, uint64_t(n)*c*4),
                    p.g.slice(work.agent_logits, uint64_t(at)*vocab*4, uint64_t(n)*vocab*4), c, vocab, n);
                at += n;
#else
                p.g.gemv(8, p.weights.output.view, p.known_row(work.agent_mixed,c,at),
                    p.known_row(work.agent_logits,vocab,at), c, vocab);
                ++at;
#endif
            }
            }
            if (winners.owner)
                p.g.agent_argmax(p.g.slice(work.agent_logits, 0, picking.size() * vocab * 4),
                    winners, uint32_t(picking.size()), vocab);
            const auto batch = p.g.submit();
            result.dispatches += batch.dispatches;
            result.gpu_ms += batch.gpu_ms;
            ++result.submissions;
        } catch (...) {
            try { p.g.abort(); } catch (const FormatError&) {}
            throw;
        }
        bool matched = true;
        std::array<uint32_t,8> seen{};
        std::array<uint32_t,32> predictions{};
        if (winners.owner)
            p.g.read_agent_argmax(winners, vocab, std::span(predictions).first(picking.size()));
        uint32_t reselections = 0;
        for (uint32_t n = 0; n < picking.size(); ++n) {
            const auto lane = picking[n].lane;
            auto token = predictions[n];
            if (!reduce || is_frame(token)) {
                // Frame winners need the full row to reselect a legal token.
                logits.resize(vocab);
                p.g.read(p.known_row(work.agent_logits, vocab, n), std::as_writable_bytes(std::span(logits)));
                token = greedy_id(logits);
            }
            if (is_frame(token)) {
                // Only the tokenizer's special frame IDs are ineligible.
                // Keep the ordinary tie break and feed the chosen token
                // back into the lane before advancing its position.
                ++reselections;
                token = agent_plain_token(logits, frames);
            }
            predictions[n] = token;
            const auto pos = seen[lane]++;
            if (pos < drafts[lane].size() && drafts[lane][pos] != token) matched = false;
        }
        result.proposed += proposed;
        replay = !matched;
        if (replay) {
            // Every layer wrote the opposite bank. Rewind all pointers together.
            // Stale tail rows lie outside the committed extent. The next step
            // must consume one real token per active lane before another try.
            for (const auto& run : runs) {
                auto& agent = work.agents[run.lane];
                std::swap(agent.memory, agent.next_memory);
                for (auto& state : agent.layers)
                    std::visit([](auto& pair){std::swap(pair.current,pair.next);}, state);
            }
            result.discarded_rows += steps;
            ++result.replays;
        } else {
            histories = candidate_history;
            used = candidate_used;
            result.accepted += proposed;
            result.frame_reselections += reselections;
            for (const auto& run : runs)
                (result.tokens[run.lane].empty() ? result.prefill_rows : result.decode_rows) += run.rows;
            for (uint32_t n=0; n<picking.size(); ++n) {
                const auto lane=picking[n].lane, token=predictions[n];
                result.tokens[lane].push_back(token);
                finished[lane] = result.tokens[lane].size() == limit || std::find(stops.begin(), stops.end(), token) != stops.end();
            }
        }
        auto& elapsed = prefill_before == result.prefill_rows ? result.decode_ms : result.prefill_ms;
        elapsed += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }
    return result;
}
uint64_t TextStack::chunked_prefill_bytes() const { impl_->check_thread(); return impl_->chunked ? impl_->chunked->charged : 0; }
std::vector<std::byte> TextStack::chunked_cache_snapshot() const {
    const auto& p = *impl_; p.check_thread(); require(bool(p.chunked), "physical cache snapshot requires prepared chunked prefill");
    uint64_t total = 0;
    for (const auto& state : p.states) if (const auto* a = std::get_if<AttentionPair>(&state))
        for (auto v : a->cache.views()) total = checked_add(total, v.bytes);
    require(total <= (8ull << 20), "generated physical cache snapshot exceeds its bound");
    std::vector<std::byte> result; result.reserve(total);
    for (const auto& state : p.states) if (const auto* a = std::get_if<AttentionPair>(&state))
        for (auto v : a->cache.views()) { const auto bytes = p.g.read(v); result.insert(result.end(), bytes.begin(), bytes.end()); }
    return result;
}
void TextStack::prepare_chunked_prefill(GdnChunkMode mode, uint64_t budget, bool legacy_order) {
    auto& p = *impl_; p.check_thread(); p.check_known_policy();
    const bool grouped_nax =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.g.prefill_grouped_nax();
#else
        false;
#endif
    const bool nax_2k = p.g.prefill_dense_nax() && grouped_nax;
    const bool nax_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        nax_2k && p.g.prefill_nax_4k();
#else
        false;
#endif
    const uint64_t max_budget = nax_4k ? (3072ull << 20) : ((p.known_capacity >= 1024 || p.g.prefill_dense_nax() || grouped_nax) ? (1792ull << 20) : (1024ull << 20));
    require(!p.chunked && !p.prefix && (p.known_capacity == 512 || p.known_capacity == 1024 || p.known_capacity == 2048 || (nax_4k && p.known_capacity == 4096)) && p.execution == StackExecution::direct &&
#ifndef TOKSPUR_PRIVATE_HTTP_PREFILL512
        !p.residual_reuse &&
#endif
        !p.known_layer_submit && !p.known_hc_rows && !p.checkpoints && !p.verification && !p.final_hc_tap &&
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        !p.dflash_tap &&
#endif
        uint32_t(mode) <= 1 && budget && budget <= max_budget, "chunked prefill requires an empty exclusive capacity>=512 stack and bounded budget");
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8, "chunked prefill preparation precedes verifier resources");
#endif
    require(!legacy_order || mode == GdnChunkMode::fused, "old-order recurrence requires fused chunk scheduling");
#ifndef TOKSPUR_PRIVATE_GDN_LEGACY_BATCH
    require(!legacy_order, "old-order recurrence is not compiled");
#endif
    uint64_t before = p.g.memory().live_bytes;
    auto store = std::make_unique<ChunkedPrefillStore>(p.g); store->mode = mode; store->legacy_order = legacy_order;
    store->layouts.reserve(p.weights.layers.size()); store->cache_backup.resize(p.weights.layers.size());
    const bool candidate_prefill = p.g.prefill_dense_nax() || grouped_nax;
    const auto prepare_layer = [&](size_t i) {
        if (const auto* w = std::get_if<RecurrentWeights>(&p.weights.layers[i])) {
            const auto l = gdn_prefill_layouts(p.g, *w); prepare_gdn_prefill_layer(p.g, *w, {p.shape.residual, p.shape.recurrent, p.shape.experts}, l, legacy_order);
            store->layouts.emplace_back(l);
        } else {
            const auto& aw = std::get<AttentionLayerWeights>(p.weights.layers[i]); const auto l = attention_prefill_layouts(p.g, aw);
            prepare_attention_prefill(p.g, aw, {p.shape.residual, p.shape.attention, p.shape.experts}, l); store->layouts.emplace_back(l);
        }
    };
    if (candidate_prefill) {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.register_nax_q8_matrices();
#endif
        if (p.g.prefill_dense_nax() && p.weights.memory.key.encoding == 8 && p.weights.memory.value.encoding == 8 && p.shape.memory.embedding % 64 == 0) {
            p.g.prepare_gdn_chunk();
            p.g.prepare_dense_mm_q8(p.g.prefill_weight_layout(p.weights.memory.key.view));
            p.g.prepare_dense_mm_q8(p.g.prefill_weight_layout(p.weights.memory.value.view));
        }
        for (size_t i = 0; i < p.weights.layers.size(); ++i) prepare_layer(i);
        before = p.g.memory().live_bytes;
    }
    const uint32_t prefill_cap = p.known_capacity;
    const uint32_t gdn_chunk_cap = (nax_4k && mode == GdnChunkMode::fused && !legacy_order) ? std::min(prefill_cap, 4096u) : (nax_2k ? std::min(prefill_cap, 2048u) : std::min(prefill_cap, 512u));
    const uint32_t chunk_cap = nax_2k ? std::min(prefill_cap, 2048u) : std::min(prefill_cap, 512u);
    const auto gdn_bytes = gdn_chunk_bytes(p.shape.recurrent, gdn_chunk_cap, mode, nax_2k, nax_4k).total;
    const auto qsa_plan = qsa_prefill_plan(0, chunk_cap, chunk_cap, p.shape.attention, nax_2k);
    const uint64_t q_count = p.shape.attention.query_heads * p.shape.attention.head_width, k_count = p.shape.attention.kv_heads * p.shape.attention.head_width, iq_count = p.shape.attention.index_heads * p.shape.attention.index_width;
    const uint64_t pool_rows = (chunk_cap + 3) / 4, stripe_n = std::min(chunk_cap, 32u), tiles = (p.shape.attention.token_budget + 3 + 127) / 128;
    const std::array<uint64_t, 25> qsa_counts{chunk_cap * q_count * 2, chunk_cap * k_count, chunk_cap * k_count, chunk_cap * iq_count, uint64_t(chunk_cap) * p.shape.attention.index_width,
        chunk_cap * q_count, chunk_cap * q_count, chunk_cap * q_count, chunk_cap * k_count, chunk_cap * q_count, chunk_cap * k_count, chunk_cap * iq_count, chunk_cap * iq_count,
        pool_rows * p.shape.attention.index_width, pool_rows * p.shape.attention.index_width, pool_rows * p.shape.attention.index_width, stripe_n * qsa_plan.block_capacity,
        stripe_n * qsa_plan.selection_stride, stripe_n * qsa_plan.selection_stride, stripe_n * qsa_plan.selection_stride, stripe_n * qsa_plan.selection_stride,
        uint64_t(chunk_cap) * qsa_plan.block_budget, stripe_n * p.shape.attention.query_heads * tiles * (p.shape.attention.head_width + 2), chunk_cap * q_count, chunk_cap * q_count};
    uint64_t qsa_bytes = 0;
    for (auto c : qsa_counts) qsa_bytes = checked_add(qsa_bytes, checked_mul(c, 4));
    const uint64_t core_arena_bytes = std::max(gdn_bytes, qsa_bytes);

    store->prefill_core_arena = store->zeros(core_arena_bytes, "prefill core arena");
    store->layer = allocate_prefill_layer_scratch(p.g, p.shape.residual, prefill_cap); store->keep(store->layer.views());
    store->gdn = allocate_gdn_chunk_scratch(p.g, p.shape.recurrent, gdn_chunk_cap, mode, store->prefill_core_arena);
    store->qsa = allocate_qsa_prefill_scratch(p.g, p.shape.attention, chunk_cap, store->prefill_core_arena);
    if (prefill_cap > gdn_chunk_cap) {
        store->gdn_work = allocate_gdn_state(p.g, p.shape.recurrent);
        store->keep(store->gdn_work.views());
    }
    const uint32_t moe_cap = grouped_nax ? prefill_cap : std::min(prefill_cap, uint32_t(10240 / p.shape.experts.selected));
    store->moe = allocate_moe_mm_many_scratch(p.g, p.shape.experts, moe_cap, grouped_nax, nax_4k); store->keep(store->moe.views());
    for (size_t i = 0; i < p.weights.layers.size(); ++i) {
        if (!candidate_prefill) prepare_layer(i);
        if (!std::holds_alternative<RecurrentWeights>(p.weights.layers[i])) {
            const auto key_bytes = checked_mul(prefill_cap, p.shape.attention.kv_row_bytes());
            const auto pool_bytes = checked_mul(checked_mul(prefill_cap / p.shape.attention.compression + 1, p.shape.attention.index_width), 2);
            store->cache_backup[i] = {store->zeros(key_bytes), store->zeros(key_bytes), store->zeros(pool_bytes)};
        }
    }
    store->charged = p.g.memory().live_bytes - before; require(store->charged <= budget, "chunked prefill exceeds its explicit GPU budget");
    p.g.validate_disjoint(p.owned, store->owned);
    if (p.known_recurrent.residual.input.owner) {
        const auto tiled_views = p.known_recurrent.views();
        release_recurrent_scratch(p.g, p.known_recurrent);
        std::erase_if(p.owned, [&](GpuView v) {
            return std::any_of(tiled_views.begin(), tiled_views.end(), [&](GpuView tiled) { return tiled.slot == v.slot; });
        });
        p.known_recurrent = {};
    }
    p.chunked = std::move(store);
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    p.grouped_known_enabled = false;
#endif
}
#endif
uint32_t TextStack::replay_capture_count() const { impl_->check_thread(); return uint32_t(impl_->captures.size()); }
uint32_t TextStack::known_token_capacity() const { impl_->check_thread(); return impl_->known_capacity; }
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
void TextStack::configure_sampled_logit_views(bool enabled) {
    auto& p = *impl_; p.check_thread();
    require(!p.prefix && !p.sampled_verification_prepared, "sampled logit views are fixed before verifier preparation");
    p.sampled_logit_views = enabled;
}
bool TextStack::sampled_logit_views() const { impl_->check_thread(); return impl_->sampled_logit_views; }
void TextStack::configure_sampled_logit_topk(bool enabled) {
    auto& p = *impl_; p.check_thread();
    require(!p.prefix && !p.sampled_verification_prepared, "sampled logit top-k is fixed before verifier preparation");
    p.sampled_logit_topk = enabled;
}
bool TextStack::sampled_logit_topk() const { impl_->check_thread(); return impl_->sampled_logit_topk; }
void TextStack::read_verified_committed_logits(uint32_t committed_1based, std::span<float> destination) {
    require(committed_1based >= 1, "invalid committed verification logit row readback");
    read_verified_row_logits(committed_1based - 1u, destination);
}
void TextStack::read_verified_row_logits(uint32_t row_0based, std::span<float> destination) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const uint32_t vocabulary = p.shape.vocabulary;
    require(p.sampled_verification_prepared && row_0based < p.verification8->capacity &&
        destination.size() == vocabulary, "invalid committed verification logit row readback");
    // A preemptible generation retains a row on every packet so another
    // slot may immediately reuse verification scratch. Use the same full
    // vector finite check as the verifier, including its scalar remainder.
    const auto validate = [&](std::span<const float> row) {
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (p.chunked && p.chunked->live) {
            require_all_finite(row, "nonfinite sampled target logits");
            return;
        }
#endif
        for (float val : row) require(std::isfinite(val), "nonfinite sampled target logits");
    };
    auto& v = *p.verification8;
    if (p.sampled_logit_views) {
        const float* shared = p.g.host_floats(v.logits);
        const auto src = std::span<const float>(shared + uint64_t(row_0based) * vocabulary, vocabulary);
        validate(src);
        std::copy(src.begin(), src.end(), destination.begin());
    } else {
        p.g.read(p.g.slice(v.logits, uint64_t(row_0based) * vocabulary * sizeof(float),
                           uint64_t(vocabulary) * sizeof(float)),
                 std::as_writable_bytes(destination));
        validate(destination);
    }
}
#endif
void TextStack::prepare_final_hc_tap(uint64_t budget, uint32_t minimum_capacity) {
    auto& p = *impl_; p.check_thread();
    require(minimum_capacity == 8 || minimum_capacity == 16, "unsupported final HC tap capacity");
    uint32_t tap_capacity = minimum_capacity;
    uint64_t tap_budget = minimum_capacity == 16 ? (32ull << 20) : maximum_stack_final_hc_tap_budget;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    if (p.known_capacity >= 512 && p.chunked) {
        tap_capacity = p.known_capacity;
        tap_budget = std::max(p.known_capacity >= 2048 ? (256ull << 20) : (p.known_capacity >= 1024 ? (128ull << 20) : (64ull << 20)), uint64_t(tap_capacity) * 10240 * 4 * 2 + (1ull << 20));
    }
#endif
    require(!p.final_hc_tap && !p.prefix && !p.checkpoints && !p.verification &&
        p.execution == StackExecution::direct && !p.replay_prepared && p.known_capacity <= tap_capacity &&
        budget && budget <= tap_budget,
        "final HC tap requires empty direct capacity<=tap_capacity stack and explicit bounded budget");
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8, "final HC tap must precede verifier preparation");
#endif
    static_cast<void>(p.g.last_profile());
    const auto width = checked_mul(p.shape.residual.branches, p.shape.residual.channels);
    const auto minimum = checked_add(sizeof(FinalHcTap), checked_mul(checked_mul(2 * tap_capacity, width), sizeof(float)));
    require(width <= std::numeric_limits<uint32_t>::max() && minimum <= budget,
        "final HC tap host banks exceed explicit budget");
    auto tap = std::make_unique<FinalHcTap>();
    tap->width = uint32_t(width); tap->capacity = tap_capacity;
    tap->current.resize(tap_capacity * width); tap->candidate.resize(tap_capacity * width);
    tap->charged_bytes = sizeof(FinalHcTap) +
        checked_mul(tap->current.capacity() + tap->candidate.capacity(), sizeof(float));
    require(tap->charged_bytes <= budget, "final HC tap actual host capacity exceeds budget");
    p.final_hc_tap = std::move(tap);
    p.final_hc_current_gpu = {}; p.final_hc_candidate_gpu = {};
    p.final_hc_gpu_valid = false; p.final_hc_host_valid = false; p.final_hc_candidate_host_valid = false;
}
void TextStack::configure_gpu_final_hc_tap(bool enabled) {
    auto& p = *impl_; p.check_thread();
    require(bool(p.final_hc_tap) && !p.prefix, "GPU final HC tap requires an empty prepared final HC tap");
    p.final_hc_gpu_mode = enabled;
}
bool TextStack::gpu_final_hc_tap() const {
    const auto& p = *impl_; p.check_thread();
    return p.final_hc_gpu_mode;
}
StackFinalHcTapMemory TextStack::final_hc_tap_memory() const {
    const auto& p = *impl_; p.check_thread();
    return p.final_hc_tap ? StackFinalHcTapMemory{true, p.final_hc_tap->capacity, p.final_hc_tap->width, p.final_hc_tap->charged_bytes}
        : StackFinalHcTapMemory{};
}
uint32_t TextStack::last_final_hc_count() const {
    const auto& p = *impl_; p.check_thread();
    require(bool(p.final_hc_tap), "final HC tap is not prepared");
    return p.final_hc_tap->count;
}
std::span<const float> TextStack::last_final_hc_rows() const {
    auto& p = *impl_; p.check_thread();
    require(bool(p.final_hc_tap), "final HC tap is not prepared");
    p.ensure_final_hc_host();
    return std::span<const float>(p.final_hc_tap->current).first(uint64_t(p.final_hc_tap->count) * p.final_hc_tap->width);
}
std::span<const float> TextStack::last_final_hc_residual() const {
    auto& p = *impl_; p.check_thread();
    require(bool(p.final_hc_tap), "final HC tap is not prepared");
    auto& tap = *p.final_hc_tap;
    require(tap.count > 0, "final HC tap has no committed target row");
    if (!p.final_hc_host_valid) {
        if (tap.count > 8) {
            require(p.final_hc_gpu_valid && p.final_hc_current_gpu.owner, "final HC tap has no committed backing");
            const uint64_t row_bytes = uint64_t(tap.width) * sizeof(float);
            auto last_out = std::span(tap.current).subspan(uint64_t(tap.count - 1) * tap.width, tap.width);
            p.g.read(p.g.slice(p.final_hc_current_gpu, uint64_t(tap.count - 1) * row_bytes, row_bytes),
                     std::as_writable_bytes(last_out));
            for (auto value : last_out) require(std::isfinite(value), "nonfinite final HC residual tap");
            return last_out;
        }
        p.ensure_final_hc_host();
    }
    return std::span<const float>(tap.current).first(uint64_t(tap.count) * tap.width).last(tap.width);
}
bool TextStack::has_last_final_hc_gpu() const {
    const auto& p = *impl_; p.check_thread();
    return p.final_hc_tap && p.final_hc_tap->count > 0 && p.final_hc_gpu_valid && p.final_hc_current_gpu.owner != 0;
}
GpuView TextStack::last_final_hc_gpu_rows() const {
    const auto& p = *impl_; p.check_thread();
    require(bool(p.final_hc_tap), "final HC tap is not prepared");
    require(p.final_hc_tap->count > 0 && p.final_hc_gpu_valid && p.final_hc_current_gpu.owner != 0,
        "final HC tap has no committed GPU rows");
    return p.final_hc_current_gpu;
}
GpuView TextStack::last_final_hc_gpu_residual() const {
    const auto& p = *impl_; p.check_thread();
    const auto rows = last_final_hc_gpu_rows();
    const uint64_t row_bytes = uint64_t(p.final_hc_tap->width) * sizeof(float);
    return p.g.slice(rows, uint64_t(p.final_hc_tap->count - 1) * row_bytes, row_bytes);
}
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
void TextStack::prepare_dflash_tap(std::span<const uint32_t> layer_ids, uint64_t budget, uint32_t verify_rows,
                                   DFlash2TapDtype tap_dtype) {
    auto& p = *impl_; p.check_thread();
    require(!p.dflash_tap && !p.prefix && !p.checkpoints && !p.verification &&
        p.execution == StackExecution::direct && !p.replay_prepared &&
        p.shape.residual.branches == 4 && p.shape.residual.channels % 4 == 0 &&
        !layer_ids.empty() && layer_ids.size() <= 16 && budget && budget <= maximum_dflash2_tap_budget_bytes &&
        uint32_t(tap_dtype) <= 1u,
        "DFlash tap requires an empty direct 4-branch stack and bounded budget");
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8, "DFlash tap must precede verifier preparation");
#endif
    static_cast<void>(p.g.last_profile());
    std::vector<int32_t> slots(p.weights.layers.size(), -1);
    for (size_t s = 0; s < layer_ids.size(); ++s) {
        const uint32_t id = layer_ids[s];
        require(id < p.weights.layers.size() && slots[id] < 0, "DFlash tap layer index out of bounds or duplicate");
        if (p.shape.residual.channels == qwen4_geometry.channels) {
            require(tap_dtype == DFlash2TapDtype::fp32 && std::holds_alternative<RecurrentWeights>(p.weights.layers[id]),
                "Qwen4 mixed taps require FP32 inputs to recurrent layers");
        }
        slots[id] = int32_t(s);
    }
    const uint32_t slot_count = uint32_t(layer_ids.size());
    const uint32_t slot_width = p.shape.residual.channels;
    const auto plan = dflash2_tap_plan(p.known_capacity, slot_count, slot_width, budget, verify_rows, tap_dtype);
    p.g.prepare_dflash2();
    const auto before = p.g.memory().live_bytes;
    auto tap = std::make_unique<DFlashTap>();
    tap->slot_for_layer = std::move(slots);
    tap->slot_count = slot_count;
    tap->slot_width = slot_width;
    tap->known_capacity = plan.known_capacity;
    tap->verify_capacity = verify_rows;
    tap->tap_dtype = tap_dtype;
    try {
        tap->known_gpu = p.g.zeros(plan.known_bytes, "DFlash known tap rows");
        tap->owned.push_back(tap->known_gpu);
        tap->verify_gpu = p.g.zeros(plan.verify_bytes, "DFlash verify tap rows");
        tap->owned.push_back(tap->verify_gpu);
        tap->gpu_charged_bytes = p.g.memory().live_bytes - before;
        require(tap->gpu_charged_bytes <= budget, "DFlash tap exceeds its explicit GPU budget");
        p.g.validate_disjoint(p.owned, tap->owned);
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (p.chunked) p.g.validate_disjoint(p.chunked->owned, tap->owned);
#endif
    } catch (...) {
        for (auto i = tap->owned.rbegin(); i != tap->owned.rend(); ++i) { try { p.g.release(*i); } catch (...) {} }
        throw;
    }
    p.dflash_tap = std::move(tap);
}
StackDFlashTapMemory TextStack::dflash_tap_memory() const {
    const auto& p = *impl_; p.check_thread();
    return p.dflash_tap ? StackDFlashTapMemory{true, p.dflash_tap->known_capacity, p.dflash_tap->verify_capacity,
        p.dflash_tap->slot_count, p.dflash_tap->slot_width, p.dflash_tap->gpu_charged_bytes, p.dflash_tap->tap_dtype}
        : StackDFlashTapMemory{};
}
StackDFlashCapture TextStack::last_dflash_capture() const {
    const auto& p = *impl_; p.check_thread();
    require(bool(p.dflash_tap), "DFlash tap is not prepared");
    return p.dflash_tap->last_capture;
}
#endif
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
void TextStack::prepare_known_qsa_rows(bool enabled) {
    auto& p = *impl_; p.check_thread(); p.check_known_policy();
    require(!p.known_qsa_rows_memory.prepared && !p.prefix && p.known_capacity == 8 &&
        !p.checkpoints && !p.verification && !p.verification8,
        "known QSA rows require one-time capacity8 preparation before checkpoints/verifiers");
    const AttentionLayerShape shape{p.shape.residual, p.shape.attention, p.shape.experts};
    bool attention = false;
    for (const auto& layer : p.weights.layers) if (const auto* w = std::get_if<AttentionLayerWeights>(&layer)) {
        static_cast<void>(attention_tile_dispatches(p.g, *w, 0, 1, shape, AttentionTileMode::core_and_q8,
            AttentionTileHcMode::combined));
        attention = true;
    }
    require(attention, "known QSA rows require an attention layer");
    const auto logical = attention_tile_scratch_bytes(shape);
    require(logical <= maximum_known_qsa_rows_bytes, "known QSA rows exceed fixed workspace budget");
    p.owned.reserve(p.owned.size() + 46); // No throwing owner append after allocation.
    prepare_attention_tile(p.g, AttentionTileHcMode::combined);
    const auto before = p.g.memory();
    auto scratch = allocate_attention_tile_scratch(p.g, shape);
    try {
        const auto after = p.g.memory();
        require(after.allocations == before.allocations + 46 && after.live_bytes >= before.live_bytes + logical &&
            after.live_bytes - before.live_bytes <= maximum_known_qsa_rows_bytes,
            "known QSA row allocation accounting/budget mismatch");
        p.keep(scratch.views()); p.known_qsa_rows = scratch;
        p.known_qsa_rows_memory = {true, enabled, logical, after.live_bytes - before.live_bytes, 46};
    } catch (...) { release_attention_tile_scratch(p.g, scratch); throw; }
}
StackKnownQsaRowsMemory TextStack::known_qsa_rows_memory() const {
    impl_->check_thread(); return impl_->known_qsa_rows_memory;
}
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
void TextStack::prepare_tiled_prefill512() {
    auto& p = *impl_;
    p.check_large_known_selector();
    p.prepare_known_tile_scratch();
}
bool TextStack::known_grouped_ffn() const { impl_->check_thread(); return impl_->grouped_known_enabled; }
void TextStack::configure_known_grouped_ffn(bool enabled) {
    auto& p = *impl_; p.check_large_known_selector();
    require(!enabled || !p.known_hc_rows, "private HC residual rows require ordinary FFN");
    p.grouped_known_enabled = enabled;
}
bool TextStack::known_layer_submissions() const { impl_->check_thread(); return impl_->known_layer_submit; }
void TextStack::configure_known_layer_submissions(bool enabled) {
    auto& p = *impl_; p.check_large_known_selector(); p.known_layer_submit = enabled;
}
bool TextStack::known_hc_residual_rows() const { impl_->check_thread(); return impl_->known_hc_rows; }
void TextStack::configure_known_hc_residual_rows(bool enabled) {
    auto& p = *impl_; p.check_large_known_selector();
    require(!enabled || (!p.grouped_known_enabled && !p.residual_reuse && !p.hc_q8_splits),
        "private HC residual rows require ordinary FFN, separate capacity512 policy and unsplit HC");
    p.known_hc_rows = enabled;
}
#endif
bool TextStack::known_residual_reuse() const { impl_->check_thread(); return impl_->residual_reuse; }
void TextStack::configure_known_residual_reuse(bool enabled) {
    auto& p = *impl_; p.check_thread();
    require(p.known_capacity == 8 && !p.prefix, "residual reuse switch requires prepared capacity eight and empty prefix");
    require(!enabled || !p.hc_q8_splits, "HC Q8 split policy does not support known residual reuse");
    p.check_known_policy();
    require(!p.checkpoints || enabled == p.residual_reuse, "prepared checkpoints pin residual reuse policy");
    require(!p.verification || enabled == p.residual_reuse, "prepared verification pins residual reuse policy");
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8 || enabled == p.residual_reuse, "prepared verification8 pins residual reuse policy");
#endif
    p.residual_reuse = enabled;
}
void TextStack::configure_execution(StackExecution execution) {
    auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_HC_EXACT
    require(p.hc_exact == HcExactMode::off || execution == StackExecution::direct, "private exact-HC refuses replay/indirect stack execution");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
    require(!p.wide_q8_exact || execution == StackExecution::direct, "private wide-Q8 refuses replay/indirect stack execution");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
    require(!p.wide_q8_many || execution == StackExecution::direct, "private wide-Q8-many refuses replay/indirect stack execution");
#endif
    require(uint32_t(execution) <= uint32_t(StackExecution::recurrent_replay), "unsupported stack execution mode");
    require(p.replay_prepared && !p.prefix, "stack execution switch requires a replay-prepared empty prefix");
    require(p.g.kernel_policy() == p.kernel_policy, "immutable replay kernel policy changed before execution switch");
    // This existing read-only graph API requires idle state and performs no
    // device work/allocation. Never change scheduling inside an active batch.
    static_cast<void>(p.g.last_profile());
    p.execution = execution;
}
NgramHistory TextStack::committed_history() const {
    const auto& p = *impl_; p.check_thread();
    return p.history;
}
NgramStep TextStack::lookup(uint32_t token) const {
    const auto& p = *impl_; p.check_thread();
    if (p.checkpoints) p.check_checkpoint_policy();
    if (p.known_capacity) p.check_known_policy();
    if (p.verification) p.check_verification_policy();
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    if (p.verification8) p.check_verification8_policy();
#endif
    require((!p.prefix && !p.replay_prepared) || p.g.kernel_policy() == p.kernel_policy,
        "kernel policy changed under an accepted prefix or immutable replay plan");
    require(p.prefix < p.shape.attention.capacity, "complete stack context capacity exceeded");
    return ngram_step(p.spec, p.policy.ngram, p.history, token);
}
std::vector<NgramStep> TextStack::lookups(std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread();
    require(p.known_capacity && !tokens.empty() && tokens.size() <= p.known_capacity,
        "known-token lookup exceeds explicit prepared capacity");
    p.check_known_policy();
    if (p.checkpoints) p.check_checkpoint_policy();
    if (p.verification) p.check_verification_policy();
    require(tokens.size() <= p.shape.attention.capacity - p.prefix, "known-token prefill exceeds context capacity");
    std::vector<NgramStep> staged; staged.reserve(tokens.size()); auto history = p.history;
    for (auto token : tokens) {
        auto next = ngram_step(p.spec, p.policy.ngram, history, token);
        history = next.next; staged.push_back(std::move(next));
    }
    return staged;
}
StackResult TextStack::step(uint32_t token, std::span<const float> row, std::span<const float> memory) {
#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_GROUPED_MM_F32)
    auto& p = *impl_; p.check_thread();
    if (p.g.verify_nax() && p.g.verify_canonical() &&
        p.sampled_verification_prepared && p.verification8 && !p.checkpoints &&
        !p.pending_verification && p.execution == StackExecution::direct &&
        (bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
         || bool(p.dflash_tap)
#endif
        ) && p.prefix < p.shape.attention.capacity
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        && (!p.chunked || !p.chunked->live || !p.chunked->live->staging())
#endif
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        && !p.g.carrier_diagnostic_active() && !p.g.carrier_capture_enabled()
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
        && !p.g.qsa_route_attribution_enabled()
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
        && !p.g.gdn_route_attribution_enabled()
#endif
        ) {
        const auto kp = p.g.kernel_policy();
        std::vector<float> single_logits;
        struct SingleRowCapture {
            std::vector<float>* dst;
            static uint32_t choose(void* raw, const StackSampledVerificationRows& evaluated) {
                auto& self = *static_cast<SingleRowCapture*>(raw);
                self.dst->assign(evaluated.logits[0].begin(), evaluated.logits[0].end());
                return 1u;
            }
        } capture{&single_logits};
        const auto verified = verify_sampled_bounded(
            std::span<const uint32_t>(&token, 1), row, memory, p.prefix,
            {SingleRowCapture::choose, &capture, false}, {}, 2u);
        p.kernel_policy = kp;
        return {std::move(single_logits), verified.verification, verified.position, true};
    }
#endif
    return step_with_logits(token, row, memory, true);
}
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
StackResult TextStack::step_masked_pair(uint32_t token, std::span<const float> row, std::span<const float> memory,
                                        std::span<const float> pad_row, std::span<const float> pad_memory) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.sampled_verification_prepared && !p.checkpoints && p.prefix < p.shape.attention.capacity &&
            p.shape.attention.capacity - p.prefix >= 2, "masked verification requires a spare context row");
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_QSA_SPARSE)
    require(!p.g.qsa_route_attribution_enabled(), "masked verification refuses QSA route attribution");
#endif
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && defined(TOKSPUR_PRIVATE_GDN_PORTED)
    require(!p.g.gdn_route_attribution_enabled(), "masked verification refuses GDN route attribution");
#endif
    const auto channels = p.shape.residual.channels;
    require(pad_row.size() == channels && pad_memory.size() == p.shape.memory.embedding,
            "masked verification padding shape mismatch");
    require_all_finite(pad_row, "nonfinite padding token embedding");
    require_all_finite(pad_memory, "nonfinite padding lookup embedding");
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    if (p.g.verify_nax() && p.g.verify_canonical() && p.verification8 &&
        !p.pending_verification && p.execution == StackExecution::direct
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        && !p.g.carrier_diagnostic_active() && !p.g.carrier_capture_enabled()
#endif
        ) {
        return step(token, row, memory);
    }
#endif
    // Borrow the second row of the already charged verifier. The active lane
    // retains the ordinary step bindings, including the output and tap buffers.
    auto& v = *p.verification8;
    const auto width = uint64_t(p.shape.residual.branches) * channels;
    const MaskedLane pad{{p.known_row(v.streams, width, 1), p.known_row(v.second, width, 1)},
                         p.known_row(v.embeddings, pad_memory.size(), 1), p.known_row(v.logits, p.shape.vocabulary, 1)};
    auto host = std::span(v.host_streams).subspan(width, width);
    for (uint32_t b = 0; b < p.shape.residual.branches; ++b)
        std::copy(pad_row.begin(), pad_row.end(), host.begin() + uint64_t(b) * channels);
    p.invalidate_aliased_final_hc(v.streams, v.second);
    p.g.write(pad.streams[0], std::as_bytes(host));
    p.g.write(pad.embedding, std::as_bytes(pad_memory));
    return step_with_logits(token, row, memory, true, &pad);
}
#endif
StackResult TextStack::step_with_logits(uint32_t token, std::span<const float> row, std::span<const float> memory,
                                        bool emit_logits, const MaskedLane* pad) {
    auto& p = *impl_; p.check_thread(); const auto candidate = lookup(token);
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    require(!p.chunked || !p.chunked->live || !p.chunked->live->staging(), "live suffix awaiting completion");
#endif
    const auto kernel_policy = p.g.kernel_policy();
    require(row.size() == p.shape.residual.channels && memory.size() == p.shape.memory.embedding, "stack embedding input shape mismatch");
    require_all_finite(row, "nonfinite token embedding");
    require_all_finite(memory, "nonfinite lookup embedding");
    for (uint32_t b = 0; b < p.shape.residual.branches; ++b) std::copy(row.begin(), row.end(), p.host_streams.begin() + uint64_t(b) * row.size());
    p.invalidate_aliased_final_hc(p.token_streams, p.second_streams);
    p.g.write(p.token_streams, std::as_bytes(std::span(p.host_streams))); p.g.write(p.embedding, std::as_bytes(memory));
    const auto allocations = p.g.memory().allocations;
    const auto expected = (pad ? 2 : 1) * p.expected_dispatches() - (emit_logits ? 0 : p.final_dispatches()) + p.dflash_tap_dispatches();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && (defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
    const bool route_step_rollback = p.chunked && (
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
        p.g.qsa_route_attribution_enabled() ||
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
        p.g.gdn_route_attribution_enabled() ||
#endif
        false);
    std::array<GraphCopy, 384> qsa_route_save{}, qsa_route_restore{};
    const auto qsa_route_copies = route_step_rollback ? p.chunked_cache_copies(1, qsa_route_save, qsa_route_restore) : 0;
    if (qsa_route_copies) p.g.copy(std::span(qsa_route_save).first(qsa_route_copies));
#endif
    try {
        const auto orientation = p.execution == StackExecution::recurrent_replay ? p.physical_orientation() : 0;
        if (p.execution == StackExecution::indirect_compatible) p.g.begin_indirect_compatible(); else p.g.begin();
        size_t next_run = 0;
        for (size_t i = 0; i < p.weights.layers.size();) {
            if (p.execution == StackExecution::recurrent_replay && next_run < p.runs.size() && p.runs[next_run].begin == i) {
                const auto& run = p.runs[next_run++]; p.g.execute_capture(run.captures[orientation]); i = run.end;
            } else {
                // Position-dependent QSA projections/cache work remains dynamic
                // between captured runs, in this same begin/submit transaction.
                // Neither lane reads candidate state. At this same prefix the
                // active lane overwrites next-state scratch and the uncommitted
                // QSA row (and any completed index block) before consuming it.
                if (pad) p.encode_layer(i, false, pad);
                p.encode_layer(i);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
                if (p.dflash_tap) p.encode_dflash_tap_layer(i, p.layer_output(i), p.dflash_tap->verify_gpu, 1);
#endif
                ++i;
            }
        }
        const auto streams = p.layer_output(p.weights.layers.size() - 1);
        if (pad) {
            encode_mixer(p.g, p.weights.mixer, p.m, pad->streams[p.weights.layers.size() % 2],
                         p.shape.residual, p.policy.attention.rms_epsilon);
            p.g.gemv(p.weights.output.encoding, p.weights.output.view, p.m.mixed, pad->logits, p.shape.residual.channels, p.shape.vocabulary);
        }
        if (emit_logits) {
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
            p.g.set_task4_profile_tag({Task4ProfilePhase::decode_mixer, -1, p.prefix, 1});
#endif
            encode_mixer(p.g, p.weights.mixer, p.m, streams, p.shape.residual, p.policy.attention.rms_epsilon);
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
            p.g.set_task4_profile_tag({Task4ProfilePhase::decode_output, -1, p.prefix, 1});
#endif
            p.g.gemv(p.weights.output.encoding, p.weights.output.view, p.m.mixed, p.logits, p.shape.residual.channels, p.shape.vocabulary);
        }
        const auto batch = p.g.submit();
        require(batch.dispatches == expected + p.diagnostic_route_dispatches() && batch.capture_executes == (p.execution == StackExecution::recurrent_replay ? p.runs.size() : 0) &&
            p.g.memory().allocations == allocations, "full stack dispatch/allocation/capture invariant failed");
        std::vector<float> logits;
        if (emit_logits) {
            const auto bytes = p.g.read(p.logits); logits.resize(p.shape.vocabulary); std::memcpy(logits.data(), bytes.data(), bytes.size());
            require_all_finite(logits, "nonfinite target logits");
        }
        p.capture_final_hc(streams, 1);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            require_all_finite_dflash_tap(*p.dflash_tap, p.g.host_floats(p.dflash_tap->verify_gpu), 1, "nonfinite DFlash2 tap");
        }
#endif
        // No fallible work after publication. Returning/moving the prepared
        // vector, view swaps, scalar prefix and fixed-array assignment cannot throw.
        const auto position = p.prefix; p.publish_pairs(); p.history = candidate.next; p.kernel_policy = kernel_policy; ++p.prefix;
        p.last_known_final_streams_steps = 1u; p.last_known_final_streams_prefix = p.prefix;
        p.publish_final_hc(1);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) p.publish_dflash_tap(p.dflash_tap->verify_gpu, 1);
#endif
        return {std::move(logits), batch, position, emit_logits};
    } catch (...) {
        p.clear_final_hc_candidate();
        try { p.g.abort(); } catch (const FormatError&) {}
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && (defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
        if (qsa_route_copies) p.g.copy(std::span(qsa_route_restore).first(qsa_route_copies));
#endif
        throw;
    }
}
StackResult TextStack::step_known(std::span<const uint32_t> tokens, std::span<const float> rows, std::span<const float> memory, bool emit_logits) {
    return step_known(tokens, rows, memory, emit_logits, nullptr);
}
StackResult TextStack::step_known(std::span<const uint32_t> tokens, std::span<const float> rows, std::span<const float> memory, bool emit_logits, std::optional<CommandTiming>* timing) {
    auto result = step_known_range(tokens, rows, memory, emit_logits, timing, 0);
    require(result.has_value(), "ordinary prefill paused");
    return std::move(*result);
}

std::optional<StackResult> TextStack::step_known_range(std::span<const uint32_t> tokens, std::span<const float> rows,
        std::span<const float> memory, bool emit_logits, std::optional<CommandTiming>* timing, [[maybe_unused]] uint32_t groups) {
    if (timing) timing->reset();
    auto& p = *impl_; p.check_thread();
    bool resume = false;
    size_t first_layer = 0, end_layer = p.weights.layers.size();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    auto* packet = p.chunked && p.chunked->live ? &p.chunked->live->suffix : nullptr;
    require(groups || !packet || !packet->steps, "paused live suffix owns prefill scratch");
    if (groups) {
        require(packet && !p.known_layer_submit, "invalid split prefill policy");
        resume = packet->steps != 0;
        first_layer = packet->layers;
        // Independent prompts keep the measured cuts. An inherited suffix spends its first turn on the restore and one layer.
        if (groups > 6) {
            const auto cuts = fresh_turns::ends(p.weights.layers.size());
            require(packet->completed < groups && fresh_turns::eligible(p.weights.layers.size(), tokens.size(), groups),
                    "invalid fresh split");
            end_layer = cuts[packet->completed];
        } else end_layer = 1 + (p.weights.layers.size() - 1) * packet->completed / (groups - 1);
    }
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    const bool has_prefill_tap = bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        || bool(p.dflash_tap)
#endif
        ;
    require(emit_logits || (p.chunked && has_prefill_tap), "deferred logits require prepared chunked input and final HC or DFlash tap");
#else
    require(emit_logits, "deferred logits require the explicit input512 build");
#endif
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    if (p.chunked && tokens.size() == 1) {
#if defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS) && (defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
        if (
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
            p.g.qsa_route_attribution_enabled() ||
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
            p.g.gdn_route_attribution_enabled() ||
#endif
            false) return step_with_logits(tokens.front(), rows, memory, emit_logits);
#endif
        static_cast<void>(lookup(tokens.front()));
        require(rows.size() == p.shape.residual.channels && memory.size() == p.shape.memory.embedding, "stack embedding input shape mismatch");
        require_all_finite(rows, "nonfinite token embedding");
        require_all_finite(memory, "nonfinite lookup embedding");
        // A single input uses the same native arithmetic as ordinary decoding. The chunk transaction still owns full physical cache rollback.
        std::array<GraphCopy, 384> save{}, restore{}; const auto count = p.chunked_cache_copies(1, save, restore);
        if (count) p.g.copy(std::span(save).first(count));
        try { return step_with_logits(tokens.front(), rows, memory, emit_logits); }
        catch (...) { if (count) p.g.copy(std::span(restore).first(count)); throw; }
    }
#endif
    const auto staged = lookups(tokens);
    const auto steps = uint32_t(tokens.size());
    const auto channels = p.shape.residual.channels;
    const auto width = uint64_t(p.shape.residual.branches) * channels;
    if (!resume) {
        require(rows.size() == checked_mul(steps, channels) && memory.size() == checked_mul(steps, p.shape.memory.embedding),
            "known-token flattened embedding input shape mismatch");
        require_all_finite(rows, "nonfinite known-token embedding");
        require_all_finite(memory, "nonfinite known-token lookup embedding");
    }
    const bool last_layer_cache_only =
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        p.can_cache_only_last_known_layer(steps, emit_logits, groups);
#else
        false;
#endif
    const auto expected = p.known_dispatches(steps, last_layer_cache_only, groups > 6) - (emit_logits ? 0 : p.final_dispatches()) + p.dflash_tap_dispatches();
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
    require(!p.g.task4_profile_reserved() || expected <= 16384, "Task4 full-packet profile exceeds counter capacity; splitting refused");
#endif
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    std::array<GraphCopy, 384> cache_save{}, cache_restore{};
    const auto cache_copies = p.chunked_cache_copies(steps, cache_save, cache_restore, groups != 0);
#endif
    std::vector<float> logits(emit_logits && end_layer == p.weights.layers.size() ? p.shape.vocabulary : 0);
    if (!resume) {
        for (uint32_t t = 0; t < steps; ++t) for (uint32_t b = 0; b < p.shape.residual.branches; ++b) {
            const auto row = rows.subspan(uint64_t(t) * channels, channels);
            std::copy(row.begin(), row.end(), p.known_host_streams.begin() + uint64_t(t) * width + uint64_t(b) * channels);
        }
        p.invalidate_aliased_final_hc(p.known_streams, p.known_second);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        if (p.g.prefill_dense_nax() || p.g.prefill_grouped_nax()) {
            const uint64_t stream_floats = checked_mul(uint64_t(steps), width);
            p.g.write(p.g.slice(p.known_streams, 0, checked_mul(stream_floats, 4)), std::as_bytes(std::span(p.known_host_streams).first(stream_floats)));
        } else
#endif
        {
            p.g.write(p.known_streams, std::as_bytes(std::span(p.known_host_streams)));
        }
        p.g.write(p.g.slice(p.known_embeddings, 0, checked_mul(memory.size(), 4)), std::as_bytes(memory));
    }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
    if (p.known_capacity == 512
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        && !p.chunked
#endif
    ) p.prepare_known_tile_scratch();
#endif
    const auto allocations = p.g.memory().allocations;
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    if (!resume && cache_copies) p.g.copy(std::span(cache_save).first(cache_copies));
#endif
    try {
        BatchResult batch{};
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (resume) batch = packet->batch;
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
        const auto logical_started = p.known_layer_submit ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
#endif
        const auto accumulate = [&](const BatchResult& part, size_t first, size_t end) {
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            batch.dispatches = checked_add(batch.dispatches, part.dispatches);
            batch.capture_executes = checked_add(batch.capture_executes, part.capture_executes);
            batch.wall_ms += part.wall_ms; batch.gpu_ms += part.gpu_ms;
#else
            batch = part;
#endif
            // begin() clears the counters, so report each submission with its own timings before encoding the next one.
            const auto& profile = p.g.last_profile();
            if (!profile.timings_valid || !std::getenv("TOKSPUR_DUMP_VERIFY_PROFILE")) return;
            size_t group = 1, count = 1;
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
            if (groups) { group = packet->completed + 1; count = groups; }
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            if (p.known_layer_submit) { group = first + 1; count = end_layer + 1; }
#endif
            std::map<std::string, std::pair<uint32_t, double>> agg;
            for (const auto& kt : profile.kernels) {
                auto& e = agg[kt.kernel];
                e.first += 1;
                e.second += kt.milliseconds;
            }
            std::cerr << "PREFILL_PROFILE sampled_ms=" << profile.sampled_milliseconds
                      << " gpu_ms=" << part.gpu_ms << " dispatches=" << part.dispatches
                      << " rows=" << steps << " group=" << group << " groups=" << count
                      << " first_layer=" << first << " end_layer=" << end;
            for (const auto& [kname, kv] : agg) {
                std::cerr << " " << kname << "=" << kv.first << ":" << kv.second;
            }
            std::cerr << "\n";
        };
        p.g.begin();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (p.chunked && p.chunked->live) p.chunked->live->use_suspended_banks();
#endif
        for (size_t i = first_layer; i < end_layer; ++i) {
            const bool layer_cache_only = last_layer_cache_only && (i + 1 == p.weights.layers.size());
            p.encode_known_layer(i, steps, layer_cache_only, groups > 6);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
            if (p.dflash_tap) p.encode_dflash_tap_layer(i, i % 2 ? p.known_streams : p.known_second, p.dflash_tap->known_gpu, steps);
#endif
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
            if (p.known_layer_submit) {
                accumulate(p.g.submit(), i, i + 1);
                p.g.begin();
            }
#endif
        }
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (end_layer != p.weights.layers.size()) {
            accumulate(p.g.submit(), first_layer, end_layer);
            require(batch.dispatches < expected && !batch.capture_executes && p.g.memory().allocations == allocations,
                    "partial live suffix invariant failed");
            if (!resume) {
                const auto& live = *p.chunked->live;
                packet->slot = live.active;
                packet->epoch = live.slots[live.active].state.borrowed_epoch;
                packet->base = p.prefix;
                packet->steps = steps;
                packet->groups = groups;
                packet->marker = p.chunked->point.capturing;
                std::copy(tokens.begin(), tokens.end(), packet->tokens.begin());
            }
            packet->layers = end_layer;
            ++packet->completed;
            packet->batch = batch;
            return std::nullopt;
        }
#endif
        const auto last_streams = p.weights.layers.size() % 2 ? p.known_second : p.known_streams;
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (p.chunked && p.chunked->point.capturing && p.chunked->point.hc.owner)
            p.g.copy_words(p.known_row(last_streams, width, p.chunked->point.capturing - 1), p.chunked->point.hc);
#endif
        if (emit_logits) {
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
            p.g.set_task4_profile_tag({Task4ProfilePhase::prefill_mixer, -1, p.prefix + steps - 1, 1});
#endif
            encode_mixer(p.g, p.weights.mixer, p.m, p.known_row(last_streams, width, steps - 1), p.shape.residual, p.policy.attention.rms_epsilon);
#ifdef TOKSPUR_PRIVATE_TASK4_PROFILE
            p.g.set_task4_profile_tag({Task4ProfilePhase::prefill_output, -1, p.prefix + steps - 1, 1});
#endif
            p.g.gemv(p.weights.output.encoding, p.weights.output.view, p.m.mixed, p.logits, channels, p.shape.vocabulary);
        }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
        accumulate(p.g.submit(p.known_layer_submit ? nullptr : timing), p.known_layer_submit ? end_layer : first_layer, end_layer);
        if (p.known_layer_submit)
            batch.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - logical_started).count();
#else
        accumulate(p.g.submit(timing), first_layer, end_layer);
#endif
        require(batch.dispatches == expected && batch.capture_executes == 0 && p.g.memory().allocations == allocations,
            "known-token full stack dispatch/allocation/capture invariant failed");
        if (emit_logits) {
            const auto bytes = p.g.read(p.logits); std::memcpy(logits.data(), bytes.data(), bytes.size());
            require_all_finite(logits, "nonfinite known-token target logits");
        }
        if (p.final_hc_gpu_mode) {
            require_all_finite(std::span<const float>(p.g.host_floats(last_streams), uint64_t(steps) * width),
                "nonfinite final HC residual tap");
            p.capture_final_hc_gpu_only(last_streams, steps);
        } else {
            p.capture_final_hc(last_streams, steps);
        }
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            require_all_finite_dflash_tap(*p.dflash_tap, p.g.host_floats(p.dflash_tap->known_gpu), steps, "nonfinite DFlash2 tap");
        }
#endif
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (groups) *packet = {};
#endif
        // Every candidate is complete. No fallible operation may follow this
        // all-N publication; no partial acceptance/verification contract exists.
        const auto position = p.prefix; p.publish_pairs(); p.history = staged.back().next; p.prefix += steps;
        if (last_layer_cache_only) {
            p.last_known_final_streams_steps = 0; p.last_known_final_streams_prefix = 0;
        } else {
            p.last_known_final_streams_steps = steps; p.last_known_final_streams_prefix = p.prefix;
        }
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (p.chunked && p.chunked->point.capturing) {
            auto& point = p.chunked->point;
            point.history = staged[point.capturing - 1].next;
            point.position = position + point.capturing;
        }
#endif
        p.publish_final_hc(steps);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) p.publish_dflash_tap(p.dflash_tap->known_gpu, steps);
#endif
        return StackResult{std::move(logits), batch, position, emit_logits};
    } catch (...) {
        if (timing) timing->reset();
        p.clear_final_hc_candidate();
        try { p.g.abort(); } catch (const FormatError&) {}
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
        if (cache_copies) p.g.copy(std::span(cache_restore).first(cache_copies));
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
        if (groups) *packet = {};
#endif
#endif
        throw;
    }
}
void TextStack::reset() { static_cast<void>(reset_state()); }
uint64_t TextStack::reset_state() {
    uint64_t transferred = 0;
    auto& p = *impl_; p.check_thread(); const auto empty = empty_ngram_history(p.spec);
    if (p.checkpoints) p.check_checkpoint_policy();
    if (p.known_capacity) p.check_known_policy();
    if (p.verification) p.check_verification_policy();
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    if (p.verification8) p.check_verification8_policy();
#endif
    const auto kernel_policy = p.g.kernel_policy();
    require(!p.replay_prepared || kernel_policy == p.kernel_policy,
        "immutable replay kernel policy changed; construct a new stack for a different policy");
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    if (p.chunked && p.chunked->live) {
        auto& live = *p.chunked->live;
        require(!live.slots[live.active].state.family.borrowers, "cannot replace a borrowed live root");
    }
#endif
    const auto clear = [&](GpuView v) { p.g.write(v, std::as_bytes(std::span(p.zero)).first(v.bytes)); };
    // Clear candidates, never accepted state. A refusal before publication
    // leaves the previous composite prefix intact. Old KV rows are ignored at 0.
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) { clear(r->next.matrix); clear(r->next.convolution); }
        else clear(std::get<AttentionPair>(state).next);
    }
    clear(p.next_memory);
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    if (p.chunked && p.chunked->live) {
        auto& live = *p.chunked->live;
        if (live.staging() && live.suffix.groups > 6 && !p.prefix) live.suffix = {};
        transferred = p.bind_live_tail(true);
    }
#endif
    p.invalidate_prefill_point(); p.publish_pairs(); p.history = empty; p.kernel_policy = kernel_policy; p.prefix = 0;
    p.invalidate_output_taps();
    p.invalidate_checkpoints();
    return transferred;
}
void TextStack::prepare_transient_verification(uint64_t budget) {
    auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    require(!p.chunked, "chunked prefill refuses checkpoint or ordinary verifier stores");
#endif
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
    require(!p.known_qsa_rows_memory.prepared, "known QSA row spike does not admit verifier composition");
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
    require(!p.verification8_branch_reuse, "branch-verifier consent refuses the old depth-two store");
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8, "old and eight-row verification stores are mutually exclusive");
#endif
    require(!p.hc_q8_splits, "HC Q8 split policy does not support speculative verification");
    require(!p.verification && !p.prefix && budget && budget <= maximum_stack_verification_budget,
        "verification preparation requires empty unprepared stack and bounded budget");
    p.check_known_policy();
    if (p.checkpoints) p.check_checkpoint_policy();
    for (const auto& layer : p.weights.layers) if (const auto* w = std::get_if<RecurrentWeights>(&layer)) {
        const auto& a = w->attention;
        require(a.qkv.encoding == 8 && a.gate.encoding == 8 && a.output.encoding == 8 &&
            (a.alpha.encoding == 0 || a.alpha.encoding == 30) && a.beta.encoding == a.alpha.encoding, "verification requires Q8 recurrent projections and F32 or BF16 gates");
    }
    const auto width = uint64_t(p.shape.residual.branches) * p.shape.residual.channels;
    const auto host_minimum = checked_add(sizeof(VerificationStore), checked_mul(3ull * p.shape.vocabulary + 2 * width, 4));
    require(host_minimum < budget, "verification host storage exceeds explicit budget");
    auto store = std::make_unique<VerificationStore>();
    store->tapes.resize(p.states.size()); store->first_sums.resize(p.states.size());
    store->owned.reserve(p.states.size() * 6 + 50);
    store->host_streams.resize(2 * width);
    for (auto& row : store->host_logits) row.resize(p.shape.vocabulary);
    for (auto& row : store->lookup_rows) row.resize(p.spec.offsets.size());
    store->host_charged_bytes = sizeof(VerificationStore) + store->tapes.capacity() * sizeof(GdnCoreTape) +
        (store->first_sums.capacity() + store->owned.capacity()) * sizeof(GpuView) + store->host_streams.capacity() * sizeof(float);
    for (const auto& row : store->host_logits) store->host_charged_bytes += row.capacity() * sizeof(float);
    for (const auto& row : store->lookup_rows) store->host_charged_bytes += row.capacity() * sizeof(uint64_t);
    require(store->host_charged_bytes < budget, "verification host capacities exceed explicit budget");
    const auto before = p.g.memory().live_bytes;
    const auto admit = [&] {
        store->gpu_charged_bytes = p.g.memory().live_bytes - before;
        require(checked_add(store->gpu_charged_bytes, store->host_charged_bytes) <= budget,
            "actual verification allocations exceed separate transient budget");
    };
    const auto keep = [&](auto views) { for (auto v : views) store->owned.push_back(v); admit(); };
    const auto zeros = [&](uint64_t count, const char* label) {
        const auto view = p.g.zeros(checked_mul(count, 4), label); store->owned.push_back(view); admit(); return view;
    };
    try {
        store->streams = zeros(2 * width, "verification branch rows");
        store->second = zeros(2 * width, "verification alternating rows");
        store->memory_streams = zeros(2 * width, "verification PLE output rows");
        store->embeddings = zeros(2ull * p.shape.memory.embedding, "verification lookup rows");
        store->first_memory = zeros(p.current_memory.bytes / 4, "verification first PLE history");
        store->logits = zeros(2ull * p.shape.vocabulary, "verification two target logit rows");
        bool recurrent = false;
        for (size_t i = 0; i < p.states.size(); ++i) {
            if (std::holds_alternative<RecurrentPair>(p.states[i])) {
                recurrent = true; store->tapes[i] = allocate_gdn_core_tape(p.g, p.shape.recurrent, 2);
                keep(store->tapes[i].views());
                for (auto view : store->tapes[i].views()) store->tape_payload_bytes += view.bytes;
            } else store->first_sums[i] = zeros(p.shape.attention.index_width, "verification first QSA partial sum");
        }
        if (recurrent) {
            store->recurrent = allocate_recurrent_tile_scratch(p.g, {p.shape.residual, p.shape.recurrent, p.shape.experts}, 2);
            keep(store->recurrent.views());
            store->replay = allocate_gdn_core_replay_scratch(p.g, p.shape.recurrent, 2);
            keep(std::array{store->replay.convolution_output, store->replay.delta_output});
            p.g.prepare_q8_matvec_many(2); p.g.prepare_gdn_tiles(32);
        }
        admit();
    } catch (...) {
        for (auto i = store->owned.rbegin(); i != store->owned.rend(); ++i) p.g.release(*i);
        throw;
    }
    store->kernel_policy = p.g.kernel_policy(); store->residual_reuse = p.residual_reuse;
    p.verification = std::move(store);
}
StackVerificationMemory TextStack::verification_memory() const {
    const auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    if (p.verification8) { const auto& v = *p.verification8; return {true, v.gpu_charged_bytes, v.host_charged_bytes, v.tape_payload_bytes}; }
#endif
    if (!p.verification) return {};
    const auto& v = *p.verification;
    return {true, v.gpu_charged_bytes, v.host_charged_bytes, v.tape_payload_bytes};
}
std::array<StackVerificationLookup, 2> TextStack::verification_lookups(std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification_policy();
    require(tokens.size() == 2 && p.prefix <= p.shape.attention.capacity &&
        tokens.size() <= p.shape.attention.capacity - p.prefix, "verification requires two tokens within context");
    auto& v = *p.verification;
    const auto first = ngram_step(p.spec, p.policy.ngram, p.history, tokens[0], v.lookup_rows[0]);
    const auto second = ngram_step(p.spec, p.policy.ngram, first, tokens[1], v.lookup_rows[1]);
    return {{{first, v.lookup_rows[0]}, {second, v.lookup_rows[1]}}};
}
StackVerificationResult TextStack::verify_greedy2(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    std::span<const float> committed_logits, uint32_t remaining_outputs,
    std::span<const uint32_t> stops, StackVerificationCancellation cancellation) {
    const auto started = std::chrono::steady_clock::now();
    auto& p = *impl_; p.check_thread(); p.check_verification_policy();
    if (p.checkpoints) p.check_checkpoint_policy();
    const auto staged = verification_lookups(tokens);
    require(p.prefix && committed_prefix == p.prefix && committed_logits.size() == p.shape.vocabulary,
        "verification requires matching authoritative committed logits/prefix");
    const auto first_id = greedy_id(committed_logits);
    require(stops.size() <= p.shape.vocabulary, "verification stop-list bound");
    for (auto id : stops) require(id < p.shape.vocabulary, "verification stop outside vocabulary");
    const auto channels = p.shape.residual.channels;
    const auto width = uint64_t(p.shape.residual.branches) * channels;
    require(rows.size() == 2ull * channels && memory.size() == 2ull * p.shape.memory.embedding,
        "verification flattened input shape mismatch");
    require_all_finite(rows, "nonfinite verification token embedding");
    require_all_finite(memory, "nonfinite verification lookup embedding");
    auto& v = *p.verification;
    std::copy(committed_logits.begin(), committed_logits.end(), v.host_logits[0].begin());
    StackVerificationResult result{0, p.prefix, v.host_logits[0]};
    result.source_logits[0] = committed_logits[first_id];
    p.pending_verification = true;
    struct Pending { bool& value; ~Pending() { value = false; } } pending{p.pending_verification};
    const auto poll = [&] {
        require(!cancellation.requested || !cancellation.requested(cancellation.context), "greedy verification cancelled before publication");
        p.check_verification_policy();
    };
    try {
        poll();
        if (remaining_outputs < 2 || tokens[0] != first_id || std::find(stops.begin(), stops.end(), tokens[0]) != stops.end()) {
            result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            return result;
        }
        for (uint32_t t = 0; t < 2; ++t) for (uint32_t b = 0; b < p.shape.residual.branches; ++b)
            std::copy_n(rows.begin() + uint64_t(t) * channels, channels, v.host_streams.begin() + uint64_t(t) * width + uint64_t(b) * channels);
        p.invalidate_aliased_final_hc(v.streams, v.second);
        p.g.write(v.streams, std::as_bytes(std::span(v.host_streams)));
        p.g.write(v.embeddings, std::as_bytes(memory));
        const auto allocations = p.g.memory().allocations;
        const auto expected = p.legacy_known_dispatches(2) + p.final_dispatches();
        p.g.begin();
        for (size_t i = 0; i < p.weights.layers.size(); ++i) p.encode_verification_layer(i);
        const auto streams = p.weights.layers.size() % 2 ? v.second : v.streams;
        for (uint32_t t = 0; t < 2; ++t) {
            encode_mixer(p.g, p.weights.mixer, p.m, p.known_row(streams, width, t), p.shape.residual, p.policy.attention.rms_epsilon);
            p.g.gemv(p.weights.output.encoding, p.weights.output.view, p.m.mixed,
                p.known_row(v.logits, p.shape.vocabulary, t), channels, p.shape.vocabulary);
        }
        result.verification = p.g.submit();
        require(result.verification.dispatches == expected && !result.verification.capture_executes &&
            p.g.memory().allocations == allocations, "verification dispatch/allocation invariant failed");
        for (uint32_t t = 0; t < 2; ++t) {
            p.g.read(p.known_row(v.logits, p.shape.vocabulary, t), std::as_writable_bytes(std::span(v.host_logits[t + 1])));
            static_cast<void>(greedy_id(v.host_logits[t + 1]));
        }
        result.accepted = tokens[1] == greedy_id(v.host_logits[1]) ? 2 : 1;
        if (result.accepted == 2) result.source_logits[1] = v.host_logits[1][tokens[1]];
        poll(); // Forward work is drained; accepted banks are still untouched.
        if (result.accepted == 1) {
            uint64_t recurrent_layers = 0;
            for (const auto& state : p.states) recurrent_layers += std::holds_alternative<RecurrentPair>(state);
            if (recurrent_layers) {
                p.g.begin();
                for (size_t i = 0; i < p.states.size(); ++i) if (const auto* r = std::get_if<RecurrentPair>(&p.states[i]))
                    encode_gdn_core_tape_prefix(p.g, std::get<RecurrentWeights>(p.weights.layers[i]).attention.convolution,
                        v.tapes[i], r->current, r->next, v.replay, p.shape.recurrent, {2, 1});
                result.recovery = p.g.submit();
                require(result.recovery.dispatches == recurrent_layers * 2 && !result.recovery.capture_executes &&
                    p.g.memory().allocations == allocations, "verification recovery invariant failed");
            }
            // Candidate-only copies have global alias validation before any
            // bytes change. No accepted state or complete QSA cache is copied.
            std::array<GraphCopy, 129> copies{}; size_t count = 0;
            copies[count++] = {v.first_memory, p.next_memory};
            for (size_t i = 0; i < p.states.size(); ++i) if (const auto* a = std::get_if<AttentionPair>(&p.states[i]))
                copies[count++] = {v.first_sums[i], a->next};
            p.g.copy(std::span(copies).first(count));
            poll();
        }
        result.logits = v.host_logits[result.accepted];
        p.capture_final_hc(streams, 2);
        result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        // QSA appended only rows P/P+1 and at most newly completed index rows.
        // Prefix bounds hide a rejected tail; future append overwrites it. Rows
        // below P and retained checkpoint ancestors are never changed.
        // ALL fallible work precedes composite bank/history/prefix publication.
        p.publish_pairs(); p.history = staged[result.accepted - 1].next; p.prefix += result.accepted;
        p.publish_final_hc(result.accepted);
        return result;
    } catch (...) { p.clear_final_hc_candidate(); try { p.g.abort(); } catch (const FormatError&) {} throw; }
}
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
void TextStack::prepare_sampled_verification2(uint64_t budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    , QsaVerifyRowsConfig qsa_rows
#endif
    ) {
    auto& p = *impl_; p.check_thread();
    const bool has_verify_tap = bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        || bool(p.dflash_tap)
#endif
        ;
    [[maybe_unused]] const bool allow_known_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.g.prefill_nax_4k();
#else
        false;
#endif
    require(has_verify_tap && !p.sampled_verification_prepared && !p.preparing_sampled_verification &&
        !p.checkpoints && !p.verification && !p.verification8 && !p.prefix && (p.known_capacity == 8
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        || ((p.known_capacity == 512 || p.known_capacity == 1024 || p.known_capacity == 2048 || (allow_known_4k && p.known_capacity == 4096)) && p.chunked && p.residual_reuse)
#endif
        ),
        "sampled verification requires final HC or DFlash tap and empty exclusive capacity8 stack");
    p.preparing_sampled_verification = true;
    struct Preparing { bool& value; ~Preparing() { value = false; } } preparing{p.preparing_sampled_verification};
    prepare_transient_verification8(budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        , qsa_rows
#endif
        );
    p.sampled_verification_prepared = true;
}
std::array<StackVerificationLookup, 2> TextStack::sampled_verification_lookups(
    std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.sampled_verification_prepared && !tokens.empty() && tokens.size() <= 2 &&
        p.prefix <= p.shape.attention.capacity && tokens.size() <= p.shape.attention.capacity - p.prefix,
        "sampled verification requires one or two inputs within context");
    std::array<StackVerificationLookup, 2> out{};
    auto history = p.history;
    for (size_t t = 0; t < tokens.size(); ++t) {
        history = ngram_step(p.spec, p.policy.ngram, history, tokens[t], p.verification8->lookup_rows[t]);
        out[t] = {history, p.verification8->lookup_rows[t]};
    }
    return out;
}
StackSampledVerificationResult TextStack::verify_sampled2(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    return verify_sampled_bounded(tokens, rows, memory, committed_prefix, selector, cancellation, 2);
}
#if defined(TOKSPUR_PRIVATE_SAMPLED_VERIFICATION_COST) || defined(TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2)
std::array<StackVerificationLookup, 3> TextStack::sampled_verification_cost_lookups(
    std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.sampled_verification_prepared && !tokens.empty() && tokens.size() <= 3 &&
        p.prefix <= p.shape.attention.capacity && tokens.size() <= p.shape.attention.capacity - p.prefix,
        "sampled COST requires one to three inputs within context");
    std::array<StackVerificationLookup, 3> out{}; auto history = p.history;
    for (size_t t = 0; t < tokens.size(); ++t) {
        history = ngram_step(p.spec, p.policy.ngram, history, tokens[t], p.verification8->lookup_rows[t]);
        out[t] = {history, p.verification8->lookup_rows[t]};
    }
    return out;
}
StackSampledVerificationResult TextStack::verify_sampled_cost3(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    return verify_sampled_bounded(tokens, rows, memory, committed_prefix, selector, cancellation, 3);
}
#endif
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2
std::array<StackVerificationLookup, 3> TextStack::sampled_verification_depth2_lookups(std::span<const uint32_t> tokens) const {
    return sampled_verification_cost_lookups(tokens);
}
StackSampledVerificationResult TextStack::verify_sampled_depth2(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    require(tokens.size() == 3, "depth-two MTP verification requires three target rows");
    return verify_sampled_bounded(tokens, rows, memory, prefix, selector, cancellation, 3);
}
std::array<StackVerificationLookup, 4> TextStack::sampled_verification_depth3_lookups(std::span<const uint32_t> tokens) const {
    require(tokens.size() == 4, "depth-three MTP lookup staging requires four target rows");
    const auto all = sampled_verification8_lookups(tokens);
    return {all[0], all[1], all[2], all[3]};
}
StackSampledVerificationResult TextStack::verify_sampled_depth3(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    require(tokens.size() == 4, "depth-three MTP verification requires four target rows");
    return verify_sampled_bounded(tokens, rows, memory, prefix, selector, cancellation, 4);
}
std::array<StackVerificationLookup, 8> TextStack::sampled_verification8_lookups(std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.sampled_verification_prepared && !tokens.empty() && tokens.size() <= 8 &&
        p.prefix <= p.shape.attention.capacity && tokens.size() <= p.shape.attention.capacity - p.prefix,
        "sampled verification8 requires one to eight inputs within context");
    std::array<StackVerificationLookup, 8> out{}; auto history = p.history;
    for (size_t t = 0; t < tokens.size(); ++t) {
        history = ngram_step(p.spec, p.policy.ngram, history, tokens[t], p.verification8->lookup_rows[t]);
        out[t] = {history, p.verification8->lookup_rows[t]};
    }
    return out;
}
StackSampledVerificationResult TextStack::verify_sampled8(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    return verify_sampled_bounded(tokens, rows, memory, committed_prefix, selector, cancellation, 8);
}
void TextStack::prepare_sampled_verification16(uint64_t budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    , QsaVerifyRowsConfig qsa_rows
#endif
    ) {
    auto& p = *impl_; p.check_thread();
    const bool has_verify_tap = bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        || bool(p.dflash_tap)
#endif
        ;
    const bool allow_known_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.g.prefill_nax_4k();
#else
        false;
#endif
    require(has_verify_tap && (!p.final_hc_tap || p.final_hc_tap->capacity >= 16) &&
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        (!p.dflash_tap || p.dflash_tap->verify_capacity >= 16) &&
#endif
        !p.sampled_verification_prepared && !p.preparing_sampled_verification &&
        !p.checkpoints && !p.verification && !p.verification8 && !p.prefix && (p.known_capacity == 8
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        || ((p.known_capacity == 512 || p.known_capacity == 1024 || p.known_capacity == 2048 || (allow_known_4k && p.known_capacity == 4096)) && p.chunked && p.residual_reuse)
#endif
        ),
        "sampled verification16 requires capacity>=16 final HC or DFlash tap and empty exclusive stack");
    p.preparing_sampled_verification = true;
    struct Preparing { bool& value; ~Preparing() { value = false; } } preparing{p.preparing_sampled_verification};
    prepare_transient_verification8_impl(budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        , qsa_rows
#endif
        , 16u, maximum_stack_verification16_budget);
    p.sampled_verification_prepared = true;
}
uint32_t TextStack::sampled_verification_capacity() const noexcept {
    const auto& p = *impl_;
    return (p.sampled_verification_prepared && p.verification8) ? p.verification8->capacity : 0u;
}
std::array<StackVerificationLookup, 16> TextStack::sampled_verification16_lookups(std::span<const uint32_t> tokens) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(p.sampled_verification_prepared && p.verification8->capacity >= 16 && !tokens.empty() && tokens.size() <= 16 &&
        p.prefix <= p.shape.attention.capacity && tokens.size() <= p.shape.attention.capacity - p.prefix,
        "sampled verification16 requires one to sixteen inputs within context");
    std::array<StackVerificationLookup, 16> out{}; auto history = p.history;
    for (size_t t = 0; t < tokens.size(); ++t) {
        history = ngram_step(p.spec, p.policy.ngram, history, tokens[t], p.verification8->lookup_rows[t]);
        out[t] = {history, p.verification8->lookup_rows[t]};
    }
    return out;
}
StackSampledVerificationResult TextStack::verify_sampled16(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation) {
    return verify_sampled_bounded(tokens, rows, memory, committed_prefix, selector, cancellation, 16);
}
#endif

StackSampledVerificationResult TextStack::verify_sampled_bounded(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    StackSampledVerificationSelector selector, StackVerificationCancellation cancellation, uint32_t maximum_rows) {
    const auto started = std::chrono::steady_clock::now();
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
    require(!p.chunked || !p.chunked->live || !p.chunked->live->staging(), "live suffix awaiting completion");
#endif
    require(!tokens.empty() && tokens.size() <= maximum_rows, "sampled transaction input count exceeds its explicit entry bound");
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2
    require(maximum_rows == 2 || maximum_rows == 3 || maximum_rows == 4 || maximum_rows == 8 ||
        (maximum_rows == 16 && p.verification8->capacity >= 16), "invalid sampled verification entry bound");
    const auto staged = maximum_rows == 16
        ? sampled_verification16_lookups(tokens)
        : [&] {
            std::array<StackVerificationLookup, 16> w{};
            const auto s8 = sampled_verification8_lookups(tokens);
            std::copy(s8.begin(), s8.end(), w.begin());
            return w;
        }();
#elif defined(TOKSPUR_PRIVATE_SAMPLED_VERIFICATION_COST)
    require(maximum_rows == 2 || maximum_rows == 3, "invalid sampled COST entry bound");
    const auto staged = sampled_verification_cost_lookups(tokens);
#else
    require(maximum_rows == 2, "production sampled verification remains width two");
    const auto staged = sampled_verification_lookups(tokens);
#endif
    const auto steps = uint32_t(tokens.size()), channels = p.shape.residual.channels, vocabulary = p.shape.vocabulary;
    const auto width = uint64_t(p.shape.residual.branches) * channels;
    const bool has_verify_tap = bool(p.final_hc_tap)
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        || bool(p.dflash_tap)
#endif
        ;
    require(has_verify_tap && p.sampled_verification_prepared && !p.checkpoints &&
        committed_prefix == p.prefix && selector.choose,
        "sampled verification requires matching committed prefix and selector");
    require(rows.size() == uint64_t(steps) * channels && memory.size() == uint64_t(steps) * p.shape.memory.embedding,
        "sampled verification flattened input shape mismatch");
    require_all_finite(rows, "nonfinite sampled token embedding");
    require_all_finite(memory, "nonfinite sampled lookup embedding");
    auto& v = *p.verification8;
    const auto logits = [&](uint32_t row) { return std::span(v.host_logits).subspan(uint64_t(row) * vocabulary, vocabulary); };
    StackSampledVerificationResult result;
    result.position = p.prefix;
    result.evaluated.position = p.prefix; result.evaluated.count = steps;
    result.evaluated.residual_width = uint32_t(width);
    p.pending_verification = true;
    struct Pending { bool& value; ~Pending() { value = false; } } pending{p.pending_verification};
    const auto poll = [&] {
        require(!cancellation.requested || !cancellation.requested(cancellation.context),
            "sampled verification cancelled before publication");
        p.check_verification8_policy();
    };
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && (defined(TOKSPUR_PRIVATE_KERNEL_QSA_F32) || defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
    // Explicit QSA/GDN diagnostics and ported arms own the bounded cache backup in both arms. Unselected serving is unchanged.
    std::array<GraphCopy,384> cache_save{},cache_restore{};
    const bool rollback_enabled =
#ifdef TOKSPUR_PRIVATE_KERNEL_QSA_F32
        p.g.kernel_step2_rollback_enabled() ||
#endif
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
        p.g.qsa_sparse_rollback_enabled() ||
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
        p.g.gdn_ported_rollback_enabled() ||
#endif
        false;
    const auto cache_copies=rollback_enabled?p.chunked_cache_copies(steps,cache_save,cache_restore):0;
    if(cache_copies)p.g.copy(std::span(cache_save).first(cache_copies));
#endif
    try {
        poll();
        for (uint32_t t = 0; t < steps; ++t) for (uint32_t b = 0; b < p.shape.residual.branches; ++b)
            std::copy_n(rows.begin() + uint64_t(t) * channels, channels,
                v.host_streams.begin() + uint64_t(t) * width + uint64_t(b) * channels);
        const bool use_verify_nax =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            p.g.verify_nax() && (steps >= 2u || p.g.verify_canonical());
#else
            false;
#endif
        p.invalidate_aliased_final_hc(v.streams, v.second);
        if (use_verify_nax) {
            const uint64_t stream_floats = uint64_t(steps) * width;
            p.g.write(p.g.slice(v.streams, 0, stream_floats * sizeof(float)),
                std::as_bytes(std::span(v.host_streams).first(stream_floats)));
        } else {
            p.g.write(v.streams, std::as_bytes(std::span(v.host_streams)));
        }
        p.g.write(p.g.slice(v.embeddings, 0, uint64_t(memory.size()) * sizeof(float)), std::as_bytes(memory));
        const auto allocations = p.g.memory().allocations;
        // The head and layer estimates use the same selected physical row widths.
        const uint32_t chunks = p.g.q8_many_chunks(steps);
        const bool use_topk = p.sampled_logit_topk && selector.allow_topk;
        const auto expected = (
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            use_verify_nax ? p.verify_nax_batch_dispatches(steps) :
#endif
            (
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
            p.verification8_dispatches(steps)
#else
            p.legacy_known_dispatches(steps, true)
#endif
            + uint64_t(steps - 1) * p.final_dispatches() - (steps - chunks))) + p.dflash_tap_dispatches() + (use_topk ? 2ull : 0ull);
#ifdef TOKSPUR_PRIVATE_MTP_DISPATCH_PROFILE
        p.g.set_mtp_profile_phase(MtpProfilePhase::verification);
#endif
        const auto streams = p.weights.layers.size() % 2 ? v.second : v.streams;
        BatchResult capture_parts{};
        uint64_t route_snapshot_dispatches = 0;
        // Keep work queued while the CPU encodes the rest of a verification
        // after a lane switch. These boundaries only submit encoded layers.
        // They do not split verification rows or publish a partial result.
        bool staged_verification = channels == qwen4_geometry.channels ||
            (use_verify_nax && channels == flash_next_geometry.channels);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        uint32_t capture_first_layer = 0;
#endif
        {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            VerifyNaxScopeGuard scope_guard(p.g, use_verify_nax, true);
#endif
            p.g.begin();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
            if (p.chunked && p.chunked->live) p.chunked->live->use_suspended_banks();
#endif
            for (size_t i = 0; i < p.weights.layers.size(); ++i) {
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
                p.g.set_carrier_diagnostic_layer(uint32_t(i));
#endif
                p.encode_verification8_layer(i, steps);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
                if (p.dflash_tap) p.encode_dflash_tap_layer(i, i % 2 ? v.streams : v.second, p.dflash_tap->verify_gpu, steps);
#endif
                const bool staged_split = staged_verification && (i + 1 == 8u || i + 1 == 20u);
                if ((use_verify_nax || channels == qwen4_geometry.channels) &&
                    p.verify_early_commit > 0 &&
                    (i + 1 == size_t(p.verify_early_commit) || staged_split) &&
                    i + 1 < p.weights.layers.size())
                    static_cast<void>(p.g.commit_partial());
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
                // Wide correctness captures are not timing evidence. Keep each
                // recorded batch bounded without changing the serving schedule.
                if (steps >= 5 && p.g.carrier_diagnostic_active() && p.g.carrier_capture_enabled() &&
                    (i + 1) % 16 == 0 && i + 1 < p.weights.layers.size()) {
                    const auto part = p.g.submit();
                    route_snapshot_dispatches += p.g.carrier_route_snapshot_dispatches(uint32_t(i + 1) - capture_first_layer, steps, capture_first_layer);
                    capture_first_layer = uint32_t(i + 1);
                    capture_parts.dispatches += part.dispatches; capture_parts.wall_ms += part.wall_ms;
                    capture_parts.gpu_ms += part.gpu_ms; capture_parts.capture_executes += part.capture_executes;
                    p.g.begin();
                }
#endif
            }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (p.g.verify_nax_active() && verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual, p.shape.residual, vocabulary)) {
                const bool final_prenorm = !p.weights.layers.empty() && p.verify8_boundary_fusion(p.weights.layers.size() - 1, steps).enabled;
                encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                    streams, v.mixed, v.logits, p.shape.residual, vocabulary, steps, p.policy.attention.rms_epsilon, final_prenorm);
            } else
#endif
            {
                for (uint32_t t = 0; t < steps; ++t) {
                    auto mixer = p.m; mixer.mixed = p.known_row(v.mixed, channels, t);
                    encode_mixer(p.g, p.weights.mixer, mixer, p.known_row(streams, width, t),
                        p.shape.residual, p.policy.attention.rms_epsilon);
                }
                TOKSPUR_OPERATOR_CHECKPOINT(p.g, "hc", "verify_final_mixer", {steps, uint32_t(width), p.shape.residual.rank, p.shape.residual.branches});
                uint32_t at = 0;
                while (at < steps) {
                    const uint32_t n = p.g.q8_many_width(steps - at);
                    p.g.q8_matvec_many(p.weights.output.view,
                        p.g.slice(v.mixed, uint64_t(at) * channels * 4, uint64_t(n) * channels * 4),
                        p.g.slice(v.logits, uint64_t(at) * vocabulary * 4, uint64_t(n) * vocabulary * 4), channels, vocabulary, n);
                    at += n;
                }
                TOKSPUR_OPERATOR_CHECKPOINT(p.g, "dense_q8", "verify_final_logits", {steps, channels, vocabulary, 8});
            }
            if (use_topk) {
                p.g.logit_topk(
                    GpuRowsF32{p.g.slice(v.logits, 0, uint64_t(steps) * vocabulary * sizeof(float)),
                               steps, vocabulary, uint64_t(vocabulary) * sizeof(float)},
                    v.topk_scratch,
                    p.g.slice(v.topk_rows, 0, uint64_t(steps) * sizeof(GpuLogitTopKRow)));
            }
            result.verification = p.g.submit();
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
            route_snapshot_dispatches += p.g.carrier_route_snapshot_dispatches(uint32_t(p.weights.layers.size()) - capture_first_layer, steps, capture_first_layer);
#endif
            result.verification.dispatches += capture_parts.dispatches; result.verification.wall_ms += capture_parts.wall_ms;
            result.verification.gpu_ms += capture_parts.gpu_ms; result.verification.capture_executes += capture_parts.capture_executes;
            if (p.g.last_profile().timings_valid && std::getenv("TOKSPUR_DUMP_VERIFY_PROFILE")) {
                std::map<std::string, std::pair<uint32_t, double>> agg;
                for (const auto& kt : p.g.last_profile().kernels) {
                    auto& e = agg[kt.kernel];
                    e.first += 1;
                    e.second += kt.milliseconds;
                }
                std::cerr << "VERIFY_PROFILE sampled_ms=" << p.g.last_profile().sampled_milliseconds
                          << " gpu_ms=" << result.verification.gpu_ms
                          << " dispatches=" << result.verification.dispatches;
                for (const auto& [kname, kv] : agg) {
                    std::cerr << " " << kname << "=" << kv.first << ":" << kv.second;
                }
                std::cerr << "\n";
            }
        }
        require(result.verification.dispatches == expected + route_snapshot_dispatches && !result.verification.capture_executes &&
            p.g.memory().allocations == allocations, "sampled verification dispatch/allocation invariant failed");
        result.evaluated.vocabulary = vocabulary;
        struct TopkFallbackReader {
            Impl& p;
            VerificationStore8& v;
            uint32_t steps;
            uint32_t vocabulary;
            std::array<bool, 16> loaded{};
            std::array<std::span<const float>, 16> cached{};
            static std::span<const float> read(void* raw, uint32_t row_index) {
                auto& self = *static_cast<TopkFallbackReader*>(raw);
                require(row_index < self.steps, "out-of-bounds verification logit row fallback");
                if (!self.loaded[row_index]) {
                    std::span<const float> row_span;
                    if (self.p.sampled_logit_views) {
                        const float* shared = self.p.g.host_floats(self.v.logits);
                        row_span = std::span<const float>(shared + uint64_t(row_index) * self.vocabulary, self.vocabulary);
                    } else {
                        auto dst = std::span<float>(self.v.host_logits).subspan(
                            uint64_t(row_index + 1u) * self.vocabulary, self.vocabulary);
                        self.p.g.read(
                            self.p.g.slice(self.v.logits, uint64_t(row_index) * self.vocabulary * sizeof(float),
                                           uint64_t(self.vocabulary) * sizeof(float)),
                            std::as_writable_bytes(dst));
                        row_span = dst;
                    }
                    require_all_finite(row_span, "nonfinite sampled target logits");
                    self.cached[row_index] = row_span;
                    self.loaded[row_index] = true;
                }
                return self.cached[row_index];
            }
        } topk_fallback{p, v, steps, vocabulary};
        struct ClearFallbackGuard {
            StackSampledVerificationRows& rows;
            ~ClearFallbackGuard() {
                rows.read_logit_row = nullptr;
                rows.read_logit_row_context = nullptr;
            }
        } clear_fallback{result.evaluated};
        if (use_topk) {
            p.g.read(p.g.slice(v.topk_rows, 0, uint64_t(steps) * sizeof(GpuLogitTopKRow)),
                     std::as_writable_bytes(std::span(result.evaluated.topk).first(steps)));
            for (uint32_t t = 0; t < steps; ++t) {
                require(result.evaluated.topk[t].vocabulary == vocabulary, "GPU logit top-k vocabulary mismatch");
                require(result.evaluated.topk[t].first_nonfinite_col == 0xffffffffu, "nonfinite sampled target logits");
            }
            result.evaluated.has_topk = true;
            result.evaluated.read_logit_row = TopkFallbackReader::read;
            result.evaluated.read_logit_row_context = &topk_fallback;
        } else {
            const float* shared_logits = nullptr;
            if (p.sampled_logit_views) shared_logits = p.g.host_floats(v.logits);
            else p.g.read(p.g.slice(v.logits, 0, uint64_t(steps) * vocabulary * 4),
                std::as_writable_bytes(std::span(v.host_logits).subspan(vocabulary, uint64_t(steps) * vocabulary)));
            for (uint32_t t = 0; t < steps; ++t) {
                const auto row_logits = shared_logits ? std::span<const float>(shared_logits + uint64_t(t) * vocabulary, vocabulary) : logits(t + 1);
                {
                    TOKSPUR_CARRIER_PHASE(numerical);
                    for (size_t base = 0; base < row_logits.size(); base += 4096) {
                        poll();
                        const size_t count = std::min<size_t>(4096, row_logits.size() - base);
                        require_all_finite(row_logits.subspan(base, count), "nonfinite sampled target logits");
                    }
                }
                result.evaluated.logits[t] = row_logits;
            }
        }
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (p.g.carrier_diagnostic_active() && p.g.carrier_capture_enabled()) {
            // Independent full readback, including rejected rows and top-k-only serving paths.
            std::vector<float> complete(uint64_t(steps) * vocabulary);
            p.g.read(p.g.slice(v.logits, 0, complete.size() * sizeof(float)), std::as_writable_bytes(std::span(complete)));
            for (uint32_t t = 0; t < steps; ++t)
                p.g.capture_carrier_logits(std::span<const float>(complete).subspan(uint64_t(t) * vocabulary, vocabulary), t, steps,
                    use_topk ? &result.evaluated.topk[t] : nullptr);
        }
#endif
        if (p.final_hc_tap) {
            if (p.final_hc_gpu_mode) {
                require_all_finite(std::span<const float>(p.g.host_floats(streams), uint64_t(steps) * width),
                    "nonfinite final HC residual tap");
                p.capture_final_hc_gpu_only(streams, steps);
                result.evaluated.final_hc_gpu_rows = p.final_hc_candidate_gpu;
            } else {
                p.capture_final_hc(streams, steps);
                result.evaluated.final_hc_gpu_rows = p.final_hc_candidate_gpu;
                result.evaluated.final_hc_rows = std::span<const float>(p.final_hc_tap->candidate).first(uint64_t(steps) * width);
            }
        }
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            require_all_finite_dflash_tap(*p.dflash_tap, p.g.host_floats(p.dflash_tap->verify_gpu), steps, "nonfinite DFlash2 tap");
        }
#endif
        poll();
        result.committed = selector.choose(selector.context, result.evaluated);
        require(result.committed && result.committed <= steps, "sampled selector returned an invalid consumed prefix");
        poll();
        if (result.committed < steps) {
            uint64_t recurrent_layers = 0;
            for (const auto& state : p.states) recurrent_layers += std::holds_alternative<RecurrentPair>(state);
            if (recurrent_layers) {
#ifdef TOKSPUR_PRIVATE_MTP_DISPATCH_PROFILE
                p.g.set_mtp_profile_phase(MtpProfilePhase::recovery);
#endif
                p.g.begin();
                uint64_t rec_encoded = 0;
                for (size_t i = 0; i < p.states.size(); ++i) if (const auto* r = std::get_if<RecurrentPair>(&p.states[i])) {
                    encode_gdn_core_tape_prefix(p.g, std::get<RecurrentWeights>(p.weights.layers[i]).attention.convolution,
                        v.tapes[i], r->current, r->next, v.replay, p.shape.recurrent, {v.capacity, result.committed});
                    if ((channels == qwen4_geometry.channels || use_verify_nax) && ++rec_encoded == 6u && rec_encoded < recurrent_layers)
                        static_cast<void>(p.g.commit_partial());
                }
                result.recovery = p.g.submit();
                require(result.recovery.dispatches == 2 * recurrent_layers && !result.recovery.capture_executes &&
                    p.g.memory().allocations == allocations, "sampled verification prefix recovery invariant failed");
            }
            std::array<GraphCopy, 513> copies{}; size_t count = 0;
            copies[count++] = {p.known_row(v.prefix_memory, p.current_memory.bytes / 4, result.committed - 1), p.next_memory};
            for (size_t i = 0; i < p.states.size(); ++i) if (const auto* a = std::get_if<AttentionPair>(&p.states[i]))
                copies[count++] = {p.known_row(v.prefix_sums[i], p.shape.attention.index_width, result.committed - 1), a->next};
            if (!use_verify_nax) {
                p.g.copy(std::span(copies).first(count));
                count = 0;
            }
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && (defined(TOKSPUR_PRIVATE_KERNEL_QSA_F32) || defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
            if(cache_copies){
                const uint64_t row_bytes=p.shape.attention.kv_row_bytes();
                const uint64_t index_bytes=uint64_t(p.shape.attention.index_width)*2;
                const auto compression=p.shape.attention.compression;
                const uint32_t first_index=(p.prefix+result.committed)/compression,last_index=(p.prefix+steps)/compression,saved_index=p.prefix/compression;
                for(size_t i=0;i<p.states.size();++i)if(const auto* state=std::get_if<AttentionPair>(&p.states[i])){
                    const auto& backup=p.chunked->cache_backup[i];
                    const auto bytes=uint64_t(steps-result.committed)*row_bytes;
                    copies[count++]={p.g.slice(backup[0],uint64_t(result.committed)*row_bytes,bytes),p.g.slice(state->cache.keys,uint64_t(p.prefix+result.committed)*row_bytes,bytes)};
                    copies[count++]={p.g.slice(backup[1],uint64_t(result.committed)*row_bytes,bytes),p.g.slice(state->cache.values,uint64_t(p.prefix+result.committed)*row_bytes,bytes)};
                    if(last_index>first_index)copies[count++]={p.g.slice(backup[2],uint64_t(first_index-saved_index)*index_bytes,uint64_t(last_index-first_index)*index_bytes),p.g.slice(state->cache.index_keys,uint64_t(first_index)*index_bytes,uint64_t(last_index-first_index)*index_bytes)};
                }
            }
#endif
            if (count) p.g.copy(std::span(copies).first(count));
        }
        poll();
        require(p.g.memory().allocations == allocations, "sampled selector changed prepared GPU allocation count");
        result.logits = result.evaluated.logits[result.committed - 1];
        result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        // No fallible work after composite target/tap publication. Ordinary builds retain their existing prefix-hidden future rows. The explicit step-2 diagnostic has restored its rejected physical rows above.
        p.publish_pairs(); p.history = staged[result.committed - 1].next; p.prefix += result.committed;
        p.publish_final_hc(result.committed);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) p.publish_dflash_tap(p.dflash_tap->verify_gpu, result.committed);
#endif
        return result;
    } catch (...) {
        p.clear_final_hc_candidate();
        try { p.g.abort(); } catch (const FormatError&) {}
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && (defined(TOKSPUR_PRIVATE_KERNEL_QSA_F32) || defined(TOKSPUR_PRIVATE_QSA_SPARSE) || defined(TOKSPUR_PRIVATE_GDN_PORTED))
        if(cache_copies)p.g.copy(std::span(cache_restore).first(cache_copies));
#endif
        throw;
    }
}
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
void TextStack::permit_verification8_branch_reuse() {
    auto& p = *impl_; p.check_thread(); p.check_known_policy();
    require(!p.verification8_branch_reuse && !p.prefix && p.known_capacity == 8 &&
        !p.verification && !p.verification8 && !p.checkpoints && !p.hc_q8_splits,
        "branch-verifier consent requires an empty unprepared capacity-eight stack");
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
    require(!p.wide_q8_exact, "branch verifier refuses scalar wide-Q8 policy");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
    require(!p.wide_q8_many, "branch verifier refuses wide-Q8-many policy");
#endif
    p.verification8_branch_reuse = true; // Explicit consent, not prepared storage.
}
#endif
void TextStack::prepare_transient_verification8(uint64_t budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    , QsaVerifyRowsConfig qsa_rows
#endif
    ) {
    prepare_transient_verification8_impl(budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        , qsa_rows
#endif
        , 8u, maximum_stack_verification_budget);
}
void TextStack::prepare_transient_verification8_impl(uint64_t budget
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    , QsaVerifyRowsConfig qsa_rows
#endif
    , uint32_t capacity, uint64_t budget_limit) {
    require(capacity == 8 || capacity == 16, "unsupported transient verification capacity");
    auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    require(!p.chunked
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        || p.preparing_sampled_verification
#endif
        , "chunked prefill requires explicit sampled verifier composition");
#endif
    p.check_known_policy();
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
    require(!p.known_qsa_rows_memory.prepared || p.preparing_sampled_verification,
        "known QSA row spike requires explicit sampled verifier composition");
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
    require(uint32_t(qsa_rows.mode) <= 2 && (qsa_rows.prepared || qsa_rows.mode == QsaVerifyRowsMode::off),
        "invalid private verification QSA row preparation/mode");
    if (qsa_rows.prepared) {
        require(p.residual_reuse && p.qsa_channel.prepared && p.qsa_channel.enabled, "private QSA rows require residual reuse and corrected channel policy");
        bool recurrent = false, attention = false;
        for (const auto& layer : p.weights.layers) {
            if (std::holds_alternative<RecurrentWeights>(layer)) recurrent = true;
            else { attention = true; static_cast<void>(attention_tile_dispatches(p.g,
                std::get<AttentionLayerWeights>(layer), 0, 1, {p.shape.residual, p.shape.attention, p.shape.experts},
                AttentionTileMode::core_only, AttentionTileHcMode::combined)); }
        }
        require(recurrent && attention, "private QSA rows require existing recurrent common scratch and QSA layers");
        prepare_attention_tile(p.g, AttentionTileHcMode::combined);
    }
#endif
    const bool history = !p.checkpoints
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
        || p.verification8_branch_reuse
#endif
        ;
    [[maybe_unused]] const bool allow_known_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.g.prefill_nax_4k();
#else
        false;
#endif
    require(!p.verification8 && !p.verification && history && !p.prefix && (p.known_capacity == 8
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        || ((p.known_capacity == 512 || p.known_capacity == 1024 || p.known_capacity == 2048 || (allow_known_4k && p.known_capacity == 4096)) && p.chunked && p.preparing_sampled_verification)
#endif
        ) &&
        !p.hc_q8_splits && budget && budget <= budget_limit,
        "verification8 requires empty exclusive capacity8 direct preparation and bounded budget");
    if (p.checkpoints) p.check_checkpoint_policy();
    require(p.weights.output.encoding == 8 && p.shape.residual.channels % 32 == 0,
        "verification8 requires an original Q8 vocabulary head");
    const auto width = uint64_t(p.shape.residual.branches) * p.shape.residual.channels;
    const auto host_minimum = checked_add(sizeof(VerificationStore8),
        checked_mul(uint64_t(capacity + 1) * p.shape.vocabulary + uint64_t(capacity) * width, 4));
    require(host_minimum < budget, "verification8 host rows exceed explicit combined budget");
    auto store = std::make_unique<VerificationStore8>();
    store->capacity = capacity;
    store->tapes.resize(p.states.size()); store->prefix_sums.resize(p.states.size());
    store->owned.reserve(p.states.size() * 7 + 52
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        + (qsa_rows.prepared ? 26 : 0)
#endif
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        + 3
#endif
        );
    store->host_streams.resize(uint64_t(capacity) * width); store->host_logits.resize(uint64_t(capacity + 1) * p.shape.vocabulary);
    for (uint32_t r = 0; r < capacity; ++r) store->lookup_rows[r].resize(p.spec.offsets.size());
    store->host_charged_bytes = sizeof(VerificationStore8) + store->tapes.capacity() * sizeof(GdnCoreTape) +
        (store->prefix_sums.capacity() + store->owned.capacity()) * sizeof(GpuView) +
        (store->host_streams.capacity() + store->host_logits.capacity()) * sizeof(float);
    for (const auto& row : store->lookup_rows) store->host_charged_bytes += row.capacity() * sizeof(uint64_t);
    require(store->host_charged_bytes < budget, "verification8 actual host capacities exceed combined budget");
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    if (p.g.verify_nax()) p.prepare_stack_verify_nax();
#endif
    if (p.sampled_logit_topk) p.g.prepare_logit_topk();
    const auto before = p.g.memory().live_bytes;
    const auto admit = [&] {
        store->gpu_charged_bytes = p.g.memory().live_bytes - before;
        require(checked_add(store->gpu_charged_bytes, store->host_charged_bytes) <= budget,
            "verification8 actual GPU/host charges exceed combined budget");
    };
    const auto keep = [&](auto views) { for (auto view : views) store->owned.push_back(view); admit(); };
    const auto zeros = [&](uint64_t count, const char* label) {
        const auto view = p.g.zeros(checked_mul(count, 4), label); store->owned.push_back(view); admit(); return view;
    };
    const auto zeros_bytes = [&](uint64_t bytes, const char* label) {
        const auto view = p.g.zeros(bytes, label); store->owned.push_back(view); admit(); return view;
    };
    try {
        store->streams = zeros(uint64_t(capacity) * width, "verification8 branch rows");
        store->second = zeros(uint64_t(capacity) * width, "verification8 alternating rows");
        store->memory_streams = zeros(uint64_t(capacity) * width, "verification8 PLE rows");
        store->embeddings = zeros(uint64_t(capacity) * p.shape.memory.embedding, "verification8 lookup embeddings");
        store->prefix_memory = zeros(uint64_t(capacity - 1) * (p.current_memory.bytes / 4), "verification8 PLE prefix histories");
        store->mixed = zeros(uint64_t(capacity) * p.shape.residual.channels, "verification8 mixed head inputs");
        store->logits = zeros(uint64_t(capacity) * p.shape.vocabulary, "verification8 full vocabulary rows");
        if (p.sampled_logit_topk) {
            store->topk_scratch = zeros_bytes(MetalGraph::logit_topk_scratch_bytes(capacity, p.shape.vocabulary),
                "verification8 logit top-k partial scratch");
            store->topk_rows = zeros_bytes(MetalGraph::logit_topk_output_bytes(capacity),
                "verification8 logit top-k output rows");
        }
        bool recurrent = false;
        for (size_t i = 0; i < p.states.size(); ++i) {
            if (std::holds_alternative<RecurrentPair>(p.states[i])) {
                recurrent = true; store->tapes[i] = allocate_gdn_core_tape(p.g, p.shape.recurrent, capacity);
                keep(store->tapes[i].views());
                for (auto view : store->tapes[i].views()) store->tape_payload_bytes += view.bytes;
            } else store->prefix_sums[i] = zeros(uint64_t(capacity - 1) * p.shape.attention.index_width, "verification8 QSA prefix sums");
        }
        if (recurrent) {
            store->recurrent = allocate_recurrent_tile_scratch(p.g, {p.shape.residual, p.shape.recurrent, p.shape.experts}, capacity);
            keep(store->recurrent.views());
            store->replay = allocate_gdn_core_replay_scratch(p.g, p.shape.recurrent, capacity);
            keep(std::array{store->replay.convolution_output, store->replay.delta_output});
            p.g.prepare_gdn_tiles(32);
        }
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        store->qsa_rows_memory.config = qsa_rows;
        if (qsa_rows.prepared) {
            const auto prior = p.g.memory();
            store->qsa_rows = allocate_attention_tile_qsa_scratch(p.g, {p.shape.residual, p.shape.attention, p.shape.experts}, capacity);
            // Register ALL newly returned owners before admission may throw.
            // Reserved capacity covers26 entries, so failed admission releases all.
            for (auto view : store->qsa_rows.views()) store->owned.push_back(view);
            admit();
            store->qsa_scores = zeros(maximum_qsa_verify_rows_scores / 4, "verification QSA row scores");
            store->qsa_factors = zeros(maximum_qsa_verify_rows_factors / 4, "verification QSA row factors");
            uint64_t logical = store->qsa_scores.bytes + store->qsa_factors.bytes;
            for (auto view : store->qsa_rows.views()) logical += view.bytes;
            const auto after = p.g.memory();
            require(after.allocations == prior.allocations + 26 && after.live_bytes >= prior.live_bytes + logical,
                "verification QSA row workspace must charge exactly26 GPU owners");
            store->qsa_rows_memory = {qsa_rows, logical, after.live_bytes - prior.live_bytes, 26, 19};
        }
#endif
        p.g.prepare_q8_matvec_many_all(); // Head uses these even without recurrent layers.
        admit();
    } catch (...) {
        for (auto i = store->owned.rbegin(); i != store->owned.rend(); ++i) p.g.release(*i);
        throw;
    }
    store->kernel_policy = p.g.kernel_policy(); store->residual_reuse = p.residual_reuse;
    p.verification8 = std::move(store); // No request-time allocation or partial preparation publication.
}
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
QsaVerifyRowsMemory TextStack::verification_qsa_rows_memory() const {
    const auto& p = *impl_; p.check_thread();
    return p.verification8 ? p.verification8->qsa_rows_memory : QsaVerifyRowsMemory{};
}
#endif
StackVerificationLookups8 TextStack::verification_lookups8(std::span<const uint32_t> tokens,
    uint32_t remaining, std::span<const uint32_t> stops) const {
    const auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    require(tokens.size() >= 2 && tokens.size() <= 8 && p.prefix <= p.shape.attention.capacity &&
        remaining <= 4096 && stops.size() <= p.shape.vocabulary, "invalid verification8 reservation");
    for (auto token : tokens) require(token < p.shape.vocabulary, "verification8 token outside vocabulary");
    for (auto token : stops) require(token < p.shape.vocabulary, "verification8 stop outside vocabulary");
    StackVerificationLookups8 out;
    auto steps = std::min({uint32_t(tokens.size()), remaining, p.shape.attention.capacity - p.prefix});
    for (uint32_t i = 0; i < steps; ++i) if (std::find(stops.begin(), stops.end(), tokens[i]) != stops.end()) { steps = i + 1; break; }
    if (steps < 2) return out; // First stop or short remaining/context reservation uses ordinary decoding.
    out.count = steps; auto previous = p.history;
    for (uint32_t i = 0; i < steps; ++i) {
        previous = ngram_step(p.spec, p.policy.ngram, previous, tokens[i], p.verification8->lookup_rows[i]);
        out.rows[i] = {previous, p.verification8->lookup_rows[i]};
    }
    return out;
}
StackVerificationResult8 TextStack::verify_greedy8(std::span<const uint32_t> tokens,
    std::span<const float> rows, std::span<const float> memory, uint32_t committed_prefix,
    std::span<const float> committed_logits, uint32_t remaining, std::span<const uint32_t> stops,
    StackVerificationCancellation cancellation) {
    const auto started = std::chrono::steady_clock::now(); auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const auto staged = verification_lookups8(tokens, remaining, stops); const auto steps = staged.count;
    require(p.prefix && committed_prefix == p.prefix && committed_logits.size() == p.shape.vocabulary,
        "verification8 requires authoritative committed logits/prefix");
    const auto channels = p.shape.residual.channels, vocabulary = p.shape.vocabulary;
    const auto width = uint64_t(p.shape.residual.branches) * channels;
    require(rows.size() == checked_mul(tokens.size(), channels) && memory.size() == checked_mul(tokens.size(), p.shape.memory.embedding),
        "verification8 flattened input rows differ");
    for (auto value : rows) require(std::isfinite(value), "nonfinite verification8 token embedding");
    for (auto value : memory) require(std::isfinite(value), "nonfinite verification8 lookup embedding");
    auto& v = *p.verification8;
    const auto logits = [&](uint32_t row) { return std::span(v.host_logits).subspan(uint64_t(row) * vocabulary, vocabulary); };
    std::copy(committed_logits.begin(), committed_logits.end(), logits(0).begin());
    const auto first = greedy_id(committed_logits); StackVerificationResult8 result{0, p.prefix, 0, 0, logits(0)};
    result.source_logits[0] = committed_logits[first];
    p.pending_verification = true;
    struct Pending { bool& value; ~Pending() { value = false; } } pending{p.pending_verification};
    const auto poll = [&] {
        require(!cancellation.requested || !cancellation.requested(cancellation.context), "verification8 cancelled before publication");
        p.check_verification8_policy();
    };
    try {
        poll();
        if (!steps || tokens[0] != first) { result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(); return result; }
        for (uint32_t t = 0; t < steps; ++t) for (uint32_t b = 0; b < p.shape.residual.branches; ++b)
            std::copy_n(rows.begin() + uint64_t(t) * channels, channels, v.host_streams.begin() + uint64_t(t) * width + uint64_t(b) * channels);
        p.invalidate_aliased_final_hc(v.streams, v.second);
        p.g.write(v.streams, std::as_bytes(std::span(v.host_streams)));
        p.g.write(p.g.slice(v.embeddings, 0, uint64_t(steps) * p.shape.memory.embedding * 4), std::as_bytes(memory.first(uint64_t(steps) * p.shape.memory.embedding)));
        const uint32_t chunks = p.g.q8_many_chunks(steps);
        const auto allocations = p.g.memory().allocations;
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        const bool use_verify_nax = p.g.verify_nax() && steps >= 2;
#endif
        const auto expected = (
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            use_verify_nax ? p.verify_nax_batch_dispatches(steps) :
#endif
            (
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
            p.verification8_dispatches(steps)
#else
            p.legacy_known_dispatches(steps, true)
#endif
            + uint64_t(steps - 1) * p.final_dispatches() - (steps - chunks))) + p.dflash_tap_dispatches();
        const auto streams = p.weights.layers.size() % 2 ? v.second : v.streams;
        bool used_nax_final = false;
        {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            VerifyNaxScopeGuard scope_guard(p.g, use_verify_nax, true);
#endif
            p.g.begin();
            for (size_t i = 0; i < p.weights.layers.size(); ++i) {
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
                p.g.set_carrier_diagnostic_layer(uint32_t(i));
#endif
                p.encode_verification8_layer(i, steps);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
                if (p.dflash_tap) p.encode_dflash_tap_layer(i, i % 2 ? v.streams : v.second, p.dflash_tap->verify_gpu, steps);
#endif
            }
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (p.g.verify_nax_active() && verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual, p.shape.residual, vocabulary)) {
                const bool final_prenorm = !p.weights.layers.empty() && p.verify8_boundary_fusion(p.weights.layers.size() - 1, steps).enabled;
                encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                    streams, v.mixed, v.logits, p.shape.residual, vocabulary, steps, p.policy.attention.rms_epsilon, final_prenorm);
                used_nax_final = true;
            } else
#endif
            {
                for (uint32_t t = 0; t < steps; ++t) {
                    auto mixer = p.m; mixer.mixed = p.known_row(v.mixed, channels, t);
                    encode_mixer(p.g, p.weights.mixer, mixer, p.known_row(streams, width, t), p.shape.residual, p.policy.attention.rms_epsilon);
                }
                TOKSPUR_OPERATOR_CHECKPOINT(p.g, "hc", "verify_final_mixer", {steps, uint32_t(width), p.shape.residual.rank, p.shape.residual.branches});
                uint32_t at = 0;
                while (at < steps) {
                    const uint32_t n = p.g.q8_many_width(steps - at);
                    p.g.q8_matvec_many(p.weights.output.view,
                        p.g.slice(v.mixed, uint64_t(at) * channels * 4, uint64_t(n) * channels * 4),
                        p.g.slice(v.logits, uint64_t(at) * vocabulary * 4, uint64_t(n) * vocabulary * 4), channels, vocabulary, n);
                    at += n;
                }
                TOKSPUR_OPERATOR_CHECKPOINT(p.g, "dense_q8", "verify_final_logits", {steps, channels, vocabulary, 8});
            }
            result.verification = p.g.submit();
            if (p.g.last_profile().timings_valid && std::getenv("TOKSPUR_DUMP_VERIFY_PROFILE")) {
                std::map<std::string, std::pair<uint32_t, double>> agg;
                for (const auto& kt : p.g.last_profile().kernels) {
                    auto& e = agg[kt.kernel];
                    e.first += 1;
                    e.second += kt.milliseconds;
                }
                std::cerr << "VERIFY_PROFILE sampled_ms=" << p.g.last_profile().sampled_milliseconds
                          << " gpu_ms=" << result.verification.gpu_ms
                          << " dispatches=" << result.verification.dispatches;
                for (const auto& [kname, kv] : agg) {
                    std::cerr << " " << kname << "=" << kv.first << ":" << kv.second;
                }
                std::cerr << "\n";
            }
        }
        require(result.verification.dispatches == expected && !result.verification.capture_executes && p.g.memory().allocations == allocations,
            "verification8 dispatch/allocation invariant failed");
        result.evaluated = steps; result.head_dispatches = used_nax_final ? 1u : chunks;
        p.g.read(p.g.slice(v.logits, 0, uint64_t(steps) * vocabulary * 4), std::as_writable_bytes(std::span(v.host_logits).subspan(vocabulary, uint64_t(steps) * vocabulary)));
        for (uint32_t t = 1; t <= steps; ++t) static_cast<void>(greedy_id(logits(t))); // Every evaluated row must be finite.
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) {
            require_all_finite_dflash_tap(*p.dflash_tap, p.g.host_floats(p.dflash_tap->verify_gpu), steps, "nonfinite DFlash2 tap");
        }
#endif
        result.accepted = 1;
        for (uint32_t t = 1; t < steps && tokens[t] == greedy_id(logits(t)); ++t) {
            result.source_logits[t] = logits(t)[tokens[t]]; ++result.accepted;
        }
        poll();
        if (result.accepted < steps) {
            uint64_t recurrent_layers = 0;
            for (const auto& state : p.states) recurrent_layers += std::holds_alternative<RecurrentPair>(state);
            if (recurrent_layers) {
                p.g.begin();
                for (size_t i = 0; i < p.states.size(); ++i) if (const auto* r = std::get_if<RecurrentPair>(&p.states[i]))
                    encode_gdn_core_tape_prefix(p.g, std::get<RecurrentWeights>(p.weights.layers[i]).attention.convolution,
                        v.tapes[i], r->current, r->next, v.replay, p.shape.recurrent, {8, result.accepted});
                result.recovery = p.g.submit();
                require(result.recovery.dispatches == 2 * recurrent_layers && !result.recovery.capture_executes && p.g.memory().allocations == allocations,
                    "verification8 prefix recovery invariant failed");
            }
            std::array<GraphCopy, 129> copies{}; size_t count = 0;
            copies[count++] = {p.known_row(v.prefix_memory, p.current_memory.bytes / 4, result.accepted - 1), p.next_memory};
            for (size_t i = 0; i < p.states.size(); ++i) if (const auto* a = std::get_if<AttentionPair>(&p.states[i]))
                copies[count++] = {p.known_row(v.prefix_sums[i], p.shape.attention.index_width, result.accepted - 1), a->next};
            p.g.copy(std::span(copies).first(count)); poll();
        }
        result.logits = logits(result.accepted);
        p.capture_final_hc(streams, steps);
#ifdef TOKSPUR_PRIVATE_VERIFY_QSA_ROWS
        result.evaluated_logits = std::span<const float>(v.host_logits).subspan(vocabulary, uint64_t(steps) * vocabulary);
#endif
        result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        // Only future QSA rows were appended. Prefix bounds hide rejected tails;
        // later appends overwrite them. No fallible work after composite publication.
        p.publish_pairs(); p.history = staged.rows[result.accepted - 1].next; p.prefix += result.accepted;
        p.publish_final_hc(result.accepted);
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        if (p.dflash_tap) p.publish_dflash_tap(p.dflash_tap->verify_gpu, result.accepted);
#endif
        return result;
    } catch (...) { p.clear_final_hc_candidate(); try { p.g.abort(); } catch (const FormatError&) {} throw; }
}
#endif
void TextStack::prepare_checkpoints(StackCheckpointConfig config) {
    auto& p = *impl_; p.check_thread();
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    require(!p.chunked, "chunked prefill refuses checkpoint or ordinary verifier stores");
#endif
    require(!p.final_hc_tap
#ifdef TOKSPUR_PRIVATE_NATIVE_MTP
        && !p.dflash_tap
#endif
        , "persistent checkpoints do not retain the final HC or DFlash tap");
#ifdef TOKSPUR_PRIVATE_KNOWN_QSA_ROWS
    require(!p.known_qsa_rows_memory.prepared, "known QSA row spike does not admit checkpoint composition");
#endif
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
    require(!p.verification8
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
        || p.verification8_branch_reuse
#endif
        , "verification8 requires explicit private consent for persistent checkpoints");
#endif
#ifdef TOKSPUR_PRIVATE_HC_EXACT
    require(p.hc_exact == HcExactMode::off
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
        || p.verification8_branch_reuse
#endif
        , "private exact-HC requires explicit private branch-verifier consent for checkpoints");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_EXACT
    require(!p.wide_q8_exact, "private wide-Q8 first cohort refuses checkpoints");
#endif
#ifdef TOKSPUR_PRIVATE_WIDE_Q8_MANY
    require(!p.wide_q8_many, "private wide-Q8-many first cohort refuses checkpoints");
#endif
    require(!p.checkpoints && !p.prefix && p.execution == StackExecution::direct && !p.replay_prepared,
        "checkpoint preparation requires unprepared empty direct stack");
    require(config.slots && config.slots <= maximum_stack_checkpoint_slots &&
        config.byte_budget && config.byte_budget <= maximum_stack_checkpoint_budget,
        "checkpoint slot/byte budget limit");
    if (p.known_capacity) p.check_known_policy();
    if (p.verification) p.check_verification_policy();
#ifdef TOKSPUR_PRIVATE_VERIFY8_BRANCH
    if (p.verification8) p.check_verification8_policy();
#endif
    static_cast<void>(p.g.last_profile());
    const auto payload = p.checkpoint_payload_bytes();
    require(checked_add(checked_mul(payload, config.slots), sizeof(CheckpointStore)) <= config.byte_budget,
        "checkpoint payload exceeds explicit budget");
    auto store = std::make_unique<CheckpointStore>();
    store->owner = checkpoint_owner(); store->capacity = config.slots; store->payload_bytes = payload;
    store->kernel_policy = p.g.kernel_policy(); store->residual_reuse = p.residual_reuse;
    const auto before = p.g.memory().live_bytes;
    try {
        for (uint32_t i = 0; i < config.slots; ++i) {
            store->slots[i].storage = p.g.zeros(payload, "retained composite checkpoint");
            store->gpu_charged_bytes = p.g.memory().live_bytes - before;
            require(checked_add(store->gpu_charged_bytes, sizeof(CheckpointStore)) <= config.byte_budget,
                "actual checkpoint allocations exceed explicit budget");
        }
    } catch (...) {
        for (auto& slot : store->slots) if (slot.storage.owner) p.g.release(slot.storage);
        throw;
    }
    // Publication is a nonthrowing pointer move after all allocations/admission.
    p.checkpoints = std::move(store);
}
StackCheckpointMemory TextStack::checkpoint_memory() const {
    const auto& p = *impl_; p.check_thread();
    if (!p.checkpoints) return {};
    const auto& store = *p.checkpoints; uint32_t retained = 0;
    for (const auto& slot : store.slots) retained += slot.valid;
    return {store.capacity, retained, store.payload_bytes, store.gpu_charged_bytes, sizeof(CheckpointStore)};
}
StackCheckpoint TextStack::retain_checkpoint() {
    auto& p = *impl_; p.check_thread(); p.check_checkpoint_policy();
    auto& store = *p.checkpoints;
    require(store.generation < std::numeric_limits<uint64_t>::max(), "checkpoint generation space exhausted");
    uint32_t index = 0;
    for (uint32_t i = 0; i < store.capacity; ++i) {
        if (!store.slots[i].valid) { index = i; break; }
        if (store.slots[i].generation < store.slots[index].generation) index = i;
    }
    auto& slot = store.slots[index]; std::array<GraphCopy, 257> copies{};
    const auto count = p.checkpoint_copies(slot.storage, false, copies);
    p.g.copy(std::span(copies).first(count));
    // The complete copy was prevalidated; no fallible work remains. Replacing
    // this generation atomically retires its previous opaque handle.
    slot.history = p.history; slot.prefix = p.prefix; slot.generation = ++store.generation; slot.valid = true;
    return {store.owner, slot.generation, index};
}
uint32_t TextStack::restore_checkpoint(StackCheckpoint checkpoint) {
    auto& p = *impl_; p.check_thread(); p.check_checkpoint_policy();
    auto& store = *p.checkpoints;
    require(checkpoint.owner_ == store.owner && checkpoint.slot_ < store.capacity,
        "foreign or invalid stack checkpoint");
    const auto& slot = store.slots[checkpoint.slot_];
    require(slot.valid && checkpoint.generation_ == slot.generation && slot.prefix <= p.prefix,
        "stale or non-ancestor stack checkpoint");
    std::array<GraphCopy, 257> copies{};
    const auto count = p.checkpoint_copies(slot.storage, true, copies);
    p.g.copy(std::span(copies).first(count));
    // Shared QSA rows below slot.prefix still belong to this lineage. Discard
    // every descendant before a later append can overwrite any of their rows.
    // These scalar/array assignments and bank swaps cannot throw.
    for (auto& other : store.slots) if (other.valid && other.prefix > slot.prefix) other.valid = false;
    p.publish_pairs(); p.history = slot.history; p.prefix = slot.prefix;
    return p.prefix;
}
void TextStack::truncate_shared_kv(uint32_t prefix) {
    auto& p = *impl_; p.check_thread();
    require(prefix <= p.prefix && !p.live_pinned(), "truncate_shared_kv requires an unshared ancestor");
    if (p.checkpoints) {
        for (auto& other : p.checkpoints->slots) {
            if (other.valid && other.prefix > prefix) other.valid = false;
        }
    }
    p.invalidate_prefill_point();
    p.prefix = prefix;
}
namespace {
struct SuffixLayout {
    uint64_t kv_offset, kv_bytes, index_offset, index_bytes;
};
// Only completed index pools are immutable. A partial pool lives in the
// ordinary per-lane attention state, which is always copied in full.
SuffixLayout suffix_layout(QsaShape shape, uint32_t prefix, uint32_t resident) {
    const uint64_t kv = shape.kv_row_bytes();
    const uint64_t idx = uint64_t(shape.index_width) * 2;
    const uint32_t pools = resident / shape.compression;
    return {resident * kv, (prefix - resident) * kv, pools * idx, (prefix / shape.compression - pools) * idx};
}
} // namespace
uint64_t TextStack::ssd_checkpoint_payload_bytes(uint32_t prefix, uint32_t resident) const {
    const auto& p = *impl_; p.check_thread();
    require(resident <= prefix && prefix <= p.shape.attention.capacity, "SSD checkpoint prefix exceeds stack capacity");
    uint64_t total = sizeof(uint32_t) + sizeof(p.history.previous);
    if (p.final_hc_tap && prefix > 0) {
        total = checked_add(total, checked_mul(uint64_t(p.final_hc_tap->width), sizeof(float)));
    }
    total = checked_add(total, p.current_memory.bytes);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) {
            total = checked_add(total, r->current.matrix.bytes);
            total = checked_add(total, r->current.convolution.bytes);
        } else {
            const auto& a = std::get<AttentionPair>(state);
            total = checked_add(total, a.current.bytes);
            const auto rows = suffix_layout(p.shape.attention, prefix, resident);
            total = checked_add(total, checked_mul(rows.kv_bytes, 2));
            total = checked_add(total, rows.index_bytes);
        }
    }
    return total;
}
uint64_t TextStack::ssd_checkpoint_payload_bytes() const {
    const auto& p = *impl_; p.check_thread();
    return ssd_checkpoint_payload_bytes(p.prefix);
}
bool TextStack::read_ssd_checkpoint_span(uint64_t offset, std::span<std::byte> target, uint32_t resident) const {
    const auto& p = *impl_; p.check_thread();
    if (p.pending_verification) return false;
    if (resident > p.prefix) return false;
    const uint64_t total = ssd_checkpoint_payload_bytes(p.prefix, resident);
    if (offset > total || target.size() > total - offset) return false;
    if (target.empty()) return true;
    if (p.final_hc_tap && p.prefix > 0 &&
        (p.final_hc_tap->count == 0 ||
         (!p.final_hc_host_valid && (!p.final_hc_gpu_valid || !p.final_hc_current_gpu.owner)))) {
        return false;
    }
    const uint64_t req_end = offset + target.size();
    uint64_t cursor = 0;
    const auto copy_host = [&](std::span<const std::byte> src) {
        const uint64_t seg_start = cursor, seg_end = cursor + src.size();
        cursor = seg_end;
        if (seg_end <= offset || seg_start >= req_end) return;
        const uint64_t ov_start = std::max(seg_start, offset);
        const uint64_t ov_len = std::min(seg_end, req_end) - ov_start;
        std::memcpy(target.data() + (ov_start - offset), src.data() + (ov_start - seg_start), size_t(ov_len));
    };
    const auto copy_gpu = [&](GpuView src) {
        const uint64_t seg_start = cursor, seg_end = cursor + src.bytes;
        cursor = seg_end;
        if (seg_end <= offset || seg_start >= req_end) return;
        const uint64_t ov_start = std::max(seg_start, offset);
        const uint64_t ov_len = std::min(seg_end, req_end) - ov_start;
        p.g.read(p.g.slice(src, ov_start - seg_start, ov_len), target.subspan(size_t(ov_start - offset), size_t(ov_len)));
    };
    copy_host(std::as_bytes(std::span(&p.prefix, 1)));
    copy_host(std::as_bytes(std::span(p.history.previous)));
    if (p.final_hc_tap && p.prefix > 0) {
        if (p.final_hc_tap->count == 0 ||
            (!p.final_hc_host_valid && (!p.final_hc_gpu_valid || !p.final_hc_current_gpu.owner))) {
            return false;
        }
        p.ensure_final_hc_host();
        const auto rows = std::span<const float>(p.final_hc_tap->current).first(uint64_t(p.final_hc_tap->count) * p.final_hc_tap->width);
        copy_host(std::as_bytes(rows.last(p.final_hc_tap->width)));
    }
    copy_gpu(p.current_memory);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) {
            copy_gpu(r->current.matrix);
            copy_gpu(r->current.convolution);
        } else {
            const auto& a = std::get<AttentionPair>(state);
            copy_gpu(a.current);
            const auto rows = suffix_layout(p.shape.attention, p.prefix, resident);
            if (rows.kv_bytes) {
                copy_gpu(p.g.slice(a.cache.keys, rows.kv_offset, rows.kv_bytes));
                copy_gpu(p.g.slice(a.cache.values, rows.kv_offset, rows.kv_bytes));
            }
            if (rows.index_bytes) copy_gpu(p.g.slice(a.cache.index_keys, rows.index_offset, rows.index_bytes));
        }
    }
    return cursor == total;
}
bool TextStack::materialize_resident_checkpoint(uint32_t prefix, uint32_t resident,
        std::span<const std::byte> saved, std::span<std::byte> full) const {
    const auto& p = *impl_; p.check_thread();
    if (p.pending_verification || !resident || resident > prefix || prefix > p.shape.attention.capacity ||
        saved.size() != ssd_checkpoint_payload_bytes(prefix, resident) ||
        full.size() != ssd_checkpoint_payload_bytes(prefix)) return false;
    // Recurrent state and partial index blocks belong to the *saved*
    // prompt. Only fetch the immutable portion from the current GPU bank.
    size_t cursor = 0, offset = 0;
    const auto copy_saved = [&](size_t n) {
        require(n <= saved.size() - cursor && n <= full.size() - offset, "invalid saved checkpoint slice");
        if (n) std::memcpy(full.data() + offset, saved.data() + cursor, n);
        cursor += n;
        offset += n;
    };
    const auto copy_prefix = [&](GpuView src, size_t n) {
        require(n <= full.size() - offset, "invalid sealed checkpoint slice");
        if (n) p.g.read(p.g.slice(src, 0, n), full.subspan(offset, n));
        offset += n;
    };
    copy_saved(sizeof(uint32_t) + sizeof(p.history.previous));
    if (p.final_hc_tap) copy_saved(uint64_t(p.final_hc_tap->width) * sizeof(float));
    copy_saved(p.current_memory.bytes);
    const auto rows = suffix_layout(p.shape.attention, prefix, resident);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) {
            copy_saved(r->current.matrix.bytes);
            copy_saved(r->current.convolution.bytes);
        } else {
            const auto& a = std::get<AttentionPair>(state);
            copy_saved(a.current.bytes);
            copy_prefix(a.cache.keys, rows.kv_offset);
            copy_saved(rows.kv_bytes);
            copy_prefix(a.cache.values, rows.kv_offset);
            copy_saved(rows.kv_bytes);
            copy_prefix(a.cache.index_keys, rows.index_offset);
            copy_saved(rows.index_bytes);
        }
    }
    return cursor == saved.size() && offset == full.size();
}
bool TextStack::write_ssd_checkpoint_span(uint32_t target_prefix, uint64_t offset, std::span<const std::byte> source, uint32_t resident) {
    auto& p = *impl_; p.check_thread();
    if (p.pending_verification || p.live_pinned() || target_prefix > p.shape.attention.capacity) return false;
    if (resident > target_prefix) return false;
    const uint64_t total = ssd_checkpoint_payload_bytes(target_prefix, resident);
    if (offset > total || source.size() > total - offset) return false;
    if (offset == 0) {
        if (!source.empty()) {
            if (source.size() < sizeof(uint32_t)) return false;
            uint32_t check_prefix = 0;
            std::memcpy(&check_prefix, source.data(), sizeof(uint32_t));
            if (check_prefix != target_prefix) return false;
        }
        p.invalidate_prefill_point();
        if (p.checkpoints) {
            for (auto& other : p.checkpoints->slots) {
                if (other.valid && other.prefix > target_prefix) other.valid = false;
            }
        }
        p.prefix = target_prefix;
        if (p.final_hc_tap) p.final_hc_tap->count = target_prefix > 0 ? 1 : 0;
        p.final_hc_current_gpu = {}; p.final_hc_candidate_gpu = {};
        p.final_hc_gpu_valid = false; p.final_hc_host_valid = target_prefix > 0; p.final_hc_candidate_host_valid = false;
    }
    if (source.empty()) return true;
    if (offset) p.invalidate_prefill_point();
    const uint64_t req_end = offset + source.size();
    uint64_t cursor = 0;
    uint32_t stored_prefix = target_prefix;
    const auto write_host = [&](std::span<std::byte> dst) {
        const uint64_t seg_start = cursor, seg_end = cursor + dst.size();
        cursor = seg_end;
        if (seg_end <= offset || seg_start >= req_end) return;
        const uint64_t ov_start = std::max(seg_start, offset);
        const uint64_t ov_len = std::min(seg_end, req_end) - ov_start;
        std::memcpy(dst.data() + (ov_start - seg_start), source.data() + (ov_start - offset), size_t(ov_len));
    };
    const auto write_gpu = [&](GpuView dst) {
        const uint64_t seg_start = cursor, seg_end = cursor + dst.bytes;
        cursor = seg_end;
        if (seg_end <= offset || seg_start >= req_end) return;
        const uint64_t ov_start = std::max(seg_start, offset);
        const uint64_t ov_len = std::min(seg_end, req_end) - ov_start;
        p.g.write(p.g.slice(dst, ov_start - seg_start, ov_len), source.subspan(size_t(ov_start - offset), size_t(ov_len)));
    };
    write_host(std::as_writable_bytes(std::span(&stored_prefix, 1)));
    if (offset == 0 && source.size() >= sizeof(uint32_t) && stored_prefix != target_prefix) return false;
    write_host(std::as_writable_bytes(std::span(p.history.previous)));
    if (p.final_hc_tap && target_prefix > 0) {
        auto row = std::span<float>(p.final_hc_tap->current).first(p.final_hc_tap->width);
        write_host(std::as_writable_bytes(row));
        p.final_hc_tap->count = 1;
        p.final_hc_host_valid = true;
    }
    write_gpu(p.current_memory);
    for (auto& state : p.states) {
        if (auto* r = std::get_if<RecurrentPair>(&state)) {
            write_gpu(r->current.matrix);
            write_gpu(r->current.convolution);
        } else {
            auto& a = std::get<AttentionPair>(state);
            write_gpu(a.current);
            const auto rows = suffix_layout(p.shape.attention, target_prefix, resident);
            if (rows.kv_bytes) {
                write_gpu(p.g.slice(a.cache.keys, rows.kv_offset, rows.kv_bytes));
                write_gpu(p.g.slice(a.cache.values, rows.kv_offset, rows.kv_bytes));
            }
            if (rows.index_bytes) write_gpu(p.g.slice(a.cache.index_keys, rows.index_offset, rows.index_bytes));
        }
    }
    p.prefix = target_prefix;
    return true;
}
#if defined(TOKSPUR_PRIVATE_VERIFICATION_COST) || defined(TOKSPUR_PRIVATE_SAMPLED_VERIFICATION_COST) || defined(TOKSPUR_PRIVATE_CONCURRENT_DISPATCH)
TextStack::AcceptedFingerprint TextStack::accepted_fingerprint(std::span<std::byte> scratch) const {
    const auto& p = *impl_; p.check_thread();
    require(!p.pending_verification && !scratch.empty() && scratch.size() <= 1000000,
        "invalid or in-flight verification fingerprint scratch");
    AcceptedFingerprint out; CC_SHA256_CTX hash; require(CC_SHA256_Init(&hash), "cannot initialize accepted-state fingerprint");
    const auto append = [&](std::span<const std::byte> bytes) {
        require(bytes.size() <= std::numeric_limits<CC_LONG>::max() && CC_SHA256_Update(&hash, bytes.data(), CC_LONG(bytes.size())),
            "cannot update accepted-state fingerprint"); out.bytes = checked_add(out.bytes, bytes.size());
    };
    const auto view = [&](GpuView source) {
        for (uint64_t at = 0; at < source.bytes;) {
            const auto count = std::min<uint64_t>(scratch.size(), source.bytes - at);
            p.g.read(p.g.slice(source, at, count), scratch.first(count)); append(scratch.first(count)); at += count;
        }
    };
    // Same stable order and visible-prefix bounds as accepted_snapshot().
    append(std::as_bytes(std::span(&p.prefix, 1))); append(std::as_bytes(std::span(p.history.previous))); view(p.current_memory);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) { view(r->current.matrix); view(r->current.convolution); }
        else {
            const auto& a = std::get<AttentionPair>(state); view(a.current);
            const uint64_t bytes = uint64_t(p.prefix) * p.shape.attention.kv_row_bytes();
            if (bytes) { view(p.g.slice(a.cache.keys, 0, bytes)); view(p.g.slice(a.cache.values, 0, bytes)); }
            const uint64_t index_bytes = uint64_t(p.prefix / p.shape.attention.compression) * p.shape.attention.index_width * 2;
            if (index_bytes) view(p.g.slice(a.cache.index_keys, 0, index_bytes));
        }
    }
    require(CC_SHA256_Final(out.sha256.data(), &hash), "cannot finalize accepted-state fingerprint"); return out;
}
#endif
std::vector<std::byte> TextStack::accepted_snapshot() const {
    const auto& p = *impl_; p.check_thread(); std::vector<GpuView> views;
    views.reserve(p.states.size() * 4 + 1); views.push_back(p.current_memory);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) { views.push_back(r->current.matrix); views.push_back(r->current.convolution); }
        else {
            const auto& a = std::get<AttentionPair>(state); views.push_back(a.current);
            const uint64_t bytes = uint64_t(p.prefix) * p.shape.attention.kv_row_bytes();
            if (bytes) { views.push_back(p.g.slice(a.cache.keys, 0, bytes)); views.push_back(p.g.slice(a.cache.values, 0, bytes)); }
            const uint64_t index_bytes = uint64_t(p.prefix / p.shape.attention.compression) * p.shape.attention.index_width * 2;
            if (index_bytes) views.push_back(p.g.slice(a.cache.index_keys, 0, index_bytes));
        }
    }
    uint64_t total = sizeof(p.prefix) + sizeof(p.history.previous);
    for (auto v : views) total = checked_add(total, v.bytes);
    require(total <= 8 * 1024 * 1024, "diagnostic stack snapshot exceeds 8-MiB ceiling");
    std::vector<std::byte> out; out.reserve(total);
    const auto append = [&](std::span<const std::byte> bytes) { out.insert(out.end(), bytes.begin(), bytes.end()); };
    append(std::as_bytes(std::span(&p.prefix, 1))); append(std::as_bytes(std::span(p.history.previous)));
    for (auto v : views) append(p.g.read(v));
    return out;
}
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
std::string TextStack::accepted_state_sha256() const {
    const auto& p = *impl_; p.check_thread(); std::vector<GpuView> views;
    views.reserve(p.states.size() * 4 + 1); views.push_back(p.current_memory);
    for (const auto& state : p.states) {
        if (const auto* r = std::get_if<RecurrentPair>(&state)) { views.push_back(r->current.matrix); views.push_back(r->current.convolution); }
        else {
            const auto& a = std::get<AttentionPair>(state); views.push_back(a.current);
            const uint64_t bytes = uint64_t(p.prefix) * p.shape.attention.kv_row_bytes();
            if (bytes) { views.push_back(p.g.slice(a.cache.keys, 0, bytes)); views.push_back(p.g.slice(a.cache.values, 0, bytes)); }
            const uint64_t index_bytes = uint64_t(p.prefix / p.shape.attention.compression) * p.shape.attention.index_width * 2;
            if (index_bytes) views.push_back(p.g.slice(a.cache.index_keys, 0, index_bytes));
        }
    }
    CC_SHA256_CTX context; CC_SHA256_Init(&context);
    const auto feed = [&](std::span<const std::byte> bytes) {
        size_t done = 0;
        while (done < bytes.size()) {
            const auto count = static_cast<CC_LONG>(std::min<size_t>(bytes.size() - done, 1024 * 1024));
            CC_SHA256_Update(&context, bytes.data() + done, count); done += count;
        }
    };
    feed(std::as_bytes(std::span(&p.prefix, 1))); feed(std::as_bytes(std::span(p.history.previous)));
    for (const auto view : views) { const auto bytes = p.g.read(view); feed(bytes); }
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{}; CC_SHA256_Final(digest.data(), &context);
    constexpr char hex[] = "0123456789abcdef"; std::string out; out.reserve(64);
    for (const auto value : digest) { out += hex[value >> 4]; out += hex[value & 15]; }
    return out;
}
#endif
#if defined(TOKSPUR_PRIVATE_VERIFY_EIGHT) && defined(TOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2)
TextStack::DebugVerifyLayerTrace TextStack::debug_trace_verify8_layers(
        std::span<const uint32_t> tokens,
        std::span<const float> rows,
        std::span<const float> memory,
        uint32_t committed_prefix) {
    auto& p = *impl_; p.check_thread(); p.check_verification8_policy();
    const uint32_t steps = uint32_t(tokens.size());
    auto& v = *p.verification8;
    require(p.sampled_verification_prepared && steps >= 1u && steps <= v.capacity &&
        committed_prefix == p.prefix && p.prefix + steps <= p.shape.attention.capacity,
        "debug_trace_verify8_layers requires 1..capacity tokens within context at current prefix");
    const uint32_t channels = p.shape.residual.channels, vocabulary = p.shape.vocabulary;
    const uint64_t width = uint64_t(p.shape.residual.branches) * channels;
    const uint32_t selected = p.shape.experts.selected;
    require(rows.size() == uint64_t(steps) * channels &&
        memory.size() == uint64_t(steps) * p.shape.memory.embedding,
        "debug_trace_verify8_layers input shape mismatch");

    auto sha_bytes = [](std::span<const std::byte> bytes) -> std::string {
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
        CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
        constexpr char hex[] = "0123456789abcdef";
        std::string s; s.reserve(64);
        for (const auto val : digest) { s += hex[val >> 4]; s += hex[val & 15]; }
        return s;
    };

    for (uint32_t t = 0; t < steps; ++t) {
        for (uint32_t b = 0; b < p.shape.residual.branches; ++b) {
            std::copy_n(rows.begin() + uint64_t(t) * channels, channels,
                v.host_streams.begin() + uint64_t(t) * width + uint64_t(b) * channels);
        }
    }
    const bool use_verify_nax =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        p.g.verify_nax() && (steps >= 2u || p.g.verify_canonical());
#else
        false;
#endif
    p.invalidate_aliased_final_hc(v.streams, v.second);
    const uint64_t stream_floats = uint64_t(steps) * width;
    p.g.write(p.g.slice(v.streams, 0, stream_floats * sizeof(float)),
        std::as_bytes(std::span(v.host_streams).first(stream_floats)));
    p.g.write(p.g.slice(v.embeddings, 0, uint64_t(memory.size()) * sizeof(float)), std::as_bytes(memory));

    DebugVerifyLayerTrace trace{};
    trace.steps = steps;
    trace.selected = selected;
    trace.layers.resize(p.weights.layers.size());

    {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        VerifyNaxScopeGuard scope_guard(p.g, use_verify_nax, true);
#endif
        bool captured_first_qsa_floats = false;
        for (size_t i = 0; i < p.weights.layers.size(); ++i) {
            p.g.begin();
#if defined(TOKSPUR_PRIVATE_CHUNKED_PREFILL) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
            if (p.chunked && p.chunked->live) p.chunked->live->use_suspended_banks();
#endif
            p.encode_verification8_layer(i, steps);
            static_cast<void>(p.g.submit());

            auto& snap = trace.layers[i];
            const auto attn_bytes = p.g.read(p.g.slice(v.recurrent.attention_output, 0, uint64_t(steps) * channels * sizeof(float)));
            const auto ffn_bytes = p.g.read(p.g.slice(v.recurrent.ffn_output, 0, uint64_t(steps) * channels * sizeof(float)));
            const auto out_view = i % 2 ? v.streams : v.second;
            const auto stream_bytes = p.g.read(p.g.slice(out_view, 0, uint64_t(steps) * width * sizeof(float)));
            const auto idx_bytes = p.g.read(p.g.slice(v.recurrent.moe.indices, 0, uint64_t(steps) * selected * sizeof(uint32_t)));
            snap.router_indices.resize(size_t(steps) * selected);
            std::memcpy(snap.router_indices.data(), idx_bytes.data(), idx_bytes.size());

            for (uint32_t r = 0; r < steps; ++r) {
                snap.row_attn_out_sha[r] = sha_bytes(std::span<const std::byte>(attn_bytes).subspan(size_t(r) * channels * sizeof(float), size_t(channels) * sizeof(float)));
                snap.row_ffn_out_sha[r] = sha_bytes(std::span<const std::byte>(ffn_bytes).subspan(size_t(r) * channels * sizeof(float), size_t(channels) * sizeof(float)));
                snap.row_stream_out_sha[r] = sha_bytes(std::span<const std::byte>(stream_bytes).subspan(size_t(r) * width * sizeof(float), size_t(width) * sizeof(float)));
            }
#if defined(TOKSPUR_PRIVATE_VERIFY_QSA_ROWS) && defined(TOKSPUR_PRIVATE_QSA_PREFILL)
            if (std::holds_alternative<AttentionLayerWeights>(p.weights.layers[i]) &&
                v.qsa_rows_memory.config.mode != QsaVerifyRowsMode::off) {
                const auto& qsa = p.shape.attention;
                const uint32_t budget = qsa.token_budget / 4u;
                const uint32_t q_w = qsa.query_heads * qsa.head_width;
                const bool gate_fused = use_verify_nax &&
                    verify_nax_qsa_batch_supported(qsa) &&
                    p.g.verify_nax_qsa_attention_supported(qsa, p.prefix) &&
                    qsa_verify_attention_splits(p.prefix, qsa, p.g.verify_canonical()) > 1u;
                snap.is_qsa_layer = true;
                snap.qsa_pre_gate_valid = !gate_fused;
                snap.qsa_block_budget = budget;
                snap.qsa_q_width = q_w;
                if ((p.prefix + steps) / 4u > budget && budget > 0u) {
                    snap.qsa_sparse_selected = true;
                    const auto sel_bytes = p.g.read(p.g.slice(v.qsa_rows.selected_ids, 0, uint64_t(steps) * budget * sizeof(uint32_t)));
                    snap.qsa_selected_ids.resize(size_t(steps) * budget);
                    std::memcpy(snap.qsa_selected_ids.data(), sel_bytes.data(), sel_bytes.size());
                }
                const auto post_bytes = p.g.read(p.g.slice(v.qsa_rows.gated, 0, uint64_t(steps) * q_w * sizeof(float)));
                for (uint32_t r = 0; r < steps; ++r) {
                    snap.row_qsa_post_gate_sha[r] = sha_bytes(
                        std::span<const std::byte>(post_bytes).subspan(size_t(r) * q_w * sizeof(float), size_t(q_w) * sizeof(float)));
                }
                std::vector<std::byte> pre_bytes;
                if (!gate_fused) {
                    pre_bytes = p.g.read(p.g.slice(v.qsa_rows.attention, 0, uint64_t(steps) * q_w * sizeof(float)));
                    for (uint32_t r = 0; r < steps; ++r) {
                        snap.row_qsa_pre_gate_sha[r] = sha_bytes(
                            std::span<const std::byte>(pre_bytes).subspan(size_t(r) * q_w * sizeof(float), size_t(q_w) * sizeof(float)));
                    }
                }
                if (!captured_first_qsa_floats) {
                    captured_first_qsa_floats = true;
                    const uint32_t cap_rows = std::min<uint32_t>(steps, 2u);
                    snap.row01_qsa_post_gate.resize(size_t(cap_rows) * q_w);
                    std::memcpy(snap.row01_qsa_post_gate.data(), post_bytes.data(), size_t(cap_rows) * q_w * sizeof(float));
                    if (!gate_fused) {
                        snap.row01_qsa_pre_gate.resize(size_t(cap_rows) * q_w);
                        std::memcpy(snap.row01_qsa_pre_gate.data(), pre_bytes.data(), size_t(cap_rows) * q_w * sizeof(float));
                    }
                }
            }
#endif
        }

        const auto streams = p.weights.layers.size() % 2 ? v.second : v.streams;
        p.g.begin();
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        if (p.g.verify_nax_active() && verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual, p.shape.residual, vocabulary)) {
            const bool final_prenorm = !p.weights.layers.empty() && p.verify8_boundary_fusion(p.weights.layers.size() - 1, steps).enabled;
            encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                streams, v.mixed, v.logits, p.shape.residual, vocabulary, steps, p.policy.attention.rms_epsilon, final_prenorm);
        } else
#endif
        {
            for (uint32_t t = 0; t < steps; ++t) {
                auto mixer = p.m; mixer.mixed = p.known_row(v.mixed, channels, t);
                encode_mixer(p.g, p.weights.mixer, mixer, p.known_row(streams, width, t),
                    p.shape.residual, p.policy.attention.rms_epsilon);
            }
            uint32_t at = 0;
            while (at < steps) {
                const uint32_t n = p.g.q8_many_width(steps - at);
                p.g.q8_matvec_many(p.weights.output.view,
                    p.g.slice(v.mixed, uint64_t(at) * channels * 4, uint64_t(n) * channels * 4),
                    p.g.slice(v.logits, uint64_t(at) * vocabulary * 4, uint64_t(n) * vocabulary * 4), channels, vocabulary, n);
                at += n;
            }
        }
        static_cast<void>(p.g.submit());
        const auto logit_bytes = p.g.read(p.g.slice(v.logits, 0, uint64_t(steps) * vocabulary * sizeof(float)));
        trace.row_logits.resize(steps);
        for (uint32_t r = 0; r < steps; ++r) {
            trace.row_logits[r].resize(vocabulary);
            std::memcpy(trace.row_logits[r].data(),
                        logit_bytes.data() + size_t(r) * vocabulary * sizeof(float),
                        size_t(vocabulary) * sizeof(float));
        }
    }
    return trace;
}
#endif
void TextStack::configure_verify_early_commit(uint32_t layers) {
    auto& p = *impl_;
    p.check_thread();
    require(p.prefix == 0 && (layers == 0u || layers == 2u || layers == 4u || layers == 8u),
        "verify early commit must be 0, 2, 4 or 8 at an empty prefix");
    p.verify_early_commit = layers;
}
uint32_t TextStack::verify_early_commit() const {
    const auto& p = *impl_;
    p.check_thread();
    return p.verify_early_commit;
}
void TextStack::configure_retain_known_final_streams(bool enabled) {
    auto& p = *impl_;
    p.check_thread();
    p.retain_known_final_streams = enabled;
}
bool TextStack::retain_known_final_streams() const {
    const auto& p = *impl_;
    p.check_thread();
    return p.retain_known_final_streams;
}
#ifdef TOKSPUR_PRIVATE_VERIFY_EIGHT
void TextStack::score_last_known_chunk_targets(uint32_t steps, std::span<const uint32_t> target_ids,
                                               std::span<KnownPositionScore> out_scores) const {
    auto& p = *impl_;
    p.check_thread();
    p.check_known_policy();
    require(steps > 0 && steps <= p.known_capacity && target_ids.size() == steps && out_scores.size() == steps,
            "known-chunk target scoring shape mismatch");
    require(p.verification8 && p.sampled_verification_prepared,
            "known-chunk target scoring requires prepared sampled verification workspace");
    require(p.last_known_final_streams_steps == steps && p.last_known_final_streams_prefix == p.prefix,
            "known-chunk target scoring requires retained final streams from the preceding known chunk");
    auto& v = *p.verification8;
    const uint32_t tile_cap = std::max<uint32_t>(1u, v.capacity);
    auto last_streams = p.weights.layers.size() % 2 ? p.known_second : p.known_streams;
#ifdef TOKSPUR_PRIVATE_CHUNKED_PREFILL
    // step_known_range sends a single row through step_with_logits, leaving the prefill rows untouched.
    if (p.chunked && steps == 1) last_streams = p.layer_output(p.weights.layers.size() - 1);
#endif
    const uint32_t channels = p.shape.residual.channels;
    const uint64_t width = uint64_t(p.shape.residual.branches) * channels;
    const uint32_t vocabulary = p.shape.vocabulary;
    const auto allocations = p.g.memory().allocations;

    for (uint32_t base = 0; base < steps; base += tile_cap) {
        const uint32_t n = std::min<uint32_t>(tile_cap, steps - base);
        const auto stream_slice = p.g.slice(last_streams, uint64_t(base) * width * sizeof(float),
                                            uint64_t(n) * width * sizeof(float));
        const bool use_verify_nax =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            p.g.verify_nax() && (n >= 2u || p.g.verify_canonical());
#else
            false;
#endif
        {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            VerifyNaxScopeGuard scope_guard(p.g, use_verify_nax, true);
#endif
            p.g.begin();
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
            if (p.g.verify_nax_active() &&
                verify_nax_final_supported(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                                           p.shape.residual, vocabulary)) {
                encode_verify_nax_final_logits(p.g, p.weights.mixer, p.weights.output, v.recurrent.residual,
                                               stream_slice, v.mixed, v.logits, p.shape.residual, vocabulary, n,
                                               p.policy.attention.rms_epsilon, false);
            } else
#endif
            {
                for (uint32_t t = 0; t < n; ++t) {
                    auto mixer = p.m;
                    mixer.mixed = p.known_row(v.mixed, channels, t);
                    encode_mixer(p.g, p.weights.mixer, mixer, p.known_row(stream_slice, width, t),
                                 p.shape.residual, p.policy.attention.rms_epsilon);
                }
                uint32_t at = 0;
                while (at < n) {
                    const uint32_t w_q8 = p.g.q8_many_width(n - at);
                    p.g.q8_matvec_many(p.weights.output.view,
                                       p.g.slice(v.mixed, uint64_t(at) * channels * 4, uint64_t(w_q8) * channels * 4),
                                       p.g.slice(v.logits, uint64_t(at) * vocabulary * 4, uint64_t(w_q8) * vocabulary * 4),
                                       channels, vocabulary, w_q8);
                    at += w_q8;
                }
            }
            static_cast<void>(p.g.submit());
        }
        require(p.g.memory().allocations == allocations, "known-chunk target scoring allocated GPU memory");

        const float* shared_logits = p.sampled_logit_views ? p.g.host_floats(v.logits) : nullptr;
        if (!shared_logits) {
            p.g.read(p.g.slice(v.logits, 0, uint64_t(n) * vocabulary * sizeof(float)),
                     std::as_writable_bytes(std::span(v.host_logits).subspan(vocabulary, uint64_t(n) * vocabulary)));
        }

        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t tgt = target_ids[base + t];
            require(tgt < vocabulary, "target token ID out of vocabulary range");
            const auto row = shared_logits
                ? std::span<const float>(shared_logits + uint64_t(t) * vocabulary, vocabulary)
                : std::span<const float>(v.host_logits).subspan(uint64_t(t + 1u) * vocabulary, vocabulary);

            float top1_val = -std::numeric_limits<float>::infinity();
            float top2_val = -std::numeric_limits<float>::infinity();
            uint32_t top1_id = 0;
            for (uint32_t c = 0; c < vocabulary; ++c) {
                const float val = row[c];
                require(std::isfinite(val), "nonfinite logit during known-chunk NLL scoring");
                if (val > top1_val) {
                    top2_val = top1_val;
                    top1_val = val;
                    top1_id = c;
                } else if (val > top2_val) {
                    top2_val = val;
                }
            }
            const double max_d = double(top1_val);
            const float cutoff = top1_val - 40.0f;
            double sum_exp = 0.0;
            for (uint32_t c = 0; c < vocabulary; ++c) {
                const float val = row[c];
                if (val > cutoff) {
                    sum_exp += std::exp(double(val) - max_d);
                }
            }
            const double lse = max_d + std::log(sum_exp);
            out_scores[base + t] = KnownPositionScore{
                lse - double(row[tgt]),
                top1_id,
                double(top1_val) - double(top2_val),
            };
        }
    }
}
#endif
} // namespace tokspur

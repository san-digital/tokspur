//! Private four-slot GPU serving. Only the selected slot can issue GPU commands.
//! A slot owns its session and HTTP connection until the entire job ends.
//! The scheduler lock is separate from the worker lock so arrivals can
//! register while the previous command is still on the GPU.

use super::{
    AgentQueue, AtomicBool, CallbackFailed, Condvar, Duration, Instant, Job, Json, LIVE_SLOTS,
    Mutex, Ordering, OwnedWorker, Priority, PrivateState, ServeError, ServeSession, WorkerError,
    forks, run_job,
};
use crate::session::LIVE_PROTECTED_TAIL as PROTECTED_TAIL;
use std::sync::{Arc, MutexGuard};

type WorkerResult<T> = Result<T, WorkerError>;

// The HTTP parser and SSE sink run outside the GPU permit. Give the next
// packet a brief chance to arrive before declaring its foreground blocked.
const HANDOFF: Duration = Duration::from_millis(2);
const GROUP_COALESCE: Duration = Duration::from_micros(1500);
const CANCEL_POLL: Duration = Duration::from_millis(5);
const FG_PER_BG: i128 = 12;
// Charge four units of foreground time per unit of child startup.
// Require a separate foreground publication for every grant.
const FG_PER_START: i128 = 4;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GroupPolicy {
    max_unrelated_lanes: usize,
    max_fork_lanes: usize,
}

impl GroupPolicy {
    fn from_ready(ready: &Json, qwen4: bool) -> Self {
        if !matches!(
            ready.find("live_grouped_decode_v1"),
            Ok(Some(Json::Bool(true)))
        ) {
            return Self::default();
        }
        let count = |key| ready.find(key).ok()??.unsigned_integer().ok();
        // Older workers have no capacity receipt. Keep the two-lane Qwen4 control in that case.
        let max_unrelated_lanes = match (
            qwen4,
            count("live_group_prepared_rows"),
            count("live_group_allowed_rows"),
            count("live_group_max_unrelated_lanes"),
        ) {
            (false, ..) => 4,
            (true, Some(16), Some(8 | 12 | 16), Some(lanes @ 2..=4)) => lanes as usize,
            _ => 2,
        };
        Self {
            max_unrelated_lanes,
            max_fork_lanes: 2,
        }
    }

    const fn enabled(self) -> bool {
        self.max_unrelated_lanes >= 2 || self.max_fork_lanes >= 2
    }

    fn limit_for(self, any_fork_bound: bool) -> usize {
        if any_fork_bound {
            self.max_fork_lanes
        } else {
            self.max_unrelated_lanes
        }
    }
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    let Ok(guard) = mutex.lock() else {
        std::process::abort()
    };
    guard
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Plan,
    Seal,
    TrySeal,
    ChildPlan,
    FreshStage,
    SuffixStage(u64),
    SuffixFinish,
    ChildStart,
    ChildDecode,
    Prefill,
    Decode,
    UnbufferedDecode,
    Publish,
    LateDecode,
    LatePublish,
    Tail,
    Drain,
    Abort,
}

impl Kind {
    fn fresh_stage(self) -> bool {
        self == Self::FreshStage
    }

    fn needs_prefill(self) -> bool {
        if self.fresh_stage() {
            return true;
        }
        matches!(
            self,
            Self::Plan
                | Self::Seal
                | Self::ChildPlan
                | Self::Prefill
                | Self::SuffixStage(_)
                | Self::SuffixFinish
        )
    }

    fn starts_child(self) -> bool {
        matches!(
            self,
            Self::Seal
                | Self::TrySeal
                | Self::ChildPlan
                | Self::SuffixStage(_)
                | Self::SuffixFinish
                | Self::ChildStart
        )
    }

    fn metered(self) -> bool {
        self.starts_child() || matches!(self, Self::Decode | Self::ChildDecode)
    }

    fn output(self) -> bool {
        !self.needs_prefill() && !matches!(self, Self::Abort | Self::TrySeal)
    }

    fn can_group_decode(self) -> bool {
        matches!(
            self,
            Self::Decode
                | Self::UnbufferedDecode
                | Self::LateDecode
                | Self::Tail
                | Self::ChildDecode
        )
    }

    // The probe and the actual packet must agree on the compute frontier.
    // The scheduler rechecks the waiting children at both boundaries.
    fn publication(remaining: u64) -> Self {
        if remaining <= PROTECTED_TAIL {
            Self::Drain
        } else if remaining <= 16 {
            Self::LatePublish
        } else {
            Self::Publish
        }
    }

    fn is_publication(self) -> bool {
        matches!(self, Self::Publish | Self::LatePublish)
    }

    fn from_request(request: &Json) -> Result<Self, ServeError> {
        if let Some(prompt) = request.find("live_prefill_plan")? {
            let root = request.find("live_root")?;
            if let Some(value) = root {
                tokspur_wire::worker::LivePrefillPlan::validate_root(value)?;
            }
            let repeat = request.find("live_repeat_restore")?;
            let edit = request.find("live_edit_restore")?;
            if prompt.array()?.is_empty()
                || request.object()?.len()
                    != 2 + usize::from(root.is_some())
                        + usize::from(repeat.is_some())
                        + usize::from(edit.is_some())
                || (edit.is_some() && (repeat.is_none() || edit != Some(&Json::Bool(true))))
                || (repeat.is_some()
                    && (repeat != Some(&Json::Bool(true))
                        || root.is_some()
                        || request.find("retain_live_prompt")? != Some(&Json::Bool(false))))
                || !matches!(request.find("retain_live_prompt")?, Some(Json::Bool(_)))
            {
                return Err(WorkerError::Refused("invalid live prefill plan request").into());
            }
            return Ok(Self::Plan);
        }
        let generation = request.find("mtp_generation")?;
        if let Some(generation) = generation
            && generation.find("abort")? == Some(&Json::Bool(true))
        {
            return Ok(Self::Abort);
        }
        let output = request
            .find("generate")?
            .map(Json::unsigned_integer)
            .transpose()?
            .unwrap_or(0);
        if output == 0 {
            return Ok(Self::Prefill);
        }
        // Use the native compute budget, not the number of visible IDs.
        // Unpublished overflow may already have consumed the last round.
        let Some(generation) = generation else {
            return Ok(Self::Tail);
        };
        let counter = |field: &str| -> Result<u64, ServeError> {
            Ok(generation
                .find(field)?
                .map(Json::unsigned_integer)
                .transpose()?
                .unwrap_or(0))
        };
        let pending = counter("pending")?;
        let publication = Self::publication(counter("remaining_compute")?);
        Ok(match pending.cmp(&output) {
            std::cmp::Ordering::Equal => publication,
            std::cmp::Ordering::Greater => Self::Drain,
            std::cmp::Ordering::Less if publication == Self::Drain => Self::Tail,
            std::cmp::Ordering::Less if publication == Self::LatePublish => Self::LateDecode,
            std::cmp::Ordering::Less if pending == 0 => Self::UnbufferedDecode,
            std::cmp::Ordering::Less => Self::Decode,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Packet {
    priority: Priority,
    kind: Kind,
    is_plan: bool,
    fork_bound: bool,
    rows_left: u64,
}

impl Packet {
    #[cfg(test)]
    const fn new(priority: Priority, kind: Kind) -> Self {
        Self::with_rows(priority, kind, 0)
    }

    const fn with_rows(priority: Priority, kind: Kind, rows_left: u64) -> Self {
        Self::build(priority, kind, false, rows_left)
    }

    const fn with_decode(priority: Priority, kind: Kind, fork_bound: bool) -> Self {
        Self::build(priority, kind, fork_bound, 0)
    }

    const fn build(priority: Priority, kind: Kind, fork_bound: bool, rows_left: u64) -> Self {
        let is_plan = matches!(kind, Kind::Plan | Kind::ChildPlan);
        // A plan is read-only control traffic. It competes for the same
        // turn as prefill but does not advance MTP or earn decode credit.
        let kind = match kind {
            Kind::FreshStage => Kind::Prefill,
            Kind::Plan => Kind::Prefill,
            Kind::Tail | Kind::LateDecode | Kind::UnbufferedDecode
                if matches!(priority, Priority::Background) =>
            {
                Kind::Decode
            }
            Kind::Publish | Kind::LatePublish if matches!(priority, Priority::Background) => {
                Kind::Drain
            }
            other => other,
        };
        Self {
            priority,
            kind,
            is_plan,
            fork_bound,
            rows_left,
        }
    }
}

#[derive(Clone, Copy)]
struct Waiter {
    packet: Packet,
    since: Instant,
    peer_prefill_wait_ns: u64,
    has_decode_request: bool,
    deadline: Option<Instant>,
}

struct Grant {
    charged: bool,
    peer_prefill_wait_ns: u64,
}

#[derive(Debug, Eq, PartialEq)]
enum Picked {
    Solo(usize),
    Group(Vec<usize>),
}

struct GroupMemberPlan {
    slot: usize,
    packet: Packet,
    since: Instant,
    deadline: Instant,
    charged: bool,
    peer_prefill_wait_ns: u64,
    request: Json,
}

struct GroupGrant {
    epoch: u64,
    exec_slot: usize,
    priority: Priority,
    members: Vec<GroupMemberPlan>,
}

struct GroupSlotOutcome {
    charged: bool,
    first_wire_member: bool,
    is_executor: bool,
    group_size: u64,
    peer_prefill_wait_ns: u64,
    wait_ns: u64,
    elapsed_ns: u64,
    command_end: Option<Instant>,
    result: WorkerResult<tokspur_wire::worker::LiveGroupReply>,
}

impl GroupGrant {
    fn outcome(
        &self,
        member: &GroupMemberPlan,
        started: Instant,
        elapsed_ns: u64,
        command_end: Option<Instant>,
        result: WorkerResult<tokspur_wire::worker::LiveGroupReply>,
    ) -> GroupSlotOutcome {
        GroupSlotOutcome {
            charged: member.charged,
            first_wire_member: member.slot == self.members[0].slot,
            is_executor: member.slot == self.exec_slot,
            group_size: self.members.len() as u64,
            peer_prefill_wait_ns: member.peer_prefill_wait_ns,
            wait_ns: started.saturating_duration_since(member.since).as_nanos() as u64,
            elapsed_ns,
            command_end,
            result,
        }
    }
}

enum DecodeTurn {
    Solo(Grant),
    Leader(GroupGrant),
    Follower(GroupSlotOutcome),
}

fn reply_generation_active(done: &Json) -> bool {
    done.find("native_mtp_generation")
        .ok()
        .flatten()
        .and_then(|g| g.find("active").ok().flatten())
        .and_then(|a| a.boolean().ok())
        .unwrap_or(false)
}

fn reply_pending_overflow(done: &Json) -> u64 {
    done.find("native_mtp_generation")
        .ok()
        .flatten()
        .and_then(|g| g.find("overflow").ok().flatten())
        .and_then(|o| o.unsigned_integer().ok())
        .unwrap_or(0)
}

fn request_has_authoritative_anchor(request: &Json) -> bool {
    request
        .find("mtp_generation")
        .ok()
        .flatten()
        .and_then(|g| g.find("authoritative_anchor").ok().flatten())
        .is_some()
}

#[derive(Default)]
struct Schedule {
    policy: GroupPolicy,
    waiting: [Option<Waiter>; LIVE_SLOTS],
    decode_requests: [Option<Json>; LIVE_SLOTS],
    handoff: [Option<Instant>; LIVE_SLOTS],
    decode_handoff: [Option<(Priority, bool, Instant)>; LIVE_SLOTS],
    in_flight_group: [Option<u64>; LIVE_SLOTS],
    completed_outcomes: [Option<GroupSlotOutcome>; LIVE_SLOTS],
    group_epoch: u64,
    // A client may issue foreground work in response to a stream opening.
    // This window is never a runnable foreground and earns no credit.
    stream_open: Option<(usize, Instant)>,
    busy: bool,
    next_fg: usize,
    next_bg: usize,
    // Mirrors the worker's acknowledgement, even after a cancelled HTTP
    // request. Release or final publication relinquishes prefill scratch.
    suffix_owner: Option<usize>,
    fresh_owner: Option<usize>,
    // Several child plans can finish in one publication window. Only the slot that owns a handoff can clear it.
    suffix_handoff: [Option<Instant>; LIVE_SLOTS],
    charge_return: bool,
    // In foreground nanoseconds. An underestimated background quantum incurs
    // debt. No additional grant until both the debt and the next cost fit.
    balance: i128,
    // In the two-lane trial the decoder gets as much time as the last competing prefill packet took.
    decode_until: Option<Instant>,
    last_fg_ns: i128,
    last_bg_ns: [i128; LIVE_SLOTS],
    fresh_fg: bool,
    slot_rows_left: [Option<u64>; LIVE_SLOTS],
    prefill_packets_left: [usize; LIVE_SLOTS],
    awaiting_first_output: [bool; LIVE_SLOTS],
    decoded_since_prefill: [bool; LIVE_SLOTS],
    // Tracks whether a background child slot has completed its first output turn,
    // preserving cohort admission and credit thresholds for the final unstarted sibling.
    child_started: [bool; LIVE_SLOTS],
    // Set when a background slot actually flushes its first non-empty UTF-8 content chunk
    // (including authoritative prefill_first_token after SuffixFinish), so Packet 0 yields
    // startup priority to siblings that have not published their first token yet.
    first_content_published: [bool; LIVE_SLOTS],
    // True between claiming a Priority::Foreground job from AgentQueue and registering
    // its first gate packet so prompt tokenisation cannot lose a race to a background prefill.
    claiming_foreground: [bool; LIVE_SLOTS],
    // True between claiming a background fork-child job from AgentQueue and registering
    // its ChildPlan packet so the parent's in-flight decode round retains credit for the child.
    claiming_child_startup: [bool; LIVE_SLOTS],
    // True across a background fork child's entire lifetime (from slot claim through end)
    // so inter-packet user-space hops never drop the 3-sibling cohort threshold.
    child_active: [bool; LIVE_SLOTS],
    // A charged first packet used the preview and left no overflow. Only a stream that published it can borrow credit for the next decode.
    post_preview_catchup: [bool; LIVE_SLOTS],
    // Set once a background slot receives a charged output turn in the active foreground window,
    // so post-preview catch-up preempts a peer's extra turn without starving an uncharged stream.
    charged_in_fg: [bool; LIVE_SLOTS],
    #[cfg(test)]
    normal_post_preview_rotation: bool,
}

impl Schedule {
    fn can_catch_up(&self, slot: usize) -> bool {
        self.post_preview_catchup[slot] && self.first_content_published[slot]
    }

    const fn use_normal_post_preview_rotation(&self) -> bool {
        #[cfg(test)]
        {
            self.normal_post_preview_rotation
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    fn published_first_content(&mut self, slot: usize, now: Instant) {
        self.first_content_published[slot] = true;
        if !self.busy && self.foregrounds(now) == 0 {
            self.stream_open = Some((slot, now + HANDOFF));
        }
    }

    fn runnable(&self, slot: usize, kind: Kind) -> bool {
        !kind.needs_prefill() || self.suffix_owner.is_none_or(|owner| owner == slot)
    }

    fn foregrounds(&self, now: Instant) -> usize {
        (0..LIVE_SLOTS)
            .filter(|&i| {
                self.claiming_foreground[i]
                    || self.waiting[i].is_some_and(|w| {
                        w.packet.priority == Priority::Foreground && self.runnable(i, w.packet.kind)
                    })
                    || self.handoff[i].is_some_and(|until| now < until)
            })
            .count()
    }

    fn next(&self, cursor: usize, matches: impl Fn(Packet) -> bool) -> Option<usize> {
        (0..LIVE_SLOTS)
            .map(|offset| (cursor + offset) % LIVE_SLOTS)
            .find(|&i| {
                self.waiting[i]
                    .is_some_and(|w| self.runnable(i, w.packet.kind) && matches(w.packet))
            })
    }

    fn background_startup(&self) -> Option<usize> {
        // Drain read-only child plans together before a sibling claims prefill
        // scratch, and let each child publish once before spending credit on a
        // second decode round for an already-started sibling. Only the scratch
        // owner can resume a paused suffix packet.
        let waiting = |matches: fn(Kind) -> bool| {
            self.next(self.next_bg, |p| {
                p.priority == Priority::Background && matches(p.kind)
            })
        };
        waiting(|kind| kind == Kind::ChildPlan)
            .or_else(|| waiting(|kind| kind == Kind::ChildStart))
            .or_else(|| waiting(Kind::starts_child))
    }

    fn waiting_for_suffix(&self, now: Instant) -> bool {
        self.suffix_handoff
            .iter()
            .flatten()
            .any(|until| now < *until)
    }

    fn has_unstarted_child_work(&self, now: Instant) -> bool {
        self.suffix_owner.is_some()
            || self.waiting_for_suffix(now)
            || self.claiming_child_startup.iter().any(|&c| c)
            || self
                .waiting
                .iter()
                .flatten()
                .any(|w| w.packet.priority == Priority::Background && w.packet.kind.starts_child())
    }

    fn has_background_demand(&self, now: Instant) -> bool {
        self.has_unstarted_child_work(now)
            || self.waiting.iter().flatten().any(|w| {
                w.packet.priority == Priority::Background
                    && matches!(w.packet.kind, Kind::Decode | Kind::ChildDecode)
            })
    }

    fn background_work(&self, now: Instant) -> Option<usize> {
        let hold_child_decode = self.has_unstarted_child_work(now);
        self.background_startup().or_else(|| {
            self.next(self.next_bg, |p| {
                p.priority == Priority::Background
                    && (p.kind == Kind::Decode
                        || (!hold_child_decode && p.kind == Kind::ChildDecode))
            })
        })
    }

    fn started_siblings(&self, exclude: usize) -> usize {
        (0..LIVE_SLOTS)
            .filter(|&i| i != exclude && self.child_started[i])
            .count()
    }

    fn last_child_start(&self, slot: usize, kind: Kind) -> bool {
        !self.child_started[slot]
            && self.started_siblings(slot) == LIVE_SLOTS - 2
            && (kind == Kind::ChildStart
                || (self.suffix_owner == Some(slot)
                    && matches!(kind, Kind::SuffixStage(_) | Kind::SuffixFinish)))
    }

    fn affordable_background(&self, foreground: Kind, now: Instant) -> Option<usize> {
        if !self.fresh_fg {
            return None;
        }
        // Decode holds pending text until a fresh verification finishes.
        // In mixed traffic the publish probe may have declined a costly
        // child. Substituting a cheaper unrelated job here would put two
        // computations in one visible gap. Keep the no-overflow fallback.
        if foreground == Kind::Decode
            && (self.suffix_owner.is_some()
                || self
                    .waiting
                    .iter()
                    .flatten()
                    .any(|w| w.packet.kind.starts_child() || w.packet.kind == Kind::ChildDecode))
        {
            return None;
        }
        let mut background = self.background_work(now)?;
        let kind = self.waiting[background]?.packet.kind;
        let last_start = self.last_child_start(background, kind);
        // Do not substitute another grant if the last child went away
        // between the probe and the foreground packet.
        if foreground == Kind::LatePublish && !last_start {
            return None;
        }
        if kind.starts_child() {
            // Do not combine a child quantum with the next foreground
            // verification. The queued publish uses already committed IDs.
            let estimate = match kind {
                Kind::ChildPlan => 250_000,
                Kind::SuffixStage(1..=5) | Kind::SuffixFinish => 15_000_000,
                _ => self.last_fg_ns,
            };
            // A full pool can run out of publications before the last
            // child produces any text, and siblings arriving together should
            // begin staging as a cohort instead of waiting four rounds ahead.
            // Advance at most half of this startup quantum's estimate while
            // charging the full turn in complete() and keeping the protected
            // foreground tail intact.
            let unstarted_siblings = self
                .waiting
                .iter()
                .flatten()
                .filter(|w| {
                    w.packet.priority == Priority::Background && w.packet.kind.starts_child()
                })
                .count();
            let active_siblings = (0..LIVE_SLOTS)
                .filter(|&i| {
                    self.child_active[i]
                        || self.child_started[i]
                        || self.waiting[i].is_some_and(|w| {
                            w.packet.priority == Priority::Background
                                && w.packet.kind.starts_child()
                        })
                })
                .count();
            let sibling_cohort = unstarted_siblings >= 2
                || (kind != Kind::ChildStart && active_siblings >= LIVE_SLOTS - 1);
            let cost = FG_PER_START * estimate;
            let threshold = if last_start || (sibling_cohort && foreground == Kind::Publish) {
                cost / 2
            } else {
                cost
            };
            if foreground.is_publication() && estimate > 0 && self.balance >= threshold {
                return Some(background);
            }
        }
        if kind.starts_child() || (kind == Kind::ChildDecode && foreground != Kind::Publish) {
            // Even a later child decode can double a foreground gap when
            // back-to-back with verification. Keep those on publishes.
            // Single-token rounds may have no pending text to publish.
            // Keep the existing decode allowance for other waiting jobs.
            background = self.next(self.next_bg, |p| {
                p.priority == Priority::Background && p.kind == Kind::Decode
            })?;
        }
        let is_bg_decode = |sl: usize| {
            self.waiting[sl].is_some_and(|w| {
                w.packet.priority == Priority::Background
                    && w.packet.kind == Kind::Decode
                    && self.runnable(sl, Kind::Decode)
            })
        };
        let full_threshold_for = |sl: usize| -> Option<i128> {
            let est = self.bg_decode_estimate_ns(sl);
            if est <= 0 {
                return None;
            }
            let c = FG_PER_BG * est;
            match foreground {
                Kind::Publish | Kind::Decode => Some(c),
                Kind::UnbufferedDecode => Some(c + c / 2),
                _ => None,
            }
        };
        if !self.use_normal_post_preview_rotation() && self.charged_in_fg[background] {
            // Serve an affordable waiting decoder that still has zero charges in this
            // foreground window before granting a second full-cost turn to an already-charged peer.
            for offset in 0..LIVE_SLOTS {
                let sl = (self.next_bg + offset) % LIVE_SLOTS;
                if !self.charged_in_fg[sl]
                    && is_bg_decode(sl)
                    && full_threshold_for(sl).is_some_and(|req| self.balance >= req)
                {
                    return Some(sl);
                }
            }
        }
        let find_catch_up = || {
            for offset in 0..LIVE_SLOTS {
                let sl = (self.next_bg + offset) % LIVE_SLOTS;
                if self.can_catch_up(sl) && is_bg_decode(sl) {
                    let est = self.bg_decode_estimate_ns(sl);
                    if est > 0 && self.balance >= (FG_PER_BG * est) / 2 {
                        return Some(sl);
                    }
                }
            }
            None
        };
        if foreground == Kind::Publish
            && !self.use_normal_post_preview_rotation()
            && self.charged_in_fg[background]
            && !self.can_catch_up(background)
            && let Some(sl) = find_catch_up()
        {
            return Some(sl);
        }
        let estimate = self.bg_decode_estimate_ns(background);
        let cost = FG_PER_BG * estimate;
        let threshold = match foreground {
            Kind::Publish if self.can_catch_up(background) => cost / 2,
            Kind::Publish | Kind::Decode => cost,
            Kind::UnbufferedDecode => cost + cost / 2,
            _ => return None,
        };
        if estimate > 0 && self.balance >= threshold {
            return Some(background);
        }
        if foreground == Kind::Publish {
            return find_catch_up();
        }
        None
    }

    // A probe is advisory, never a reservation. The real packet rechecks
    // priority, runnable peers and credit when it reaches the gate.
    fn can_publish(
        &self,
        slot: usize,
        priority: Priority,
        now: Instant,
        publication: Kind,
    ) -> bool {
        priority == Priority::Foreground
            && !self.busy
            && self.handoff[slot].is_some_and(|until| now < until)
            && self.foregrounds(now) == 1
            && self.next(0, |p| p.kind == Kind::Abort).is_none()
            && self.affordable_background(publication, now).is_some()
    }

    fn blocked_input(&self) -> bool {
        self.suffix_owner.is_some()
            && self
                .waiting
                .iter()
                .flatten()
                .any(|w| w.packet.priority == Priority::Foreground && w.packet.kind.needs_prefill())
    }

    fn set_plan(&mut self, slot: usize, packets: usize, rows_left: u64) {
        if packets > 0 {
            self.prefill_packets_left[slot] = packets;
            self.slot_rows_left[slot] = Some(rows_left);
            self.awaiting_first_output[slot] = true;
        } else {
            self.clear_plan(slot);
        }
    }

    fn advance_prefill(&mut self, slot: usize, packets_left: usize, rows_left: u64) {
        self.prefill_packets_left[slot] = packets_left;
        self.slot_rows_left[slot] = (packets_left > 0).then_some(rows_left);
    }

    fn clear_plan(&mut self, slot: usize) {
        self.prefill_packets_left[slot] = 0;
        self.slot_rows_left[slot] = None;
        self.awaiting_first_output[slot] = false;
    }

    fn has_foreground_prefill(&self, now: Instant) -> bool {
        (0..LIVE_SLOTS).any(|i| {
            self.waiting[i].is_some_and(|w| {
                w.packet.priority == Priority::Foreground
                    && !w.packet.is_plan
                    && w.packet.kind.needs_prefill()
                    && self.runnable(i, w.packet.kind)
            }) || (self.waiting[i].is_none()
                && self.prefill_packets_left[i] > 0
                && self.handoff[i].is_some_and(|until| now < until)
                && self.runnable(i, Kind::Prefill))
        })
    }

    fn pick_foreground(&self, now: Instant) -> Option<usize> {
        // Run read-only plans and live seals first so newly arrived prompts
        // publish their cache-adjusted remaining rows before a long prefill.
        if let Some(control) = self.next(self.next_fg, |p| {
            p.priority == Priority::Foreground
                && (p.is_plan || matches!(p.kind, Kind::TrySeal | Kind::Seal))
        }) {
            return Some(control);
        }
        let has_prefill = self.has_foreground_prefill(now);
        if !has_prefill {
            return self.next(self.next_fg, |p| {
                p.priority == Priority::Foreground && p.kind.output()
            });
        }
        // Give each streaming client one decode round (plus any zero-compute
        // overflow drain) between prefill packets.
        let protect_decode = self.decode_until.is_some_and(|until| now < until);
        for offset in 0..LIVE_SLOTS {
            let slot = (self.next_fg + offset) % LIVE_SLOTS;
            if let Some(w) = self.waiting[slot]
                && w.packet.priority == Priority::Foreground
                && w.packet.kind.output()
                && self.runnable(slot, w.packet.kind)
                && (protect_decode
                    || !self.decoded_since_prefill[slot]
                    || matches!(
                        w.packet.kind,
                        Kind::Publish | Kind::LatePublish | Kind::Drain
                    ))
            {
                return Some(slot);
            }
        }
        // At each packet boundary, run the runnable prompt with the fewest rows left.
        let mut best: Option<(usize, u64)> = None;
        for offset in 0..LIVE_SLOTS {
            let slot = (self.next_fg + offset) % LIVE_SLOTS;
            if let Some(w) = self.waiting[slot]
                && w.packet.priority == Priority::Foreground
                && !w.packet.is_plan
                && w.packet.kind.needs_prefill()
                && self.runnable(slot, w.packet.kind)
                && best.is_none_or(|(_, best_rows)| w.packet.rows_left < best_rows)
            {
                best = Some((slot, w.packet.rows_left));
            }
        }
        let (best_slot, best_rows) = best?;
        let yield_to_handoff = (0..LIVE_SLOTS).any(|i| {
            self.waiting[i].is_none()
                && self.handoff[i].is_some_and(|until| now < until)
                && ((protect_decode && self.decoded_since_prefill[i])
                    || (self.awaiting_first_output[i]
                        && self.prefill_packets_left[i] == 0
                        && !self.decoded_since_prefill[i])
                    || (self.prefill_packets_left[i] > 0
                        && self.runnable(i, Kind::Prefill)
                        && self.slot_rows_left[i].is_some_and(|rows| rows < best_rows)))
        });
        (!yield_to_handoff).then_some(best_slot)
    }

    fn pick(&self, now: Instant) -> Option<usize> {
        if self.busy {
            return None;
        }
        // Cleanup cannot remain behind a suspended background job.
        if let Some(abort) = self.next(0, |p| p.kind == Kind::Abort) {
            return Some(abort);
        }
        let fg = self.foregrounds(now);
        if fg == 0 {
            // A waiting prefill cannot run until this owner releases scratch.
            // A live handoff or another runnable foreground takes precedence.
            if self.blocked_input() {
                return self.suffix_owner.filter(|&owner| {
                    self.waiting[owner].is_some_and(|w| w.packet.kind.needs_prefill())
                });
            }
            if self.stream_open.is_some_and(|(_, until)| now < until) {
                return None;
            }
            // Run eligible startup work before waiting on a sibling's handoff. Only the scratch owner can advance a staged suffix.
            return self.background_startup().or_else(|| {
                if self.waiting_for_suffix(now) {
                    return None;
                }
                let candidate = self.next(self.next_bg, |p| p.priority == Priority::Background)?;
                if let Some(w) = self.waiting[candidate]
                    && !w.packet.is_plan
                    && w.packet.kind == Kind::Prefill
                    && w.packet.rows_left >= 512
                    && now < w.since + GROUP_COALESCE
                {
                    return None;
                }
                Some(candidate)
            });
        }
        // Background publication only drains committed tokens. Waiting for another paid decode can hide an entire first round from the client.
        if let Some(slot) = self.next(self.next_bg, |p| {
            p.priority == Priority::Background && p.kind == Kind::Drain
        }) {
            return Some(slot);
        }
        let next = self.pick_foreground(now);
        // Require the actual next foreground command. During handoff we
        // cannot yet know if it will be a prefill, drain or protected tail.
        if fg == 1
            && let Some(waiter) = next.and_then(|slot| self.waiting[slot])
        {
            if let Some(background) = self.affordable_background(waiter.packet.kind, now) {
                return Some(background);
            }
            if waiter.packet.kind == Kind::Publish && self.fresh_fg && self.waiting_for_suffix(now)
            {
                return None;
            }
        }
        next
    }

    fn bg_decode_estimate_ns(&self, slot: usize) -> i128 {
        match self.last_bg_ns[slot] {
            0 => self.last_fg_ns,
            ns => ns,
        }
    }

    fn arm_decode_handoff(
        &mut self,
        slot: usize,
        priority: Priority,
        fork_bound: bool,
        now: Instant,
    ) {
        if self.policy.enabled() {
            self.decode_handoff[slot] = Some((priority, fork_bound, now + GROUP_COALESCE));
        }
    }

    fn scratch_available_for_group(&self) -> bool {
        if self.suffix_owner == self.fresh_owner {
            return true;
        }
        self.suffix_owner.is_none()
    }

    fn pick_action(&self, now: Instant) -> Option<Picked> {
        let slot = self.pick(now)?;
        // Grouped verification needs the scratch space held by a paused suffix.
        if !self.policy.enabled() || !self.scratch_available_for_group() {
            return Some(Picked::Solo(slot));
        }
        let waiter = self.waiting[slot]?;
        if !waiter.has_decode_request
            || !waiter.packet.kind.can_group_decode()
            || waiter.deadline.is_some_and(|dl| now >= dl)
        {
            return Some(Picked::Solo(slot));
        }
        let mut group = vec![slot];
        let mut any_fork = waiter.packet.fork_bound;
        match waiter.packet.priority {
            Priority::Foreground => {
                let has_prefill = self.has_foreground_prefill(now);
                for offset in 1..LIVE_SLOTS {
                    let peer = (slot + offset) % LIVE_SLOTS;
                    let Some(pw) = self.waiting[peer] else {
                        continue;
                    };
                    if pw.packet.priority == Priority::Foreground
                        && pw.has_decode_request
                        && pw.packet.kind.can_group_decode()
                        && pw.deadline.is_none_or(|dl| now < dl)
                        && self.runnable(peer, pw.packet.kind)
                        && (!has_prefill || !self.decoded_since_prefill[peer])
                    {
                        let next_fork = any_fork || pw.packet.fork_bound;
                        if group.len() < self.policy.limit_for(next_fork) {
                            group.push(peer);
                            any_fork = next_fork;
                        }
                    }
                }
                if !has_prefill && group.len() < self.policy.limit_for(any_fork) {
                    let should_wait = (0..LIVE_SLOTS).any(|peer| {
                        self.waiting[peer].is_none()
                            && self.decode_handoff[peer].is_some_and(|(prio, p_fork, until)| {
                                prio == Priority::Foreground
                                    && now < until
                                    && group.len() < self.policy.limit_for(any_fork || p_fork)
                            })
                    });
                    if should_wait {
                        return None;
                    }
                }
            }
            Priority::Background => {
                let fg = self.foregrounds(now);
                if fg == 0 {
                    for offset in 1..LIVE_SLOTS {
                        let peer = (slot + offset) % LIVE_SLOTS;
                        let Some(pw) = self.waiting[peer] else {
                            continue;
                        };
                        if pw.packet.priority == Priority::Background
                            && pw.has_decode_request
                            && matches!(pw.packet.kind, Kind::Decode | Kind::ChildDecode)
                            && pw.deadline.is_none_or(|dl| now < dl)
                            && self.runnable(peer, pw.packet.kind)
                        {
                            let next_fork = any_fork || pw.packet.fork_bound;
                            if group.len() < self.policy.limit_for(next_fork) {
                                group.push(peer);
                                any_fork = next_fork;
                            }
                        }
                    }
                    if group.len() < self.policy.limit_for(any_fork) {
                        let should_wait = (0..LIVE_SLOTS).any(|peer| {
                            self.waiting[peer].is_none()
                                && self.decode_handoff[peer].is_some_and(|(prio, p_fork, until)| {
                                    prio == Priority::Background
                                        && now < until
                                        && group.len() < self.policy.limit_for(any_fork || p_fork)
                                })
                        });
                        if should_wait {
                            return None;
                        }
                    }
                } else if fg == 1 && matches!(waiter.packet.kind, Kind::Decode | Kind::ChildDecode)
                {
                    let fg_kind = self
                        .pick_foreground(now)
                        .and_then(|fg_slot| self.waiting[fg_slot])
                        .map(|w| w.packet.kind);
                    // Group members spend the same foreground credit as a solo turn and must respect the same sibling startup hold.
                    let allow_child =
                        fg_kind == Some(Kind::Publish) && !self.has_unstarted_child_work(now);
                    let first_est = self.bg_decode_estimate_ns(slot);
                    let base_cost = FG_PER_BG * first_est;
                    let mut required = if fg_kind == Some(Kind::UnbufferedDecode) {
                        base_cost + base_cost / 2
                    } else {
                        base_cost
                    };
                    if first_est > 0 {
                        for offset in 1..LIVE_SLOTS {
                            let peer = (slot + offset) % LIVE_SLOTS;
                            let Some(pw) = self.waiting[peer] else {
                                continue;
                            };
                            if pw.packet.priority == Priority::Background
                                && pw.has_decode_request
                                && matches!(pw.packet.kind, Kind::Decode | Kind::ChildDecode)
                                && pw.deadline.is_none_or(|dl| now < dl)
                                && (pw.packet.kind != Kind::ChildDecode || allow_child)
                                && self.runnable(peer, pw.packet.kind)
                            {
                                let next_fork = any_fork || pw.packet.fork_bound;
                                let peer_est = self.bg_decode_estimate_ns(peer);
                                let next_req = required + FG_PER_BG * peer_est;
                                if group.len() < self.policy.limit_for(next_fork)
                                    && peer_est > 0
                                    && self.balance >= next_req
                                {
                                    group.push(peer);
                                    any_fork = next_fork;
                                    required = next_req;
                                }
                            }
                        }
                    }
                }
            }
        }
        if group.len() >= 2 {
            Some(Picked::Group(group))
        } else {
            Some(Picked::Solo(slot))
        }
    }

    fn register(&mut self, slot: usize, packet: Packet, since: Instant) {
        self.register_entry(slot, packet, since, None, None);
    }

    fn register_decode(
        &mut self,
        slot: usize,
        packet: Packet,
        request: Json,
        since: Instant,
        deadline: Instant,
    ) {
        self.register_entry(slot, packet, since, Some(request), Some(deadline));
    }

    fn register_entry(
        &mut self,
        slot: usize,
        packet: Packet,
        since: Instant,
        request: Option<Json>,
        deadline: Option<Instant>,
    ) {
        debug_assert!(self.waiting[slot].is_none());
        debug_assert!(self.in_flight_group[slot].is_none());
        self.claiming_foreground[slot] = false;
        self.claiming_child_startup[slot] = false;
        if packet.priority == Priority::Background
            && (packet.kind.starts_child() || packet.kind == Kind::ChildDecode)
        {
            self.child_active[slot] = true;
        } else if packet.kind != Kind::Abort
            && (packet.priority != Priority::Background || packet.kind != Kind::Drain)
        {
            self.child_active[slot] = false;
        }
        if packet.priority != Priority::Background || packet.kind == Kind::ChildPlan {
            self.first_content_published[slot] = false;
        }
        if packet.priority != Priority::Background || !packet.kind.output() {
            self.post_preview_catchup[slot] = false;
        }
        if packet.priority != Priority::Background
            || (!packet.kind.output() && packet.kind != Kind::Drain)
        {
            self.charged_in_fg[slot] = false;
        }
        if packet.priority == Priority::Background && packet.kind == Kind::ChildDecode {
            self.child_started[slot] = true;
        } else if packet.priority != Priority::Background
            || (!packet.kind.starts_child() && packet.kind != Kind::Drain)
        {
            self.child_started[slot] = false;
        }
        self.handoff[slot] = None;
        self.decode_handoff[slot] = None;
        self.suffix_handoff[slot] = None;
        let has_decode_request = request.is_some();
        self.decode_requests[slot] = request;
        self.waiting[slot] = Some(Waiter {
            packet,
            since,
            peer_prefill_wait_ns: 0,
            has_decode_request,
            deadline,
        });
    }

    // The executing slot left the waiting set on grant. Only the interval
    // inside a peer's prefill command can overlap another slot's gate wait.
    // Exclude the selector, plan queries, decode, and time after the reply.
    fn account_prefill(&mut self, started: Instant, finished: Instant) {
        for waiter in self.waiting.iter_mut().flatten() {
            let overlap = finished.saturating_duration_since(started.max(waiter.since));
            waiter.peer_prefill_wait_ns += overlap.as_nanos() as u64;
        }
    }

    fn grant(&mut self, slot: usize, packet: Packet, now: Instant) -> Grant {
        let charged = packet.priority == Priority::Background
            && packet.kind.metered()
            && (self.foregrounds(now) == 1 || self.blocked_input());
        let bypassed_decode = (packet.priority == Priority::Background
            && packet.kind == Kind::Decode
            && (self.can_catch_up(slot) || (charged && !self.charged_in_fg[slot])))
            .then(|| {
                self.next(self.next_bg, |p| {
                    p.priority == Priority::Background && p.kind == Kind::Decode
                })
            })
            .flatten()
            .filter(|&normal| normal != slot);
        if packet.priority == Priority::Background && packet.kind.metered() && packet.kind.output()
        {
            self.post_preview_catchup[slot] = false;
            if charged {
                self.charged_in_fg[slot] = true;
            }
        }
        let Some(waiter) = self.waiting[slot].take() else {
            std::process::abort()
        };
        self.decode_requests[slot] = None;
        self.busy = true;
        self.stream_open = None;
        if charged && let Some(publish) = self.next(self.next_fg, |p| p.kind.is_publication()) {
            // Finish the pending publication before a later foreground
            // arrival starts a potentially long prefill. Normal rotation
            // resumes as soon as that publication gets its turn.
            self.next_fg = publish;
        }
        match packet.priority {
            Priority::Foreground => self.next_fg = (slot + 1) % LIVE_SLOTS,
            Priority::Background => {
                self.next_bg = if !self.use_normal_post_preview_rotation()
                    && let Some(normal) = bypassed_decode
                {
                    normal
                } else {
                    (slot + 1) % LIVE_SLOTS
                };
            }
        }
        Grant {
            charged,
            peer_prefill_wait_ns: waiter.peer_prefill_wait_ns,
        }
    }

    fn grant_group(&mut self, slots: &[usize], exec_slot: usize, now: Instant) -> GroupGrant {
        debug_assert!(slots.len() >= 2 && slots.contains(&exec_slot));
        let fg_before = self.foregrounds(now);
        let blocked = self.blocked_input();
        let bypassed_decode = (self.waiting[slots[0]].is_some_and(|w| {
            w.packet.priority == Priority::Background
                && w.packet.kind == Kind::Decode
                && self.can_catch_up(slots[0])
        }))
        .then(|| {
            self.next(self.next_bg, |p| {
                p.priority == Priority::Background && p.kind == Kind::Decode
            })
        })
        .flatten()
        .filter(|normal| !slots.contains(normal));
        self.group_epoch = self.group_epoch.wrapping_add(1).max(1);
        let epoch = self.group_epoch;
        let mut members = Vec::with_capacity(slots.len());
        let mut priority = Priority::Foreground;
        let mut any_charged = false;
        for (idx, &s) in slots.iter().enumerate() {
            let (Some(waiter), Some(request)) =
                (self.waiting[s].take(), self.decode_requests[s].take())
            else {
                std::process::abort()
            };
            if idx == 0 {
                priority = waiter.packet.priority;
            }
            let charged = waiter.packet.priority == Priority::Background
                && waiter.packet.kind.metered()
                && (fg_before == 1 || blocked);
            if waiter.packet.priority == Priority::Background
                && waiter.packet.kind.metered()
                && waiter.packet.kind.output()
            {
                self.post_preview_catchup[s] = false;
                if charged {
                    self.charged_in_fg[s] = true;
                }
            }
            any_charged |= charged;
            if s != exec_slot {
                self.in_flight_group[s] = Some(epoch);
            }
            members.push(GroupMemberPlan {
                slot: s,
                packet: waiter.packet,
                since: waiter.since,
                deadline: waiter.deadline.unwrap_or(now),
                charged,
                peer_prefill_wait_ns: waiter.peer_prefill_wait_ns,
                request,
            });
        }
        self.busy = true;
        self.stream_open = None;
        if any_charged && let Some(publish) = self.next(self.next_fg, |p| p.kind.is_publication()) {
            self.next_fg = publish;
        }
        // A group can span a waiting plan or drain. Give the first unserved packet its turn before the decoders requeue.
        let next = self
            .next(slots[0], |p| p.priority == priority)
            .unwrap_or_else(|| (slots[slots.len() - 1] + 1) % LIVE_SLOTS);
        match priority {
            Priority::Foreground => self.next_fg = next,
            Priority::Background => {
                self.next_bg = if !self.use_normal_post_preview_rotation()
                    && let Some(normal) = bypassed_decode
                {
                    normal
                } else {
                    next
                };
            }
        }
        GroupGrant {
            epoch,
            exec_slot,
            priority,
            members,
        }
    }

    fn complete_group(
        &mut self,
        grant: &GroupGrant,
        still_decoding: &[bool],
        elapsed: Duration,
        now: Instant,
    ) {
        self.busy = false;
        for m in &grant.members {
            if m.slot != grant.exec_slot {
                debug_assert_eq!(self.in_flight_group[m.slot], Some(grant.epoch));
                self.in_flight_group[m.slot] = None;
            }
        }
        let ns = elapsed.as_nanos() as i128;
        match grant.priority {
            Priority::Foreground => {
                let mut earns_credit = false;
                for (m, &still) in grant.members.iter().zip(still_decoding) {
                    self.handoff[m.slot] = Some(now + HANDOFF);
                    if still {
                        self.arm_decode_handoff(
                            m.slot,
                            Priority::Foreground,
                            m.packet.fork_bound,
                            now,
                        );
                    }
                    self.awaiting_first_output[m.slot] = false;
                    if matches!(
                        m.packet.kind,
                        Kind::Decode | Kind::UnbufferedDecode | Kind::LateDecode | Kind::Tail
                    ) {
                        self.decoded_since_prefill[m.slot] = true;
                    }
                    let late_start = m.packet.kind == Kind::LateDecode
                        && (0..LIVE_SLOTS).any(|i| {
                            self.waiting[i].is_some_and(|w| self.last_child_start(i, w.packet.kind))
                        });
                    earns_credit |= matches!(m.packet.kind, Kind::Decode | Kind::UnbufferedDecode)
                        || late_start;
                }
                if earns_credit {
                    self.last_fg_ns = ns;
                    self.balance += ns;
                    self.fresh_fg = self.has_background_demand(now);
                    if !self.fresh_fg {
                        self.balance = self.balance.min(0);
                    }
                }
            }
            Priority::Background => {
                let n = grant.members.len().max(1) as i128;
                let solo_est_ns = ((ns * 3) / 4).max((ns / n).max(1));
                let mut any_charged = false;
                for (m, &still) in grant.members.iter().zip(still_decoding) {
                    if still {
                        self.arm_decode_handoff(
                            m.slot,
                            Priority::Background,
                            m.packet.fork_bound,
                            now,
                        );
                    }
                    if m.packet.kind.output() {
                        self.last_bg_ns[m.slot] = solo_est_ns;
                    }
                    if matches!(m.packet.kind, Kind::ChildStart | Kind::ChildDecode) {
                        self.child_started[m.slot] = true;
                    }
                    any_charged |= m.charged;
                }
                if any_charged {
                    self.balance -= FG_PER_BG * ns;
                } else {
                    self.balance = self.balance.min(0);
                    if self.foregrounds(now) == 0 {
                        self.charged_in_fg = [false; LIVE_SLOTS];
                    }
                }
                self.fresh_fg = false;
            }
        }
    }

    fn complete(
        &mut self,
        slot: usize,
        packet: Packet,
        charged: bool,
        elapsed: Duration,
        now: Instant,
    ) {
        self.busy = false;
        let ns = elapsed.as_nanos() as i128;
        if packet.priority == Priority::Foreground {
            self.handoff[slot] = Some(now + HANDOFF);
            if !packet.is_plan && packet.kind.needs_prefill() {
                if self.decode_until.is_some()
                    && self
                        .waiting
                        .iter()
                        .flatten()
                        .any(|w| w.packet.kind.output())
                {
                    self.decode_until = Some(now + elapsed);
                }
                self.decoded_since_prefill = [false; LIVE_SLOTS];
            } else if packet.kind.output() {
                self.awaiting_first_output[slot] = false;
                if matches!(
                    packet.kind,
                    Kind::Decode | Kind::UnbufferedDecode | Kind::LateDecode | Kind::Tail
                ) {
                    self.decoded_since_prefill[slot] = true;
                }
            }
            let late_start = packet.kind == Kind::LateDecode
                && (0..LIVE_SLOTS).any(|i| {
                    self.waiting[i].is_some_and(|w| self.last_child_start(i, w.packet.kind))
                });
            if matches!(packet.kind, Kind::Decode | Kind::UnbufferedDecode) || late_start {
                self.last_fg_ns = ns;
                self.balance += ns;
                self.fresh_fg = self.has_background_demand(now);
                if !self.fresh_fg {
                    // Repay earlier overspend, but a future arrival cannot
                    // spend foreground time from before it was waiting.
                    self.balance = self.balance.min(0);
                }
            } else if packet.kind.is_publication() {
                // Even if an arrival invalidated the probe, publishing
                // overflow never authorizes another grant before fresh work.
                self.fresh_fg = false;
            }
        } else if packet.kind.metered() {
            if packet.kind.output() {
                self.last_bg_ns[slot] = ns;
            }
            if matches!(packet.kind, Kind::ChildStart | Kind::ChildDecode) {
                self.child_started[slot] = true;
            }
            if charged {
                let weight = if packet.kind.starts_child() {
                    FG_PER_START
                } else {
                    FG_PER_BG
                };
                self.balance -= weight * ns;
            } else {
                // Any old credit predates this unopposed background round.
                self.balance = self.balance.min(0);
                if self.foregrounds(now) == 0 {
                    self.charged_in_fg = [false; LIVE_SLOTS];
                }
            }
            if packet.kind == Kind::ChildPlan {
                // A read-only child plan dispatches zero GPU work. Keep the
                // publication window open so waiting siblings plan together
                // and immediately enter the first suffix stage.
                self.fresh_fg = self.fresh_fg && self.has_background_demand(now);
            } else {
                self.fresh_fg = false;
                if matches!(packet.kind, Kind::SuffixStage(_) | Kind::SuffixFinish)
                    && self.foregrounds(now) == 0
                {
                    self.suffix_handoff[slot] = Some(now + HANDOFF);
                }
            }
        }
    }

    fn end(&mut self, slot: usize, priority: Priority, now: Instant) {
        self.handoff[slot] = None;
        self.decode_handoff[slot] = None;
        self.decode_requests[slot] = None;
        self.completed_outcomes[slot] = None;
        if self.decode_until.is_some() {
            self.decode_until = Some(now);
        }
        self.clear_plan(slot);
        self.decoded_since_prefill[slot] = false;
        self.child_started[slot] = false;
        self.first_content_published[slot] = false;
        self.claiming_foreground[slot] = false;
        self.claiming_child_startup[slot] = false;
        self.child_active[slot] = false;
        self.post_preview_catchup[slot] = false;
        if priority == Priority::Background {
            self.charged_in_fg[slot] = false;
        }
        if self.stream_open.is_some_and(|(owner, _)| owner == slot) {
            self.stream_open = None;
        }
        self.suffix_handoff[slot] = None;
        debug_assert!(self.waiting[slot].is_none());
        if priority == Priority::Foreground {
            // An unrelated request must earn its own budget.
            self.balance = self.balance.min(0);
            self.fresh_fg = false;
            if self.foregrounds(now) == 0 {
                self.charged_in_fg = [false; LIVE_SLOTS];
            }
        } else {
            self.last_bg_ns[slot] = 0;
            if !self.has_background_demand(now) {
                self.balance = self.balance.min(0);
                self.fresh_fg = false;
            }
        }
    }
}

struct Gate<'a> {
    schedule: Mutex<Schedule>,
    changed: Condvar,
    available: &'a AtomicBool,
}

impl Gate<'_> {
    fn fail(&self) {
        self.available.store(false, Ordering::SeqCst);
        self.changed.notify_all();
    }

    fn publication_reply(&self, slot: usize, priority: Priority, publication: Kind) -> Json {
        let drain = self.available.load(Ordering::SeqCst)
            && lock(&self.schedule).can_publish(slot, priority, Instant::now(), publication);
        Json::new_object([("drain", Json::Bool(drain))])
    }

    fn wait_duration(&self, schedule: &Schedule, now: Instant, deadline: Instant) -> Duration {
        schedule
            .handoff
            .iter()
            .flatten()
            .chain(
                schedule
                    .decode_handoff
                    .iter()
                    .flatten()
                    .map(|(_, _, until)| until),
            )
            .chain(schedule.stream_open.iter().map(|(_, until)| until))
            .chain(schedule.suffix_handoff.iter().flatten())
            .chain(
                schedule
                    .waiting
                    .iter()
                    .flatten()
                    .filter(|w| {
                        w.packet.priority == Priority::Background
                            && !w.packet.is_plan
                            && w.packet.kind == Kind::Prefill
                            && w.packet.rows_left >= 512
                    })
                    .map(|w| w.since + GROUP_COALESCE)
                    .collect::<Vec<_>>()
                    .iter(),
            )
            .filter_map(|until| until.checked_duration_since(now))
            .fold(CANCEL_POLL.min(deadline - now), Duration::min)
    }

    fn acquire(
        &self,
        slot: usize,
        packet: Packet,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<Grant> {
        let mut schedule = lock(&self.schedule);
        schedule.register(slot, packet, Instant::now());
        self.changed.notify_all();
        loop {
            let now = Instant::now();
            let available = self.available.load(Ordering::SeqCst);
            if !available || now >= deadline || cancelled() {
                schedule.waiting[slot] = None;
                schedule.decode_requests[slot] = None;
                self.changed.notify_all();
                return Err(if available {
                    WorkerError::Cancelled("live worker request cancelled or expired")
                } else {
                    WorkerError::Refused("live GPU slots are unavailable")
                });
            }
            if matches!(schedule.pick_action(now), Some(Picked::Solo(s)) if s == slot) {
                return Ok(schedule.grant(slot, packet, now));
            }
            let wait = self.wait_duration(&schedule, now, deadline);
            let Ok((guard, _)) = self.changed.wait_timeout(schedule, wait) else {
                std::process::abort()
            };
            schedule = guard;
        }
    }

    fn acquire_decode(
        &self,
        slot: usize,
        packet: Packet,
        request: &Json,
        queued: Instant,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<DecodeTurn> {
        let mut schedule = lock(&self.schedule);
        schedule.register_decode(slot, packet, request.clone(), queued, deadline);
        self.changed.notify_all();
        loop {
            if let Some(epoch) = schedule.in_flight_group[slot] {
                while schedule.in_flight_group[slot] == Some(epoch) {
                    let Ok(guard) = self.changed.wait(schedule) else {
                        std::process::abort()
                    };
                    schedule = guard;
                }
                let Some(outcome) = schedule.completed_outcomes[slot].take() else {
                    std::process::abort()
                };
                return Ok(DecodeTurn::Follower(outcome));
            }
            if let Some(outcome) = schedule.completed_outcomes[slot].take() {
                return Ok(DecodeTurn::Follower(outcome));
            }
            let now = Instant::now();
            let available = self.available.load(Ordering::SeqCst);
            if !available || now >= deadline || cancelled() {
                schedule.waiting[slot] = None;
                schedule.decode_requests[slot] = None;
                self.changed.notify_all();
                return Err(if available {
                    WorkerError::Cancelled("live worker request cancelled or expired")
                } else {
                    WorkerError::Refused("live GPU slots are unavailable")
                });
            }
            match schedule.pick_action(now) {
                Some(Picked::Solo(s)) if s == slot => {
                    return Ok(DecodeTurn::Solo(schedule.grant(slot, packet, now)));
                }
                Some(Picked::Group(slots)) if slots.contains(&slot) => {
                    let grant = schedule.grant_group(&slots, slot, now);
                    self.changed.notify_all();
                    return Ok(DecodeTurn::Leader(grant));
                }
                _ => {}
            }
            let wait = self.wait_duration(&schedule, now, deadline);
            let Ok((guard, _)) = self.changed.wait_timeout(schedule, wait) else {
                std::process::abort()
            };
            schedule = guard;
        }
    }
}

struct Pool<'w> {
    worker: Mutex<&'w mut OwnedWorker>,
    pending: &'w Mutex<AgentQueue<Job>>,
    condition: &'w Condvar,
    gate: Gate<'w>,
    drain_timeout: Duration,
    stream_prefill: bool,
    bank_bytes: (u64, u64),
}

// The first output includes planning and prefill in its wait. The first
// charged background command reports only its own wait. Neither includes
// the lane switch in command time or feeds back into scheduling.
struct FirstOutput {
    wait_ns: u64,
    command_ns: u64,
    batch: Option<[u64; 3]>,
    mtp: Option<[u64; 7]>,
}

impl FirstOutput {
    fn json(&self) -> Json {
        let batch = self.batch.map(|[native, wall, gpu]| {
            Json::new_object([
                ("native_ns", Json::integer(native)),
                ("wall_ns", Json::integer(wall)),
                ("gpu_ns", Json::integer(gpu)),
            ])
        });
        let mtp = self.mtp.map(
            |[
                wall,
                draft,
                draft_gpu,
                verify,
                verify_gpu,
                recovery,
                recovery_gpu,
            ]| {
                Json::new_object([
                    ("wall_ns", Json::integer(wall)),
                    ("draft_wall_ns", Json::integer(draft)),
                    ("draft_gpu_ns", Json::integer(draft_gpu)),
                    ("verification_wall_ns", Json::integer(verify)),
                    ("verification_gpu_ns", Json::integer(verify_gpu)),
                    ("recovery_wall_ns", Json::integer(recovery)),
                    ("recovery_gpu_ns", Json::integer(recovery_gpu)),
                ])
            },
        );
        Json::new_object([
            ("wait_ns", Json::integer(self.wait_ns)),
            ("command_ns", Json::integer(self.command_ns)),
            ("batch", batch.unwrap_or(Json::Null)),
            ("mtp", mtp.unwrap_or(Json::Null)),
        ])
    }
}

// An unopposed background packet can follow the first charged grant without
// changing background_quanta. Bind the snapshot to the submitted packet.
struct ChargedOutput {
    packet: u64,
    output_index: Option<usize>,
    saw_mtp: bool,
    timing: FirstOutput,
}

#[derive(Default)]
struct Stats {
    completed: bool,
    first_output: Option<FirstOutput>,
    first_charged: Option<ChargedOutput>,
    // A 16-token round can require three deliveries with an eight-token packet cap.
    first_frontiers: [Option<[u64; 3]>; 3],
    output_count: usize,
    packets: u64,
    prefill_plans: u64,
    answer_seals: u64,
    answer_seal_ns: u64,
    suffix_stages: u64,
    suffix_stages_ns: u64,
    fresh_turns: u32,
    charged_suffix_quanta: u64,
    prefill_packets: u64,
    background_quanta: u64,
    publication_packets: u64,
    output_command_ns: u64,
    timed_outputs: u64,
    native_output_ns: u64,
    round_wall_ns: u64,
    round_gpu_ns: u64,
    timed_mtp_rounds: u64,
    mtp_round_wall_ns: u64,
    mtp_draft_wall_ns: u64,
    mtp_draft_gpu_ns: u64,
    mtp_verification_wall_ns: u64,
    mtp_verification_gpu_ns: u64,
    mtp_recovery_wall_ns: u64,
    mtp_recovery_gpu_ns: u64,
    wait_ns: u64,
    peer_prefill_wait_ns: u64,
    select_ns: u64,
    drain_ns: u64,
    bind_ns: u64,
    copied_state_bytes: u64,
    command_ns: u64,
    solo_decode_commands: u64,
    solo_decode_command_ns: u64,
    group_leader_commands: u64,
    group_leader_command_ns: u64,
    group_follower_packets: u64,
    group_follower_wait_ns: u64,
    group_follower_wakeup_ns: u64,
    group_member_packets: u64,
    group_member_size_sum: u64,
    prefill_chunk_rows: std::collections::VecDeque<u64>,
    prefill_rows_left: u64,
}

fn planned_prefill_chunks(plan: &Json) -> Option<(std::collections::VecDeque<u64>, u64)> {
    let chunks = plan.find("chunks").ok()??.array().ok()?;
    let mut restored = plan
        .find("restored")
        .ok()?
        .map(Json::unsigned_integer)
        .transpose()
        .ok()?
        .unwrap_or(0);
    let mut per_packet = std::collections::VecDeque::with_capacity(chunks.len());
    let mut total_compute = 0u64;
    for item in chunks {
        let width = item.unsigned_integer().ok()?;
        let used_restore = restored.min(width);
        restored -= used_restore;
        let compute = width - used_restore;
        per_packet.push_back(compute);
        total_compute = total_compute.saturating_add(compute);
    }
    Some((per_packet, total_compute))
}

fn timing_ns(record: &Json, key: &str) -> Option<u64> {
    let ms = record
        .find(key)
        .ok()??
        .number_lexeme()
        .ok()?
        .parse::<f64>()
        .ok()?;
    let ns = (ms * 1e6).round();
    (ms >= 0.0 && ns < u64::MAX as f64).then_some(ns as u64)
}

impl Stats {
    fn record_selection(&mut self, selection: Duration, drain: u64, bind: u64) {
        // Native drain and bind both run inside the server's selection interval.
        self.select_ns += (selection.as_nanos() as u64)
            .saturating_sub(drain)
            .saturating_sub(bind);
        self.drain_ns += drain;
        self.bind_ns += bind;
    }

    fn record_group_outcome(
        &mut self,
        kind: Kind,
        outcome: GroupSlotOutcome,
        woke: Instant,
    ) -> WorkerResult<(Vec<Json>, Json)> {
        self.wait_ns += outcome.wait_ns;
        self.peer_prefill_wait_ns += outcome.peer_prefill_wait_ns;
        if let Some(command_end) = outcome.command_end {
            self.submitted(kind);
            if outcome.charged {
                self.charged_command(outcome.wait_ns, outcome.elapsed_ns);
            }
            self.command_ns += outcome.elapsed_ns;
            self.output_command_ns += outcome.elapsed_ns;
            self.group_member_packets += 1;
            self.group_member_size_sum += outcome.group_size;
            // Native credits the first wire member. Any member can execute the group.
            if outcome.first_wire_member {
                self.group_leader_commands += 1;
                self.group_leader_command_ns += outcome.elapsed_ns;
            }
            if !outcome.is_executor {
                self.group_follower_packets += 1;
                self.group_follower_wait_ns += outcome.wait_ns;
                self.group_follower_wakeup_ns +=
                    woke.saturating_duration_since(command_end).as_nanos() as u64;
            }
        }
        outcome.result.map(|reply| (reply.events, reply.done))
    }

    fn charged_command(&mut self, wait_ns: u64, command_ns: u64) {
        self.background_quanta += 1;
        if self.first_charged.is_none() {
            self.first_charged = Some(ChargedOutput {
                packet: self.packets,
                output_index: None,
                saw_mtp: false,
                timing: FirstOutput {
                    wait_ns,
                    command_ns,
                    batch: None,
                    mtp: None,
                },
            });
        }
    }

    fn charged_packet(&mut self) -> Option<&mut ChargedOutput> {
        self.first_charged
            .as_mut()
            .filter(|p| p.packet == self.packets)
    }

    fn finish_output(&mut self) {
        if self.first_output.is_none() {
            self.first_output = Some(FirstOutput {
                wait_ns: self.wait_ns,
                command_ns: self.output_command_ns,
                batch: (self.timed_outputs == 1).then_some([
                    self.native_output_ns,
                    self.round_wall_ns,
                    self.round_gpu_ns,
                ]),
                mtp: (self.timed_mtp_rounds == 1).then_some([
                    self.mtp_round_wall_ns,
                    self.mtp_draft_wall_ns,
                    self.mtp_draft_gpu_ns,
                    self.mtp_verification_wall_ns,
                    self.mtp_verification_gpu_ns,
                    self.mtp_recovery_wall_ns,
                    self.mtp_recovery_gpu_ns,
                ]),
            });
        }
    }

    // Packet timing is diagnostic only. Count complete triples so an
    // absent or invalid duration cannot masquerade as a faster round.
    fn observe_output(&mut self, reply: &Json) {
        let index = self.output_count;
        self.output_count += 1;
        if let Some(first) = self.charged_packet() {
            first.output_index = Some(index);
        }
        if let Some(slot) = self.first_frontiers.get_mut(index) {
            *slot = (|| {
                let generation = reply.find("native_mtp_generation").ok()??;
                let count = |key| generation.find(key).ok()??.unsigned_integer().ok();
                Some([count("committed")?, count("emitted")?, count("overflow")?])
            })();
        }
        if let (Some(native), Some(wall), Some(gpu)) = (
            timing_ns(reply, "request_wall_ms"),
            timing_ns(reply, "generation_batch_wall_ms"),
            timing_ns(reply, "generation_batch_gpu_ms"),
        ) {
            self.timed_outputs += 1;
            self.native_output_ns = self.native_output_ns.saturating_add(native);
            self.round_wall_ns = self.round_wall_ns.saturating_add(wall);
            self.round_gpu_ns = self.round_gpu_ns.saturating_add(gpu);
            if let Some(first) = self.charged_packet() {
                first.timing.batch = Some([native, wall, gpu]);
            }
        }
    }

    fn first_output_packets(&self) -> Json {
        Json::Array(
            self.first_frontiers
                .iter()
                .take(self.output_count)
                .map(|values| {
                    values.map_or(Json::Null, |[committed, emitted, overflow]| {
                        Json::new_object([
                            ("committed", Json::integer(committed)),
                            ("emitted", Json::integer(emitted)),
                            ("overflow", Json::integer(overflow)),
                        ])
                    })
                })
                .collect(),
        )
    }

    // Only complete mtp_round events contribute. Ordinary steps and bypass
    // events need not have a draft, verification or recovery measurement.
    fn observe_mtp_round(&mut self, event: &Json) {
        if !matches!(event.find("event"), Ok(Some(name)) if name.string().is_ok_and(|s| s == b"mtp_round"))
        {
            return;
        }
        // Require exactly one complete round in this packet. A second
        // event cannot supply a missing duration or stand in for the first.
        let first_round = self.charged_packet().and_then(|first| {
            if first.saw_mtp {
                first.timing.mtp = None;
                None
            } else {
                first.saw_mtp = true;
                Some(&mut first.timing)
            }
        });
        let [
            Some(round_wall),
            Some(draft_wall),
            Some(draft_gpu),
            Some(verification_wall),
            Some(verification_gpu),
            Some(recovery_wall),
            Some(recovery_gpu),
        ] = [
            "round_wall_ms",
            "draft_wall_ms",
            "draft_gpu_ms",
            "verification_wall_ms",
            "verification_gpu_ms",
            "recovery_wall_ms",
            "recovery_gpu_ms",
        ]
        .map(|key| timing_ns(event, key))
        else {
            return;
        };
        if let Some(first) = first_round {
            first.mtp = Some([
                round_wall,
                draft_wall,
                draft_gpu,
                verification_wall,
                verification_gpu,
                recovery_wall,
                recovery_gpu,
            ]);
        }
        self.timed_mtp_rounds += 1;
        self.mtp_round_wall_ns = self.mtp_round_wall_ns.saturating_add(round_wall);
        self.mtp_draft_wall_ns = self.mtp_draft_wall_ns.saturating_add(draft_wall);
        self.mtp_draft_gpu_ns = self.mtp_draft_gpu_ns.saturating_add(draft_gpu);
        self.mtp_verification_wall_ns = self
            .mtp_verification_wall_ns
            .saturating_add(verification_wall);
        self.mtp_verification_gpu_ns = self
            .mtp_verification_gpu_ns
            .saturating_add(verification_gpu);
        self.mtp_recovery_wall_ns = self.mtp_recovery_wall_ns.saturating_add(recovery_wall);
        self.mtp_recovery_gpu_ns = self.mtp_recovery_gpu_ns.saturating_add(recovery_gpu);
    }

    fn submitted(&mut self, kind: Kind) {
        if matches!(kind, Kind::Seal | Kind::TrySeal) {
            // Only an acknowledged capture counts as a seal.
            return;
        }
        if kind.fresh_stage() {
            return;
        }
        if matches!(kind, Kind::Plan | Kind::ChildPlan) {
            self.prefill_plans += 1;
        } else if matches!(kind, Kind::SuffixStage(_)) {
            self.suffix_stages += 1;
        } else {
            self.packets += 1;
            self.prefill_packets += u64::from(matches!(kind, Kind::Prefill | Kind::SuffixFinish));
            self.publication_packets += u64::from(kind.is_publication());
        }
    }

    fn may_have_generation(&self) -> bool {
        self.packets > self.prefill_packets
    }
}

// Only a retained parent's own thread may seal its lane. Never hold
// either admission lock while acquiring the GPU or waiting for a reply.
#[derive(Clone, Copy)]
struct Owner<'a> {
    root: forks::Root,
    registry: &'a Mutex<forks::Registry>,
    pending: &'a Mutex<AgentQueue<Job>>,
    condition: &'a Condvar,
}

impl Owner<'_> {
    fn current(self, ticket: forks::Ticket) -> bool {
        lock(self.registry).latest_needed(self.root) == Some(ticket)
    }

    fn notify(self, ticket: forks::Ticket, ids: Option<Arc<[u32]>>) {
        let _queue = lock(self.pending);
        lock(self.registry).sealed(ticket, ids);
        self.condition.notify_all();
    }
}

pub(super) struct Lane<'a, 'w> {
    pool: &'a Pool<'w>,
    slot: usize,
    priority: Priority,
    fork_bound: bool,
    stats: &'a mut Stats,
    owner: Option<Owner<'a>>,
}

struct GroupLeaderGuard<'a, 'g> {
    gate: &'a Gate<'a>,
    grant: &'g GroupGrant,
    completed: bool,
}

impl Drop for GroupLeaderGuard<'_, '_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut schedule = lock(&self.gate.schedule);
        schedule.busy = false;
        for m in &self.grant.members {
            if m.slot != self.grant.exec_slot {
                schedule.in_flight_group[m.slot] = None;
                schedule.completed_outcomes[m.slot] = Some(self.grant.outcome(
                    m,
                    m.since,
                    0,
                    None,
                    Err(WorkerError::Refused("live GPU slots are unavailable")),
                ));
            }
        }
        drop(schedule);
        self.gate.fail();
    }
}

impl Lane<'_, '_> {
    fn seal(
        &mut self,
        ids: Option<&[u32]>,
        kind: Kind,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<bool> {
        let owner = self
            .owner
            .ok_or(WorkerError::Refused("unbound latest point"))?;
        let root = owner.root;
        let Some(ticket) = lock(owner.registry).latest_needed(root) else {
            // The requesting client abandoned its reservation.
            return Ok(false);
        };
        // Never block a streaming parent behind an entire staged prefill.
        // The next complete publication can service the same reservation.
        if kind == Kind::TrySeal && lock(&self.pool.gate.schedule).suffix_owner.is_some() {
            return Ok(false);
        }
        let Some(ids) = ids.filter(|v| !v.is_empty() && v.len() < 32_766) else {
            owner.notify(ticket, None);
            return Ok(false);
        };
        let key = Json::new_object([
            ("slot", Json::integer(root.slot as u64)),
            ("epoch", Json::integer(root.epoch)),
            ("generation", Json::integer(root.generation)),
            ("cut", Json::integer(ids.len() as u64)),
        ]);
        let result = self.execute(
            kind,
            deadline,
            &|| cancelled() || !owner.current(ticket),
            |worker| {
                // A client may have withdrawn while we waited. Another
                // family may also have begun staging since the last check.
                if !owner.current(ticket) || worker.live_staging_slot().is_some() {
                    return Ok(false);
                }
                worker.seal_live_latest(&key, ids, deadline)?;
                Ok(true)
            },
        );
        match result {
            Ok(false) => Ok(false),
            Ok(true) => {
                self.stats.answer_seals += 1;
                owner.notify(ticket, Some(Arc::from(ids)));
                Ok(true)
            }
            Err(WorkerError::Cancelled(_))
                if !owner.current(ticket)
                    && !cancelled()
                    && self.pool.gate.available.load(Ordering::SeqCst)
                    && Instant::now() < deadline =>
            {
                Ok(false)
            }
            Err(error) => {
                owner.notify(ticket, None);
                Err(error)
            }
        }
    }

    fn plan(
        &mut self,
        request: &Json,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Json, ServeError> {
        let root = request
            .find("live_root")?
            .filter(|_| self.priority == Priority::Background);
        let child =
            root.is_some() && request.find("retain_live_prompt")? == Some(&Json::Bool(false));
        let kind = if child { Kind::ChildPlan } else { Kind::Plan };
        let priority = self.priority;
        let slot = self.slot;
        let (plan, can_stage) = self.execute_with(
            kind,
            deadline,
            cancelled,
            |worker| {
                let enabled =
                    worker.ready().find("live_suffix_stages_v1")? == Some(&Json::Bool(true));
                Ok((worker.plan_live_prefill(request, deadline)?, enabled))
            },
            |(plan, can_stage), stats, schedule| {
                let staged_child = child
                    && *can_stage
                    && plan
                        .find("chunks")
                        .ok()
                        .flatten()
                        .and_then(|c| c.array().ok())
                        .is_some_and(|arr| {
                            matches!(arr.as_slice(), [rows] if rows.unsigned_integer().is_ok_and(|r| (2..=32).contains(&r)))
                        });
                if staged_child {
                    stats.prefill_chunk_rows.clear();
                    stats.prefill_rows_left = 0;
                    schedule.clear_plan(slot);
                    schedule.suffix_handoff[slot] = Some(Instant::now() + HANDOFF);
                } else if let Some((per_packet, total_compute)) = planned_prefill_chunks(plan) {
                    if priority == Priority::Foreground {
                        schedule.set_plan(slot, per_packet.len(), total_compute);
                    }
                    stats.prefill_chunk_rows = per_packet;
                    stats.prefill_rows_left = total_compute;
                }
            },
        )?;
        if can_stage
            && self.pool.stream_prefill
            && !self.fork_bound
            && request.find("live_root")?.is_none()
            && request.find("retain_live_prompt")? == Some(&Json::Bool(false))
            && plan.find("restored")? == Some(&Json::integer(0))
            && let Some(chunks) = plan.find("chunks")?
            && let [rows] = chunks.array()?.as_slice()
            && rows.unsigned_integer()? == 2048
        {
            let mut group = 1;
            loop {
                let turn = self.execute(Kind::FreshStage, deadline, cancelled, |worker| {
                    if group == 1 && !worker.fresh_eligible() {
                        return Ok(None);
                    }
                    worker.stage_fresh_input(group, deadline)?;
                    Ok(Some(worker.fresh_turns()))
                })?;
                let Some(last) = turn else {
                    break;
                };
                self.stats.fresh_turns += 1;
                if group == last {
                    break;
                }
                group += 1;
            }
        }
        // The worker has validated the exact child IDs and the original
        // partition. Never combine chunks to make a short suffix eligible.
        if let Some(root) = root
            && child
            && can_stage
            && let Some(chunks) = plan.find("chunks")?
            && let [rows] = chunks.array()?.as_slice()
            && (2..=32).contains(&rows.unsigned_integer()?)
        {
            for group in 1..=5 {
                let stage = Json::new_object([
                    ("live_suffix_stage", Json::integer(group)),
                    ("slot", Json::integer(self.slot as u64)),
                    ("live_root", root.clone()),
                ]);
                self.execute(Kind::SuffixStage(group), deadline, cancelled, |worker| {
                    worker.stage_live_suffix(&stage, deadline)
                })?;
            }
        }
        Ok(plan)
    }

    fn execute<T>(
        &mut self,
        kind: Kind,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
        command: impl FnOnce(&mut OwnedWorker) -> WorkerResult<T>,
    ) -> WorkerResult<T> {
        self.execute_with(kind, deadline, cancelled, command, |_, _, _| {})
    }

    fn execute_with<T>(
        &mut self,
        kind: Kind,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
        command: impl FnOnce(&mut OwnedWorker) -> WorkerResult<T>,
        on_ok: impl FnOnce(&T, &mut Stats, &mut Schedule),
    ) -> WorkerResult<T> {
        let rows_left = if matches!(kind, Kind::Prefill) {
            self.stats.prefill_rows_left
        } else {
            0
        };
        let packet = Packet::with_rows(self.priority, kind, rows_left);
        let gate = &self.pool.gate;
        let queued = Instant::now();
        let grant = gate.acquire(self.slot, packet, deadline, cancelled)?;
        let mut worker = lock(&self.pool.worker);
        let started = Instant::now();
        let wait_ns = (started - queued).as_nanos() as u64;
        self.stats.wait_ns += wait_ns;
        self.stats.peer_prefill_wait_ns += grant.peer_prefill_wait_ns;
        let mut prefill = None;
        let mut selection = Duration::ZERO;
        // Always release the grant, including a failed selection. Only
        // cancellation before the first switch byte leaves the epoch usable.
        let result = if !gate.available.load(Ordering::SeqCst) {
            Err(WorkerError::Refused("live GPU slots are unavailable"))
        } else if started >= deadline || cancelled() {
            Err(WorkerError::Cancelled(
                "live worker request cancelled or expired",
            ))
        } else if let Err(error) = worker.select_live_lane(self.slot, deadline) {
            if !matches!(error, WorkerError::Cancelled(_)) || !worker.alive() {
                gate.fail();
            }
            Err(error)
        } else {
            let selected = Instant::now();
            let (drain, bind) = worker.live_switch_times();
            selection = selected - started;
            self.stats.record_selection(selection, drain, bind);
            self.stats.copied_state_bytes += worker.live_switch_copy_bytes();
            self.stats.submitted(kind);
            let command_start = Instant::now();
            let result = command(&mut worker);
            let command_end = Instant::now();
            let elapsed_ns = (command_end - command_start).as_nanos() as u64;
            if matches!(kind, Kind::SuffixStage(_)) {
                self.stats.suffix_stages_ns += elapsed_ns;
            }
            if matches!(kind, Kind::Seal | Kind::TrySeal) {
                self.stats.answer_seal_ns += elapsed_ns;
            }
            if grant.charged {
                if kind.output() {
                    self.stats.charged_command(wait_ns, elapsed_ns);
                } else if kind.starts_child() {
                    self.stats.charged_suffix_quanta += 1;
                }
            }
            self.stats.command_ns += elapsed_ns;
            if kind.output() {
                self.stats.output_command_ns += elapsed_ns;
            }
            if kind.fresh_stage()
                || matches!(
                    kind,
                    Kind::Prefill | Kind::SuffixStage(_) | Kind::SuffixFinish
                )
            {
                prefill = Some((command_start, command_end));
            }
            if matches!(result, Err(WorkerError::HostMemoryPressure)) || !worker.alive() {
                gate.fail();
            }
            result
        };
        let finished = Instant::now();
        let fresh_owner = worker.fresh_owner();
        let suffix_owner = worker.live_staging_slot();
        drop(worker);
        let mut schedule = lock(&gate.schedule);
        schedule.suffix_owner = suffix_owner;
        {
            schedule.fresh_owner = fresh_owner;
        }
        match &result {
            Ok(val) => {
                on_ok(val, self.stats, &mut schedule);
                if matches!(kind, Kind::Prefill) {
                    let done_rows = self.stats.prefill_chunk_rows.pop_front().unwrap_or(0);
                    self.stats.prefill_rows_left =
                        self.stats.prefill_rows_left.saturating_sub(done_rows);
                    if self.priority == Priority::Foreground {
                        schedule.advance_prefill(
                            self.slot,
                            self.stats.prefill_chunk_rows.len(),
                            self.stats.prefill_rows_left,
                        );
                    }
                    if self.stats.prefill_chunk_rows.is_empty() {
                        schedule.arm_decode_handoff(
                            self.slot,
                            self.priority,
                            self.fork_bound,
                            finished,
                        );
                    }
                } else if matches!(kind, Kind::SuffixFinish) {
                    schedule.arm_decode_handoff(
                        self.slot,
                        self.priority,
                        self.fork_bound,
                        finished,
                    );
                }
            }
            Err(_) => {
                self.stats.prefill_chunk_rows.clear();
                self.stats.prefill_rows_left = 0;
                schedule.clear_plan(self.slot);
            }
        }
        // A grant pays for both switches. Exclude the return switch from
        // any new foreground credit, including a second client's arrival.
        let mut elapsed = finished - started;
        if schedule.charge_return && packet.priority == Priority::Foreground {
            schedule.balance -= FG_PER_START * selection.as_nanos() as i128;
            elapsed -= selection;
        }
        if packet.priority != Priority::Background || packet.kind != Kind::Drain {
            schedule.charge_return =
                grant.charged && packet.kind.starts_child() && packet.kind != Kind::ChildPlan;
        }
        if let Some((start, end)) = prefill {
            schedule.account_prefill(start, end);
        }
        schedule.complete(self.slot, packet, grant.charged, elapsed, finished);
        drop(schedule);
        gate.changed.notify_all();
        result
    }

    fn execute_decode(
        &mut self,
        kind: Kind,
        request: &Json,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<(Vec<Json>, Json)> {
        let packet = Packet::with_decode(self.priority, kind, self.fork_bound);
        let gate = &self.pool.gate;
        let queued = Instant::now();
        let outcome = match gate
            .acquire_decode(self.slot, packet, request, queued, deadline, cancelled)?
        {
            DecodeTurn::Solo(grant) => {
                let mut worker = lock(&self.pool.worker);
                let started = Instant::now();
                let wait_ns = (started - queued).as_nanos() as u64;
                self.stats.wait_ns += wait_ns;
                self.stats.peer_prefill_wait_ns += grant.peer_prefill_wait_ns;
                let mut selection = Duration::ZERO;
                let mut events = Vec::new();
                let result = if !gate.available.load(Ordering::SeqCst) {
                    Err(WorkerError::Refused("live GPU slots are unavailable"))
                } else if started >= deadline || cancelled() {
                    Err(WorkerError::Cancelled(
                        "live worker request cancelled or expired",
                    ))
                } else if let Err(error) = worker.select_live_lane(self.slot, deadline) {
                    if !matches!(error, WorkerError::Cancelled(_)) || !worker.alive() {
                        gate.fail();
                    }
                    Err(error)
                } else {
                    let selected = Instant::now();
                    let (drain, bind) = worker.live_switch_times();
                    selection = selected - started;
                    self.stats.record_selection(selection, drain, bind);
                    self.stats.copied_state_bytes += worker.live_switch_copy_bytes();
                    self.stats.submitted(kind);
                    let mut probe = || Ok::<bool, CallbackFailed>(cancelled());
                    let mut buffer = |event: &Json| {
                        events.push(event.clone());
                        Ok(())
                    };
                    let command_start = Instant::now();
                    let res =
                        worker.request(request, deadline, Some(&mut probe), Some(&mut buffer));
                    let command_end = Instant::now();
                    let elapsed_ns = (command_end - command_start).as_nanos() as u64;
                    if grant.charged {
                        self.stats.charged_command(wait_ns, elapsed_ns);
                    }
                    self.stats.command_ns += elapsed_ns;
                    self.stats.output_command_ns += elapsed_ns;
                    self.stats.solo_decode_commands += 1;
                    self.stats.solo_decode_command_ns += elapsed_ns;
                    if matches!(res, Err(WorkerError::HostMemoryPressure)) || !worker.alive() {
                        gate.fail();
                    }
                    res
                };
                let is_auth_pkt0 = request_has_authoritative_anchor(request);
                let finished = Instant::now();
                let suffix_owner = worker.live_staging_slot();
                drop(worker);
                let mut schedule = lock(&gate.schedule);
                schedule.suffix_owner = suffix_owner;
                if self.priority == Priority::Background {
                    schedule.post_preview_catchup[self.slot] = false;
                }
                if let Ok(done) = &result
                    && reply_generation_active(done)
                {
                    if self.priority == Priority::Background
                        && !self.fork_bound
                        && is_auth_pkt0
                        && grant.charged
                        && reply_pending_overflow(done) == 0
                    {
                        schedule.post_preview_catchup[self.slot] = true;
                    }
                    schedule.arm_decode_handoff(
                        self.slot,
                        self.priority,
                        self.fork_bound,
                        finished,
                    );
                }
                let mut elapsed = finished - started;
                if schedule.charge_return && packet.priority == Priority::Foreground {
                    schedule.balance -= FG_PER_START * selection.as_nanos() as i128;
                    elapsed -= selection;
                }
                schedule.charge_return = false;
                schedule.complete(self.slot, packet, grant.charged, elapsed, finished);
                drop(schedule);
                gate.changed.notify_all();
                return result.map(|done| (events, done));
            }
            DecodeTurn::Leader(grant) => {
                let mut guard = GroupLeaderGuard {
                    gate,
                    grant: &grant,
                    completed: false,
                };
                let mut worker = lock(&self.pool.worker);
                let started = Instant::now();
                let group_deadline = grant
                    .members
                    .iter()
                    .map(|m| m.deadline)
                    .max()
                    .unwrap_or(deadline);
                let available = gate.available.load(Ordering::SeqCst);
                let mut elapsed_ns = 0u64;
                let mut group_command_end = None;
                let group_result = if !available {
                    Err(WorkerError::Refused("live GPU slots are unavailable"))
                } else if started >= group_deadline {
                    Err(WorkerError::Cancelled(
                        "live worker request cancelled or expired",
                    ))
                } else {
                    let wire_members: Vec<tokspur_wire::worker::LiveGroupMember<'_>> = grant
                        .members
                        .iter()
                        .map(|m| tokspur_wire::worker::LiveGroupMember {
                            slot: m.slot,
                            request: &m.request,
                            max_verify_rows: None,
                            preserve_solo_width: Some(true),
                        })
                        .collect();
                    let command_start = Instant::now();
                    let res = worker.request_live_group(&wire_members, group_deadline);
                    let command_end = Instant::now();
                    group_command_end = Some(command_end);
                    elapsed_ns = (command_end - command_start).as_nanos() as u64;
                    if let Err(err) = &res
                        && (!matches!(err, WorkerError::Cancelled(_)) || !worker.alive())
                    {
                        gate.fail();
                    }
                    res
                };
                let finished = Instant::now();
                let suffix_owner = worker.live_staging_slot();
                drop(worker);

                let mut schedule = lock(&gate.schedule);
                schedule.suffix_owner = suffix_owner;
                if schedule.charge_return && grant.priority == Priority::Foreground {
                    schedule.charge_return = false;
                }
                let mut leader_outcome: Option<GroupSlotOutcome> = None;
                match group_result {
                    Ok(replies) => {
                        let still_decoding: Vec<bool> = replies
                            .iter()
                            .map(|r| reply_generation_active(&r.done))
                            .collect();
                        if grant.priority == Priority::Background {
                            for (m, reply) in grant.members.iter().zip(&replies) {
                                schedule.post_preview_catchup[m.slot] = !m.packet.fork_bound
                                    && request_has_authoritative_anchor(&m.request)
                                    && m.charged
                                    && reply_generation_active(&reply.done)
                                    && reply_pending_overflow(&reply.done) == 0;
                            }
                        }
                        schedule.complete_group(
                            &grant,
                            &still_decoding,
                            finished - started,
                            finished,
                        );
                        for (m, reply) in grant.members.iter().zip(replies) {
                            let outcome =
                                grant.outcome(m, started, elapsed_ns, group_command_end, Ok(reply));
                            if outcome.is_executor {
                                leader_outcome = Some(outcome);
                            } else {
                                schedule.completed_outcomes[m.slot] = Some(outcome);
                            }
                        }
                    }
                    Err(err) => {
                        schedule.busy = false;
                        let is_pressure = matches!(err, WorkerError::HostMemoryPressure);
                        let cancel_reason = match &err {
                            WorkerError::Cancelled(reason) => Some(*reason),
                            _ => None,
                        };
                        let mut err_opt = Some(err);
                        for m in &grant.members {
                            if m.slot == grant.exec_slot {
                                let error = err_opt.take().unwrap_or(WorkerError::Refused(
                                    "live GPU slots are unavailable",
                                ));
                                leader_outcome = Some(grant.outcome(
                                    m,
                                    started,
                                    elapsed_ns,
                                    group_command_end,
                                    Err(error),
                                ));
                            } else {
                                debug_assert_eq!(
                                    schedule.in_flight_group[m.slot],
                                    Some(grant.epoch)
                                );
                                schedule.in_flight_group[m.slot] = None;
                                let follower_err = if is_pressure {
                                    WorkerError::HostMemoryPressure
                                } else if let Some(reason) = cancel_reason {
                                    WorkerError::Cancelled(reason)
                                } else {
                                    WorkerError::Refused("live GPU slots are unavailable")
                                };
                                schedule.completed_outcomes[m.slot] = Some(grant.outcome(
                                    m,
                                    started,
                                    elapsed_ns,
                                    group_command_end,
                                    Err(follower_err),
                                ));
                            }
                        }
                    }
                }
                guard.completed = true;
                drop(schedule);
                gate.changed.notify_all();
                let Some(outcome) = leader_outcome else {
                    std::process::abort()
                };
                outcome
            }
            DecodeTurn::Follower(outcome) => outcome,
        };
        self.stats
            .record_group_outcome(kind, outcome, Instant::now())
    }
}

// A cancellation can land before the plan, between plan and reset or
// after the first packet. Only the worker knows which binding exists.
// Use a cleanup grant even if the original client deadline has elapsed.
fn release_slot(pool: &Pool<'_>, session: &mut ServeSession, slot: usize, root: forks::Root) {
    // A cancellation before the plan never reserved a native root.
    // It needs no switch, even when another slot is generating.
    {
        let worker = lock(&pool.worker);
        if worker.live_slot_root(slot).is_none() {
            if session
                .reconcile_live_lane(worker.live_lane_response(slot))
                .is_err()
            {
                pool.gate.fail();
            }
            return;
        }
    }
    let mut stats = Stats::default();
    let mut lane = Lane {
        pool,
        slot,
        priority: Priority::Background,
        fork_bound: true,
        stats: &mut stats,
        owner: None,
    };
    let deadline = Instant::now() + pool.drain_timeout;
    let result = lane.execute(Kind::Abort, deadline, &|| false, |worker| {
        let key = worker
            .live_slot_root(slot)
            .ok_or(WorkerError::Refused("live release lost its binding"))?;
        for (name, expected) in [
            ("slot", root.slot as u64),
            ("epoch", root.epoch),
            ("generation", root.generation),
        ] {
            if key.find(name)?.map(Json::unsigned_integer).transpose()? != Some(expected) {
                return Err(WorkerError::Refused("live release identity changed"));
            }
        }
        worker.release_live_root(&key, deadline)?;
        Ok(())
    });
    match result {
        Ok(()) => session.reset_released_live_slot(),
        Err(_) => {
            // Losing the release acknowledgement invalidates every handle.
            // Never let another job inherit uncertain GPU state.
            session.invalidate();
            pool.gate.fail();
        }
    }
}

pub(super) enum Dispatch<'a, 'w> {
    Direct(&'a mut OwnedWorker),
    Live(Lane<'a, 'w>),
}

// The serial grant orders page changes. Release the queue before sending the packet to the worker.
fn ordinary_prefill<T>(
    pending: &Mutex<AgentQueue<T>>,
    condition: &Condvar,
    slot: usize,
    request: &Json,
    send: impl FnOnce() -> WorkerResult<Json>,
) -> WorkerResult<Json> {
    let update_page = |cut| {
        let mut queue = lock(pending);
        // A different slot can win the waiting request when the worker clears or confirms the shared page.
        if queue.record_live_page(slot, cut) && !queue.is_empty() {
            condition.notify_all();
        }
    };
    update_page(None);
    let done = send()?;
    if matches!(request.find("prefill_final"), Ok(Some(Json::Bool(true))))
        && let Ok(Some(page)) = done.find("live_page_tokens")
        && let Ok(cut) = page.unsigned_integer()
    {
        update_page(Some(cut));
    }
    Ok(done)
}

fn publication_probe(request: &Json) -> Result<Option<Kind>, ServeError> {
    let Some(remaining) = request.find("live_publication_probe")? else {
        return Ok(None);
    };
    let kind = Kind::publication(remaining.unsigned_integer()?);
    if request.object()?.len() != 1 || !kind.is_publication() {
        return Err(WorkerError::Refused("invalid live publication probe").into());
    }
    Ok(Some(kind))
}

impl<'a, 'w> Dispatch<'a, 'w> {
    pub(super) fn reconcile_cancelled(&self, session: &mut ServeSession) {
        if let Self::Live(lane) = self {
            let mut worker = lock(&lane.pool.worker);
            // The slot is still ours, but a peer may now be selected. Only
            // the worker knows if a drained reset consumed the reservation.
            let deadline = Instant::now() + lane.pool.drain_timeout;
            if worker.live_slot_root(lane.slot).is_none()
                && (worker.cancel_live_page(lane.slot, deadline).is_err()
                    || session
                        .reconcile_live_lane(worker.live_lane_response(lane.slot))
                        .is_err())
            {
                lane.pool.gate.fail();
            }
        }
    }

    pub(super) fn mark_completed(&mut self) {
        if let Self::Live(lane) = self {
            lane.stats.completed = true;
        }
    }

    // Called once after the first successful content write, outside the
    // worker permit. The gate can be interrupted immediately by a new
    // request. Never wait on a socket or sleep with the GPU reserved.
    pub(super) fn background_stream_open(&self) -> Option<impl FnOnce(Instant) + use<'a, 'w>> {
        let Self::Live(lane) = self else {
            return None;
        };
        let gate = &lane.pool.gate;
        let slot = lane.slot;
        (lane.priority == Priority::Background).then_some(move |now| {
            lock(&gate.schedule).published_first_content(slot, now);
        })
    }

    pub(super) fn request(
        &mut self,
        request: &Json,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
        on_token: &mut dyn FnMut(&Json) -> Result<(), ServeError>,
    ) -> Result<Json, ServeError> {
        if let Some(published) = request.find("live_publish_latest")? {
            // Local session notification after a successful text flush.
            // The native control message carries only the identity and cut.
            let Self::Live(lane) = self else {
                return Err(WorkerError::Refused("latest requires live lanes").into());
            };
            if request.object()?.len() != 1 {
                return Err(WorkerError::Refused("invalid latest publication").into());
            }
            let mut ids = Vec::with_capacity(published.array()?.len());
            for token in published.array()? {
                ids.push(
                    u32::try_from(token.unsigned_integer()?)
                        .map_err(|_| WorkerError::Refused("invalid published token"))?,
                );
            }
            let sealed = lane.seal(Some(&ids), Kind::TrySeal, deadline, cancelled)?;
            return Ok(Json::new_object([("sealed", Json::Bool(sealed))]));
        }
        if let Some(publication) = publication_probe(request)? {
            // Local scheduling query only. No selection, wire command,
            // response accounting, callback or GPU permit.
            let Self::Live(lane) = self else {
                return Err(WorkerError::Refused("publication probe requires live lanes").into());
            };
            return Ok(lane
                .pool
                .gate
                .publication_reply(lane.slot, lane.priority, publication));
        }
        let mut probe = || Ok::<bool, CallbackFailed>(cancelled());
        match self {
            Self::Direct(worker) => {
                let mut sink = |event: &Json| on_token(event).map_err(|_| CallbackFailed);
                worker
                    .request(request, deadline, Some(&mut probe), Some(&mut sink))
                    .map_err(ServeError::from)
            }
            Self::Live(lane) => {
                // Only one bounded output packet can wait on the HTTP peer.
                // No parser callbacks or socket writes under the GPU permit.
                let kind = Kind::from_request(request)?;
                if kind == Kind::Plan {
                    return lane.plan(request, deadline, cancelled);
                }
                let has_authoritative_first = request
                    .find("mtp_generation")?
                    .map(|g| g.find("authoritative_anchor"))
                    .transpose()?
                    .flatten()
                    .is_some();
                let already_published_first = has_authoritative_first
                    && lock(&lane.pool.gate.schedule).first_content_published[lane.slot];
                let kind = match kind {
                    Kind::Prefill if lane.stats.suffix_stages == 5 => Kind::SuffixFinish,
                    Kind::Decode | Kind::UnbufferedDecode | Kind::Tail | Kind::LateDecode
                        if lane.stats.suffix_stages == 5 =>
                    {
                        if lane.stats.first_output.is_none() && !already_published_first {
                            Kind::ChildStart
                        } else {
                            Kind::ChildDecode
                        }
                    }
                    other => other,
                };
                let slot = lane.slot;
                let (events, done) = if kind.can_group_decode() {
                    lane.execute_decode(kind, request, deadline, cancelled)?
                } else {
                    let priority = lane.priority;
                    let fork_bound = lane.fork_bound;
                    let pending = lane.pool.pending;
                    let condition = lane.pool.condition;
                    let mut events = Vec::new();
                    let done = lane.execute_with(
                        kind,
                        deadline,
                        cancelled,
                        |worker| {
                            let mut buffer = |event: &Json| {
                                events.push(event.clone());
                                Ok(())
                            };
                            let mut send = || {
                                worker.request(
                                    request,
                                    deadline,
                                    Some(&mut probe),
                                    Some(&mut buffer),
                                )
                            };
                            let done = if !fork_bound && kind == Kind::Prefill {
                                ordinary_prefill(pending, condition, slot, request, send)?
                            } else {
                                send()?
                            };
                            debug_assert_eq!(worker.live_lane_response(slot), &done);
                            Ok(done)
                        },
                        |done: &Json, _, schedule| {
                            if kind.output() && reply_generation_active(done) {
                                schedule.arm_decode_handoff(
                                    slot,
                                    priority,
                                    fork_bound,
                                    Instant::now(),
                                );
                            }
                        },
                    )?;
                    (events, done)
                };
                if kind.output() {
                    lane.stats.observe_output(&done);
                }
                for event in &events {
                    if cancelled() {
                        return Err(WorkerError::Cancelled("live packet delivery cancelled").into());
                    }
                    on_token(event)?;
                    lane.stats.observe_mtp_round(event);
                }
                if kind.output() {
                    lane.stats.finish_output();
                }
                Ok(done)
            }
        }
    }

    pub(super) fn abort(&mut self, started: Instant) {
        match self {
            Self::Direct(worker) => {
                drop(worker.abort_mtp_generation(started + worker.options().drain_timeout));
            }
            Self::Live(lane) => {
                {
                    let active = lock(&lane.pool.gate.schedule).fresh_owner == Some(lane.slot);
                    if active {
                        let deadline = started + lane.pool.drain_timeout;
                        if lane
                            .execute(Kind::Abort, deadline, &|| false, |worker| {
                                worker.stage_fresh_input(0, deadline)
                            })
                            .is_err()
                        {
                            lane.pool.gate.fail();
                        }
                        return;
                    }
                }
                // Planning and input-only packets cannot start generation.
                // This includes an attempted reset cancelled before its first
                // byte. Reconcile the host reservation without a GPU switch.
                if !lane.stats.may_have_generation() {
                    return;
                }
                let deadline = started + lane.pool.drain_timeout;
                if lane
                    .execute(Kind::Abort, deadline, &|| false, |worker| {
                        worker.abort_mtp_generation(deadline)
                    })
                    .is_err()
                {
                    lane.pool.gate.fail();
                }
            }
        }
    }

    pub(super) fn last_response<'s>(&'s self, session: &'s ServeSession) -> &'s Json {
        match self {
            Self::Direct(worker) => worker.last_response(),
            // Every successful V2 packet, including cleanup, is already
            // retained by this slot's session. A peer may now own the worker.
            Self::Live(lane) if lane.stats.packets != 0 => &session.mtp_previous,
            Self::Live(_) => &Json::Null,
        }
    }

    pub(super) fn refresh(&self, available: &AtomicBool) {
        match self {
            Self::Direct(worker) => available.store(worker.alive(), Ordering::SeqCst),
            Self::Live(lane) => {
                // A busy peer checks liveness when its command drains.
                if let Ok(worker) = lane.pool.worker.try_lock()
                    && !worker.alive()
                {
                    lane.pool.gate.fail();
                }
            }
        }
    }

    pub(super) fn annotate(
        &self,
        record: &mut Json,
        id: Option<&str>,
        publication_delay: Duration,
    ) {
        if let Self::Live(lane) = self
            && let Json::Object(fields) = record
        {
            let stats = &lane.stats;
            let priority = match lane.priority {
                Priority::Foreground => "foreground",
                Priority::Background => "background",
            };
            if stats.fresh_turns != 0 {
                fields.push((
                    b"fresh_turns".to_vec(),
                    Json::integer(u64::from(stats.fresh_turns)),
                ));
            }
            fields.push((
                b"live_dispatch".to_vec(),
                Json::new_object([
                    ("id", id.map(Json::from).unwrap_or(Json::Null)),
                    ("slot", Json::integer(lane.slot as u64)),
                    ("priority", Json::from(priority)),
                    ("packets", Json::integer(stats.packets)),
                    ("prefill_plans", Json::integer(stats.prefill_plans)),
                    ("answer_seals", Json::integer(stats.answer_seals)),
                    ("answer_seal_ns", Json::integer(stats.answer_seal_ns)),
                    ("suffix_stages", Json::integer(stats.suffix_stages)),
                    ("suffix_stages_ns", Json::integer(stats.suffix_stages_ns)),
                    (
                        "charged_suffix_quanta",
                        Json::integer(stats.charged_suffix_quanta),
                    ),
                    ("prefill_packets", Json::integer(stats.prefill_packets)),
                    ("background_quanta", Json::integer(stats.background_quanta)),
                    ("first_output_packets", stats.first_output_packets()),
                    (
                        "publication_packets",
                        Json::integer(stats.publication_packets),
                    ),
                    ("output_command_ns", Json::integer(stats.output_command_ns)),
                    (
                        "first_output",
                        stats
                            .first_output
                            .as_ref()
                            .map_or(Json::Null, FirstOutput::json),
                    ),
                    (
                        "first_charged_packet",
                        stats
                            .first_charged
                            .as_ref()
                            .map_or(Json::Null, |p| Json::integer(p.packet)),
                    ),
                    (
                        "first_charged_output_index",
                        stats
                            .first_charged
                            .as_ref()
                            .and_then(|p| p.output_index)
                            .map_or(Json::Null, |i| Json::integer(i as u64)),
                    ),
                    (
                        "first_charged",
                        stats
                            .first_charged
                            .as_ref()
                            .map_or(Json::Null, |p| p.timing.json()),
                    ),
                    ("timed_outputs", Json::integer(stats.timed_outputs)),
                    ("native_output_ns", Json::integer(stats.native_output_ns)),
                    ("round_wall_ns", Json::integer(stats.round_wall_ns)),
                    ("round_gpu_ns", Json::integer(stats.round_gpu_ns)),
                    ("timed_mtp_rounds", Json::integer(stats.timed_mtp_rounds)),
                    ("mtp_round_wall_ns", Json::integer(stats.mtp_round_wall_ns)),
                    ("mtp_draft_wall_ns", Json::integer(stats.mtp_draft_wall_ns)),
                    ("mtp_draft_gpu_ns", Json::integer(stats.mtp_draft_gpu_ns)),
                    (
                        "mtp_verification_wall_ns",
                        Json::integer(stats.mtp_verification_wall_ns),
                    ),
                    (
                        "mtp_verification_gpu_ns",
                        Json::integer(stats.mtp_verification_gpu_ns),
                    ),
                    (
                        "mtp_recovery_wall_ns",
                        Json::integer(stats.mtp_recovery_wall_ns),
                    ),
                    (
                        "mtp_recovery_gpu_ns",
                        Json::integer(stats.mtp_recovery_gpu_ns),
                    ),
                    ("wait_ns", Json::integer(stats.wait_ns)),
                    (
                        "peer_prefill_wait_ns",
                        Json::integer(stats.peer_prefill_wait_ns),
                    ),
                    ("select_ns", Json::integer(stats.select_ns)),
                    ("drain_ns", Json::integer(stats.drain_ns)),
                    ("bind_ns", Json::integer(stats.bind_ns)),
                    ("command_ns", Json::integer(stats.command_ns)),
                    (
                        "solo_decode_commands",
                        Json::integer(stats.solo_decode_commands),
                    ),
                    (
                        "solo_decode_command_ns",
                        Json::integer(stats.solo_decode_command_ns),
                    ),
                    ("group_leader_scope", Json::from("first_wire_member")),
                    (
                        "group_leader_commands",
                        Json::integer(stats.group_leader_commands),
                    ),
                    (
                        "group_leader_command_ns",
                        Json::integer(stats.group_leader_command_ns),
                    ),
                    (
                        "group_follower_packets",
                        Json::integer(stats.group_follower_packets),
                    ),
                    (
                        "group_follower_wait_ns",
                        Json::integer(stats.group_follower_wait_ns),
                    ),
                    (
                        "group_follower_wakeup_ns",
                        Json::integer(stats.group_follower_wakeup_ns),
                    ),
                    (
                        "group_member_packets",
                        Json::integer(stats.group_member_packets),
                    ),
                    (
                        "group_member_size_sum",
                        Json::integer(stats.group_member_size_sum),
                    ),
                    (
                        "publication_delay_ns",
                        Json::integer(publication_delay.as_nanos() as u64),
                    ),
                    ("target_bytes", Json::integer(lane.pool.bank_bytes.0)),
                    ("draft_bytes", Json::integer(lane.pool.bank_bytes.1)),
                    (
                        "copied_state_bytes",
                        Json::integer(stats.copied_state_bytes),
                    ),
                ]),
            ));
        }
    }
}

// Hold both the queue and registry locks. A lane may observe failure
// while completing its own job or before dispatching the next one.
fn retire_worker<T>(queue: &mut AgentQueue<T>, roots: &mut forks::Registry) {
    roots.reset();
    queue.clear_live_pins();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generation_loop(
    worker: &mut OwnedWorker,
    sessions: &mut [ServeSession],
    registry: &Arc<Mutex<forks::Registry>>,
    shutdown: &AtomicBool,
    available: &AtomicBool,
    pending: &Mutex<AgentQueue<Job>>,
    condition: &Condvar,
    state: &Mutex<PrivateState>,
    prefix_trace: bool,
    telemetry: Option<&super::Telemetry>,
    diagnostic_errors: bool,
) {
    let arrivals = sessions.len() == super::STREAM_LANES;
    debug_assert!(arrivals || sessions.len() == LIVE_SLOTS);
    lock(pending).set_earlier_slots(worker.live_earlier_slots());
    let group_policy = GroupPolicy::from_ready(worker.ready(), worker.options().qwen4);
    let pool = Pool {
        pending,
        condition,
        drain_timeout: worker.options().drain_timeout,
        stream_prefill: worker.options().qwen4
            && worker.ready().find("live_fresh_turns_v1").ok().flatten() == Some(&Json::Bool(true))
            && std::env::var_os("TOKSPUR_STREAMING_PREFILL").as_deref()
                == Some(std::ffi::OsStr::new("1")),
        bank_bytes: worker.live_bank_bytes(),
        worker: Mutex::new(worker),
        gate: Gate {
            schedule: Mutex::new(Schedule {
                policy: group_policy,
                decode_until: arrivals.then(Instant::now),
                ..Schedule::default()
            }),
            changed: Condvar::new(),
            available,
        },
    };
    std::thread::scope(|scope| {
        for (slot, session) in sessions.iter_mut().enumerate() {
            let pool = &pool;
            scope.spawn(move || {
                loop {
                    let mut queue = lock(pending);
                    let poll = Instant::now() + Duration::from_millis(100);
                    loop {
                        let now = Instant::now();
                        let (winner, wait) = queue.live_choice(now);
                        let roots = lock(registry);
                        if shutdown.load(Ordering::SeqCst)
                            || winner == Some(slot)
                            || roots.completed_request(slot).is_some()
                            || roots.next_retired().is_some_and(|root| root.slot == slot)
                            || now >= poll
                        {
                            break;
                        }
                        drop(roots);
                        // Re-evaluate on every enqueue. A short handoff must
                        // never inherit the worker-health poll's 100 ms wait.
                        let until = wait.map_or(poll, |remaining| (now + remaining).min(poll));
                        let Ok((next, _)) = condition
                            .wait_timeout(queue, until.saturating_duration_since(Instant::now()))
                        else {
                            std::process::abort()
                        };
                        queue = next;
                    }
                    if shutdown.load(Ordering::SeqCst) {
                        queue.drain();
                        return;
                    }
                    let mut roots = lock(registry);
                    roots.expire(Instant::now());
                    if !available.load(Ordering::SeqCst) {
                        retire_worker(&mut queue, &mut roots);
                        let jobs = queue.failed_live_jobs();
                        drop(roots);
                        drop(queue);
                        condition.notify_all();
                        for mut job in jobs {
                            let (kind, message) =
                                ("worker_unavailable", b"owned worker is unavailable");
                            super::record_unstarted(
                                telemetry,
                                job.arrival,
                                job.admitted.stream,
                                super::Outcome::Refused,
                                kind,
                                message,
                            );
                            drop(super::answer(
                                &mut job.connection,
                                503,
                                &super::error_json(message, kind),
                                false,
                            ));
                        }
                        return;
                    }
                    // The pinned slot is absent from next_live_slot until the
                    // native release is acknowledged. No I/O under either lock.
                    if let Some(root) = roots.next_retired().filter(|root| root.slot == slot) {
                        drop(roots);
                        drop(queue);
                        release_slot(pool, session, slot, root);
                        let mut queue = lock(pending);
                        if available.load(Ordering::SeqCst) {
                            if !lock(registry).released(root) {
                                pool.gate.fail();
                            } else {
                                queue.unpin_completed(slot);
                            }
                        }
                        drop(queue);
                        condition.notify_all();
                        continue;
                    }
                    // A completed answer stays on its pinned lane. Seal it
                    // on demand using the same grant as an active snapshot.
                    if let Some(ticket) = roots.completed_request(slot) {
                        drop(roots);
                        drop(queue);
                        let mut stats = Stats::default();
                        let mut lane = Lane {
                            pool,
                            slot,
                            priority: Priority::Background,
                            fork_bound: true,
                            stats: &mut stats,
                            owner: Some(Owner {
                                root: ticket.root,
                                registry,
                                pending,
                                condition,
                            }),
                        };
                        // A refused or expired seal returns a failed ticket.
                        // Lost worker state is retired by the gate.
                        drop(lane.seal(
                            session.live_completed_ids(),
                            Kind::Seal,
                            Instant::now() + pool.drain_timeout,
                            &|| shutdown.load(Ordering::SeqCst),
                        ));
                        continue;
                    }
                    let Some(mut job) = queue.take_live(slot) else {
                        drop(roots);
                        drop(queue);
                        if let Ok(worker) = pool.worker.try_lock()
                            && !worker.alive()
                        {
                            pool.gate.fail();
                        }
                        continue;
                    };
                    let priority = job.priority;
                    let parent = if job.retain_live_prompt {
                        match roots.reserve(slot, Instant::now()) {
                            Ok(parent) => {
                                job.fork_capability = Some(parent.handle);
                                Some(parent.root)
                            }
                            Err(_) => {
                                // A pinned slot must never be dispatched.
                                pool.gate.fail();
                                return;
                            }
                        }
                    } else {
                        None
                    };
                    let child = job.child.take();
                    if let Some((user, _)) = &child {
                        if !roots.admitted(user)
                            || priority != Priority::Background
                            || parent.is_some()
                        {
                            pool.gate.fail();
                            return;
                        }
                        job.fork_capability = Some(user.capability());
                    }
                    drop(roots);
                    if priority == Priority::Foreground {
                        let mut schedule = lock(&pool.gate.schedule);
                        schedule.claiming_foreground[slot] = true;
                        schedule.handoff[slot] = Some(Instant::now() + HANDOFF);
                        drop(schedule);
                        pool.gate.changed.notify_all();
                    } else if child.is_some() {
                        let mut schedule = lock(&pool.gate.schedule);
                        schedule.claiming_child_startup[slot] = true;
                        schedule.child_active[slot] = true;
                        drop(schedule);
                        pool.gate.changed.notify_all();
                    }
                    drop(queue);
                    condition.notify_all();

                    session.set_live_prompt_retention(job.retain_live_prompt);
                    if let Some(root) = parent {
                        let interest = Arc::clone(registry);
                        let registry = Arc::clone(registry);
                        session.set_live_parent(slot, root.epoch, root.generation, move |ids| {
                            lock(&registry).ready(root, ids).map_err(|_| {
                                WorkerError::Refused("live parent expired before capture").into()
                            })
                        });
                        if matches!(
                            session.mtp_ready.find("live_latest_forks_v1"),
                            Ok(Some(Json::Bool(true)))
                        ) {
                            session.set_live_latest_interest(move || {
                                lock(&interest).latest_needed(root).is_some()
                            });
                        }
                    }
                    let child = child.map(|(user, suffix)| {
                        let root = user.root();
                        let cut = user.prompt().len();
                        let mut prompt = Vec::with_capacity(cut + suffix.len());
                        prompt.extend_from_slice(user.prompt());
                        prompt.extend(suffix);
                        session.set_live_child(root.slot, root.epoch, root.generation, cut, prompt);
                        user
                    });
                    let mut stats = Stats::default();
                    let lane = Lane {
                        pool,
                        slot,
                        priority,
                        fork_bound: parent.is_some() || child.is_some(),
                        stats: &mut stats,
                        owner: parent.map(|root| Owner {
                            root,
                            registry,
                            pending,
                            condition,
                        }),
                    };
                    let continuation = run_job(
                        Dispatch::Live(lane),
                        session,
                        job,
                        shutdown,
                        available,
                        state,
                        prefix_trace,
                        telemetry,
                        diagnostic_errors,
                    );
                    if continuation.is_some() {
                        // Live sessions can never produce a RAM-parked turn.
                        std::process::abort()
                    }
                    lock(&pool.gate.schedule).end(slot, priority, Instant::now());
                    pool.gate.changed.notify_all();
                    if let Some(user) = child.as_ref() {
                        release_slot(pool, session, slot, user.root());
                    }
                    let mut queue = lock(pending);
                    queue.finish_live(slot);
                    let mut roots = lock(registry);
                    let now = Instant::now();
                    if !available.load(Ordering::SeqCst) {
                        retire_worker(&mut queue, &mut roots);
                    } else if let Some(root) = parent {
                        roots.finish_parent(root, stats.completed, now);
                        if roots.pinned(slot) {
                            queue.pin_completed(slot);
                        }
                    } else if let Some(user) = child {
                        roots.finish_child(user, now);
                    }
                    drop(roots);
                    drop(queue);
                    condition.notify_all();
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const FG: Packet = Packet::new(Priority::Foreground, Kind::Decode);
    const BG: Packet = Packet::new(Priority::Background, Kind::Decode);
    const UNBUFFERED: Packet = Packet::new(Priority::Foreground, Kind::UnbufferedDecode);
    const PUBLISH: Packet = Packet::new(Priority::Foreground, Kind::Publish);

    #[test]
    fn grouped_rows_and_unrelated_lanes_are_independent() {
        let ready = |prepared, allowed, lanes| {
            Json::new_object([
                ("live_grouped_decode_v1", Json::Bool(true)),
                ("live_group_prepared_rows", Json::integer(prepared)),
                ("live_group_allowed_rows", Json::integer(allowed)),
                ("live_group_max_unrelated_lanes", Json::integer(lanes)),
            ])
        };
        for allowed in [8, 12, 16] {
            for lanes in 2..=4 {
                let value = ready(16, allowed, lanes);
                let qwen = GroupPolicy::from_ready(&value, true);
                let flash = GroupPolicy::from_ready(&value, false);
                assert_eq!(qwen.limit_for(false), lanes as usize);
                assert_eq!(flash.limit_for(false), 4);
                assert_eq!(qwen.limit_for(true), 2);
                assert_eq!(flash.limit_for(true), 2);
            }
        }
        let old = Json::new_object([("live_grouped_decode_v1", Json::Bool(true))]);
        assert_eq!(GroupPolicy::from_ready(&old, false).limit_for(false), 4);
        for value in [
            old,
            ready(8, 8, 4),
            ready(8, 16, 4),
            ready(16, 10, 4),
            ready(16, 16, 5),
            ready(12, 12, 4),
        ] {
            assert_eq!(GroupPolicy::from_ready(&value, true).limit_for(false), 2);
        }
        let off = Json::new_object([("live_grouped_decode_v1", Json::Bool(false))]);
        assert_eq!(GroupPolicy::from_ready(&off, true), GroupPolicy::default());
    }

    #[test]
    fn changing_the_shared_page_wakes_the_new_slot_owner() {
        use crate::agent_queue::LiveRoute;

        for confirm in [false, true] {
            let now = Instant::now();
            let question = |id| {
                let mut ids = vec![0; 4224];
                ids[4096] = id;
                Arc::new(LiveRoute::new(ids, None, now, now + Duration::from_secs(1)))
            };
            let mut queue = AgentQueue::with_routes(4, Option::as_ref);
            queue.admit(Some(question(1)));
            let a = queue.take_live(0).unwrap().unwrap();
            queue.record_live_page(0, Some(4096));
            a.delivered();
            queue.finish_live(0);
            queue.admit(Some(question(2)));
            queue.take_live(1).unwrap();
            if confirm {
                queue.record_live_page(1, None);
            }
            queue.admit(Some(question(3)));
            let (before, after) = if confirm { (0, 2) } else { (2, 0) };
            assert_eq!(queue.next_live_slot(), Some(before));

            let pending = Mutex::new(queue);
            let condition = Condvar::new();
            std::thread::scope(|scope| {
                // Hold the queue until wait_timeout registers the waiter so the grant cannot race ahead of it.
                let mut queue = lock(&pending);
                scope.spawn(|| {
                    let request = Json::new_object([("prefill_final", Json::Bool(confirm))]);
                    ordinary_prefill(&pending, &condition, 1, &request, || {
                        Ok(Json::new_object([(
                            "live_page_tokens",
                            Json::integer(4096),
                        )]))
                    })
                    .unwrap();
                });
                while queue.next_live_slot() == Some(before) {
                    let (next, wait) = condition
                        .wait_timeout(queue, Duration::from_secs(3))
                        .unwrap();
                    assert!(
                        !wait.timed_out(),
                        "lost queue notification, confirm={confirm}"
                    );
                    queue = next;
                }
                assert_eq!(queue.next_live_slot(), Some(after));
            });
        }
    }

    #[test]
    fn only_confirmed_final_prefill_can_route_siblings_to_an_empty_slot() {
        use crate::agent_queue::LiveRoute;

        for (cut, final_packet, reply, expected) in [
            (4096, true, Json::integer(4096), 1),
            (4096, false, Json::integer(4096), 0),
            (4096, true, Json::Null, 0),
            (8704, true, Json::integer(8704), 0),
        ] {
            let now = Instant::now();
            let pending = Mutex::new(AgentQueue::with_routes(4, Option::as_ref));
            let question = |id| {
                let mut ids = vec![0; cut + 128];
                ids[cut] = id;
                Arc::new(LiveRoute::new(ids, None, now, now + Duration::from_secs(1)))
            };
            lock(&pending).admit(Some(question(1)));
            let a = lock(&pending).take_live(0).unwrap().unwrap();
            let request = Json::new_object([("prefill_final", Json::Bool(final_packet))]);
            ordinary_prefill(&pending, &Condvar::new(), 0, &request, || {
                assert!(pending.try_lock().is_ok());
                Ok(Json::new_object([("live_page_tokens", reply)]))
            })
            .unwrap();
            a.delivered();
            let mut queue = lock(&pending);
            queue.finish_live(0);
            queue.admit(Some(question(2)));
            assert_eq!(queue.next_live_slot(), Some(expected));
        }
    }

    #[test]
    fn an_unrelated_suffix_cannot_force_a_streaming_seal_to_wait_for_every_layer() {
        let now = Instant::now();
        let mut schedule = Schedule {
            suffix_owner: Some(3),
            ..Schedule::default()
        };
        schedule.register(
            3,
            Packet::new(Priority::Background, Kind::SuffixStage(3)),
            now,
        );
        schedule.register(0, Packet::new(Priority::Foreground, Kind::TrySeal), now);
        assert!(!schedule.blocked_input());
        assert_eq!(schedule.pick(now), Some(0));
        assert!(!Kind::TrySeal.output());
        assert!(!schedule.runnable(1, Kind::Seal));
    }

    #[test]
    fn abandoned_seal_leaves_a_later_prompt_and_the_worker_intact() {
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(Schedule {
                busy: true,
                ..Schedule::default()
            }),
            changed: Condvar::new(),
            available: &available,
        };
        let registry = Mutex::new(forks::Registry::new());
        let pending = Mutex::new(AgentQueue::new(4));
        let condition = Condvar::new();
        let now = Instant::now();
        let parent = lock(&registry).reserve(0, now).unwrap();
        lock(&registry)
            .ready(parent.root, Arc::from([1, 2]))
            .unwrap();
        let handle = parent.handle.as_str();
        let owner = Owner {
            root: parent.root,
            registry: &registry,
            pending: &pending,
            condition: &condition,
        };
        let ticket = lock(&registry).begin_latest(handle, now).unwrap();
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                let request = Packet::new(Priority::Foreground, Kind::TrySeal);
                assert!(matches!(
                    gate.acquire(0, request, now + Duration::from_secs(2), &|| !owner
                        .current(ticket)),
                    Err(WorkerError::Cancelled(_))
                ));
            });
            let (schedule, _) = gate
                .changed
                .wait_timeout_while(lock(&gate.schedule), Duration::from_secs(1), |s| {
                    s.waiting[0].is_none()
                })
                .unwrap();
            assert!(schedule.waiting[0].is_some());
            drop(schedule);
            lock(&registry).cancel_latest(ticket);
            let child = lock(&registry).fork(handle, None, now).unwrap();
            owner.notify(ticket, Some(Arc::from([1, 2, 3])));
            gate.changed.notify_all();
            waiting.join().unwrap();
            assert!(lock(&gate.schedule).waiting[0].is_none());
            assert!(available.load(Ordering::SeqCst) && lock(&registry).admitted(&child));
            assert_eq!(child.prompt(), &[1, 2]);
            lock(&registry).finish_child(child, now);
        });
    }

    #[test]
    fn live_forks_require_the_explicit_four_slot_configuration() {
        use super::super::{
            AgentBatchMode, KvMode, PerfEnvConfig, WorkerOptions, validate_live_forks,
        };
        let mut worker = WorkerOptions {
            context_length: 32_768,
            ..WorkerOptions::default()
        };
        let perf = PerfEnvConfig {
            agents: LIVE_SLOTS,
            waiting: 1,
            kv_mode: KvMode::Share,
            agent_batch: AgentBatchMode::Off,
            agent_batch_explicit: false,
            qsa_range: None,
        };
        assert!(validate_live_forks(&worker, perf).is_ok());
        worker.overlap_prefill = true;
        assert!(validate_live_forks(&worker, perf).is_err());
        worker.overlap_prefill = false;
        worker.verify_cost_profile = Some("profile".into());
        assert!(validate_live_forks(&worker, perf).is_err());
        worker.verify_cost_profile = None;
        for invalid in [
            PerfEnvConfig { agents: 8, ..perf },
            PerfEnvConfig {
                kv_mode: KvMode::Auto,
                ..perf
            },
            PerfEnvConfig {
                agent_batch: AgentBatchMode::On,
                ..perf
            },
        ] {
            assert!(validate_live_forks(&worker, invalid).is_err());
        }
        worker.checkpoint_ssd = true;
        assert!(validate_live_forks(&worker, perf).is_err());
        worker.checkpoint_ssd = false;
        worker.context_length = 65_536;
        assert!(validate_live_forks(&worker, perf).is_err());
    }

    fn run(schedule: &mut Schedule, now: Instant, slot: usize, packet: Packet, ms: u64) -> bool {
        assert_eq!(schedule.pick(now), Some(slot));
        let charged = schedule.grant(slot, packet, now).charged;
        assert_eq!(schedule.pick(now), None);
        schedule.complete(slot, packet, charged, Duration::from_millis(ms), now);
        charged
    }

    #[test]
    fn background_overflow_reaches_the_stream_without_another_grant() {
        let now = Instant::now();
        for kind in [Kind::Publish, Kind::LatePublish, Kind::Drain] {
            let mut s = Schedule::default();
            s.register(0, FG, now);
            s.child_active[1] = true;
            s.child_started[1] = true;
            s.balance = -100;
            let pending = Packet::new(Priority::Background, kind);
            s.register(1, pending, now);
            assert_eq!(s.pick_action(now), Some(Picked::Solo(1)));
            assert!(!run(&mut s, now, 1, pending, 1));
            assert!(s.child_active[1] && s.child_started[1]);
            assert_eq!(s.balance, -100);
            assert!(!s.fresh_fg);
            s.register(1, BG, now);
            assert_eq!(s.pick(now), Some(0));
        }
    }

    #[test]
    fn child_work_needs_a_real_publish_and_pays_for_the_full_turn() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(1));
        s.register(1, stage, now);
        for _ in 0..4 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 20));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, stage, 27));
        assert_eq!(s.balance, -8_000_000);
        s.register(1, stage, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
    }

    #[test]
    fn last_child_can_start_before_the_tail_but_pays_the_full_cost() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        s.register(1, more, now);
        s.register(2, more, now);
        s.register(3, ready, now);
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 18));
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 18));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        for kind in [
            Kind::Decode,
            Kind::UnbufferedDecode,
            Kind::Tail,
            Kind::Drain,
        ] {
            assert_eq!(s.affordable_background(kind, now), None);
        }
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 3, ready, 22));
        assert_eq!(s.balance, -52_000_000);
        s.register(3, more, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        s.end(0, Priority::Foreground, now);
        assert_eq!(s.balance, -52_000_000);
    }

    #[test]
    fn last_child_advance_requires_two_other_decoding_children_at_dispatch() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let mut s = Schedule::default();
        s.register(1, more, now);
        s.register(2, more, now);
        s.register(3, ready, now);
        for _ in 0..3 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 18));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.waiting[2] = None;
        s.end(2, Priority::Background, now);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(2, BG, now);
        s.register(0, PUBLISH, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 54_000_000);
    }

    #[test]
    fn final_child_uses_only_committed_overflow_before_the_last_eight_tokens() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let packet = |remaining, output| {
            let request = Json::new_object([
                ("generate", Json::integer(output)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("remaining_compute", Json::integer(remaining)),
                        ("pending", Json::integer(2)),
                    ]),
                ),
            ]);
            Packet::new(Priority::Foreground, Kind::from_request(&request).unwrap())
        };
        for remaining in [16, 15, 9] {
            let mut s = Schedule::default();
            s.register(1, more, now);
            s.register(2, more, now);
            s.register(3, ready, now);
            // A single eligible turn before the ordinary cutoff was
            // insufficient. A later verification can earn the difference.
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 18));
            let compute = packet(16, 3);
            s.register(0, compute, now);
            assert!(!run(&mut s, now, 0, compute, 18));
            assert_eq!(s.balance, 36_000_000);
            for protected in [packet(remaining, 3), packet(remaining, 1), packet(8, 2)] {
                assert_eq!(s.affordable_background(protected.kind, now), None);
            }
            let publish = packet(remaining, 2);
            assert_eq!(s.affordable_background(publish.kind, now), Some(3));
            s.register(0, publish, now);
            assert!(run(&mut s, now, 3, ready, 22));
            assert_eq!(s.balance, -52_000_000);
            s.register(3, more, now);
            assert!(!run(&mut s, now, 0, publish, 1));
            assert!(!s.fresh_fg);
        }
    }

    #[test]
    fn late_verification_does_not_spend_or_earn_credit_for_unrelated_work() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        let late = Packet::new(Priority::Foreground, Kind::LateDecode);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, late, now);
        assert!(!run(&mut s, now, 0, late, 18));
        assert_eq!(s.balance, 240_000_000);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::LatePublish));
    }

    #[test]
    fn late_publication_cannot_be_reassigned_after_a_child_leaves() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let late = Packet::new(Priority::Foreground, Kind::LatePublish);
        for (slot, replacement) in [
            (1, BG),
            (2, FG),
            (3, more),
            (3, Packet::new(Priority::Background, Kind::ChildPlan)),
            (3, Packet::new(Priority::Background, Kind::SuffixFinish)),
        ] {
            let mut s = Schedule::default();
            s.register(1, more, now);
            s.register(2, more, now);
            s.register(3, ready, now);
            for _ in 0..15 {
                s.register(0, FG, now);
                assert!(!run(&mut s, now, 0, FG, 20));
            }
            assert!(s.can_publish(0, Priority::Foreground, now, late.kind));
            s.waiting[slot] = None;
            s.end(slot, Priority::Background, now);
            s.register(slot, replacement, now);
            assert!(!s.can_publish(0, Priority::Foreground, now, late.kind));
            s.register(0, late, now);
            assert_eq!(
                s.waiting[s.pick(now).unwrap()].unwrap().packet.priority,
                Priority::Foreground
            );
        }
    }

    #[test]
    fn staged_child_blocks_competing_input_until_release_or_completion() {
        let now = Instant::now();
        let mut s = Schedule {
            suffix_owner: Some(2),
            ..Schedule::default()
        };
        let second = Packet::new(Priority::Background, Kind::ChildPlan);
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(3));
        let arrival = Packet::new(Priority::Foreground, Kind::Plan);
        s.register(1, second, now);
        assert_eq!(s.pick(now), None);
        s.register(0, arrival, now);
        assert_eq!(s.pick(now), None);
        s.register(2, stage, now);
        s.register(3, FG, now);
        assert!(!run(&mut s, now, 3, FG, 20));
        assert_eq!(s.pick(now), None, "active foreground handoff bypassed");
        s.end(3, Priority::Foreground, now);
        assert!(run(&mut s, now, 2, stage, 15));
        assert_eq!(s.pick(now), None);
        s.register(2, Packet::new(Priority::Background, Kind::Abort), now);
        assert!(!run(
            &mut s,
            now,
            2,
            Packet::new(Priority::Background, Kind::Abort),
            1
        ));
        s.suffix_owner = None;
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn give_each_child_its_first_output_before_repeated_background_decodes() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.register(1, BG, now);
        s.register(
            2,
            Packet::new(Priority::Background, Kind::SuffixStage(1)),
            now,
        );
        s.register(3, Packet::new(Priority::Background, Kind::ChildStart), now);
        assert_eq!(s.background_work(now), Some(3));
        for _ in 0..4 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
        }
        s.register(0, PUBLISH, now);
        assert!(run(
            &mut s,
            now,
            3,
            Packet::new(Priority::Background, Kind::ChildStart),
            20
        ));
        assert_eq!(s.background_work(now), Some(2));
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 0);
    }

    fn earn_one_grant(now: Instant) -> Schedule {
        let mut s = Schedule::default();
        s.register(2, BG, now);
        for _ in 0..12 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        s
    }

    #[test]
    fn only_a_published_preview_can_borrow_decode_credit() {
        let now = Instant::now();
        for other_waiter in [false, true] {
            let mut s = earn_one_grant(now);
            if other_waiter {
                s.register(1, BG, now);
                s.next_bg = 1;
            }
            s.post_preview_catchup[2] = true;
            let cost = FG_PER_BG * s.bg_decode_estimate_ns(2);
            s.balance = cost / 2;
            assert_eq!(s.affordable_background(Kind::Publish, now), None);
            s.published_first_content(2, now);
            assert_eq!(s.affordable_background(Kind::Publish, now), Some(2));
            assert_eq!(s.affordable_background(Kind::Decode, now), None);
            s.balance = cost / 2 - 1;
            assert_eq!(s.affordable_background(Kind::Publish, now), None);
        }
    }

    #[test]
    fn post_preview_catchup_wins_the_54_token_choice_and_charges_full_time() {
        let now = Instant::now();
        let pub_pkt = |rem| Packet::new(Priority::Foreground, Kind::publication(rem));
        let step_fg = |s: &mut Schedule, dur_ns: u64| {
            s.register(0, FG, now);
            assert_eq!(s.pick(now), Some(0));
            let charged = s.grant(0, FG, now).charged;
            assert!(!charged);
            s.complete(0, FG, false, Duration::from_nanos(dur_ns), now);
        };
        let step_bg = |s: &mut Schedule, slot: usize, dur_ns: u64| {
            assert_eq!(s.pick(now), Some(slot));
            let charged = s.grant(slot, BG, now).charged;
            assert!(charged);
            s.complete(slot, BG, true, Duration::from_nanos(dur_ns), now);
            s.register(slot, BG, now);
        };

        let simulate = |normal_rotation: bool| {
            let mut s = Schedule {
                normal_post_preview_rotation: normal_rotation,
                ..Schedule::default()
            };
            let dummy = Json::new_object([("generate", Json::integer(1))]);
            for sl in [1, 2, 3] {
                s.published_first_content(sl, now);
            }
            // Foreground starts; slots 1 and 2 first run a charged 2-lane group
            // (23.69 ms -> 17.7675 ms grouped estimate -> 213.21 ms full 12x cost),
            // emitting visible overflow while slot 3 runs solo on packet 0 (29.993334 ms,
            // overflow 0 -> catch-up threshold 179.96 ms, leaving next_bg == 1).
            s.register(3, BG, now);
            for _ in 0..10 {
                step_fg(&mut s, 30_000_000);
                s.fresh_fg = false;
            }
            s.register_decode(1, BG, dummy.clone(), now, now + Duration::from_secs(5));
            s.register_decode(2, BG, dummy, now, now + Duration::from_secs(5));
            let grp = s.grant_group(&[1, 2], 1, now);
            assert!(grp.members.iter().all(|m| m.charged));
            s.complete_group(&grp, &[true, true], Duration::from_nanos(23_690_000), now);
            s.register(1, BG, now);
            s.register(2, BG, now);

            for _ in 0..12 {
                step_fg(&mut s, 30_000_000);
                s.fresh_fg = false;
            }
            s.fresh_fg = true;
            s.register(0, FG, now);
            s.next_bg = 3;
            step_bg(&mut s, 3, 29_993_334);
            assert!(!run(&mut s, now, 0, FG, 30));
            s.post_preview_catchup[3] = true;
            assert_eq!(s.next_bg, 0);
            assert_eq!(s.background_work(now), Some(1));
            assert_eq!((FG_PER_BG * s.bg_decode_estimate_ns(3)) / 2, 179_960_004);
            assert_eq!(FG_PER_BG * s.bg_decode_estimate_ns(1), 213_210_000);

            // Track charged turns and visible post-preview turns per background stream.
            // Slots 1 and 2 already emitted visible overflow on their grouped first turn;
            // slot 3 had overflow == 0 on packet 0 and has zero visible text so far.
            let mut charges = [0usize, 1, 1, 1];
            let mut visible_turns = [0usize, 1, 1, 0];

            // 59 tokens remaining: balance = 178.83 ms (< 179.96 ms catch-up threshold).
            s.balance = 178_830_000 - 1;
            step_fg(&mut s, 1);
            assert_eq!(s.balance, 178_830_000);
            assert!(!s.can_publish(0, Priority::Foreground, now, Kind::publication(59)));
            s.register(0, pub_pkt(59), now);
            assert!(!run(&mut s, now, 0, pub_pkt(59), 1));

            // 54 tokens remaining: balance = 213.24 ms. Both slot 1 (213.21 ms) and
            // slot 3 (179.96 ms catch-up) qualify individually.
            step_fg(&mut s, 34_410_000);
            assert_eq!(s.balance, 213_240_000);
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::publication(54)));
            s.register(0, pub_pkt(54), now);
            let winner = s.pick(now).unwrap();
            assert_ne!(winner, 0);
            step_bg(&mut s, winner, 29_993_334);
            // Actual 29.993334 ms turn is charged in full (12x = 359.920008 ms).
            assert_eq!(s.balance, 213_240_000 - 12 * 29_993_334);
            charges[winner] += 1;
            visible_turns[winner] += 1;
            assert!(!run(&mut s, now, 0, pub_pkt(54), 1));

            // 18 and 17 tokens remaining (last legal ordinary publications before <= 16):
            // balance recovers only to 150.02 ms (< 179.96 ms and < 213.21 ms).
            let recover = 150_020_000 - s.balance;
            assert!(recover > 0);
            step_fg(&mut s, recover as u64);
            assert_eq!(s.balance, 150_020_000);
            for rem in [18, 17] {
                assert_eq!(Kind::publication(rem), Kind::Publish);
                assert!(!s.can_publish(0, Priority::Foreground, now, Kind::publication(rem)));
                s.register(0, pub_pkt(rem), now);
                assert!(!run(&mut s, now, 0, pub_pkt(rem), 1));
            }

            // Protected tail (16, 15 and PROTECTED_TAIL): even with overflowing credit,
            // unrelated background streams cannot run on LatePublish or Drain.
            step_fg(&mut s, 500_000_000);
            for rem in [16, 15, PROTECTED_TAIL] {
                assert_ne!(Kind::publication(rem), Kind::Publish);
                assert!(!s.can_publish(0, Priority::Foreground, now, Kind::publication(rem)));
            }

            (winner, charges, visible_turns, s.next_bg)
        };

        let (stock_winner, stock_charges, stock_visible, _) = simulate(true);
        let (cand_winner, cand_charges, cand_visible, cand_next_bg) = simulate(false);

        // Normal rotation picks already-visible slot 1 at 54 tokens, leaving slot 3 silent.
        assert_eq!(stock_winner, 1);
        assert_eq!(stock_charges, [0, 2, 1, 1]);
        assert_eq!(stock_visible, [0, 2, 1, 0]);

        // Prioritised catch-up picks silent slot 3 at 54 tokens, preserves next_bg == 1
        // without skipping slot 1 behind slot 2, displaces slot 1 by one extra turn (2 -> 1)
        // and slot 2 by zero turns (1 -> 1), and leaves all three background streams visible.
        assert_eq!(cand_winner, 3);
        assert_eq!(cand_charges, [0, 1, 1, 2]);
        assert_eq!(cand_visible, [0, 1, 1, 1]);
        assert_eq!(cand_next_bg, 1);
    }

    #[test]
    fn post_preview_catchup_preserves_rotation_and_never_preempts_uncharged_peers() {
        let now = Instant::now();
        let pub_pkt = |rem| Packet::new(Priority::Foreground, Kind::publication(rem));

        // 1. An uncharged peer keeps its mandatory first foreground-window turn ahead of a
        // post-preview catch-up peer's second charge — both at full cost and against an early
        // half-cost borrow that would plunge balance negative before the uncharged peer runs.
        let mut s = earn_one_grant(now);
        s.register(1, BG, now);
        s.published_first_content(1, now);
        s.published_first_content(2, now);
        // Slot 2 already had one charged turn with overflow == 0; slot 1 is still uncharged.
        s.register(0, FG, now);
        s.next_bg = 2;
        assert!(run(&mut s, now, 2, BG, 20));
        assert!(!run(&mut s, now, 0, FG, 20));
        s.register(2, BG, now);
        s.post_preview_catchup[2] = true;
        assert_eq!(s.next_bg, 3);
        assert_eq!(s.background_work(now), Some(1));
        assert!(!s.charged_in_fg[1] && s.charged_in_fg[2]);

        let full_cost_1 = FG_PER_BG * s.bg_decode_estimate_ns(1);
        // Below full cost, only slot 2's half-cost catch-up qualifies (never wasting trailing credit);
        // once full cost is reached, uncharged slot 1 wins its mandatory first charge ahead of slot 2.
        s.balance = full_cost_1 / 2;
        s.fresh_fg = true;
        assert_eq!(s.affordable_background(Kind::Publish, now), Some(2));

        s.balance = full_cost_1 - 1;
        s.register(0, FG, now);
        let fg_charged = s.grant(0, FG, now).charged;
        assert!(!fg_charged);
        s.complete(0, FG, false, Duration::from_nanos(1), now);
        assert_eq!(s.affordable_background(Kind::Publish, now), Some(1));

        // Once slot 1 has received its first charged turn (and slot 3 has also received one),
        // slot 2's out-of-order catch-up preempts slot 1's second turn while keeping next_bg == 1
        // so slot 1 still wins the last legal publication (remaining == 17) ahead of slot 3.
        s.register(0, pub_pkt(80), now);
        assert!(run(&mut s, now, 1, BG, 20));
        s.register(1, BG, now);
        assert!(!run(&mut s, now, 0, pub_pkt(80), 1));

        s.register(3, BG, now);
        s.published_first_content(3, now);
        s.next_bg = 3;
        s.balance = full_cost_1;
        s.fresh_fg = true;
        s.register(0, pub_pkt(70), now);
        assert!(run(&mut s, now, 3, BG, 20));
        s.register(3, BG, now);
        assert!(!run(&mut s, now, 0, pub_pkt(70), 1));
        assert_eq!(s.next_bg, 0);
        assert_eq!(s.background_work(now), Some(1));
        assert!(s.charged_in_fg[1] && s.charged_in_fg[2] && s.charged_in_fg[3]);

        // At 54 remaining, both slot 1 (full cost) and slot 2 (catch-up) qualify: slot 2 wins,
        // consumes post_preview_catchup[2], and preserves next_bg == 1 (does not jump to 3).
        s.balance = full_cost_1;
        s.fresh_fg = true;
        s.register(0, pub_pkt(54), now);
        assert!(run(&mut s, now, 2, BG, 20));
        s.register(2, BG, now);
        assert!(!s.post_preview_catchup[2]);
        assert_eq!(s.next_bg, 1);
        assert!(!run(&mut s, now, 0, pub_pkt(54), 1));

        // If credit recovers by the last legal ordinary publication (17 remaining), bypassed
        // slot 1 runs ahead of slot 3; at 16 remaining (LatePublish), the protected tail holds.
        s.balance = full_cost_1;
        s.fresh_fg = true;
        assert_eq!(Kind::publication(17), Kind::Publish);
        s.register(0, pub_pkt(17), now);
        assert!(run(&mut s, now, 1, BG, 20));
        s.register(1, BG, now);
        assert_eq!(s.next_bg, 2);
        assert!(!run(&mut s, now, 0, pub_pkt(17), 1));

        s.balance = full_cost_1 * 4;
        s.fresh_fg = true;
        s.post_preview_catchup[3] = true;
        assert_eq!(Kind::publication(16), Kind::LatePublish);
        assert_eq!(s.affordable_background(Kind::publication(16), now), None);
    }

    #[test]
    fn stream_open_allows_immediate_arrival_without_inventing_a_foreground() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.published_first_content(2, now);
        s.register(2, BG, now);
        s.register(3, BG, now);
        assert_eq!(s.foregrounds(now), 0);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(2));
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        s.register(0, plan, now);
        assert!(!run(&mut s, now, 0, plan, 0));
        assert!(s.stream_open.is_none());
        assert_eq!(s.balance, 0);
        s.published_first_content(3, now);
        assert!(s.stream_open.is_none());
        s.end(0, Priority::Foreground, now);
        assert!(!run(&mut s, now, 2, BG, 30));
    }

    #[test]
    fn stream_open_never_delays_cleanup_or_survives_the_owner() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.register(1, BG, now);
        s.published_first_content(3, now);
        s.end(2, Priority::Background, now);
        assert_eq!(s.pick(now), None);
        s.end(3, Priority::Background, now);
        assert_eq!(s.pick(now), Some(1));
        s.published_first_content(2, now);
        let abort = Packet::new(Priority::Background, Kind::Abort);
        s.register(2, abort, now);
        assert!(!run(&mut s, now, 2, abort, 0));
        assert_eq!(s.pick(now), Some(1));
        s.grant(1, BG, now);
        s.published_first_content(3, now);
        assert!(s.stream_open.is_none());
    }

    #[test]
    fn publication_probe_is_exact_and_does_not_reserve_or_spend_credit() {
        let query = Json::new_object([("live_publication_probe", Json::integer(17))]);
        assert!(matches!(publication_probe(&query), Ok(Some(Kind::Publish))));
        let late = Json::new_object([("live_publication_probe", Json::integer(12))]);
        assert!(matches!(
            publication_probe(&late),
            Ok(Some(Kind::LatePublish))
        ));
        assert!(matches!(
            publication_probe(&Json::new_object([("generate", Json::integer(1))])),
            Ok(None)
        ));
        for invalid in [
            Json::new_object([("live_publication_probe", Json::Bool(false))]),
            Json::new_object([("live_publication_probe", Json::integer(8))]),
            Json::new_object([
                ("live_publication_probe", Json::integer(15)),
                ("generate", Json::integer(1)),
            ]),
        ] {
            assert!(publication_probe(&invalid).is_err());
        }
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        assert!(!s.can_publish(0, Priority::Foreground, now + HANDOFF, Kind::Publish));
        assert!(!s.can_publish(1, Priority::Foreground, now, Kind::Publish));
        // The response assertion should not depend on OS scheduling.
        s.handoff[0] = Some(now + Duration::from_secs(60));
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(s),
            changed: Condvar::new(),
            available: &available,
        };
        let expected = |drain| Json::new_object([("drain", Json::Bool(drain))]);
        for _ in 0..2 {
            assert_eq!(
                gate.publication_reply(0, Priority::Foreground, Kind::LatePublish),
                expected(false)
            );
            assert_eq!(
                gate.publication_reply(0, Priority::Foreground, Kind::Publish),
                expected(true)
            );
            assert_eq!(
                gate.publication_reply(0, Priority::Background, Kind::Publish),
                expected(false)
            );
        }
        let mut s = lock(&gate.schedule);
        assert_eq!(s.balance, 240_000_000);
        assert!(s.fresh_fg);
        assert_eq!(s.pick(now), None);
        // A new foreground supersedes the positive probe before admission.
        s.register(1, FG, now);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn publish_spends_one_grant_without_earning_or_authorizing_another() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(3, BG, now);
        s.last_bg_ns[3] = 1_000_000;
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 2, BG, 5));
        assert_eq!(s.balance, 180_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 180_000_000);
        assert!(!s.fresh_fg);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, UNBUFFERED, now);
        assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
    }

    #[test]
    fn foreground_arriving_during_charged_round_runs_after_pending_publication() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(2));
        let grant = s.grant(2, BG, now);
        assert!(grant.charged);
        s.register(1, Packet::new(Priority::Foreground, Kind::Prefill), now);
        s.complete(2, BG, grant.charged, Duration::from_millis(20), now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        s.register(0, UNBUFFERED, now);
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn later_child_rounds_never_share_a_gap_with_fresh_verification() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let next_child = Packet::new(Priority::Background, Kind::ChildDecode);
        s.register(1, next_child, now);
        for _ in 0..20 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 20));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, next_child, 20));
        assert_eq!(s.balance, 180_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
    }

    #[test]
    fn a_declined_child_publish_cannot_turn_into_an_unrelated_decode() {
        let now = Instant::now();
        let child = Packet::new(Priority::Background, Kind::ChildDecode);
        let mut s = Schedule {
            fresh_fg: true,
            balance: 360_000_000,
            handoff: [Some(now + HANDOFF), None, None, None],
            ..Schedule::default()
        };
        // 12 x 35 ms for the next child does not fit. Skipping it for a
        // cheaper peer would delay the pending text by two verifications.
        s.last_bg_ns[1] = 35_000_000;
        s.last_bg_ns[2] = 29_000_000;
        s.register(1, child, now);
        s.register(2, BG, now);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 30));
        assert_eq!(s.balance, 390_000_000);
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 30));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, child, 35));
        assert_eq!(s.balance, 0);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        // Keep the next peer's place and spend its credit on a real
        // publication, even if another child is still waiting.
        s.register(1, child, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 30));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 2, BG, 29));
        assert_eq!(s.balance, 12_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
    }

    #[test]
    fn a_late_mixed_arrival_waits_for_a_publish_even_with_credit() {
        let now = Instant::now();
        for kind in [
            Kind::ChildPlan,
            Kind::SuffixStage(2),
            Kind::ChildStart,
            Kind::ChildDecode,
        ] {
            let mut s = earn_one_grant(now);
            s.register(3, Packet::new(Priority::Background, kind), now);
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
            // A probe may be skipped, for example on a late handoff.
            // A combined overflow and verification packet stays intact.
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
            s.waiting[3] = None;
            s.end(3, Priority::Background, now);
            s.register(0, FG, now);
            assert!(run(&mut s, now, 2, BG, 20));
        }
    }

    #[test]
    fn single_token_rounds_can_serve_unrelated_decodes_with_a_child_waiting() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(3, Packet::new(Priority::Background, Kind::ChildPlan), now);
        for _ in 0..6 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        s.register(0, UNBUFFERED, now);
        assert!(run(&mut s, now, 2, BG, 20));
        assert_eq!(s.balance, 120_000_000);
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn no_pending_tokens_defer_until_one_and_a_half_quanta() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        for _ in 0..6 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        assert_eq!(s.balance, 360_000_000);
        s.register(0, UNBUFFERED, now);
        assert!(run(&mut s, now, 2, BG, 20));
        assert_eq!(s.balance, 120_000_000);
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn live_plan_is_a_control_query_and_never_counts_as_an_mtp_packet() {
        let ids = Json::Array(vec![Json::integer(7)]);
        for retain in [false, true] {
            let query = Json::new_object([
                ("live_prefill_plan", ids.clone()),
                ("retain_live_prompt", Json::Bool(retain)),
            ]);
            assert!(matches!(Kind::from_request(&query), Ok(Kind::Plan)));
        }
        let repeat = |retain, flag| {
            Json::new_object([
                (
                    "live_prefill_plan",
                    Json::Array(vec![Json::integer(7); 513]),
                ),
                ("retain_live_prompt", Json::Bool(retain)),
                ("live_repeat_restore", flag),
            ])
        };
        assert!(matches!(
            Kind::from_request(&repeat(false, Json::Bool(true))),
            Ok(Kind::Plan)
        ));
        assert!(Kind::from_request(&repeat(true, Json::Bool(true))).is_err());
        assert!(Kind::from_request(&repeat(false, Json::Bool(false))).is_err());
        assert!(Kind::from_request(&repeat(false, Json::integer(1))).is_err());
        let edit = |mut request: Json, value| {
            if let Json::Object(fields) = &mut request {
                fields.push((b"live_edit_restore".to_vec(), value));
            }
            Kind::from_request(&request)
        };
        assert!(matches!(
            edit(repeat(false, Json::Bool(true)), Json::Bool(true)),
            Ok(Kind::Plan)
        ));
        assert!(edit(repeat(true, Json::Bool(true)), Json::Bool(true)).is_err());
        assert!(edit(repeat(false, Json::Bool(true)), Json::Bool(false)).is_err());
        assert!(edit(repeat(false, Json::Bool(false)), Json::Bool(true)).is_err());
        let bound = |slot, epoch, generation, cut| {
            Json::new_object([
                ("live_prefill_plan", Json::Array(vec![Json::integer(7); 8])),
                ("retain_live_prompt", Json::Bool(false)),
                (
                    "live_root",
                    Json::new_object([
                        ("slot", Json::integer(slot)),
                        ("epoch", Json::integer(epoch)),
                        ("generation", Json::integer(generation)),
                        ("cut", Json::integer(cut)),
                    ]),
                ),
            ])
        };
        assert!(matches!(
            Kind::from_request(&bound(3, 1, 1, 2)),
            Ok(Kind::Plan)
        ));
        for malformed in [
            bound(4, 1, 1, 2),
            bound(1, 0, 1, 2),
            bound(1, 1, 0, 2),
            bound(1, 1, 1, 0),
            bound(1, 1, 1, 32766),
            Json::new_object([("live_prefill_plan", Json::integer(0))]),
            Json::new_object([("live_prefill_plan", Json::Bool(true))]),
            Json::new_object([("live_prefill_plan", ids.clone())]),
            Json::new_object([
                ("live_prefill_plan", Json::Array(vec![])),
                ("retain_live_prompt", Json::Bool(true)),
            ]),
            Json::new_object([
                ("live_prefill_plan", ids.clone()),
                ("retain_live_prompt", Json::integer(1)),
            ]),
            Json::new_object([
                ("live_prefill_plan", ids),
                ("retain_live_prompt", Json::Bool(false)),
                ("generate", Json::integer(1)),
            ]),
        ] {
            assert!(Kind::from_request(&malformed).is_err());
        }
        let mut stats = Stats::default();
        stats.submitted(Kind::Plan);
        assert!(!stats.may_have_generation());
        assert_eq!(stats.packets, 0);
        assert_eq!(stats.prefill_packets, 0);
        stats.submitted(Kind::Prefill);
        assert!(!stats.may_have_generation());
        stats.submitted(Kind::Plan);
        stats.submitted(Kind::Prefill);
        stats.submitted(Kind::Decode);
        assert!(stats.may_have_generation());
        assert_eq!(stats.prefill_plans, 2);
        assert_eq!(stats.prefill_packets, 2);
        assert_eq!(stats.packets, 3);
        stats.submitted(Kind::Publish);
        assert_eq!(stats.publication_packets, 1);
        assert_eq!(stats.packets, 4);
        let done = Json::new_object([
            ("request_wall_ms", Json::integer(2)),
            ("generation_batch_wall_ms", Json::integer(1)),
            ("generation_batch_gpu_ms", Json::integer(0)),
        ]);
        stats.observe_output(&done);
        stats.finish_output();
        stats.observe_output(&Json::Null);
        stats.finish_output();
        assert_eq!(
            stats.first_output.as_ref().and_then(|p| p.batch),
            Some([2_000_000, 1_000_000, 0])
        );
        assert_eq!(stats.timed_outputs, 1);
        assert_eq!(stats.native_output_ns, 2_000_000);
        assert_eq!(stats.round_wall_ns, 1_000_000);
        assert_eq!(stats.round_gpu_ns, 0);
    }

    #[test]
    fn first_output_packets_distinguish_publication_from_new_work() {
        let mut stats = Stats::default();
        for (committed, emitted) in [(16, 1), (16, 9), (16, 16), (32, 17)] {
            let generation = Json::new_object([
                ("committed", Json::integer(committed)),
                ("emitted", Json::integer(emitted)),
                ("overflow", Json::integer(committed - emitted)),
            ]);
            stats.observe_output(&Json::new_object([("native_mtp_generation", generation)]));
        }
        let packets = stats.first_output_packets();
        let rows = packets.array().unwrap();
        assert_eq!(rows.len(), 3);
        for (row, emitted) in rows.iter().zip([1, 9, 16]) {
            assert_eq!(row.find("committed").unwrap(), Some(&Json::integer(16)));
            assert_eq!(row.find("emitted").unwrap(), Some(&Json::integer(emitted)));
            assert_eq!(
                row.find("overflow").unwrap(),
                Some(&Json::integer(16 - emitted))
            );
        }
    }

    #[test]
    fn charged_snapshot_is_local_to_the_first_charged_packet() {
        let output = |ms| {
            Json::new_object([
                ("request_wall_ms", Json::integer(ms)),
                ("generation_batch_wall_ms", Json::integer(3)),
                ("generation_batch_gpu_ms", Json::integer(2)),
            ])
        };
        let round = |ms| {
            Json::new_object([
                ("event", Json::from("mtp_round")),
                ("round_wall_ms", Json::integer(ms)),
                ("draft_wall_ms", Json::integer(1)),
                ("draft_gpu_ms", Json::integer(1)),
                ("verification_wall_ms", Json::integer(2)),
                ("verification_gpu_ms", Json::integer(1)),
                ("recovery_wall_ms", Json::integer(0)),
                ("recovery_gpu_ms", Json::integer(0)),
            ])
        };
        let mut stats = Stats {
            wait_ns: 900,
            output_command_ns: 800,
            ..Stats::default()
        };
        stats.submitted(Kind::Decode);
        stats.observe_output(&output(4));
        stats.observe_mtp_round(&round(4));
        stats.finish_output();
        assert!(stats.first_charged.is_none());
        stats.submitted(Kind::Decode);
        stats.charged_command(70, 60);
        stats.observe_output(&output(5));
        stats.observe_mtp_round(&round(5));
        stats.finish_output();
        for charged in [false, true] {
            stats.submitted(Kind::Decode);
            if charged {
                stats.charged_command(90, 80);
            }
            stats.observe_output(&output(6));
            stats.observe_mtp_round(&round(6));
            stats.finish_output();
        }
        let Some(first) = stats.first_charged else {
            panic!("missing first charged packet")
        };
        assert_eq!((first.packet, first.output_index), (2, Some(1)));
        assert_eq!((first.timing.wait_ns, first.timing.command_ns), (70, 60));
        assert_eq!(first.timing.batch, Some([5_000_000, 3_000_000, 2_000_000]));
        assert_eq!(
            first.timing.mtp,
            Some([5_000_000, 1_000_000, 1_000_000, 2_000_000, 1_000_000, 0, 0])
        );
        assert_eq!(
            stats.first_output.and_then(|p| p.batch),
            Some([4_000_000, 3_000_000, 2_000_000])
        );
        assert_eq!(stats.background_quanta, 2);
        assert_eq!((stats.timed_outputs, stats.timed_mtp_rounds), (4, 4));
        assert_eq!(
            (stats.native_output_ns, stats.mtp_round_wall_ns),
            (21_000_000, 21_000_000)
        );
    }

    #[test]
    fn first_charge_never_borrows_missing_timings() -> Result<(), tokspur_json::JsonError> {
        use tokspur_json::parse_json;
        let partial = parse_json(br#"{"event":"mtp_round","round_wall_ms":5}"#)?;
        let valid = parse_json(
            br#"{"event":"mtp_round","round_wall_ms":5,
            "draft_wall_ms":1,"draft_gpu_ms":1,"verification_wall_ms":2,
            "verification_gpu_ms":2,"recovery_wall_ms":0,"recovery_gpu_ms":0}"#,
        )?;
        for events in [
            vec![],
            vec![&partial],
            vec![&partial, &valid],
            vec![&valid, &partial],
        ] {
            let mut stats = Stats::default();
            stats.submitted(Kind::Decode);
            stats.charged_command(7, 6);
            stats.observe_output(&parse_json(
                br#"{"request_wall_ms":6,"generation_batch_wall_ms":5}"#,
            )?);
            for event in events {
                stats.observe_mtp_round(event);
            }
            stats.finish_output();
            stats.submitted(Kind::Decode);
            stats.observe_output(&parse_json(br#"{"request_wall_ms":6,"generation_batch_wall_ms":5,"generation_batch_gpu_ms":4}"#)?);
            stats.observe_mtp_round(&valid);
            stats.finish_output();
            let Some(first) = stats.first_charged else {
                panic!("missing first charged packet")
            };
            assert_eq!(first.timing.batch, None);
            assert_eq!(first.timing.mtp, None);
            assert_eq!(stats.timed_outputs, 1);
        }
        Ok(())
    }

    #[test]
    fn mtp_timings_require_complete_rounds_and_preserve_packet_totals()
    -> Result<(), tokspur_json::JsonError> {
        use tokspur_json::parse_json;

        let mut stats = Stats::default();
        let event = parse_json(
            br#"{
            "event":"mtp_round",
            "round_wall_ms":7.5,
            "draft_wall_ms":1.25,
            "draft_gpu_ms":0.0000016,
            "verification_wall_ms":4,
            "verification_gpu_ms":3.75,
            "recovery_wall_ms":0.375,
            "recovery_gpu_ms":0
        }"#,
        )?;
        stats.observe_mtp_round(&event);
        stats.finish_output();
        // Remove or corrupt each timing independently. No partial total
        // should be added, even when only the last field is unavailable.
        for i in 0..event.object()?.len() {
            let mut missing = event.object()?.clone();
            missing.remove(i);
            stats.observe_mtp_round(&Json::Object(missing));
            for invalid in [
                Json::Null,
                Json::from("token"),
                parse_json(b"-1")?,
                parse_json(b"1e20")?,
            ] {
                let mut fields = event.object()?.clone();
                fields[i].1 = invalid;
                stats.observe_mtp_round(&Json::Object(fields));
            }
        }
        stats.observe_mtp_round(&Json::Null);
        stats.observe_mtp_round(&Json::new_object([
            ("event", Json::from("mtp_bypass")),
            ("round_wall_ms", Json::integer(4)),
        ]));
        stats.observe_mtp_round(&event);
        stats.finish_output();
        let Some(first) = &stats.first_output else {
            panic!("missing first output")
        };
        assert_eq!(
            first.mtp,
            Some([7_500_000, 1_250_000, 2, 4_000_000, 3_750_000, 375_000, 0])
        );
        assert_eq!(first.batch, None);
        assert_eq!(first.json().find("batch")?, Some(&Json::Null));
        assert_eq!(stats.timed_mtp_rounds, 2);
        assert_eq!(stats.mtp_round_wall_ns, 15_000_000);
        assert_eq!(stats.mtp_draft_wall_ns, 2_500_000);
        assert_eq!(stats.mtp_draft_gpu_ns, 4);
        assert_eq!(stats.mtp_verification_wall_ns, 8_000_000);
        assert_eq!(stats.mtp_verification_gpu_ns, 7_500_000);
        assert_eq!(stats.mtp_recovery_wall_ns, 750_000);
        assert_eq!(stats.mtp_recovery_gpu_ns, 0);
        assert_eq!(stats.timed_outputs, 0);
        assert_eq!(stats.round_wall_ns, 0);
        assert_eq!(stats.round_gpu_ns, 0);
        Ok(())
    }

    #[test]
    fn foreground_plans_and_prefills_rotate_ahead_of_background_queries() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        let scan = Packet::new(Priority::Foreground, Kind::Prefill);
        let bg = Packet::new(Priority::Background, Kind::Plan);
        assert_eq!(plan.kind, Kind::Prefill);
        assert_eq!(bg.kind, Kind::Prefill);
        s.register(3, bg, now);
        s.register(0, plan, now);
        s.register(1, plan, now);
        for slot in [0, 1] {
            assert!(!run(&mut s, now, slot, plan, 1));
            s.register(slot, scan, now);
        }
        for slot in [0, 1] {
            assert!(!run(&mut s, now, slot, scan, 35));
        }
        assert_eq!(s.balance, 0);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
    }

    #[test]
    fn peer_prefill_wait_counts_only_command_overlap_and_resets_per_grant() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let at = |ms| now + Duration::from_millis(ms);
        let scan = Packet::new(Priority::Background, Kind::Prefill);
        s.register(3, scan, now);
        assert!(!s.grant(3, scan, now).charged);
        // Arrivals during selection, during scan and after the reply.
        s.register(0, FG, at(2));
        s.register(1, FG, at(10));
        s.register(2, FG, at(27));
        s.account_prefill(at(5), at(25));
        s.complete(3, scan, false, Duration::from_millis(28), at(28));
        for (slot, expected) in [(0, 20_000_000), (1, 15_000_000), (2, 0)] {
            assert_eq!(s.pick(at(30)), Some(slot));
            assert_eq!(s.grant(slot, FG, at(30)).peer_prefill_wait_ns, expected);
            s.complete(slot, FG, false, Duration::ZERO, at(30));
        }
        s.register(0, FG, at(31));
        assert_eq!(s.grant(0, FG, at(32)).peer_prefill_wait_ns, 0);
    }

    #[test]
    fn three_background_slots_rotate_without_foreground_and_yield_to_an_arrival() {
        let mut s = Schedule::default();
        let now = Instant::now();
        for slot in 1..LIVE_SLOTS {
            s.register(slot, BG, now);
        }
        for slot in [1, 2, 3, 1] {
            assert!(!run(&mut s, now, slot, BG, 63));
            s.register(slot, BG, now);
        }
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 63));
        assert_eq!(s.pick(now), None);
        // A blocked HTTP sink cannot stall other lanes indefinitely.
        assert_eq!(s.pick(now + HANDOFF), Some(2));
        s.end(0, Priority::Foreground, now);
        assert_eq!(s.pick(now), Some(2));
        assert_eq!(s.balance, 0);
    }

    #[test]
    fn budget_uses_measured_quanta_and_recharges_overspend_before_next_grant() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(2, BG, now);
        s.register(3, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 50));
        }
        // A full budget never authorizes work during an HTTP handoff.
        assert_eq!(s.pick(now), None);
        s.register(0, FG, now);
        assert!(run(&mut s, now, 2, BG, 75));
        assert_eq!(s.balance, -300_000_000);
        s.register(2, BG, now);
        // The first grant to slot 3 costs the foreground estimate, even
        // though slot 2 ran long. Both its price and the debt must fit.
        for _ in 0..18 {
            assert!(!run(&mut s, now, 0, FG, 50));
            s.register(0, FG, now);
        }
        assert!(run(&mut s, now, 3, BG, 5));
        s.register(3, BG, now);
        assert_eq!(s.balance, 540_000_000);
        // Keep rotation fair even when one peer is much cheaper.
        for _ in 0..8 {
            assert!(!run(&mut s, now, 0, FG, 50));
            s.register(0, FG, now);
        }
        assert_eq!(s.pick(now), Some(2));
    }

    #[test]
    fn no_credit_before_demand_and_no_stale_estimate_on_slot_reuse() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(3, BG, now);
        assert!(!run(&mut s, now, 3, BG, 500));
        s.end(3, Priority::Background, now);
        assert_eq!(s.last_bg_ns[3], 0);
        for _ in 0..30 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        assert_eq!(s.balance, 0);
        s.register(3, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        s.register(0, FG, now);
        assert!(run(&mut s, now, 3, BG, 2));
        s.register(3, BG, now);
        // The cheap quantum gets another turn after fresh foreground work,
        // never a burst of consecutive turns.
        assert_eq!(s.pick(now), Some(0));
        run(&mut s, now, 0, FG, 20);
        assert_eq!(s.pick(now), None);
        s.register(0, FG, now);
        assert_eq!(s.pick(now), Some(3));
    }

    #[test]
    fn protect_remaining_compute_even_when_unpublished_ids_extend_the_reply() {
        let kind = |remaining| {
            Kind::from_request(&Json::new_object([
                ("generate", Json::integer(5)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("pending", Json::integer(4)),
                        ("remaining", Json::integer(remaining + 4)),
                        ("remaining_compute", Json::integer(remaining)),
                    ]),
                ),
            ]))
        };
        assert!(matches!(kind(8), Ok(Kind::Tail)));
        assert!(matches!(kind(9), Ok(Kind::LateDecode)));
        assert!(matches!(kind(16), Ok(Kind::LateDecode)));
        assert!(matches!(kind(17), Ok(Kind::Decode)));
        let mut s = Schedule::default();
        let now = Instant::now();
        let tail = Packet::new(Priority::Foreground, Kind::Tail);
        let short_bg = Packet::new(Priority::Background, Kind::Tail);
        s.register(3, short_bg, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        assert!(s.fresh_fg);
        assert_eq!(s.pick(now), None);
        s.register(0, tail, now);
        assert!(!run(&mut s, now, 0, tail, 40));
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
        s.end(0, Priority::Foreground, now);
        assert!(!run(&mut s, now, 3, short_bg, 40));
    }

    #[test]
    fn overlapping_foregrounds_rotate_and_pause_background_even_with_credit() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(2, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 100);
        }
        assert_eq!(s.balance, 1_200_000_000);
        s.register(0, FG, now);
        s.register(1, FG, now);
        for slot in [1, 0, 1, 0] {
            run(&mut s, now, slot, FG, 100);
            s.register(slot, FG, now);
        }
        let abort = Packet {
            kind: Kind::Abort,
            ..BG
        };
        s.register(3, abort, now);
        assert!(!run(&mut s, now, 3, abort, 1));
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn prefill_and_overflow_drain_cannot_earn_or_spend_decode_time() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let prefill = Packet {
            kind: Kind::Prefill,
            ..BG
        };
        s.register(3, prefill, now);
        for kind in [Kind::Prefill, Kind::Drain] {
            let packet = Packet { kind, ..FG };
            s.register(0, packet, now);
            run(&mut s, now, 0, packet, 1000);
            assert_eq!(s.balance, 0);
        }
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 1);
        }
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
        s.register(2, BG, now);
        assert_eq!(s.balance, 0);
        assert_eq!(s.pick(now), None);
        s.register(
            0,
            Packet {
                kind: Kind::Prefill,
                ..FG
            },
            now,
        );
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn cancellation_expiry_and_failed_epoch_remove_waiters() {
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(Schedule::default()),
            changed: Condvar::new(),
            available: &available,
        };
        let now = Instant::now();
        let later = now + Duration::from_secs(2);
        assert!(matches!(
            gate.acquire(0, FG, now, &|| false),
            Err(WorkerError::Cancelled(_))
        ));
        assert!(matches!(
            gate.acquire(0, FG, later, &|| true),
            Err(WorkerError::Cancelled(_))
        ));
        assert!(matches!(
            gate.acquire(1, BG, later, &|| false),
            Ok(Grant { charged: false, .. })
        ));
        std::thread::scope(|scope| {
            let (registered, ready) = std::sync::mpsc::sync_channel(1);
            let gate = &gate;
            scope.spawn(move || {
                let poll = || {
                    if registered.try_send(()).is_err() {
                        // The first probe already signalled the waiter.
                    }
                    false
                };
                assert!(matches!(
                    gate.acquire(0, FG, later, &poll),
                    Err(WorkerError::Refused(_))
                ));
            });
            assert!(ready.recv_timeout(Duration::from_secs(1)).is_ok());
            gate.fail();
        });
        assert!(lock(&gate.schedule).waiting.iter().all(Option::is_none));
        assert!(matches!(
            gate.acquire(2, BG, later, &|| false),
            Err(WorkerError::Refused(_))
        ));
    }

    // The real owned-worker transport negotiates V2 and switches to slot 1.
    // Its next packet either receives the native refusal or loses the pipe.
    fn failing_worker(pressure: bool) -> OwnedWorker {
        use super::super::WorkerOptions;
        use std::os::unix::fs::PermissionsExt;
        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                drop(std::fs::remove_dir_all(&self.0));
            }
        }
        let mut nonce = [0; 16];
        tokspur_sys::random_bytes(&mut nonce);
        let path = std::env::temp_dir().join(tokspur_text::sha256::hex(&nonce));
        std::fs::create_dir(&path).unwrap();
        let dir = Fixture(path);
        let file = |name: &str| {
            let path = dir.0.join(name);
            std::fs::write(&path, b"fixture").unwrap();
            path
        };
        let executable = dir.0.join("tokspur-native");
        let mut script = String::from(
            r#"#!/bin/sh
set -e
echo '{"event":"ready","context_length":32768,"maximum_generated_tokens":4096,"stack_execution":"direct","mapped_weight_region_limit_bytes":0,"live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v2":true,"live_prompt_forks_v1":true,"parked_lane_budget_bytes":4294967296,"native_drafter":"dflash2","native_mtp_depth":7,"native_mtp_draft_attention":"split16","native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":512,"native_prefill_dense":"f32","native_prefill_grouped":"f32","native_mtp_priming_batch_capacity":512,"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v2","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false,"committed":0,"emitted":0,"overflow":0,"remaining_compute":0,"total_budget":0,"continuation_allowed":false,"stop_queued":false,"stop_drained":false,"stage_a_controller":false},"native_prefill_output_policy":"final-input-v1","native_mtp_head_calls":0,"native_mtp_prime_calls":0,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}'
for slot in 0 1; do
    read -r line
    echo '{"event":"live_switch","slot":'"$slot"',"restored":false,"position":0,"gpu_lanes":4,"target_bytes":1024,"draft_bytes":128,"copied_state_bytes":0,"drain_ns":11,"bind_ns":29}'
done
read -r line
"#,
        );
        if pressure {
            script.push_str(
                r#"echo '{"event":"error","code":"host_memory_pressure","fatal":false,"automatic_retry_safe":false,"continuation_allowed":false,"logits_available":false,"status":"error","finish_reason":"error","committed_prefix":0}'
read -r line
"#,
            );
        }
        std::fs::write(&executable, script).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut worker = OwnedWorker::new(WorkerOptions {
            executable,
            policy: file("policy.json"),
            library: file("tokspur.metallib"),
            shards: vec![file("s0.gguf"), file("s1.gguf"), file("s2.gguf")],
            dflash2_dir: dir.0.clone(),
            qwen4: true,
            scalar_channel: true,
            context_length: 32_768,
            live_prompt_marker: Some(17),
            mtp_depth: Some(7),
            mtp_request_carry: true,
            prefill_input512: true,
            prefill_final_logits: true,
            known_token_capacity: Some(512),
            parked_lanes_mib: 4096,
            startup_timeout: Duration::from_secs(5),
            ..WorkerOptions::default()
        })
        .unwrap();
        worker
            .prepare_live_lanes(LIVE_SLOTS, Instant::now() + Duration::from_secs(5))
            .unwrap();
        worker
    }

    #[test]
    fn failed_live_worker_revokes_pins_children_and_waiters_before_slot_reuse() {
        for pressure in [true, false] {
            let mut worker = failing_worker(pressure);
            let now = Instant::now();
            let mut roots = forks::Registry::new();
            let mut queue = AgentQueue::new(LIVE_SLOTS);
            let old = roots.reserve(0, now).unwrap();
            let ids = Arc::<[u32]>::from([7, 8, 9]);
            let prompt = Arc::downgrade(&ids);
            roots.ready(old.root, ids).unwrap();
            roots.finish_parent(old.root, true, now);
            queue.pin_completed(0);
            let handle = old.handle.as_str();
            for _ in 0..2 {
                let child = roots.fork(handle, None, now).unwrap();
                queue.admit_with_priority(Priority::Background, Some(child));
            }
            let active = queue.take_live(3).unwrap().unwrap();
            let point = active.point().to_owned();
            queue.admit(None);
            assert!(queue.take_live(1).unwrap().is_none());
            assert!(queue.is_full() && roots.admitted(&active));
            let available = AtomicBool::new(true);
            let pool = Pool {
                pending: &Mutex::new(AgentQueue::new(LIVE_SLOTS)),
                condition: &Condvar::new(),
                drain_timeout: worker.options().drain_timeout,
                stream_prefill: worker.options().qwen4
                    && worker.ready().find("live_fresh_turns_v1").ok().flatten()
                        == Some(&Json::Bool(true))
                    && std::env::var_os("TOKSPUR_STREAMING_PREFILL").as_deref()
                        == Some(std::ffi::OsStr::new("1")),
                bank_bytes: worker.live_bank_bytes(),
                worker: Mutex::new(&mut worker),
                gate: Gate {
                    schedule: Mutex::new(Schedule::default()),
                    changed: Condvar::new(),
                    available: &available,
                },
            };
            let mut stats = Stats::default();
            let mut lane = Lane {
                pool: &pool,
                slot: 1,
                priority: Priority::Foreground,
                fork_bound: false,
                stats: &mut stats,
                owner: None,
            };
            let deadline = now + Duration::from_secs(5);
            let result = std::thread::scope(|scope| {
                lane.execute(Kind::Plan, deadline, &|| false, |worker| {
                    let (registered, ready) = std::sync::mpsc::sync_channel(1);
                    let gate = &pool.gate;
                    scope.spawn(move || {
                        let signal = std::sync::Once::new();
                        let probe = || {
                            signal.call_once(|| registered.send(()).unwrap());
                            false
                        };
                        assert!(matches!(
                            gate.acquire(3, BG, deadline, &probe),
                            Err(WorkerError::Refused(_))
                        ));
                    });
                    ready.recv_timeout(Duration::from_secs(3)).unwrap();
                    let query = Json::new_object([
                        ("live_prefill_plan", Json::Array(vec![Json::integer(1)])),
                        ("retain_live_prompt", Json::Bool(false)),
                    ]);
                    worker.plan_live_prefill(&query, deadline)
                })
            });
            if pressure {
                assert!(matches!(result, Err(WorkerError::HostMemoryPressure)));
            } else {
                assert!(matches!(result, Err(WorkerError::CommandInvalidated(_))));
            }
            assert!(!available.load(Ordering::SeqCst));
            assert!(!lock(&pool.worker).alive());
            let schedule = lock(&pool.gate.schedule);
            assert!(!schedule.busy && schedule.waiting.iter().all(Option::is_none));
            drop(schedule);
            queue.finish_live(1);
            retire_worker(&mut queue, &mut roots);
            let mut jobs = queue.failed_live_jobs();
            assert_eq!(jobs.len(), 1);
            let pending = jobs.pop().unwrap().unwrap();
            assert!(!roots.admitted(&active) && !roots.admitted(&pending));
            assert!(!queue.is_idle() && !roots.pinned(0));
            queue.finish_live(3);
            assert!(queue.is_idle());
            let new = roots.reserve(0, now).unwrap();
            assert_ne!(old.root.epoch, new.root.epoch);
            roots.ready(new.root, Arc::from([7, 8, 9])).unwrap();
            let current = roots.fork(new.handle.as_str(), None, now).unwrap();
            assert_eq!(
                roots.candidate(handle, None, now),
                Err(forks::Error::NotFound)
            );
            assert_eq!(
                roots.candidate(new.handle.as_str(), Some(&point), now),
                Err(forks::Error::Conflict)
            );
            roots.finish_child(active, now);
            roots.finish_child(pending, now);
            roots.finish_parent(old.root, false, now);
            assert!(!roots.released(old.root) && roots.admitted(&current));
            assert!(prompt.upgrade().is_none());
            roots.finish_child(current, now);
        }
    }

    #[test]
    fn v2_packets_distinguish_compute_cleanup_and_pure_publication() {
        let request = |n, pending, remaining, abort| {
            Json::new_object([
                ("generate", Json::integer(n)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("pending", Json::integer(pending)),
                        ("remaining_compute", Json::integer(remaining)),
                        ("abort", Json::Bool(abort)),
                    ]),
                ),
            ])
        };
        assert!(matches!(
            Kind::from_request(&request(0, 0, 32, true)),
            Ok(Kind::Abort)
        ));
        assert!(matches!(
            Kind::from_request(&request(0, 0, 32, false)),
            Ok(Kind::Prefill)
        ));
        assert!(matches!(
            Kind::from_request(&request(2, 3, 32, false)),
            Ok(Kind::Drain)
        ));
        for remaining in [0, 8] {
            assert!(matches!(
                Kind::from_request(&request(3, 3, remaining, false)),
                Ok(Kind::Drain)
            ));
        }
        for remaining in [9, 16] {
            assert!(matches!(
                Kind::from_request(&request(3, 3, remaining, false)),
                Ok(Kind::LatePublish)
            ));
        }
        assert_eq!(
            Packet::new(Priority::Background, Kind::LatePublish).kind,
            Kind::Drain
        );
        assert_eq!(
            Packet::new(Priority::Background, Kind::LateDecode).kind,
            Kind::Decode
        );
        assert!(matches!(
            Kind::from_request(&request(3, 3, 17, false)),
            Ok(Kind::Publish)
        ));
        assert_eq!(
            Packet::new(Priority::Background, Kind::Publish).kind,
            Kind::Drain
        );
        assert!(matches!(
            Kind::from_request(&request(4, 3, 32, false)),
            Ok(Kind::Decode)
        ));
        assert!(matches!(
            Kind::from_request(&request(1, 0, 32, false)),
            Ok(Kind::UnbufferedDecode)
        ));
        assert_eq!(
            Packet::new(Priority::Background, Kind::UnbufferedDecode).kind,
            Kind::Decode
        );
    }

    #[test]
    fn streamed_arrivals_repay_prefill_time_without_waiting_for_a_slow_reader() {
        let now = Instant::now();
        let prefill = Packet::with_rows(Priority::Foreground, Kind::Prefill, 65_536);
        let mut s = Schedule {
            decode_until: Some(now),
            ..Schedule::default()
        };
        s.register(0, FG, now);
        run(&mut s, now, 0, FG, 20);
        s.register(0, FG, now);
        s.register(1, prefill, now);
        run(&mut s, now, 1, prefill, 180);
        s.register(1, prefill, now);
        run(&mut s, now, 0, FG, 20);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(1));
        s.register(0, FG, now);
        run(&mut s, now + Duration::from_millis(30), 0, FG, 20);
        s.register(0, FG, now);
        assert_eq!(s.pick(now + Duration::from_millis(179)), Some(0));
        let completed = now + Duration::from_millis(180);
        assert_eq!(s.pick(completed), Some(1));
        s.waiting[0] = None;
        s.end(0, Priority::Foreground, completed);
        assert_eq!(s.pick(completed), Some(1));
    }

    #[test]
    fn srpt_completes_fewest_rows_left_and_grants_one_streaming_round_between_packets() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        // Four unrelated 2K prompts (3 chunks: 512, 512, 244 = 1268 rows) arrive together.
        for slot in 0..LIVE_SLOTS {
            s.register(slot, plan, now);
        }
        for slot in 0..LIVE_SLOTS {
            assert!(!run(&mut s, now, slot, plan, 1));
            s.set_plan(slot, 3, 1268);
            s.register(
                slot,
                Packet::with_rows(Priority::Foreground, Kind::Prefill, 1268),
                now,
            );
        }
        // Slot 0 runs packet 1 (leaving 756 < 1268), stays ahead across handoffs,
        // finishes prefill, and emits its first decode round before Slot 1 prefills.
        for &(pkts_left, rows_after) in &[(2usize, 756u64), (1, 244), (0, 0)] {
            let cur_rows = s.waiting[0].unwrap().packet.rows_left;
            let pkt = Packet::with_rows(Priority::Foreground, Kind::Prefill, cur_rows);
            assert!(!run(&mut s, now, 0, pkt, 35));
            s.advance_prefill(0, pkts_left, rows_after);
            // Active handoff[0] prevents Slots 1..3 (1268 rows) from stealing the GPU.
            assert_eq!(s.pick(now), None);
            if pkts_left > 0 {
                s.register(
                    0,
                    Packet::with_rows(Priority::Foreground, Kind::Prefill, rows_after),
                    now,
                );
            } else {
                s.register(0, UNBUFFERED, now);
            }
        }
        // Slot 0 emits its first token; now Slot 1 starts prefill, giving Slot 0
        // exactly one decode round after each of Slot 1's prefill packets.
        assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        s.register(0, FG, now);
        for &(pkts_left, rows_after) in &[(2usize, 756u64), (1, 244), (0, 0)] {
            let cur_rows = s.waiting[1].unwrap().packet.rows_left;
            let pkt = Packet::with_rows(Priority::Foreground, Kind::Prefill, cur_rows);
            assert!(!run(&mut s, now, 1, pkt, 35));
            s.advance_prefill(1, pkts_left, rows_after);
            if pkts_left > 0 {
                s.register(
                    1,
                    Packet::with_rows(Priority::Foreground, Kind::Prefill, rows_after),
                    now,
                );
            } else {
                s.register(1, UNBUFFERED, now);
            }
            // Streaming Slot 0 gets one round, then yields back to prefill (or Slot 1's first token).
            assert!(!run(&mut s, now, 0, FG, 20));
            s.register(0, FG, now);
            if pkts_left > 0 {
                assert_eq!(s.pick(now), Some(1));
            } else {
                assert!(!run(&mut s, now, 1, UNBUFFERED, 20));
                s.register(1, FG, now);
            }
        }
        // With Slots 0 and 1 both streaming, Slot 2 runs prefill packet 1 and THEN
        // both streaming clients each get one round before Slot 2's packet 2.
        let pkt2 = Packet::with_rows(Priority::Foreground, Kind::Prefill, 1268);
        assert!(!run(&mut s, now, 2, pkt2, 35));
        s.advance_prefill(2, 2, 756);
        s.register(
            2,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 756),
            now,
        );
        let first_stream = s.pick(now).unwrap();
        assert!(matches!(first_stream, 0 | 1));
        assert!(!run(&mut s, now, first_stream, FG, 20));
        s.register(first_stream, FG, now);
        let second_stream = 1 - first_stream;
        assert!(!run(&mut s, now, second_stream, FG, 20));
        s.register(second_stream, FG, now);
        assert_eq!(s.pick(now), Some(2));
    }

    #[test]
    fn live_edit_with_few_rows_left_preempts_long_cold_prefill_at_packet_boundary() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let plan_json = Json::new_object([
            (
                "chunks",
                Json::Array(vec![Json::integer(25_600), Json::integer(80)]),
            ),
            ("restored", Json::integer(25_600)),
        ]);
        let (chunks, total) = planned_prefill_chunks(&plan_json).unwrap();
        assert_eq!(
            (chunks.into_iter().collect::<Vec<_>>(), total),
            (vec![0, 80], 80)
        );

        // Slot 0 is mid-prefill on a cold 26K prompt (20,000 rows left).
        s.set_plan(0, 10, 20_000);
        s.register(
            0,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 20_000),
            now,
        );
        // Slot 1 arrives with a live-edited 26K prompt (only 80 rows left!).
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        s.register(1, plan, now);
        assert!(!run(&mut s, now, 1, plan, 1));
        s.set_plan(1, 2, 80);
        // Slot 0 cannot jump in during Slot 1's handoff because 80 < 20_000.
        assert_eq!(s.pick(now), None);
        s.register(
            1,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 80),
            now,
        );
        assert!(!run(
            &mut s,
            now,
            1,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 80),
            3
        ));
        s.advance_prefill(1, 1, 80);
        assert_eq!(s.pick(now), None);
        s.register(
            1,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 80),
            now,
        );
        assert!(!run(
            &mut s,
            now,
            1,
            Packet::with_rows(Priority::Foreground, Kind::Prefill, 80),
            12
        ));
        s.advance_prefill(1, 0, 0);
        assert_eq!(s.pick(now), None);
        s.register(1, UNBUFFERED, now);
        assert!(!run(&mut s, now, 1, UNBUFFERED, 20));
        s.register(1, FG, now);
        // Now Slot 0 resumes its long prefill, giving Slot 1 one round after each packet.
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn waiting_siblings_drain_child_plans_together_and_enter_suffix_on_first_publish() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let plan = Packet::new(Priority::Background, Kind::ChildPlan);
        let stage1 = Packet::new(Priority::Background, Kind::SuffixStage(1));
        for slot in [1, 2, 3] {
            s.register(slot, plan, now);
        }
        // A single 32 ms foreground round earns 32 ms, which already satisfies the
        // sibling cohort threshold (30 ms = (4 * 15 ms) / 2) for SuffixStage(1) too!
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 32));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);

        // All three siblings drain their zero-GPU ChildPlans in one Publish window
        // without consuming fresh_fg or letting Publish close the turn prematurely.
        for slot in [1, 2, 3] {
            assert_eq!(s.pick(now), Some(slot));
            let grant = s.grant(slot, plan, now);
            assert!(grant.charged);
            s.suffix_handoff[slot] = Some(now + HANDOFF);
            s.complete(slot, plan, grant.charged, Duration::from_micros(100), now);
            assert!(s.fresh_fg);
        }
        // Even before slot 1 registers SuffixStage(1), Publish waits on the brief
        // suffix_handoff rather than wasting the publication opportunity.
        assert_eq!(s.pick(now), None);
        for slot in [1, 2, 3] {
            s.register(slot, stage1, now);
        }
        // Immediately on that very same Publish turn, the first sibling runs SuffixStage(1)!
        assert!(run(&mut s, now, 1, stage1, 14));
        assert!(!s.fresh_fg);
        // Then Publish completes cleanly to flush the committed foreground tokens.
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
    }

    #[test]
    fn a_plan_handoff_holds_child_decode_until_stage_one_or_expiry() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let child = Packet::new(Priority::Background, Kind::ChildDecode);
        let plan = Packet::new(Priority::Background, Kind::ChildPlan);
        s.register(1, child, now);
        for _ in 0..13 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        s.register(2, plan, now);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(2));
        let grant = s.grant(2, plan, now);
        s.suffix_handoff[2] = Some(now + HANDOFF);
        s.complete(2, plan, grant.charged, Duration::from_micros(100), now);
        assert_eq!(s.balance, 259_600_000);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(1));
        s.register(
            2,
            Packet::new(Priority::Background, Kind::SuffixStage(1)),
            now,
        );
        assert_eq!(s.pick(now), Some(2));
    }

    #[test]
    fn overlapping_plans_keep_each_handoff_when_one_child_cancels() {
        let now = Instant::now();
        let later = now + Duration::from_secs(10);
        let plan = Packet::new(Priority::Background, Kind::ChildPlan);
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(1));
        let child = Packet::with_decode(Priority::Background, Kind::ChildDecode, true);
        let request = Json::new_object([("generate", Json::integer(1))]);
        for max_unrelated_lanes in [2, 4] {
            let mut s = Schedule {
                policy: GroupPolicy {
                    max_unrelated_lanes,
                    max_fork_lanes: 2,
                },
                ..Schedule::default()
            };
            s.register_decode(3, child, request.clone(), now, later);
            // Earn enough credit to group two decodes once both handoffs have cleared.
            for _ in 0..25 {
                s.register(0, UNBUFFERED, now);
                assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
            }
            s.register(1, plan, now);
            s.register(2, plan, now);
            s.register(0, PUBLISH, now);
            let mut t = now;
            let cost = Duration::from_micros(100);
            for slot in [1, 2] {
                assert_eq!(s.pick(t), Some(slot));
                let grant = s.grant(slot, plan, t);
                t += cost;
                s.suffix_handoff[slot] = Some(t + HANDOFF);
                s.complete(slot, plan, grant.charged, cost, t);
            }

            let available = AtomicBool::new(true);
            let gate = Gate {
                schedule: Mutex::new(s),
                changed: Condvar::new(),
                available: &available,
            };
            assert!(matches!(
                gate.acquire(2, stage, later, &|| true),
                Err(WorkerError::Cancelled(_))
            ));
            let mut s = lock(&gate.schedule);
            assert_eq!(s.pick_action(t), None);
            s.end(2, Priority::Background, t);
            assert_eq!(s.pick_action(t), None);
            let expires = now + cost + HANDOFF;
            assert_eq!(gate.wait_duration(&s, t, later), expires - t);
            s.register_decode(2, BG, request.clone(), t, later);
            assert_eq!(s.pick_action(t), Some(Picked::Solo(2)));
            assert_eq!(s.pick_action(expires), Some(Picked::Group(vec![3, 2])));
        }
    }

    #[test]
    fn overlapping_plans_run_ready_stages_before_the_other_handoff_expires() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let plan = Packet::new(Priority::Background, Kind::ChildPlan);
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(1));
        s.register(3, Packet::new(Priority::Background, Kind::ChildDecode), now);
        for slot in [1, 2] {
            s.register(slot, plan, now);
            assert_eq!(s.pick(now), Some(slot));
            let grant = s.grant(slot, plan, now);
            s.suffix_handoff[slot] = Some(now + HANDOFF);
            s.complete(slot, plan, grant.charged, Duration::from_micros(100), now);
        }
        assert_eq!(s.pick(now), None);
        s.register(1, stage, now);
        assert!(!run(&mut s, now, 1, stage, 13));
        s.suffix_owner = Some(1);
        s.register(2, stage, now);
        assert_eq!(s.pick(now), None);
        s.register(
            1,
            Packet::new(Priority::Background, Kind::SuffixStage(2)),
            now,
        );
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn a_background_group_cannot_spend_credit_on_a_held_child() {
        let now = Instant::now();
        let later = now + Duration::from_secs(10);
        let request = Json::new_object([("generate", Json::integer(1))]);
        let child = Packet::with_decode(Priority::Background, Kind::ChildDecode, true);
        for max_unrelated_lanes in [2, 4] {
            let mut s = Schedule {
                policy: GroupPolicy {
                    max_unrelated_lanes,
                    max_fork_lanes: 2,
                },
                ..Schedule::default()
            };
            s.register_decode(1, child, request.clone(), now, later);
            for _ in 0..25 {
                s.register(0, UNBUFFERED, now);
                assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
            }
            s.claiming_child_startup[2] = true;
            s.child_active[2] = true;
            // A stalled claim must leave the existing child runnable if the foreground goes quiet.
            assert_eq!(s.pick_action(now + HANDOFF), Some(Picked::Solo(1)));
            s.register_decode(3, BG, request.clone(), now, later);
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
            s.register(0, PUBLISH, now);
            assert_eq!(s.pick_action(now), Some(Picked::Solo(3)));
            s.end(2, Priority::Background, now);
            assert_eq!(s.pick_action(now), Some(Picked::Group(vec![1, 3])));
        }
    }

    #[test]
    fn unopposed_siblings_finish_suffix_and_first_output_before_peer_child_decode() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let child_decode = Packet::new(Priority::Background, Kind::ChildDecode);
        let stage1 = Packet::new(Priority::Background, Kind::SuffixStage(1));
        let stage2 = Packet::new(Priority::Background, Kind::SuffixStage(2));
        let finish = Packet::new(Priority::Background, Kind::SuffixFinish);
        let start = Packet::new(Priority::Background, Kind::ChildStart);

        // Slot 1 already emitted its first output and wants ChildDecode, while Slot 2
        // is starting its suffix with no foreground active (fg == 0).
        s.register(1, child_decode, now);
        s.register(2, stage1, now);
        assert!(!run(&mut s, now, 2, stage1, 13));
        s.suffix_owner = Some(2);
        // During Slot 2's micro-handoff between stage 1 and stage 2, Slot 1's ChildDecode
        // must not preempt Slot 2 and force two QSA tail exchanges.
        assert_eq!(s.pick(now), None);
        s.register(2, stage2, now);
        assert!(!run(&mut s, now, 2, stage2, 13));
        s.register(2, finish, now);
        assert!(!run(&mut s, now, 2, finish, 13));
        s.suffix_owner = None;
        assert_eq!(s.pick(now), None);
        s.register(2, start, now);
        assert!(!run(&mut s, now, 2, start, 18));
        s.register(2, child_decode, now);

        // Once Slot 2 has emitted its first output, both siblings rotate fairly,
        // and any foreground arrival immediately preempts even an active suffix_handoff.
        assert_eq!(s.pick(now), Some(1));
        s.suffix_handoff[2] = Some(now + HANDOFF);
        s.register(0, FG, now);
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn paused_suffix_keeps_foreground_decodes_solo_until_release() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(10);
        let request = Json::new_object([("generate", Json::integer(1))]);
        for kind in [
            Kind::Decode,
            Kind::UnbufferedDecode,
            Kind::LateDecode,
            Kind::Tail,
        ] {
            let mut s = Schedule {
                policy: GroupPolicy {
                    max_unrelated_lanes: 4,
                    max_fork_lanes: 2,
                },
                suffix_owner: Some(2),
                ..Schedule::default()
            };
            let packet = Packet::with_decode(Priority::Foreground, kind, false);
            for slot in [0, 1] {
                s.register_decode(slot, packet, request.clone(), now, deadline);
            }
            assert_eq!(s.pick_action(now), Some(Picked::Solo(0)));
            run(&mut s, now, 0, packet, 20);
            s.register_decode(0, packet, request.clone(), now, deadline);
            assert_eq!(s.pick_action(now), Some(Picked::Solo(1)));
            s.suffix_owner = None;
            assert_eq!(s.pick_action(now), Some(Picked::Group(vec![1, 0])));
        }
    }

    #[test]
    fn decoders_yield_to_pending_packets_across_the_slot_wrap() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(10);
        let request = Json::new_object([("generate", Json::integer(1))]);
        for (decode, kind) in [
            (FG, Kind::Drain),
            (FG, Kind::Publish),
            (FG, Kind::LatePublish),
            (BG, Kind::Plan),
            (BG, Kind::Prefill),
            (BG, Kind::Drain),
        ] {
            for limit in [0, 2] {
                let mut s = Schedule {
                    policy: GroupPolicy {
                        max_unrelated_lanes: limit,
                        max_fork_lanes: limit,
                    },
                    next_bg: 3,
                    next_fg: 3,
                    ..Schedule::default()
                };
                let packet = Packet::new(decode.priority, kind);
                s.register(1, packet, now);
                for slot in [2, 3] {
                    s.register_decode(slot, decode, request.clone(), now, deadline);
                }
                if limit == 0 {
                    assert_eq!(s.pick_action(now), Some(Picked::Solo(3)));
                    run(&mut s, now, 3, decode, 20);
                } else {
                    assert_eq!(s.pick_action(now), Some(Picked::Group(vec![3, 2])));
                    let grant = s.grant_group(&[3, 2], 2, now);
                    s.complete_group(&grant, &[true, true], Duration::from_millis(20), now);
                    s.register_decode(2, decode, request.clone(), now, deadline);
                }
                s.register_decode(3, decode, request.clone(), now, deadline);
                assert_eq!(s.pick_action(now), Some(Picked::Solo(1)), "{kind:?}");
                run(&mut s, now, 1, packet, 10);
                let next = if limit == 0 {
                    Picked::Solo(2)
                } else {
                    Picked::Group(vec![2, 3])
                };
                assert_eq!(s.pick_action(now), Some(next));
            }
        }
    }

    #[test]
    fn fresh_turns_never_become_a_child_or_start_generation() {
        let mut stats = Stats::default();
        for _ in 0..10 {
            stats.submitted(Kind::FreshStage);
            assert_eq!(stats.suffix_stages, 0);
            assert!(!stats.may_have_generation());
        }
        let packet = Packet::new(Priority::Foreground, Kind::FreshStage);
        assert_eq!(packet.kind, Kind::Prefill);
        assert!(!packet.is_plan);
        assert!(!packet.kind.starts_child());
        assert!(!Kind::FreshStage.output());
    }

    #[test]
    fn only_independent_turns_allow_the_other_owners_to_group() {
        let now = Instant::now();
        let mut s = Schedule {
            policy: GroupPolicy {
                max_unrelated_lanes: 2,
                max_fork_lanes: 2,
            },
            suffix_owner: Some(3),
            ..Schedule::default()
        };
        for slot in 0..2 {
            s.register_decode(
                slot,
                Packet::with_decode(Priority::Foreground, Kind::Decode, false),
                Json::new_object([("generate", Json::integer(1))]),
                now,
                now + Duration::from_secs(5),
            );
        }
        assert_eq!(s.pick_action(now), Some(Picked::Solo(0)));
        s.fresh_owner = Some(2);
        assert_eq!(s.pick_action(now), Some(Picked::Solo(0)));
        s.fresh_owner = Some(3);
        assert_eq!(s.pick_action(now), Some(Picked::Group(vec![0, 1])));
        assert!(!s.runnable(0, Kind::Prefill));
        assert!(s.runnable(3, Kind::Abort));
        s.suffix_owner = None;
        s.fresh_owner = None;
        assert!(s.runnable(0, Kind::Prefill));
    }

    #[test]
    fn grouped_foreground_tiers_coalesce_briefly_and_expire_slow_readers_once() {
        let now = Instant::now();
        let later = now + Duration::from_secs(10);
        let dummy = Json::new_object([("generate", Json::integer(1))]);
        let fg_pkt = Packet::with_decode(Priority::Foreground, Kind::Decode, false);

        // With two unrelated lanes the four active foreground slots rotate in pairs.
        let mut qwen = Schedule {
            policy: GroupPolicy {
                max_unrelated_lanes: 2,
                max_fork_lanes: 2,
            },
            ..Schedule::default()
        };
        for slot in 0..LIVE_SLOTS {
            qwen.register_decode(slot, fg_pkt, dummy.clone(), now, later);
        }
        assert_eq!(qwen.pick_action(now), Some(Picked::Group(vec![0, 1])));
        let g0 = qwen.grant_group(&[0, 1], 1, now);
        qwen.complete_group(&g0, &[true, true], Duration::from_millis(26), now);
        assert_eq!(qwen.pick_action(now), Some(Picked::Group(vec![2, 3])));
        let g1 = qwen.grant_group(&[2, 3], 2, now);
        qwen.complete_group(&g1, &[true, false], Duration::from_millis(26), now);

        // Slot 0 registers while Slot 1 is still in its 1.5 ms decode_handoff -> coalesces!
        qwen.register_decode(0, fg_pkt, dummy.clone(), now, later);
        assert_eq!(qwen.pick_action(now), None);
        // If Slot 1 is a slow reader and exceeds GROUP_COALESCE, Slot 0 runs solo immediately
        // and does not wait again on subsequent rounds while Slot 1 remains stalled.
        let expired = now + GROUP_COALESCE;
        assert_eq!(qwen.pick_action(expired), Some(Picked::Solo(0)));
        let solo = qwen.grant(0, fg_pkt, expired);
        qwen.arm_decode_handoff(0, Priority::Foreground, false, expired);
        qwen.complete(0, fg_pkt, solo.charged, Duration::from_millis(19), expired);
        // Slot 2 is still in decode_handoff? No, Slot 2's handoff from `now` also expired at `expired`,
        // and Slot 3 finished (`still = false`), so Slot 0 runs solo with zero wait!
        qwen.register_decode(0, fg_pkt, dummy.clone(), expired, later);
        assert_eq!(qwen.pick_action(expired), Some(Picked::Solo(0)));

        // Flash-Next policy (max_unrelated_lanes = 4): 4 unrelated slots fuse as [0, 1, 2, 3].
        let mut flash = Schedule {
            policy: GroupPolicy {
                max_unrelated_lanes: 4,
                max_fork_lanes: 2,
            },
            ..Schedule::default()
        };
        for slot in 0..LIVE_SLOTS {
            flash.register_decode(slot, fg_pkt, dummy.clone(), now, later);
        }
        assert_eq!(
            flash.pick_action(now),
            Some(Picked::Group(vec![0, 1, 2, 3]))
        );
    }

    #[test]
    fn fork_siblings_group_in_pairs_when_unopposed_and_respect_foreground_credit() {
        let now = Instant::now();
        let later = now + Duration::from_secs(10);
        let dummy = Json::new_object([("generate", Json::integer(1))]);
        let sib_pkt = Packet::with_decode(Priority::Background, Kind::ChildDecode, true);

        let mut s = Schedule {
            policy: GroupPolicy {
                max_unrelated_lanes: 4,
                max_fork_lanes: 2,
            },
            next_bg: 1,
            ..Schedule::default()
        };
        for slot in 1..LIVE_SLOTS {
            s.register_decode(slot, sib_pkt, dummy.clone(), now, later);
        }
        // Unopposed (fg == 0): 3 fork-bound siblings rotate fairly in 2-lane pairs [1, 2] -> [3, 1] -> [2, 3].
        for expected in [[1, 2], [3, 1], [2, 3]] {
            assert_eq!(s.pick_action(now), Some(Picked::Group(expected.to_vec())));
            let g = s.grant_group(&expected, expected[0], now);
            assert!(g.members.iter().all(|m| !m.charged && m.packet.fork_bound));
            s.complete_group(&g, &[true, true], Duration::from_millis(28), now);
            for &sl in &expected {
                s.register_decode(sl, sib_pkt, dummy.clone(), now, later);
            }
        }

        // With 1 active foreground at Publish: 1 quantum of credit runs 1 solo sibling;
        // 2 quanta of credit group 2 siblings together without extra foreground debt.
        s.last_fg_ns = 20_000_000;
        s.last_bg_ns = [0, 20_000_000, 20_000_000, 20_000_000];
        s.balance = FG_PER_BG * 20_000_000;
        s.fresh_fg = true;
        s.next_bg = 1;
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick_action(now), Some(Picked::Solo(1)));
        s.balance = 2 * FG_PER_BG * 20_000_000;
        assert_eq!(s.pick_action(now), Some(Picked::Group(vec![1, 2])));
        let g = s.grant_group(&[1, 2], 1, now);
        assert!(g.members.iter().all(|m| m.charged));
        s.complete_group(&g, &[true, true], Duration::from_millis(26), now);
        assert_eq!(s.balance, (480_000_000 - 12 * 26_000_000));
        assert!(!s.fresh_fg);
        // Publish drains immediately afterwards.
        assert_eq!(s.pick_action(now), Some(Picked::Solo(0)));
    }

    #[test]
    fn third_unstarted_sibling_retains_cohort_threshold_across_suffix_stages_and_late_publish() {
        let now = Instant::now();
        let mut s = Schedule {
            last_fg_ns: 20_000_000,
            ..Schedule::default()
        };
        // Two siblings (slots 1 and 2) have already started and entered ChildDecode / decode_handoff.
        let start_pkt = Packet::new(Priority::Background, Kind::ChildStart);
        s.register(1, start_pkt, now);
        let _ = s.grant(1, start_pkt, now);
        s.complete(1, start_pkt, true, Duration::from_millis(20), now);
        s.register(2, start_pkt, now);
        let _ = s.grant(2, start_pkt, now);
        s.complete(2, start_pkt, true, Duration::from_millis(20), now);
        assert!(s.child_started[1] && s.child_started[2] && !s.child_started[3]);

        // Even while slots 1 and 2 are temporarily absent from waiting (in decode_handoff),
        // slot 3's SuffixStage(1..5) and SuffixFinish retain the half-cost sibling_cohort threshold
        // on Publish, and ChildStart is recognised as last_child_start on both Publish and LatePublish.
        for kind in [Kind::SuffixStage(1), Kind::SuffixFinish] {
            let half_cost = (FG_PER_START * 15_000_000) / 2;
            s.balance = half_cost;
            s.fresh_fg = true;
            s.register(3, Packet::new(Priority::Background, kind), now);
            s.register(0, PUBLISH, now);
            assert_eq!(s.pick(now), Some(3));
            let _ = s.grant(3, Packet::new(Priority::Background, kind), now);
            s.complete(
                3,
                Packet::new(Priority::Background, kind),
                true,
                Duration::from_millis(4),
                now,
            );
            s.waiting[0] = None;
        }
        let half_start = (FG_PER_START * 20_000_000) / 2;
        s.balance = half_start;
        s.fresh_fg = true;
        s.register(3, start_pkt, now);
        s.register(0, Packet::new(Priority::Foreground, Kind::LatePublish), now);
        assert!(s.last_child_start(3, Kind::ChildStart));
        assert_eq!(s.pick(now), Some(3));
        let _ = s.grant(3, start_pkt, now);
        s.complete(3, start_pkt, true, Duration::from_millis(4), now);
        s.waiting[0] = None;
        assert!(s.child_started[3]);
    }

    #[test]
    fn simultaneous_background_long_prefill_yields_to_claiming_or_coalescing_foreground() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let bg_prefill = Packet::with_rows(Priority::Background, Kind::Prefill, 2290);
        s.register(1, bg_prefill, now);

        // Within GROUP_COALESCE (1.5 ms), an unopposed long background prefill holds briefly
        // so a simultaneously arriving foreground request does not suffer priority inversion.
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + GROUP_COALESCE), Some(1));

        // If a foreground slot has claimed its job from AgentQueue and is still tokenising,
        // claiming_foreground keeps fg >= 1 even beyond HANDOFF until its Plan packet registers.
        s.claiming_foreground[0] = true;
        assert_eq!(s.foregrounds(now + Duration::from_millis(10)), 1);
        assert_eq!(s.pick(now + Duration::from_millis(10)), None);

        let fg_plan = Packet::with_rows(Priority::Foreground, Kind::Plan, 0);
        s.register(0, fg_plan, now + Duration::from_millis(10));
        assert!(!s.claiming_foreground[0]);
        assert_eq!(s.pick(now + Duration::from_millis(10)), Some(0));
    }

    #[test]
    fn paused_sibling_suffix_preserves_credit_and_blocks_peer_child_decode_until_all_start() {
        let now = Instant::now();
        let mut s = Schedule {
            suffix_owner: Some(2),
            ..Schedule::default()
        };
        // Slot 1 already published its first token on SuffixFinish and registered ChildDecode,
        // Slot 2 owns suffix scratch between stages (temporarily absent from waiting),
        // and Slot 3 is waiting on SuffixStage(1) behind Slot 2's scratch ownership.
        s.published_first_content(1, now);
        assert!(s.first_content_published[1]);
        s.register(1, Packet::new(Priority::Background, Kind::ChildDecode), now);
        s.register(
            3,
            Packet::new(Priority::Background, Kind::SuffixStage(1)),
            now,
        );

        // Foreground Decode rounds earn and retain credit across Slot 2's inter-stage gap,
        // while Slot 1's ChildDecode cannot steal a 12x grant before Slots 2 and 3 finish starting.
        for _ in 0..2 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
        }
        assert!(s.fresh_fg);
        assert_eq!(s.balance, 40_000_000);
        assert_eq!(s.background_work(now), None);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));

        // As soon as Slot 2 queues its next SuffixStage, it consumes the retained cohort credit.
        let stage2 = Packet::new(Priority::Background, Kind::SuffixStage(2));
        s.register(2, stage2, now);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(2));
    }

    #[test]
    fn claiming_child_retains_parent_credit_and_active_last_sibling_suffix_uses_late_publish() {
        let now = Instant::now();
        let mut s = Schedule::default();
        // Three fork children claimed from AgentQueue preserve foreground Packet-0 credit
        // and keep the 3-sibling cohort half-cost threshold active across ChildPlan -> SuffixStage(1).
        for sl in [1, 2, 3] {
            s.claiming_child_startup[sl] = true;
            s.child_active[sl] = true;
        }
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 31));
        assert!(s.fresh_fg);
        assert_eq!(s.balance, 31_000_000);
        s.claiming_child_startup = [false; LIVE_SLOTS];
        // Even while slots 2 and 3 are in user-space between ChildPlan and SuffixStage(1),
        // slot 1's SuffixStage(1) retains the 3-sibling cohort threshold (30 ms <= 31 ms).
        s.register(
            1,
            Packet::new(Priority::Background, Kind::SuffixStage(1)),
            now,
        );
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));

        // Once two siblings have started (slots 1 and 2) and slot 3 already owns suffix scratch,
        // LateDecode / LatePublish allows slot 3 to finish its active suffix before the protected tail,
        // while a non-owner replacement remains rejected.
        s.waiting[1] = None;
        let decode_pkt = Packet::new(Priority::Background, Kind::ChildDecode);
        s.register(1, decode_pkt, now);
        s.register(2, decode_pkt, now);
        s.suffix_owner = Some(3);
        s.register(
            3,
            Packet::new(Priority::Background, Kind::SuffixFinish),
            now,
        );
        let late_dec = Packet::new(Priority::Foreground, Kind::LateDecode);
        for _ in 0..2 {
            s.register(0, late_dec, now);
            assert!(!run(&mut s, now, 0, late_dec, 20));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::LatePublish));
        s.suffix_owner = None;
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::LatePublish));
    }

    #[test]
    fn selection_excludes_nested_drain_and_bind() {
        let mut stats = Stats::default();
        stats.record_selection(Duration::from_nanos(100), 20, 30);
        stats.record_selection(Duration::from_nanos(10), 0, 0);
        assert_eq!(
            (stats.select_ns, stats.drain_ns, stats.bind_ns),
            (60, 20, 30)
        );
    }

    #[test]
    fn unique_group_command_counters_charge_wire_first_and_time_actual_followers() {
        let queued = Instant::now();
        let started = queued + Duration::from_micros(5);
        let command_end = started + Duration::from_millis(12);
        let mut schedule = Schedule::default();
        let packet = Packet::with_decode(Priority::Foreground, Kind::Decode, false);
        let slots = [2, 0, 1];
        for slot in slots {
            schedule.register_decode(
                slot,
                packet,
                Json::Null,
                queued,
                queued + Duration::from_secs(1),
            );
        }
        let grant = schedule.grant_group(&slots, 0, started);
        let mut stats = slots.map(|_| Stats::default());
        for m in &grant.members {
            let reply = tokspur_wire::worker::LiveGroupReply {
                slot: m.slot,
                events: Vec::new(),
                done: Json::integer(m.slot as u64),
            };
            let outcome = grant.outcome(m, started, 12_000_000, Some(command_end), Ok(reply));
            let woke = command_end + Duration::from_micros(50);
            let (_, done) = stats[m.slot]
                .record_group_outcome(Kind::Decode, outcome, woke)
                .unwrap();
            assert_eq!(done.unsigned_integer().unwrap(), m.slot as u64);
        }
        assert_eq!(stats.each_ref().map(|s| s.group_leader_commands), [0, 0, 1]);
        assert_eq!(
            stats.each_ref().map(|s| s.group_leader_command_ns),
            [0, 0, 12_000_000]
        );
        assert_eq!(
            stats.each_ref().map(|s| s.group_follower_packets),
            [0, 1, 1]
        );
        assert_eq!(
            stats.each_ref().map(|s| s.group_follower_wait_ns),
            [0, 5_000, 5_000]
        );
        assert_eq!(
            stats.each_ref().map(|s| s.group_follower_wakeup_ns),
            [0, 50_000, 50_000]
        );
        for s in stats {
            assert_eq!(s.group_member_packets, 1);
            assert_eq!(s.group_member_size_sum, 3);
            assert_eq!(s.output_command_ns, 12_000_000);
        }
    }
}

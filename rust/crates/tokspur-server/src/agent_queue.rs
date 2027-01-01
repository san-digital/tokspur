//! One worker owns the GPU. An admitted agent retains its place in the
//! memory budget while it runs, including the instant it yields the worker.
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokspur_wire::mtp_wire::live_edit_cut;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Priority {
    #[default]
    Foreground,
    Background,
}

pub(crate) const LIVE_SLOTS: usize = 4;
pub(crate) const STREAM_LANES: usize = 2;

// Routing is a hint. Only the native worker can validate a repeat image.
// Never include prompt IDs or document keys in Debug or telemetry.
pub(crate) struct LiveRoute {
    ids: Vec<u32>,
    document: Option<[u8; 32]>,
    wait_until: Instant,
    delivered: AtomicBool,
}

impl LiveRoute {
    pub(crate) fn new(
        ids: Vec<u32>,
        document: Option<[u8; 32]>,
        enqueued: Instant,
        deadline: Instant,
    ) -> Self {
        Self {
            ids,
            document,
            wait_until: deadline.min(enqueued + Duration::from_millis(5)),
            delivered: AtomicBool::new(false),
        }
    }

    pub(crate) fn ids(&self) -> &[u32] {
        &self.ids
    }

    // The final socket write succeeded. The job still owns its lane until
    // finish_live, even if the client sends the next request immediately.
    pub(crate) fn delivered(&self) {
        self.delivered.store(true, Ordering::Release);
    }

    fn edit_page(&self) -> Option<&[u32]> {
        let cut = live_edit_cut(self.ids.len())?;
        // A slot's own edit point can span more than one shared packet.
        Some(&self.ids[..cut])
    }

    fn same_document(&self, other: &Self) -> bool {
        self.document.is_some() && self.document == other.document
    }

    fn same_layout(&self, other: &Self) -> bool {
        self.same_document(other)
            && self.edit_page().map(<[u32]>::len) == other.edit_page().map(<[u32]>::len)
    }
}

struct LiveOwner {
    route: Arc<LiveRoute>,
    priority: Priority,
    claimed: u64,
    last_used: u64,
    published: bool,
}

pub(crate) struct AgentQueue<T> {
    ready: VecDeque<T>,
    background: VecDeque<T>,
    agents: usize,
    // Ordinary serving queues this many requests behind the running one.
    waiting: usize,
    running: usize,
    running_priority: Priority,
    // A private GPU slot stays assigned across every parser, SSE and
    // dispatch boundary. It never enters the legacy cooperative wave.
    live: [Option<Priority>; LIVE_SLOTS],
    live_slots: usize,
    earlier_slots: usize,
    // Completed parents retain a physical bank until the matching native
    // release has drained. Active parents already count as running jobs.
    pinned: [bool; LIVE_SLOTS],
    route: fn(&T) -> Option<&Arc<LiveRoute>>,
    owners: [Option<LiveOwner>; LIVE_SLOTS],
    clock: u64,
}

impl<T> std::fmt::Debug for AgentQueue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentQueue")
            .field("queued", &(self.ready.len() + self.background.len()))
            .field("running", &self.in_flight())
            .finish_non_exhaustive()
    }
}

impl<T> AgentQueue<T> {
    pub(crate) fn new(agents: usize) -> Self {
        Self::with_routes(agents, |_| None)
    }

    pub(crate) fn streamed_arrivals() -> Self {
        Self {
            live_slots: STREAM_LANES,
            ..Self::new(8)
        }
    }

    pub(crate) fn with_routes(agents: usize, route: fn(&T) -> Option<&Arc<LiveRoute>>) -> Self {
        Self {
            ready: VecDeque::new(),
            background: VecDeque::new(),
            agents,
            waiting: 1,
            running: 0,
            running_priority: Priority::Foreground,
            live: [None; LIVE_SLOTS],
            live_slots: LIVE_SLOTS,
            earlier_slots: 0,
            pinned: [false; LIVE_SLOTS],
            route,
            owners: [const { None }; LIVE_SLOTS],
            clock: 0,
        }
    }

    // Cooperative serving sizes its queue from the agent count instead.
    pub(crate) fn with_waiting(mut self, waiting: usize) -> Self {
        self.waiting = waiting.max(1);
        self
    }

    pub(crate) fn waiting(&self) -> usize {
        if self.cooperative() {
            self.agents - 1
        } else {
            self.waiting
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ready.is_empty() && self.background.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.is_empty() && self.in_flight() == 0
    }

    pub(crate) fn cooperative(&self) -> bool {
        self.agents > 1
    }

    pub(crate) fn agents(&self) -> usize {
        self.agents
    }

    pub(crate) fn capacity(&self, live: bool) -> (usize, usize) {
        if live {
            (self.live_slots, self.agents - self.live_slots)
        } else {
            (1, self.waiting())
        }
    }

    fn in_flight(&self) -> usize {
        self.running + self.live.iter().flatten().count() + self.pinned_count()
    }

    fn pinned_count(&self) -> usize {
        self.pinned.iter().filter(|&&held| held).count()
    }

    pub(crate) fn is_full(&self) -> bool {
        let queued = self.ready.len() + self.background.len();
        if self.cooperative() {
            queued + self.in_flight() >= self.agents
        } else if self.waiting == 1 {
            // Keep the original single waiting slot for the bare server and explicit limit 1.
            queued != 0
        } else {
            // The first request claims the worker slot even before the generation thread takes it.
            queued + self.running > self.waiting
        }
    }

    // The reserve limits the background population, including the job
    // currently owned by the worker. A foreground job may use the last slot.
    pub(crate) fn is_full_for(&self, priority: Priority) -> bool {
        self.is_full()
            || (priority == Priority::Background
                && self.background_count() + self.pinned_count() >= self.agents.saturating_sub(1))
    }

    fn background_count(&self) -> usize {
        self.background.len()
            + if self.running_priority == Priority::Background {
                self.running
            } else {
                0
            }
            + self
                .live
                .iter()
                .filter(|p| **p == Some(Priority::Background))
                .count()
    }

    pub(crate) fn reclaimable_for(&self, priority: Priority) -> bool {
        self.pinned_count() != 0
            && (priority == Priority::Foreground
                || self.background_count() < self.agents.saturating_sub(1))
    }

    // The worker lost all retained banks. Running jobs still own their
    // slots until their threads have dropped the session and HTTP state.
    pub(crate) fn clear_live_pins(&mut self) {
        self.pinned.fill(false);
        self.owners = [const { None }; LIVE_SLOTS];
    }

    pub(crate) fn failed_live_jobs(&mut self) -> Vec<T> {
        self.ready
            .drain(..)
            .chain(self.background.drain(..))
            .collect()
    }

    pub(crate) fn pin_completed(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_none() && !self.pinned[slot]);
        self.owners[slot] = None;
        self.pinned[slot] = true;
    }

    pub(crate) fn unpin_completed(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_none() && self.pinned[slot]);
        self.pinned[slot] = false;
    }

    pub(crate) fn admit(&mut self, job: T) {
        debug_assert!(!self.is_full());
        self.ready.push_back(job);
    }

    pub(crate) fn admit_with_priority(&mut self, priority: Priority, job: T) {
        match priority {
            Priority::Foreground => self.admit(job),
            Priority::Background => {
                debug_assert!(!self.is_full_for(priority));
                self.background.push_back(job);
            }
        }
    }

    pub(crate) fn take(&mut self) -> Option<T> {
        debug_assert_eq!(self.in_flight(), 0);
        let job = if self.ready.is_empty() {
            self.running_priority = Priority::Background;
            self.background.pop_front()
        } else {
            self.running_priority = Priority::Foreground;
            self.ready.pop_front()
        };
        self.running = usize::from(job.is_some());
        job
    }

    // Only the newest claim at the highest priority steers edits. Earlier
    // questions remain exact candidates. Derive this from four hints so a
    // failed or released primary leaves the remaining owner usable.
    fn spare(&self, owner: &LiveOwner) -> bool {
        let rank = |o: &LiveOwner| (o.priority == Priority::Foreground, o.claimed);
        self.owners
            .iter()
            .flatten()
            .any(|other| owner.route.same_layout(&other.route) && rank(other) > rank(owner))
    }

    // The worker publishes one page at prefill, independently of HTTP completion.
    // A missing acknowledgement or a failed owner leaves no positive hint.
    pub(crate) fn record_live_page(&mut self, slot: usize, cut: Option<u64>) -> bool {
        let mut changed = false;
        for (index, owner) in self.owners.iter_mut().enumerate() {
            if let Some(o) = owner {
                let published = index == slot
                    && o.route
                        .edit_page()
                        .is_some_and(|page| page.len() <= 8192 && Some(page.len() as u64) == cut);
                changed |= o.published != published;
                o.published = published;
            }
        }
        changed
    }

    pub(crate) fn set_earlier_slots(&mut self, count: usize) {
        self.earlier_slots = count.min(self.live_slots);
    }

    // Reconsider only the priority FIFO head after each wake under the queue lock.
    pub(crate) fn live_choice(&self, now: Instant) -> (Option<usize>, Option<Duration>) {
        debug_assert!(self.agents >= self.live_slots);
        debug_assert_eq!(self.running, 0);
        let Some(job) = self.front() else {
            return (None, None);
        };
        let background = self.ready.is_empty();
        let route = (self.route)(job);
        // Multiline edits can change the document hint. Prefer an existing owner to a different document with the same prefix.
        let has_owner = route.is_some_and(|request| {
            self.owners
                .iter()
                .flatten()
                .any(|o| request.same_document(&o.route))
        });
        // Keep exact repeats when the shared page can feed an empty slot.
        let shared = self
            .owners
            .iter()
            .flatten()
            .find(|o| o.published)
            .and_then(|o| o.route.edit_page());
        let requested = route.and_then(|r| r.edit_page());
        let can_share = requested.is_some() && requested == shared;
        let displaced = requested.filter(|_| !can_share);
        let mut best = None;
        let mut exact_handoff = false;
        let mut edit_handoff = false;
        let mut idle_page = false;
        for slot in 0..LIVE_SLOTS {
            if slot >= self.live_slots || self.pinned[slot] {
                continue;
            }
            let owner = self.owners[slot].as_ref();
            let busy = self.live[slot].is_some();
            let spare = owner.is_some_and(|o| self.spare(o));
            let mut same_document = false;
            let mut same_layout = false;
            let mut sibling = false;
            let mut fallback = false;
            if let (Some(request), Some(owner)) = (route, owner) {
                let exact = request.ids() == owner.route.ids();
                if exact && !busy {
                    return (Some(slot), None);
                }
                if busy
                    && (now >= request.wait_until || !owner.route.delivered.load(Ordering::Acquire))
                {
                    continue;
                }
                let eligible = !background || owner.priority == Priority::Background;
                let same_key = request.same_document(&owner.route);
                same_document = !spare && eligible && same_key;
                same_layout = same_document && request.same_layout(&owner.route);
                sibling = eligible
                    && (!has_owner || same_key)
                    && displaced.is_some()
                    && displaced == owner.route.edit_page();
                // Never wait for this weaker hint. The worker checks the tokens, physical grid and both saved states again.
                fallback = slot < self.earlier_slots
                    && request.ids.len() == owner.route.ids.len()
                    && !busy
                    && eligible
                    && !sibling
                    && (!has_owner || same_key)
                    && (25_152..28_736).contains(&request.ids.len())
                    && (25_152..28_736).contains(&owner.route.ids.len())
                    && request.ids[..24_576] == owner.route.ids[..24_576]
                    && !self.ready.iter().chain(&self.background).any(|job| {
                        (self.route)(job).is_some_and(|next| next.ids() == owner.route.ids())
                    });
                if busy {
                    // A later slot might hold this exact question or another copy of the page.
                    exact_handoff |= exact;
                    edit_handoff |= same_document || sibling;
                }
            }
            if busy {
                continue;
            }
            idle_page |= sibling || (can_share && owner.is_none());
            let class = match owner {
                // The document and cut can match even when the question starts before the checkpoint.
                _ if same_layout && sibling => 0,
                _ if sibling => 1,
                _ if same_layout => 2,
                _ if fallback => 3,
                None => 4,
                _ if same_document => 5,
                Some(o) if spare && (!background || o.priority == Priority::Background) => 6,
                Some(o) if o.priority == Priority::Background => 7,
                Some(_) if spare => 8,
                Some(_) => 9,
            };
            let tie = if background {
                LIVE_SLOTS - 1 - slot
            } else {
                slot
            };
            // For equally useful siblings prefer background, then spare owners, before LRU.
            let protect = (sibling || fallback).then(|| {
                (
                    owner.is_some_and(|o| o.priority == Priority::Foreground),
                    !spare,
                )
            });
            let key = (class, protect, owner.map_or(0, |o| o.last_used), tie, slot);
            if best.is_none_or(|previous| key < previous) {
                best = Some(key);
            }
        }
        if exact_handoff || (edit_handoff && !idle_page) {
            return (None, route.map(|request| request.wait_until - now));
        }
        (best.map(|key| key.4), None)
    }

    pub(crate) fn next_live_slot(&self) -> Option<usize> {
        self.live_choice(Instant::now()).0
    }

    pub(crate) fn take_live(&mut self, slot: usize) -> Option<T> {
        if self.next_live_slot() != Some(slot) {
            return None;
        }
        let (priority, job) = if let Some(job) = self.ready.pop_front() {
            (Priority::Foreground, job)
        } else {
            (Priority::Background, self.background.pop_front()?)
        };
        self.live[slot] = Some(priority);
        // Replacing a job also invalidates its old hint, including for
        // explicit parent and child jobs that have no ordinary route.
        let previous = self.owners[slot].take();
        if let Some(route) = (self.route)(&job) {
            // A lower priority repeat may use the exact prompt without
            // demoting a foreground owner. Scheduling still uses job priority.
            let keep_foreground = previous.is_some_and(|owner| {
                owner.priority == Priority::Foreground && owner.route.ids() == route.ids()
            });
            // Revoke only an identical outstanding claim. The new job can
            // supersede its token sequence, never a different question.
            for owner in &mut self.owners {
                if let Some(old) = owner
                    && route.ids() == old.route.ids()
                {
                    if priority == Priority::Background && old.priority == Priority::Foreground {
                        return Some(job);
                    }
                    *owner = None;
                }
            }
            self.clock = self.clock.saturating_add(1);
            self.owners[slot] = Some(LiveOwner {
                route: Arc::clone(route),
                priority: if keep_foreground {
                    Priority::Foreground
                } else {
                    priority
                },
                claimed: self.clock,
                last_used: 0,
                published: false,
            });
        }
        Some(job)
    }

    pub(crate) fn finish_live(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_some());
        self.live[slot] = None;
        if let Some(owner) = &mut self.owners[slot] {
            if owner.route.delivered.load(Ordering::Acquire) {
                self.clock = self.clock.saturating_add(1);
                owner.last_used = self.clock;
            } else {
                self.owners[slot] = None;
            }
        }
    }

    pub(crate) fn front(&self) -> Option<&T> {
        self.ready.front().or_else(|| self.background.front())
    }

    // A wave still consumes its slots while the worker owns the jobs.
    pub(crate) fn take_peers(&mut self, eligible: impl Fn(&T) -> bool) -> Vec<T> {
        debug_assert_eq!(self.running, 1);
        // Only legacy foreground jobs participate in waves.
        if self.running_priority == Priority::Background {
            return Vec::new();
        }
        let n = self.ready.iter().take_while(|job| eligible(job)).count();
        self.running += n;
        self.ready.drain(..n).collect()
    }

    pub(crate) fn restore_peers(&mut self, peers: Vec<T>) {
        debug_assert_eq!(self.running, peers.len() + 1);
        self.running = 1;
        for peer in peers.into_iter().rev() {
            self.ready.push_front(peer);
        }
    }

    pub(crate) fn finish(&mut self, continuation: Option<T>) {
        debug_assert!(self.running > 0);
        self.running -= 1;
        if let Some(job) = continuation {
            debug_assert!(self.cooperative());
            self.admit_with_priority(self.running_priority, job);
        }
    }

    pub(crate) fn drain(&mut self) {
        self.ready.clear();
        self.background.clear();
        self.owners = [const { None }; LIVE_SLOTS];
    }
}

#[cfg(test)]
mod tests {
    use super::{AgentQueue, LiveRoute, Priority, Priority::*};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    type Routes = AgentQueue<Option<Arc<LiveRoute>>>;

    fn route(token: u32, document: Option<u8>) -> Arc<LiveRoute> {
        let now = Instant::now();
        Arc::new(LiveRoute::new(
            vec![token],
            document.map(|key| [key; 32]),
            now,
            now + Duration::from_secs(1),
        ))
    }

    fn start(q: &mut Routes, priority: Priority, job: &Arc<LiveRoute>, slot: usize) {
        q.admit_with_priority(priority, Some(Arc::clone(job)));
        assert_eq!(q.next_live_slot(), Some(slot));
        assert!(
            q.take_live(slot)
                .flatten()
                .is_some_and(|r| Arc::ptr_eq(&r, job))
        );
    }

    fn complete(q: &mut Routes, priority: Priority, job: &Arc<LiveRoute>, slot: usize) {
        start(q, priority, job, slot);
        q.record_live_page(
            slot,
            job.edit_page()
                .filter(|p| p.len() <= 8192)
                .map(|p| p.len() as u64),
        );
        job.delivered();
        q.finish_live(slot);
    }

    fn page(length: usize, document: u8, changed: usize) -> Arc<LiveRoute> {
        let now = Instant::now();
        let mut ids = vec![0; length];
        ids[changed] = document.into();
        Arc::new(LiveRoute::new(
            ids,
            Some([document; 32]),
            now,
            now + Duration::from_secs(1),
        ))
    }

    #[test]
    fn a_matching_page_beats_a_newer_question_with_the_same_document_and_length() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let a = page(9371, 1, 9001);
        let b = page(9371, 1, 9002);
        let mut edit = page(9371, 1, 9001);
        Arc::get_mut(&mut edit).unwrap().ids[9370] = 3;
        assert_eq!(edit.edit_page(), a.edit_page());
        assert_ne!(edit.edit_page(), b.edit_page());
        start(&mut q, Foreground, &a, 0);
        start(&mut q, Foreground, &b, 1);
        a.delivered();
        q.finish_live(0);
        b.delivered();
        q.finish_live(1);
        complete(&mut q, Foreground, &edit, 0);
        complete(&mut q, Foreground, &b, 1);
    }

    #[test]
    fn an_idle_page_only_waits_for_an_exact_repeat() {
        for exact in [false, true] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let spare = page(9371, 1, 9300);
            let current = page(9371, 1, if exact { 9301 } else { 9002 });
            let request = page(9371, 1, 9301);
            start(&mut q, Foreground, &spare, 0);
            start(&mut q, Foreground, &current, 1);
            spare.delivered();
            q.finish_live(0);
            let wait = Duration::from_millis(5);
            let now = request.wait_until - wait;
            q.admit(Some(request));
            assert_eq!(q.live_choice(now), (Some(0), None));
            current.delivered();
            let expected = if exact {
                (None, Some(wait))
            } else {
                (Some(0), None)
            };
            assert_eq!(q.live_choice(now), expected);
            q.finish_live(1);
            assert_eq!(q.live_choice(now), (Some(usize::from(exact)), None));
        }
    }

    #[test]
    fn a_confirmed_shared_page_can_feed_an_empty_slot_during_cleanup() {
        for (change, confirmed, full, proceed) in [
            (4097, true, false, true),
            (4097, false, false, false),
            (4096, true, false, false),
            (4095, true, false, false),
            (4097, true, true, false),
        ] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let current = page(4224, 1, 4096);
            start(&mut q, Foreground, &current, 0);
            if full {
                for slot in 1..4 {
                    complete(&mut q, Foreground, &route(slot as u32, None), slot);
                }
            }
            q.record_live_page(0, confirmed.then_some(4096));
            current.delivered();
            let request = page(4224, 1, change);
            let wait = Duration::from_millis(5);
            let now = request.wait_until - wait;
            q.admit(Some(request));
            let expected = if proceed {
                (Some(1), None)
            } else {
                (None, Some(wait))
            };
            assert_eq!(q.live_choice(now), expected);
            q.finish_live(0);
            assert_eq!(q.live_choice(now), (Some(0), None));
        }
    }

    #[test]
    fn a_delivered_spare_holds_the_only_matching_edit_page_until_cleanup() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let first = page(9371, 1, 9001);
        start(&mut q, Foreground, &first, 0);
        complete(&mut q, Foreground, &page(9371, 1, 9002), 1);
        let mut edit = page(9371, 1, 9001);
        Arc::get_mut(&mut edit).unwrap().ids[9370] = 3;
        let until = edit.wait_until;
        let wait = Duration::from_millis(5);
        q.admit(Some(edit));
        assert_eq!(q.live_choice(until - wait), (Some(1), None));
        first.delivered();
        assert_eq!(q.live_choice(until - wait), (None, Some(wait)));
        assert_eq!(q.live_choice(until), (Some(1), None));
        q.finish_live(0);
        assert_eq!(q.live_choice(until), (Some(0), None));
    }

    #[test]
    fn a_spare_does_not_delay_idle_matches_or_lower_priority_edits() {
        for (priority, change, slot) in [
            (Foreground, 9301, 1),
            (Foreground, 9302, 1),
            (Background, 9302, 3),
        ] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let first = page(9371, 1, 9300);
            start(&mut q, Foreground, &first, 0);
            complete(&mut q, Foreground, &page(9371, 1, 9301), 1);
            first.delivered();
            let edit = page(9371, 1, change);
            let now = edit.wait_until - Duration::from_millis(5);
            q.admit_with_priority(priority, Some(edit));
            assert_eq!(q.live_choice(now), (Some(slot), None));
        }
    }

    #[test]
    fn a_longer_sibling_leaves_the_shorter_edit_point_on_its_owner() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        complete(&mut q, Foreground, &page(4736, 2, 4141), 1);
        complete(&mut q, Foreground, &page(4224, 3, 4096), 0);
        complete(&mut q, Foreground, &page(4736, 2, 4141), 1);
        complete(&mut q, Foreground, &page(4224, 4, 4095), 2);
    }

    #[test]
    fn prefill_order_survives_late_failed_and_pending_writes() {
        for (finish_b, deliver_b) in [(true, true), (true, false), (false, false)] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let a = page(4224, 1, 4185);
            let b = page(4736, 2, 4141);
            start(&mut q, Foreground, &a, 0);
            q.record_live_page(0, Some(4096));
            start(&mut q, Foreground, &b, 1);
            q.record_live_page(1, Some(4608));
            if deliver_b {
                b.delivered();
            }
            if finish_b {
                q.finish_live(1);
            }
            a.delivered();
            q.finish_live(0);
            complete(&mut q, Foreground, &page(4224, 3, 4096), 0);
        }
    }

    #[test]
    fn unconfirmed_pages_fall_back_to_the_idle_owner() {
        for cut in [None, Some(4608)] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let a = page(4224, 1, 4185);
            start(&mut q, Foreground, &a, 0);
            q.record_live_page(0, cut);
            a.delivered();
            q.finish_live(0);
            complete(&mut q, Foreground, &page(4224, 3, 4096), 0);
        }
    }

    #[test]
    fn equally_useful_siblings_preserve_foreground_repeats() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        complete(&mut q, Background, &page(4224, 2, 4185), 3);
        complete(&mut q, Foreground, &page(4736, 3, 4240), 1);
        complete(&mut q, Foreground, &page(4736, 4, 334), 2);
        complete(&mut q, Foreground, &page(4224, 5, 4096), 3);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
    }

    #[test]
    fn spare_sibling_precedes_an_older_independent_document() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        let first = page(4224, 2, 4185);
        start(&mut q, Foreground, &first, 1);
        complete(&mut q, Foreground, &page(4224, 2, 4186), 2);
        first.delivered();
        q.finish_live(1);
        complete(&mut q, Foreground, &page(4736, 3, 4240), 3);
        complete(&mut q, Foreground, &page(4224, 4, 4096), 1);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
    }

    #[test]
    fn private_edit_points_keep_their_owners_across_packet_boundaries() {
        for cut in [8192, 8704, 25600] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            complete(&mut q, Foreground, &page(cut + 128, 1, cut + 89), 0);
            complete(&mut q, Foreground, &page(cut + 640, 1, cut + 45), 1);
            complete(&mut q, Foreground, &page(cut + 128, 1, cut), 0);
            complete(&mut q, Foreground, &page(cut + 640, 1, cut + 45), 1);
        }
    }

    #[test]
    fn questions_on_one_document_can_use_adjacent_pages() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        complete(&mut q, Foreground, &page(4736, 1, 4141), 1);
        complete(&mut q, Foreground, &page(4224, 1, 4186), 0);
        complete(&mut q, Foreground, &page(4736, 1, 4141), 1);
    }

    #[test]
    fn a_shared_page_does_not_cost_an_immediate_exact_repeat() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        start(&mut q, Foreground, &page(4736, 9, 4141), 1);
        q.finish_live(1);
        for slot in 1..4 {
            complete(&mut q, Foreground, &page(4224, slot as u8 + 1, 4185), slot);
        }
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
    }

    #[test]
    fn a_growing_question_keeps_its_slot_when_every_document_has_an_owner() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        for slot in 0..4 {
            complete(&mut q, Foreground, &page(4224, slot as u8 + 1, 42), slot);
        }
        complete(&mut q, Foreground, &page(4736, 4, 42), 3);
        complete(&mut q, Foreground, &page(4224, 1, 42), 0);
    }

    #[test]
    fn sibling_routing_respects_foreground_work_and_busy_slots() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(4224, 1, 4185), 0);
        complete(&mut q, Foreground, &page(4736, 2, 4141), 1);
        complete(&mut q, Background, &page(4224, 3, 4185), 3);
        start(&mut q, Foreground, &page(4224, 1, 4185), 0);
        start(&mut q, Foreground, &page(4224, 3, 4185), 3);
        complete(&mut q, Foreground, &page(4224, 4, 4185), 2);
    }

    #[test]
    fn repeat_waits_only_after_delivery_and_never_restarts_the_handoff() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let current = route(1, None);
        start(&mut q, Foreground, &current, 0);
        let start = Instant::now();
        let repeat = Arc::new(LiveRoute::new(
            vec![1],
            None,
            start,
            start + Duration::from_secs(1),
        ));
        q.admit(Some(repeat));
        // An active decoder or a blocked writer must not stall the queue.
        assert_eq!(q.live_choice(start), (Some(1), None));
        current.delivered();
        for us in [0, 1_000, 4_999, 5_000, 5_001] {
            let choice = q.live_choice(start + Duration::from_micros(us));
            if us < 5_000 {
                assert_eq!(choice, (None, Some(Duration::from_micros(5_000 - us))));
            } else {
                assert_eq!(choice, (Some(1), None));
            }
        }
        q.finish_live(0);
        assert!(q.take_live(1).is_none());
        assert!(q.take_live(0).is_some());
    }

    #[test]
    fn streamed_arrivals_keep_six_fifo_waiters_and_two_owners() {
        let mut queue = AgentQueue::streamed_arrivals();
        assert_eq!(queue.capacity(true), (2, 6));
        for n in 0..8 {
            queue.admit(n);
        }
        assert_eq!(queue.take_live(0), Some(0));
        assert_eq!(queue.take_live(1), Some(1));
        assert!(queue.is_full());
        assert_eq!(queue.next_live_slot(), None);
        for n in 2..8 {
            queue.finish_live(1);
            assert_eq!(queue.take_live(1), Some(n));
        }
        queue.finish_live(0);
        queue.finish_live(1);
        assert!(queue.is_idle());
    }

    #[test]
    fn handoff_respects_the_request_deadline_for_repeats_and_edits() {
        for next in [1, 2] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let current = route(1, Some(42));
            start(&mut q, Foreground, &current, 0);
            current.delivered();
            let now = Instant::now();
            let limit = Duration::from_millis(1);
            q.admit(Some(Arc::new(LiveRoute::new(
                vec![next],
                Some([42; 32]),
                now,
                now + limit,
            ))));
            assert_eq!(q.live_choice(now), (None, Some(limit)));
            assert_eq!(q.live_choice(now + limit), (Some(1), None));
        }
    }

    #[test]
    fn an_edit_during_cleanup_keeps_neighbouring_documents() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let first = route(1, Some(1));
        start(&mut q, Foreground, &first, 0);
        for slot in 1..4 {
            complete(&mut q, Foreground, &route(10 + slot as u32, None), slot);
        }
        let now = Instant::now();
        q.admit(Some(Arc::new(LiveRoute::new(
            vec![2],
            Some([1; 32]),
            now,
            now + Duration::from_secs(1),
        ))));
        assert_eq!(q.live_choice(now), (Some(1), None));
        first.delivered();
        assert_eq!(q.live_choice(now), (None, Some(Duration::from_millis(5))));
        q.finish_live(0);
        q.take_live(0).unwrap().unwrap().delivered();
        q.finish_live(0);
        for slot in 1..4 {
            assert_eq!(
                q.owners[slot].as_ref().unwrap().route.ids(),
                &[10 + slot as u32]
            );
        }
    }

    #[test]
    fn four_overlapping_questions_retain_exact_routes_in_any_finish_order() {
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            for _ in 0..2 {
                let requests = [0, 1, 2, 3].map(|n| route(n, Some(5)));
                for (slot, request) in requests.iter().enumerate() {
                    start(&mut q, Foreground, request, slot);
                }
                for slot in order {
                    requests[slot].delivered();
                    q.finish_live(slot);
                }
                // The same slot order alone could just be a series of cold misses.
                for (slot, request) in requests.iter().enumerate() {
                    assert!(
                        q.owners[slot]
                            .as_ref()
                            .is_some_and(|o| Arc::ptr_eq(&o.route, request))
                    );
                }
            }
            for slot in [2, 0, 3, 1] {
                complete(&mut q, Foreground, &route(slot as u32, Some(5)), slot);
            }
        }
    }

    #[test]
    fn empty_then_spare_before_displacing_an_idle_document() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &route(0, Some(0)), 0);
        let first = route(1, Some(1));
        start(&mut q, Foreground, &first, 1);
        complete(&mut q, Foreground, &route(2, Some(1)), 2);
        first.delivered();
        q.finish_live(1);
        complete(&mut q, Foreground, &route(3, Some(3)), 3);
        complete(&mut q, Foreground, &route(4, Some(4)), 1);
        complete(&mut q, Foreground, &route(0, Some(0)), 0);
        complete(&mut q, Foreground, &route(2, Some(1)), 2);
    }

    #[test]
    fn an_idle_exact_match_precedes_a_delivered_edit_and_survives_its_failure() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let first = route(1, Some(8));
        let next = route(2, Some(8));
        start(&mut q, Foreground, &first, 0);
        start(&mut q, Foreground, &next, 1);
        first.delivered();
        q.finish_live(0);
        q.finish_live(1);
        assert!(q.owners[0].is_some());
        // Repeat the arrangement with the lower index finishing last.
        let a = route(3, Some(8));
        start(&mut q, Foreground, &a, 0);
        complete(&mut q, Foreground, &route(4, Some(8)), 1);
        a.delivered();
        complete(&mut q, Foreground, &route(4, Some(8)), 1);
        q.finish_live(0);
    }

    #[test]
    fn alternating_documents_and_edits_reuse_one_owner_each() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &route(1, Some(1)), 0);
        complete(&mut q, Foreground, &route(2, Some(2)), 1);
        complete(&mut q, Foreground, &route(1, Some(1)), 0);
        for token in 3..8 {
            complete(&mut q, Foreground, &route(token, Some(1)), 0);
        }
        complete(&mut q, Foreground, &route(2, Some(2)), 1);
        complete(&mut q, Foreground, &route(8, None), 2);
        complete(&mut q, Foreground, &route(9, None), 3);
        // No document key means no prefix affinity, even between two None keys.
        complete(&mut q, Foreground, &route(10, None), 0);
    }

    #[test]
    fn background_replaces_background_before_an_idle_foreground() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &route(1, Some(1)), 0);
        for (token, slot) in [(2, 3), (3, 2), (4, 1), (5, 3)] {
            complete(&mut q, Background, &route(token, None), slot);
        }
        for _ in 0..2 {
            complete(&mut q, Background, &route(1, Some(1)), 0);
            assert_eq!(q.owners[0].as_ref().unwrap().priority, Foreground);
        }
        // A background edit cannot take over the foreground document.
        complete(&mut q, Background, &route(6, Some(1)), 2);
        complete(&mut q, Foreground, &route(1, Some(1)), 0);
        // Slot 2 is spare. Evict it before either independent background chat.
        complete(&mut q, Foreground, &route(7, None), 2);
        complete(&mut q, Foreground, &route(8, None), 1);
        complete(&mut q, Foreground, &route(9, None), 3);
    }

    #[test]
    fn all_foreground_owners_allow_the_least_recent_slot_as_a_last_resort() {
        for priority in [Foreground, Background] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            for slot in 0..4 {
                complete(&mut q, Foreground, &route(slot as u32, None), slot);
            }
            // Refresh slot zero so neither fixed end of the array wins.
            complete(&mut q, Foreground, &route(0, None), 0);
            complete(&mut q, priority, &route(4, None), 1);
        }
    }

    #[test]
    fn busy_duplicate_cannot_resurrect_an_older_owner() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let first = route(1, Some(42));
        start(&mut q, Foreground, &first, 0);
        complete(&mut q, Foreground, &route(1, Some(42)), 1);
        first.delivered();
        q.finish_live(0);
        complete(&mut q, Foreground, &route(2, Some(42)), 1);
        complete(&mut q, Foreground, &route(3, None), 0);
    }

    #[test]
    fn failed_writes_unrouted_claims_pins_and_worker_loss_forget_hints() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        start(&mut q, Foreground, &route(1, None), 0);
        q.finish_live(0);
        assert!(q.owners[0].is_none());
        for slot in 0..4 {
            complete(&mut q, Foreground, &route(slot as u32, None), slot);
        }
        q.admit(None);
        assert!(q.take_live(0).is_some());
        q.finish_live(0);
        assert!(q.owners[0].is_none());
        q.pin_completed(1);
        assert!(q.owners[1].is_none());
        complete(&mut q, Foreground, &route(1, None), 0);
        q.unpin_completed(1);
        let active = route(4, None);
        start(&mut q, Foreground, &active, 1);
        q.clear_live_pins();
        active.delivered();
        q.finish_live(1);
        assert!(q.owners.iter().all(Option::is_none));
    }

    #[test]
    fn ordinary_bursts_can_fill_the_worker_slot_before_dispatch() {
        for waiting in 2..=8 {
            let mut q = AgentQueue::new(1).with_waiting(waiting);
            for job in 0..=waiting {
                assert!(!q.is_full_for(Foreground));
                q.admit(job);
            }
            assert!(q.is_full_for(Foreground));
            assert_eq!(q.take(), Some(0));
            assert!(q.is_full_for(Foreground));
            q.finish(None);
            assert!(!q.is_full_for(Foreground));
            q.admit(waiting + 1);
            for job in 1..=waiting + 1 {
                assert_eq!(q.take(), Some(job));
                q.finish(None);
            }
            assert!(q.is_idle());
        }
    }

    #[test]
    fn ordinary_serving_queues_up_to_its_waiting_limit_in_arrival_order() {
        let mut single = AgentQueue::new(1);
        assert_eq!(single.waiting(), 1);
        single.admit(1);
        assert!(single.is_full());
        assert_eq!(single.take(), Some(1));
        assert!(!single.is_full());
        single.admit(2);
        assert!(single.is_full());

        let mut q = AgentQueue::new(1).with_waiting(3);
        assert!(!q.cooperative());
        assert_eq!(q.waiting(), 3);
        q.admit(1);
        assert_eq!(q.take(), Some(1));
        for job in 2..=4 {
            assert!(!q.is_full());
            q.admit(job);
        }
        assert!(q.is_full());
        q.finish(None);
        assert_eq!(q.take(), Some(2));
        assert!(!q.is_full());
        q.admit(5);
        assert!(q.is_full());
        for job in 3..=5 {
            q.finish(None);
            assert_eq!(q.take(), Some(job));
        }
        q.finish(None);
        assert!(q.is_idle());
        // The agent count sizes a cooperative queue, whatever the limit says.
        assert_eq!(AgentQueue::<u8>::new(4).with_waiting(8).waiting(), 3);
        assert_eq!(AgentQueue::<u8>::new(1).with_waiting(0).waiting(), 1);
    }

    #[test]
    fn failed_worker_returns_both_queues_for_refusal() {
        let mut q = AgentQueue::new(4);
        assert!(!q.reclaimable_for(Foreground));
        q.pin_completed(0);
        q.admit_with_priority(Background, 1);
        q.admit_with_priority(Background, 2);
        assert!(q.reclaimable_for(Background));
        q.admit(3);
        assert!(q.reclaimable_for(Foreground));
        assert_eq!(q.failed_live_jobs(), vec![3, 1, 2]);
        assert!(q.is_empty() && !q.is_idle());
        q.clear_live_pins();
        assert!(q.is_idle());
    }

    #[test]
    fn retained_parent_occupies_its_slot_and_preserves_the_foreground_reserve() {
        let mut q = AgentQueue::new(4);
        q.admit(10);
        assert_eq!(q.take_live(0), Some(10));
        q.finish_live(0);
        q.pin_completed(0);
        for i in 0..2 {
            assert!(!q.is_full_for(Background));
            q.admit_with_priority(Background, i);
            assert_eq!(q.take_live(3 - i), Some(i));
        }
        assert!(q.is_full_for(Background));
        assert!(!q.is_full_for(Foreground));
        q.admit(11);
        assert_eq!(q.next_live_slot(), Some(1));
        assert!(q.is_full());
        q.unpin_completed(0);
        assert_eq!(q.take_live(0), Some(11));
        for i in [0, 2, 3] {
            q.finish_live(i);
        }
        assert!(q.is_idle());
    }

    #[test]
    fn running_and_yielded_background_jobs_keep_their_slots() {
        let mut queue = AgentQueue::new(4);
        for job in 1..=3 {
            assert!(!queue.is_full_for(Background));
            queue.admit_with_priority(Background, job);
        }
        assert!(queue.is_full_for(Background));
        assert_eq!(queue.take(), Some(1));
        assert!(queue.is_full_for(Background));
        assert!(!queue.is_full_for(Foreground));
        queue.admit_with_priority(Foreground, 4);
        assert!(queue.is_full());
        assert!(queue.take_peers(|_| true).is_empty());
        queue.finish(Some(1));
        assert!(queue.is_full());
        assert_eq!(queue.front(), Some(&4));
        assert_eq!(queue.take(), Some(4));
        queue.finish(None);
        assert!(queue.is_full_for(Background));
        for job in [2, 3, 1] {
            assert_eq!(queue.take(), Some(job));
            queue.finish(None);
            assert!(!queue.is_full_for(Background));
        }
        assert!(queue.is_idle());
    }

    #[test]
    fn overlapping_foreground_turns_rotate_ahead_of_background_fifo() {
        let mut queue = AgentQueue::new(4);
        queue.admit_with_priority(Background, 1);
        queue.admit(2);
        assert_eq!(queue.take(), Some(2));
        queue.admit_with_priority(Background, 3);
        assert!(!queue.is_full_for(Background));
        queue.admit(4);
        queue.finish(Some(2));
        assert_eq!(queue.take(), Some(4));
        queue.finish(Some(4));
        assert_eq!(queue.take(), Some(2));
        queue.finish(None);
        assert_eq!(queue.take(), Some(4));
        assert!(queue.take_peers(|_| true).is_empty());
        queue.finish(None);
        assert_eq!(queue.take(), Some(1));
        queue.finish(None);
        assert_eq!(queue.front(), Some(&3));
        queue.drain();
        assert!(queue.is_idle());
    }

    #[test]
    fn live_slots_remain_charged_while_the_bound_session_yields() {
        let mut queue = AgentQueue::new(4);
        for slot in [3, 2, 1] {
            queue.admit_with_priority(Background, slot);
            assert_eq!(queue.take_live(0), None);
            assert_eq!(queue.take_live(slot), Some(slot));
        }
        assert!(queue.is_empty() && !queue.is_idle());
        assert!(queue.is_full_for(Background));
        assert!(!queue.is_full_for(Foreground));
        queue.admit(0);
        assert_eq!(queue.take_live(0), Some(0));
        assert!(queue.is_full());
        queue.finish_live(2);
        assert!(!queue.is_full_for(Background));
        queue.admit(5);
        assert_eq!(queue.take_live(2), Some(5));
        queue.drain();
        assert!(queue.is_full());
        for slot in 0..4 {
            queue.finish_live(slot);
        }
        assert!(queue.is_idle());
    }

    fn long_route(body: u32, question: u32, document: u8) -> Arc<LiveRoute> {
        let now = Instant::now();
        let mut ids = vec![1; 2048];
        ids.resize(25_600, body);
        ids.resize(25_681, question);
        Arc::new(LiveRoute::new(
            ids,
            Some([document; 32]),
            now,
            now + Duration::from_secs(1),
        ))
    }

    #[test]
    fn shared_header_keeps_both_documents_and_routes_a_multiline_edit() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &long_route(2, 10, 1), 0);
        complete(&mut q, Foreground, &long_route(3, 11, 2), 1);
        // A multiline question changes the text hint but preserves the checkpoint.
        complete(&mut q, Foreground, &long_route(2, 12, 3), 0);
        complete(&mut q, Foreground, &long_route(3, 11, 2), 1);
    }

    #[test]
    fn document_key_takes_precedence_over_a_shared_checkpoint() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &long_route(2, 10, 1), 0);
        complete(&mut q, Foreground, &long_route(3, 11, 2), 1);
        complete(&mut q, Foreground, &long_route(2, 12, 2), 1);
    }

    #[test]
    fn growing_document_keeps_an_unrelated_matching_checkpoint_available() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        complete(&mut q, Foreground, &page(9344, 1, 9300), 0);
        complete(&mut q, Foreground, &page(8832, 2, 8793), 1);
        complete(&mut q, Foreground, &page(9344, 2, 9216), 2);
        complete(&mut q, Foreground, &page(9344, 1, 9300), 0);
        complete(&mut q, Foreground, &page(8832, 2, 8793), 1);
    }

    #[test]
    fn multiline_edit_waits_for_a_delivered_private_checkpoint() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let a = long_route(2, 10, 1);
        start(&mut q, Foreground, &a, 0);
        let edit = long_route(2, 12, 3);
        let now = edit.wait_until - Duration::from_millis(5);
        q.admit(Some(edit));
        assert_eq!(q.live_choice(now), (Some(1), None));
        a.delivered();
        assert_eq!(q.live_choice(now), (None, Some(Duration::from_millis(5))));
        q.finish_live(0);
        assert_eq!(q.live_choice(now), (Some(0), None));
    }

    #[test]
    fn same_length_only_reuses_the_idle_owner_for_interior_edits() {
        for (width, changed) in [(25_692, 25_032), (25_691, 25_231)] {
            for length in [width - 1, width, width + 1] {
                let mut q = Routes::with_routes(4, Option::as_ref);
                let mut prime = long_route(2, 10, 1);
                Arc::get_mut(&mut prime).unwrap().ids.resize(width, 10);
                complete(&mut q, Foreground, &prime, 0);
                let mut edit = long_route(2, 10, 2);
                let ids = &mut Arc::get_mut(&mut edit).unwrap().ids;
                ids.resize(length, 10);
                ids[changed] = 7;
                q.admit(Some(edit));
                let now = Instant::now();
                let ordinary = (Some(1), None);
                assert_eq!(q.live_choice(now), ordinary);
                q.set_earlier_slots(1);
                let slot = usize::from(length != width);
                assert_eq!(q.live_choice(now), (Some(slot), None));
            }
        }
    }

    #[test]
    fn preserve_a_queued_repeat_when_an_edit_can_use_an_empty_slot() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let prime = long_route(2, 10, 1);
        complete(&mut q, Foreground, &prime, 0);
        let mut edit = long_route(2, 10, 2);
        Arc::get_mut(&mut edit).unwrap().ids[24_900] = 7;
        q.set_earlier_slots(1);
        q.admit(Some(edit));
        assert_eq!(q.next_live_slot(), Some(0));
        q.admit(Some(prime));
        assert_eq!(q.next_live_slot(), Some(1));
    }

    #[test]
    fn fallback_rejects_pinned_busy_cancelled_and_higher_priority_lanes() {
        let mut edit = long_route(2, 11, 2);
        Arc::get_mut(&mut edit).unwrap().ids[24_900] = 7;
        for kind in 0..4 {
            let mut q = Routes::with_routes(4, Option::as_ref);
            let old = long_route(2, 10, 1);
            start(&mut q, Foreground, &old, 0);
            if kind != 0 {
                if kind != 1 {
                    old.delivered();
                }
                q.finish_live(0);
            }
            if kind == 2 {
                q.pinned[0] = true;
            }
            q.admit_with_priority(
                if kind == 3 { Background } else { Foreground },
                Some(Arc::clone(&edit)),
            );
            let now = Instant::now();
            q.set_earlier_slots(4);
            let (slot, wait) = q.live_choice(now);
            if kind == 1 {
                assert!(q.owners[0].is_none());
                q.set_earlier_slots(0);
                assert_eq!((slot, wait), q.live_choice(Instant::now()));
            } else {
                assert!(
                    slot.is_some() && slot != Some(0) && wait.is_none(),
                    "case {kind}"
                );
            }
        }
    }

    #[test]
    fn normal_hit_and_exact_repeat_win_over_an_earlier_cut() {
        for exact in [false, true] {
            let mut q = Routes::with_routes(4, Option::as_ref);
            complete(&mut q, Foreground, &long_route(2, 10, 1), 0);
            let mut b = long_route(2, 11, 2);
            Arc::get_mut(&mut b).unwrap().ids[24_900] = 7;
            complete(&mut q, Foreground, &b, 1);
            let mut edit = long_route(2, if exact { 11 } else { 12 }, 3);
            Arc::get_mut(&mut edit).unwrap().ids[24_900] = 7;
            q.admit(Some(edit));
            q.set_earlier_slots(4);
            assert_eq!(q.live_choice(Instant::now()).0, Some(1));
        }
    }

    #[test]
    fn edit_affinity_stops_at_the_last_checkpoint_token() {
        for (length, cut) in [
            (8_234, 7_680),
            (8_236, 7_680),
            (8_366, 8_192),
            (8_368, 8_192),
            (25_757, 25_600),
            (25_759, 25_600),
        ] {
            assert_eq!(super::live_edit_cut(length), Some(cut));
            for (changed, slot) in [(cut - 1, 2), (cut, 0)] {
                let mut q = Routes::with_routes(4, Option::as_ref);
                let mut a = long_route(2, 10, 1);
                let mut b = long_route(3, 11, 2);
                let mut edit = long_route(2, 10, 3);
                for job in [&mut a, &mut b, &mut edit] {
                    Arc::get_mut(job).unwrap().ids.resize(length, 10);
                }
                Arc::get_mut(&mut edit).unwrap().ids[changed] = 4;
                assert_eq!(
                    a.ids.iter().zip(&edit.ids).position(|(x, y)| x != y),
                    Some(changed)
                );
                complete(&mut q, Foreground, &a, 0);
                complete(&mut q, Foreground, &b, 1);
                complete(&mut q, Foreground, &edit, slot);
            }
        }
    }

    #[test]
    fn prefix_affinity_requires_a_matching_reusable_boundary() {
        let mut q = Routes::with_routes(4, Option::as_ref);
        let a = long_route(2, 10, 1);
        complete(&mut q, Foreground, &a, 0);
        let mut b = long_route(2, 11, 2);
        Arc::get_mut(&mut b).unwrap().ids.resize(26_193, 11);
        complete(&mut q, Foreground, &b, 1);
        let mut c = long_route(2, 12, 3);
        Arc::get_mut(&mut c).unwrap().ids[25_599] = 4;
        complete(&mut q, Foreground, &c, 2);
    }
}

//! Exercise the real queue with one serving lane and one waiting repeat.
//! Shuttle models the mutex, condition and threads. The production Arc's
//! delivery flag is a std atomic, so we bracket the write with a channel.

use super::agent_queue::{AgentQueue, LiveRoute};
use shuttle::sync::{Arc, Condvar, Mutex, mpsc::channel};
use shuttle::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum End {
    Delivered,
    FailedWrite,
    Retired,
    Timeout,
}

fn handoff(end: End) {
    let timeout = end == End::Timeout;
    let ms = Duration::from_millis;
    // take_live rechecks the real clock. Keep its deadline safely in the
    // future for the release case and already past for the timeout case.
    let start = if timeout {
        Instant::now() - ms(5)
    } else {
        Instant::now() + ms(60_000)
    };
    let deadline = start + if timeout { ms(60_000) } else { ms(2) };
    let route = || Arc::new(LiveRoute::new(vec![1, 2, 3], None, start, deadline));
    let mut q = AgentQueue::with_routes(4, |job: &Arc<LiveRoute>| Some(job));
    // Put the owner on slot 1 so every cold fallback is observable on 0.
    q.pin_completed(0);
    q.admit(route());
    let owner = q.take_live(1).unwrap();
    q.unpin_completed(0);
    let next = route();
    q.admit(Arc::clone(&next));
    assert_eq!(q.live_choice(start), (Some(0), None));

    let shared = Arc::new((Mutex::new((q, start)), Condvar::new()));
    let peer = Arc::clone(&shared);
    let (written, observed) = channel();
    let mut state = shared.0.lock().unwrap();
    let finish = thread::spawn(move || {
        if end != End::FailedWrite {
            owner.delivered();
        }
        written.send(()).unwrap();
        let mut state = peer.0.lock().unwrap();
        if timeout {
            // Shuttle's timed waits never expire. Advance the logical clock
            // while the owner remains busy, then let the fallback claim run.
            state.1 += ms(5);
            peer.1.notify_all();
            state = peer.1.wait_while(state, |(q, _)| !q.is_empty()).unwrap();
        }
        state.0.finish_live(1);
        if end == End::Retired {
            state.0.clear_live_pins();
            assert_eq!(state.0.failed_live_jobs().len(), 1);
        }
        drop(state);
        peer.1.notify_all();
    });
    observed.recv().unwrap();
    if end != End::FailedWrite {
        let bound = if timeout { ms(5) } else { ms(2) };
        assert_eq!(state.0.live_choice(start), (None, Some(bound)));
        assert_eq!(
            state.0.live_choice(start + bound - ms(1)),
            (None, Some(ms(1)))
        );
        if !timeout {
            // The last write raced the earlier preview. Claim must recheck.
            assert!(state.0.take_live(0).is_none());
        }
        state = shared
            .1
            .wait_while(state, |(q, now)| q.live_choice(*now).1.is_some())
            .unwrap();
    }
    if end != End::Retired {
        let slot = usize::from(end == End::Delivered);
        assert_eq!(state.0.live_choice(state.1), (Some(slot), None));
        let claimed = state.0.take_live(slot).unwrap();
        assert!(Arc::ptr_eq(&claimed, &next));
        assert!(state.0.take_live(slot).is_none());
        // The new claim never delivered. Neither it nor a late completion
        // on the old lane may publish an idle owner after this point.
        state.0.finish_live(slot);
    }
    drop(state);
    shared.1.notify_all();
    finish.join().unwrap();
    let mut state = shared.0.lock().unwrap();
    assert!(state.0.is_idle());
    state.0.admit(route());
    assert_eq!(state.0.live_choice(state.1), (Some(0), None));
}

#[test]
fn live_owner_handoff_obeys_delivery_retirement_and_the_original_deadline() {
    for end in [End::Delivered, End::FailedWrite, End::Retired, End::Timeout] {
        shuttle::check_dfs(move || handoff(end), None);
    }
}

#[test]
fn overlapping_questions_remain_routable_across_completion_and_retirement() {
    shuttle::check_dfs(
        || {
            let mut queue = AgentQueue::with_routes(4, |job: &Arc<LiveRoute>| Some(job));
            let request = |id| {
                let now = Instant::now();
                Arc::new(LiveRoute::new(
                    vec![id],
                    Some([7; 32]),
                    now,
                    now + Duration::from_secs(1),
                ))
            };
            let requests = [request(1), request(2)];
            for (slot, item) in requests.iter().enumerate() {
                queue.admit(Arc::clone(item));
                queue.take_live(slot).unwrap();
            }
            let shared = Arc::new(Mutex::new(queue));
            let workers = requests
                .into_iter()
                .enumerate()
                .map(|(slot, item)| {
                    let peer = Arc::clone(&shared);
                    thread::spawn(move || {
                        item.delivered();
                        peer.lock().unwrap().finish_live(slot);
                    })
                })
                .collect::<Vec<_>>();
            for worker in workers {
                worker.join().unwrap();
            }
            let mut q = shared.lock().unwrap();
            for slot in [1, 0] {
                q.admit(request(slot as u32 + 1));
                q.take_live(slot).unwrap().delivered();
                q.finish_live(slot);
            }
            q.clear_live_pins();
            q.admit(request(2));
            assert_eq!(q.next_live_slot(), Some(0));
        },
        None,
    );
}

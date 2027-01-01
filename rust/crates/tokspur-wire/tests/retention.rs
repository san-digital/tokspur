//! CPU decisions for the worker's 512-token checkpoint grid. No file or device operations.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use tokspur_wire::mtp_wire::generation_aligned;

const PAGE: u32 = 512;
const CHUNK: u32 = 2048;

// The first four pages use the short-turn policy. Later checkpoints follow squares rounded down to full chunks.
fn later() -> impl Iterator<Item = u32> {
    (3..=64).map(|k| PAGE * k * k / CHUNK * CHUNK)
}

fn milestone(pos: u32) -> bool {
    if pos <= CHUNK {
        return pos != 0 && pos.is_multiple_of(PAGE);
    }
    pos.is_multiple_of(CHUNK) && later().find(|&p| p >= pos) == Some(pos)
}

fn next(pos: u32, maximum: u32) -> u32 {
    std::iter::once(CHUNK)
        .chain(later())
        .find(|&p| p > pos && p < maximum)
        .unwrap_or(maximum)
}

fn window_target(base: u32, end: u32, maximum: u32, window: u32) -> Option<u32> {
    if window == 0 || end <= base {
        return None;
    }
    later().find(|&p| p <= maximum && base < p && end > p.saturating_sub(window))
}

fn prefill_rows(pos: u32, rows: u32, remaining: u32) -> u32 {
    // The worker stops splitting for disk captures after 128K, even in an extended context.
    let Some(cut) = later().find(|&p| p > pos && p <= 131072) else {
        return rows;
    };
    let before = cut - pos;
    if before < rows && remaining > before + 1 {
        before
    } else {
        rows
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Turn {
    due: bool,
    superseded: bool,
    spill: bool,
}

fn turn(pos: u32, last: u32, shutdown: bool) -> Turn {
    let delta = pos.saturating_sub(last);
    Turn {
        due: delta != 0 && (shutdown || delta >= CHUNK),
        superseded: delta != 0 && last > CHUNK && (!shutdown || delta <= PAGE) && !milestone(last),
        spill: delta != 0 && (pos <= CHUNK || last < CHUNK || milestone(pos)),
    }
}

fn lineage_limit(budget: u64, anchor: u64, next_turn: u64) -> u64 {
    match next_turn
        .checked_mul(2)
        .and_then(|reserve| budget.checked_sub(reserve))
    {
        Some(left) if left >= anchor => left,
        _ => budget,
    }
}

// The caller checks file ownership and protects system anchors before removing a proposed victim.
fn victim(positions: &[u32], epochs: &[u64], protected: u32) -> Option<usize> {
    if positions.is_empty() || !positions.is_sorted() {
        return None;
    }
    if let [a, b] = positions {
        return Some(usize::from(*a <= protected && *b > protected));
    }
    let best = positions
        .windows(3)
        .enumerate()
        .filter(|(_, p)| p[1] > protected)
        .min_by_key(|(i, p)| (p[2] - p[0], epochs.get(i + 1).copied().unwrap_or(0)));
    Some(best.map_or(0, |(i, _)| i + 1))
}

#[test]
fn a_resume_off_the_grid_keeps_the_next_milestone() {
    assert_eq!(prefill_rows(24110, 512, 512), 466);
    assert_eq!(prefill_rows(8190, 3, 3), 3);
    assert_eq!(prefill_rows(72035, 2048, 2048), 1693);
    assert_eq!(prefill_rows(1892, 364, 364), 364);
    for pos in [73683, 73731] {
        assert!(!turn(pos, 61440, false).spill);
    }
    assert_eq!(next(61440, 131072), 73728);
    assert_eq!(window_target(71680, 73728, 65536, 2048), None);
    assert_eq!(window_target(71680, 73728, 131072, 2048), Some(73728));
}

#[test]
fn guard_against_double_counting_or_overflow() {
    assert!(generation_aligned(12, 4, 3, 19));
    assert!(!generation_aligned(12, 7, 3, 19));
    assert!(!generation_aligned(u64::MAX, 1, 0, 0));
    assert_eq!(lineage_limit(12, 4, 4), 4);
    assert_eq!(lineage_limit(11, 4, 4), 11);
    assert_eq!(lineage_limit(12, 4, u64::MAX), 12);
}

#[test]
fn retain_the_frontier_and_break_equal_gaps_by_age() {
    let positions = [1024, 2048, 3072, 4096];
    assert_eq!(victim(&positions, &[1, 7, 4, 2], 1024), Some(2));
    assert_eq!(victim(&positions, &[1, 7, 7, 2], 1024), Some(1));
    assert_eq!(victim(&positions[..2], &[], 1024), Some(1));
    assert_eq!(victim(&[], &[], 1024), None);
    assert_eq!(victim(&[1024, 2048, 512], &[], 1024), None);
}

#[test]
#[ignore = "Run rust/tools/diff/retention.sh for the native reference"]
fn native_decisions() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let mut child = Command::new(std::env::var_os("TOKSPUR_RETENTION_REFERENCE").unwrap())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut totals = [0; 4];
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let mut numbers = line
            .split_ascii_whitespace()
            .map(|s| s.parse::<u64>().unwrap());
        let id = numbers.next().unwrap() as usize;
        totals[id] += 1;
        match id {
            0 => {
                let [pos, rows, left, maximum, window, last, shutdown] =
                    std::array::from_fn(|_| u32::try_from(numbers.next().unwrap()).unwrap());
                let choice = turn(pos, last, shutdown != 0);
                assert_eq!(
                    numbers.collect::<Vec<_>>(),
                    [
                        milestone(pos) as u64,
                        next(pos, maximum) as u64,
                        window_target(pos, pos + rows, maximum, window).unwrap_or_default() as u64,
                        prefill_rows(pos, rows, left) as u64,
                        choice.due as u64,
                        choice.superseded as u64,
                        choice.spill as u64
                    ],
                    "{line}"
                );
            }
            1 => {
                let n = numbers.next().unwrap() as usize;
                let positions: Vec<_> = numbers.by_ref().take(n).map(|p| p as u32).collect();
                let epochs: Vec<_> = numbers.by_ref().take(n).collect();
                assert_eq!(
                    victim(&positions, &epochs, 1024),
                    numbers.next().map(|i| i as usize),
                    "{line}"
                );
            }
            2 => {
                let [budget, anchor, turn] = std::array::from_fn(|_| numbers.next().unwrap());
                assert_eq!(
                    Some(lineage_limit(budget, anchor, turn)),
                    numbers.next(),
                    "{line}"
                );
            }
            3 => {
                let [previous, emitted, overflow, committed] =
                    std::array::from_fn(|_| numbers.next().unwrap());
                assert_eq!(
                    Some(generation_aligned(previous, emitted, overflow, committed) as u64),
                    numbers.next(),
                    "{line}"
                );
            }
            _ => panic!("unexpected case {id}"),
        }
    }
    assert!(child.wait().unwrap().success());
    assert_eq!(totals, [131073 + 8192, 4096, 729, 6561]);
}

//! DFlash2 decisions before allocating tap banks, proposing tokens or committing a context window.

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Taps {
    pub capacity: u32,
    pub known_bytes: u64,
    pub verify_bytes: u64,
}

pub(super) use tokspur_wire::dflash2::tap_budget;

pub(super) fn taps(
    capacity: u32,
    slots: u32,
    width: u32,
    rows: u32,
    bf16: bool,
    budget: u64,
) -> Option<Taps> {
    tap_budget(capacity, rows)?;
    if !(1..=16).contains(&slots) || width == 0 || !width.is_multiple_of(4) || budget > 256 << 20 {
        return None;
    }
    let capacity = capacity.max(8);
    let bytes = u64::from(slots) * u64::from(width) * if bf16 { 2 } else { 4 };
    let known_bytes = u64::from(capacity) * bytes;
    let verify_bytes = u64::from(rows) * bytes;
    (known_bytes + verify_bytes <= budget).then_some(Taps {
        capacity,
        known_bytes,
        verify_bytes,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Commit {
    pub skip: u32,
    pub discard_pending: bool,
}

pub(super) fn commit(
    rows: u32,
    remaining: u32,
    frontier: u32,
    cuts: [u32; 4],
    window: u32,
) -> Commit {
    let future = cuts
        .into_iter()
        .filter(|&end| end != 0 && end >= frontier)
        .map(|end| end - frontier)
        .fold(remaining, u32::min);
    let keep = window.saturating_sub(future);
    Commit {
        skip: rows.saturating_sub(keep),
        discard_pending: rows >= keep,
    }
}

#[test]
fn a_nearby_capture_needs_its_own_draft_window() {
    assert_eq!(
        commit(4096, 8192, 4096, [0, 4096, 8192, 0], 2048),
        Commit {
            skip: 2048,
            discard_pending: true
        }
    );
    assert_eq!(
        commit(512, 8192, 4096, [0, 4095, 8192, 4100], 2048),
        Commit {
            skip: 0,
            discard_pending: false
        }
    );
    assert_eq!(commit(512, 8192, 4096, [0; 4], 2048).skip, 512);
}

#[test]
fn charge_both_banks_before_allocation() {
    let exact = 5 * 2560 * 2 * (4096 + 16);
    assert!(taps(4096, 5, 2560, 16, true, exact).is_some());
    assert!(taps(4096, 5, 2560, 16, true, exact - 1).is_none());
    assert!(taps(4096, 16, u32::MAX - 3, 16, false, 256 << 20).is_none());
}

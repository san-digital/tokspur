//! Single worker ownership. The worker keeps each lease until it has drained the slot, including after a client disconnect.

use std::cell::Cell;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct State {
    pub epoch: u64,
    pub cut: u32,
    pub mask: u8,
}

#[derive(Default)]
pub(super) struct Family(Cell<State>);

#[must_use]
pub(super) struct Lease<'a> {
    owner: &'a Family,
    bit: u8,
}

impl Family {
    pub fn state(&self) -> State {
        self.0.get()
    }

    pub fn acquire(&self, slot: u32, cut: u32) -> Option<Lease<'_>> {
        let bit = 1_u8.checked_shl(slot)?;
        let mut state = self.state();
        if cut == 0 || state.mask & bit != 0 {
            return None;
        }
        if state.mask == 0 {
            state.epoch = state.epoch.checked_add(1)?;
            state.cut = cut;
        } else if state.cut != cut {
            return None;
        }
        state.mask |= bit;
        self.0.set(state);
        Some(Lease { owner: self, bit })
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut state = self.owner.state();
        state.mask &= !self.bit;
        if state.mask == 0 {
            state.cut = 0;
        }
        self.owner.0.set(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Failure {
    Refused,
    Interrupted,
    InvalidState,
}

pub(super) trait Store {
    type Image;
    fn snapshot(&self) -> Result<Self::Image, Failure>;
    fn write(&mut self, image: &Self::Image) -> Result<(), Failure>;
}

// The storage adapter owns byte validation and treats an empty old image as a reset.
pub(super) fn restore<T: Store, D: Store>(
    target: &mut T,
    draft: &mut D,
    next: &T::Image,
    taps: &D::Image,
) -> Result<(), Failure> {
    let old_target = target.snapshot()?;
    let old_draft = draft.snapshot()?;
    if let Err(failure) = target.write(next).and_then(|()| draft.write(taps)) {
        let first = target.write(&old_target);
        let second = draft.write(&old_draft);
        if first.is_err() || second.is_err() {
            return Err(Failure::InvalidState);
        }
        return Err(failure);
    }
    Ok(())
}

#[test]
fn only_the_last_lease_retires_the_cut() {
    let f = Family::default();
    let first = f.acquire(1, 2048).unwrap();
    let sibling = f.acquire(3, 2048).unwrap();
    let before = f.state();
    assert!(f.acquire(1, 2048).is_none());
    assert!(f.acquire(4, 2049).is_none());
    assert!(f.acquire(8, 2048).is_none());
    assert_eq!(f.state(), before);
    drop(first);
    assert_eq!(
        f.state(),
        State {
            epoch: 1,
            mask: 8,
            cut: 2048
        }
    );
    let again = f.acquire(1, 2048).unwrap();
    drop(sibling);
    assert_eq!(f.state().cut, 2048);
    drop(again);
    assert_eq!(f.state().cut, 0);
    let _next = f.acquire(1, 2048).unwrap();
    assert_eq!(f.state().epoch, 2);
    let exhausted = Family(Cell::new(State {
        epoch: u64::MAX,
        ..State::default()
    }));
    assert!(exhausted.acquire(2, 512).is_none());
}

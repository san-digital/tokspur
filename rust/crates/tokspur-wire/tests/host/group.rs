//! The worker admits the slots and supplies the scratch limit. The indices here refer to the original request order.

#[derive(Debug, PartialEq, Eq, Default, Clone, Copy)]
pub(super) struct Lanes {
    ids: [usize; 4],
    count: usize,
}

impl Lanes {
    fn push(&mut self, lane: usize) {
        self.ids[self.count] = lane;
        self.count += 1;
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.ids[..self.count]
    }
}

#[derive(Debug, PartialEq, Eq, Default)]
pub(super) struct Passes {
    paired: [Lanes; 2],
    count: usize,
    pub solo: Lanes,
    pub single: Lanes,
}

impl Passes {
    pub fn groups(&self) -> &[Lanes] {
        &self.paired[..self.count]
    }
}

pub(super) fn plan(
    widths: &[u8],
    capacity: u8,
    bound: Option<usize>,
    can_pack: bool,
) -> Option<Passes> {
    if !matches!(capacity, 8 | 12 | 16)
        || !(1..=4).contains(&widths.len())
        || widths.iter().any(|w| !(1..=16).contains(w))
        || bound.is_some_and(|i| i >= widths.len())
    {
        return None;
    }
    let mut pending = Lanes::default();
    let mut passes = Passes::default();
    for (i, &w) in widths.iter().enumerate() {
        if w == 1 {
            passes.single.push(i);
        } else {
            pending.push(i);
        }
    }
    if !can_pack || pending.count < 2 {
        passes.solo = pending;
        return Some(passes);
    }
    let tile = |i: usize| widths[i].next_power_of_two();
    pending.ids[..pending.count].sort_by_key(|&i| {
        let w = widths[i];
        std::cmp::Reverse(if w <= 8 {
            (true, tile(i) - w, tile(i), Some(i) == bound)
        } else {
            (false, 0, w, false)
        })
    });
    let fit = pending.as_slice().partition_point(|&i| widths[i] <= 8);
    for &i in &pending.as_slice()[fit..] {
        passes.solo.push(i);
    }
    pending.count = fit;
    while pending.count != 0 {
        let mut group = Lanes::default();
        let mut offset = 0;
        let candidates = std::mem::take(&mut pending);
        for &i in candidates.as_slice() {
            if offset + tile(i) <= capacity {
                group.push(i);
                offset += widths[i];
            } else {
                pending.push(i);
            }
        }
        if group.count == 1 {
            passes.solo.push(group.ids[0]);
            continue;
        }
        // A swap changes the starting row of every intervening tile.
        if let Some(at) = group.as_slice().iter().position(|&i| Some(i) == bound) {
            group.ids.swap(0, at);
            let mut offset = 0;
            for &i in group.as_slice() {
                if offset + tile(i) > capacity {
                    group.ids.swap(0, at);
                    break;
                }
                offset += widths[i];
            }
        }
        passes.paired[passes.count] = group;
        passes.count += 1;
    }
    Some(passes)
}

#[test]
fn a_suspended_suffix_owns_the_scratch() {
    let p = plan(&[1, 8, 7, 16], 16, Some(2), false).unwrap();
    assert!(p.groups().is_empty());
    assert_eq!(p.solo.as_slice(), &[1, 2, 3]);
    assert_eq!(p.single.as_slice(), &[0]);
    for bad in [&[][..], &[0], &[17], &[2, 3, 4, 5, 6]] {
        assert_eq!(plan(bad, 16, None, true), None);
    }
    assert_eq!(plan(&[2, 3], 8, Some(2), true), None);
    assert_eq!(plan(&[2, 3], 7, None, true), None);
}

#[test]
fn fitting_logical_rows_can_still_overrun_scratch() {
    let widths = [3, 5, 2, 6];
    for bound in [None, Some(0), Some(1), Some(2), Some(3)] {
        let p = plan(&widths, 16, bound, true).unwrap();
        assert_eq!(p.groups().len(), 1);
        let mut offset = 0;
        for &i in p.groups()[0].as_slice() {
            assert!(offset + widths[i].next_power_of_two() <= 16);
            offset += widths[i];
        }
        assert_eq!(offset, 16);
    }
}

//! Select a checkpoint without copying tokens or reading GPU state.

pub(super) fn boundary(length: usize, page: usize, root: usize, affordable: usize) -> usize {
    if page < 512 {
        return 0;
    }
    let cut = length.saturating_sub(64).min(affordable) / page * page;
    if cut > root.max(2047) { cut } else { 0 }
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub cap: usize,
    pub page: usize,
    pub fused: bool,
    pub asynchronous: bool,
    pub align: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Chunk {
    pub rows: usize,
    pub after: usize,
}

impl Grid {
    // Packet starts are relative to the inherited prefix. Checkpoints and PLE alignment remain absolute.
    pub fn plan(
        self,
        length: usize,
        inherited: usize,
        packet: usize,
        checkpoint: usize,
        shared: usize,
        streamed: bool,
    ) -> Option<Vec<Chunk>> {
        let limit = if streamed { 131070 } else { 32766 };
        if inherited >= length
            || length > limit
            || packet == 0
            || self.cap == 0
            || checkpoint >= length
            || shared > length
        {
            return None;
        }
        let mut chunks = Vec::new();
        let mut pos = inherited;
        while pos < length {
            let remaining = (length - pos).min(packet - (pos - inherited) % packet);
            let visible = shared.min(pos + remaining);
            let mut n = remaining.min(self.cap);
            if self.fused && n < 1024 {
                n = n.min(512);
            }
            if self.asynchronous && self.align && self.cap >= 2048 && pos.is_multiple_of(512) {
                n = n.min(self.cap - pos % self.cap);
            }
            if pos < checkpoint && visible < checkpoint {
                n = n.min(checkpoint - pos);
            }
            let target = visible.checked_div(self.page).unwrap_or(0) * self.page;
            if target > pos && target < pos + n && remaining - (target - pos) != 1 {
                n = target - pos;
            } else if self.asynchronous && n > 2 && remaining - n == 1 {
                n -= 1;
            }
            chunks.push(Chunk {
                rows: n,
                after: remaining - n,
            });
            pos += n;
        }
        Some(chunks)
    }
}

// Only for a newly bound ordinary prompt. A matching length alone cannot authorise a restore.
pub(super) fn widths<const N: usize>(
    chunks: &[Chunk],
    length: usize,
    cut: usize,
) -> Option<[u32; N]> {
    if cut < 2048 || !cut.is_multiple_of(512) || length.checked_sub(cut)? < 64 {
        return None;
    }
    match N {
        16 if cut <= chunks.first()?.rows + chunks[0].after => {}
        64 if cut == boundary(length, 512, 0, length) => {}
        _ => return None,
    }
    let mut saved = [0; N];
    let mut left = cut;
    for (slot, chunk) in saved.iter_mut().zip(chunks.split_last()?.1) {
        left = left.checked_sub(chunk.rows)?;
        *slot = u32::try_from(chunk.rows).ok()?;
        if left == 0 {
            return Some(saved);
        }
    }
    None
}

pub(super) struct Anchor<'a> {
    pub tokens: &'a [u32],
    pub bytes: u64,
    pub tick: u64,
}

pub(super) fn victim(anchors: &[Anchor<'_>], prefix: &[u32]) -> Option<usize> {
    anchors
        .iter()
        .enumerate()
        .min_by_key(|(_, a)| {
            (
                a.tokens.len() < prefix.len() && prefix.starts_with(a.tokens),
                a.tick,
            )
        })
        .map(|(i, _)| i)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Admission {
    Refuse,
    Spare,
    Replace(usize),
}

pub(super) fn admit_short(
    anchors: &[Anchor<'_>],
    page: usize,
    capacity: usize,
    occupied: u64,
    budget: u64,
    short_budget: u64,
    needed: u64,
) -> Admission {
    if needed > budget || needed > short_budget || occupied > budget {
        return Admission::Refuse;
    }
    let mut oldest = None;
    let mut used = 0;
    let mut count = 0;
    for (i, a) in anchors
        .iter()
        .enumerate()
        .filter(|(_, a)| a.tokens.len() < page)
    {
        if a.bytes > occupied - used {
            return Admission::Refuse;
        }
        used += a.bytes;
        count += 1;
        if oldest.is_none_or(|(_, tick, _)| a.tick < tick) {
            oldest = Some((i, a.tick, a.bytes));
        }
    }
    let fits = |freed| occupied - freed <= budget - needed && used - freed <= short_budget - needed;
    if count < 4 && anchors.len() < capacity && fits(0) {
        return Admission::Spare;
    }
    match oldest {
        Some((i, _, bytes)) if fits(bytes) => Admission::Replace(i),
        _ => Admission::Refuse,
    }
}

#[test]
fn equal_cuts_with_different_reductions_miss() {
    let grid = Grid {
        cap: 4096,
        page: 512,
        fused: true,
        asynchronous: true,
        align: true,
    };
    let end = 25692;
    let cut = boundary(end, 512, 0, end);
    assert_eq!(cut, 25600);
    let wide = grid.plan(end, 0, 8192, cut, 0, false).unwrap();
    let narrow = grid.plan(end, 0, 512, cut, 0, false).unwrap();
    let saved = widths::<64>(&wide, end, cut).unwrap();
    assert_ne!(widths::<64>(&narrow, end, cut).unwrap(), saved);
    assert_eq!(widths::<16>(&wide, end, cut), None);
    assert_eq!(wide.last().unwrap().rows, 92);
    assert_eq!(boundary(25663, 512, 0, end), 25088);
    assert_eq!(boundary(25664, 512, 0, end), cut);
    assert_eq!(boundary(25664, 512, cut, end), 0);
    assert!(grid.plan(32767, 0, 8192, 0, 0, false).is_none());
    assert!(grid.plan(131071, 0, 8192, 0, 0, true).is_none());
    assert!(grid.plan(25692, 25692, 8192, 0, 0, false).is_none());
}

#[test]
fn protect_ancestors_and_reject_inconsistent_charges() {
    let anchors = [
        Anchor {
            tokens: &[1, 2],
            bytes: 5,
            tick: 1,
        },
        Anchor {
            tokens: &[4],
            bytes: 5,
            tick: 2,
        },
    ];
    assert_eq!(victim(&anchors, &[1, 2, 3]), Some(1));
    assert_eq!(
        admit_short(&anchors, 2, 2, 10, 10, 5, 5),
        Admission::Replace(1)
    );
    assert_eq!(admit_short(&anchors, 3, 2, 9, 10, 5, 5), Admission::Refuse);
    assert_eq!(admit_short(&anchors, 3, 3, 10, 11, 11, 1), Admission::Spare);
}

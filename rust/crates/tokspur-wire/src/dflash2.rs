//! DFlash2 row and tap budgets shared by the launcher, server and worker handshake.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyRows {
    All,
    Auto,
    Budget,
    Auto8,
    Budget8,
}

impl VerifyRows {
    pub fn parse(name: &[u8]) -> Option<Self> {
        match name {
            b"all" => Some(Self::All),
            b"auto" => Some(Self::Auto),
            b"budget" => Some(Self::Budget),
            b"auto8" => Some(Self::Auto8),
            b"budget8" => Some(Self::Budget8),
            _ => None,
        }
    }

    pub fn capped(self) -> bool {
        matches!(self, Self::Auto8 | Self::Budget8)
    }

    /// An eight-row pass reserves one row for the anchor. The measured controller can vary the draft count.
    pub fn permits(self, drafts: u32, measured: bool) -> bool {
        !self.capped() || (drafts == 7 && !measured)
    }
}

/// Upper bound for both DFlash2 tap banks in speculative_controls.hpp.
pub fn tap_budget(capacity: u32, rows: u32) -> Option<u64> {
    if !matches!(rows, 8 | 16) {
        return None;
    }
    let mib = match capacity {
        0 | 8 => u64::from(rows),
        512 => 48,
        1024 => 64,
        2048 => 160,
        4096 => 224,
        _ => return None,
    };
    Some(mib << 20)
}

#[cfg(test)]
mod tests {
    use super::VerifyRows;

    #[test]
    fn capped_rows_have_exactly_seven_drafts() {
        for mode in [VerifyRows::Auto8, VerifyRows::Budget8] {
            for n in 1..=15 {
                assert_eq!(mode.permits(n, false), n == 7);
                assert!(!mode.permits(n, true));
            }
        }
        for mode in [VerifyRows::All, VerifyRows::Auto, VerifyRows::Budget] {
            assert!(mode.permits(15, true));
        }
        for name in [b"".as_slice(), b"Auto8", b"auto8\0", b"budget8 ", b"\xff"] {
            assert_eq!(VerifyRows::parse(name), None);
        }
    }
}

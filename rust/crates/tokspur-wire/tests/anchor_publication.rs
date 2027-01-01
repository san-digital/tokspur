//! Compare the point at which accepted draft tokens and a pending correction become visible. Sampling stays with the caller.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use tokspur_wire::mtp_wire::round_committed_prefix;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Token {
    id: u32,
    logit: f32,
    accepted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    AcceptedStop,
    Pending(Token),
}

#[derive(Debug, PartialEq)]
struct Publication {
    prefix: u32,
    emitted: u32,
    end: End,
}

struct Decision<'a> {
    prefix: u32,
    vocabulary: u32,
    proposed: u32,
    accepted: u32,
    tokens: &'a [Token],
    accepted_stop: bool,
    stopped: bool,
}

impl Decision<'_> {
    fn prepare(&self, base: u32, rows: u32, context: u32) -> Option<Publication> {
        let prefix = round_committed_prefix(base, self.proposed, self.accepted, context)?;
        if !matches!(
            context,
            8192 | 32768 | 65536 | 131072 | 262144 | 524288 | 1048576
        ) || base >= context
            || self.prefix != base + 1
            || !matches!(rows, 4 | 8 | 16)
            || self.proposed >= rows
            || self.tokens.len() != self.accepted as usize + usize::from(!self.accepted_stop)
            || (self.accepted_stop && (!self.stopped || self.accepted == 0))
        {
            return None;
        }
        for (i, t) in self.tokens.iter().enumerate() {
            if t.accepted != (i < self.accepted as usize)
                || t.id >= self.vocabulary
                || !t.logit.is_finite()
            {
                return None;
            }
        }
        // A bonus can itself be a stop. It is still pending until the next round consumes it.
        let end = if self.accepted_stop {
            End::AcceptedStop
        } else {
            End::Pending(*self.tokens.last()?)
        };
        Some(Publication {
            prefix,
            emitted: prefix - base,
            end,
        })
    }
}

#[derive(Default)]
struct Carry(Option<(u32, Token)>);

impl Carry {
    fn publish(&mut self, result: Publication) {
        self.0 = match result.end {
            End::AcceptedStop => None,
            End::Pending(token) => Some((result.prefix, token)),
        };
    }

    fn peek(&self, prefix: u32) -> Result<Option<Token>, Stale> {
        match self.0 {
            Some((at, _)) if at != prefix => Err(Stale),
            _ => Ok(self.0.map(|(_, t)| t)),
        }
    }

    fn clear(&mut self) -> bool {
        self.0.take().is_some()
    }
}

#[derive(Debug, PartialEq)]
struct Stale;

const ACCEPT: Token = Token {
    id: 3,
    logit: 1.0,
    accepted: true,
};
const BONUS: Token = Token {
    id: 7,
    logit: -0.5,
    accepted: false,
};

#[test]
fn pending_stop_is_invisible_until_consumed() {
    let round = Decision {
        prefix: 101,
        vocabulary: 8,
        proposed: 1,
        accepted: 1,
        tokens: &[ACCEPT, BONUS],
        accepted_stop: false,
        stopped: true,
    };
    let result = round.prepare(100, 8, 32768).unwrap();
    assert_eq!(
        result,
        Publication {
            prefix: 102,
            emitted: 2,
            end: End::Pending(BONUS)
        }
    );
    let mut carry = Carry::default();
    carry.publish(result);
    assert_eq!(carry.peek(101), Err(Stale));
    assert_eq!(carry.peek(102), Ok(Some(BONUS)));
    let accepted_stop = Decision {
        prefix: 103,
        accepted_stop: true,
        tokens: &[ACCEPT],
        ..round
    };
    carry.publish(accepted_stop.prepare(102, 16, 32768).unwrap());
    assert_eq!(carry.peek(104), Ok(None));
    assert!(!carry.clear());
}

#[test]
fn rejected_or_abandoned_round_preserves_the_previous_anchor() {
    let mut carry = Carry::default();
    let round = Decision {
        prefix: 8189,
        vocabulary: 8,
        proposed: 2,
        accepted: 0,
        tokens: &[BONUS],
        accepted_stop: false,
        stopped: false,
    };
    carry.publish(round.prepare(8188, 8, 8192).unwrap());
    let next = Decision {
        prefix: 8190,
        tokens: &[ACCEPT, ACCEPT, BONUS],
        accepted: 2,
        ..round
    };
    assert!(next.prepare(8189, 8, 8192).is_some());
    assert_eq!(carry.peek(8189), Ok(Some(BONUS)));
    assert!(
        Decision {
            prefix: 8191,
            ..next
        }
        .prepare(8190, 8, 8192)
        .is_none()
    );
    assert!(next.prepare(u32::MAX, 8, 8192).is_none());
    assert_eq!(carry.peek(8189), Ok(Some(BONUS)));
    assert!(carry.clear());
    assert!(!carry.clear());
}

#[test]
#[ignore = "Run rust/tools/diff/anchor_publication.sh for the native comparison"]
fn native_publications() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let mut child = Command::new(std::env::var_os("TOKSPUR_ANCHOR_REFERENCE").unwrap())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut counts = [0_usize; 3];
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let mut words = line
            .split_ascii_whitespace()
            .map(|s| s.parse::<u32>().unwrap());
        let [
            base,
            rows,
            context,
            prefix,
            vocabulary,
            proposed,
            accepted,
            stop,
            stopped,
            len,
        ] = std::array::from_fn(|_| words.next().unwrap());
        let tokens: Vec<_> = (0..len)
            .map(|_| Token {
                id: words.next().unwrap(),
                logit: f32::from_bits(words.next().unwrap()),
                accepted: words.next().unwrap() != 0,
            })
            .collect();
        let round = Decision {
            prefix,
            vocabulary,
            proposed,
            accepted,
            tokens: &tokens,
            accepted_stop: stop != 0,
            stopped: stopped != 0,
        };
        let Some(result) = round.prepare(base, rows, context) else {
            assert_eq!(words.next(), None, "Rust refused {line}");
            counts[0] += 1;
            continue;
        };
        let mut carry = Carry::default();
        let mut actual = vec![
            result.prefix,
            result.emitted,
            u32::from(result.end == End::AcceptedStop),
        ];
        let at = result.prefix;
        carry.publish(result);
        if let Some(token) = carry.peek(at).unwrap() {
            counts[1] += 1;
            actual.extend([token.id, token.logit.to_bits()]);
        } else {
            counts[2] += 1;
        }
        actual.extend([
            u32::from(carry.peek(at - 1).is_err()),
            u32::from(carry.clear()),
            u32::from(carry.clear()),
        ]);
        assert_eq!(words.collect::<Vec<_>>(), actual, "{line}");
    }
    assert!(child.wait().unwrap().success());
    assert_eq!(counts, [20_510, 910, 355]);
    #[allow(clippy::print_stderr)]
    {
        eprintln!("Refused, pending, accepted stop {counts:?}");
    }
}

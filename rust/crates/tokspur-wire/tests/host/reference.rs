//! Compare each decision with the worker on the same inputs. The reference provides numeric fixtures and never reads a model.

use super::{draft, group, owner, prefix};
use owner::{Failure, Store};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use tokspur_wire::dflash2::VerifyRows;

struct Bank {
    value: [usize; 10],
    read_error: bool,
    faults: usize,
    writes: usize,
    resets: usize,
}

impl Store for Bank {
    type Image = [usize; 10];

    fn snapshot(&self) -> Result<Self::Image, Failure> {
        if self.read_error && self.value[1] != 0 {
            Err(Failure::Refused)
        } else {
            Ok(self.value)
        }
    }

    fn write(&mut self, image: &Self::Image) -> Result<(), Failure> {
        // The C++ fixture changes both the position and first payload byte before it reports a failed write.
        self.value[..3].copy_from_slice(&image[..3]);
        if image[1] == 0 {
            self.value = *image;
            self.resets += 1;
            return Ok(());
        }
        self.writes += 1;
        let fault = self.faults % 3;
        self.faults /= 3;
        match fault {
            0 => {
                self.value = *image;
                Ok(())
            }
            1 => Err(Failure::Refused),
            _ => Err(Failure::Interrupted),
        }
    }
}

fn restore(empty: bool, read: usize, code: usize) -> Vec<usize> {
    let bank = |value, participant, faults| Bank {
        value,
        read_error: read == participant,
        faults,
        writes: 0,
        resets: 0,
    };
    let mut t = bank(
        if empty {
            [0; 10]
        } else {
            [0, 12, 2, 2, 2, 2, 2, 2, 2, 2]
        },
        1,
        code % 9,
    );
    let mut d = bank(
        if empty {
            [7, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        } else {
            [7, 5, 3, 3, 3, 3, 3, 3, 3, 3]
        },
        2,
        code / 9,
    );
    let status = match owner::restore(
        &mut t,
        &mut d,
        &[0, 512, 10, 11, 12, 13, 14, 15, 16, 17],
        &[1, 511, 20, 21, 22, 23, 24, 25, 26, 27],
    ) {
        Ok(()) => 0,
        Err(Failure::Refused) => 1,
        Err(Failure::Interrupted) => 2,
        Err(Failure::InvalidState) => 3,
    };
    let mut out = vec![
        status, t.writes, d.writes, t.resets, d.resets, t.value[1], d.value[0], d.value[1],
    ];
    out.extend(&t.value[2..]);
    out.extend(&d.value[2..]);
    out
}

#[test]
fn a_partial_draft_write_cannot_publish_a_new_target() {
    for (code, expected) in [(9, 1), (18, 2)] {
        let result = restore(false, 0, code);
        assert_eq!(result[..8], [expected, 2, 2, 0, 0, 12, 7, 5]);
        assert_eq!(result[8..16], [2; 8]);
        assert_eq!(result[16..], [3; 8]);
    }
    assert_eq!(restore(false, 0, 12)[..3], [3, 2, 2]);
    assert_eq!(restore(true, 0, 1)[..8], [1, 1, 0, 1, 1, 0, 7, 0]);
    assert_eq!(restore(false, 2, 0)[..3], [1, 0, 0]);
}

fn packing(p: &[usize]) -> Vec<usize> {
    let widths: Vec<_> = p[3..].iter().map(|&w| w as u8).collect();
    let bound = (p[1] < widths.len()).then_some(p[1]);
    let passes = group::plan(&widths, p[0] as u8, bound, p[2] != 0).unwrap();
    let mut out = vec![passes.groups().len()];
    for group in passes.groups() {
        let group = group.as_slice();
        out.push(group.len());
        out.extend(group);
    }
    out.push(passes.solo.as_slice().len());
    out.extend(passes.solo.as_slice());
    out.extend(passes.single.as_slice());
    out
}

fn prefill(p: &[usize]) -> Vec<usize> {
    let &[length, cap, packet, flags, inherited, cut, shared] = p else {
        panic!()
    };
    let grid = prefix::Grid {
        cap,
        page: 512,
        fused: flags & 1 != 0,
        asynchronous: flags & 2 != 0,
        align: flags & 4 != 0,
    };
    let chunks = grid
        .plan(length, inherited, packet, cut, shared, length > 32766)
        .unwrap();
    let mut out: Vec<_> = chunks.iter().flat_map(|c| [c.rows, c.after]).collect();
    if inherited == 0 {
        let page = prefix::widths::<16>(&chunks, length, cut.min(4096));
        let edit = prefix::widths::<64>(&chunks, length, cut);
        out.extend([page.is_some() as usize, edit.is_some() as usize]);
        out.extend(
            page.into_iter()
                .flatten()
                .chain(edit.into_iter().flatten())
                .map(|x| x as usize),
        );
    }
    out
}

fn admission(p: &[usize]) -> Vec<usize> {
    let (items, rest) = p[4..].as_chunks::<4>();
    assert!(rest.is_empty());
    let ids: Vec<_> = items
        .iter()
        .map(|item| vec![item[1] as u32; item[0]])
        .collect();
    let anchors: Vec<_> = items
        .iter()
        .zip(&ids)
        .map(|(item, tokens)| prefix::Anchor {
            tokens,
            bytes: item[2] as u64,
            tick: item[3] as u64,
        })
        .collect();
    let victim = prefix::victim(&anchors, &[1; 4]).unwrap();
    let decision = prefix::admit_short(
        &anchors,
        4,
        6,
        p[0] as u64,
        p[1] as u64,
        p[2] as u64,
        p[3] as u64,
    );
    use prefix::Admission::*;
    match decision {
        Refuse => vec![victim, 0, anchors.len()],
        Spare => vec![victim, 1, anchors.len()],
        Replace(index) => vec![victim, 1, index],
    }
}

fn draft_case(kind: &str, name: &str, p: &[usize]) -> Vec<usize> {
    let p = p.iter().map(|&v| v as u32).collect::<Vec<_>>();
    match (kind, p.as_slice()) {
        ("rows", &[k, measured, streak]) => {
            let Some(mode) = VerifyRows::parse(name.as_bytes()) else {
                return vec![];
            };
            if !mode.permits(k, measured != 0) {
                return vec![];
            }
            let limit = if mode.capped() || streak == 0 { k } else { 15 };
            vec![
                (mode != VerifyRows::All) as usize,
                matches!(mode, VerifyRows::Auto | VerifyRows::Auto8) as usize,
                mode.capped() as usize,
                limit as usize,
            ]
        }
        ("taps", &[cap, slots, width, rows, bf]) => {
            let Some(budget) = draft::tap_budget(cap, rows) else {
                return vec![];
            };
            let mut out = vec![budget as usize];
            if let Some(t) = draft::taps(cap, slots, width, rows, bf != 0, budget) {
                out.extend([
                    t.capacity as usize,
                    t.known_bytes as usize,
                    t.verify_bytes as usize,
                ]);
            }
            out
        }
        ("commit", &[rows, rest, frontier, fork]) => {
            let c = draft::commit(rows, rest, frontier, [2048, fork, 24576, 25600], 2048);
            vec![c.skip as usize, c.discard_pending as usize]
        }
        _ => panic!("unexpected input {kind} {p:?}"),
    }
}

#[test]
#[ignore = "Run rust/tools/diff/host.sh to compile the native reference"]
fn native_reference() {
    let mut child = Command::new(std::env::var_os("TOKSPUR_HOST_REFERENCE").unwrap())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let source = BufReader::new(child.stdout.take().unwrap());
    let family = owner::Family::default();
    let mut leases = [const { None }; 8];
    let mut counts = BTreeMap::<String, usize>::new();
    for (index, line) in source.lines().enumerate() {
        let line = line.unwrap();
        let (input, expected) = line.split_once('|').unwrap();
        let mut words = input.split_ascii_whitespace();
        let kind = words.next().unwrap();
        *counts.entry(kind.to_owned()).or_default() += 1;
        let name = if kind == "rows" {
            words.next().unwrap()
        } else {
            ""
        };
        let number = |s: &str| s.parse::<usize>().unwrap();
        let p = words.map(number).collect::<Vec<_>>();
        let result = match kind {
            "group" => packing(&p),
            "prefill" => prefill(&p),
            "admit" => admission(&p),
            "cut" => vec![prefix::boundary(p[0], p[1], p[2], p[3])],
            "lease" => {
                let slot = p[0];
                let ok = if p[1] != 0 {
                    if let Some(lease) = family.acquire(slot as u32, p[2] as u32) {
                        assert!(leases[slot].replace(lease).is_none());
                        true
                    } else {
                        false
                    }
                } else {
                    leases.get_mut(slot).and_then(Option::take).is_some()
                };
                let state = family.state();
                vec![
                    ok as usize,
                    state.epoch as usize,
                    state.cut as usize,
                    state.mask as usize,
                ]
            }
            "restore" => restore(p[0] != 0, p[1], p[2]),
            _ => draft_case(kind, name, &p),
        };
        let expected = expected
            .split_ascii_whitespace()
            .map(number)
            .collect::<Vec<_>>();
        assert_eq!(result, expected, "case {} {input}", index + 1);
    }
    assert!(child.wait().unwrap().success());
    assert!(matches!(counts["group"], 759_632 | 1_104_496));
    for (key, expected) in [
        ("admit", 2048),
        ("commit", 500),
        ("cut", 1260),
        ("lease", 4096),
        ("prefill", 1392),
        ("restore", 486),
        ("rows", 144),
        ("taps", 672),
    ] {
        assert_eq!(counts[key], expected, "reference coverage for {key}");
    }
    #[allow(clippy::print_stderr)]
    {
        eprintln!("Native comparisons {counts:?}");
    }
}

#[test]
#[ignore = "Requires the private four-client receipts"]
fn recorded_groups() {
    use tokspur_json::{Json, parse_json};
    fn field<'a>(value: &'a Json, key: &str) -> &'a Json {
        value.find(key).unwrap().unwrap()
    }
    let root = std::path::PathBuf::from(std::env::var_os("TOKSPUR_HOST_RECEIPTS").unwrap());
    for run in ["p2_order4", "p2_order5de"] {
        let path = root.join(format!("{run}_independent_4client_attribution.json"));
        let receipt = parse_json(&std::fs::read(path).unwrap()).unwrap();
        for model in ["qwen4", "flash"] {
            let capture = field(field(&receipt, "models"), model);
            let calls = field(capture, "leader_call_widths").array().unwrap();
            let stats = field(
                capture,
                "native_grouped_decode_subpass_attribution_across_4_groups",
            );
            let mut passes = [0_u64; 4];
            let mut packed_rows = [0_u64; 8];
            let mut packed = 0_u64;
            let mut solo = 0_u64;
            let mut single = 0_u64;
            let mut wide = 0;
            for call in calls {
                let widths: Vec<u8> = call
                    .array()
                    .unwrap()
                    .iter()
                    .map(|v| v.unsigned_integer().unwrap().try_into().unwrap())
                    .collect();
                let p = group::plan(&widths, 8, None, true).unwrap();
                passes
                    [p.groups().len() + p.solo.as_slice().len() + p.single.as_slice().len() - 1] +=
                    1;
                for g in p.groups() {
                    let rows = g
                        .as_slice()
                        .iter()
                        .map(|&i| widths[i] as usize)
                        .sum::<usize>();
                    packed_rows[rows - 1] += 1;
                }
                packed += p.groups().len() as u64;
                solo += p.solo.as_slice().len() as u64;
                single += p.single.as_slice().len() as u64;
                let w = group::plan(&widths, 16, None, true).unwrap();
                wide += w.groups().len() + w.solo.as_slice().len() + w.single.as_slice().len();
            }
            let count = |key| field(stats, key).unsigned_integer().unwrap();
            assert_eq!(count("unique_live_group_round_calls"), calls.len() as u64);
            assert_eq!(packed, count("packed_verify_subpasses"));
            assert_eq!(
                solo,
                count("solo_overflow_verify_subpasses") + count("unpaired_solo_verify_subpasses")
            );
            assert_eq!(single, count("single_token_subpasses"));
            let total = packed + solo + single;
            assert_eq!(total, count("total_gpu_verify_subpasses"));
            for (key, suffix, bins) in [
                (
                    "subpasses_per_group_call_hist",
                    "subpass",
                    passes.as_slice(),
                ),
                (
                    "packed_subpass_total_rows_hist",
                    "rows",
                    packed_rows.as_slice(),
                ),
            ] {
                for (i, &actual) in bins.iter().enumerate() {
                    let name = format!("{}_{suffix}", i + 1);
                    let expected = field(field(stats, key), &name).unsigned_integer().unwrap();
                    assert_eq!(actual, expected, "{run} {model} {key} {name}");
                }
            }
            #[allow(clippy::print_stderr)]
            {
                eprintln!(
                    "{run} {model} {} calls, {total} recorded passes, {wide} simulated at 16 rows",
                    calls.len()
                );
            }
        }
    }
}

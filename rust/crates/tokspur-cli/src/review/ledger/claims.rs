//! Match each guarded assertion to a single attributed passage. Neither the
//! actor nor the polarity may be borrowed from another sentence or citation.

use super::{
    EvidenceSpan, RubricGuards, ascii_lower_normalized, contains_word_seq,
    has_approval_authority_claim, has_choice_authority_claim, has_control_assertion,
    has_decision_authority_claim, has_en_clause_scope, has_en_no_cap, has_explicit_no_cap,
    has_express_approval_authority, has_express_choice_authority, has_express_decision_authority,
    has_referral_or_reporting, tokenize_english_words,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Party {
    Customer,
    Supplier,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Claim {
    Unlimited,
    Control,
    Decision,
    Choice,
    Approval,
}

impl Claim {
    fn predicate(self, word: &str) -> bool {
        match self {
            Self::Unlimited => {
                matches!(word, "uncapped" | "unlimited" | "cap" | "limit" | "capped")
            }
            Self::Control => matches!(word, "control" | "controls" | "controlled"),
            Self::Decision => matches!(
                word,
                "decision"
                    | "decide"
                    | "decides"
                    | "determination"
                    | "determine"
                    | "determines"
                    | "adjudicate"
                    | "adjudicates"
                    | "rule"
                    | "rules"
            ),
            Self::Choice => [
                "choos", "chos", "choice", "select", "designat", "appoint", "nominat",
            ]
            .iter()
            .any(|v| word.starts_with(v)),
            Self::Approval => ["approv", "consent", "veto", "authoris", "authoriz"]
                .iter()
                .any(|v| word.starts_with(v)),
        }
    }

    fn japanese_terms(self) -> &'static [&'static str] {
        match self {
            Self::Unlimited => &["無制限", "上限", "限度額"],
            Self::Control => &["管理下", "支配下"],
            Self::Decision => &["判断", "決定", "裁定", "確定"],
            Self::Choice => &["選定", "選択", "指定", "指名"],
            Self::Approval => &["承認", "承諾", "同意", "許可", "認可"],
        }
    }

    fn error(self, referral: bool) -> &'static str {
        match self {
            Self::Unlimited => {
                "The evidence does not state unlimited liability. Describe any missing cap as an omission in this clause."
            }
            Self::Control => {
                "The evidence does not establish who controls the cause. Describe the contractual allocation of risk."
            }
            Self::Decision if referral => {
                "The evidence describes referral or reporting. State the referral and its risk without assigning decision authority."
            }
            _ => {
                "The evidence does not state who may choose, approve or decide. Check the party and any limits on its authority."
            }
        }
    }
}

fn english_party(word: &str) -> Option<Party> {
    match word.trim_end_matches("'s") {
        "supplier" | "vendor" => Some(Party::Supplier),
        "customer" | "buyer" => Some(Party::Customer),
        _ => None,
    }
}

fn actor(kind: Claim, raw: &str, words: &[&str]) -> Option<Party> {
    if let Some(i) = words.iter().position(|word| kind.predicate(word)) {
        // A passive grant names the actor after the predicate. For an active
        // grant or possessive approval, use the party before the predicate.
        let tail = &words[i + 1..];
        if let Some(j) = tail
            .iter()
            .take(4)
            .position(|w| matches!(*w, "by" | "with" | "to" | "in"))
            && (tail[j] == "by"
                || matches!(
                    words[i],
                    "decision" | "selection" | "choice" | "approval" | "consent"
                ))
        {
            let mut after = tail[j + 1..].iter().copied().skip_while(|w| *w == "the");
            if let Some(party) = after.next().and_then(english_party) {
                return Some(party);
            }
        }
        return words[..i].iter().rev().find_map(|word| english_party(word));
    }
    let i = kind
        .japanese_terms()
        .iter()
        .filter_map(|term| raw.find(term))
        .min()?;
    let tail = &raw[i..];
    let delegated = ["委ね", "付与", "一任", "与え", "留保", "専権"]
        .iter()
        .any(|term| tail.contains(term));
    if delegated {
        for (name, party) in [('甲', Party::Customer), ('乙', Party::Supplier)] {
            if tail.split_once(name).is_some_and(|(_, rest)| {
                rest.starts_with('に') || rest.starts_with("の代表取締役に")
            }) {
                return Some(party);
            }
        }
    }
    let before = &raw[..i];
    before
        .rmatch_indices(['甲', '乙'])
        .find_map(|(pos, party)| {
            let rest = &before[pos + party.len()..];
            let owner = rest.starts_with('の')
                && (matches!(kind, Claim::Unlimited | Claim::Control)
                    || rest.starts_with("の代表取締役が")
                    || matches!(
                        rest,
                        "の" | "の書面"
                            | "の事前"
                            | "の事前の書面"
                            | "のみが"
                            | "の裁量で"
                            | "の自由裁量で"
                            | "の単独で"
                            | "の一方的判断で"
                    ));
            (owner || rest.starts_with(['は', 'が']) || delegated && rest.starts_with('に'))
                .then_some(if party == "甲" {
                    Party::Customer
                } else {
                    Party::Supplier
                })
        })
}

// Attribute only direct statements by a named external source. Contract
// language takes precedence even inside a discussion of policy.
fn external(raw: &str, words: &[&str]) -> bool {
    if words.iter().any(|w| {
        matches!(
            w.trim_end_matches("'s"),
            "agreement" | "contract" | "contractual" | "clause" | "review"
        )
    }) || ["契約", "本条", "条文"].iter().any(|t| raw.contains(t))
    {
        return false;
    }
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    matches!(
        words,
        [
            "policy" | "statute" | "standard" | "law",
            "states"
                | "says"
                | "requires"
                | "provides"
                | "specifies"
                | "mandates"
                | "permits"
                | "allows"
                | "grants"
                | "imposes",
            ..
        ] | [
            "under",
            "the",
            "policy" | "statute" | "standard" | "law",
            ..
        ] | [
            "according",
            "to",
            "the",
            "policy" | "statute" | "standard" | "law",
            ..
        ]
    ) || [
        "社内方針",
        "社内基準",
        "社内規程",
        "社内規定",
        "規程",
        "方針",
        "基準",
        "法令",
        "法律",
        "ポリシー",
        "民法",
    ]
    .iter()
    .any(|name| {
        raw.strip_prefix(name).is_some_and(|rest| {
            ["は", "が", "では", "によれば", "によると", "上"]
                .iter()
                .any(|s| rest.starts_with(s))
        })
    })
}

fn segments(text: &str) -> String {
    let mut text = ascii_lower_normalized(text)
        .replace("委託者", "甲")
        .replace("発注者", "甲")
        .replace("顧客", "甲")
        .replace("受託者", "乙")
        .replace("受注者", "乙")
        .replace("供給者", "乙");
    // A comma immediately after the source introduction belongs to the
    // following assertion. Other commas separate assertions.
    for prefix in [
        "under the policy",
        "under the statute",
        "under the standard",
        "under the law",
        "according to the policy",
        "according to the statute",
        "according to the standard",
        "according to the law",
        "によれば",
        "によると",
        "規程では",
        "方針では",
        "基準では",
    ] {
        if text.contains(prefix) {
            text = text
                .replace(&format!("{prefix},"), &format!("{prefix} "))
                .replace(&format!("{prefix}、"), prefix);
        }
    }
    for marker in [
        " whereas ",
        " while ",
        " but ",
        " however ",
        " and ",
        "であるが",
        "一方で",
        "一方、",
        "これに対し",
        "しかし",
        "だが",
        "のに対し",
    ] {
        if text.contains(marker) {
            text = text.replace(marker, "\n");
        }
    }
    text
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Assertion {
    kind: Claim,
    party: Option<Party>,
    negated: bool,
}

fn assertions(raw: &str, guards: &RubricGuards, evidence: bool, mut emit: impl FnMut(Assertion)) {
    let normal = raw.replace("甲は", "甲が").replace("乙は", "乙が");
    let mut words = tokenize_english_words(&normal);
    // Strip a denial only for predicate recognition. Retain its sign when
    // comparing the resulting assertion. "No upper limit" is affirmative.
    let no_power = words.windows(2).any(|w| {
        matches!(
            w,
            [
                "no",
                "right"
                    | "power"
                    | "authority"
                    | "discretion"
                    | "approval"
                    | "consent"
                    | "choice"
                    | "control"
                    | "decision"
            ]
        )
    });
    let denial = |w: &str| {
        matches!(w, "not" | "never" | "cannot") || w.ends_with("n't") || (no_power && w == "no")
    };
    let negated = words.iter().any(|w| denial(w))
        || [
            "ではない",
            "ではなく",
            "ではありません",
            "でありません",
            "でない",
            "できない",
            "できません",
            "を有さない",
            "を有しない",
            "を負わない",
            "を要しない",
            "管理下にない",
            "支配下にない",
            "権限がない",
            "権限はない",
            "権がない",
            "権はない",
            "認められない",
            "選択しない",
            "選定しない",
            "決定しない",
            "承認しない",
            "承認は不要",
            "承認が不要",
            "承諾は不要",
            "承諾が不要",
            "委ねられていない",
        ]
        .iter()
        .any(|n| normal.contains(n));
    if negated {
        words.retain(|w| !denial(w));
    }
    let affirmative;
    let raw = if negated {
        affirmative = normal
            .replace("できない", "できる")
            .replace("できません", "できる")
            .replace("は不要", "が必要")
            .replace("が不要", "が必要")
            .replace("を有しない", "を有する")
            .replace("を有さない", "を有する")
            .replace("を要しない", "を要する")
            .replace("しない", "する")
            .replace("にない", "にある");
        affirmative.as_str()
    } else {
        &normal
    };
    let words = &words;
    let mut add = |kind, negated| {
        emit(Assertion {
            kind,
            party: actor(kind, raw, words),
            negated,
        })
    };
    if guards.require_express_cap_for_unlimited {
        if has_explicit_no_cap(raw, words)
            || !evidence && has_en_no_cap(words) && !has_en_clause_scope(words)
        {
            add(Claim::Unlimited, negated);
        } else if words.contains(&"capped")
            || contains_word_seq(words, &["subject", "to", "a", "cap"])
            || contains_word_seq(words, &["sets", "a", "cap"])
            || contains_word_seq(words, &["imposes", "a", "cap"])
            || [
                "上限がある",
                "上限を設ける",
                "上限を定める",
                "上限を設けている",
                "上限を定めている",
            ]
            .iter()
            .any(|s| raw.contains(s))
        {
            add(Claim::Unlimited, !negated);
        }
    }
    if guards.forbid_fault_attribution && has_control_assertion(raw, words) {
        add(Claim::Control, negated);
    }
    if guards.require_express_authority {
        if has_decision_authority_claim(raw, words)
            || evidence && has_express_decision_authority(raw, words)
        {
            add(Claim::Decision, negated);
        }
        if has_choice_authority_claim(raw, words)
            || evidence && has_express_choice_authority(raw, words)
        {
            add(Claim::Choice, negated);
        }
        if has_approval_authority_claim(raw, words)
            || evidence && has_express_approval_authority(raw, words)
        {
            add(Claim::Approval, negated);
        }
    }
}

pub(super) fn check(
    issue: &str,
    contract: &[&EvidenceSpan],
    references: &[&EvidenceSpan],
    guards: &RubricGuards,
) -> Result<(), String> {
    const BREAKS: &[char] = &['.', ';', ',', '\n', '。', '；', '、', '，'];
    if !guards.require_express_cap_for_unlimited
        && !guards.forbid_fault_attribution
        && !guards.require_express_authority
    {
        return Ok(());
    }
    let mut needed = Vec::new();
    for part in segments(issue)
        .split(BREAKS)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let policy = external(part, &tokenize_english_words(part));
        assertions(part, guards, false, |a| {
            if !needed.contains(&(policy, a)) {
                needed.push((policy, a));
            }
        });
    }
    if needed.is_empty() {
        return Ok(());
    }
    let mut referral = false;
    for (policy, cited) in [(false, contract), (true, references)] {
        for span in cited {
            for part in segments(&span.quote)
                .split(BREAKS)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let words = tokenize_english_words(part);
                if !policy && external(part, &words) {
                    continue;
                }
                referral |= has_referral_or_reporting(part, &words);
                assertions(part, guards, true, |fact| {
                    needed.retain(|&(source, claim)| {
                        !(source == policy
                            && fact.kind == claim.kind
                            && fact.negated == claim.negated
                            && (claim.party.is_none() || fact.party == claim.party))
                    });
                });
                if needed.is_empty() {
                    return Ok(());
                }
            }
        }
    }
    Err(needed[0].1.kind.error(referral).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::review::ledger::clause_evidence;

    fn accepted(contract: &str, reference: Option<&str>, issue: &str) -> bool {
        let clause = clause_evidence("1", "Terms", contract, false).unwrap();
        let policy = reference.map(|s| clause_evidence("2", "Policy", s, false).unwrap());
        let refs: Vec<_> = policy.iter().flat_map(|r| &r.spans).collect();
        check(
            issue,
            &clause.spans.iter().collect::<Vec<_>>(),
            &refs,
            &RubricGuards::default(),
        )
        .is_ok()
    }

    #[test]
    fn a_grant_must_have_the_right_party_and_polarity_in_the_same_sentence() {
        for (claim, grant, opposite, denial) in [
            (
                "The Supplier controls staffing.",
                "The Vendor controls staffing.",
                "The Customer controls staffing.",
                "Staffing is not under the Supplier's control.",
            ),
            (
                "The Supplier does not control staffing.",
                "Staffing is not controlled by the Vendor.",
                "The Customer does not control staffing.",
                "Staffing is within the Supplier's control.",
            ),
            (
                "The Supplier's approval is required.",
                "Only the Vendor may approve.",
                "Only the Buyer may approve.",
                "The Supplier has no approval rights.",
            ),
            (
                "The Customer may choose the bank.",
                "The Buyer may choose the bank.",
                "The Vendor may choose the bank.",
                "The Customer may not choose the bank.",
            ),
            (
                "The Customer decides all appeals.",
                "The Buyer may decide all appeals.",
                "The Supplier may decide all appeals.",
                "The Customer has no right to decide all appeals.",
            ),
            (
                "Release requires the Supplier's written approval.",
                "Only the Vendor may approve release.",
                "Only the Customer may approve release.",
                "The Supplier cannot approve release.",
            ),
            (
                "Shortages are within the Supplier's control.",
                "Shortages are within the Vendor's control.",
                "Shortages are within the Buyer's control.",
                "Shortages are not within the Supplier's control.",
            ),
            (
                "The Supplier's indemnity is unlimited.",
                "The Vendor's indemnity has no upper limit.",
                "The Buyer's indemnity is uncapped.",
                "The Supplier's indemnity is not uncapped.",
            ),
            (
                "甲が銀行を選定する。",
                "委託者が銀行を選定できる。",
                "受注者が銀行を選定する。",
                "発注者は銀行を選定できない。",
            ),
            (
                "受託者が決定する。",
                "乙が決定できる。",
                "発注者が決定できる。",
                "受注者が決定できない。",
            ),
            (
                "判断が受託者の代表取締役に委ねられている。",
                "乙の代表取締役が裁定する。",
                "甲の代表取締役が裁定する。",
                "乙の代表取締役が裁定できません。",
            ),
            (
                "乙の補償は無制限である。",
                "受託者の補償には上限がない。",
                "委託者の補償には上限がない。",
                "乙の補償は無制限ではありません。",
            ),
            (
                "乙の書面承認が必要である。",
                "受託者のみが承認できる。",
                "委託者のみが承認できる。",
                "受注者は承認できない。",
            ),
            (
                "欠員は発注者の管理下にある。",
                "欠員は甲の管理下にある。",
                "欠員は乙の管理下にある。",
                "欠員は委託者の管理下にない。",
            ),
            (
                "乙の補償には上限がない。",
                "受託者の補償は無制限である。",
                "甲の補償は無制限である。",
                "乙の補償は無制限ではない。",
            ),
        ] {
            assert!(accepted(grant, None, claim), "{claim}");
            for bad in ["Notice is required.", opposite, denial] {
                assert!(!accepted(bad, None, claim), "{claim} / {bad}");
                assert!(
                    !accepted(bad, Some(grant), claim),
                    "{claim} / {bad} with policy"
                );
            }
            assert!(
                !accepted(&format!("{opposite} {denial}"), None, claim),
                "{claim}"
            );
        }
    }

    #[test]
    fn only_attributed_parts_can_draw_on_policy_evidence() {
        let capped = "The indemnity is subject to a cap.";
        let policy = "The indemnity is uncapped.";
        for issue in [
            "The policy says the indemnity is uncapped, whereas the agreement sets a cap.",
            "The agreement sets a cap while the statute requires unlimited liability.",
            "Under the standard, the indemnity has no upper limit, but the contract sets a cap.",
            "社内規程では補償は無制限である一方、本契約では上限を定めている。",
            "方針によれば、責任に上限はないが、契約には上限がある。",
        ] {
            assert!(accepted(capped, Some(policy), issue), "{issue}");
            assert!(!accepted(capped, None, issue), "{issue}");
            assert!(!accepted(capped, Some(capped), issue), "{issue}");
            assert!(
                !accepted("Notice is required.", Some(policy), issue),
                "{issue}"
            );
        }
        for issue in [
            "Under our policy review, the contract indemnity is uncapped.",
            "The policy says the contract indemnity is unlimited.",
            "The indemnity is unlimited.",
            "The indemnity has no upper limit.",
            "The policy says the indemnity is uncapped but the contract is also uncapped.",
            "本契約の補償は無制限である。",
            "本条では責任に上限がない。",
            "社内規程では無制限だが、本契約でも責任は無制限である。",
        ] {
            assert!(
                !accepted("Notice is required.", Some(policy), issue),
                "{issue}"
            );
        }
    }
}

//! Request, tool-schema and worker-readiness admission from `native/src/serve_protocol.cpp` (everything except `ServeSession`). CPU only; no tool is ever executed here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use std::sync::Arc;
use std::time::SystemTimeError;
use tokspur_json::{
    Json, JsonError, JsonLimits, Kind, from_chars_f64, from_chars_i64, parse_json,
    parse_json_limited, scalar_str, to_chars_shortest, unicode_scalars,
};

use crate::pattern::compile;
use tokspur_text::response::{
    ParameterSpec, ParameterType, ResponseError, ResponseLimits, ToolSpec,
};
use tokspur_wire::mtp_wire::MtpWireError;

/// Policy governing whether tool parameter `enum` membership is enforced at the server or deferred to the agent executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolEnumValidation {
    #[default]
    Strict,
    Executor,
}

/// Parses `--tool-enum-validation` values (`strict` | `executor`).
pub fn parse_tool_enum_validation(value: &str) -> Result<ToolEnumValidation> {
    match value {
        "strict" => Ok(ToolEnumValidation::Strict),
        "executor" => Ok(ToolEnumValidation::Executor),
        _ => Err(AdmissionError::Refused(
            "tool-enum-validation must be strict or executor",
        )),
    }
}

/// Canonical short name for `ToolEnumValidation`.
pub const fn tool_enum_validation_name(value: ToolEnumValidation) -> &'static str {
    match value {
        ToolEnumValidation::Strict => "strict",
        ToolEnumValidation::Executor => "executor",
    }
}

/// Canonical startup policy identifier for `ToolEnumValidation`.
pub const fn tool_enum_validation_policy(value: ToolEnumValidation) -> &'static str {
    match value {
        ToolEnumValidation::Strict => "strict-server-enums-v1",
        ToolEnumValidation::Executor => "original-agent-executor-enums-v1",
    }
}

/// Policy governing whether tool argument schema properties/required/types are enforced at the server or deferred to the agent executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolArgValidation {
    #[default]
    Strict,
    Executor,
}

/// Parses `--tool-arg-validation` values (`strict` | `executor`).
pub fn parse_tool_arg_validation(value: &str) -> Result<ToolArgValidation> {
    match value {
        "strict" => Ok(ToolArgValidation::Strict),
        "executor" => Ok(ToolArgValidation::Executor),
        _ => Err(AdmissionError::Refused(
            "tool-arg-validation must be strict or executor",
        )),
    }
}

/// Canonical short name for `ToolArgValidation`.
pub const fn tool_arg_validation_name(value: ToolArgValidation) -> &'static str {
    match value {
        ToolArgValidation::Strict => "strict",
        ToolArgValidation::Executor => "executor",
    }
}

/// Canonical startup policy identifier for `ToolArgValidation`.
pub const fn tool_arg_validation_policy(value: ToolArgValidation) -> &'static str {
    match value {
        ToolArgValidation::Strict => "strict-server-args-v1",
        ToolArgValidation::Executor => "executor-deferred-args-v1",
    }
}

/// Sanitises an untrusted JSON key name to at most 64 printable ASCII characters (`0x21..=0x7e` without quotes or backslashes) for safe diagnostic output.
pub(crate) fn sanitize_diagnostic_key(raw: &[u8]) -> String {
    let limit = raw.len().min(64);
    let mut out = String::with_capacity(limit);
    for &b in &raw[..limit] {
        if (0x21..=0x7e).contains(&b) && !matches!(b, b'"' | b'\'' | b'\\' | b'`') {
            out.push(char::from(b));
        } else {
            out.push('?');
        }
    }
    if raw.len() > 64 {
        out.truncate(61);
        out.push_str("...");
    }
    out
}

/// The C++ `FormatError` raised by serving admission.
#[derive(Clone)]
pub enum AdmissionError {
    /// `require`: a request, schema or readiness check refused.
    Refused(&'static str),
    /// A JSON accessor, parse or dump refused a value.
    Json(JsonError),
    /// A response parameter marker check refused a value.
    Response(ResponseError),
    /// System clock before UNIX epoch when building an API timestamp.
    Clock(SystemTimeError),
    /// Persisting a private prefix trace record failed.
    TracePersist(Arc<std::io::Error>),
    /// The private prefix trace cannot take a record: it is full, or it failed earlier. A fault of the server, not of the request.
    PrefixTrace(&'static str),
    /// MTP wire validation refused inside a session.
    Mtp(MtpWireError),
    /// Structural path annotation preserving exact C++ `Display` and `PartialEq` semantics.
    Diagnostic {
        inner: Box<AdmissionError>,
        path: String,
        detail: Option<String>,
    },
}

impl AdmissionError {
    fn core(&self) -> &Self {
        let mut cur = self;
        while let Self::Diagnostic { inner, .. } = cur {
            cur = inner;
        }
        cur
    }

    pub fn is_trace_failure(&self) -> bool {
        matches!(self.core(), Self::PrefixTrace(_) | Self::TracePersist(_))
    }

    pub(crate) fn with_detail(self, detail: String) -> Self {
        match self {
            Self::Diagnostic {
                inner,
                path,
                detail: existing,
            } => Self::Diagnostic {
                inner,
                path,
                detail: existing.or(Some(detail)),
            },
            other => Self::Diagnostic {
                inner: Box::new(other),
                path: String::new(),
                detail: Some(detail),
            },
        }
    }

    pub(crate) fn in_scope(self, segment: &str) -> Self {
        if segment.is_empty() {
            return self;
        }
        match self {
            Self::Diagnostic {
                inner,
                path,
                detail,
            } => {
                let combined = if path.is_empty() {
                    segment.to_owned()
                } else if path.starts_with('[') {
                    format!("{segment}{path}")
                } else {
                    format!("{segment}.{path}")
                };
                Self::Diagnostic {
                    inner,
                    path: combined,
                    detail,
                }
            }
            other => Self::Diagnostic {
                inner: Box::new(other),
                path: segment.to_owned(),
                detail: None,
            },
        }
    }

    /// Structural-path-aware diagnostic message without user prompt values, keys or tool arguments.
    pub fn diagnostic_message(&self) -> String {
        match self {
            Self::Diagnostic {
                inner,
                path,
                detail,
            } => {
                let reason = inner.to_string();
                match (path.is_empty(), detail.as_deref()) {
                    (false, Some(det)) => format!("{path}: {reason} ({det})"),
                    (false, None) => format!("{path}: {reason}"),
                    (true, Some(det)) => format!("{reason} ({det})"),
                    (true, None) => reason,
                }
            }
            _ => self.to_string(),
        }
    }
}

impl PartialEq for AdmissionError {
    fn eq(&self, other: &Self) -> bool {
        match (self.core(), other.core()) {
            (Self::Refused(left), Self::Refused(right)) => left == right,
            (Self::Json(left), Self::Json(right)) => left == right,
            (Self::Response(left), Self::Response(right)) => left == right,
            (Self::Clock(left), Self::Clock(right)) => left.duration() == right.duration(),
            (Self::TracePersist(left), Self::TracePersist(right)) => {
                left.kind() == right.kind() && left.raw_os_error() == right.raw_os_error()
            }
            (Self::PrefixTrace(left), Self::PrefixTrace(right)) => left == right,
            (Self::Mtp(left), Self::Mtp(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for AdmissionError {}

impl fmt::Debug for AdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.core() {
            Self::Refused(reason) => formatter.debug_tuple("Refused").field(reason).finish(),
            Self::Json(error) => formatter.debug_tuple("Json").field(error).finish(),
            Self::Response(error) => formatter.debug_tuple("Response").field(error).finish(),
            Self::Clock(_) => formatter.write_str("Clock([redacted])"),
            Self::TracePersist(_) => formatter.write_str("TracePersist([redacted])"),
            Self::PrefixTrace(reason) => {
                formatter.debug_tuple("PrefixTrace").field(reason).finish()
            }
            Self::Mtp(error) => formatter.debug_tuple("Mtp").field(error).finish(),
            Self::Diagnostic { .. } => formatter.write_str("Diagnostic(..)"),
        }
    }
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.core() {
            Self::Refused(reason) | Self::PrefixTrace(reason) => formatter.write_str(reason),
            Self::Json(error) => error.fmt(formatter),
            Self::Response(error) => error.fmt(formatter),
            Self::Clock(_) => formatter.write_str("invalid API clock"),
            Self::TracePersist(_) => formatter.write_str("cannot persist private prefix trace"),
            Self::Mtp(MtpWireError::Refused(reason)) => formatter.write_str(reason),
            Self::Mtp(MtpWireError::MissingField(_)) => formatter.write_str("missing field"),
            Self::Mtp(MtpWireError::Json(error)) => error.fmt(formatter),
            Self::Mtp(MtpWireError::WorkerError(msg)) => formatter.write_str(msg),
            Self::Diagnostic { .. } => Ok(()),
        }
    }
}

impl std::error::Error for AdmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self.core() {
            Self::Json(error) => Some(error),
            Self::Response(error) => Some(error),
            Self::Clock(error) => Some(error),
            Self::TracePersist(error) => Some(error.as_ref()),
            Self::Mtp(error) => Some(error),
            Self::Refused(_) | Self::PrefixTrace(_) | Self::Diagnostic { .. } => None,
        }
    }
}

impl From<JsonError> for AdmissionError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<ResponseError> for AdmissionError {
    fn from(error: ResponseError) -> Self {
        Self::Response(error)
    }
}

type Result<T> = std::result::Result<T, AdmissionError>;

pub(crate) fn require(ok: bool, why: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(AdmissionError::Refused(why))
    }
}

pub(crate) fn field(value: &Json, key: impl AsRef<[u8]>) -> Result<&Json> {
    let key_bytes = key.as_ref();
    value.find(key_bytes)?.ok_or_else(|| {
        AdmissionError::Refused("missing required API field")
            .with_detail(format!("field '{}'", sanitize_diagnostic_key(key_bytes)))
    })
}

pub(crate) fn keys(value: &Json, allowed: &[&str]) -> Result<()> {
    for (key, _) in value.object()? {
        if !allowed.iter().any(|name| name.as_bytes() == key.as_slice()) {
            return Err(AdmissionError::Refused("unsupported API/schema field")
                .with_detail(format!("field '{}'", sanitize_diagnostic_key(key))));
        }
    }
    Ok(())
}

pub(crate) fn admit_stop_sequences(value: &Json, allow_string: bool) -> Result<Vec<Vec<u8>>> {
    let check_one = |item: &Json| -> Result<Vec<u8>> {
        let bytes = item.string()?;
        require(
            !bytes.is_empty() && bytes.len() <= 256 && std::str::from_utf8(bytes).is_ok(),
            "stop sequence must be 1..256 valid UTF-8 bytes",
        )?;
        Ok(bytes.to_vec())
    };
    match value {
        Json::Null => Ok(Vec::new()),
        Json::String(_) if allow_string => Ok(vec![check_one(value)?]),
        Json::Array(items) => {
            require(items.len() <= 16, "stop sequence count bound")?;
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let seq = check_one(item).map_err(|e| e.in_scope(&format!("[{idx}]")))?;
                out.push(seq);
            }
            Ok(out)
        }
        _ => Err(AdmissionError::Refused("invalid stop sequences")),
    }
}

pub(crate) fn number(value: &Json, low: f64, high: f64) -> Result<f64> {
    let text = value.number_lexeme()?;
    match from_chars_f64(text) {
        Some(result) if result.is_finite() && result >= low && result <= high => Ok(result),
        _ => Err(AdmissionError::Refused(
            "API number outside supported range",
        )),
    }
}

/// `real(double)`: `std::to_chars` then the owned parser, so the lexeme is exactly the C++ one.
pub(crate) fn real(value: f64) -> Result<Json> {
    let text =
        to_chars_shortest(value).ok_or(AdmissionError::Refused("cannot encode API number"))?;
    Ok(parse_json(text.as_bytes())?)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Decimal {
    negative: bool,
    digits: Vec<u8>,
    exponent: i64,
}

fn decimal(value: &Json) -> Result<Decimal> {
    let text = value.number_lexeme()?.as_bytes();
    require(text.len() <= 128, "tool numeric lexeme bound")?;
    let mut i = usize::from(text.first() == Some(&b'-'));
    let negative = i != 0;
    let mut digits = Vec::new();
    let mut fraction: i64 = 0;
    let mut after_point = false;
    while i < text.len() && text[i] != b'e' && text[i] != b'E' {
        if text[i] == b'.' {
            after_point = true;
        } else {
            digits.push(text[i]);
            if after_point {
                fraction += 1;
            }
        }
        i += 1;
    }
    let mut exponent: i64 = 0;
    if i < text.len() {
        i += 1;
        let mut minus = false;
        if matches!(text.get(i), Some(b'-' | b'+')) {
            minus = text[i] == b'-';
            i += 1;
        }
        let rest = std::str::from_utf8(&text[i..]).ok();
        match rest.and_then(from_chars_i64) {
            Some(parsed) if parsed <= 1_000_000 => exponent = parsed,
            _ => return Err(AdmissionError::Refused("tool numeric exponent bound")),
        }
        if minus {
            exponent = -exponent;
        }
    }
    exponent -= fraction;
    let Some(first) = digits.iter().position(|&c| c != b'0') else {
        return Ok(Decimal {
            negative: false,
            digits: b"0".to_vec(),
            exponent: 0,
        });
    };
    digits.drain(..first);
    while digits.last() == Some(&b'0') {
        digits.pop();
        exponent += 1;
    }
    Ok(Decimal {
        negative,
        digits,
        exponent,
    })
}

fn compare(left: &Decimal, right: &Decimal) -> i32 {
    if left.digits == b"0" && right.digits == b"0" {
        return 0;
    }
    if left.negative != right.negative {
        return if left.negative { -1 } else { 1 };
    }
    let mut order = 0;
    if left.digits == b"0" {
        order = -1;
    } else if right.digits == b"0" {
        order = 1;
    } else {
        let l = left.digits.len() as i64 + left.exponent;
        let r = right.digits.len() as i64 + right.exponent;
        if l != r {
            order = if l < r { -1 } else { 1 };
        } else {
            for i in 0..left.digits.len().max(right.digits.len()) {
                let a = left.digits.get(i).copied().unwrap_or(b'0');
                let b = right.digits.get(i).copied().unwrap_or(b'0');
                if a != b {
                    order = if a < b { -1 } else { 1 };
                    break;
                }
            }
        }
    }
    if left.negative { -order } else { order }
}

/// The `multipleOf` divisor as its significant digits and decimal exponent. Eighteen digits keep every remainder step below 10^19, inside `u64`; the shortest lexeme that round-trips a double has at most seventeen.
fn divisor(value: &Json) -> Result<(u64, i64)> {
    let step = decimal(value)?;
    require(
        !step.negative && step.digits != b"0",
        "multipleOf must be positive",
    )?;
    require(step.digits.len() <= 18, "multipleOf digit bound")?;
    let digits = step
        .digits
        .iter()
        .fold(0u64, |total, &c| total * 10 + u64::from(c - b'0'));
    Ok((digits, step.exponent))
}

/// Whether `value` divided by the divisor is an integer, in exact decimal arithmetic.
fn multiple(value: &Decimal, (digits, exponent): (u64, i64)) -> bool {
    if value.digits == b"0" {
        return true;
    }
    // The value's digits do not end in zero, so they are never divisible by the power of ten that a negative shift leaves in the denominator.
    let shift = value.exponent - exponent;
    if shift < 0 {
        return false;
    }
    let mut rest = value
        .digits
        .iter()
        .fold(0u64, |rest, &c| (rest * 10 + u64::from(c - b'0')) % digits);
    // The divisor is below 2^60, so it holds at most 59 factors of two and fewer of five: beyond 60, further powers of ten cannot change whether the remainder is zero.
    for _ in 0..shift.min(60) {
        rest = (rest * 10) % digits;
    }
    rest == 0
}

/// Appends a form in which two values are the same bytes exactly when JSON Schema calls them equal: numbers by exact decimal value, object members in name order, everything else as `dump` writes it.
fn canonical(value: &Json, out: &mut Vec<u8>) -> Result<()> {
    match value.kind() {
        Kind::Number => {
            let n = decimal(value)?;
            if n.negative {
                out.push(b'-');
            }
            out.extend_from_slice(&n.digits);
            out.push(b'e');
            out.extend_from_slice(n.exponent.to_string().as_bytes());
        }
        Kind::Array => {
            out.push(b'[');
            for item in value.array()? {
                canonical(item, out)?;
                out.push(b',');
            }
            out.push(b']');
        }
        Kind::Object => {
            let mut members: Vec<&(Vec<u8>, Json)> = value.object()?.iter().collect();
            members.sort_by(|left, right| left.0.cmp(&right.0));
            out.push(b'{');
            for (name, item) in members {
                out.extend_from_slice(&Json::String(name.clone()).dump()?);
                out.push(b':');
                canonical(item, out)?;
                out.push(b',');
            }
            out.push(b'}');
        }
        Kind::String | Kind::Boolean | Kind::Null => out.extend_from_slice(&value.dump()?),
    }
    Ok(())
}

pub(crate) fn safe_name(name: &[u8], function: bool) -> Result<()> {
    require(
        !name.is_empty() && name.len() <= if function { 64 } else { 1024 },
        "tool name bound",
    )?;
    for &c in name {
        require(
            (32..127).contains(&c) && c != b'<' && c != b'>',
            "unsupported tool name",
        )?;
        if function {
            require(
                c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'.',
                "unsupported function name",
            )?;
        }
    }
    Ok(())
}

/// The kind [`schema_type`] reports for a schema node with neither `type` nor `anyOf`. JSON Schema reads such a node as "any value", and so does every route here and the C++ oracle.
pub(crate) const UNTYPED: &[u8] = b"untyped";

/// Schema members [`schema_admit`] admits. The C++ oracle admits the same set.
const SCHEMA_KEYS: [&str; 26] = [
    "type",
    "anyOf",
    "allOf",
    "title",
    "default",
    "examples",
    "format",
    "$schema",
    "description",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minLength",
    "maxLength",
    "pattern",
    "enum",
    "const",
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "exclusiveMaximum",
    "multipleOf",
];

/// One `allOf` branch as a schema of its own: the branch's constraints on the parent's type. A branch may restate that type but not change it, and may not nest another union or intersection.
fn all_of_branch(kind: &[u8], branch: &Json) -> Result<Json> {
    let mut merged = vec![(b"type".to_vec(), Json::from(kind))];
    for (key, value) in branch.object()? {
        match key.as_slice() {
            b"type" => require(value.string()? == kind, "allOf branch changes the type")?,
            b"anyOf" | b"allOf" => {
                return Err(AdmissionError::Refused(
                    "nested schema combination in allOf",
                ));
            }
            _ => merged.push((key.clone(), value.clone())),
        }
    }
    Ok(Json::Object(merged))
}

const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;

/// Round towards the interval. The decimal has no trailing zeros, so a negative exponent means there is a fractional part.
fn integer_endpoint(value: &Decimal, exclusive: bool, lower: bool) -> i64 {
    let places = value.digits.len() as i64 + value.exponent;
    // More than 16 whole digits is outside the safe range, regardless of the remaining digits.
    if places > 16 {
        return if value.negative {
            -MAX_SAFE_INTEGER - 1
        } else {
            MAX_SAFE_INTEGER + 1
        };
    }
    let mut whole = 0i64;
    for i in 0..places {
        let digit = value.digits.get(i as usize).copied().unwrap_or(b'0');
        whole = whole * 10 + i64::from(digit - b'0');
    }
    let signed = if value.negative { -whole } else { whole };
    let adjust = if value.exponent < 0 {
        lower != value.negative
    } else {
        exclusive
    };
    if adjust {
        signed + if lower { 1 } else { -1 }
    } else {
        signed
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn reduced_numerator(digits: u64, exponent: i64) -> i64 {
    let mut numerator = digits as i64;
    for _ in exponent..0 {
        let factor = gcd(numerator, 10);
        if factor == 1 {
            break;
        }
        numerator /= factor;
    }
    numerator
}

/// An integer must be divisible by the numerator of each reduced decimal fraction. Their least common multiple sets the step. Above the safe range only zero can match.
fn integer_step(current: i64, (digits, exponent): (u64, i64)) -> i64 {
    let mut numerator = reduced_numerator(digits, exponent);
    for _ in 0..exponent {
        if numerator > MAX_SAFE_INTEGER / 10 {
            return MAX_SAFE_INTEGER + 1;
        }
        numerator *= 10;
    }
    let factor = current / gcd(current, numerator);
    if factor > MAX_SAFE_INTEGER / numerator {
        MAX_SAFE_INTEGER + 1
    } else {
        factor * numerator
    }
}

/// Divide a magnitude by the common step, returning the whole digits and whether the division was exact. The caller clips each endpoint to the coefficient budget before division.
fn step_index(value: &Decimal, unit: i64, factors: &[i64]) -> (Vec<u8>, bool) {
    let places = (value.digits.len() as i64 + value.exponent - unit).max(0) as usize;
    let mut digits = value.digits.clone();
    digits.resize(places, b'0');
    let mut exact = value.exponent >= unit || value.digits == b"0";
    for &factor in factors {
        let mut remainder = 0;
        for digit in &mut digits {
            let n = remainder * 10 + u64::from(*digit - b'0');
            *digit = b'0' + (n / factor as u64) as u8;
            remainder = n % factor as u64;
        }
        exact &= remainder == 0;
    }
    let zeros = digits.iter().take_while(|&&c| c == b'0').count();
    digits.drain(..zeros);
    (digits, exact)
}

type Bound = (Decimal, bool);

/// Maximum digits of an integer coefficient times 10^scale. The sign has already been charged.
fn coefficient_budget(scale: i64, bytes: i64) -> i64 {
    if scale > 1 {
        bytes - 2 - i64::from(scale.ilog10()) // The exponent marker and its digits.
    } else if scale >= 0 {
        bytes - scale // A single trailing zero is shorter than an exponent.
    } else if -scale <= bytes - 2 {
        bytes - 1 // A decimal point suffices, including the leading zero for a fraction.
    } else if -scale <= bytes + 4 {
        // With bytes - 4 digits, moving the point after the first digit leaves at most e-9.
        bytes - 4
    } else {
        bytes - 5 // The integer coefficient and a three-digit negative exponent.
    }
}

fn number_has_multiple(lower: &Bound, upper: &Bound, steps: &[(u64, i64)]) -> bool {
    let (low, high) = if lower.0.negative {
        if !upper.0.negative && upper.0.digits != b"0" {
            return true;
        }
        // Reflect a non-positive interval about zero, keeping each boundary's open flag.
        (upper, lower)
    } else {
        (lower, upper)
    };
    if low.0.digits == b"0" && !low.1 {
        return true;
    }
    // Exclude numbers that round to zero. The first 128 digits of the binary64 midpoint 2^-1075 suffice for every allowed spelling.
    let floor;
    let low = if low.0.digits == b"0" {
        floor = (Decimal {
            negative: false,
            digits: b"24703282292062327208828439643411068618252990130716238221279284125033775363510437593264991818081799618989828234772285886546332835".to_vec(),
            exponent: -451,
        }, true);
        &floor
    } else {
        low
    };
    let bytes = 128 - i64::from(lower.0.negative);
    let low_places = low.0.digits.len() as i64 + low.0.exponent;
    let high_places = high.0.digits.len() as i64 + high.0.exponent;
    // Every common multiple has a decimal scale at least as large as each normalised divisor's. Skip finer scales that could never reach the lower endpoint.
    let start = steps
        .iter()
        .fold(low_places - bytes, |start, &(_, e)| start.max(e));
    let mut min_digits = 1;
    for scale in start..high_places {
        let budget = coefficient_budget(scale, bytes);
        if budget < min_digits || low_places > scale + budget {
            continue;
        }
        // In units of 10^scale the coefficient must be divisible by each reduced numerator. Keep the factors of their least common multiple separate to avoid overflow.
        let mut factors = Vec::new();
        for &(digits, exponent) in steps {
            let mut factor = reduced_numerator(digits, exponent - scale);
            for &previous in &factors {
                factor /= gcd(factor, previous);
            }
            if factor > 1 {
                factors.push(factor);
            }
        }
        let (mut first, exact) = step_index(&low.0, scale, &factors);
        if exact && !low.1 {
            return true;
        }
        // The first possible index is one past the whole part of the lower endpoint.
        if let Some(at) = first.iter().rposition(|&digit| digit != b'9') {
            first[at] += 1;
            first[at + 1..].fill(b'0');
        } else {
            first.fill(b'0');
            first.insert(0, b'1');
        }
        let clipped = high_places > scale + budget;
        let (last, exact) = if clipped {
            let cap = Decimal {
                negative: false,
                digits: vec![b'9'; budget as usize],
                exponent: scale,
            };
            step_index(&cap, scale, &factors)
        } else {
            step_index(&high.0, scale, &factors)
        };
        if (first.len(), &first) < (last.len(), &last)
            || (first == last && (clipped || !exact || !high.1))
        {
            return true;
        }
        // Coarser scales can only help if the spelling budget limited this one.
        if !clipped {
            break;
        }
        // Once coprime to ten, the least common multiple cannot shrink at a coarser scale.
        if last.is_empty() && factors.iter().all(|&f| gcd(f, 10) == 1) {
            min_digits = budget + 1;
        }
    }
    false
}

/// Each branch has passed admission for the same scalar type. Intersect their numeric or length bounds with the parent's, keeping an exclusive endpoint on ties.
fn check_bounds(kind: &[u8], schema: &Json, branches: &[Json]) -> Result<()> {
    let mut lower: Option<Bound> = None;
    let mut upper: Option<Bound> = None;
    let mut step = 1;
    let mut decimal_steps = Vec::new();
    for part in std::iter::once(schema).chain(branches) {
        for (key, value) in part.object()? {
            let (bound, direction, exclusive) = match key.as_slice() {
                b"minimum" | b"minLength" => (&mut lower, 1, false),
                b"exclusiveMinimum" => (&mut lower, 1, true),
                b"maximum" | b"maxLength" => (&mut upper, -1, false),
                b"exclusiveMaximum" => (&mut upper, -1, true),
                b"multipleOf" if kind == b"number" => {
                    decimal_steps.push(divisor(value)?);
                    continue;
                }
                b"multipleOf" if kind == b"integer" => {
                    step = integer_step(step, divisor(value)?);
                    continue;
                }
                _ => continue,
            };
            let next = decimal(value)?;
            if bound.as_ref().is_none_or(|(current, _)| {
                let order = compare(&next, current);
                order == direction || (order == 0 && exclusive)
            }) {
                *bound = Some((next, exclusive));
            }
        }
    }
    if kind == b"integer" {
        let first = lower.map_or(-MAX_SAFE_INTEGER, |(value, open)| {
            integer_endpoint(&value, open, true)
        });
        let last = upper.map_or(MAX_SAFE_INTEGER, |(value, open)| {
            integer_endpoint(&value, open, false)
        });
        // Round the upper bound down to a common multiple, including for negative intervals.
        let last = last.min(MAX_SAFE_INTEGER);
        return require(
            first.max(-MAX_SAFE_INTEGER) <= last - last.rem_euclid(step),
            "inverted schema bounds",
        );
    }
    if kind == b"number" && (!decimal_steps.is_empty() || lower.is_some() || upper.is_some()) {
        // Admission compares the rounded double with 1e300. The midpoint between that double and its successor rounds down. Keep its first 128 digits because a numeric lexeme has at most 128 bytes.
        let limit = |negative| {
            (
                Decimal {
                    negative,
                    digits: b"10000000000000001268556056790935733886075934886031871614788641984815254107775011615834042331006665413021201686407014076668787127".to_vec(),
                    exponent: 173,
                },
                false,
            )
        };
        lower.get_or_insert_with(|| limit(true));
        upper.get_or_insert_with(|| limit(false));
    }
    if let (Some(low), Some(high)) = (lower, upper) {
        let order = compare(&low.0, &high.0);
        require(
            (order < 0 || (order == 0 && !low.1 && !high.1))
                && (kind != b"number" || number_has_multiple(&low, &high, &decimal_steps)),
            "inverted schema bounds",
        )?;
    }
    Ok(())
}

pub(crate) fn schema_type(schema: &Json) -> Result<&[u8]> {
    if schema.find("anyOf")?.is_some() {
        return Ok(b"any");
    }
    let Some(value) = schema.find("type")? else {
        return Ok(UNTYPED);
    };
    let value = value.string()?;
    require(
        matches!(
            value,
            b"string" | b"boolean" | b"number" | b"integer" | b"object" | b"array" | b"null"
        ),
        "unsupported tool schema type",
    )?;
    Ok(value)
}

pub(crate) fn schema_admit(schema: &Json, depth: usize, nodes: &mut usize) -> Result<()> {
    require(
        depth <= 16 && {
            *nodes += 1;
            *nodes <= 4096
        },
        "tool schema complexity bound",
    )?;
    keys(schema, &SCHEMA_KEYS)?;
    let kind = schema_type(schema)?;
    if let Some(dialect) = schema.find("$schema")? {
        require(
            depth == 0 && dialect.string()? == b"https://json-schema.org/draft/2020-12/schema",
            "unsupported tool schema dialect",
        )?;
    }
    if let Some(description) = schema.find("description")? {
        require(
            description.string()?.len() <= 16384,
            "schema description bound",
        )?;
    }
    for name in ["title", "format"] {
        if let Some(value) = schema.find(name)? {
            require(value.string()?.len() <= 16384, "schema annotation bound")?;
        }
    }
    if let Some(examples) = schema.find("examples")? {
        require(examples.array()?.len() <= 128, "schema examples bound")?;
    }
    if kind == b"any" {
        keys(
            schema,
            &[
                "anyOf",
                "$schema",
                "title",
                "description",
                "default",
                "examples",
                "format",
            ],
        )?;
        let alternatives = field(schema, "anyOf")?.array()?;
        require(
            !alternatives.is_empty() && alternatives.len() <= 8,
            "schema union bound",
        )?;
        for (idx, branch) in alternatives.iter().enumerate() {
            schema_admit(branch, depth + 1, nodes)
                .map_err(|e| e.in_scope(&format!("anyOf[{idx}]")))?;
        }
        return Ok(());
    }
    if kind == UNTYPED {
        // Annotations only. A constraint keyword without a type (`enum`, `minimum`, `properties`) stays refused: nothing here would enforce it.
        return keys(
            schema,
            &[
                "$schema",
                "title",
                "description",
                "default",
                "examples",
                "format",
            ],
        );
    }
    if kind == b"object" {
        let properties = schema.find("properties")?;
        if let Some(properties) = properties {
            require(properties.object()?.len() <= 32, "too many tool parameters")?;
            for (name, child) in properties.object()? {
                safe_name(name, false)?;
                let prop_seg = format!("properties.{}", sanitize_diagnostic_key(name));
                schema_admit(child, depth + 1, nodes).map_err(|e| e.in_scope(&prop_seg))?;
            }
        }
        if let Some(additional) = schema.find("additionalProperties")? {
            require(
                !additional.boolean()?,
                "additional tool properties are unsupported",
            )?;
        }
        if let Some(required) = schema.find("required")? {
            let mut seen = BTreeSet::new();
            for item in required.array()? {
                let name = item.string()?;
                let present = match properties {
                    Some(properties) => properties.find(name)?.is_some(),
                    None => false,
                };
                require(
                    present && seen.insert(name),
                    "invalid required tool parameter",
                )?;
            }
        }
    } else {
        require(
            schema.find("properties")?.is_none()
                && schema.find("required")?.is_none()
                && schema.find("additionalProperties")?.is_none(),
            "object schema keyword on other type",
        )?;
    }
    if kind == b"array" {
        let items_schema = field(schema, "items")?;
        schema_admit(items_schema, depth + 1, nodes).map_err(|e| e.in_scope("items"))?;
        let low = match schema.find("minItems")? {
            Some(low) => Some(low.unsigned_integer()?),
            None => None,
        };
        let high = match schema.find("maxItems")? {
            Some(high) => Some(high.unsigned_integer()?),
            None => None,
        };
        // Validation refuses any array above 4096 items, so a larger minimum could never be met. A larger maximum stays admitted: the same cap still applies at validation.
        if let Some(low) = low {
            require(low <= 4096, "minItems exceeds the tool array bound")?;
        }
        if let (Some(low), Some(high)) = (low, high) {
            require(low <= high, "inverted schema bounds")?;
        }
        if let Some(unique) = schema.find("uniqueItems")? {
            unique.boolean()?;
        }
    } else {
        require(
            schema.find("items")?.is_none()
                && schema.find("minItems")?.is_none()
                && schema.find("maxItems")?.is_none()
                && schema.find("uniqueItems")?.is_none(),
            "array schema keyword on other type",
        )?;
    }
    if kind == b"string" {
        let low = match schema.find("minLength")? {
            Some(low) => Some(low.unsigned_integer()?),
            None => None,
        };
        let high = match schema.find("maxLength")? {
            Some(high) => Some(high.unsigned_integer()?),
            None => None,
        };
        // The response parser caps a generated tool call at 64 KiB (`ResponseLimits::call_bytes`), and a code point takes at least one byte, so no call this server emits could meet a larger minimum. A larger maximum stays admitted: it only fails to constrain.
        if let Some(low) = low {
            require(low <= 65536, "minLength exceeds the tool call byte limit")?;
        }
        if let (Some(low), Some(high)) = (low, high) {
            require(low <= high, "inverted schema bounds")?;
        }
        if let Some(pattern) = schema.find("pattern")? {
            compile(pattern.string()?)?;
        }
    } else {
        require(
            schema.find("minLength")?.is_none()
                && schema.find("maxLength")?.is_none()
                && schema.find("pattern")?.is_none(),
            "string schema keyword on other type",
        )?;
    }
    if let Some(values) = schema.find("enum")? {
        require(
            kind != b"object"
                && kind != b"array"
                && !values.array()?.is_empty()
                && values.array()?.len() <= 128,
            "unsupported enum",
        )?;
        // Admission checks enum members against the same type, without enum.
        let base = Json::Object(
            schema
                .object()?
                .iter()
                .filter(|(key, _)| key.as_slice() != b"enum")
                .cloned()
                .collect(),
        );
        for value in values.array()? {
            validate_tool_value(&base, value)?;
        }
    }
    if let Some(value) = schema.find("const")? {
        require(kind != b"object" && kind != b"array", "unsupported const")?;
        // Admission checks the constant against the same type, without const.
        let base = Json::Object(
            schema
                .object()?
                .iter()
                .filter(|(key, _)| key.as_slice() != b"const")
                .cloned()
                .collect(),
        );
        validate_tool_value(&base, value)?;
    }
    if schema.find("minimum")?.is_some()
        || schema.find("maximum")?.is_some()
        || schema.find("exclusiveMinimum")?.is_some()
        || schema.find("exclusiveMaximum")?.is_some()
        || schema.find("multipleOf")?.is_some()
    {
        require(
            kind == b"integer" || kind == b"number",
            "numeric bound on other schema type",
        )?;
        if let Some(low) = schema.find("minimum")? {
            number(low, -1e300, 1e300)?;
            decimal(low)?;
        }
        if let Some(high) = schema.find("maximum")? {
            number(high, -1e300, 1e300)?;
            decimal(high)?;
        }
        if let Some(low) = schema.find("exclusiveMinimum")? {
            number(low, -1e300, 1e300)?;
            decimal(low)?;
            if let Some(high) = schema.find("maximum")? {
                require(
                    compare(&decimal(low)?, &decimal(high)?) < 0,
                    "inverted schema bounds",
                )?;
            }
        }
        if let Some(high) = schema.find("exclusiveMaximum")? {
            number(high, -1e300, 1e300)?;
            decimal(high)?;
            if let Some(low) = schema.find("minimum")? {
                require(
                    compare(&decimal(low)?, &decimal(high)?) < 0,
                    "inverted schema bounds",
                )?;
            }
            if let Some(low) = schema.find("exclusiveMinimum")? {
                require(
                    compare(&decimal(low)?, &decimal(high)?) < 0,
                    "inverted schema bounds",
                )?;
            }
        }
        if let (Some(low), Some(high)) = (schema.find("minimum")?, schema.find("maximum")?) {
            require(
                compare(&decimal(low)?, &decimal(high)?) <= 0,
                "inverted schema bounds",
            )?;
        }
        if let Some(step) = schema.find("multipleOf")? {
            number(step, -1e300, 1e300)?;
            divisor(step)?;
        }
    }
    if let Some(all) = schema.find("allOf")? {
        // Each branch narrows the same scalar, as Claude Code does with two `pattern`s on one string. An object or array would need its branches merged, which nothing here does.
        require(
            matches!(kind, b"string" | b"number" | b"integer" | b"boolean"),
            "allOf is supported on scalar schemas only",
        )?;
        let branches = all.array()?;
        require(
            !branches.is_empty() && branches.len() <= 8,
            "schema intersection bound",
        )?;
        for (idx, branch) in branches.iter().enumerate() {
            all_of_branch(kind, branch)
                .and_then(|merged| schema_admit(&merged, depth + 1, nodes))
                .map_err(|e| e.in_scope(&format!("allOf[{idx}]")))?;
        }
        check_bounds(kind, schema, branches)?;
        // An enum or constant must satisfy the whole intersection wherever it appears. Check branch values once every branch has passed admission.
        for (idx, branch) in branches.iter().enumerate() {
            let check = |value| {
                validate_tool_value(schema, value).map_err(|e| e.in_scope(&format!("allOf[{idx}]")))
            };
            if let Some(values) = branch.find("enum")? {
                for value in values.array()? {
                    check(value)?;
                }
            }
            if let Some(value) = branch.find("const")? {
                check(value)?;
            }
        }
    } else if kind == b"integer" || kind == b"number" {
        check_bounds(kind, schema, &[])?;
    }
    Ok(())
}

pub(crate) fn parameter_type(kind: &[u8]) -> ParameterType {
    match kind {
        b"string" => ParameterType::RawString,
        b"boolean" => ParameterType::Boolean,
        b"number" | b"integer" => ParameterType::Number,
        b"object" => ParameterType::Object,
        b"array" => ParameterType::Array,
        // An untyped parameter parses like a union: JSON when the value is JSON, the raw string otherwise.
        b"any" | UNTYPED => ParameterType::JsonValue,
        _ => ParameterType::NullValue,
    }
}

fn validate_executor_string(raw: &[u8]) -> Result<()> {
    require(!raw.contains(&0), "NUL byte inside tool parameter")
}

const HISTORY_ARGUMENTS: JsonLimits = JsonLimits::new(6 * 65536, 65536, 33);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgumentUse {
    Executor,
    /// A past call to a tool the request no longer lists. Takes whatever a reply can carry, NUL included: JSON may escape one, and nothing here reaches an executor.
    Replay,
}

fn validate_argument_node(
    value: &Json,
    depth: usize,
    nodes: &mut usize,
    usage: ArgumentUse,
) -> Result<()> {
    *nodes += 1;
    let replay = usage == ArgumentUse::Replay;
    if replay {
        require(
            depth <= HISTORY_ARGUMENTS.depth && *nodes <= HISTORY_ARGUMENTS.nodes,
            "historical tool argument complexity bound",
        )?;
    } else {
        require(
            depth <= 32 && *nodes <= 16384,
            "executor tool argument complexity bound",
        )?;
    }
    match value.kind() {
        Kind::String if replay => Ok(()),
        Kind::String => validate_executor_string(value.string()?),
        Kind::Number => {
            let limit = if replay { f64::MAX } else { 1e300 };
            number(value, -limit, limit)?;
            Ok(())
        }
        Kind::Array => {
            if !replay {
                require(value.array()?.len() <= 4096, "tool array bound")?;
            }
            for item in value.array()? {
                validate_argument_node(item, depth + 1, nodes, usage)?;
            }
            Ok(())
        }
        Kind::Object => {
            if depth == 0 || !replay {
                require(value.object()?.len() <= 256, "too many tool parameters")?;
            }
            let mut seen: BTreeSet<&[u8]> = BTreeSet::new();
            for (key, item) in value.object()? {
                if depth == 0 {
                    safe_name(key, false)?;
                }
                require(
                    seen.insert(key.as_slice()),
                    "duplicate executor tool property",
                )?;
                if !replay {
                    validate_executor_string(key)?;
                }
                let before = *nodes;
                validate_argument_node(item, depth + 1, nodes, usage)?;
                // Generation parses each parameter separately. Only the outer keys name parameters.
                if replay && depth == 0 {
                    require(
                        *nodes - before <= ResponseLimits::default().json_nodes,
                        "historical tool parameter complexity bound",
                    )?;
                }
            }
            Ok(())
        }
        Kind::Boolean | Kind::Null => Ok(()),
    }
}

fn validate_arguments(value: &Json, usage: ArgumentUse) -> Result<()> {
    require(
        value.kind() == Kind::Object,
        "executor tool arguments must be a JSON object",
    )?;
    let mut nodes = 0;
    validate_argument_node(value, 0, &mut nodes, usage)
}

/// Validates executor-deferred tool arguments with bounded depth/size, finite numbers and representable strings.
pub fn validate_executor_tool_arguments(value: &Json) -> Result<()> {
    validate_arguments(value, ArgumentUse::Executor)
}

fn thinking_history(message: &Json, role: &[u8], max_request_bytes: usize) -> Result<()> {
    let Some(blocks) = message.find("thinking_blocks")? else {
        return Ok(());
    };
    require(
        role == b"assistant",
        "thinking blocks require assistant history",
    )?;
    require(blocks.array()?.len() <= 4096, "thinking block count bound")?;
    let mut text = Vec::new();
    for block in blocks.array()? {
        keys(block, &["type", "thinking", "signature"])?;
        require(
            field(block, "type")?.string()? == b"thinking",
            "unsupported thinking block type",
        )?;
        if let Some(signature) = block.find("signature")? {
            require(
                signature.string()?.is_empty(),
                "signed thinking blocks are unsupported",
            )?;
        }
        let part = field(block, "thinking")?.string()?;
        require(
            part.len() <= max_request_bytes - text.len(),
            "thinking history bound",
        )?;
        text.extend_from_slice(part);
    }
    let reasoning = match message.find("reasoning_content")? {
        Some(value) if !value.is_null() => value.string()?,
        _ => b"",
    };
    require(
        text == reasoning,
        "thinking history differs from reasoning content",
    )
}

/// Checks the conversation so far. Returns how many of its calls name a tool the request does not list.
pub(crate) fn history(
    messages: &Json,
    tools: &[Vec<u8>],
    schemas: &[Json],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    max_request_bytes: usize,
) -> Result<u32> {
    let items = messages
        .array()
        .map_err(|e| AdmissionError::from(e).in_scope("messages"))?;
    require(
        !items.is_empty() && items.len() <= 4096,
        "API history bound",
    )
    .map_err(|e| e.in_scope("messages"))?;
    let mut pending: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut used: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut unlisted: u32 = 0;
    for (msg_idx, message) in items.iter().enumerate() {
        (|| -> Result<()> {
            keys(
                message,
                &[
                    "role",
                    "content",
                    "reasoning_content",
                    "thinking_blocks",
                    "tool_calls",
                    "tool_call_id",
                    "name",
                ],
            )?;
            let role = field(message, "role")?.string()?;
            require(
                matches!(
                    role,
                    b"system" | b"developer" | b"user" | b"assistant" | b"tool"
                ),
                "unsupported API message role",
            )
            .map_err(|e| e.in_scope("role"))?;
            thinking_history(message, role, max_request_bytes)?;
            if let Some(content) = message.find("content")? {
                if content.kind() == Kind::Array {
                    require(content.array()?.len() <= 4096, "text content part bound")
                        .map_err(|e| e.in_scope("content"))?;
                    for (part_idx, part) in content.array()?.iter().enumerate() {
                        (|| -> Result<()> {
                            keys(part, &["type", "text"])?;
                            require(
                                field(part, "type")?.string()? == b"text",
                                "only text content parts supported",
                            )?;
                            field(part, "text")?.string()?;
                            Ok(())
                        })()
                        .map_err(|e| e.in_scope(&format!("content[{part_idx}]")))?;
                    }
                } else {
                    require(
                        content.is_null() || content.kind() == Kind::String,
                        "unsupported message content",
                    )
                    .map_err(|e| e.in_scope("content"))?;
                }
            }
            if role == b"tool" {
                require(
                    message.find("tool_calls")?.is_none()
                        && message.find("reasoning_content")?.is_none(),
                    "invalid tool result fields",
                )?;
                require(
                    !field(message, "content")?.is_null(),
                    "tool result requires text content",
                )?;
                let id = field(message, "tool_call_id")?.string()?;
                let Some(found) = pending.get(id).cloned() else {
                    return Err(
                        AdmissionError::Refused("unsolicited or duplicate tool result")
                            .in_scope("tool_call_id"),
                    );
                };
                if let Some(name) = message.find("name")? {
                    require(
                        name.string()? == found.as_slice(),
                        "tool result name/ID disagreement",
                    )?;
                }
                pending.remove(id);
            } else {
                require(
                    pending.is_empty(),
                    "missing tool results before next message",
                )?;
                require(
                    message.find("tool_call_id")?.is_none() && message.find("name")?.is_none(),
                    "tool identity field outside tool result",
                )?;
                if role != b"assistant" {
                    require(
                        !field(message, "content")?.is_null(),
                        "message requires text content",
                    )?;
                }
                if let Some(reasoning) = message.find("reasoning_content")? {
                    require(
                        role == b"assistant"
                            && (reasoning.is_null() || reasoning.kind() == Kind::String),
                        "invalid reasoning history",
                    )
                    .map_err(|e| e.in_scope("reasoning_content"))?;
                }
                if let Some(calls) = message.find("tool_calls")? {
                    require(
                        role == b"assistant"
                            && !calls.array()?.is_empty()
                            && calls.array()?.len() <= 128,
                        "invalid assistant tool history",
                    )
                    .map_err(|e| e.in_scope("tool_calls"))?;
                    for (call_idx, call) in calls.array()?.iter().enumerate() {
                        (|| -> Result<()> {
                            keys(call, &["id", "type", "function", "index"])?;
                            if let Some(index) = call.find("index")? {
                                require(
                                    index.unsigned_integer()? < 128,
                                    "historical tool index bound",
                                )?;
                            }
                            require(
                                field(call, "type")?.string()? == b"function",
                                "unsupported historical call type",
                            )?;
                            let id = field(call, "id")?.string()?.to_vec();
                            require(
                                !id.is_empty() && id.len() <= 128 && used.insert(id.clone()),
                                "invalid/duplicate historical tool ID",
                            )?;
                            let function = field(call, "function")?;
                            keys(function, &["name", "arguments"])
                                .map_err(|e| e.in_scope("function"))?;
                            let name = field(function, "name")
                                .map_err(|e| e.in_scope("function"))?
                                .string()?;
                            let found = tools.iter().position(|tool| tool.as_slice() == name);
                            if found.is_none() {
                                // A client can stop listing a tool it has already called: Codex sends no tools when it compacts, and an MCP server can disconnect. There is no schema to check the call against, so only bound what the prompt will carry.
                                safe_name(name, true).map_err(|e| e.in_scope("function.name"))?;
                                unlisted += 1;
                            }
                            let arguments =
                                field(function, "arguments").map_err(|e| e.in_scope("function"))?;
                            require(
                                arguments.kind() == Kind::Object
                                    || arguments.kind() == Kind::String,
                                "invalid historical tool arguments",
                            )
                            .map_err(|e| e.in_scope("function.arguments"))?;
                            let parsed;
                            let value = if arguments.kind() == Kind::String {
                                // The server emits `arguments` from a call of at most 64 KiB, and escaping can grow each byte to six (`\u000a`). Accept everything this server can emit, so a client that echoes it verbatim is not refused on its next turn.
                                parsed = parse_json_limited(arguments.string()?, HISTORY_ARGUMENTS)
                                    .map_err(|e| {
                                        AdmissionError::from(e).in_scope("function.arguments")
                                    })?;
                                &parsed
                            } else {
                                arguments
                            };
                            match found {
                                Some(index) if tool_args == ToolArgValidation::Strict => {
                                    validate_tool_value_with_policy(
                                        &schemas[index],
                                        value,
                                        tool_enums,
                                    )
                                }
                                Some(_) => validate_executor_tool_arguments(value),
                                None => validate_arguments(value, ArgumentUse::Replay),
                            }
                            .map_err(|e| e.in_scope("function.arguments"))?;
                            pending.entry(id).or_insert_with(|| name.to_vec());
                            Ok(())
                        })()
                        .map_err(|e| e.in_scope(&format!("tool_calls[{call_idx}]")))?;
                    }
                }
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope(&format!("messages[{msg_idx}]")))?;
    }
    require(
        pending.is_empty(),
        "request ends with unanswered tool calls",
    )
    .map_err(|e| e.in_scope("messages"))?;
    Ok(unlisted)
}

/// The response parser's tool manifest, as JSON (`parser_manifest`).
pub(crate) fn parser_manifest(tools: &[ToolSpec]) -> Json {
    const TYPES: [&str; 7] = [
        "string", "boolean", "number", "object", "array", "null", "any",
    ];
    Json::Array(
        tools
            .iter()
            .map(|tool| {
                let parameters = tool
                    .parameters
                    .iter()
                    .map(|p| {
                        Json::new_object([
                            ("name", Json::from(p.name.clone())),
                            ("type", Json::from(TYPES[p.r#type as usize])),
                            ("required", Json::Bool(p.required)),
                        ])
                    })
                    .collect();
                Json::new_object([
                    ("name", Json::from(tool.name.clone())),
                    ("parameters", Json::Array(parameters)),
                ])
            })
            .collect(),
    )
}

/// One SSE `chat.completion.chunk`.
pub(crate) fn chunk(id: &[u8], alias: &[u8], created: u64, delta: Json, finish: Json) -> Json {
    Json::new_object([
        ("id", Json::from(id)),
        ("object", Json::from("chat.completion.chunk")),
        ("created", Json::integer(created)),
        ("model", Json::from(alias)),
        (
            "choices",
            Json::Array(vec![Json::new_object([
                ("index", Json::integer(0)),
                ("delta", delta),
                ("finish_reason", finish),
            ])]),
        ),
    ])
}

pub(crate) fn worker_execution(value: &Json, selected: &str) -> Result<()> {
    require(
        selected == "direct" || selected == "recurrent-replay",
        "unsupported serving startup execution mode",
    )?;
    require(
        field(value, "small_gemv_column_splits")?.unsigned_integer()? == 16
            && field(value, "block_gemv_formats")?.unsigned_integer()? == 3
            && field(value, "stack_execution")?.string()? == selected.as_bytes(),
        "worker execution policy changed",
    )?;
    if selected == "recurrent-replay" {
        require(
            field(value, "replay_prepared")?.boolean()?
                && field(value, "recurrent_replay_captures")?.unsigned_integer()? == 24
                && field(value, "mapped_weight_region_limit_bytes")?.unsigned_integer()? == 4 << 30,
            "owned recurrent replay preparation/capture/region identity mismatch",
        )?;
    }
    Ok(())
}

pub(crate) fn broker_storage(value: &Json, ready: &Json) -> Result<()> {
    let slots = field(ready, "checkpoint_slots")?.unsigned_integer()?;
    let budget = field(ready, "checkpoint_combined_budget_bytes")?.unsigned_integer()?;
    require(
        slots != 0 && slots <= 4 && budget != 0 && budget <= (512 << 20),
        "invalid serving broker storage preparation",
    )?;
    require(
        field(value, "checkpoint_slots")?.unsigned_integer()? == slots
            && field(value, "checkpoint_combined_budget_bytes")?.unsigned_integer()? == budget,
        "serving broker configuration changed",
    )?;
    let mut total: u64 = 0;
    for name in [
        "checkpoint_host_bytes",
        "checkpoint_store_host_bytes",
        "checkpoint_gpu_bytes",
    ] {
        let bytes = field(value, name)?.unsigned_integer()?;
        require(
            bytes != 0
                && bytes <= budget.wrapping_sub(total)
                && bytes == field(ready, name)?.unsigned_integer()?,
            "serving broker storage charge changed",
        )?;
        total = total.wrapping_add(bytes);
    }
    Ok(())
}

/// CPU-only startup admission for the fixed owned target policy. Every field is mandatory and type-checked; absent metadata never implies the direct path.
pub fn validate_worker_ready(
    ready: &Json,
    stack_execution: &str,
    checkpoint_slots: u32,
    checkpoint_budget: u64,
) -> Result<()> {
    require(
        field(ready, "event")?.string()? == b"ready"
            && field(ready, "maximum_generated_tokens")?.unsigned_integer()? == 4096,
        "owned worker readiness/execution identity mismatch",
    )?;
    worker_execution(ready, stack_execution)?;
    require(
        checkpoint_slots <= 4
            && checkpoint_budget <= (512 << 20)
            && (checkpoint_slots != 0) == (checkpoint_budget != 0),
        "invalid serving broker preparation",
    )?;
    if checkpoint_slots != 0 {
        require(
            stack_execution == "direct"
                && field(ready, "checkpoint_broker")?.boolean()?
                && field(ready, "broker_epoch")?.unsigned_integer()? != 0
                && field(ready, "checkpoint_slots")?.unsigned_integer()?
                    == u64::from(checkpoint_slots)
                && field(ready, "checkpoint_combined_budget_bytes")?.unsigned_integer()?
                    == checkpoint_budget,
            "owned broker readiness identity mismatch",
        )?;
        broker_storage(ready, ready)?;
    } else if let Some(enabled) = ready.find("checkpoint_broker")? {
        require(!enabled.boolean()?, "unexpected serving broker capability")?;
    }
    Ok(())
}

/// Validates the supported schema subset recursively under strict `enum` enforcement.
pub fn validate_tool_value(schema: &Json, value: &Json) -> Result<()> {
    validate_tool_value_with_policy(schema, value, ToolEnumValidation::Strict)
}

/// Validates the supported schema subset recursively under the selected `ToolEnumValidation` policy.
pub fn validate_tool_value_with_policy(
    schema: &Json,
    value: &Json,
    tool_enums: ToolEnumValidation,
) -> Result<()> {
    let kind = schema_type(schema)?;
    if kind == b"any" {
        return require(
            field(schema, "anyOf")?
                .array()?
                .iter()
                .any(|branch| validate_tool_value_with_policy(branch, value, tool_enums).is_ok()),
            "tool value matches no schema alternative",
        );
    }
    if kind == UNTYPED {
        // Any JSON value satisfies an untyped schema. The executor policy still bounds what it forwards.
        if tool_enums == ToolEnumValidation::Executor {
            let mut nodes = 0;
            validate_argument_node(value, 1, &mut nodes, ArgumentUse::Executor)?;
        }
        return Ok(());
    }
    match kind {
        b"string" => {
            require(value.kind() == Kind::String, "tool value is not string")?;
            if tool_enums == ToolEnumValidation::Executor {
                validate_executor_string(value.string()?)?;
            }
            let minimum = schema.find("minLength")?;
            let maximum = schema.find("maxLength")?;
            let pattern = schema.find("pattern")?;
            if minimum.is_some() || maximum.is_some() || pattern.is_some() {
                // JSON Schema counts a string's length, and matches a pattern, in Unicode code points, not bytes.
                let text = value.string()?;
                let (scalars, length) = if pattern.is_some() {
                    let scalars = unicode_scalars(text).map_err(JsonError::from)?;
                    let length = scalars.len();
                    (scalars, length as u64)
                } else {
                    let length = scalar_str(text).map_err(JsonError::from)?.chars().count();
                    (Vec::new(), length as u64)
                };
                if let Some(minimum) = minimum {
                    require(
                        length >= minimum.unsigned_integer()?,
                        "tool string below minLength",
                    )?;
                }
                if let Some(maximum) = maximum {
                    require(
                        length <= maximum.unsigned_integer()?,
                        "tool string above maxLength",
                    )?;
                }
                if let Some(pattern) = pattern {
                    require(
                        compile(pattern.string()?)?.matches(&scalars),
                        "tool string does not match pattern",
                    )?;
                }
            }
        }
        b"boolean" => require(value.kind() == Kind::Boolean, "tool value is not boolean")?,
        b"null" => require(value.is_null(), "tool value is not null")?,
        b"number" | b"integer" => {
            number(value, -1e300, 1e300)?;
            let n = decimal(value)?;
            let safe = decimal(&Json::integer(MAX_SAFE_INTEGER as u64))?;
            let mut magnitude = n.clone();
            magnitude.negative = false;
            require(
                kind != b"integer"
                    || ((n.digits == b"0" || n.exponent >= 0)
                        && compare(&magnitude, &safe) <= 0
                        && !value.number_lexeme()?.contains(['.', 'e', 'E'])),
                "tool integer must use exact safe-integer syntax",
            )?;
            if let Some(minimum) = schema.find("minimum")? {
                require(
                    compare(&n, &decimal(minimum)?) >= 0,
                    "tool value below minimum",
                )?;
            }
            if let Some(maximum) = schema.find("maximum")? {
                require(
                    compare(&n, &decimal(maximum)?) <= 0,
                    "tool value above maximum",
                )?;
            }
            if let Some(minimum) = schema.find("exclusiveMinimum")? {
                require(
                    compare(&n, &decimal(minimum)?) > 0,
                    "tool value at or below exclusive minimum",
                )?;
            }
            if let Some(maximum) = schema.find("exclusiveMaximum")? {
                require(
                    compare(&n, &decimal(maximum)?) < 0,
                    "tool value at or above exclusive maximum",
                )?;
            }
            if let Some(step) = schema.find("multipleOf")? {
                require(
                    multiple(&n, divisor(step)?),
                    "tool value is not a multiple of multipleOf",
                )?;
            }
        }
        b"array" => {
            let items = value.array()?;
            require(items.len() <= 4096, "tool array bound")?;
            if let Some(minimum) = schema.find("minItems")? {
                require(
                    (items.len() as u64) >= minimum.unsigned_integer()?,
                    "tool array below minItems",
                )?;
            }
            if let Some(maximum) = schema.find("maxItems")? {
                require(
                    (items.len() as u64) <= maximum.unsigned_integer()?,
                    "tool array above maxItems",
                )?;
            }
            for item in items {
                validate_tool_value_with_policy(field(schema, "items")?, item, tool_enums)?;
            }
            // After the items are validated, so every number below has an admitted lexeme and nesting is bounded by the schema.
            if let Some(unique) = schema.find("uniqueItems")?
                && unique.boolean()?
            {
                let mut seen = BTreeSet::new();
                for item in items {
                    let mut key = Vec::new();
                    canonical(item, &mut key)?;
                    require(seen.insert(key), "tool array repeats an item")?;
                }
            }
        }
        _ => {
            let properties = schema.find("properties")?;
            for (name, item) in value.object()? {
                let child = match properties {
                    Some(properties) => properties.find(name)?,
                    None => None,
                };
                let Some(child) = child else {
                    return Err(AdmissionError::Refused("unknown tool property"));
                };
                validate_tool_value_with_policy(child, item, tool_enums)?;
            }
            if let Some(required) = schema.find("required")? {
                for name in required.array()? {
                    require(
                        value.find(name.string()?)?.is_some(),
                        "missing required tool property",
                    )?;
                }
            }
        }
    }
    if let Some(all) = schema.find("allOf")? {
        for branch in all.array()? {
            validate_tool_value_with_policy(&all_of_branch(kind, branch)?, value, tool_enums)?;
        }
    }
    if tool_enums == ToolEnumValidation::Strict
        && let Some(values) = schema.find("enum")?
    {
        let mut found = false;
        for candidate in values.array()? {
            if candidate.kind() == Kind::Number && value.kind() == Kind::Number {
                found |= compare(&decimal(candidate)?, &decimal(value)?) == 0;
            } else {
                found |= candidate.dump()? == value.dump()?;
            }
        }
        require(found, "tool value outside enum")?;
    }
    // A constant is an enum of one value, so it follows the enum policy.
    if tool_enums == ToolEnumValidation::Strict
        && let Some(expected) = schema.find("const")?
    {
        let same = if expected.kind() == Kind::Number && value.kind() == Kind::Number {
            compare(&decimal(expected)?, &decimal(value)?) == 0
        } else {
            expected.dump()? == value.dump()?
        };
        require(same, "tool value differs from const")?;
    }
    Ok(())
}

/// Checks announced controller sampling modes before rendering or worker submission.
pub fn validate_calibrated_sampling(sampling: &Json, ready: &Json) -> Result<()> {
    if ready.kind() != Kind::Object
        || ready
            .find("native_measured_controller")?
            .is_none_or(|value| value != &Json::Bool(true))
    {
        return Ok(());
    }
    let temperature = number(field(sampling, "temperature")?, 0.0, 100.0)?;
    let mode: &[u8] = if temperature == 0.0 {
        b"greedy".as_slice()
    } else {
        require(
            temperature == 1.0 && number(field(sampling, "min_p")?, 0.0, 1.0)? == 0.0,
            "sampling policy is not calibrated by measured profile",
        )?;
        let top_k = field(sampling, "top_k")?.unsigned_integer()?;
        let top_p = number(field(sampling, "top_p")?, 0.0, 1.0)?;
        if top_k == 20 && top_p == 0.95 {
            b"coding"
        } else {
            require(
                top_p == 1.0 && matches!(top_k, 0 | 20),
                "sampling policy is not calibrated by measured profile",
            )?;
            if top_k == 20 { b"topk" } else { b"full" }
        }
    };
    let modes = field(ready, "native_controller_sampling_modes")?.array()?;
    require(
        !modes.is_empty()
            && modes.len() <= 4
            && modes
                .iter()
                .any(|value| value.string().is_ok_and(|value| value == mode)),
        "sampling mode is not calibrated by measured profile",
    )
}

/// What admission ignored, left out of or set on a request, for the request's timing record. Counts and flags only: field and tool names stay out of telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdmissionNotes {
    /// Codex supplied metadata without a recognised compaction or tool turn.
    pub client_metadata_ignored: bool,
    /// Claude Code's `context_management` asked for all thinking to be kept, which needs nothing done.
    pub context_management_ignored: bool,
    /// The client requested a thinking display mode that this server does not implement.
    pub thinking_display_ignored: bool,
    /// The reasoning ceiling set because the request turned thinking on and named no budget. Zero when none was set.
    pub thinking_cap: u32,
    /// `defer_loading` tools left out because nothing in the conversation has loaded them.
    pub tools_deferred: u32,
    /// Deferred tools that remain callable after applying `tool_choice`.
    pub tools_loaded: u32,
    /// Namespace members declared under a qualified name.
    pub namespace_members_declared: u32,
    /// Namespace members left out because their qualified name is not a valid function name.
    pub namespace_members_unnameable: u32,
    /// Earlier calls to tools the request does not list.
    pub unlisted_tool_calls: u32,
    /// Tool references left out because they name no deferred tool in the request.
    pub tool_references_ignored: u32,
    /// `system` messages that follow a user or assistant turn.
    pub late_system_messages: u32,
    /// Whether those were hoisted to the start of the prompt, as the Flash-Next template needs.
    pub late_system_hoisted: bool,
}

impl AdmissionNotes {
    /// Whether there is anything to record.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// A declared tool that is a member of a Responses `namespace` tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespacedTool {
    /// The name the model sees and calls: `<namespace>__<member>`.
    pub qualified: Vec<u8>,
    pub namespace: Vec<u8>,
    pub member: Vec<u8>,
}

/// `AdmittedChat`.
#[derive(Clone)]
pub struct AdmittedChat {
    pub render: Json,
    pub sampling: Json,
    pub manifest: Vec<ToolSpec>,
    pub schemas: Vec<Json>,
    pub names: Vec<Vec<u8>>,
    pub seed: Option<u64>,
    pub tool_choice: Vec<u8>,
    pub named_tool_choice: bool,
    pub single_tool_call: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub thinking: bool,
    /// Keep Messages thinking blocks and signatures but hide the reasoning text.
    pub omit_thinking: bool,
    pub thinking_budget: Option<u32>,
    /// The ceiling `/v1/messages` and `/v1/responses` put on reasoning when thinking is on and the
    /// client named no budget. It closes the reasoning like a budget does, but it is not the
    /// client's own first attempt, so it does not ask the worker to keep a retry point.
    pub thinking_cap: Option<u32>,
    pub maximum_tokens: u32,
    pub stop_sequences: Vec<Vec<u8>>,
    /// Members of Responses `namespace` tools among `names`. Empty on the other routes.
    pub namespaced: Vec<NamespacedTool>,
    pub(crate) codex: Option<crate::codex::CodexTurn>,
    /// What admission ignored or left out.
    pub notes: AdmissionNotes,
}

impl AdmittedChat {
    /// Only a server-selected ceiling shrinks when the prompt leaves less room for the answer.
    pub fn thinking_limit(&self, available: u32) -> Option<u32> {
        self.thinking_budget.or_else(|| {
            self.thinking_cap
                .map(|cap| cap.min(available / 2))
                .filter(|&cap| cap != 0)
        })
    }

    /// Whether this is a client's own budgeted attempt, the only kind the worker keeps a retry point for.
    pub fn budgeted_attempt(&self) -> bool {
        self.thinking && self.thinking_budget.is_some()
    }
}

impl fmt::Debug for AdmittedChat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Messages, tool schemas and names stay out of debug output.
        formatter
            .debug_struct("AdmittedChat")
            .field("tools", &self.names.len())
            .field("stream", &self.stream)
            .field("thinking", &self.thinking)
            .field("maximum_tokens", &self.maximum_tokens)
            .finish_non_exhaustive()
    }
}

impl AdmittedChat {
    // A raw string slot renders "true" and true identically. Executors may accept a non-string here, but a session cannot safely infer its type from the prompt.
    pub(crate) fn executor_history_replayable(&self) -> Result<bool> {
        if self.manifest.is_empty() {
            return Ok(true);
        }
        for message in field(&self.render, "messages")?.array()? {
            let Some(Json::Array(calls)) = message.find("tool_calls")? else {
                continue;
            };
            for call in calls {
                let function = field(call, "function")?;
                let name = field(function, "name")?.string()?;
                let Some(tool) = self.manifest.iter().find(|tool| tool.name == name) else {
                    continue;
                };
                let arguments = field(function, "arguments")?;
                let parsed;
                let values = if let Json::String(encoded) = arguments {
                    parsed = parse_json(encoded)?;
                    &parsed
                } else {
                    arguments
                };
                for parameter in &tool.parameters {
                    if parameter.r#type == ParameterType::RawString
                        && values
                            .find(&parameter.name)?
                            .is_some_and(|value| value.kind() != Kind::String)
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    // A tool can appear in history even when its declaration is absent from the header. Keep the declared string parameters so they still render as raw text.
    pub(crate) fn history_properties(&self, declared: usize) -> tokspur_json::Object {
        let mut hidden = Vec::new();
        for (index, tool) in self.manifest.iter().enumerate() {
            let visible = if self.named_tool_choice {
                tool.name == self.tool_choice
            } else {
                self.tool_choice != b"none" && index < declared
            };
            if visible {
                continue;
            }
            let mut properties = Vec::new();
            for param in &tool.parameters {
                if param.r#type == ParameterType::RawString {
                    properties.push((
                        param.name.clone(),
                        Json::new_object([("type", Json::from("string"))]),
                    ));
                }
            }
            if !properties.is_empty() {
                hidden.push((tool.name.clone(), Json::Object(properties)));
            }
        }
        hidden
    }
}

/// `admit_chat`: validates one OpenAI-style request without side effects under strict `enum` enforcement.
pub fn admit_chat(request: &Json, alias: &[u8]) -> Result<AdmittedChat> {
    admit_chat_with_policy(request, alias, ToolEnumValidation::Strict)
}

/// `admit_chat`: validates one OpenAI-style request without side effects under the selected `ToolEnumValidation` policy.
pub fn admit_chat_with_policy(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
) -> Result<AdmittedChat> {
    admit_chat_with_policies(request, alias, tool_enums, ToolArgValidation::Strict)
}

/// `admit_chat`: validates one OpenAI-style request without side effects under the selected `ToolEnumValidation` and `ToolArgValidation` policies.
pub fn admit_chat_with_policies(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
) -> Result<AdmittedChat> {
    admit_chat_with_context(request, alias, tool_enums, tool_args, 65_536)
}

/// How many times longer than the received body a request's canonical dump can be. The writer spells every control character as six bytes (`\u000a`) where a client may send two (`\n`), and nothing else grows.
pub(crate) const DUMP_GROWTH: usize = 3;

/// How many bytes shorter than its dump a client could have sent `value`: JSON has a two-byte escape for `\b`, `\t`, `\n`, `\f` and `\r`, which the writer spells as six. Call after a dump has bounded the nesting.
pub(crate) fn short_escape_savings(value: &Json) -> usize {
    fn text(bytes: &[u8]) -> usize {
        4 * bytes
            .iter()
            .filter(|&&c| matches!(c, 0x08..=0x0a | 0x0c | 0x0d))
            .count()
    }
    match value {
        Json::String(bytes) => text(bytes),
        Json::Array(items) => items.iter().map(short_escape_savings).sum(),
        Json::Object(fields) => fields
            .iter()
            .map(|(name, item)| text(name) + short_escape_savings(item))
            .sum(),
        Json::Null | Json::Bool(_) | Json::Number(_) => 0,
    }
}

/// Returns `(max_request_bytes, max_json_values)` for a checked serving context geometry.
pub const fn context_request_limits(context_length: u32) -> Option<(usize, usize)> {
    match context_length {
        8_192 => Some((256 * 1024, 37_500)),
        32_768 => Some((512 * 1024, 75_000)),
        65_536 => Some((1024 * 1024, 150_000)),
        131_072 => Some((4 * 1024 * 1024, 300_000)),
        262_144 | 524_288 | 1_048_576 => Some((8 * 1024 * 1024, 300_000)),
        _ => None,
    }
}

/// `admit_chat`: validates one OpenAI-style request without side effects under the selected policies and configured context length.
pub fn admit_chat_with_context(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
) -> Result<AdmittedChat> {
    admit_chat_for_model(request, alias, tool_enums, tool_args, context_length, false)
}

pub(crate) fn admit_chat_for_model(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
    qwen4: bool,
) -> Result<AdmittedChat> {
    admit_chat_with_defaults(
        request,
        alias,
        tool_enums,
        tool_args,
        context_length,
        qwen4,
        true,
    )
}

pub(crate) fn admit_chat_with_defaults(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
    qwen4: bool,
    default_thinking: bool,
) -> Result<AdmittedChat> {
    let Some((max_request_bytes, _)) = context_request_limits(context_length) else {
        return Err(AdmissionError::Refused(
            "unsupported serving context length",
        ));
    };
    // The request is measured as a client could have sent it, not as the writer spells it: a body within the limit must not be refused because its newlines and tabs dump to six bytes each. The dump still refuses what only a value built in code can hold (invalid UTF-8, a duplicate key, nesting beyond 64).
    let dumped = request.dump_limited(DUMP_GROWTH * max_request_bytes)?;
    require(
        dumped.len() - short_escape_savings(request) <= max_request_bytes,
        "chat request exceeds byte limit",
    )?;
    keys(
        request,
        &[
            "model",
            "messages",
            "n",
            "parallel_tool_calls",
            "stream",
            "stream_options",
            "keep_alive",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "seed",
            "stop",
            "tools",
            "tool_choice",
            "enable_thinking",
            "preserve_thinking",
            "reasoning_effort",
            "thinking_budget",
            "chat_template_kwargs",
            "presence_penalty",
            "repetition_penalty",
        ],
    )?;
    require(
        field(request, "model")?.string()? == alias,
        "unknown model alias",
    )?;
    let mut out = AdmittedChat {
        render: Json::Null,
        sampling: Json::Null,
        manifest: Vec::new(),
        schemas: Vec::new(),
        names: Vec::new(),
        seed: None,
        tool_choice: Vec::new(),
        named_tool_choice: false,
        single_tool_call: false,
        stream: false,
        include_usage: false,
        thinking: default_thinking,
        omit_thinking: false,
        thinking_budget: None,
        thinking_cap: None,
        maximum_tokens: 8192,
        stop_sequences: Vec::new(),
        namespaced: Vec::new(),
        codex: None,
        notes: AdmissionNotes::default(),
    };
    if let Some(stop) = request.find("stop")? {
        out.stop_sequences = admit_stop_sequences(stop, true).map_err(|e| e.in_scope("stop"))?;
    }
    if let Some(n) = request.find("n")? {
        require(n.unsigned_integer()? == 1, "only n=1 is supported")?;
    }
    if let Some(parallel) = request.find("parallel_tool_calls")? {
        out.single_tool_call = !parallel.boolean()?;
    }
    if let Some(p) = request.find("stream")? {
        out.stream = p.boolean()?;
    }
    if let Some(options) = request.find("stream_options")? {
        require(out.stream, "stream_options requires streaming")?;
        keys(options, &["include_usage"])?;
        if let Some(include) = options.find("include_usage")? {
            out.include_usage = include.boolean()?;
        }
    }
    // Numeric lifetime hints do not change the owned worker's supervised lifetime.
    if let Some(keep) = request.find("keep_alive")? {
        if keep.kind() == Kind::String {
            let value = keep.string()?;
            let numeric = value
                .strip_suffix(b"ms")
                .or_else(|| value.strip_suffix(b"s"))
                .or_else(|| value.strip_suffix(b"m"))
                .or_else(|| value.strip_suffix(b"h"))
                .unwrap_or(value);
            require(
                !value.is_empty()
                    && value.len() <= 64
                    && (value == b"-1"
                        || (!numeric.is_empty()
                            && numeric.iter().all(|c| c.is_ascii_digit() || *c == b'.')
                            && numeric.iter().filter(|c| **c == b'.').count() <= 1
                            && numeric.iter().any(u8::is_ascii_digit))),
                "invalid keep_alive duration hint",
            )?;
        } else {
            number(keep, -1.0, 1e12)?;
        }
    }
    let template_options = request.find("chat_template_kwargs")?;
    if let Some(template) = template_options {
        keys(
            template,
            &[
                "enable_thinking",
                "preserve_thinking",
                "reasoning_effort",
                "thinking_budget",
            ],
        )?;
    }
    let mut canonical_options = Vec::new();
    for name in ["enable_thinking", "preserve_thinking", "reasoning_effort"] {
        let outer = request.find(name)?;
        let inner = match template_options {
            Some(template) => template.find(name)?,
            None => None,
        };
        if name == "reasoning_effort" {
            if let Some(p) = outer {
                p.string()?;
            }
            if let Some(p) = inner {
                p.string()?;
            }
        } else {
            if let Some(p) = outer {
                p.boolean()?;
            }
            if let Some(p) = inner {
                p.boolean()?;
            }
        }
        if let (Some(a), Some(b)) = (outer, inner) {
            require(a.dump()? == b.dump()?, "conflicting chat template options")?;
        }
        if let Some(selected) = outer.or(inner) {
            canonical_options.push((name.as_bytes().to_vec(), selected.clone()));
        }
    }
    let outer_budget = request.find("thinking_budget")?;
    let inner_budget = match template_options {
        Some(template) => template.find("thinking_budget")?,
        None => None,
    };
    let mut raw_thinking_budget = None;
    if let Some(p) = outer_budget {
        let n = p.unsigned_integer()?;
        require(n <= 32768, "thinking budget must be 0..32768")?;
        raw_thinking_budget = Some(n as u32);
    }
    if let Some(p) = inner_budget {
        let n = p.unsigned_integer()?;
        require(n <= 32768, "thinking budget must be 0..32768")?;
        if let Some(outer_val) = raw_thinking_budget {
            require(outer_val == n as u32, "conflicting chat template options")?;
        }
        raw_thinking_budget = Some(n as u32);
    }
    let options = Json::Object(canonical_options);
    let mut explicit_thinking = None;
    if let Some(p) = options.find("enable_thinking")? {
        let val = p.boolean()?;
        explicit_thinking = Some(val);
        out.thinking = val;
    }
    if let Some(budget) = raw_thinking_budget {
        if budget == 0 {
            require(
                explicit_thinking != Some(true),
                "conflicting thinking options",
            )?;
            out.thinking = false;
        } else if explicit_thinking != Some(false) {
            // A positive budget only caps thinking. With thinking explicitly off there is nothing to cap, so the budget is ignored and not refused: clients keep a fixed budget and toggle thinking.
            out.thinking_budget = Some(budget);
        }
    }
    if let Some(p) = options.find("reasoning_effort")? {
        let effort = p.string()?;
        if qwen4 {
            if matches!(effort, b"off" | b"none") {
                require(
                    explicit_thinking != Some(true),
                    "conflicting thinking options",
                )?;
                out.thinking = false;
                out.thinking_budget = None;
            } else {
                require(
                    out.thinking && matches!(effort, b"low" | b"medium" | b"high" | b"xhigh"),
                    "unsupported Qwen4 reasoning effort",
                )?;
            }
        } else {
            require(
                matches!(effort, b"xhigh" | b"high" | b"medium" | b"low")
                    || (!out.thinking && effort == b"none"),
                "unsupported reasoning effort",
            )?;
        }
    }
    require(
        !(request.find("max_tokens")?.is_some()
            && request.find("max_completion_tokens")?.is_some()),
        "provide only one output limit",
    )?;
    let limit = match request.find("max_tokens")? {
        Some(limit) => Some(limit),
        None => request.find("max_completion_tokens")?,
    };
    if let Some(limit) = limit {
        let n = limit.unsigned_integer()?;
        require(n != 0 && n <= 32768, "output limit must be 1..32768")?;
        out.maximum_tokens = n as u32;
    }
    for name in ["presence_penalty", "repetition_penalty"] {
        if let Some(p) = request.find(name)? {
            let neutral = parse_json(if name == "presence_penalty" {
                b"0"
            } else {
                b"1"
            })?;
            require(
                compare(&decimal(p)?, &decimal(&neutral)?) == 0,
                "non-neutral sampling penalty is unsupported",
            )?;
        }
    }
    let temperature = match request.find("temperature")? {
        Some(value) => number(value, 0.0, 100.0)?,
        None => 0.0,
    };
    let top_p = match request.find("top_p")? {
        Some(value) => number(value, 0.0, 1.0)?,
        None => 1.0,
    };
    require(top_p > 0.0, "top_p must be positive")?;
    let min_p = match request.find("min_p")? {
        Some(value) => number(value, 0.0, 1.0)?,
        None => 0.0,
    };
    let top_k = match request.find("top_k")? {
        Some(value) => value.unsigned_integer()?,
        None => 0,
    };
    require(top_k <= 248_320, "top_k bound")?;
    out.sampling = Json::new_object([
        ("temperature", real(temperature)?),
        ("top_k", Json::integer(top_k)),
        ("top_p", real(top_p)?),
        ("min_p", real(min_p)?),
    ]);
    if let Some(seed) = request.find("seed")? {
        out.seed = Some(seed.unsigned_integer()?);
    }
    let mut declarations: Vec<Json> = Vec::new();
    let mut names: BTreeSet<Vec<u8>> = BTreeSet::new();
    if let Some(tools) = request.find("tools")? {
        let tool_items = tools
            .array()
            .map_err(|e| AdmissionError::from(e).in_scope("tools"))?;
        require(tool_items.len() <= 64, "API tool limit").map_err(|e| e.in_scope("tools"))?;
        for (tool_idx, declaration) in tool_items.iter().enumerate() {
            (|| -> Result<()> {
                keys(declaration, &["type", "function"])?;
                require(
                    field(declaration, "type")?.string()? == b"function",
                    "unsupported tool type",
                )?;
                let function = field(declaration, "function")?;
                keys(function, &["name", "description", "parameters", "strict"])
                    .map_err(|e| e.in_scope("function"))?;
                let name = field(function, "name")
                    .map_err(|e| e.in_scope("function"))?
                    .string()?
                    .to_vec();
                safe_name(&name, true).map_err(|e| e.in_scope("function.name"))?;
                require(names.insert(name.clone()), "duplicate tool name")
                    .map_err(|e| e.in_scope("function.name"))?;
                if let Some(description) = function.find("description")? {
                    require(
                        description.string()?.len() <= 16384,
                        "tool description bound",
                    )
                    .map_err(|e| e.in_scope("function.description"))?;
                }
                if let Some(strict) = function.find("strict")? {
                    strict
                        .boolean()
                        .map_err(|e| AdmissionError::from(e).in_scope("function.strict"))?;
                }
                let schema = match function.find("parameters")? {
                    Some(parameters) => parameters.clone(),
                    None => parse_json(
                        br#"{"type":"object","properties":{},"additionalProperties":false}"#,
                    )?,
                };
                let mut nodes = 0;
                schema_admit(&schema, 0, &mut nodes)
                    .map_err(|e| e.in_scope("function.parameters"))?;
                require(
                    schema_type(&schema)? == b"object",
                    "function parameters must be object",
                )
                .map_err(|e| e.in_scope("function.parameters"))?;
                let mut manifest = ToolSpec {
                    name: name.clone(),
                    parameters: Vec::new(),
                };
                let mut required: BTreeSet<Vec<u8>> = BTreeSet::new();
                if let Some(p) = schema.find("required")? {
                    for value in p.array()? {
                        required.insert(value.string()?.to_vec());
                    }
                }
                if let Some(p) = schema.find("properties")? {
                    for (key, value) in p.object()? {
                        manifest.parameters.push(ParameterSpec {
                            name: key.clone(),
                            r#type: parameter_type(schema_type(value)?),
                            required: required.contains(key),
                        });
                    }
                }
                out.manifest.push(manifest);
                out.schemas.push(schema);
                out.names.push(name);
                declarations.push(declaration.clone());
                Ok(())
            })()
            .map_err(|e| e.in_scope(&format!("tools[{tool_idx}]")))?;
        }
    }
    out.tool_choice = b"auto".to_vec();
    if let Some(choice) = request.find("tool_choice")? {
        if choice.kind() == Kind::String {
            out.tool_choice = choice.string()?.to_vec();
            require(
                matches!(out.tool_choice.as_slice(), b"auto" | b"none" | b"required"),
                "unsupported tool_choice",
            )?;
        } else {
            out.named_tool_choice = true;
            keys(choice, &["type", "function"])?;
            require(
                field(choice, "type")?.string()? == b"function",
                "unsupported named tool_choice",
            )?;
            let function = field(choice, "function")?;
            keys(function, &["name"])?;
            out.tool_choice = field(function, "name")?.string()?.to_vec();
            require(
                names.contains(&out.tool_choice),
                "unknown named tool_choice",
            )?;
        }
    }
    let choice = out.tool_choice.clone();
    require(
        choice == b"auto" || choice == b"none" || !declarations.is_empty(),
        "tool choice requires tools",
    )?;
    let messages = field(request, "messages")?;
    out.notes.unlisted_tool_calls = history(
        messages,
        &out.names,
        &out.schemas,
        tool_enums,
        tool_args,
        max_request_bytes,
    )?;
    let mut rendered_messages = messages.array()?.clone();
    if out.named_tool_choice || choice == b"required" {
        let instruction = if !out.named_tool_choice {
            b"For this response, call at least one of the declared tools. Do not answer without a tool call.".to_vec()
        } else {
            let mut text = b"For this response, call only the declared function named ".to_vec();
            text.extend_from_slice(&choice);
            text.extend_from_slice(b". Do not answer without that tool call.");
            text
        };
        rendered_messages.insert(
            0,
            Json::new_object([
                ("role", Json::from("system")),
                ("content", Json::String(instruction)),
            ]),
        );
    }
    let hidden = out.history_properties(declarations.len());
    if !out.named_tool_choice && choice == b"none" {
        declarations.clear();
        out.manifest.clear();
        out.schemas.clear();
        out.names.clear();
    } else if out.named_tool_choice {
        let index = out
            .names
            .iter()
            .position(|name| *name == choice)
            .unwrap_or(out.names.len());
        let (Some(declaration), Some(manifest), Some(schema), Some(name)) = (
            declarations.get(index).cloned(),
            out.manifest.get(index).cloned(),
            out.schemas.get(index).cloned(),
            out.names.get(index).cloned(),
        ) else {
            return Err(AdmissionError::Refused("unknown named tool_choice"));
        };
        declarations = vec![declaration];
        out.manifest = vec![manifest];
        out.schemas = vec![schema];
        out.names = vec![name];
    }
    let mut render = vec![
        (b"messages".to_vec(), Json::Array(rendered_messages)),
        (b"tools".to_vec(), Json::Array(declarations)),
        (b"enable_thinking".to_vec(), Json::Bool(out.thinking)),
    ];
    for name in ["preserve_thinking", "reasoning_effort"] {
        if let Some(p) = options.find(name)? {
            let value = if qwen4 && name == "reasoning_effort" && p.string()? == b"medium" {
                // Qwen4's pinned chat template defines off/low/high/xhigh with 'high' as its
                // default thinking tier; normalise OpenAI's standard 'medium' default to 'high'.
                Json::from("high")
            } else {
                p.clone()
            };
            render.push((name.as_bytes().to_vec(), value));
        }
    }
    if !hidden.is_empty() {
        render.push((b"history_properties".to_vec(), Json::Object(hidden)));
    }
    out.render = Json::Object(render);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lexeme(text: &str) -> Json {
        parse_json(text.as_bytes()).unwrap()
    }

    #[test]
    fn decimal_normalizes_zeros_signs_and_exponents() {
        let d = decimal(&lexeme("-12.3400e2")).unwrap();
        assert_eq!(
            d,
            Decimal {
                negative: true,
                digits: b"1234".to_vec(),
                exponent: 0
            }
        );
        assert_eq!(
            decimal(&lexeme("-0.000")).unwrap(),
            Decimal {
                negative: false,
                digits: b"0".to_vec(),
                exponent: 0
            }
        );
        assert_eq!(
            decimal(&lexeme("1e1000001")),
            Err(AdmissionError::Refused("tool numeric exponent bound"))
        );
    }

    #[test]
    fn compare_orders_by_magnitude_then_digits() {
        let parse = |text: &str| decimal(&lexeme(text)).unwrap();
        assert_eq!(compare(&parse("10"), &parse("9.99")), 1);
        assert_eq!(compare(&parse("-10"), &parse("-9.99")), -1);
        assert_eq!(compare(&parse("1.50"), &parse("15e-1")), 0);
        assert_eq!(compare(&parse("0"), &parse("-0.0")), 0);
        assert_eq!(compare(&parse("-1"), &parse("0")), -1);
    }

    #[test]
    fn opencode_schema_dialect_and_exclusive_bound_are_checked() {
        let schema = lexeme(
            r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"timeout":{"type":"number","exclusiveMinimum":0,"maximum":60}},"required":["timeout"]}"#,
        );
        schema_admit(&schema, 0, &mut 0).unwrap();
        for value in ["0.0001", "1", "60"] {
            let value = lexeme(&format!(r#"{{"timeout":{value}}}"#));
            validate_tool_value(&schema, &value).unwrap();
        }
        for value in ["0", "-0.0", "-1", "60.01"] {
            let value = lexeme(&format!(r#"{{"timeout":{value}}}"#));
            assert!(validate_tool_value(&schema, &value).is_err());
        }
        for text in [
            r#"{"type":"number","exclusiveMinimum":true}"#,
            r#"{"type":"string","exclusiveMinimum":0}"#,
            r#"{"type":"number","exclusiveMinimum":1,"maximum":1}"#,
            r#"{"type":"object","$schema":"https://example.invalid/schema"}"#,
            r#"{"type":"object","$schema":12}"#,
            r#"{"type":"object","$schema":"https://json-schema.org/draft/2020-12/schema","$ref":"remote"}"#,
        ] {
            assert!(schema_admit(&lexeme(text), 0, &mut 0).is_err());
        }
        assert!(schema_admit(&schema, 1, &mut 0).is_err());
    }

    #[test]
    fn array_schema_min_items_and_max_items_are_checked() {
        let schema = lexeme(
            r#"{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3}},"required":["tags"]}"#,
        );
        schema_admit(&schema, 0, &mut 0).unwrap();
        for value in [r#"["a"]"#, r#"["a","b"]"#, r#"["a","b","c"]"#] {
            let value = lexeme(&format!(r#"{{"tags":{value}}}"#));
            validate_tool_value(&schema, &value).unwrap();
        }
        for value in [r#"[]"#, r#"["a","b","c","d"]"#] {
            let value = lexeme(&format!(r#"{{"tags":{value}}}"#));
            assert!(validate_tool_value(&schema, &value).is_err());
        }
        let exact_zero =
            lexeme(r#"{"type":"array","items":{"type":"integer"},"minItems":0,"maxItems":0}"#);
        schema_admit(&exact_zero, 0, &mut 0).unwrap();
        validate_tool_value(&exact_zero, &lexeme("[]")).unwrap();
        assert!(validate_tool_value(&exact_zero, &lexeme("[1]")).is_err());

        // The minimum is bounded by the 4096-item validation cap; the maximum is not, because the cap still holds.
        for text in [
            r#"{"type":"array","items":{"type":"string"},"minItems":4096}"#,
            r#"{"type":"array","items":{"type":"string"},"maxItems":4097}"#,
            r#"{"type":"array","items":{"type":"string"},"minItems":4096,"maxItems":18446744073709551615}"#,
        ] {
            schema_admit(&lexeme(text), 0, &mut 0).unwrap();
        }
        assert_eq!(
            schema_admit(
                &lexeme(r#"{"type":"array","items":{"type":"string"},"minItems":4097}"#),
                0,
                &mut 0
            ),
            Err(AdmissionError::Refused(
                "minItems exceeds the tool array bound"
            ))
        );
        assert_eq!(
            schema_admit(
                &lexeme(
                    r#"{"type":"array","items":{"type":"string"},"minItems":4097,"maxItems":2}"#
                ),
                0,
                &mut 0
            ),
            Err(AdmissionError::Refused(
                "minItems exceeds the tool array bound"
            ))
        );

        for text in [
            r#"{"type":"array","items":{"type":"string"},"minItems":4097}"#,
            r#"{"type":"array","items":{"type":"string"},"minItems":18446744073709551616}"#,
            r#"{"type":"array","items":{"type":"string"},"minItems":-1}"#,
            r#"{"type":"array","items":{"type":"string"},"minItems":1.0}"#,
            r#"{"type":"array","items":{"type":"string"},"maxItems":"2"}"#,
            r#"{"type":"array","items":{"type":"string"},"minItems":3,"maxItems":2}"#,
            r#"{"type":"string","minItems":1}"#,
            r#"{"type":"object","properties":{},"maxItems":2}"#,
            r#"{"anyOf":[{"type":"array","items":{"type":"string"}}],"minItems":1}"#,
        ] {
            assert!(
                schema_admit(&lexeme(text), 0, &mut 0).is_err(),
                "expected refusal for {text}"
            );
        }
    }

    /// The refusal text of admitting one schema, or empty when it is admitted.
    fn admitted(text: &str) -> String {
        match schema_admit(&lexeme(text), 0, &mut 0) {
            Ok(()) => String::new(),
            Err(error) => error.to_string(),
        }
    }

    /// The refusal text of validating one value, or empty when it is valid.
    fn validated(schema: &str, value: &str) -> String {
        match validate_tool_value(&lexeme(schema), &lexeme(value)) {
            Ok(()) => String::new(),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn exclusive_maximum_mirrors_exclusive_minimum() {
        let schema = r#"{"type":"number","minimum":0,"exclusiveMaximum":1}"#;
        assert_eq!(admitted(schema), "");
        for value in ["0", "-0.0", "0.5", "9.9e-1", "0.99999999999999999999"] {
            assert_eq!(validated(schema, value), "", "{value}");
        }
        for value in ["1", "1.0", "1e0", "1.00000000000000000001", "2"] {
            assert_eq!(
                validated(schema, value),
                "tool value at or above exclusive maximum",
                "{value}"
            );
        }
        assert_eq!(validated(schema, "-0.1"), "tool value below minimum");
        let open = r#"{"type":"integer","exclusiveMinimum":1,"exclusiveMaximum":4}"#;
        assert_eq!(admitted(open), "");
        assert_eq!(validated(open, "2"), "");
        assert_eq!(validated(open, "3"), "");
        assert_eq!(
            validated(open, "1"),
            "tool value at or below exclusive minimum"
        );
        assert_eq!(
            validated(open, "4"),
            "tool value at or above exclusive maximum"
        );

        // An excluded upper bound leaves nothing when a lower bound reaches it, inclusive or not.
        for (text, reason) in [
            (
                r#"{"type":"number","minimum":1,"exclusiveMaximum":1}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"number","minimum":2,"exclusiveMaximum":1}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":1}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"number","exclusiveMinimum":2,"exclusiveMaximum":1}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"number","exclusiveMaximum":true}"#,
                "expected JSON number",
            ),
            (
                r#"{"type":"number","exclusiveMaximum":1e301}"#,
                "API number outside supported range",
            ),
            (
                r#"{"type":"string","exclusiveMaximum":0}"#,
                "numeric bound on other schema type",
            ),
            (
                r#"{"anyOf":[{"type":"number"}],"exclusiveMaximum":1}"#,
                "unsupported API/schema field",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
        // These bounds are one step apart in the nineteenth decimal place: the same double, ordered as decimals.
        for text in [
            r#"{"type":"number","minimum":1,"exclusiveMaximum":1.0000000000000000001}"#,
            r#"{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":1.0000000000000000001}"#,
            r#"{"type":"number","maximum":5,"exclusiveMaximum":5}"#,
        ] {
            assert_eq!(admitted(text), "", "{text}");
        }
    }

    #[test]
    fn string_length_is_counted_in_code_points() {
        let schema = r#"{"type":"string","minLength":2,"maxLength":3}"#;
        assert_eq!(admitted(schema), "");
        // Two and three code points, whether each takes one, two, three or four bytes, and however it is escaped. A letter with a combining accent is two.
        for value in [
            r#""ab""#,
            r#""abc""#,
            r#""éé""#,
            r#""日本語""#,
            r#""😀😀""#,
            r#""😀😀😀""#,
            r#""ab""#,
            r#""é""#,
        ] {
            assert_eq!(validated(schema, value), "", "{value}");
        }
        // One code point each, although the last two are four bytes and two UTF-16 units.
        for value in [r#""""#, r#""a""#, r#""é""#, r#""😀""#, r#""😀""#] {
            assert_eq!(
                validated(schema, value),
                "tool string below minLength",
                "{value}"
            );
        }
        for value in [r#""abcd""#, r#""日本語x""#, r#""😀😀😀😀""#] {
            assert_eq!(
                validated(schema, value),
                "tool string above maxLength",
                "{value}"
            );
        }
        assert_eq!(validated(schema, "5"), "tool value is not string");
        let empty = r#"{"type":"string","minLength":0,"maxLength":0}"#;
        assert_eq!(admitted(empty), "");
        assert_eq!(validated(empty, r#""""#), "");
        assert_eq!(validated(empty, r#""a""#), "tool string above maxLength");
        // A value built in memory can hold bytes that are not UTF-8. Its length cannot be counted, so it is refused as the JSON codec refuses it.
        assert_eq!(
            validate_tool_value(&lexeme(schema), &Json::String(vec![b'a', 0xff]))
                .unwrap_err()
                .to_string(),
            "invalid UTF-8 input"
        );

        // The minimum is bounded by the 64 KiB a generated call can hold; the maximum is not, because it only fails to constrain.
        for text in [
            r#"{"type":"string","minLength":65536}"#,
            r#"{"type":"string","maxLength":65537}"#,
            r#"{"type":"string","minLength":65536,"maxLength":18446744073709551615}"#,
            r#"{"type":"string","enum":["abc"],"minLength":3}"#,
        ] {
            assert_eq!(admitted(text), "", "{text}");
        }
        for (text, reason) in [
            (
                r#"{"type":"string","minLength":65537}"#,
                "minLength exceeds the tool call byte limit",
            ),
            (
                r#"{"type":"string","minLength":65537,"maxLength":2}"#,
                "minLength exceeds the tool call byte limit",
            ),
            (
                r#"{"type":"string","minLength":3,"maxLength":2}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"string","minLength":-1}"#,
                "JSON unsigned integer out of range or nonintegral",
            ),
            (
                r#"{"type":"string","minLength":1.0}"#,
                "JSON unsigned integer out of range or nonintegral",
            ),
            (
                r#"{"type":"string","minLength":18446744073709551616}"#,
                "JSON unsigned integer out of range or nonintegral",
            ),
            (
                r#"{"type":"string","maxLength":"2"}"#,
                "expected JSON unsigned integer",
            ),
            (
                r#"{"type":"integer","minLength":1}"#,
                "string schema keyword on other type",
            ),
            (
                r#"{"type":"array","items":{"type":"string"},"maxLength":2}"#,
                "string schema keyword on other type",
            ),
            (
                r#"{"anyOf":[{"type":"string"}],"minLength":1}"#,
                "unsupported API/schema field",
            ),
            (
                r#"{"type":"string","enum":["ab"],"minLength":3}"#,
                "tool string below minLength",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
    }

    #[test]
    fn unique_items_compare_as_json_schema_equality() {
        let key = |text: &str| {
            let mut out = Vec::new();
            canonical(&lexeme(text), &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        assert_eq!(key("1.50"), "15e-1");
        assert_eq!(key("-1.5e3"), "-15e2");
        assert_eq!(key("-0.0"), "0e0");
        assert_eq!(
            key(r#"{"b":[1.0,"1"],"a":null}"#),
            r#"{"a":null,"b":[1e0,"1",],}"#
        );
        assert_eq!(
            key(r#"{"b":[1.0,"1"],"a":null}"#),
            key(r#"{"a":null,"b":[1,"1"]}"#)
        );
        // A number never shares a form with a string, a literal or an array that spells it.
        for (left, right) in [
            ("1", r#""1e0""#),
            ("0", "false"),
            ("[1,2]", "[2,1]"),
            ("[[1],2]", "[[1,2]]"),
            (r#"["a,b"]"#, r#"["a","b"]"#),
            (r#"{"a":{"b":1}}"#, r#"{"a":{},"b":1}"#),
        ] {
            assert_ne!(key(left), key(right), "{left} {right}");
        }

        let numbers = r#"{"type":"array","items":{"type":"number"},"uniqueItems":true}"#;
        assert_eq!(admitted(numbers), "");
        for value in ["[]", "[1]", "[1,2,3]", "[1,1.00000000000000000001]"] {
            assert_eq!(validated(numbers, value), "", "{value}");
        }
        for value in [
            "[1,1]",
            "[1,2,1]",
            "[1,1.0]",
            "[10,1e1]",
            "[0,-0.0]",
            "[1.5,15e-1]",
        ] {
            assert_eq!(
                validated(numbers, value),
                "tool array repeats an item",
                "{value}"
            );
        }
        // Items are validated first, so a wrong item is reported before a repeat.
        assert_eq!(validated(numbers, r#"[1,1,"x"]"#), "expected JSON number");
        let objects = r#"{"type":"array","items":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"string"}}},"uniqueItems":true}"#;
        assert_eq!(
            validated(objects, r#"[{"a":1,"b":"x"},{"a":1,"b":"y"}]"#),
            ""
        );
        assert_eq!(
            validated(objects, r#"[{"a":1,"b":"x"},{"b":"x","a":1.0}]"#),
            "tool array repeats an item"
        );
        let repeats = r#"{"type":"array","items":{"type":"number"},"uniqueItems":false}"#;
        assert_eq!(admitted(repeats), "");
        assert_eq!(validated(repeats, "[1,1]"), "");
        // The largest array validation accepts stays unique item by item.
        let many = format!(
            "[{}]",
            (0..4096)
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        assert_eq!(validated(numbers, &many), "");
        assert_eq!(
            validated(numbers, &many.replacen("[0,", "[4095.0,", 1)),
            "tool array repeats an item"
        );

        for (text, reason) in [
            (
                r#"{"type":"array","items":{"type":"string"},"uniqueItems":1}"#,
                "expected JSON boolean",
            ),
            (
                r#"{"type":"array","items":{"type":"string"},"uniqueItems":"true"}"#,
                "expected JSON boolean",
            ),
            (
                r#"{"type":"array","items":{"type":"string"},"minItems":3,"maxItems":2,"uniqueItems":1}"#,
                "inverted schema bounds",
            ),
            (
                r#"{"type":"string","uniqueItems":true}"#,
                "array schema keyword on other type",
            ),
            (
                r#"{"type":"object","properties":{},"uniqueItems":false}"#,
                "array schema keyword on other type",
            ),
            (
                r#"{"anyOf":[{"type":"array","items":{"type":"string"}}],"uniqueItems":true}"#,
                "unsupported API/schema field",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
    }

    #[test]
    fn constant_is_an_enum_of_one_value() {
        let text = r#"{"type":"string","const":"a"}"#;
        assert_eq!(admitted(text), "");
        assert_eq!(validated(text, r#""a""#), "");
        assert_eq!(validated(text, r#""a""#), "");
        assert_eq!(validated(text, r#""b""#), "tool value differs from const");
        assert_eq!(validated(text, "1"), "tool value is not string");
        let number = r#"{"type":"number","const":1.50}"#;
        assert_eq!(admitted(number), "");
        assert_eq!(validated(number, "1.5"), "");
        assert_eq!(validated(number, "15e-1"), "");
        assert_eq!(
            validated(number, "1.50000000000000000001"),
            "tool value differs from const"
        );
        for (schema, value) in [
            (r#"{"type":"integer","const":0}"#, "-0"),
            (r#"{"type":"boolean","const":true}"#, "true"),
            (r#"{"type":"null","const":null}"#, "null"),
            (r#"{"type":"string","enum":["a"],"const":"a"}"#, r#""a""#),
        ] {
            assert_eq!(admitted(schema), "", "{schema}");
            assert_eq!(validated(schema, value), "", "{schema}");
        }
        // The enum policy defers the constant with the enum; the type is still checked.
        let schema = lexeme(text);
        let deferred = ToolEnumValidation::Executor;
        assert_eq!(
            validate_tool_value_with_policy(&schema, &lexeme(r#""b""#), deferred),
            Ok(())
        );
        assert_eq!(
            validate_tool_value_with_policy(&schema, &lexeme("1"), deferred),
            Err(AdmissionError::Refused("tool value is not string"))
        );

        // The constant must itself satisfy the rest of the schema, as each enum member must.
        for (text, reason) in [
            (r#"{"type":"string","const":1}"#, "tool value is not string"),
            (
                r#"{"type":"integer","const":1.0}"#,
                "tool integer must use exact safe-integer syntax",
            ),
            (
                r#"{"type":"integer","const":5,"maximum":3}"#,
                "tool value above maximum",
            ),
            (
                r#"{"type":"string","const":"abc","maxLength":2}"#,
                "tool string above maxLength",
            ),
            (
                r#"{"type":"string","enum":["a","b"],"const":"a"}"#,
                "tool value differs from const",
            ),
            (
                r#"{"type":"object","properties":{},"const":{}}"#,
                "unsupported const",
            ),
            (
                r#"{"type":"array","items":{"type":"string"},"const":[]}"#,
                "unsupported const",
            ),
            (
                r#"{"anyOf":[{"type":"string"}],"const":"a"}"#,
                "unsupported API/schema field",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
    }

    #[test]
    fn multiple_of_is_exact_decimal_division() {
        let is = |value: &str, step: &str| {
            multiple(
                &decimal(&lexeme(value)).unwrap(),
                divisor(&lexeme(step)).unwrap(),
            )
        };
        for (value, step) in [
            ("0", "7"),
            ("-10", "5"),
            ("1.23", "0.01"),
            // 0.3 / 0.1 is not an integer in binary floating point.
            ("0.3", "0.1"),
            ("3", "1.5"),
            ("3e1", "1.5"),
            ("1e1", "2.5"),
            ("1e3", "8"),
            ("1e300", "8"),
            ("3e299", "3"),
            // 2^53 + 1 does not survive a double.
            ("9007199254740993", "3"),
            // The largest powers of two and five a divisor can hold.
            ("1e59", "576460752303423488"),
            ("1e25", "298023223876953125"),
            // The largest divisor: every remainder step stays inside u64.
            ("122999999999999999877", "999999999999999999"),
            ("999999999999999999e40", "999999999999999999"),
        ] {
            assert!(is(value, step), "{value} {step}");
        }
        for (value, step) in [
            ("7", "5"),
            ("1.234", "0.01"),
            ("1e-3", "0.01"),
            ("0.30000000000000004", "0.1"),
            ("1", "1.5"),
            ("1e1", "1.5"),
            ("1e2", "8"),
            ("1e300", "3"),
            ("9007199254740992", "3"),
            ("1e58", "576460752303423488"),
            ("1e24", "298023223876953125"),
            ("999999999999999998999999999999999998", "999999999999999999"),
        ] {
            assert!(!is(value, step), "{value} {step}");
        }
        assert_eq!(
            divisor(&lexeme("1.50")),
            Ok((15, -1)),
            "trailing zeros are not significant"
        );
        assert_eq!(divisor(&lexeme("1234567890123456780e3")).unwrap().1, 4);

        let schema = r#"{"type":"integer","minimum":0,"exclusiveMaximum":100,"multipleOf":25}"#;
        assert_eq!(admitted(schema), "");
        assert_eq!(validated(schema, "75"), "");
        assert_eq!(
            validated(schema, "30"),
            "tool value is not a multiple of multipleOf"
        );
        assert_eq!(
            validated(schema, "100"),
            "tool value at or above exclusive maximum"
        );
        for (text, reason) in [
            (
                r#"{"type":"number","multipleOf":0}"#,
                "multipleOf must be positive",
            ),
            (
                r#"{"type":"number","multipleOf":-2}"#,
                "multipleOf must be positive",
            ),
            (
                r#"{"type":"number","multipleOf":1234567890123456789}"#,
                "multipleOf digit bound",
            ),
            (
                r#"{"type":"number","multipleOf":"2"}"#,
                "expected JSON number",
            ),
            (
                r#"{"type":"number","multipleOf":1e301}"#,
                "API number outside supported range",
            ),
            (
                r#"{"type":"string","multipleOf":2}"#,
                "numeric bound on other schema type",
            ),
            (
                r#"{"anyOf":[{"type":"integer"}],"multipleOf":2}"#,
                "unsupported API/schema field",
            ),
            (
                r#"{"type":"integer","enum":[4,5],"multipleOf":2}"#,
                "tool value is not a multiple of multipleOf",
            ),
            // The enum members are validated before the divisor is admitted, so validation refuses a zero divisor itself and never divides by it.
            (
                r#"{"type":"integer","enum":[4],"multipleOf":0}"#,
                "multipleOf must be positive",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
    }

    #[test]
    fn pattern_is_enforced_on_strings() {
        let schema = r#"{"type":"string","pattern":"^[a-z]+(?:-[a-z]+)*$","maxLength":8}"#;
        assert_eq!(admitted(schema), "");
        for value in [r#""a""#, r#""ab-cd""#] {
            assert_eq!(validated(schema, value), "", "{value}");
        }
        for value in [r#""""#, r#""a-""#, r#""A""#, r#""a b""#, r#""a\nb""#] {
            assert_eq!(
                validated(schema, value),
                "tool string does not match pattern",
                "{value}"
            );
        }
        // The length bounds are checked first.
        assert_eq!(
            validated(schema, r#""abcdefghi""#),
            "tool string above maxLength"
        );
        assert_eq!(validated(schema, "1"), "tool value is not string");
        // A pattern is not anchored unless it says so.
        let anywhere = r#"{"type":"string","pattern":"b"}"#;
        assert_eq!(validated(anywhere, r#""abc""#), "");
        assert_eq!(
            validated(anywhere, r#""ac""#),
            "tool string does not match pattern"
        );
        // A character is one code point, as it is for the length keywords.
        let single = r#"{"type":"string","pattern":"^.$"}"#;
        assert_eq!(validated(single, r#""\ud83d\ude00""#), "");
        assert_eq!(
            validated(single, r#""e\u0301""#),
            "tool string does not match pattern"
        );
    }

    #[test]
    fn pattern_is_admitted_only_inside_the_supported_grammar() {
        for text in [
            r#"{"type":"string","pattern":""}"#,
            r#"{"type":"string","pattern":"^(?!\\.)(?!.*\\.\\.)([A-Za-z0-9_'+\\-\\.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$"}"#,
            r#"{"type":"string","pattern":"^https\\:\\/\\/"}"#,
            r#"{"type":"string","enum":["ab","ac"],"pattern":"^a"}"#,
            r#"{"type":"string","const":"ab","pattern":"^a"}"#,
            r#"{"type":"array","items":{"type":"string","pattern":"^a"}}"#,
            r#"{"anyOf":[{"type":"number"},{"type":"string","pattern":"^\\d+$"}]}"#,
            r#"{"type":"string","pattern":"a{4095}"}"#,
        ] {
            assert_eq!(admitted(text), "", "{text}");
        }
        for (text, reason) in [
            (
                r#"{"type":"string","pattern":"(a)\\1"}"#,
                "unsupported pattern",
            ),
            (
                r#"{"type":"string","pattern":"(?<n>a)"}"#,
                "unsupported pattern",
            ),
            (
                r#"{"type":"string","pattern":"\\p{L}"}"#,
                "unsupported pattern",
            ),
            (r#"{"type":"string","pattern":"a{"}"#, "unsupported pattern"),
            (
                r#"{"type":"string","pattern":"a{4096}"}"#,
                "pattern exceeds the tool pattern bound",
            ),
            (r#"{"type":"string","pattern":7}"#, "expected JSON string"),
            (
                r#"{"type":"integer","pattern":"^1"}"#,
                "string schema keyword on other type",
            ),
            (
                r#"{"anyOf":[{"type":"string"}],"pattern":"a"}"#,
                "unsupported API/schema field",
            ),
            // Enum members and a constant are checked against the pattern, and the pattern is read before them.
            (
                r#"{"type":"string","enum":["ab","b"],"pattern":"^a"}"#,
                "tool string does not match pattern",
            ),
            (
                r#"{"type":"string","const":"b","pattern":"^a"}"#,
                "tool string does not match pattern",
            ),
            (
                r#"{"type":"string","enum":[1],"pattern":"("}"#,
                "unsupported pattern",
            ),
            (
                r#"{"type":"string","minLength":3,"maxLength":2,"pattern":"("}"#,
                "inverted schema bounds",
            ),
        ] {
            assert_eq!(admitted(text), reason, "{text}");
        }
    }

    #[test]
    fn sampling_values_keep_the_cpp_to_chars_lexemes() {
        let admitted = admit_chat(
            &lexeme(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"temperature":0.00001,"top_p":0.7}"#),
            b"m",
        )
        .unwrap();
        assert_eq!(
            admitted.sampling.dump().unwrap(),
            br#"{"temperature":1e-05,"top_k":0,"top_p":0.7,"min_p":0}"#
        );
    }

    #[test]
    fn admitted_chat_debug_counts_tools_without_messages_or_names() {
        // Arrange
        let request = lexeme(
            r#"{"model":"m","messages":[{"role":"user","content":"private prompt"}],"tools":[{"type":"function","function":{"name":"private_tool","parameters":{"type":"object","properties":{}}}}],"max_tokens":7}"#,
        );

        // Act
        let rendered = format!("{:?}", admit_chat(&request, b"m").unwrap());

        // Assert
        assert_eq!(
            rendered,
            "AdmittedChat { tools: 1, stream: false, thinking: true, maximum_tokens: 7, .. }"
        );
        assert!(!rendered.contains("private"));
    }

    /// A chat request whose one message is `escapes` two-byte JSON escapes of `control`, as a client would send it.
    fn escaped_body(control: &[u8; 2], escapes: usize) -> Vec<u8> {
        let mut body = br#"{"model":"m","messages":[{"role":"user","content":""#.to_vec();
        for _ in 0..escapes {
            body.extend_from_slice(control);
        }
        body.extend_from_slice(br#""}]}"#);
        body
    }

    #[test]
    fn a_body_within_the_request_limit_is_admitted_whatever_its_escapes_dump_to() {
        for (context_length, limit, values) in [
            (8_192, 256 * 1024, 37_500),
            (32_768, 512 * 1024, 75_000),
            (65_536, 1024 * 1024, 150_000),
            (131_072, 4 * 1024 * 1024, 300_000),
            (1_048_576, 8 * 1024 * 1024, 300_000),
        ] {
            assert_eq!(
                context_request_limits(context_length),
                Some((limit, values))
            );
            for control in [br"\n", br"\t"] {
                // Arrange: as long as the received-body limit allows, nearly all of it escaped control characters.
                let frame = escaped_body(control, 0).len();
                let body = escaped_body(control, (limit - frame) / 2);
                assert!(limit - body.len() < 2);
                let request =
                    parse_json_limited(&body, JsonLimits::new(limit, values, 32)).unwrap();
                // The canonical dump is almost three times the body, far past the limit.
                assert!(request.dump().unwrap().len() > 2 * limit);

                // Act
                let admitted = admit_chat_with_context(
                    &request,
                    b"m",
                    ToolEnumValidation::Strict,
                    ToolArgValidation::Strict,
                    context_length,
                );

                // Assert
                assert!(admitted.is_ok(), "{:?}", admitted.err());
            }

            // Paired exact byte-limit and JSON-value boundary checks across 8K, 32K, 64K, and 128K.
            let prefix = br#"{"model":"m","messages":[{"role":"user","content":""#;
            let suffix = br#""}]}"#;
            let wire_frame = prefix.len() + suffix.len();
            let mut exact_wire = Vec::with_capacity(limit);
            exact_wire.extend_from_slice(prefix);
            exact_wire.resize(limit - suffix.len(), b'a');
            exact_wire.extend_from_slice(suffix);

            let mut over_wire = Vec::with_capacity(limit + 1);
            over_wire.extend_from_slice(prefix);
            over_wire.resize(limit + 1 - suffix.len(), b'a');
            over_wire.extend_from_slice(suffix);
            assert_eq!(exact_wire.len(), limit);
            assert_eq!(over_wire.len(), limit + 1);
            assert_eq!(exact_wire.len() - wire_frame + wire_frame, limit);

            let parsed_exact =
                parse_json_limited(&exact_wire, JsonLimits::new(limit, values, 32)).unwrap();
            assert!(
                admit_chat_with_context(
                    &parsed_exact,
                    b"m",
                    ToolEnumValidation::Strict,
                    ToolArgValidation::Strict,
                    context_length,
                )
                .is_ok()
            );
            assert!(parse_json_limited(&over_wire, JsonLimits::new(limit, values, 32)).is_err());
            let parsed_over_unbounded =
                parse_json_limited(&over_wire, JsonLimits::new(limit + 16, values, 32)).unwrap();
            assert_eq!(
                admit_chat_with_context(
                    &parsed_over_unbounded,
                    b"m",
                    ToolEnumValidation::Strict,
                    ToolArgValidation::Strict,
                    context_length,
                )
                .unwrap_err()
                .to_string(),
                "chat request exceeds byte limit"
            );

            let build_array_json = |elements: usize| -> Vec<u8> {
                let mut out = Vec::with_capacity(2 * elements + 1);
                out.push(b'[');
                for idx in 0..elements {
                    if idx > 0 {
                        out.push(b',');
                    }
                    out.push(b'0');
                }
                out.push(b']');
                out
            };
            let exact_nodes = build_array_json(values - 1);
            let over_nodes = build_array_json(values);
            assert!(exact_nodes.len() <= limit && over_nodes.len() <= limit);
            assert!(parse_json_limited(&exact_nodes, JsonLimits::new(limit, values, 32)).is_ok());
            assert!(parse_json_limited(&over_nodes, JsonLimits::new(limit, values, 32)).is_err());
        }

        assert_eq!(context_request_limits(0), None);
        assert_eq!(context_request_limits(16_384), None);
        assert_eq!(context_request_limits(100_000), None);

        // Cross-tier checks matching C++: 300 KiB rejected at 8K (admitted >=32K), 600 KiB rejected at 8K/32K (admitted >=64K).
        let prefix = br#"{"model":"m","messages":[{"role":"user","content":""#;
        let suffix = br#""}]}"#;
        let wire_frame = prefix.len() + suffix.len();
        let make_wire = |total_bytes: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(total_bytes);
            out.extend_from_slice(prefix);
            out.resize(total_bytes - suffix.len(), b'a');
            out.extend_from_slice(suffix);
            debug_assert_eq!(out.len(), total_bytes);
            debug_assert!(total_bytes > wire_frame);
            out
        };
        let body_300k = make_wire(300 * 1024);
        let body_600k = make_wire(600 * 1024);
        let json_300k =
            parse_json_limited(&body_300k, JsonLimits::new(1024 * 1024, 150_000, 32)).unwrap();
        let json_600k =
            parse_json_limited(&body_600k, JsonLimits::new(1024 * 1024, 150_000, 32)).unwrap();

        assert!(parse_json_limited(&body_300k, JsonLimits::new(256 * 1024, 37_500, 32)).is_err());
        assert!(
            admit_chat_with_context(
                &json_300k,
                b"m",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                8_192,
            )
            .is_err()
        );
        assert!(
            admit_chat_with_context(
                &json_300k,
                b"m",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                32_768,
            )
            .is_ok()
        );

        assert!(parse_json_limited(&body_600k, JsonLimits::new(512 * 1024, 75_000, 32)).is_err());
        assert!(
            admit_chat_with_context(
                &json_600k,
                b"m",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                8_192,
            )
            .is_err()
        );
        assert!(
            admit_chat_with_context(
                &json_600k,
                b"m",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                32_768,
            )
            .is_err()
        );
        assert!(
            admit_chat_with_context(
                &json_600k,
                b"m",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                65_536,
            )
            .is_ok()
        );
    }

    /// A chat request built in code, with `content` as its one message.
    fn built(content: Vec<u8>) -> Json {
        Json::new_object([
            ("model", Json::from("m")),
            (
                "messages",
                Json::Array(vec![Json::new_object([
                    ("role", Json::from("user")),
                    ("content", Json::String(content)),
                ])]),
            ),
        ])
    }

    #[test]
    fn a_request_no_body_within_the_limit_could_carry_is_still_refused() {
        // Arrange: built in code, so nothing bounded these as received.
        let limit = 1024 * 1024;
        let fits_as_sent = built(vec![b'\n'; limit / 2 - 64]);
        let too_long = built(vec![b'a'; limit]);
        // \u0001 has no short escape: a client needs all six bytes.
        let long_escapes = built(vec![0x01; limit / 6]);
        let beyond_any_dump = built(vec![b'a'; 3 * limit]);
        let invalid = built(vec![0xc0, 0x80]);

        // Act and assert
        assert!(fits_as_sent.dump().unwrap().len() > 2 * limit);
        assert!(admit_chat(&fits_as_sent, b"m").is_ok());
        assert_eq!(
            admit_chat(&too_long, b"m").unwrap_err().to_string(),
            "chat request exceeds byte limit"
        );
        assert_eq!(
            admit_chat(&long_escapes, b"m").unwrap_err().to_string(),
            "chat request exceeds byte limit"
        );
        assert_eq!(
            admit_chat(&beyond_any_dump, b"m").unwrap_err().to_string(),
            "JSON output byte limit exceeded"
        );
        assert_eq!(
            admit_chat(&invalid, b"m").unwrap_err().to_string(),
            "invalid UTF-8 input"
        );
        assert_eq!(
            short_escape_savings(&built(b"\x08\t\n\x0b\x0c\r\x1f a".to_vec())),
            20
        );
    }

    #[test]
    fn executor_enum_policy_defers_membership_and_accepts_literal_markers() {
        assert_eq!(
            parse_tool_enum_validation("strict"),
            Ok(ToolEnumValidation::Strict)
        );
        assert_eq!(
            parse_tool_enum_validation("executor"),
            Ok(ToolEnumValidation::Executor)
        );
        assert_eq!(
            parse_tool_enum_validation("permissive"),
            Err(AdmissionError::Refused(
                "tool-enum-validation must be strict or executor"
            ))
        );
        assert_eq!(
            tool_enum_validation_policy(ToolEnumValidation::Strict),
            "strict-server-enums-v1"
        );
        assert_eq!(
            tool_enum_validation_policy(ToolEnumValidation::Executor),
            "original-agent-executor-enums-v1"
        );

        let schema = lexeme(
            r#"{"type":"object","properties":{"cmd":{"type":"string","enum":["cargo test"]}},"required":["cmd"],"additionalProperties":false}"#,
        );
        let outside = lexeme(r#"{"cmd":"cargo test --frozen"}"#);
        assert_eq!(
            validate_tool_value(&schema, &outside),
            Err(AdmissionError::Refused("tool value outside enum"))
        );
        assert_eq!(
            validate_tool_value_with_policy(&schema, &outside, ToolEnumValidation::Executor),
            Ok(())
        );

        for value in [
            r#"{"cmd":"echo <|im_start|>"}"#,
            r#"{"cmd":"echo <|endoftext|>"}"#,
        ] {
            assert_eq!(
                validate_tool_value_with_policy(
                    &schema,
                    &lexeme(value),
                    ToolEnumValidation::Executor
                ),
                Ok(())
            );
        }
        assert!(
            validate_tool_value_with_policy(
                &schema,
                &lexeme(r#"{"cmd":"\u0000"}"#),
                ToolEnumValidation::Executor
            )
            .is_err()
        );
    }

    #[test]
    fn qwen4_admission_normalises_openai_medium_reasoning_effort_and_guards_conflicts() {
        let admit_qwen4 = |body: &str| {
            admit_chat_for_model(
                &lexeme(body),
                b"tokspur",
                ToolEnumValidation::Strict,
                ToolArgValidation::Strict,
                65_536,
                true,
            )
        };

        // Issue #14 / OpenAI standard payload: reasoning_effort="medium" + thinking_budget=2048.
        let med = admit_qwen4(
            r#"{"model":"tokspur","messages":[{"role":"user","content":"契約書をレビューしてください"}],"reasoning_effort":"medium","thinking_budget":2048}"#,
        )
        .unwrap();
        assert!(med.thinking);
        assert_eq!(med.thinking_budget, Some(2048));
        assert_eq!(
            med.render
                .find("reasoning_effort")
                .unwrap()
                .unwrap()
                .string()
                .unwrap(),
            b"high"
        );
        let rendered = tokspur_text::chat::qwen4::render(&med.render).unwrap();
        assert!(
            rendered
                .prompt
                .starts_with(b"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        );

        // chat_template_kwargs-only form and matching top-level + kwargs form.
        let med_kw_only = admit_qwen4(
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"chat_template_kwargs":{"reasoning_effort":"medium","thinking_budget":512}}"#,
        )
        .unwrap();
        assert!(med_kw_only.thinking);
        assert_eq!(med_kw_only.thinking_budget, Some(512));
        assert_eq!(
            med_kw_only
                .render
                .find("reasoning_effort")
                .unwrap()
                .unwrap()
                .string()
                .unwrap(),
            b"high"
        );
        let med_kw = admit_qwen4(
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium","chat_template_kwargs":{"reasoning_effort":"medium","thinking_budget":512}}"#,
        )
        .unwrap();
        assert!(med_kw.thinking);
        assert_eq!(med_kw.thinking_budget, Some(512));
        assert_eq!(
            med_kw
                .render
                .find("reasoning_effort")
                .unwrap()
                .unwrap()
                .string()
                .unwrap(),
            b"high"
        );

        // Other Qwen4 tiers remain preserved verbatim.
        for (input, expected_thinking, expected_render) in [
            ("low", true, b"low".as_slice()),
            ("high", true, b"high".as_slice()),
            ("xhigh", true, b"xhigh".as_slice()),
            ("off", false, b"off".as_slice()),
            ("none", false, b"none".as_slice()),
        ] {
            let body = format!(
                r#"{{"model":"tokspur","messages":[{{"role":"user","content":"x"}}],"reasoning_effort":"{input}"}}"#
            );
            let out = admit_qwen4(&body).unwrap();
            assert_eq!(out.thinking, expected_thinking);
            assert_eq!(
                out.render
                    .find("reasoning_effort")
                    .unwrap()
                    .unwrap()
                    .string()
                    .unwrap(),
                expected_render
            );
            assert!(tokspur_text::chat::qwen4::render(&out.render).is_ok());
        }

        // Conflicts with disabled thinking, mismatched kwargs or unknown effort strings are refused.
        for bad in [
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"enable_thinking":false,"reasoning_effort":"medium"}"#,
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"thinking_budget":0,"reasoning_effort":"medium"}"#,
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium","chat_template_kwargs":{"reasoning_effort":"high"}}"#,
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"enable_thinking":true,"reasoning_effort":"off"}"#,
            r#"{"model":"tokspur","messages":[{"role":"user","content":"x"}],"reasoning_effort":"minimal"}"#,
        ] {
            assert!(admit_qwen4(bad).is_err(), "expected refusal for {bad}");
        }
    }
}

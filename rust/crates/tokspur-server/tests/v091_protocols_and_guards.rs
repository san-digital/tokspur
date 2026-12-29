//! End-to-end integration tests for v0.9.1 server protocols, response framing resilience,
//! reasoning token accounting, repetition circuit-breaker, bounded stop sequences, and
//! field-level diagnostic errors.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

use tokspur_json::{Json, parse_json};
use tokspur_server::admission::{AdmittedChat, ToolArgValidation, ToolEnumValidation, admit_chat};
use tokspur_server::http::{Connection, Limits};
use tokspur_server::protocols::{ApiProtocol, admit_messages_for_model, admit_responses_for_model};
use tokspur_server::request_timing::{Outcome, PhaseStamps, RequestTiming, delta_kinds};
use tokspur_server::session::{
    EventChunkSink, ServeCodec, ServeError, ServeSession, ServeSink, SessionOptions, TokenCallback,
};
use tokspur_text::chat::RenderedChat;
use tokspur_text::response_protocol::ResponseAdmission;

const ID_IM_END: u32 = 1000;
const ID_ENDOFTEXT: u32 = 1001;
const ID_IM_START: u32 = 1002;
const ID_THINK_OPEN: u32 = 1010;
const ID_THINK_CLOSE: u32 = 1011;
const ID_TOOL_OPEN: u32 = 1012;
const ID_TOOL_CLOSE: u32 = 1013;
const VOCAB_SIZE: u32 = 2048;

fn json(text: &str) -> Json {
    parse_json(text.as_bytes()).unwrap()
}

fn get<'a>(value: &'a Json, name: &str) -> &'a Json {
    value
        .find(name)
        .unwrap()
        .unwrap_or_else(|| panic!("missing key {name}"))
}

fn put(value: &mut Json, name: &str, replacement: Json) {
    let mut fields = value.object().unwrap().clone();
    fields.retain(|(key, _)| key != name.as_bytes());
    fields.push((name.as_bytes().to_vec(), replacement));
    *value = Json::Object(fields);
}

/// Deterministic test codec where IDs `1..=256` map to single bytes `0x00..=0xFF`,
/// `1010..=1013` map to the 4 added control tokens, `1000..=1002` map to terminal/role markers,
/// and `1100..=1199` map to custom multi-byte BPE chunks supplied by the caller.
fn make_test_codec(with_controls: bool, custom_chunks: Vec<(u32, Vec<u8>)>) -> ServeCodec {
    let render_chunks = custom_chunks.clone();
    let encode = move |rendered: &RenderedChat| -> Result<Vec<u32>, ServeError> {
        let text = &rendered.prompt;
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            if rest.starts_with(b"<|im_end|>") {
                out.push(ID_IM_END);
                i += 10;
            } else if rest.starts_with(b"<|endoftext|>") {
                out.push(ID_ENDOFTEXT);
                i += 13;
            } else if rest.starts_with(b"<|im_start|>") {
                out.push(ID_IM_START);
                i += 12;
            } else if with_controls && rest.starts_with(b"<think>") {
                out.push(ID_THINK_OPEN);
                i += 7;
            } else if with_controls && rest.starts_with(b"</think>") {
                out.push(ID_THINK_CLOSE);
                i += 8;
            } else if with_controls && rest.starts_with(b"<tool_call>") {
                out.push(ID_TOOL_OPEN);
                i += 11;
            } else if with_controls && rest.starts_with(b"</tool_call>") {
                out.push(ID_TOOL_CLOSE);
                i += 12;
            } else {
                out.push(u32::from(text[i]) + 1);
                i += 1;
            }
        }
        Ok(out)
    };
    let decode = move |ids: &[u32]| -> Result<Vec<u8>, ServeError> {
        let mut out = Vec::new();
        for &id in ids {
            match id {
                ID_IM_END => out.extend_from_slice(b"<|im_end|>"),
                ID_ENDOFTEXT => out.extend_from_slice(b"<|endoftext|>"),
                ID_IM_START => out.extend_from_slice(b"<|im_start|>"),
                ID_THINK_OPEN => out.extend_from_slice(b"<think>"),
                ID_THINK_CLOSE => out.extend_from_slice(b"</think>"),
                ID_TOOL_OPEN => out.extend_from_slice(b"<tool_call>"),
                ID_TOOL_CLOSE => out.extend_from_slice(b"</tool_call>"),
                1..=256 => out.push((id - 1) as u8),
                other => {
                    if let Some((_, chunk_bytes)) =
                        render_chunks.iter().find(|(cid, _)| *cid == other)
                    {
                        out.extend_from_slice(chunk_bytes);
                    } else {
                        out.push(b'?');
                    }
                }
            }
        }
        Ok(out)
    };
    let render = move |render_req: &Json| -> Result<RenderedChat, ServeError> {
        // Canonical deterministic ChatML rendering that preserves assistant reasoning_content,
        // content, and tool_calls so prefix reuse works across turns.
        let mut prompt = Vec::new();
        let enable_thinking = render_req
            .find("enable_thinking")
            .unwrap()
            .is_some_and(|v| v.boolean().unwrap());
        let tools = get(render_req, "tools").array().unwrap();
        if !tools.is_empty() {
            prompt.extend_from_slice(b"<|im_start|>system\n# Tools\n");
            prompt.extend_from_slice(&get(render_req, "tools").dump().unwrap());
            prompt.extend_from_slice(b"<|im_end|>\n");
        }
        for msg in get(render_req, "messages").array().unwrap() {
            let role = get(msg, "role").string().unwrap();
            prompt.extend_from_slice(b"<|im_start|>");
            prompt.extend_from_slice(role);
            prompt.push(b'\n');
            if role == b"assistant" {
                if let Some(rc) = msg.find("reasoning_content").unwrap()
                    && !rc.is_null()
                {
                    prompt.extend_from_slice(b"<think>");
                    prompt.extend_from_slice(rc.string().unwrap());
                    prompt.extend_from_slice(b"</think>");
                }
                if let Some(c) = msg.find("content").unwrap()
                    && !c.is_null()
                {
                    prompt.extend_from_slice(c.string().unwrap());
                }
                if let Some(tcs) = msg.find("tool_calls").unwrap()
                    && !tcs.is_null()
                {
                    for tc in tcs.array().unwrap() {
                        let f = get(tc, "function");
                        prompt.extend_from_slice(b"<tool_call>\n<function=");
                        prompt.extend_from_slice(get(f, "name").string().unwrap());
                        prompt.extend_from_slice(b">\n");
                        let args_str = get(f, "arguments").string().unwrap();
                        let args_obj = parse_json(args_str).unwrap();
                        for (k, v) in args_obj.object().unwrap() {
                            prompt.extend_from_slice(b"<parameter=");
                            prompt.extend_from_slice(k);
                            prompt.extend_from_slice(b">\n");
                            if let Ok(s) = v.string() {
                                prompt.extend_from_slice(s);
                            } else {
                                prompt.extend_from_slice(&v.dump().unwrap());
                            }
                            prompt.extend_from_slice(b"\n</parameter>\n");
                        }
                        prompt.extend_from_slice(b"</function>\n</tool_call>");
                    }
                }
            } else if role == b"tool" {
                prompt.extend_from_slice(get(msg, "tool_call_id").string().unwrap());
                prompt.push(b':');
                prompt.extend_from_slice(get(msg, "content").string().unwrap());
            } else {
                let content = get(msg, "content");
                if let Ok(s) = content.string() {
                    prompt.extend_from_slice(s);
                } else {
                    prompt.extend_from_slice(&content.dump().unwrap());
                }
            }
            prompt.extend_from_slice(b"<|im_end|>\n");
        }
        prompt.extend_from_slice(b"<|im_start|>assistant\n");
        if enable_thinking {
            prompt.extend_from_slice(b"<think>");
        } else {
            prompt.extend_from_slice(b"<think></think>");
        }
        Ok(RenderedChat {
            prompt,
            segments: Vec::new(),
            ..RenderedChat::default()
        })
    };
    let control_ids = if with_controls {
        vec![ID_THINK_OPEN, ID_THINK_CLOSE, ID_TOOL_OPEN, ID_TOOL_CLOSE]
    } else {
        Vec::new()
    };
    ServeCodec {
        render: Box::new(render),
        encode: Box::new(encode),
        decode: Box::new(decode),
        admission: ResponseAdmission {
            vocabulary: VOCAB_SIZE,
            im_end: ID_IM_END,
            end_of_text: ID_ENDOFTEXT,
            im_start: ID_IM_START,
        },
        control_ids: control_ids.clone(),
        nonordinary_ids: control_ids,
    }
}

fn ids_for_ascii(text: &[u8]) -> Vec<u32> {
    text.iter().map(|&b| u32::from(b) + 1).collect()
}

/// Direct-mode fake worker generating 1 token per output step.
#[derive(Default)]
struct DirectWorker {
    position: u32,
    seed: u64,
    sampling: Json,
    queue: VecDeque<u32>,
    resets: usize,
    prefills: usize,
    generations: usize,
}

impl DirectWorker {
    fn push_tokens(&mut self, tokens: impl IntoIterator<Item = u32>) {
        self.queue.extend(tokens);
    }

    fn call(&mut self, job: &Json, event: TokenCallback<'_>) -> Result<Json, ServeError> {
        if get(job, "reset").boolean()? {
            self.position = 0;
            self.resets += 1;
            self.sampling = get(job, "sampling").clone();
            self.seed = get(job, "seed").unsigned_integer()?;
        }
        let gen_count = get(job, "generate").unsigned_integer()?;
        let mut ids = Vec::new();
        let mut stopped = false;
        let mut stop_id = Json::Null;
        if gen_count == 0 {
            let n = get(job, "tokens").array()?.len() as u32;
            self.position += n;
            self.prefills += 1;
        } else {
            self.generations += 1;
            let id = self.queue.pop_front().unwrap_or(ID_IM_END);
            self.position += 1;
            stopped = id == ID_IM_END || id == ID_ENDOFTEXT;
            if stopped {
                stop_id = Json::integer(u64::from(id));
            }
            ids.push(Json::integer(u64::from(id)));
            event(&Json::new_object([
                ("event", Json::from("token")),
                ("id", Json::integer(u64::from(id))),
                ("committed_prefix", Json::integer(u64::from(self.position))),
            ]))?;
        }
        let mut policy = self.sampling.object()?.clone();
        policy.push((b"valid".to_vec(), Json::Bool(true)));
        policy.push((
            b"entropy_prefix".to_vec(),
            Json::integer(u64::from(self.position)),
        ));
        policy.push((b"seed".to_vec(), Json::integer(self.seed)));
        let status = if gen_count > 0 {
            if stopped { "stopped" } else { "length" }
        } else {
            "prefilled"
        };
        let mut done = vec![
            (b"event".to_vec(), Json::from("done")),
            (
                b"committed_prefix".to_vec(),
                Json::integer(u64::from(self.position)),
            ),
            (b"generated_ids".to_vec(), Json::Array(ids)),
            (b"status".to_vec(), Json::from(status)),
            (
                b"finish_reason".to_vec(),
                if gen_count > 0 {
                    Json::from(if stopped { "stop" } else { "length" })
                } else {
                    Json::Null
                },
            ),
            (b"stop_id".to_vec(), stop_id),
            (
                b"continuation_allowed".to_vec(),
                Json::Bool(!stopped && gen_count > 0),
            ),
            (b"sampling".to_vec(), Json::Object(policy)),
            (b"small_gemv_column_splits".to_vec(), Json::integer(16)),
            (b"block_gemv_formats".to_vec(), Json::integer(3)),
            (b"stack_execution".to_vec(), Json::from("direct")),
        ];
        if gen_count > 0 {
            done.push((b"logits_available".to_vec(), Json::Bool(true)));
        }
        Ok(Json::Object(done))
    }
}

fn mtp_ready_v1() -> Json {
    json(
        r#"{"event":"ready","maximum_generated_tokens":4096,"stack_execution":"direct","mapped_weight_region_limit_bytes":0,"small_gemv_column_splits":16,"block_gemv_formats":3,"native_mtp_protocol":"native-mtp-depth2-lookahead-v1","native_mtp_depth":2,"native_mtp_draft_attention":"tiled128","native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":512,"native_prefill_dense":"f32","native_prefill_grouped":"f32","native_mtp_priming_batch_capacity":512,"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":0,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0,"native_mtp_output_packet_schema":1,"native_mtp_output_packet":8}"#,
    )
}

/// MTP v1 fake worker emitting up to `generate` tokens per packet (using ordinary events) and
/// recording `mtp_generation.abort == true` commands for verification.
struct MtpPacketWorker {
    ready: Json,
    position: u64,
    primes: u64,
    discarded: u64,
    seed: u64,
    sampling: Json,
    gen_id: u64,
    gen_active: bool,
    gen_remaining: u64,
    gen_pending: bool,
    queue: VecDeque<u32>,
    resets: usize,
    aborts: Vec<u64>,
}

impl MtpPacketWorker {
    fn new(tokens: impl IntoIterator<Item = u32>) -> Self {
        Self {
            ready: mtp_ready_v1(),
            position: 0,
            primes: 0,
            discarded: 0,
            seed: 0,
            sampling: Json::Null,
            gen_id: 0,
            gen_active: false,
            gen_remaining: 0,
            gen_pending: false,
            queue: tokens.into_iter().collect(),
            resets: 0,
            aborts: Vec::new(),
        }
    }

    fn call(&mut self, job: &Json, event: TokenCallback<'_>) -> Result<Json, ServeError> {
        let reset = get(job, "reset").boolean()?;
        if reset {
            self.resets += 1;
            self.position = 0;
            self.sampling = get(job, "sampling").clone();
            self.seed = get(job, "seed").unsigned_integer()?;
            self.gen_active = false;
            self.gen_remaining = 0;
            self.gen_pending = false;
        }
        let inputs = get(job, "tokens").array()?.len() as u64;
        let generate = get(job, "generate").unsigned_integer()?;
        let mut ids = Vec::new();
        let mut stopped = false;
        let mut stop_id = Json::Null;

        if inputs > 0 {
            if self.gen_pending && !reset {
                self.discarded += 1;
            }
            self.gen_active = false;
            self.gen_remaining = 0;
            self.gen_pending = false;
            self.position += inputs;
            self.primes += inputs - u64::from(reset);
        } else if generate == 0 {
            let gen_cmd = get(job, "mtp_generation");
            assert!(get(gen_cmd, "abort").boolean()?);
            let id = get(gen_cmd, "id").unsigned_integer()?;
            assert!(self.gen_active && id == self.gen_id);
            assert!(job.find("stop_ids")?.is_none());
            self.aborts.push(id);
            if self.gen_pending {
                self.discarded += 1;
            }
            self.gen_active = false;
            self.gen_remaining = 0;
            self.gen_pending = false;
        } else {
            let gen_cmd = get(job, "mtp_generation");
            let id = get(gen_cmd, "id").unsigned_integer()?;
            let begin = get(gen_cmd, "begin").boolean()?;
            let rem = get(gen_cmd, "remaining").unsigned_integer()?;
            if begin {
                self.gen_id = id;
                self.gen_remaining = rem;
            }
            let mut emitted = 0u64;
            while emitted < generate {
                let tok = self.queue.pop_front().unwrap_or(ID_IM_END);
                self.position += 1;
                self.primes += 1;
                emitted += 1;
                ids.push(Json::integer(u64::from(tok)));
                event(&Json::new_object([
                    ("event", Json::from("token")),
                    ("id", Json::integer(u64::from(tok))),
                    ("committed_prefix", Json::integer(self.position)),
                    ("entropy_words", Json::integer(0)),
                ]))?;
                if tok == ID_IM_END || tok == ID_ENDOFTEXT {
                    stopped = true;
                    stop_id = Json::integer(u64::from(tok));
                    break;
                }
            }
            self.gen_remaining = if stopped {
                0
            } else {
                rem.saturating_sub(emitted)
            };
            self.gen_active = self.gen_remaining > 0;
            self.gen_pending = false;
        }

        let mut sampled = self.sampling.clone();
        for (name, val) in [
            ("valid", Json::Bool(true)),
            ("entropy_prefix", Json::integer(self.position)),
            ("entropy_words", Json::integer(0)),
            ("seed", Json::integer(self.seed)),
        ] {
            put(&mut sampled, name, val);
        }
        let status = if inputs > 0 || generate == 0 {
            "prefilled"
        } else if stopped {
            "stopped"
        } else {
            "length"
        };
        let finish_reason = if inputs > 0 || generate == 0 {
            Json::Null
        } else if stopped {
            Json::from("stop")
        } else {
            Json::from("length")
        };
        let mut done = self.ready.clone();
        for (name, val) in [
            ("event", Json::from("done")),
            ("committed_prefix", Json::integer(self.position)),
            ("generated_ids", Json::Array(ids)),
            ("sampling", sampled),
            ("status", Json::from(status)),
            ("finish_reason", finish_reason),
            ("stop_id", stop_id),
            (
                "continuation_allowed",
                Json::Bool(!stopped && self.position > 0),
            ),
            ("logits_available", Json::Bool(self.position > 0)),
            ("native_mtp_prime_calls", Json::integer(self.primes)),
            (
                "native_mtp_discarded_anchors",
                Json::integer(self.discarded),
            ),
            (
                "native_mtp_generation",
                Json::new_object([
                    ("id", Json::integer(self.gen_id)),
                    ("active", Json::Bool(self.gen_active)),
                    ("remaining", Json::integer(self.gen_remaining)),
                    ("pending", Json::Bool(self.gen_pending)),
                ]),
            ),
        ] {
            put(&mut done, name, val);
        }
        Ok(done)
    }
}

#[test]
fn s10_streaming_invalid_utf8_backtick_tool_call_and_multi_function_frames() {
    // Custom BPE tokens containing invalid UTF-8 bytes:
    // 1100 -> stray continuation [0x80]
    // 1101 -> incomplete 3-byte prefix [0xE2, 0x82]
    // 1102 -> NUL byte [0x00]
    let codec = make_test_codec(
        true,
        vec![
            (1100, vec![0x80]),
            (1101, vec![0xE2, 0x82]),
            (1102, vec![0x00]),
        ],
    );
    let mut session = ServeSession::new(codec, SessionOptions::default()).unwrap();

    // Build generated stream:
    // inside <think>: "ok" + [0xE2, 0x82] interrupted by </think> control token -> U+FFFD
    // inside visible text: "Use `" + added <tool_call> (1012) + "` literal" + [0x80] + [0x00]
    // followed by genuine added <tool_call> (1012) outside backticks with TWO <function=...> frames
    // and an empty `<parameter=note>\n</parameter>`!
    let mut gen_ids = Vec::new();
    gen_ids.extend(ids_for_ascii(b"ok"));
    gen_ids.push(1101);
    gen_ids.push(ID_THINK_CLOSE);
    gen_ids.extend(ids_for_ascii(b"Use `"));
    gen_ids.push(ID_TOOL_OPEN);
    gen_ids.extend(ids_for_ascii(b"` literal "));
    gen_ids.push(1100);
    gen_ids.push(1102);
    gen_ids.push(ID_TOOL_OPEN);
    gen_ids.extend(ids_for_ascii(
        b"\n<function=alpha>\n<parameter=note>\n</parameter>\n</function>\n<function=beta>\n<parameter=count>\n3\n</parameter>\n</function>\n",
    ));
    gen_ids.push(ID_TOOL_CLOSE);
    gen_ids.push(ID_IM_END);

    let mut worker = DirectWorker::default();
    worker.push_tokens(gen_ids);

    let req = json(
        r#"{
            "model":"tokspur",
            "stream":true,
            "stream_options":{"include_usage":true},
            "messages":[{"role":"user","content":"test s10"}],
            "tools":[
                {"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{"note":{"type":"string"}},"required":["note"]}}},
                {"type":"function","function":{"name":"beta","parameters":{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}}}
            ]
        }"#,
    );

    let mut streamed_thinking = Vec::new();
    let mut streamed_content = Vec::new();
    let mut usage_chunks = Vec::new();
    let mut cancelled = || false;
    let mut seed = || 42u64;
    let mut chunk_fn = |ev: &Json| -> Result<(), ServeError> {
        let choices = get(ev, "choices").array().unwrap();
        if let Some(first) = choices.first() {
            let delta = get(first, "delta");
            if let Some(rc) = delta.find("reasoning_content").unwrap() {
                streamed_thinking.extend_from_slice(rc.string().unwrap());
            }
            if let Some(c) = delta.find("content").unwrap() {
                streamed_content.extend_from_slice(c.string().unwrap());
            }
        } else if let Some(u) = ev.find("usage").unwrap()
            && !u.is_null()
        {
            usage_chunks.push(u.clone());
        }
        Ok(())
    };
    let mut sink = ServeSink {
        chunk: Some(&mut chunk_fn),
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp = session
        .complete(&req, b"chatcmpl-s10", &mut target, &mut sink)
        .unwrap();

    let choice = &get(&resp, "choices").array().unwrap()[0];
    assert_eq!(
        get(choice, "finish_reason").string().unwrap(),
        b"tool_calls"
    );
    let msg = get(choice, "message");
    assert_eq!(
        get(msg, "reasoning_content").string().unwrap(),
        "ok\u{fffd}".as_bytes()
    );
    assert_eq!(
        get(msg, "content").string().unwrap(),
        "Use `<tool_call>` literal \u{fffd}\u{fffd}".as_bytes()
    );
    assert_eq!(streamed_thinking, "ok\u{fffd}".as_bytes());
    assert_eq!(
        streamed_content,
        "Use `<tool_call>` literal \u{fffd}\u{fffd}".as_bytes()
    );

    let tcs = get(msg, "tool_calls").array().unwrap();
    assert_eq!(tcs.len(), 2);
    assert_eq!(
        get(get(&tcs[0], "function"), "name").string().unwrap(),
        b"alpha"
    );
    assert_eq!(
        get(get(&tcs[0], "function"), "arguments").string().unwrap(),
        br#"{"note":""}"#
    );
    assert_eq!(
        get(get(&tcs[1], "function"), "name").string().unwrap(),
        b"beta"
    );
    assert_eq!(
        get(get(&tcs[1], "function"), "arguments").string().unwrap(),
        br#"{"count":3}"#
    );

    // 3 generated thinking tokens: 'o', 'k', 1101 (</think> control token excluded).
    let usage = get(&resp, "usage");
    assert_eq!(
        get(get(usage, "completion_tokens_details"), "reasoning_tokens")
            .unsigned_integer()
            .unwrap(),
        3
    );
    assert_eq!(usage_chunks.len(), 1);
    assert_eq!(usage_chunks[0], *usage);
}

#[test]
fn error_subcode_and_phase_logged_in_request_timing_and_omitted_on_ok_or_refused() {
    // 1. Raw byte-framed mode (`with_controls == false`) still strictly rejects invalid UTF-8 on `feed`.
    let codec = make_test_codec(false, vec![(1100, vec![0xFF])]);
    let mut session = ServeSession::new(codec, SessionOptions::default()).unwrap();
    session.set_phase_stamps(true);
    let mut worker = DirectWorker::default();
    worker.push_tokens([1100, ID_IM_END]);

    let req = json(r#"{"model":"tokspur","messages":[{"role":"user","content":"hi"}]}"#);
    let mut cancelled = || false;
    let mut seed = || 1u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let t0 = Instant::now();
    let err = session
        .complete(&req, b"chatcmpl-bad-utf8", &mut target, &mut sink)
        .unwrap_err();
    assert_eq!(err.to_string(), "response bytes/frame validation failed");
    assert_eq!(session.phase_stamps().error_phase, Some("feed"));
    assert_eq!(session.phase_stamps().error_subcode, Some("utf8_invalid"));

    let timing_rec = RequestTiming::new(t0, t0, false).record_with_error(
        Some(b"chatcmpl-bad-utf8"),
        Outcome::Failed,
        Some(("generation_failed_no_retry", err.to_string().as_bytes())),
        session.phase_stamps(),
        Instant::now(),
    );
    assert_eq!(get(&timing_rec, "error_phase").string().unwrap(), b"feed");
    assert_eq!(
        get(&timing_rec, "error_subcode").string().unwrap(),
        b"utf8_invalid"
    );

    // 2. Finish-phase failure (`truncated response tool call` at EOS) -> `error_phase: "finish"`, `error_subcode: "tool_param_format"`.
    let codec2 = make_test_codec(true, Vec::new());
    let mut session2 = ServeSession::new(codec2, SessionOptions::default()).unwrap();
    session2.set_phase_stamps(true);
    let mut worker2 = DirectWorker::default();
    let mut seq = vec![ID_THINK_CLOSE, ID_TOOL_OPEN];
    seq.extend(ids_for_ascii(b"\n<function=alpha>\n"));
    seq.push(ID_IM_END);
    worker2.push_tokens(seq);

    let req_tool = json(
        r#"{
            "model":"tokspur",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{}}}}]
        }"#,
    );
    let mut target2 = |job: &Json, cb: TokenCallback<'_>| worker2.call(job, cb);
    let _ = session2
        .complete(&req_tool, b"chatcmpl-trunc-tool", &mut target2, &mut sink)
        .unwrap_err();
    assert_eq!(session2.phase_stamps().error_phase, Some("finish"));
    assert_eq!(
        session2.phase_stamps().error_subcode,
        Some("tool_param_format")
    );

    // 3. Normal `ok` and `refused` records omit `error_subcode`, `error_phase`, and `circuit_breaker`.
    let clean_rec = RequestTiming::new(t0, t0, false).record_with_error(
        Some(b"chatcmpl-ok"),
        Outcome::Ok,
        None,
        &PhaseStamps::default(),
        Instant::now(),
    );
    assert!(clean_rec.find("error_subcode").unwrap().is_none());
    assert!(clean_rec.find("error_phase").unwrap().is_none());
    assert!(clean_rec.find("circuit_breaker").unwrap().is_none());
}

#[test]
fn reasoning_tokens_exact_across_modes_thinking_budget_and_request_timing_order() {
    let codec = make_test_codec(true, Vec::new());
    let mut session = ServeSession::new(codec, SessionOptions::default()).unwrap();
    session.set_phase_stamps(true);

    // Case 1: thinking_budget = 4 forces `inject_forced_thinking_close`, then 2 answer tokens + EOS.
    let mut worker = DirectWorker::default();
    let mut seq = ids_for_ascii(b"abcd");
    seq.extend(ids_for_ascii(b"OK"));
    seq.push(ID_IM_END);
    worker.push_tokens(seq);

    let req = json(
        r#"{"model":"tokspur","thinking_budget":4,"messages":[{"role":"user","content":"think"}]}"#,
    );
    let mut cancelled = || false;
    let mut seed = || 7u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let t0 = Instant::now();
    let resp = session
        .complete(&req, b"chatcmpl-budget", &mut target, &mut sink)
        .unwrap();

    // 4 tokens ("abcd") + 1 injected '\n' before `</think>` = 5 reasoning tokens;
    // injected `</think>` (1011), `\n\n` (2 tokens), `OK` (2 tokens), and `<|im_end|>` (1 token) are excluded!
    let usage = get(&resp, "usage");
    let usage_keys: Vec<&[u8]> = usage
        .object()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_slice())
        .collect();
    assert_eq!(
        usage_keys,
        vec![
            b"prompt_tokens".as_slice(),
            b"completion_tokens".as_slice(),
            b"total_tokens".as_slice(),
            b"completion_tokens_details".as_slice(),
            b"prompt_tokens_details".as_slice(),
        ]
    );
    let comp_toks = get(usage, "completion_tokens").unsigned_integer().unwrap();
    let reas_toks = get(get(usage, "completion_tokens_details"), "reasoning_tokens")
        .unsigned_integer()
        .unwrap();
    assert_eq!(reas_toks, 5);
    assert!(reas_toks < comp_toks);

    let rec = RequestTiming::new(t0, t0, false).record_with_error(
        Some(b"chatcmpl-budget"),
        Outcome::Ok,
        None,
        session.phase_stamps(),
        Instant::now(),
    );
    let rec_keys: Vec<&[u8]> = rec
        .object()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_slice())
        .collect();
    let comp_pos = rec_keys
        .iter()
        .position(|&k| k == b"completion_tokens")
        .unwrap();
    assert_eq!(rec_keys[comp_pos + 1], b"reasoning_tokens");
    assert_eq!(get(&rec, "reasoning_tokens").unsigned_integer().unwrap(), 5);

    // Case 2: disabled thinking (`enable_thinking: false`) -> reasoning_tokens == 0.
    let mut worker_nothink = DirectWorker::default();
    let mut seq2 = ids_for_ascii(b"Hello");
    seq2.push(ID_IM_END);
    worker_nothink.push_tokens(seq2);
    let req_nothink = json(
        r#"{"model":"tokspur","chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"fast"}]}"#,
    );
    let mut target_nothink = |job: &Json, cb: TokenCallback<'_>| worker_nothink.call(job, cb);
    let resp_nothink = session
        .complete(
            &req_nothink,
            b"chatcmpl-nothink",
            &mut target_nothink,
            &mut sink,
        )
        .unwrap();
    assert_eq!(
        get(
            get(get(&resp_nothink, "usage"), "completion_tokens_details"),
            "reasoning_tokens"
        )
        .unsigned_integer()
        .unwrap(),
        0
    );
}

fn admit_thinking_message(body: &str) -> AdmittedChat {
    admit_messages_for_model(
        &json(body),
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
        false,
    )
    .unwrap()
}

fn run_thinking_reply(
    request: &AdmittedChat,
    protocol: ApiProtocol,
    generated: Vec<u32>,
) -> (Json, Json) {
    run_thinking_reply_with_events(request, protocol, generated, None)
}

fn run_thinking_reply_with_events(
    request: &AdmittedChat,
    protocol: ApiProtocol,
    generated: Vec<u32>,
    events: Option<EventChunkSink<'_>>,
) -> (Json, Json) {
    let mut session =
        ServeSession::new(make_test_codec(true, Vec::new()), SessionOptions::default()).unwrap();
    session.set_phase_stamps(true);
    let mut worker = DirectWorker::default();
    worker.push_tokens(generated);
    let mut cancelled = || false;
    let mut seed = || 7u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let started = Instant::now();
    let reply = session
        .complete_admitted(
            request,
            protocol,
            b"msg_cap",
            &mut target,
            &mut sink,
            events,
        )
        .unwrap();
    let record = RequestTiming::new(started, started, false).record(
        Some(b"msg_cap"),
        Outcome::Ok,
        session.phase_stamps(),
        Instant::now(),
    );
    (reply, record)
}

fn four_token_reply() -> Vec<u32> {
    let mut tokens = ids_for_ascii(b"ab");
    tokens.push(ID_THINK_CLOSE);
    tokens.extend(ids_for_ascii(b"X"));
    tokens
}

#[test]
fn messages_preserves_the_answer_at_four_tokens() {
    let request = admit_thinking_message(
        r#"{"model":"tokspur","max_tokens":4,"thinking":{"type":"adaptive","display":"omitted"},"messages":[{"role":"user","content":"think"}]}"#,
    );
    let (reply, timing) =
        run_thinking_reply(&request, ApiProtocol::AnthropicMessages, four_token_reply());
    let blocks = get(&reply, "content").array().unwrap();
    assert_eq!(blocks.len(), 2);
    assert_eq!(get(&blocks[0], "thinking").string().unwrap(), b"");
    assert_eq!(get(&blocks[1], "text").string().unwrap(), b"X");
    assert_eq!(
        get(get(&reply, "usage"), "output_tokens"),
        &Json::integer(4)
    );
    assert!(timing.find("thinking_closed").unwrap().is_none());
}

#[test]
fn responses_preserves_the_answer_at_four_tokens() {
    let request = admit_responses_for_model(
        &json(r#"{"model":"tokspur","max_output_tokens":4,"input":"think"}"#),
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
    )
    .unwrap();
    let (reply, timing) =
        run_thinking_reply(&request, ApiProtocol::OpenAiResponses, four_token_reply());
    let output = get(&reply, "output").array().unwrap();
    assert_eq!(output.len(), 2);
    let content = get(&output[1], "content").array().unwrap();
    assert_eq!(get(&content[0], "text").string().unwrap(), b"X");
    let usage = get(&reply, "usage");
    assert_eq!(get(usage, "output_tokens"), &Json::integer(4));
    assert_eq!(
        get(get(usage, "output_tokens_details"), "reasoning_tokens"),
        &Json::integer(2)
    );
    assert!(timing.find("thinking_closed").unwrap().is_none());
}

#[test]
fn a_stop_skips_the_blank_line_after_reasoning_and_matches_one_in_the_answer() {
    // The server closes the reasoning after eight tokens, or the model does. Both leave a blank line before the answer.
    let answer = b"X\n\nY";
    let mut forced = ids_for_ascii(b"abcdefgh");
    forced.extend(ids_for_ascii(answer));
    let natural = |gap: &[u8]| {
        let mut tokens = ids_for_ascii(b"abcd\n");
        tokens.push(ID_THINK_CLOSE);
        tokens.extend(ids_for_ascii(gap));
        tokens.extend(ids_for_ascii(answer));
        tokens
    };
    for (stop, end) in [("\\n\\n", 3), ("\\n", 2)] {
        let messages = admit_thinking_message(&format!(
            r#"{{"model":"tokspur","max_tokens":16,"thinking":{{"type":"adaptive"}},"messages":[{{"role":"user","content":"think"}}],"stop_sequences":["{stop}"]}}"#
        ));
        let responses = admit_responses_for_model(
            &json(&format!(
                r#"{{"model":"tokspur","max_output_tokens":16,"input":"think","stop":["{stop}"]}}"#
            )),
            b"tokspur",
            ToolEnumValidation::Strict,
            ToolArgValidation::Strict,
            65_536,
            true,
        )
        .unwrap();
        for (tokens, before) in [
            (forced.clone(), 12),
            (natural(b"\n\n"), 8),
            (natural(b"\r\n\r\n"), 10),
        ] {
            let (reply, _) =
                run_thinking_reply(&messages, ApiProtocol::AnthropicMessages, tokens.clone());
            let blocks = get(&reply, "content").array().unwrap();
            assert_eq!(get(&blocks[1], "text").string().unwrap(), b"X");
            assert_eq!(
                get(&reply, "stop_reason").string().unwrap(),
                b"stop_sequence"
            );
            let expected = Json::integer(before + end);
            assert_eq!(get(get(&reply, "usage"), "output_tokens"), &expected);

            let (reply, _) =
                run_thinking_reply(&responses, ApiProtocol::OpenAiResponses, tokens.clone());
            let output = get(&reply, "output").array().unwrap();
            let content = get(&output[1], "content").array().unwrap();
            assert_eq!(get(&content[0], "text").string().unwrap(), b"X");
            assert_eq!(get(get(&reply, "usage"), "output_tokens"), &expected);

            for (request, protocol) in [
                (&messages, ApiProtocol::AnthropicMessages),
                (&responses, ApiProtocol::OpenAiResponses),
            ] {
                let mut event_text = Vec::new();
                let mut collect = |_: Option<&'static [u8]>, event: &Json| {
                    if delta_kinds(event).content {
                        let delta = get(event, "delta");
                        let text = if protocol == ApiProtocol::AnthropicMessages {
                            get(delta, "text")
                        } else {
                            delta
                        };
                        event_text.extend_from_slice(text.string().unwrap());
                    }
                    Ok(())
                };
                let mut streamed = request.clone();
                streamed.stream = true;
                run_thinking_reply_with_events(
                    &streamed,
                    protocol,
                    tokens.clone(),
                    Some(&mut collect),
                );
                assert_eq!(event_text, b"X");
            }
        }
    }
}

#[test]
fn a_lone_carriage_return_after_reasoning_is_answer_text_at_the_token_limit() {
    let mut tokens = ids_for_ascii(b"x");
    tokens.push(ID_THINK_CLOSE);
    tokens.extend(ids_for_ascii(b"\n\r"));
    let mut request = admit_thinking_message(
        r#"{"model":"tokspur","max_tokens":4,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"think"}]}"#,
    );
    let (reply, _) = run_thinking_reply(&request, ApiProtocol::AnthropicMessages, tokens.clone());
    let blocks = get(&reply, "content").array().unwrap();
    assert_eq!(get(&blocks[1], "text").string().unwrap(), b"\r");
    assert_eq!(get(&reply, "stop_reason").string().unwrap(), b"max_tokens");

    request.stop_sequences = vec![b"\r".to_vec()];
    let (reply, _) = run_thinking_reply(&request, ApiProtocol::AnthropicMessages, tokens);
    assert_eq!(get(&reply, "content").array().unwrap().len(), 1);
    assert_eq!(
        get(&reply, "stop_reason").string().unwrap(),
        b"stop_sequence"
    );
}

#[test]
fn automatic_close_must_leave_room_for_an_answer_token() {
    // The codec needs four tokens for the close, or three if the reasoning already ends with a newline.
    let mut natural = ids_for_ascii(b"abcd");
    natural.push(ID_THINK_CLOSE);
    natural.extend(ids_for_ascii(b"XYZ"));
    for (limit, tokens, forced, text) in [
        (8, natural, false, &b"XYZ"[..]),
        (9, ids_for_ascii(b"abcdX"), true, b"X"),
        (8, ids_for_ascii(b"abc\nX"), true, b"X"),
    ] {
        let request = admit_thinking_message(&format!(
            r#"{{"model":"tokspur","max_tokens":{limit},"thinking":{{"type":"adaptive"}},"messages":[{{"role":"user","content":"think"}}]}}"#
        ));
        let (reply, timing) = run_thinking_reply(&request, ApiProtocol::AnthropicMessages, tokens);
        assert_eq!(timing.find("thinking_closed").unwrap().is_some(), forced);
        let blocks = get(&reply, "content").array().unwrap();
        assert_eq!(get(&blocks[1], "text").string().unwrap(), text);
        let usage = get(&reply, "usage");
        assert_eq!(
            get(usage, "output_tokens").unsigned_integer().unwrap(),
            limit
        );
    }
}

#[test]
fn explicit_thinking_budget_still_closes_at_four_tokens() {
    let explicit = admit_thinking_message(
        r#"{"model":"tokspur","max_tokens":4,"thinking":{"type":"enabled","budget_tokens":2},"messages":[{"role":"user","content":"think"}]}"#,
    );
    let (reply, timing) = run_thinking_reply(
        &explicit,
        ApiProtocol::AnthropicMessages,
        four_token_reply(),
    );
    assert!(get(&timing, "thinking_closed").boolean().unwrap());
    assert_eq!(get(&reply, "content").array().unwrap().len(), 1);
    assert_eq!(
        get(get(&reply, "usage"), "output_tokens"),
        &Json::integer(4)
    );
}

#[test]
fn effort_with_no_budget_closes_the_reasoning_at_the_server_ceiling() {
    // Without a budget the ceiling is half of `max_tokens`.
    let capped = admit_thinking_message(
        r#"{"model":"tokspur","max_tokens":16,"output_config":{"effort":"high"},"messages":[{"role":"user","content":"think"}]}"#,
    );
    assert!(capped.thinking);
    assert_eq!(
        (capped.thinking_budget, capped.thinking_cap),
        (None, Some(8))
    );

    let run =
        |request, generated| run_thinking_reply(request, ApiProtocol::AnthropicMessages, generated);
    let kinds = |reply: &Json| -> Vec<Vec<u8>> {
        get(reply, "content")
            .array()
            .unwrap()
            .iter()
            .map(|block| get(block, "type").string().unwrap().to_vec())
            .collect()
    };

    // The server closes the reasoning after eight tokens and the answer follows in the same reply.
    let mut still_thinking = ids_for_ascii(b"abcdefgh");
    still_thinking.extend(ids_for_ascii(b"OK"));
    still_thinking.push(ID_IM_END);
    let (reply, record) = run(&capped, still_thinking.clone());
    assert_eq!(kinds(&reply), [b"thinking".to_vec(), b"text".to_vec()]);
    let blocks = get(&reply, "content").array().unwrap();
    // The reasoning keeps the newline that goes before the close.
    assert_eq!(get(&blocks[0], "thinking").string().unwrap(), b"abcdefgh\n");
    // The blank line put after the closing marker is not part of the answer.
    assert_eq!(get(&blocks[1], "text").string().unwrap(), b"OK");
    assert_eq!(get(&reply, "stop_reason").string().unwrap(), b"end_turn");
    // Eight tokens and the newline put before the close.
    assert_eq!(
        get(&record, "reasoning_tokens").unsigned_integer().unwrap(),
        9
    );
    assert!(get(&record, "thinking_closed").boolean().unwrap());
    assert_eq!(
        get(get(&record, "admission"), "thinking_cap")
            .unsigned_integer()
            .unwrap(),
        8
    );

    // A long prompt leaves the same 16 tokens, even though the client asked for 32,000.
    let body = r#"{"model":"tokspur","max_tokens":32000,"output_config":{"effort":"high"},"messages":[{"role":"user","content":"think"}]}"#;
    let codec = make_test_codec(true, Vec::new());
    let token_count = |chat: &AdmittedChat| {
        (codec.encode)(&(codec.render)(&chat.render).unwrap())
            .unwrap()
            .len()
    };
    let overhead = token_count(&admit_thinking_message(body)) - "think".len();
    let nearly_full =
        admit_thinking_message(&body.replace("think", &"x".repeat(65_520 - overhead)));
    assert_eq!(token_count(&nearly_full), 65_520);
    assert_eq!(nearly_full.thinking_cap, Some(4096));
    let (short_reply, timing) = run(&nearly_full, still_thinking);
    assert_eq!(get(&short_reply, "content"), get(&reply, "content"));
    assert_eq!(
        get(&short_reply, "stop_reason").string().unwrap(),
        b"end_turn"
    );
    assert!(get(&timing, "thinking_closed").boolean().unwrap());
    assert_eq!(
        get(get(&timing, "admission"), "thinking_cap")
            .unsigned_integer()
            .unwrap(),
        8
    );

    // The context window can leave just four tokens even with a large output limit.
    let last_four = admit_thinking_message(&body.replace("think", &"x".repeat(65_532 - overhead)));
    assert_eq!(token_count(&last_four), 65_532);
    let (short_reply, timing) = run(&last_four, four_token_reply());
    let blocks = get(&short_reply, "content").array().unwrap();
    assert_eq!(get(&blocks[1], "text").string().unwrap(), b"X");
    assert!(timing.find("thinking_closed").unwrap().is_none());

    // When the model closes its own reasoning, it supplies the blank line before the answer.
    let mut own_close = ids_for_ascii(b"abcdef\n");
    own_close.push(ID_THINK_CLOSE);
    own_close.extend(ids_for_ascii(b"\n\nOK"));
    own_close.push(ID_IM_END);
    let (reply, record) = run(&capped, own_close);
    assert!(record.find("thinking_closed").unwrap().is_none());
    assert_eq!(
        get(&record, "reasoning_tokens").unsigned_integer().unwrap(),
        7
    );
    let blocks = get(&reply, "content").array().unwrap();
    assert_eq!(get(&blocks[0], "thinking").string().unwrap(), b"abcdef\n");
    assert_eq!(get(&blocks[1], "text").string().unwrap(), b"OK");
}

#[test]
fn repetition_guard_aborts_mtp_cleanly_invalidates_mid_packet_and_recovers_next_turn() {
    // Custom BPE chunks spelling `"albaed"` across two different token splits (`"alba"+"ed"` vs `"al"+"baed"`)
    // so token-ID periodicity has period 4 (<128 tokens) while byte periodicity (`b = 6`, 32 * 6 = 192 bytes)
    // triggers mid-packet inside an 8-token MTP packet!
    let codec = make_test_codec(
        true,
        vec![
            (1110, b"alba".to_vec()),
            (1111, b"ed".to_vec()),
            (1112, b"al".to_vec()),
            (1113, b"baed".to_vec()),
        ],
    );
    let opts = SessionOptions {
        mtp_ready: mtp_ready_v1(),
        repetition_guard: true,
        ..SessionOptions::default()
    };
    let mut session = ServeSession::new(codec, opts).unwrap();
    session.set_phase_stamps(true);

    // First emit `</think>`, then 40 repetitions of `"albaed"` (80 tokens, whereas 32 reps = 64 tokens = 192 bytes).
    // With 8-token MTP output packets: packet 1 has `[</think>, 7 tokens]`, packets 2..9 reach 65 total tokens
    // (1 + 64 = 65 -> index 0 of packet 9, stopping mid-packet with 7 unconsumed tokens in packet 9!).
    let mut stream_ids = vec![ID_THINK_CLOSE];
    for rep in 0..40 {
        if rep % 2 == 0 {
            stream_ids.push(1110);
            stream_ids.push(1111);
        } else {
            stream_ids.push(1112);
            stream_ids.push(1113);
        }
    }
    let mut worker = MtpPacketWorker::new(stream_ids);

    let req = json(
        r#"{"model":"tokspur","max_tokens":512,"messages":[{"role":"user","content":"loop"}]}"#,
    );
    let mut cancelled = || false;
    let mut seed = || 99u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let t0 = Instant::now();
    let resp = session
        .complete(&req, b"chatcmpl-rep", &mut target, &mut sink)
        .unwrap();

    let choice = &get(&resp, "choices").array().unwrap()[0];
    assert_eq!(get(choice, "finish_reason").string().unwrap(), b"length");
    assert_eq!(worker.aborts, vec![1]);
    assert_eq!(
        session.phase_stamps().circuit_breaker,
        Some("tail_repetition")
    );
    // Mid-packet halt invalidated the session so `committed_tokens()` was cleared!
    assert_eq!(session.committed_tokens(), 0);

    let timing_rec = RequestTiming::new(t0, t0, false).record_with_error(
        Some(b"chatcmpl-rep"),
        Outcome::Ok,
        None,
        session.phase_stamps(),
        Instant::now(),
    );
    assert_eq!(
        get(&timing_rec, "circuit_breaker").string().unwrap(),
        b"tail_repetition"
    );

    // Turn 2 cleanly sends `reset: true` without any MTP wire mismatch!
    worker.queue.clear();
    worker.queue.push_back(ID_THINK_CLOSE);
    for id in ids_for_ascii(b"Clean reply") {
        worker.queue.push_back(id);
    }
    worker.queue.push_back(ID_IM_END);

    let mut target2 = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp2 = session
        .complete(&req, b"chatcmpl-rep-2", &mut target2, &mut sink)
        .unwrap();
    let choice2 = &get(&resp2, "choices").array().unwrap()[0];
    assert_eq!(get(choice2, "finish_reason").string().unwrap(), b"stop");
    assert_eq!(
        get(get(choice2, "message"), "content").string().unwrap(),
        b"Clean reply"
    );
    assert_eq!(worker.resets, 2);

    // Pure whitespace of 250 spaces must NOT trigger byte-level repetition!
    assert!(!tokspur_server::session::detect_tail_repetition(
        &[1, 2, 3, 4],
        &vec![b' '; 250]
    ));
}

#[test]
fn bounded_stop_sequences_hold_back_multibyte_utf8_ignore_thinking_and_abort_mtp() {
    // 1120 -> "🌍" (4 UTF-8 bytes), 1121 -> "E", 1122 -> "ND_after"
    let codec = make_test_codec(
        true,
        vec![
            (1120, "🌍".as_bytes().to_vec()),
            (1121, b"E".to_vec()),
            (1122, b"ND_after".to_vec()),
        ],
    );
    let opts = SessionOptions {
        mtp_ready: mtp_ready_v1(),
        ..SessionOptions::default()
    };
    let mut session = ServeSession::new(codec, opts).unwrap();

    // Inside `<think>`, emit `"🌍END"` — MUST be ignored because stop sequences only match `ResponseKind::Text`!
    // Then close `</think>`, emit `"Hello "`, then `"🌍"`, `"E"`, `"ND_after"`, `"extra"`.
    let mut gen_ids = vec![1120, 1121, 1122, ID_THINK_CLOSE];
    gen_ids.extend(ids_for_ascii(b"Hello "));
    gen_ids.extend([1120, 1121, 1122]);
    gen_ids.extend(ids_for_ascii(b"extra"));
    gen_ids.push(ID_IM_END);
    let mut worker = MtpPacketWorker::new(gen_ids);

    let req = json(
        r#"{"model":"tokspur","max_tokens":128,"stream":true,"stop":["🌍END"],"messages":[{"role":"user","content":"go"}]}"#,
    );
    let mut deltas: Vec<Vec<u8>> = Vec::new();
    let mut finish_reasons: Vec<Vec<u8>> = Vec::new();
    let mut cancelled = || false;
    let mut seed = || 123u64;
    let mut on_chunk = |ev: &Json| -> Result<(), ServeError> {
        let choice = &get(ev, "choices").array().unwrap()[0];
        let delta = get(choice, "delta");
        if let Some(c) = delta.find("content").unwrap() {
            deltas.push(c.string().unwrap().to_vec());
        }
        let fr = get(choice, "finish_reason");
        if !fr.is_null() {
            finish_reasons.push(fr.string().unwrap().to_vec());
        }
        Ok(())
    };
    let mut sink = ServeSink {
        chunk: Some(&mut on_chunk),
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp = session
        .complete(&req, b"chatcmpl-stop", &mut target, &mut sink)
        .unwrap();

    let choice = &get(&resp, "choices").array().unwrap()[0];
    assert_eq!(get(choice, "finish_reason").string().unwrap(), b"stop");
    assert_eq!(
        get(get(choice, "message"), "content").string().unwrap(),
        b"Hello "
    );
    let streamed_joined: Vec<u8> = deltas.concat();
    assert_eq!(streamed_joined, b"Hello ");
    assert_eq!(finish_reasons, vec![b"stop".to_vec()]);
    assert_eq!(worker.aborts, vec![1]);

    // Unmatched held prefix `"🌍E"` at EOF must flush cleanly at the end!
    worker.queue.clear();
    worker.queue.push_back(ID_THINK_CLOSE);
    for id in ids_for_ascii(b"Hi ") {
        worker.queue.push_back(id);
    }
    worker.queue.push_back(1120);
    worker.queue.push_back(1121);
    worker.queue.push_back(ID_IM_END);

    let mut deltas2: Vec<Vec<u8>> = Vec::new();
    let mut on_chunk2 = |ev: &Json| -> Result<(), ServeError> {
        let choice = &get(ev, "choices").array().unwrap()[0];
        let delta = get(choice, "delta");
        if let Some(c) = delta.find("content").unwrap() {
            deltas2.push(c.string().unwrap().to_vec());
        }
        Ok(())
    };
    let mut sink2 = ServeSink {
        chunk: Some(&mut on_chunk2),
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let mut target2 = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp2 = session
        .complete(&req, b"chatcmpl-stop-eof", &mut target2, &mut sink2)
        .unwrap();
    let choice2 = &get(&resp2, "choices").array().unwrap()[0];
    assert_eq!(
        get(get(choice2, "message"), "content").string().unwrap(),
        "Hi 🌍E".as_bytes()
    );
    let streamed_joined2: Vec<u8> = deltas2.concat();
    assert_eq!(streamed_joined2, "Hi 🌍E".as_bytes());
}

#[test]
fn diagnostic_messages_preserve_cpp_display_and_never_echo_user_values() {
    let bad = json(
        r#"{
            "model":"tokspur",
            "messages":[{"role":"user","content":"CONFIDENTIAL_PROMPT_TEXT"}],
            "tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"arg":{"type":"string"}},"unknown_schema_key_12345678901234567890123456789012345678901234567890":"CONFIDENTIAL_SCHEMA_VALUE"}}}]
        }"#,
    );
    let err = admit_chat(&bad, b"tokspur").unwrap_err();
    // Exact C++ Display string preserved for existing unit & differential tests!
    assert_eq!(err.to_string(), "unsupported API/schema field");

    let diag = err.diagnostic_message();
    assert!(diag.starts_with("tools[0].function.parameters:"), "{diag}");
    assert!(diag.contains("..."), "{diag}");
    assert!(!diag.contains("CONFIDENTIAL_PROMPT_TEXT"), "{diag}");
    assert!(!diag.contains("CONFIDENTIAL_SCHEMA_VALUE"), "{diag}");

    let stop_err = admit_chat(
        &json(r#"{"model":"tokspur","stop":[""],"messages":[{"role":"user","content":"x"}]}"#),
        b"tokspur",
    )
    .unwrap_err();
    assert_eq!(
        stop_err.diagnostic_message(),
        "stop[0]: stop sequence must be 1..256 valid UTF-8 bytes"
    );
}

#[test]
fn messages_stream_start_counts_each_input_token_once() {
    use tokspur_server::protocols::AnthropicStreamEmitter;

    for cached in [0, 1154, 1451] {
        let expected = Json::new_object([
            ("input_tokens", Json::integer(1451 - cached)),
            ("cache_creation_input_tokens", Json::integer(0)),
            ("cache_read_input_tokens", Json::integer(cached)),
            ("output_tokens", Json::integer(0)),
        ]);
        let mut start = None;
        AnthropicStreamEmitter::new(b"id", b"model")
            .ensure_started(1451, cached, &mut |event, data| {
                assert_eq!(event, b"message_start");
                start = Some(get(get(data, "message"), "usage").clone());
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(start.as_ref(), Some(&expected));
    }
}

#[test]
fn anthropic_messages_buffered_sse_stop_sequence_and_multiturn_tool_loop_with_cache_reuse() {
    messages_tool_loop(false);
}

#[test]
fn omitted_thinking_keeps_the_signature_and_tool_call_without_sending_reasoning() {
    messages_tool_loop(true);
}

fn messages_tool_loop(omit: bool) {
    let codec = make_test_codec(true, Vec::new());
    let mut session = ServeSession::new(codec, SessionOptions::default()).unwrap();
    let mut worker = DirectWorker::default();

    // Turn 1: streaming `/v1/messages` with extended thinking + custom tool -> `thinking` + `tool_use` SSE!
    let mut turn1_gen = ids_for_ascii(b"plan");
    turn1_gen.push(ID_THINK_CLOSE);
    turn1_gen.push(ID_TOOL_OPEN);
    turn1_gen.extend(ids_for_ascii(
        b"\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n",
    ));
    turn1_gen.push(ID_TOOL_CLOSE);
    turn1_gen.push(ID_IM_END);
    worker.push_tokens(turn1_gen);

    let req1 = r#"{
            "model":"tokspur",
            "max_tokens":256,
            "stream":true,
            "system":[{"type":"text","text":"You are helpful.","cache_control":{"type":"ephemeral","ttl":"5m"}}],
            "thinking":{"type":"enabled","budget_tokens":128},
            "tools":[{"name":"get_weather","type":"custom","description":"Weather lookup","cache_control":{"type":"ephemeral"},"input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
            "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
            "messages":[{"role":"user","content":"Weather in London?"}]
        }"#;
    let req1 = if omit {
        json(&req1.replace(
            r#""budget_tokens":128"#,
            r#""budget_tokens":128,"display":"omitted""#,
        ))
    } else {
        json(req1)
    };
    let admitted1 = admit_messages_for_model(
        &req1,
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
        false,
    )
    .unwrap();

    // Verify real SSE framing over `Connection::send_sse_event`!
    let (server_sock, mut peer_sock) = std::os::unix::net::UnixStream::pair().unwrap();
    peer_sock
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    peer_sock
        .write_all(b"POST /v1/messages?beta=true HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
        .unwrap();
    let mut conn = Connection::new(server_sock.into(), Limits::default()).unwrap();
    let _ = conn
        .read_request(Instant::now() + Duration::from_secs(1))
        .unwrap();
    conn.begin_sse(Instant::now() + Duration::from_secs(2))
        .unwrap();

    let mut sse_events: Vec<(String, Json)> = Vec::new();
    let mut send_named = |ev: Option<&'static [u8]>, payload: &Json| -> Result<(), ServeError> {
        let name = std::str::from_utf8(ev.expect("Anthropic events are named"))
            .unwrap()
            .to_owned();
        conn.send_sse_event(
            ev,
            &payload.dump().unwrap(),
            Instant::now() + Duration::from_secs(2),
        )?;
        sse_events.push((name, payload.clone()));
        Ok(())
    };
    let mut cancelled = || false;
    let mut seed = || 555u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let named: EventChunkSink<'_> = &mut send_named;
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let buffered1 = session
        .complete_admitted(
            &admitted1,
            ApiProtocol::AnthropicMessages,
            b"msg_turn1",
            &mut target,
            &mut sink,
            Some(named),
        )
        .unwrap();
    conn.finish_sse(Instant::now() + Duration::from_secs(2))
        .unwrap();
    drop(conn);

    let mut raw_wire = String::new();
    peer_sock.read_to_string(&mut raw_wire).unwrap();
    assert!(
        raw_wire.contains("event: message_start\ndata: "),
        "{raw_wire}"
    );
    assert!(
        raw_wire.contains("event: message_stop\ndata: "),
        "{raw_wire}"
    );
    assert!(!raw_wire.contains("[DONE]"), "{raw_wire}");

    let event_names: Vec<&str> = sse_events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(event_names.first().copied(), Some("message_start"));
    assert_eq!(event_names.last().copied(), Some("message_stop"));
    assert_eq!(
        sse_events.iter().any(|(_, p)| delta_kinds(p).reasoning),
        !omit
    );
    assert!(raw_wire.contains("signature_delta"));
    if omit {
        assert!(!raw_wire.contains("thinking_delta") && !raw_wire.contains("plan"));
    }
    assert!(
        sse_events.iter().any(|(_, p)| delta_kinds(p).tool_call),
        "expected tool_use / input_json_delta recognised by delta_kinds"
    );

    assert_eq!(
        get(&buffered1, "stop_reason").string().unwrap(),
        b"tool_use"
    );
    let blocks1 = get(&buffered1, "content").array().unwrap();
    assert_eq!(blocks1.len(), 2);
    assert_eq!(get(&blocks1[0], "type").string().unwrap(), b"thinking");
    assert_eq!(get(&blocks1[0], "signature").string().unwrap(), b"tokspur");
    assert_eq!(get(&blocks1[1], "type").string().unwrap(), b"tool_use");
    assert_eq!(get(&blocks1[1], "id").string().unwrap(), b"toolu_turn1_0");
    assert_eq!(worker.resets, 1);
    let text = get(&blocks1[0], "thinking").string().unwrap();
    if omit {
        assert!(text.is_empty());
        return;
    }
    assert_eq!(text, b"plan");

    // Turn 2: buffered `/v1/messages` with `tool_result` + `stop_sequences: ["\nDONE"]` -> reuses Turn 1 KV prefix!
    let mut turn2_gen = ids_for_ascii(b"check");
    turn2_gen.push(ID_THINK_CLOSE);
    turn2_gen.extend(ids_for_ascii(b"It is 18C in London.\nDONE_trailing"));
    turn2_gen.push(ID_IM_END);
    worker.push_tokens(turn2_gen);

    let req2 = json(
        r#"{
            "model":"tokspur",
            "max_tokens":256,
            "stop_sequences":["\nDONE"],
            "system":[{"type":"text","text":"You are helpful.","cache_control":{"type":"ephemeral","ttl":"5m"}}],
            "thinking":{"type":"enabled","budget_tokens":128},
            "tools":[{"name":"get_weather","type":"custom","description":"Weather lookup","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
            "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
            "messages":[
                {"role":"user","content":"Weather in London?"},
                {"role":"assistant","content":[
                    {"type":"thinking","thinking":"plan","signature":"tokspur"},
                    {"type":"tool_use","id":"toolu_turn1_0","name":"get_weather","input":{"city":"London"}}
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"toolu_turn1_0","content":[{"type":"text","text":"18C sunny"}]}
                ]}
            ]
        }"#,
    );
    let admitted2 = admit_messages_for_model(
        &req2,
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
        false,
    )
    .unwrap();
    let mut uncached = 0;
    let mut target2 = |job: &Json, cb: TokenCallback<'_>| {
        uncached += get(job, "tokens").array()?.len() as u64;
        worker.call(job, cb)
    };
    let buffered2 = session
        .complete_admitted(
            &admitted2,
            ApiProtocol::AnthropicMessages,
            b"msg_turn2",
            &mut target2,
            &mut sink,
            None,
        )
        .unwrap();

    // Only the input sent to the worker on this turn belongs in input_tokens.
    assert_eq!(worker.resets, 1);
    let usage = get(&buffered2, "usage");
    assert!(
        get(usage, "cache_read_input_tokens")
            .unsigned_integer()
            .unwrap()
            > 0
    );
    assert_eq!(get(usage, "cache_creation_input_tokens"), &Json::integer(0));
    assert_eq!(get(usage, "input_tokens"), &Json::integer(uncached));
    assert_eq!(
        get(&buffered2, "stop_reason").string().unwrap(),
        b"stop_sequence"
    );
    assert_eq!(
        get(&buffered2, "stop_sequence").string().unwrap(),
        b"\nDONE"
    );
    let blocks2 = get(&buffered2, "content").array().unwrap();
    assert_eq!(blocks2.len(), 2);
    assert_eq!(
        get(&blocks2[1], "text").string().unwrap(),
        b"It is 18C in London."
    );
}

#[test]
fn openai_responses_buffered_sse_monotonic_sequence_and_codex_multiturn_tool_loop() {
    let codec = make_test_codec(true, Vec::new());
    let mut session = ServeSession::new(codec, SessionOptions::default()).unwrap();
    let mut worker = DirectWorker::default();

    // Turn 1: streaming `/v1/responses` with flat Codex tool definition -> `reasoning` + `function_call`.
    let mut turn1_gen = ids_for_ascii(b"inspect");
    turn1_gen.push(ID_THINK_CLOSE);
    turn1_gen.push(ID_TOOL_OPEN);
    turn1_gen.extend(ids_for_ascii(
        b"\n<function=shell>\n<parameter=cmd>\npwd\n</parameter>\n</function>\n",
    ));
    turn1_gen.push(ID_TOOL_CLOSE);
    turn1_gen.push(ID_IM_END);
    worker.push_tokens(turn1_gen);

    let req1 = json(
        r#"{
            "model":"tokspur",
            "instructions":"Run requested commands.",
            "stream":true,
            "store":false,
            "include":["reasoning.encrypted_content"],
            "reasoning":{"effort":"medium","summary":"auto"},
            "tools":[{"type":"function","name":"shell","description":"Execute command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}],
            "tool_choice":"auto",
            "max_output_tokens":256,
            "input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Where am I?"}]}]
        }"#,
    );
    let admitted1 = admit_responses_for_model(
        &req1,
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
    )
    .unwrap();

    let mut sse_events: Vec<(String, Json)> = Vec::new();
    let mut send_named = |ev: Option<&'static [u8]>, payload: &Json| -> Result<(), ServeError> {
        let name = std::str::from_utf8(ev.expect("Responses events are named"))
            .unwrap()
            .to_owned();
        sse_events.push((name, payload.clone()));
        Ok(())
    };
    let mut cancelled = || false;
    let mut seed = || 888u64;
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut cancelled,
        new_seed: &mut seed,
        prefix_trace: None,
    };
    let named: EventChunkSink<'_> = &mut send_named;
    let mut target = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp1 = session
        .complete_admitted(
            &admitted1,
            ApiProtocol::OpenAiResponses,
            b"resp_t1",
            &mut target,
            &mut sink,
            Some(named),
        )
        .unwrap();

    // Verify monotonic `sequence_number` 0..N and matching `event:` == `data.type`!
    for (expected_seq, (ev_name, payload)) in sse_events.iter().enumerate() {
        assert_eq!(get(payload, "type").string().unwrap(), ev_name.as_bytes());
        assert_eq!(
            get(payload, "sequence_number").unsigned_integer().unwrap(),
            expected_seq as u64
        );
    }
    assert_eq!(sse_events.first().unwrap().0, "response.created");
    assert_eq!(sse_events[1].0, "response.in_progress");
    assert_eq!(sse_events.last().unwrap().0, "response.completed");
    assert_eq!(get(&resp1, "status").string().unwrap(), b"completed");
    assert_eq!(
        get(
            get(get(&resp1, "usage"), "output_tokens_details"),
            "reasoning_tokens"
        )
        .unsigned_integer()
        .unwrap(),
        7
    );

    let out1 = get(&resp1, "output").array().unwrap();
    assert_eq!(out1.len(), 2);
    assert_eq!(get(&out1[0], "type").string().unwrap(), b"reasoning");
    assert_eq!(get(&out1[1], "type").string().unwrap(), b"function_call");
    assert_eq!(get(&out1[1], "call_id").string().unwrap(), b"call_t1_0");

    // Turn 2: Codex CLI sends consecutive `reasoning` (with encrypted_content only — testing saved_reasoning fill!)
    // + `function_call` + `function_call_output` -> coalesced into one assistant turn so KV prefix is reused!
    let mut turn2_gen = ids_for_ascii(b"done");
    turn2_gen.push(ID_THINK_CLOSE);
    turn2_gen.extend(ids_for_ascii(b"You are in /workspace."));
    turn2_gen.push(ID_IM_END);
    worker.push_tokens(turn2_gen);

    let req2 = json(
        r#"{
            "model":"tokspur",
            "instructions":"Run requested commands.",
            "reasoning":{"effort":"medium","summary":"auto"},
            "tools":[{"type":"function","name":"shell","description":"Execute command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}],
            "max_output_tokens":256,
            "input":[
                {"type":"message","role":"user","content":[{"type":"input_text","text":"Where am I?"}]},
                {"type":"reasoning","id":"rs_t1","summary":[],"encrypted_content":"opaque"},
                {"type":"function_call","id":"fc_t1_0","call_id":"call_t1_0","name":"shell","arguments":"{\"cmd\":\"pwd\"}"},
                {"type":"function_call_output","call_id":"call_t1_0","output":"/workspace"}
            ]
        }"#,
    );
    let admitted2 = admit_responses_for_model(
        &req2,
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
    )
    .unwrap();
    let mut target2 = |job: &Json, cb: TokenCallback<'_>| worker.call(job, cb);
    let resp2 = session
        .complete_admitted(
            &admitted2,
            ApiProtocol::OpenAiResponses,
            b"resp_t2",
            &mut target2,
            &mut sink,
            None,
        )
        .unwrap();

    assert_eq!(worker.resets, 1);
    assert!(
        get(
            get(get(&resp2, "usage"), "input_tokens_details"),
            "cached_tokens"
        )
        .unsigned_integer()
        .unwrap()
            > 0
    );
    assert_eq!(get(&resp2, "status").string().unwrap(), b"completed");
    let out2 = get(&resp2, "output").array().unwrap();
    assert_eq!(out2.len(), 2);
    assert_eq!(
        get(&get(&out2[1], "content").array().unwrap()[0], "text")
            .string()
            .unwrap(),
        b"You are in /workspace."
    );
}

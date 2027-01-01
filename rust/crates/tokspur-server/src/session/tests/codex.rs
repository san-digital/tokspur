use super::*;
use crate::codex::SavedTools;
use crate::protocols::admit_responses_for_model;
use tokspur_json::parse_json;
use tokspur_text::chat::ModelChatRenderer;

fn body(summary: bool) -> String {
    let kind = if summary { "compaction" } else { "turn" };
    let tools = if summary {
        ""
    } else {
        r#"{"type":"function","name":"lookup"}"#
    };
    let tail = if summary {
        r#",{"type":"function_call","name":"lookup","arguments":"{}","call_id":"call_123"},
            {"type":"function_call_output","call_id":"call_123","output":"Leeds"},
            {"type":"message","role":"user","content":"Summarise."}"#
    } else {
        ""
    };
    let details = format!(
        r#"{{"session_id":"s","thread_id":"s","turn_id":"t","window_id":"s:0","request_kind":"{kind}","compaction":{{"implementation":"responses","phase":"mid_turn"}}}}"#
    );
    let details = String::from_utf8(Json::from(details.as_str()).dump().unwrap()).unwrap();
    format!(
        r#"{{"model":"tokspur","stream":true,"prompt_cache_key":"s","tool_choice":"auto","parallel_tool_calls":false,
        "client_metadata":{{"originator":"codex_exec","thread_id":"s","session_id":"s","turn_id":"t","x-codex-window-id":"s:0","x-codex-turn-metadata":{details}}},
        "input":[{{"type":"message","role":"user","content":"Find the depot."}}{tail}],"tools":[{tools}]}}"#
    )
}

fn admit(input: &str) -> AdmittedChat {
    admit_responses_for_model(
        &parse_json(input.as_bytes()).unwrap(),
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        true,
    )
    .unwrap()
}

fn previous() -> ServeSession {
    with_call(&body(false), None, "lookup", Vec::new())
}

fn with_call(
    input: &str,
    namespace: Option<&str>,
    member: &str,
    reasoning: Vec<SavedReasoning>,
) -> ServeSession {
    let mut text = codec();
    text.render = Box::new(|v| {
        ModelChatRenderer::Qwen4
            .render(v)
            .map_err(|e| ServeError::Text(Box::new(e)))
    });
    text.encode = Box::new(|v| Ok(v.prompt.iter().map(|&b| u32::from(b) + 4).collect()));
    let before = admit(input);
    let call = CompletedToolCall {
        id: b"call_123".to_vec(),
        name: member.as_bytes().to_vec(),
        namespace: namespace.map(|n| n.as_bytes().to_vec()),
        arguments_object: Json::Object(Vec::new()),
        arguments_json: b"{}".to_vec(),
    };
    let mut session = ServeSession::new(
        text,
        SessionOptions {
            qwen4: true,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    let prompt = session
        .fill_saved_reasoning(&before.render, &reasoning)
        .unwrap()
        .unwrap_or_else(|| before.render.clone());
    session.committed = (session.codec.encode)(&(session.codec.render)(&prompt).unwrap()).unwrap();
    session.saved_reasoning = reasoning;
    session.saved_tools = SavedTools::capture(
        &before,
        &[call],
        session.committed.len(),
        session.saved_reasoning.len(),
    );
    session.committed.push(1);
    session
}

#[test]
fn codex_summary_preserves_the_answer_and_has_no_callable_tools() {
    let mut session = previous();
    let summary = admit(&body(true));
    let plain = summary.render.clone();
    let ids = session.summary_prompt(&summary, 65536).unwrap();
    assert!(ids.len() > session.committed.len());
    let text = ids.iter().map(|id| (id - 4) as u8).collect::<Vec<_>>();
    let prompt = std::str::from_utf8(&text).unwrap();
    assert!(
        prompt.contains("Summarise.\n\nThe tools listed above are unavailable during compaction.")
    );
    assert_eq!(
        session.summary_prompt(&summary, ids.len()),
        Some(ids.clone())
    );
    assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
    assert_eq!(summary.render, plain);
    assert!(summary.manifest.is_empty() && summary.names.is_empty() && summary.schemas.is_empty());
    session.invalidate();
    assert!(session.saved_tools.is_none());
}

#[test]
fn codex_summary_needs_the_same_turn_prefix_and_last_call() {
    let session = previous();
    let template = body(true);
    for (old, new) in [
        ("s:0", "s:1"),
        ("call_123", "call_456"),
        ("lookup", "search"),
        ("Find the depot.", "Find the town."),
        ("mid_turn", "post_turn"),
        (
            r#""tools":[]"#,
            r#""tools":[{"type":"function","name":"lookup"}]"#,
        ),
        (r#""prompt_cache_key":"s""#, r#""prompt_cache_key":"other""#),
        (r#""arguments":"{}""#, r#""arguments":"{ }""#),
        ("codex_exec", "other_client"),
        ("compaction", "turn"),
        (r#""stream":true"#, r#""stream":false"#),
    ] {
        let edited = template.replace(old, new);
        assert_ne!(edited, template);
        assert!(
            session.summary_prompt(&admit(&edited), 65536).is_none(),
            "{old}"
        );
    }
}

const CLIPPED: &str = r#"Chunk ID: a21de7\nWall time: 0.0000 seconds\nProcess exited with code 0\nOriginal token count: 2984\nOutput:\nWarning: truncated output (original token count: 2984)\nTotal output lines: 167\n\nstart...end"#;

#[test]
fn codex_summary_marks_missing_evidence_without_mutating_the_result_or_spending_answer_space() {
    let session = previous();
    let summary = admit(&body(true).replace("Leeds", CLIPPED));
    let original = summary.render.clone();
    let ids = session.summary_prompt(&summary, 65536).unwrap();
    let text = ids.iter().map(|id| (id - 4) as u8).collect::<Vec<_>>();
    let prompt = std::str::from_utf8(&text).unwrap();
    assert!(prompt.contains("start...end"));
    assert!(prompt.contains("read the omitted section directly"));
    assert!(session.summary_prompt(&summary, ids.len()).is_some());
    assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
    assert_eq!(summary.render, original);
    assert!(summary.names.is_empty() && summary.manifest.is_empty());
}

#[test]
fn codex_summary_ignores_quoted_warnings_and_inconsistent_counts() {
    let session = previous();
    for text in [
        body(true).replace("Summarise.", CLIPPED),
        body(true).replace("Leeds", &format!("Example: {CLIPPED}")),
        body(true).replace("Leeds", &CLIPPED.replacen("2984", "199", 1)),
        body(true).replace("Leeds", &CLIPPED.replace("2984", "many")),
        body(true).replace(
            "Leeds",
            "Warning: truncated output (original token count: 2984)",
        ),
    ] {
        let summary = admit(&text);
        let ids = session.summary_prompt(&summary, 65536).unwrap();
        let text = ids.iter().map(|id| (id - 4) as u8).collect::<Vec<_>>();
        assert!(
            !std::str::from_utf8(&text)
                .unwrap()
                .contains("read the omitted section directly")
        );
    }
}

#[test]
fn summary_checks_typed_calls_before_restoring_reasoning() {
    let prior = r#"{"role":"user","content":"Locate."},{"type":"function_call","name":"lookup","arguments":{"x":"true"},"call_id":"old"},{"type":"function_call_output","call_id":"old","output":"Leeds"},"#;
    let history = |summary| {
        body(summary)
            .replace(r#""input":["#, &format!(r#""input":[{prior}"#))
            .replace(
                r#"{"type":"function","name":"lookup"}"#,
                r#"{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}"#,
            )
    };
    let session = with_call(
        &history(false),
        None,
        "lookup",
        vec![saved_turn(0, b"earlier reasoning")],
    );
    let original = history(true);
    let prompt = session.summary_prompt(&admit(&original), 65536).unwrap();
    assert!(prompt.starts_with(&session.committed[..session.committed.len() - 1]));
    for changed in [
        original.replace(r#""x":"true""#, r#""x":true"#),
        original.replace(r#""old""#, r#""new""#),
        original.replace(
            r#""call_id":"old","output""#,
            r#""call_id":"old","status":"failed","output""#,
        ),
    ] {
        assert_ne!(changed, original);
        assert!(session.summary_prompt(&admit(&changed), 65536).is_none());
    }
}

#[test]
fn summary_and_read_reminder_need_completed_call_and_result() {
    let mut session = saved_read(CLIPPED);
    session.handoff = None;
    let saved = session.saved_tools.as_ref().unwrap();
    let raw = read_request(true, CLIPPED);
    for item in ["function_call", "function_call_output"] {
        for status in ["completed", "incomplete", "in_progress", "failed", ""] {
            let key = format!(r#""type":"{item}""#);
            let changed = raw.replace(&key, &format!(r#"{key},"status":"{status}""#));
            assert_ne!(changed, raw);
            let summary = admit(&changed);
            let complete = status == "completed";
            assert_eq!(
                session.summary_prompt(&summary, 65536).is_some(),
                complete,
                "{item} {status}"
            );
            assert_eq!(
                crate::codex::Handoff::capture(saved, &summary, REPORT.as_bytes()).is_some(),
                complete,
                "{item} {status}"
            );
        }
    }
}

#[test]
fn summary_restores_earlier_reasoning_alongside_declarations() {
    let user = r#"{"type":"message","role":"user","content":"Find the depot."}"#;
    let prior = r#"{"type":"message","role":"user","content":"Locate."},{"type":"message","role":"assistant","content":"Which depot?"}"#;
    let history = format!("{prior},{user}");
    let before = body(false).replace(user, &history);
    for reason in ["prior", "prior\n"] {
        let mut session = with_call(
            &before,
            None,
            "lookup",
            vec![saved_turn(0, reason.as_bytes())],
        );
        session
            .saved_reasoning
            .push(saved_turn(1, b"private call reasoning"));
        let encoded = String::from_utf8(Json::from(reason).dump().unwrap()).unwrap();
        let echoed = history.replace(
            r#"{"type":"message","role":"assistant""#,
            &format!(r#"{{"type":"reasoning","summary":[{{"type":"summary_text","text":{encoded}}}]}},{{"type":"message","role":"assistant""#),
        );
        for prior in [&history, &echoed] {
            let text = body(true).replace(user, prior).replace("Leeds", CLIPPED);
            let summary = admit(&text);
            let ids = session.summary_prompt(&summary, 65536).unwrap();
            assert!(ids.starts_with(&session.committed[..session.committed.len() - 1]));
            let prompt = String::from_utf8(ids.iter().map(|id| (id - 4) as u8).collect()).unwrap();
            assert!(prompt.contains("read the omitted section directly"));
            assert!(!prompt.contains("private call reasoning"));
            assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
            assert!(
                session
                    .summary_prompt(&admit(&text.replace("Which depot?", "When?")), 65536)
                    .is_none()
            );
        }
    }
}

#[test]
fn summary_reuses_an_earlier_answer_with_a_different_token_split() {
    let history = |summary| {
        body(summary)
            .replace(
                r#""input":["#,
                r#""input":[{"role":"user","content":"Earlier question."},{"role":"assistant","content":"Visible"},"#,
            )
            .replace("Leeds", CLIPPED)
    };
    let before = history(false);
    let mut session = with_call(&before, None, "lookup", Vec::new());
    // Give the Qwen4 renderer the same terminal and alternate spelling as the ordinary append tests.
    let mut text = respelling_codec();
    let render = session.codec.render;
    text.render = Box::new(move |request| {
        let mut chat = render(request)?;
        chat.prompt = String::from_utf8(chat.prompt)
            .unwrap()
            .replace("<|im_end|>", ";")
            .into_bytes();
        Ok(chat)
    });
    session.codec = text;
    let prompt = (session.codec.render)(&admit(&before).render).unwrap();
    let mut committed = (session.codec.encode)(&prompt).unwrap();
    let start = prompt
        .prompt
        .windows(7)
        .position(|w| w == b"Visible")
        .unwrap();
    committed.splice(start..start + 2, [MERGED]);
    session.saved_tools.as_mut().unwrap().prompt_len = committed.len();
    session.committed = committed;
    let input = history(true);
    let summary = admit(&input);
    let ids = session.summary_prompt(&summary, 65536).unwrap();
    assert!(ids.starts_with(&session.committed));
    let rendered = String::from_utf8((session.codec.decode)(&ids).unwrap()).unwrap();
    assert!(rendered.contains("read the omitted section directly"));
    assert!(rendered.contains("unavailable during compaction"));
    assert!(session.summary_prompt(&summary, ids.len()).is_some());
    assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
    for (old, new) in [
        ("Visible", "Visibly"),
        ("Find the depot.", "Find the town."),
    ] {
        assert!(
            session
                .summary_prompt(&admit(&input.replace(old, new)), 65536)
                .is_none()
        );
    }
    session.committed.clear();
    assert!(session.summary_prompt(&summary, 65536).is_none());
}

#[test]
fn summary_keeps_multipart_instructions() {
    let session = previous();
    let input = body(true).replace("Leeds", CLIPPED);
    let reference = session.summary_prompt(&admit(&input), 65536).unwrap();
    for parts in [
        r#"[{"type":"input_text","text":"Summarise"},{"type":"input_text","text":"."}]"#,
        r#"[{"type":"input_text","text":"Summarise."},{"type":"input_text","text":""}]"#,
    ] {
        let summary = admit(&input.replace(r#""Summarise.""#, parts));
        let plain = summary.render.clone();
        assert!(
            session
                .summary_prompt(&summary, reference.len())
                .is_some_and(|ids| ids == reference)
        );
        assert!(
            session
                .summary_prompt(&summary, reference.len() - 1)
                .is_none()
        );
        assert_eq!(summary.render, plain);
        assert!(
            summary.names.is_empty() && summary.manifest.is_empty() && summary.schemas.is_empty()
        );
    }
}

#[test]
fn summary_requires_the_original_namespace_and_member() {
    let tool = r#"{"type":"function","name":"lookup"}"#;
    let wrapped = r#"{"type":"namespace","name":"mcp__probe","tools":[{"type":"function","function":{"name":"lookup"}}]}"#;
    let named = with_call(
        &body(false).replace(tool, wrapped),
        Some("mcp__probe"),
        "lookup",
        Vec::new(),
    );
    let direct = with_call(
        &body(false).replace("lookup", "mcp__probe__lookup"),
        None,
        "mcp__probe__lookup",
        Vec::new(),
    );
    for (identity, expected_named, expected_direct) in [
        (r#""namespace":"mcp__probe","name":"lookup""#, true, false),
        (r#""namespace":"mcp","name":"probe__lookup""#, false, false),
        (r#""name":"mcp__probe__lookup""#, false, true),
        (
            r#""namespace":null,"name":"mcp__probe__lookup""#,
            false,
            true,
        ),
    ] {
        let summary = admit(&body(true).replace(r#""name":"lookup""#, identity));
        assert_eq!(
            named.summary_prompt(&summary, 65536).is_some(),
            expected_named
        );
        assert_eq!(
            direct.summary_prompt(&summary, 65536).is_some(),
            expected_direct
        );
    }
}

const REPORT: &str = "Ran `cat stock.txt`. The north depot is listed first.";

fn read_request(summary: bool, result: &str) -> String {
    body(summary)
        .replace("lookup", "exec_command")
        .replace(
            r#"{"type":"function","name":"exec_command"}"#,
            r#"{"type":"function","name":"exec_command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}"#,
        )
        .replace("Find the depot.", "Run `cat stock.txt` and find the depot.")
        .replace(
            r#""arguments":"{}""#,
            r#""arguments":"{\"cmd\":\"cat stock.txt\"}""#,
        )
        .replace("Leeds", result)
}

fn continuation(summary: bool) -> String {
    let text = format!("{}{REPORT}", crate::codex::HANDOFF_PREFIX).replace('\n', r#"\n"#);
    read_request(summary, CLIPPED)
        .replace("s:0", "s:1")
        .replace(
            r#"find the depot."}"#,
            &format!(r#"find the depot."}},{{"type":"message","role":"user","content":"{text}"}}"#),
        )
}

fn shell_call() -> CompletedToolCall {
    command_call("cat stock.txt")
}

fn command_call(cmd: &str) -> CompletedToolCall {
    let args = Json::new_object([("cmd", Json::from(cmd))]);
    CompletedToolCall {
        id: b"call_123".to_vec(),
        name: b"exec_command".to_vec(),
        namespace: None,
        arguments_json: args.dump().unwrap(),
        arguments_object: args,
    }
}

fn saved_read(result: &str) -> ServeSession {
    saved_read_with(result, std::convert::identity)
}

fn saved_read_with(result: &str, edit: impl Fn(String) -> String) -> ServeSession {
    saved_read_command(result, "cat stock.txt", edit)
}

fn saved_read_command(
    result: &str,
    command: &str,
    edit: impl Fn(String) -> String,
) -> ServeSession {
    let mut session = previous();
    let before = admit(&edit(read_request(false, result)));
    let summary = admit(&edit(read_request(true, result)));
    session.committed =
        (session.codec.encode)(&(session.codec.render)(&before.render).unwrap()).unwrap();
    let saved = SavedTools::capture(
        &before,
        &[command_call(command)],
        session.committed.len(),
        0,
    )
    .unwrap();
    session.saved_tools = Some(saved);
    assert!(session.summary_prompt(&summary, 65536).is_some());
    session.handoff = crate::codex::Handoff::capture(
        session.saved_tools.as_ref().unwrap(),
        &summary,
        REPORT.replace("cat stock.txt", command).as_bytes(),
    );
    session
}

#[test]
fn codex_handoff_marks_only_the_verified_summary_and_keeps_the_answer_budget() {
    let mut session = saved_read(CLIPPED);
    let body = continuation(false);
    let resumed = admit(&body);
    let original = resumed.render.clone();
    let (render, ids) = session.handoff_prompt(&resumed, 65536).unwrap();
    let messages = render.find("messages").unwrap().unwrap().array().unwrap();
    assert_eq!(messages.len(), 2);
    let text = std::str::from_utf8(
        messages[1]
            .find("content")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
    )
    .unwrap();
    assert!(text.contains("The requested command has already finished"));
    assert!(!text.contains("start...end"));
    assert_eq!(resumed.render, original);
    assert!(session.handoff_prompt(&resumed, ids.len()).is_some());
    assert!(session.handoff_prompt(&resumed, ids.len() - 1).is_none());
    for (old, new) in [
        ("s:1", "s:0"),
        ("s:1", "s:2"),
        ("find the depot", "find a depot"),
        ("north depot", "east depot"),
        ("a summary of its thinking", "a copy of its thinking"),
        ("exec_command", "other_tool"),
        (
            r#"}],"tools""#,
            r#"},{"type":"message","role":"user","content":"Read it again."}],"tools""#,
        ),
    ] {
        let edited = body.replace(old, new);
        assert_ne!(body, edited);
        assert!(
            session.handoff_prompt(&admit(&edited), 65536).is_none(),
            "{old}"
        );
    }
    session.invalidate();
    assert!(session.handoff_prompt(&resumed, 65536).is_none());
}

#[test]
fn handoff_checks_retained_tool_records_before_and_after_another_call() {
    let with_history = |s: String| {
        s.replace(
            r#""input":["#,
            r#""input":[{"role":"user","content":"Check."},
                {"type":"function_call","name":"exec_command","arguments":{"cmd":"pwd"},"call_id":"old","status":"completed"},
                {"type":"function_call_output","call_id":"old","output":"ok","status":"completed"},"#,
        )
    };
    let session = saved_read_with(CLIPPED, with_history);
    let resumed = with_history(continuation(false));
    let another = resumed.replace(
        r#"}],"tools""#,
        r#"},{"type":"function_call","name":"exec_command","arguments":{"cmd":"pwd"},"call_id":"new"},
           {"type":"function_call_output","call_id":"new","output":"/tmp"}],"tools""#,
    );
    assert_ne!(another, resumed);
    for request in [resumed, another] {
        let original = admit(&request);
        assert!(session.handoff_prompt(&original, 65536).is_some());
        for changed in [
            request.replace(
                r#""old","status":"completed""#,
                r#""old","status":"incomplete""#,
            ),
            request.replace(r#""ok","status":"completed""#, r#""ok","status":"failed""#),
            request.replace(
                r#""arguments":{"cmd":"pwd"},"call_id":"old""#,
                r#""arguments":"{\"cmd\":\"pwd\"}","call_id":"old""#,
            ),
        ] {
            assert_ne!(changed, request);
            let edited = admit(&changed);
            assert_eq!(original.render, edited.render);
            assert!(session.handoff_prompt(&edited, 65536).is_none());
        }
    }
}

#[test]
fn codex_handoff_requires_the_same_tool_mapping() {
    let named =
        r#"{"type":"namespace","name":"mcp__probe","tools":[{"type":"function","name":"lookup"}]}"#;
    let alias =
        r#"{"type":"namespace","name":"mcp","tools":[{"type":"function","name":"probe__lookup"}]}"#;
    let direct = r#"{"type":"function","name":"mcp__probe__lookup"}"#;
    let add = |body: String, tool: &str| {
        body.replace(
            r#""tools":[{"type":"function""#,
            &format!(r#""tools":[{tool},{{"type":"function""#),
        )
    };
    let session = saved_read_with(CLIPPED, |s| add(s, named));
    let original = admit(&add(continuation(false), named));
    assert!(session.handoff_prompt(&original, 65536).is_some());
    for changed in [alias, direct] {
        let resumed = admit(&add(continuation(false), changed));
        assert_eq!(original.render, resumed.render);
        assert!(session.handoff_prompt(&resumed, 65536).is_none());
    }
}

#[test]
fn codex_handoff_matches_text_across_part_boundaries() {
    let task = |s: String| {
        let parts = r#"[{"type":"input_text","text":"Run `cat sto"},{"type":"input_text","text":"ck.txt` and find the depot."}]"#;
        s.replace(r#""Run `cat stock.txt` and find the depot.""#, parts)
    };
    let report = |s: String| {
        s.replace(
            r#""Another language"#,
            r#"[{"type":"input_text","text":"Another "},{"type":"input_text","text":"language"#,
        )
        .replace(
            r#"listed first.""#,
            r#"listed first."},{"type":"input_text","text":""}]"#,
        )
    };
    let mut session = saved_read_with(CLIPPED, task);
    let (_, plain) = session
        .handoff_prompt(&admit(&continuation(false)), 65536)
        .unwrap();
    let resumed = admit(&report(task(continuation(false))));
    let original = resumed.render.clone();
    let (_, multipart) = session.handoff_prompt(&resumed, plain.len()).unwrap();
    assert_eq!(multipart, plain);
    assert_eq!(resumed.render, original);
    assert!(session.handoff_prompt(&resumed, plain.len() - 1).is_none());
    let edited = report(continuation(false)).replace("north depot", "south depot");
    assert!(session.handoff_prompt(&admit(&edited), 65536).is_none());

    session.saved_tools = SavedTools::capture(&resumed, &[shell_call()], plain.len(), 0);
    session.committed = plain;
    let summary = admit(&report(task(continuation(true))));
    assert!(
        session
            .summary_prompt(&summary, 65536)
            .unwrap()
            .starts_with(&session.committed)
    );
    assert!(
        crate::codex::Handoff::capture(
            session.saved_tools.as_ref().unwrap(),
            &summary,
            REPORT.as_bytes()
        )
        .is_some()
    );
}

#[test]
fn codex_handoff_survives_a_refusal_before_prefill() {
    let mut session = saved_read(CLIPPED);
    let resumed = admit(&continuation(false));
    session.reusable = true;
    session.sampling = resumed.sampling.dump().unwrap();
    let (_, expected) = session.handoff_prompt(&resumed, 65536).unwrap();
    let too_long = admit(&body(false).replace(
        "Find the depot.",
        &"x".repeat(session.context_length as usize),
    ));
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut || false,
        new_seed: &mut || 42,
        prefix_trace: None,
    };
    let refused = session.complete_admitted(
        &too_long,
        ApiProtocol::OpenAiResponses,
        b"too-long",
        &mut |_, _| panic!("worker started"),
        &mut sink,
        None,
    );
    assert!(
        matches!(refused, Err(ServeError::Admission(AdmissionError::Refused(reason))) if reason.contains("no generation space"))
    );
    assert_eq!(session.handoff_prompt(&resumed, 65536).unwrap().1, expected);
}

#[test]
fn codex_handoff_preserves_the_next_compaction_prefix() {
    let mut session = saved_read(CLIPPED);
    let resumed = admit(&continuation(false));
    let (_, ids) = session.handoff_prompt(&resumed, 65536).unwrap();
    session.saved_tools = SavedTools::capture(&resumed, &[shell_call()], ids.len(), 0);
    session.committed = ids;
    let summary = admit(&continuation(true));
    let next = session.summary_prompt(&summary, 65536).unwrap();
    assert!(next.starts_with(&session.committed));
    session.handoff = crate::codex::Handoff::capture(
        session.saved_tools.as_ref().unwrap(),
        &summary,
        REPORT.as_bytes(),
    );
    let next_turn = admit(&continuation(false).replace("s:1", "s:2"));
    assert!(session.handoff_prompt(&next_turn, 65536).is_some());
}

#[test]
fn codex_handoff_requires_success_and_accepts_complete_output() {
    let empty = r#"Chunk ID: a21de7\nWall time: 0.0000 seconds\nProcess exited with code 0\nOriginal token count: 0\nOutput:\n"#;
    assert!(saved_read(empty).handoff.is_some());
    for invalid in [
        empty.replace("count: 0", "count: 1"),
        format!("{empty}Warning: truncated output"),
        format!("{empty}Warning: truncated output (original token count: 1)"),
        CLIPPED.replace("code 0", "code 1"),
        CLIPPED.replacen("2984", "23", 1),
        String::from("unmarked"),
    ] {
        assert!(saved_read(&invalid).handoff.is_none());
    }
    let full = CLIPPED.replace(
        r#"Warning: truncated output (original token count: 2984)\n"#,
        "",
    );
    let session = saved_read(&full);
    let (_, ids) = session
        .handoff_prompt(&admit(&continuation(false)), 65536)
        .unwrap();
    let bytes = ids.iter().map(|id| (id - 4) as u8).collect::<Vec<_>>();
    let prompt = std::str::from_utf8(&bytes).unwrap();
    assert!(prompt.contains("unchanged inputs"));
    assert!(!prompt.contains("truncated"));
}

#[test]
fn codex_handoff_ignores_ambiguous_commands_and_changed_inputs() {
    let session = saved_read(CLIPPED);
    let summary = admit(&read_request(true, CLIPPED));
    let prior = session.saved_tools.as_ref().unwrap();
    for text in ["Read an inventory.", "Run `cat stock.txt.bak`."] {
        assert!(crate::codex::Handoff::capture(prior, &summary, text.as_bytes()).is_none());
    }
    for cmd in [
        "cat",
        "cat --",
        "cat -",
        "cat -n",
        "cat -- -",
        "head -n 5",
        "head -n 5 -",
        "head -c 10",
        "head --lines 5",
        "tail -qn 5",
        "tail -b 2",
        "tail -n 5",
        "tail -n -5",
        "tail --bytes 12",
        "head -n nope stock.txt",
        "wc --unknown stock.txt",
        "cat x | tee y",
        "cat x && echo ok",
        "touch stock.txt",
        "cat $(ls)",
    ] {
        let input = admit(&read_request(false, CLIPPED).replace("cat stock.txt", cmd));
        let request = admit(&read_request(true, CLIPPED).replace("cat stock.txt", cmd));
        let saved = SavedTools::capture(&input, &[command_call(cmd)], 17, 0).unwrap();
        let report = REPORT.replace("cat stock.txt", cmd);
        assert!(crate::codex::Handoff::capture(&saved, &request, report.as_bytes()).is_none());
    }
    let resumed = continuation(false);
    for edited in [
        resumed.replace("s:1", "t:1"),
        resumed
            .replace(r#""turn_id":"t""#, r#""turn_id":"other""#)
            .replace(r#"\"turn_id\":\"t\""#, r#"\"turn_id\":\"other\""#),
        resumed.replace(
            r#""model":"tokspur""#,
            r#""model":"tokspur","reasoning":{"effort":"high"}"#,
        ),
    ] {
        assert_ne!(edited, resumed);
        assert!(session.handoff_prompt(&admit(&edited), 65536).is_none());
    }
}

#[test]
fn codex_handoff_follows_the_read_across_an_unrelated_call_until_the_quote_disappears() {
    let mut session = saved_read(CLIPPED);
    let resumed = admit(&continuation(false));
    let (_, ids) = session.handoff_prompt(&resumed, 65536).unwrap();
    let mut call = shell_call();
    call.arguments_json = br#"{"cmd":"pwd"}"#.to_vec();
    call.arguments_object = parse_json(&call.arguments_json).unwrap();
    session.saved_tools = SavedTools::capture(&resumed, &[call], ids.len(), 0);
    session.committed = ids;
    let summary =
        admit(&continuation(true).replace(r#"\"cmd\":\"cat stock.txt\""#, r#"\"cmd\":\"pwd\""#));
    assert!(session.summary_prompt(&summary, 65536).is_some());
    let prior = session.handoff.as_ref().unwrap();
    let saved = session.saved_tools.as_ref().unwrap();
    assert!(prior.advance(saved, &summary, b"Work complete.").is_none());
    let changed = admit(&continuation(true).replace("north depot", "west depot"));
    assert!(prior.advance(saved, &changed, REPORT.as_bytes()).is_none());
    let report = "Read `cat stock.txt` and checked the directory.";
    session.handoff = prior.advance(saved, &summary, report.as_bytes());
    let next = continuation(false).replace("s:1", "s:2");
    assert!(session.handoff_prompt(&admit(&next), 65536).is_none());
    assert!(
        session
            .handoff_prompt(&admit(&next.replace(REPORT, report)), 65536)
            .is_some()
    );
}

#[test]
fn codex_handoff_does_not_carry_success_past_a_failed_retry() {
    for cmd in [
        "cat stock.txt",
        "cat  stock.txt",
        " cat stock.txt ",
        "cat ./stock.txt",
        "cat -- stock.txt",
        "cat -- ././stock.txt",
        "cat stock.txt | wc",
        "cat 'stock.txt'",
        "cat STOCK.TXT",
        "tail -n 5 ./stock.txt",
        "head --unknown stock.txt",
        "cat dir/../stock.txt",
        "cat stock.txt/",
        "cat orders.txt stock.txt",
    ] {
        check_failed_retry("cat stock.txt", cmd);
    }
}

#[test]
fn a_failed_read_of_either_file_supersedes_the_pair() {
    for cmd in [
        "cat cartons.py orders.txt",
        "cat orders.txt",
        "cat cartons.py",
        "cat -- ./orders.txt",
    ] {
        check_failed_retry("cat orders.txt cartons.py", cmd);
    }
}

#[test]
fn a_dashed_path_after_an_operand_is_still_a_file() {
    for cmd in [
        "cat normal.txt -hidden.txt",
        "head -n 5 normal.txt -hidden.txt",
        "tail -c8 normal.txt -hidden.txt",
        "wc -l normal.txt -hidden.txt",
    ] {
        check_failed_retry("cat -- -hidden.txt", cmd);
        check_failed_retry(cmd, "cat -- -hidden.txt");
    }
}

#[test]
fn counts_are_options_for_head_and_tail_but_paths_for_cat() {
    check_failed_retry("cat -n 5", "cat 5");
    check_failed_retry("cat 5", "cat -n 5");
    for cmd in [
        "head -n 5 stock.txt",
        "head -5 stock.txt",
        "tail -qn 5 stock.txt",
        "tail --lines 5 stock.txt",
    ] {
        check_failed_retry(cmd, "cat stock.txt");
    }
}

fn check_failed_retry(command: &str, cmd: &str) {
    let initial = |s: String| s.replace("cat stock.txt", command);
    let report = initial(REPORT.to_owned());
    let mut session = saved_read_command(CLIPPED, command, initial);
    let resumed = admit(&initial(continuation(false)));
    let (_, ids) = session.handoff_prompt(&resumed, 65536).unwrap();
    session.saved_tools = SavedTools::capture(&resumed, &[command_call(cmd)], ids.len(), 0);
    session.committed = ids;
    let saved = session.saved_tools.as_ref().unwrap();
    let argument = r#"\"cmd\":\"cat stock.txt\""#;
    let replacement = format!(r#"\"cmd\":\"{cmd}\""#);
    let failed = continuation(true)
        .replace("`cat stock.txt`", &format!("`{command}`"))
        .replace("code 0", "code 1")
        .replace(argument, &replacement);
    let retry = initial(continuation(false)).replace(
        r#"}],"tools""#,
        r#"},{"type":"function_call","name":"exec_command","arguments":"{\"cmd\":\"cat stock.txt\"}","call_id":"call_123"},
           {"type":"function_call_output","call_id":"call_123","output":"file missing"}],"tools""#,
    );
    for other in [
        "cat other.txt",
        "cat stock.txt.bak",
        "head -n 5 unrelated.txt",
    ] {
        let different = retry.replace(argument, &format!(r#"\"cmd\":\"{other}\""#));
        assert!(session.handoff_prompt(&admit(&different), 65536).is_some());
    }
    let retry = retry.replace(argument, &replacement);
    assert!(session.handoff_prompt(&admit(&retry), 65536).is_none());
    let summary = admit(&failed);
    let ids = session.summary_prompt(&summary, 65536).unwrap();
    let prompt = String::from_utf8(ids.iter().map(|id| (id - 4) as u8).collect()).unwrap();
    assert!(prompt.contains("code 1"));
    assert!(prompt.contains("read the omitted section directly"));
    assert!(!prompt.contains("The requested command has already finished"));
    assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
    let prior = session.handoff.as_ref().unwrap();
    assert!(prior.advance(saved, &summary, report.as_bytes()).is_none());
    assert!(crate::codex::Handoff::capture(saved, &summary, report.as_bytes()).is_none());
    let later = failed.replace(
        r#"{"type":"message","role":"user","content":"Summarise."}"#,
        r#"{"type":"function_call","name":"exec_command","arguments":"{\"cmd\":\"pwd\"}","call_id":"call_456"},
            {"type":"function_call_output","call_id":"call_456","output":"/tmp"},
            {"type":"message","role":"user","content":"Summarise."}"#,
    );
    assert_ne!(later, failed);
    let mut call = shell_call();
    call.id = b"call_456".to_vec();
    call.arguments_json = br#"{"cmd":"pwd"}"#.to_vec();
    call.arguments_object = parse_json(&call.arguments_json).unwrap();
    let saved = SavedTools::capture(&resumed, &[call], session.committed.len(), 0).unwrap();
    let after_pwd = admit(&later);
    assert!(
        prior
            .advance(&saved, &after_pwd, report.as_bytes())
            .is_none()
    );
    assert!(crate::codex::Handoff::capture(&saved, &after_pwd, report.as_bytes()).is_none());

    let retry = later.replace(
        r#"{"type":"message","role":"user","content":"Summarise."}"#,
        &format!(r#"{{"type":"function_call","name":"exec_command","arguments":"{{\"cmd\":\"cat stock.txt\"}}","call_id":"call_789"}},
            {{"type":"function_call_output","call_id":"call_789","output":"{CLIPPED}"}},
            {{"type":"message","role":"user","content":"Summarise."}}"#),
    );
    let mut call = shell_call();
    call.id = b"call_789".to_vec();
    let saved = SavedTools::capture(&resumed, &[call], session.committed.len(), 0).unwrap();
    let retry = admit(&retry);
    assert!(prior.advance(&saved, &retry, report.as_bytes()).is_none());
    assert!(crate::codex::Handoff::capture(&saved, &retry, report.as_bytes()).is_none());
}

#[test]
fn codex_handoff_keeps_earlier_reasoning_on_the_next_summary() {
    let mut session = saved_read(CLIPPED);
    let with_assistant = |summary| {
        admit(&continuation(summary).replace(
            r#"listed first."}"#,
            r#"listed first."},{"type":"function_call","name":"exec_command","call_id":"call_abc","arguments":"{\"cmd\":\"pwd\"}"},{"type":"function_call_output","call_id":"call_abc","output":"/tmp"}"#,
        ))
    };
    let before = with_assistant(false);
    let (render, plain) = session.handoff_prompt(&before, 65536).unwrap();
    session.saved_reasoning = vec![saved_turn(0, b"earlier\n")];
    let filled = session
        .fill_saved_reasoning(&render, &session.saved_reasoning)
        .unwrap()
        .unwrap();
    session.committed = (session.codec.encode)(&(session.codec.render)(&filled).unwrap()).unwrap();
    assert_ne!(plain, session.committed);
    session.saved_tools = SavedTools::capture(
        &before,
        &[shell_call()],
        session.committed.len(),
        session.saved_reasoning.len(),
    );
    session
        .saved_reasoning
        .push(saved_turn(1, b"new reasoning"));
    let summary = with_assistant(true);
    let ids = session.summary_prompt(&summary, 65536).unwrap();
    assert!(ids.starts_with(&session.committed));
    let prompt = String::from_utf8(ids.iter().map(|id| (id - 4) as u8).collect()).unwrap();
    assert!(prompt.contains("unchanged inputs"));
    assert!(!prompt.contains("new reasoning"));
    assert!(session.summary_prompt(&summary, ids.len() - 1).is_none());
}

mod discovery;

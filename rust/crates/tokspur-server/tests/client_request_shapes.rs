//! Request shapes recorded from Codex 0.180 (as shipped in ChatGPT.app) and Claude Code 2.1.355 on 24 December 2026, reduced to synthetic bodies. Each client's first request was refused before this suite existed: Codex for `client_metadata` and a `namespace` tool (how it sends each MCP server), Claude Code for a tool property with no `type`, a `defer_loading` tool and a `system` message after the first user turn. Later requests added `tool_reference` blocks (what its tool search returns) and `allOf` in tool schemas. On 26 December Codex was recorded compacting a session, which it does with an empty tool list.

// Test code: helpers outside #[test] functions unwrap as the tests do.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Instant;
use tokspur_json::{Json, parse_json};

use tokspur_server::admission::{
    AdmissionError, AdmissionNotes, AdmittedChat, ToolArgValidation, ToolEnumValidation,
    admit_chat, validate_tool_value,
};
use tokspur_server::protocols::{
    CompletedToolCall, ResponsesStreamEmitter, admit_messages_for_model, admit_responses_for_model,
    build_responses_response,
};
use tokspur_server::request_timing::{Outcome, PhaseStamps, RequestTiming};
use tokspur_text::chat::{ChatRenderer, ChatStrings, qwen4};
use tokspur_text::response::ParameterType;

fn parse(text: &str) -> Json {
    parse_json(text.as_bytes()).unwrap()
}

fn responses(body: &str, qwen4: bool) -> Result<AdmittedChat, AdmissionError> {
    admit_responses_for_model(
        &parse(body),
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        qwen4,
    )
}

fn messages(body: &str, qwen4: bool) -> Result<AdmittedChat, AdmissionError> {
    admit_messages_for_model(
        &parse(body),
        b"tokspur",
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        qwen4,
        false,
    )
}

fn refusal(result: Result<AdmittedChat, AdmissionError>) -> String {
    match result {
        Ok(_) => panic!("request was admitted"),
        Err(error) => error.diagnostic_message(),
    }
}

fn dump(value: &Json) -> String {
    String::from_utf8(value.dump().unwrap()).unwrap()
}

fn names(chat: &AdmittedChat) -> Vec<&str> {
    chat.names
        .iter()
        .map(|name| std::str::from_utf8(name).unwrap())
        .collect()
}

/// The canonical messages inside an admitted render request, one dump per message.
fn rendered_messages(chat: &AdmittedChat) -> Vec<String> {
    chat.render
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap()
        .iter()
        .map(dump)
        .collect()
}

fn position(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap_or_else(|| panic!("{:?} not rendered", String::from_utf8_lossy(needle)))
}

/// Stand-in template strings, as `tokspur-text/tests/chat.rs` uses.
fn flash_next_renderer() -> ChatRenderer {
    ChatRenderer::new(ChatStrings {
        reasoning_xhigh: b"XHIGH".to_vec(),
        reasoning_low: b"LOW".to_vec(),
        tools_header: b"# Tools\n\n<tools>".to_vec(),
        tool_instructions: b"\n\nINSTRUCTIONS".to_vec(),
    })
    .unwrap()
}

#[test]
fn executor_history_preserves_types_for_mismatched_or_unknown_parameters() {
    let input = r#"{"model":"tokspur","max_tokens":64,"tools":[{"name":"lookup","input_schema":{"type":"object","properties":{"flag":{"type":"boolean"},"text":{"type":"string"}}}}],"messages":[
        {"role":"user","content":"Check"},
        {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":{"flag":"true","extra":"42","text":"true","city":"London"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}
    ]}"#;
    for qwen in [false, true] {
        let chat = admit_messages_for_model(
            &parse(input),
            b"tokspur",
            ToolEnumValidation::Strict,
            ToolArgValidation::Executor,
            65_536,
            qwen,
            false,
        )
        .unwrap();
        let prompt = if qwen {
            qwen4::render(&chat.render)
        } else {
            flash_next_renderer().render(&chat.render)
        }
        .unwrap()
        .prompt;
        let text = String::from_utf8(prompt).unwrap();
        for (name, value) in [
            ("flag", r#""true""#),
            ("extra", r#""42""#),
            ("text", "true"),
            ("city", "London"),
        ] {
            assert!(text.contains(&format!("<parameter={name}>\n{value}\n</parameter>")));
        }
    }
}

#[test]
fn replay_distinguishes_json_values_from_strings_in_both_templates() {
    let schema = r#"{"type":"object","properties":{"value":{},"choice":{"anyOf":[{"type":"number"},{"type":"string"}]},"text":{"type":"string"}}}"#;
    let messages_body = r#"{"model":"tokspur","max_tokens":64,"tools":[{"name":"lookup","input_schema":SCHEMA}],"messages":[
        {"role":"user","content":"Check"},
        {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":ARGS}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}
    ]}"#;
    let responses_body = r#"{"model":"tokspur","tools":[{"type":"function","name":"lookup","parameters":SCHEMA}],"input":[
        {"role":"user","content":"Check"},
        {"type":"function_call","name":"lookup","call_id":"a","arguments":ARGS},
        {"type":"function_call_output","call_id":"a","output":"ok"}
    ]}"#;
    for (value, rendered) in [
        ("true", "true"),
        (r#""true""#, r#""true""#),
        (r#""null""#, r#""null""#),
        (r#""[]""#, r#""[]""#),
        (r#"" {} ""#, r#"" {} ""#),
        (r#""\"true\"""#, r#""\"true\"""#),
        (r#""London""#, "London"),
    ] {
        let args = format!(r#"{{"value":{value},"choice":"42","text":"true"}}"#);
        let msg = messages_body
            .replace("SCHEMA", schema)
            .replace("ARGS", &args);
        let resp = responses_body
            .replace("SCHEMA", schema)
            .replace("ARGS", &dump(&Json::from(args.as_str())));
        for qwen in [false, true] {
            for chat in [
                messages(&msg, qwen).unwrap(),
                responses(&resp, qwen).unwrap(),
                responses(&resp.replacen('{', r#"{"tool_choice":"none","#, 1), qwen).unwrap(),
            ] {
                let output = if qwen {
                    qwen4::render(&chat.render)
                } else {
                    flash_next_renderer().render(&chat.render)
                }
                .unwrap();
                let prompt = String::from_utf8(output.prompt).unwrap();
                for (key, expected) in
                    [("value", rendered), ("choice", r#""42""#), ("text", "true")]
                {
                    assert!(
                        prompt.contains(&format!("<parameter={key}>\n{expected}\n</parameter>")),
                        "{prompt}"
                    );
                }
            }
        }
    }
}

const EXEC_TOOL: &str = r#"{"type":"function","name":"exec_command","description":"Run a command.","strict":false,"parameters":{"type":"object","properties":{"cmd":{"type":"string","description":"Shell command to execute."}},"required":["cmd"],"additionalProperties":false}}"#;
const NAMESPACE_TOOL: &str = r#"{"type":"namespace","name":"message_user","description":"Ask the user questions.","tools":[{"type":"function","name":"request_user_input","description":"Ask one to three short questions.","strict":false,"parameters":{"type":"object","properties":{},"additionalProperties":false}}]}"#;
const CLIENT_METADATA: &str = r#"{"originator":"codex_exec","thread_id":"01a2a97a-25f7-7fa0-acc3-f63426b3cb83","turn_id":"01a2a97a-2641-7bd2-ac7e-03d0c069e8fd","x-codex-turn-metadata":"{\"sandbox_mode\":\"read-only\"}"}"#;
const CODEX_FIRST_INPUT: &str = r#"{"type":"message","role":"developer","id":"msg_1","content":[{"type":"input_text","text":"You are a coding agent."}]},
    {"type":"message","role":"developer","id":"msg_2","content":[{"type":"input_text","text":"Skills."},{"type":"input_text","text":"Plugins."}]},
    {"type":"message","role":"user","id":"msg_3","content":[{"type":"input_text","text":"<environment_context>cwd</environment_context>"}]},
    {"type":"message","role":"user","id":"msg_4","content":[{"type":"input_text","text":"Reply with the single word ok."}]}"#;
const CODEX_SECOND_INPUT: &str = r#",
    {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"I will look at the folder first."}],"content":null,"encrypted_content":null},
    {"type":"function_call","status":"completed","id":"fc_1_0","name":"exec_command","arguments":"{\"cmd\": \"echo probe\"}","call_id":"call_1_0"},
    {"type":"function_call_output","id":"fco_1","call_id":"call_1_0","output":"Process exited with code 0\nOutput:\nprobe\n"}"#;

/// A Codex request: `input` items, the tool list, and extra top-level members (each starting with a comma).
fn codex(input: &str, tools: &str, extra: &str) -> String {
    format!(
        r#"{{"model":"tokspur","stream":true,"input":[{input}],"tools":[{tools}],"tool_choice":"auto","parallel_tool_calls":true,"reasoning":{{"effort":"low","summary":"auto"}},"store":false,"include":["reasoning.encrypted_content"],"prompt_cache_key":"01a2a97a-25f7-7fa0-acc3-f63426b3cb83"{extra}}}"#
    )
}

fn codex_as_sent(input: &str) -> String {
    codex(
        input,
        &format!("{EXEC_TOOL},{NAMESPACE_TOOL}"),
        &format!(r#","client_metadata":{CLIENT_METADATA}"#),
    )
}

#[test]
fn codex_first_request_is_admitted_as_sent() {
    for qwen4 in [true, false] {
        let chat = responses(&codex_as_sent(CODEX_FIRST_INPUT), qwen4).unwrap();
        assert_eq!(
            names(&chat),
            ["exec_command", "message_user__request_user_input"]
        );
        assert!(chat.stream && chat.thinking);
        // Codex sends neither an output limit nor a temperature.
        assert_eq!(chat.maximum_tokens, 8192);
        assert!(dump(&chat.sampling).contains(r#""temperature":0"#));
    }
}

#[test]
fn client_metadata_leaves_the_render_request_unchanged() {
    let tools = format!("{EXEC_TOOL},{NAMESPACE_TOOL}");
    for qwen4 in [true, false] {
        let as_sent = responses(&codex_as_sent(CODEX_FIRST_INPUT), qwen4).unwrap();
        let without = responses(&codex(CODEX_FIRST_INPUT, &tools, ""), qwen4).unwrap();
        assert_eq!(dump(&as_sent.render), dump(&without.render));
        assert_eq!(as_sent.names, without.names);
    }
}

const MCP_NAMESPACE: &str = r#"{"type":"namespace","name":"mcp__probe","description":"Tools in the mcp__probe namespace.","tools":[{"type":"function","name":"echo","description":"Echo text back.","strict":false,"parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}}]}"#;
const MCP_CALL: &str = r#",
    {"type":"function_call","status":"completed","id":"fc_2_0","name":"echo","namespace":"mcp__probe","arguments":"{\"text\": \"hello\"}","call_id":"call_2_0"},
    {"type":"function_call_output","id":"fco_2","call_id":"call_2_0","output":[{"type":"input_text","text":"Wall time: 0.0008 seconds\nOutput:"},{"type":"input_text","text":"probe: hello"}]}"#;

#[test]
fn a_namespace_member_is_declared_under_its_qualified_name() {
    let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE}");
    for qwen4 in [true, false] {
        let chat = responses(&codex(CODEX_FIRST_INPUT, &tools, ""), qwen4).unwrap();
        assert_eq!(names(&chat), ["exec_command", "mcp__probe__echo"]);
        assert_eq!(chat.namespaced.len(), 1);
        assert_eq!(chat.namespaced[0].qualified, b"mcp__probe__echo");
        assert_eq!(chat.namespaced[0].namespace, b"mcp__probe");
        assert_eq!(chat.namespaced[0].member, b"echo");
        let declared = dump(chat.render.find("tools").unwrap().unwrap());
        assert!(declared.contains(r#""name":"mcp__probe__echo""#));
        // The namespace's description follows the member's own.
        assert!(declared.contains(
            r#""description":"Echo text back.\u000a\u000aTools in the mcp__probe namespace.""#
        ));
    }

    // A member whose qualified name is not a valid function name is left out; the rest are declared.
    let long = "x".repeat(60);
    let odd = MCP_NAMESPACE.replace(
        r#"{"type":"function","name":"echo""#,
        &format!(
            r#"{{"type":"function","name":"has space","parameters":{{"type":"object","properties":{{}}}}}},{{"type":"function","name":"{long}","parameters":{{"type":"object","properties":{{}}}}}},{{"type":"function","name":"echo""#
        ),
    );
    let chat = responses(&codex(CODEX_FIRST_INPUT, &odd, ""), true).unwrap();
    assert_eq!(names(&chat), ["mcp__probe__echo"]);

    let empty = MCP_NAMESPACE.replace(r#""name":"echo""#, r#""name":"""#);
    assert_eq!(
        refusal(responses(&codex(CODEX_FIRST_INPUT, &empty, ""), true)),
        "tools[0].tools[0].name: tool name bound"
    );

    let clash = r#"{"type":"function","name":"mcp__probe__echo","parameters":{"type":"object","properties":{}}}"#;
    assert_eq!(
        refusal(responses(
            &codex(CODEX_FIRST_INPUT, &format!("{clash},{MCP_NAMESPACE}"), ""),
            true
        )),
        "tools[1].tools[0].name: duplicate tool name"
    );
    let members: Vec<String> = (0..64)
        .map(|i| format!(r#"{{"type":"function","name":"t{i}","parameters":{{"type":"object","properties":{{}}}}}}"#))
        .collect();
    let crowded = format!(
        r#"{EXEC_TOOL},{{"type":"namespace","name":"n","tools":[{}]}}"#,
        members.join(",")
    );
    assert_eq!(
        refusal(responses(&codex(CODEX_FIRST_INPUT, &crowded, ""), true)),
        "tools[1].tools[63]: API tool limit"
    );
}

#[test]
fn a_namespace_description_is_folded_into_a_member() {
    let declared = |namespace: &str| {
        let chat = responses(&codex(CODEX_FIRST_INPUT, namespace, ""), true).unwrap();
        dump(chat.render.find("tools").unwrap().unwrap())
    };
    // A member with no description of its own takes the namespace's.
    let bare = MCP_NAMESPACE.replace(r#""description":"Echo text back.","#, "");
    assert!(declared(&bare).contains(r#""description":"Tools in the mcp__probe namespace.""#));
    // A namespace with none, or an empty one, leaves the member's as it was.
    let quiet = MCP_NAMESPACE.replace(r#""description":"Tools in the mcp__probe namespace.","#, "");
    assert!(declared(&quiet).contains(r#""description":"Echo text back.","#));
    let empty = MCP_NAMESPACE.replace("Tools in the mcp__probe namespace.", "");
    assert!(declared(&empty).contains(r#""description":"Echo text back.","#));
    // Neither: the declaration carries no description at all.
    let neither = quiet.replace(r#""description":"Echo text back.","#, "");
    assert!(!declared(&neither).contains("description"));
    assert!(
        refusal(responses(
            &codex(
                CODEX_FIRST_INPUT,
                &MCP_NAMESPACE.replace(r#""Echo text back.""#, "7"),
                ""
            ),
            true
        ))
        .starts_with("tools[0].tools[0].description:")
    );
}

#[test]
fn namespace_text_appears_once_even_with_many_members() {
    let members = (0..48)
        .map(|i| format!(r#"{{"type":"function","name":"f{i}","description":"Member {i}."}}"#))
        .collect::<Vec<_>>()
        .join(",");
    for (context, repetitions) in [(8192, 20), (65_536, 140)] {
        let description =
            "Read the file and return its contents as plain text ".repeat(repetitions);
        let tools = format!(
            r#"{{"type":"namespace","name":"m","description":"{description}","tools":[{members}]}}"#
        );
        for qwen4 in [true, false] {
            for named in [false, true] {
                let choice = if named {
                    r#","tool_choice":{"type":"function","name":"m__f47"}"#
                } else {
                    ""
                };
                let body =
                    format!(r#"{{"model":"tokspur","input":"Run f47","tools":[{tools}]{choice}}}"#);
                let chat = admit_responses_for_model(
                    &parse(&body),
                    b"tokspur",
                    ToolEnumValidation::Strict,
                    ToolArgValidation::Strict,
                    context,
                    qwen4,
                )
                .unwrap();
                let bytes = if qwen4 {
                    qwen4::render(&chat.render).unwrap().prompt
                } else {
                    flash_next_renderer().render(&chat.render).unwrap().prompt
                };
                let prompt = String::from_utf8(bytes).unwrap();
                assert_eq!(prompt.matches(description.trim_end()).count(), 1);
                assert_eq!(chat.names.len(), if named { 1 } else { 48 });
                assert!(prompt.contains("Member 47."));
                assert_eq!(prompt.contains("Member 0."), !named);
            }
        }
    }
}

#[test]
fn namespace_text_only_fills_space_left_by_the_member_description() {
    let namespace = MCP_NAMESPACE.replace("Tools in the mcp__probe namespace.", "N");
    let request = |bytes| {
        let tools = namespace.replace("Echo text back.", &"x".repeat(bytes));
        codex(CODEX_FIRST_INPUT, &tools, "")
    };
    for qwen4 in [true, false] {
        for (bytes, suffix) in [(16_381, "\n\nN"), (16_382, ""), (16_384, "")] {
            let chat = responses(&request(bytes), qwen4).unwrap();
            let tools = chat.render.find("tools").unwrap().unwrap().array().unwrap();
            let function = tools[0].find("function").unwrap().unwrap();
            let description = function.find("description").unwrap().unwrap();
            assert_eq!(
                description,
                &Json::from(format!("{}{suffix}", "x".repeat(bytes)).as_str())
            );
        }
        assert_eq!(
            refusal(responses(&request(16_385), qwen4)),
            "tools[0].tools[0].description: tool description bound"
        );
    }
}

#[test]
fn wrapped_namespace_members_keep_their_own_schema_and_history() {
    let wrapped = MCP_NAMESPACE
        .replace(
            r#""type":"function","name""#,
            r#""type":"function","function":{"name""#,
        )
        .replace("}]}", "}}]}");
    let other = MCP_NAMESPACE.replace("mcp__probe", "other");
    for qwen4 in [true, false] {
        let history = format!("{CODEX_FIRST_INPUT}{MCP_CALL}");
        let admit = |decl: &str| responses(&codex(&history, &format!("{other},{decl}"), ""), qwen4);
        let direct = admit(MCP_NAMESPACE).unwrap();
        let nested = admit(&wrapped).unwrap();
        assert_eq!(names(&nested), ["other__echo", "mcp__probe__echo"]);
        assert_eq!(dump(&direct.render), dump(&nested.render));
        assert_eq!(nested.namespaced[1].member, b"echo");
        assert_eq!(nested.namespaced[1].namespace, b"mcp__probe");
        let mixed = wrapped.replace(r#""function":{"#, r#""name":"wrong","function":{"#);
        assert!(refusal(admit(&mixed)).contains("field 'name'"));
        let unknown = wrapped.replace(r#""function":{"#, r#""function":{"extra":true,"#);
        assert!(refusal(admit(&unknown)).contains("tools[1].tools[0].function"));
    }
}

#[test]
fn a_namespaced_call_is_replayed_under_its_qualified_name() {
    let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE}");
    let second = format!("{CODEX_FIRST_INPUT}{MCP_CALL}");
    for qwen4 in [true, false] {
        let first = responses(&codex(CODEX_FIRST_INPUT, &tools, ""), qwen4).unwrap();
        let chat = responses(&codex(&second, &tools, ""), qwen4).unwrap();
        let before = rendered_messages(&first);
        let after = rendered_messages(&chat);
        assert_eq!(after[..before.len()], before[..]);
        assert!(
            after
                .iter()
                .any(|m| m.contains(r#""name":"mcp__probe__echo""#))
        );
        assert!(after.last().unwrap().contains("probe: hello"));
    }
    // The prompt carries the name the model was given, so its own call reads back as it was written.
    let chat = responses(&codex(&second, &tools, ""), true).unwrap();
    let prompt = qwen4::render(&chat.render).unwrap().prompt;
    position(&prompt, b"<function=mcp__probe__echo>");

    // Both pairs flatten to mcp__probe__echo, but only one was declared.
    let collision = second.replace(
        r#""name":"echo","namespace":"mcp__probe""#,
        r#""name":"probe__echo","namespace":"mcp""#,
    );
    for qwen4 in [true, false] {
        assert_eq!(
            refusal(responses(&codex(&collision, &tools, ""), qwen4)),
            "input[4].namespace: unknown namespace member"
        );
    }
    let wrong = second.replace(r#""namespace":"mcp__probe""#, r#""namespace":7"#);
    assert!(refusal(responses(&codex(&wrong, &tools, ""), true)).starts_with("input[4]"));
}

/// The end of a Codex compaction request, sent with an empty tool list once the session nears its context limit.
const CODEX_COMPACT_INPUT: &str = r#",
    {"type":"message","role":"user","content":[{"type":"input_text","text":"You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary."}]}"#;

fn prompt(chat: &AdmittedChat, qwen4: bool) -> Vec<u8> {
    if qwen4 {
        qwen4::render(&chat.render).unwrap().prompt
    } else {
        flash_next_renderer().render(&chat.render).unwrap().prompt
    }
}

#[test]
fn codex_can_compact_with_an_empty_tool_list() {
    let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE}");
    let session = format!("{CODEX_FIRST_INPUT}{CODEX_SECOND_INPUT}{MCP_CALL}");
    let compact = format!("{session}{CODEX_COMPACT_INPUT}");
    for qwen4 in [true, false] {
        let before = responses(&codex(&session, &tools, ""), qwen4).unwrap();
        assert_eq!(before.notes.unlisted_tool_calls, 0);
        let chat = responses(&codex(&compact, "", ""), qwen4).unwrap();
        assert!(chat.names.is_empty() && chat.manifest.is_empty() && chat.namespaced.is_empty());
        assert_eq!(chat.tool_choice, b"auto");
        assert_eq!(chat.notes.unlisted_tool_calls, 2);
        // Every earlier message reads as it did while the tools were listed.
        let (listed, unlisted) = (rendered_messages(&before), rendered_messages(&chat));
        assert_eq!(unlisted[..listed.len()], listed[..]);
        let text = prompt(&chat, qwen4);
        position(
            &text,
            b"<function=exec_command>\n<parameter=cmd>\necho probe\n",
        );
        position(
            &text,
            b"<function=mcp__probe__echo>\n<parameter=text>\nhello\n",
        );
        position(&text, b"CONTEXT CHECKPOINT COMPACTION");
    }
}

/// Codex asks the user a question through its own namespace, then compacts. The call is replayed with no current declaration.
const ASK_CALL: &str = r#",
    {"type":"function_call","status":"completed","id":"fc_3_0","name":"request_user_input","namespace":"message_user","arguments":"{\"questions\": [{\"id\": \"branch\", \"question\": \"Which branch should I use?\"}]}","call_id":"call_3_0"},
    {"type":"function_call_output","id":"fco_3","call_id":"call_3_0","output":"{\"answers\":{\"branch\":{\"answers\":[\"main\"]}}}"}"#;

#[test]
fn codex_can_compact_after_asking_the_user() {
    let ask = NAMESPACE_TOOL.replace(
        r#""properties":{}"#,
        r#""properties":{"questions":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"question":{"type":"string"}}}}}"#,
    );
    let tools = format!("{EXEC_TOOL},{ask}");
    let session = format!("{CODEX_FIRST_INPUT}{CODEX_SECOND_INPUT}{ASK_CALL}");
    let compact = format!("{session}{CODEX_COMPACT_INPUT}");
    // Codex sends an empty list. Other Responses clients leave the member out.
    let empty = codex(&compact, "", "");
    let absent = empty.replace(r#""tools":[],"#, "");
    assert!(!absent.contains(r#""tools""#));
    for qwen4 in [true, false] {
        let before = responses(&codex(&session, &tools, ""), qwen4).unwrap();
        assert_eq!(
            names(&before),
            ["exec_command", "message_user__request_user_input"]
        );
        assert_eq!(before.notes.unlisted_tool_calls, 0);
        for body in [&empty, &absent] {
            let chat = responses(body, qwen4).unwrap();
            // The question stays in the history. Nothing can be called.
            assert!(
                chat.names.is_empty() && chat.manifest.is_empty() && chat.namespaced.is_empty()
            );
            assert_eq!(chat.notes.unlisted_tool_calls, 2);
            let (listed, unlisted) = (rendered_messages(&before), rendered_messages(&chat));
            assert_eq!(unlisted[..listed.len()], listed[..]);
            let text = prompt(&chat, qwen4);
            let call = position(
                &text,
                b"<function=message_user__request_user_input>\n<parameter=questions>\n",
            );
            assert!(call < position(&text, b"Which branch should I use?"));
            position(&text, b"CONTEXT CHECKPOINT COMPACTION");
        }
    }
}

#[test]
fn unlisted_pairs_with_one_flattened_name_are_replayed_but_not_callable() {
    // mcp__probe/echo and mcp/probe__echo both flatten to mcp__probe__echo.
    let twin = MCP_CALL
        .replace(
            r#""name":"echo","namespace":"mcp__probe""#,
            r#""name":"probe__echo","namespace":"mcp""#,
        )
        .replace("_2", "_3")
        .replace("hello", "again");
    let session = format!("{CODEX_FIRST_INPUT}{MCP_CALL}{twin}{CODEX_COMPACT_INPUT}");
    for qwen4 in [true, false] {
        let chat = responses(&codex(&session, "", ""), qwen4).unwrap();
        assert!(chat.names.is_empty() && chat.manifest.is_empty() && chat.namespaced.is_empty());
        assert_eq!(chat.notes.unlisted_tool_calls, 2);
        // Each call keeps its own arguments and result, in order.
        let text = prompt(&chat, qwen4);
        let first = position(
            &text,
            b"<function=mcp__probe__echo>\n<parameter=text>\nhello\n",
        );
        let second = position(
            &text,
            b"<function=mcp__probe__echo>\n<parameter=text>\nagain\n",
        );
        assert!(first < position(&text, b"probe: hello"));
        assert!(position(&text, b"probe: hello") < second);
        assert!(second < position(&text, b"probe: again"));
        // Listing one pair again does not adopt the other pair's call.
        let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE}");
        assert_eq!(
            refusal(responses(&codex(&session, &tools, ""), qwen4)),
            "input[6].namespace: unknown namespace member"
        );
    }
}

#[test]
fn a_codex_session_outlives_a_tool_it_has_called() {
    let session = format!("{CODEX_FIRST_INPUT}{CODEX_SECOND_INPUT}{MCP_CALL}");
    let flat = session.replace(
        r#""name":"echo","namespace":"mcp__probe""#,
        r#""name":"mcp__probe__echo""#,
    );
    for qwen4 in [true, false] {
        for body in [&session, &flat] {
            let chat = responses(&codex(body, EXEC_TOOL, ""), qwen4).unwrap();
            assert_eq!(names(&chat), ["exec_command"]);
            assert_eq!(chat.notes.unlisted_tool_calls, 1);
            position(&prompt(&chat, qwen4), b"<function=mcp__probe__echo>");
        }
        // Another server's member is a different tool, so it is unlisted too.
        let other = session.replace(r#""namespace":"mcp__probe""#, r#""namespace":"mcp__other""#);
        let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE}");
        let chat = responses(&codex(&other, &tools, ""), qwen4).unwrap();
        assert_eq!(chat.notes.unlisted_tool_calls, 1);
        position(&prompt(&chat, qwen4), b"<function=mcp__other__echo>");
    }
}

#[test]
fn unlisted_namespace_calls_need_both_names() {
    let history = format!("{CODEX_FIRST_INPUT}{MCP_CALL}");
    for qwen4 in [true, false] {
        let replay = |fields: &str| {
            let input = history.replace(r#""name":"echo","namespace":"mcp__probe""#, fields);
            responses(&codex(&input, "", ""), qwen4)
        };
        let flat = replay(r#""name":"mcp__probe__echo""#).unwrap();
        position(&prompt(&flat, qwen4), b"<function=mcp__probe__echo>");
        for fields in [
            r#""name":"echo","namespace":"""#,
            r#""name":"","namespace":"""#,
        ] {
            assert_eq!(
                refusal(replay(fields)),
                "input[4].namespace: tool namespace name bound"
            );
        }
        assert_eq!(
            refusal(replay(r#""name":"","namespace":"mcp__probe""#)),
            "input[4].name: tool name bound"
        );
    }
}

#[test]
fn generated_parameters_survive_removing_the_tool() {
    use tokspur_server::admission::validate_executor_tool_arguments;
    use tokspur_text::response::{ResponseLimits, ResponseParser, ResponseStatus};

    let tool = r#"{"type":"function","name":"exec_command","parameters":{"type":"object","properties":{"cmd":{},"data":{}}}}"#;
    let base = responses(&codex(CODEX_FIRST_INPUT, tool, ""), true).unwrap();
    let fields = (0..257)
        .map(|i| format!(r#""k{i}":{i}"#))
        .collect::<Vec<_>>()
        .join(",");
    let array = format!("[{}0]", "0,".repeat(8191));
    for parameters in [
        format!("<parameter=cmd>\n{{{fields}}}\n</parameter>"),
        format!("<parameter=cmd>\n{array}\n</parameter>\n<parameter=data>\n{array}\n</parameter>"),
        format!(
            "<parameter=cmd>\n{}0{}\n</parameter>",
            "[".repeat(32),
            "]".repeat(32)
        ),
        "<parameter=cmd>\n1e301\n</parameter>".to_owned(),
        r#"<parameter=cmd>
[{"old\u0000":"a\u0000b"}]
</parameter>
<parameter=data>
"a\u0000b"
</parameter>"#
            .to_owned(),
    ] {
        let text = format!(
            "<tool_call>\n<function=exec_command>\n{parameters}\n</function>\n</tool_call>"
        );
        let mut parser =
            ResponseParser::new(base.manifest.clone(), false, ResponseLimits::default()).unwrap();
        parser.feed(text.as_bytes());
        assert_eq!(parser.finish(), ResponseStatus::Complete);
        let value = &parser.records()[0].arguments;
        validate_tool_value(&base.schemas[0], value).unwrap();
        assert!(validate_executor_tool_arguments(value).is_err());
        let args = dump(&Json::from(value.dump().unwrap().as_slice()));
        let call = CODEX_SECOND_INPUT.replace(r#""{\"cmd\": \"echo probe\"}""#, &args);
        let input = format!("{CODEX_FIRST_INPUT}{call}");
        for model in [true, false] {
            let listed = responses(&codex(&input, tool, ""), model).unwrap();
            let replay = responses(&codex(&input, "", ""), model).unwrap();
            assert_eq!(rendered_messages(&listed), rendered_messages(&replay));
            prompt(&replay, model);
        }
    }
}

#[test]
fn unlisted_calls_keep_strings_distinct_from_boolean_arguments() {
    let body = r#"{"model":"tokspur","max_tokens":64,"messages":[
        {"role":"user","content":"Check"},
        {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"old","input":{"flag":FLAG}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}
    ]}"#;
    for qwen in [false, true] {
        for flag in ["true", r#""true""#] {
            for policy in [ToolArgValidation::Strict, ToolArgValidation::Executor] {
                let chat = admit_messages_for_model(
                    &parse(&body.replace("FLAG", flag)),
                    b"tokspur",
                    ToolEnumValidation::Strict,
                    policy,
                    65_536,
                    qwen,
                    false,
                )
                .unwrap();
                let output = if qwen {
                    qwen4::render(&chat.render)
                } else {
                    flash_next_renderer().render(&chat.render)
                }
                .unwrap();
                assert!(
                    String::from_utf8(output.prompt)
                        .unwrap()
                        .contains(&format!("<parameter=flag>\n{flag}\n</parameter>"))
                );
            }
        }
    }
}

#[test]
fn an_unlisted_call_is_still_bounded() {
    let with = |name: &str, arguments: &str| {
        let call = CODEX_SECOND_INPUT
            .replace(r#""name":"exec_command""#, &format!(r#""name":{name}"#))
            .replace(r#""{\"cmd\": \"echo probe\"}""#, arguments);
        responses(&codex(&format!("{CODEX_FIRST_INPUT}{call}"), "", ""), true)
    };
    with(r#""gone""#, r#""{}""#).unwrap();
    let too_many = format!(r#"{{"p":[{}0]}}"#, "0,".repeat(16_383));
    assert!(with(r#""gone""#, &dump(&Json::from(too_many.as_bytes()))).is_err());
    with(r#""gone""#, r#""{\"any\":[1,{\"b\":null}]}""#).unwrap();
    let scope = "messages[4].tool_calls[0].function";
    for (name, arguments, expected) in [
        (r#""""#, r#""{}""#, "name: tool name bound"),
        (r#""a>b""#, r#""{}""#, "name: unsupported tool name"),
        (r#""a b""#, r#""{}""#, "name: unsupported function name"),
        (
            r#""gone""#,
            r#""[1]""#,
            "arguments: executor tool arguments must be a JSON object",
        ),
        (
            r#""gone""#,
            r#""{\"a>b\":1}""#,
            "arguments: unsupported tool name",
        ),
        (
            r#""gone""#,
            r#""{\"a\\u0000\":1}""#,
            "arguments: unsupported tool name",
        ),
    ] {
        assert_eq!(
            refusal(with(name, arguments)),
            format!("{scope}.{expected}"),
            "{name} {arguments}"
        );
    }
    assert!(refusal(with(&format!(r#""{}""#, "x".repeat(65)), r#""{}""#)).contains("bound"));
    assert!(refusal(with(r#""gone""#, r#""{""#)).starts_with(&format!("{scope}.arguments")));

    // A listed tool is still checked against its schema.
    let wrong = CODEX_SECOND_INPUT.replace("cmd", "command");
    let body = codex(&format!("{CODEX_FIRST_INPUT}{wrong}"), EXEC_TOOL, "");
    assert_eq!(
        refusal(responses(&body, true)),
        format!("{scope}.arguments: unknown tool property")
    );
}

#[test]
fn chat_completions_admits_a_call_to_an_unlisted_tool() {
    let body = |tools: &str| {
        parse(&format!(
            r#"{{"model":"tokspur","messages":[{{"role":"user","content":"go"}},{{"role":"assistant","content":null,"tool_calls":[{{"id":"a","type":"function","function":{{"name":"gone","arguments":"{{\"path\":\"a.rs\"}}"}}}}]}},{{"role":"tool","tool_call_id":"a","content":"file"}},{{"role":"user","content":"on"}}]{tools}}}"#
        ))
    };
    let listed = r#","tools":[{"type":"function","function":{"name":"kept","parameters":{"type":"object","properties":{}}}}]"#;
    for (tools, count) in [("", 0), (r#","tools":[]"#, 0), (listed, 1)] {
        let chat = admit_chat(&body(tools), b"tokspur").unwrap();
        assert_eq!(chat.names.len(), count);
        assert_eq!(chat.notes.unlisted_tool_calls, 1);
    }
}

fn completed(name: &str, namespace: Option<&str>) -> CompletedToolCall {
    let arguments = r#"{"text":"hello"}"#;
    CompletedToolCall {
        id: b"call_1_0".to_vec(),
        name: name.as_bytes().to_vec(),
        namespace: namespace.map(|n| n.as_bytes().to_vec()),
        arguments_object: parse(arguments),
        arguments_json: arguments.as_bytes().to_vec(),
    }
}

fn buffered(calls: &[CompletedToolCall]) -> Json {
    build_responses_response(
        b"resp_1", 0, b"tokspur", true, b"", b"", calls, true, None, 1, 0, 1, 0,
    )
}

#[test]
fn a_namespace_member_call_goes_back_with_its_namespace() {
    let member = [completed("echo", Some("mcp__probe"))];
    let plain = [completed("exec_command", None)];

    let output = dump(buffered(&member).find("output").unwrap().unwrap());
    assert!(
        output.contains(r#""name":"echo","namespace":"mcp__probe","arguments":"#),
        "{output}"
    );
    let output = dump(buffered(&plain).find("output").unwrap().unwrap());
    assert!(
        output.contains(r#""name":"exec_command","arguments":"#),
        "{output}"
    );
    assert!(!output.contains("namespace"));

    // The stream carries the item three times: added, done, and inside the completed response.
    for (calls, expected) in [(&member, 3), (&plain, 0)] {
        let mut events = Vec::new();
        let mut send = |_: &'static [u8], payload: &Json| -> Result<(), ()> {
            events.push(dump(payload));
            Ok(())
        };
        ResponsesStreamEmitter::new(b"resp_1", 0, b"tokspur", true)
            .finish(calls, true, None, &buffered(calls), &mut send)
            .unwrap();
        let carrying = events
            .iter()
            .filter(|event| event.contains(r#""name":"echo","namespace":"mcp__probe""#))
            .count();
        assert_eq!(carrying, expected, "{events:?}");
    }
}

#[test]
fn codex_second_request_replays_reasoning_call_and_output() {
    let second = format!("{CODEX_FIRST_INPUT}{CODEX_SECOND_INPUT}");
    for qwen4 in [true, false] {
        let first = responses(&codex_as_sent(CODEX_FIRST_INPUT), qwen4).unwrap();
        let chat = responses(&codex_as_sent(&second), qwen4).unwrap();
        let before = rendered_messages(&first);
        let after = rendered_messages(&chat);
        // The second request extends the first: nothing before the new items moves.
        assert_eq!(after[..before.len()], before[..]);
        assert!(after.last().unwrap().contains(r#""role":"tool""#));
        assert!(
            after
                .iter()
                .any(|m| m.contains("I will look at the folder first."))
        );
    }
}

#[test]
fn client_metadata_is_bounded() {
    let with = |value: &str| {
        refusal(responses(
            &codex(
                CODEX_FIRST_INPUT,
                EXEC_TOOL,
                &format!(r#","client_metadata":{value}"#),
            ),
            true,
        ))
    };
    assert!(with(r#"["a"]"#).starts_with("client_metadata:"));
    assert!(with(r#"{"turn":7}"#).starts_with("client_metadata:"));
    let long = "x".repeat(4097);
    assert_eq!(
        with(&format!(r#"{{"k":"{long}"}}"#)),
        "client_metadata: metadata value bound"
    );
    let many: Vec<String> = (0..65).map(|i| format!(r#""k{i}":"v""#)).collect();
    assert_eq!(
        with(&format!("{{{}}}", many.join(","))),
        "client_metadata: metadata field count bound"
    );
    // Null, as for `metadata`, is the same as absent.
    responses(
        &codex(CODEX_FIRST_INPUT, EXEC_TOOL, r#","client_metadata":null"#),
        true,
    )
    .unwrap();
}

#[test]
fn a_malformed_namespace_tool_and_other_tool_types_stay_refused() {
    let with = |tool: &str| refusal(responses(&codex(CODEX_FIRST_INPUT, tool, ""), true));
    assert!(with(r#"{"type":"namespace","name":"n","tools":"x"}"#).starts_with("tools[0].tools:"));
    assert_eq!(
        with(r#"{"type":"namespace","name":"n","tools":[{"type":"web_search","name":"w"}]}"#),
        "tools[0].tools[0]: unsupported tool type"
    );
    assert!(
        with(r#"{"type":"namespace","name":"n","tools":[],"execution":"client"}"#)
            .contains("field 'execution'")
    );
    assert!(with(r#"{"type":"namespace","tools":[]}"#).contains("field 'name'"));
    assert_eq!(
        with(r#"{"type":"web_search"}"#),
        "tools[0]: unsupported tool type"
    );
    assert_eq!(
        with(r#"{"type":"custom","name":"apply_patch"}"#),
        "tools[0]: unsupported tool type"
    );
}

const BASH_TOOL: &str = r#"{"name":"Bash","description":"Run a command.","input_schema":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"command":{"type":"string","description":"The command."}},"required":["command"],"additionalProperties":false}}"#;
const WORKFLOW_TOOL: &str = r#"{"name":"Workflow","description":"Run a script.","input_schema":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"script":{"type":"string"},"args":{"description":"Optional input value, passed through as it is."}},"additionalProperties":false}}"#;
const DEFERRED_TOOL: &str = r#"{"name":"DeferredToolPlaceholder","description":"Reserved placeholder; never call this tool.","input_schema":{"type":"object","properties":{}},"defer_loading":true}"#;
const ENVIRONMENT: &str = "# Environment\nPrimary working directory: /work";
const CLAUDE_USER_TURN: &str = r#"{"role":"user","content":[{"type":"text","text":"<system-reminder>Note.</system-reminder>"},{"type":"text","text":"Reply with the single word ok."}]}"#;
const CLAUDE_TOOL_TURN: &str = r#",
    {"role":"assistant","content":[{"type":"thinking","thinking":"I will look at the folder first.","signature":"tokspur"},{"type":"tool_use","id":"toolu_1_0","name":"Bash","input":{"command":"ls"}}]},
    {"role":"user","content":[{"tool_use_id":"toolu_1_0","type":"tool_result","content":"note.txt","cache_control":{"type":"ephemeral"}}]}"#;

fn environment_as_block() -> String {
    format!(
        r#"{{"role":"system","content":[{{"type":"text","text":{},"cache_control":{{"type":"ephemeral"}}}}]}}"#,
        dump(&Json::from(ENVIRONMENT))
    )
}

fn environment_as_string() -> String {
    format!(
        r#"{{"role":"system","content":{}}}"#,
        dump(&Json::from(ENVIRONMENT))
    )
}

/// A Claude Code request: the tool list and the `messages` items.
fn claude(tools: &str, history: &str) -> String {
    format!(
        r#"{{"model":"tokspur","messages":[{history}],"system":[{{"type":"text","text":"Billing header."}},{{"type":"text","text":"You are a coding agent.","cache_control":{{"type":"ephemeral"}}}}],"tools":[{tools}],"metadata":{{"user_id":"{{\"device_id\":\"0\"}}"}},"max_tokens":4096,"output_config":{{"effort":"high"}},"stream":true}}"#
    )
}

fn claude_as_sent(history: &str) -> String {
    claude(
        &format!("{BASH_TOOL},{WORKFLOW_TOOL},{DEFERRED_TOOL}"),
        history,
    )
}

fn claude_first_history() -> String {
    format!("{CLAUDE_USER_TURN},{}", environment_as_block())
}

#[test]
fn claude_code_first_request_is_admitted_as_sent() {
    for qwen4 in [true, false] {
        let chat = messages(&claude_as_sent(&claude_first_history()), qwen4).unwrap();
        // The deferred tool is not loaded, so it is not declared.
        assert_eq!(names(&chat), ["Bash", "Workflow"]);
        // `MAX_THINKING_TOKENS=0` drops the `thinking` member, but `output_config.effort` still asks for thinking.
        assert!(chat.stream && chat.thinking);
        assert_eq!(chat.maximum_tokens, 4096);
        let workflow = &chat.manifest[1];
        let args = workflow
            .parameters
            .iter()
            .find(|p| p.name == b"args")
            .unwrap();
        assert!(matches!(args.r#type, ParameterType::JsonValue));
        let script = workflow
            .parameters
            .iter()
            .find(|p| p.name == b"script")
            .unwrap();
        assert!(matches!(script.r#type, ParameterType::RawString));
    }
}

/// What Claude Code adds to every request when thinking is left at its default.
const DEFAULT_THINKING: &str = r#""thinking":{"type":"adaptive","display":"omitted"},"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},"#;

fn with_default_thinking(request: &str) -> String {
    let head = r#"{"model":"tokspur","#;
    assert!(request.starts_with(head) && request.contains(r#""max_tokens":4096"#));
    request
        .replacen(head, &format!("{head}{DEFAULT_THINKING}"), 1)
        .replacen(r#""max_tokens":4096"#, r#""max_tokens":32000"#, 1)
}

#[test]
fn claude_code_default_thinking_request_is_admitted_as_sent() {
    for qwen4 in [true, false] {
        let off = messages(&claude_as_sent(&claude_first_history()), qwen4).unwrap();
        let sent = with_default_thinking(&claude_as_sent(&claude_first_history()));
        let chat = messages(&sent, qwen4).unwrap();
        assert!(chat.stream && chat.thinking);
        assert_eq!(chat.thinking_budget, None);
        assert_eq!(chat.maximum_tokens, 32000);
        // No budget is named, so the server sets the ceiling: the one for high effort here, and
        // half the output limit where that is lower.
        assert_eq!(chat.thinking_cap, Some(4096));
        assert_eq!(off.thinking_cap, Some(2048));
        // Neither member reaches the prompt: it is the one sent with thinking switched off.
        assert_eq!(dump(&chat.render), dump(&off.render));
        assert_eq!(names(&chat), names(&off));
        assert!(chat.notes.context_management_ignored && chat.omit_thinking);
        assert!(!chat.notes.thinking_display_ignored);
        assert!(!off.notes.context_management_ignored && !off.notes.thinking_display_ignored);
    }
}

#[test]
fn a_context_edit_that_removes_context_and_an_unknown_display_stay_refused() {
    let sent = with_default_thinking(&claude_as_sent(&claude_first_history()));
    let swapped = |from: &str, to: &str| {
        assert!(sent.contains(from), "{from}");
        messages(&sent.replacen(from, to, 1), true)
    };
    for (from, to, said) in [
        // Keeping only some thinking, or leaving `keep` to its default, clears the rest.
        (
            r#""keep":"all""#,
            r#""keep":{"type":"thinking_turns","value":1}"#,
            "context_management: unsupported context edit",
        ),
        (
            r#","keep":"all""#,
            "",
            "context_management: unsupported context edit",
        ),
        (
            "clear_thinking_20251015",
            "clear_tool_uses_20250919",
            "context_management: unsupported context edit",
        ),
        (
            r#""keep":"all"}"#,
            r#""keep":"all","trigger":{"type":"input_tokens","value":1}}"#,
            "context_management: unsupported API/schema field (field 'trigger')",
        ),
        (
            r#""edits":["#,
            r#""strategy":"x","edits":["#,
            "context_management: unsupported API/schema field (field 'strategy')",
        ),
        (
            r#""display":"omitted""#,
            r#""display":"full""#,
            "unsupported thinking display",
        ),
        (
            r#""type":"adaptive","display":"omitted""#,
            r#""type":"disabled","display":"omitted""#,
            "thinking display needs thinking on",
        ),
    ] {
        let refused = refusal(swapped(from, to));
        assert!(refused.contains(said), "{from}: {refused}");
    }
    // The other display values, enabled thinking with a budget, and an empty edit list are all fine.
    // Claude Code sends `updates` when its output format is `stream-json`.
    for (from, to, budget) in [
        (r#""display":"omitted""#, r#""display":"summarized""#, None),
        (r#""display":"omitted""#, r#""display":"updates""#, None),
        (r#""display":"omitted""#, r#""display":"titles""#, None),
        (
            r#""type":"adaptive","display":"omitted""#,
            r#""type":"enabled","budget_tokens":2048,"display":"omitted""#,
            Some(2048),
        ),
        (
            r#"[{"type":"clear_thinking_20251015","keep":"all"}]"#,
            "[]",
            None,
        ),
    ] {
        let chat = swapped(from, to).unwrap();
        assert!(chat.thinking && chat.notes.context_management_ignored);
        assert_eq!(chat.omit_thinking, !chat.notes.thinking_display_ignored);
        assert_eq!(chat.thinking_budget, budget);
        // A budget the client named is the limit, and the server adds no ceiling to it.
        assert_eq!(chat.thinking_cap.is_none(), budget.is_some());
        assert_eq!(chat.budgeted_attempt(), budget.is_some());
        assert_eq!(
            chat.thinking_limit(chat.maximum_tokens),
            budget.or(Some(4096))
        );
        assert_eq!(chat.thinking_limit(16), budget.or(Some(8)));
        assert_eq!(chat.thinking_limit(1), budget);
    }
    // Nine edits are past the bound, even when each one is the supported one.
    let nine = [r#"{"type":"clear_thinking_20251015","keep":"all"}"#; 9].join(",");
    let refused = refusal(swapped(
        r#"{"type":"clear_thinking_20251015","keep":"all"}"#,
        &nine,
    ));
    assert!(refused.contains("context edit count bound"), "{refused}");
}

#[test]
fn thinking_with_no_budget_gets_a_ceiling_from_effort_and_the_output_limit() {
    let sent = claude_as_sent(&claude_first_history());
    let claude_with = |effort: &str, limit: u32, thinking: &str| {
        let body = sent
            .replacen(r#""effort":"high""#, &format!(r#""effort":"{effort}""#), 1)
            .replacen(
                r#""max_tokens":4096"#,
                &format!(r#""max_tokens":{limit}"#),
                1,
            )
            .replacen(
                r#"{"model":"tokspur","#,
                &format!(r#"{{"model":"tokspur",{thinking}"#),
                1,
            );
        messages(&body, true).unwrap()
    };
    let adaptive = r#""thinking":{"type":"adaptive"},"#;
    for (effort, limit, thinking, cap) in [
        ("low", 32000, "", Some(1024)),
        ("medium", 32000, "", Some(2048)),
        ("high", 32000, "", Some(4096)),
        ("xhigh", 32000, "", Some(8192)),
        ("max", 32000, "", Some(8192)),
        ("max", 32000, adaptive, Some(8192)),
        // Never more than half the output limit, so the reply keeps room to act.
        ("high", 4096, "", Some(2048)),
        ("xhigh", 4096, adaptive, Some(2048)),
        ("low", 4096, "", Some(1024)),
        ("high", 3, "", Some(1)),
        ("high", 1, "", None),
    ] {
        let chat = claude_with(effort, limit, thinking);
        assert!(chat.thinking, "{effort} {limit}");
        assert_eq!(chat.thinking_cap, cap, "{effort} {limit}");
        assert_eq!(chat.notes.thinking_cap, cap.unwrap_or(0));
        assert_eq!(chat.thinking_limit(chat.maximum_tokens), cap);
        // The ceiling is the server's own, so it is not a budgeted first attempt.
        assert!(!chat.budgeted_attempt());
        // The prompt is the same whatever the ceiling.
        assert!(!dump(&chat.render).contains("thinking_cap"));
    }
    // Adaptive thinking that names no effort is treated as high.
    let no_effort = sent
        .replacen(r#""output_config":{"effort":"high"},"#, "", 1)
        .replacen(
            r#"{"model":"tokspur","#,
            &format!(r#"{{"model":"tokspur",{adaptive}"#),
            1,
        );
    assert_ne!(no_effort, sent);
    assert_eq!(messages(&no_effort, true).unwrap().thinking_cap, Some(2048));
    // Thinking that is off, or has a budget of its own, gets none.
    for thinking in [
        r#""thinking":{"type":"disabled"},"#,
        r#""thinking":{"type":"enabled","budget_tokens":3000},"#,
        r#""thinking":{"type":"adaptive","budget_tokens":3000},"#,
    ] {
        let chat = claude_with("high", 32000, thinking);
        assert_eq!(chat.thinking_cap, None, "{thinking}");
        assert_eq!(chat.notes.thinking_cap, 0);
        assert_eq!(
            chat.thinking_limit(chat.maximum_tokens),
            chat.thinking_budget
        );
        assert_eq!(chat.budgeted_attempt(), chat.thinking);
    }

    // Codex names an effort and never a budget. Its output limit defaults to 8,192.
    let codex_sent = codex_as_sent(CODEX_FIRST_INPUT);
    for (effort, extra, cap) in [
        ("minimal", "", Some(1024)),
        ("low", "", Some(1024)),
        ("medium", "", Some(2048)),
        ("high", "", Some(4096)),
        ("xhigh", "", Some(4096)),
        ("xhigh", r#","max_output_tokens":32000"#, Some(8192)),
        ("high", r#","max_output_tokens":2000"#, Some(1000)),
        ("none", "", None),
    ] {
        let body = codex_sent
            .replacen(r#""effort":"low""#, &format!(r#""effort":"{effort}""#), 1)
            .replacen(
                r#","client_metadata""#,
                &format!(r#"{extra},"client_metadata""#),
                1,
            );
        let chat = responses(&body, true).unwrap();
        assert_eq!(chat.thinking, cap.is_some(), "{effort}");
        assert_eq!(chat.thinking_cap, cap, "{effort} {extra}");
        assert_eq!(chat.notes.thinking_cap, cap.unwrap_or(0));
        assert!(!chat.budgeted_attempt());
    }

    // Chat Completions keeps its own budget member and gets no ceiling.
    let chat = parse(
        r#"{"model":"tokspur","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
    );
    let chat = admit_chat(&chat, b"tokspur").unwrap();
    assert!(chat.thinking);
    assert_eq!(chat.thinking_cap, None);
    assert_eq!(chat.thinking_limit(chat.maximum_tokens), None);
}

#[test]
fn a_deferred_tool_is_left_out_and_changes_nothing_else() {
    let history = claude_first_history();
    for qwen4 in [true, false] {
        let as_sent = messages(&claude_as_sent(&history), qwen4).unwrap();
        let without = messages(
            &claude(&format!("{BASH_TOOL},{WORKFLOW_TOOL}"), &history),
            qwen4,
        )
        .unwrap();
        assert_eq!(dump(&as_sent.render), dump(&without.render));
    }
    let loaded = DEFERRED_TOOL.replace(r#""defer_loading":true"#, r#""defer_loading":false"#);
    let chat = messages(&claude(&format!("{BASH_TOOL},{loaded}"), &history), true).unwrap();
    assert_eq!(names(&chat), ["Bash", "DeferredToolPlaceholder"]);
    let wrong = DEFERRED_TOOL.replace(r#""defer_loading":true"#, r#""defer_loading":"yes""#);
    assert!(
        refusal(messages(&claude(&wrong, &history), true)).starts_with("tools[0].defer_loading:")
    );
    // A deferred tool cannot be named as the forced choice: it is not declared.
    let forced = claude(DEFERRED_TOOL, &history).replace(
        r#""stream":true"#,
        r#""stream":true,"tool_choice":{"type":"tool","name":"DeferredToolPlaceholder"}"#,
    );
    assert!(refusal(messages(&forced, true)).contains("unknown named tool_choice"));
}

#[test]
fn messages_reserve_deferred_names_before_the_first_call() {
    let deferred = BASH_TOOL.replacen('{', r#"{"defer_loading":true,"#, 1);
    let replay = format!("{CLAUDE_USER_TURN}{CLAUDE_TOOL_TURN}");
    let forced = |tools: &str, history: &str| {
        claude(tools, history).replacen('{', r#"{"tool_choice":{"type":"tool","name":"Bash"},"#, 1)
    };
    for qwen4 in [true, false] {
        for tools in [
            format!("{BASH_TOOL},{deferred}"),
            format!("{deferred},{BASH_TOOL}"),
            format!("{deferred},{deferred}"),
        ] {
            for history in [CLAUDE_USER_TURN, &replay] {
                assert_eq!(
                    refusal(messages(&forced(&tools, history), qwen4)),
                    "tools[1].name: duplicate tool name"
                );
            }
        }
        assert!(
            refusal(messages(&forced(&deferred, CLAUDE_USER_TURN), qwen4))
                .contains("unknown named tool_choice")
        );
        let loaded = messages(&forced(&deferred, &replay), qwen4).unwrap();
        assert_eq!(names(&loaded), ["Bash"]);
    }
}

#[test]
fn a_system_message_lowers_the_same_from_a_block_and_from_a_string() {
    // Claude Code sends the block form on the first request and the string form from the second.
    let block = format!("{CLAUDE_USER_TURN},{}", environment_as_block());
    let string = format!("{CLAUDE_USER_TURN},{}", environment_as_string());
    for qwen4 in [true, false] {
        let from_block = messages(&claude_as_sent(&block), qwen4).unwrap();
        let from_string = messages(&claude_as_sent(&string), qwen4).unwrap();
        assert_eq!(dump(&from_block.render), dump(&from_string.render));
    }
}

#[test]
fn qwen4_renders_a_late_system_message_where_it_stands() {
    let chat = messages(&claude_as_sent(&claude_first_history()), true).unwrap();
    assert!(chat.render.find("late_system_policy").unwrap().is_none());
    let prompt = qwen4::render(&chat.render).unwrap().prompt;
    let user = position(&prompt, b"Reply with the single word ok.");
    let environment = position(&prompt, b"<|im_start|>system\n# Environment\n");
    assert!(user < environment);
    assert!(position(&prompt, b"You are a coding agent.") < user);
}

#[test]
fn flash_next_hoists_a_late_system_message_and_only_a_late_one() {
    let chat = messages(&claude_as_sent(&claude_first_history()), false).unwrap();
    assert_eq!(
        dump(chat.render.find("late_system_policy").unwrap().unwrap()),
        r#""hoist""#
    );
    let rendered = flash_next_renderer().render(&chat.render).unwrap();
    assert_eq!(rendered.hoisted_system_messages, 1);
    let environment = position(&rendered.prompt, b"# Environment\n");
    assert!(environment < position(&rendered.prompt, b"Reply with the single word ok."));
    assert!(position(&rendered.prompt, b"You are a coding agent.") < environment);

    // A system message before any turn is already leading text: no policy is set.
    let leading = format!("{},{CLAUDE_USER_TURN}", environment_as_string());
    let chat = messages(&claude_as_sent(&leading), false).unwrap();
    assert!(chat.render.find("late_system_policy").unwrap().is_none());
    assert_eq!(
        flash_next_renderer()
            .render(&chat.render)
            .unwrap()
            .hoisted_system_messages,
        0
    );
}

#[test]
fn claude_code_second_request_extends_the_first() {
    let second = format!(
        "{CLAUDE_USER_TURN},{}{CLAUDE_TOOL_TURN}",
        environment_as_string()
    );
    for qwen4 in [true, false] {
        let first = messages(&claude_as_sent(&claude_first_history()), qwen4).unwrap();
        let chat = messages(&claude_as_sent(&second), qwen4).unwrap();
        let before = rendered_messages(&first);
        let after = rendered_messages(&chat);
        assert_eq!(after[..before.len()], before[..]);
        assert!(after.last().unwrap().contains(r#""role":"tool""#));
    }
    let chat = messages(&claude_as_sent(&second), true).unwrap();
    let prompt = qwen4::render(&chat.render).unwrap().prompt;
    assert!(
        position(&prompt, b"<|im_start|>system\n# Environment\n")
            < position(&prompt, b"I will look at the folder first.")
    );
}

#[test]
fn other_message_roles_and_system_content_stay_refused() {
    let with = |message: &str| {
        refusal(messages(
            &claude_as_sent(&format!("{CLAUDE_USER_TURN},{message}")),
            true,
        ))
    };
    assert_eq!(
        with(r#"{"role":"developer","content":"x"}"#),
        "messages[1].role: unsupported API message role"
    );
    assert_eq!(
        with(r#"{"role":"system","content":7}"#),
        "messages[1].content: unsupported system prompt format"
    );
    assert_eq!(
        with(r#"{"role":"system","content":[{"type":"image","source":{}}]}"#),
        "messages[1].content[0]: unsupported API/schema field (field 'source')"
    );
}

const TOOL_SEARCH_TOOL: &str = r#"{"name":"ToolSearch","description":"Fetch the definitions of deferred tools.","input_schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}}"#;
const SEND_MESSAGE_TOOL: &str = r#"{"name":"SendMessage","description":"Send a message.","input_schema":{"type":"object","properties":{"to":{"description":"Recipient.","type":"string","allOf":[{"pattern":"^[^\\n\\r]*$"},{"pattern":"^[\\s\\S]{0,300}$"}]},"message":{"type":"string"}},"required":["to","message"],"additionalProperties":false},"defer_loading":true}"#;
const SEARCH_TURN: &str = r#",
    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1_0","name":"ToolSearch","input":{"query":"select:SendMessage"}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1_0","content":[{"type":"tool_reference","tool_name":"SendMessage"}],"cache_control":{"type":"ephemeral"}}]}"#;

/// Claude Code's tool list before a search (the deferred tool is not sent yet) and after it.
fn search_tools(loaded: bool) -> String {
    if loaded {
        format!("{BASH_TOOL},{SEND_MESSAGE_TOOL},{TOOL_SEARCH_TOOL},{DEFERRED_TOOL}")
    } else {
        format!("{BASH_TOOL},{TOOL_SEARCH_TOOL},{DEFERRED_TOOL}")
    }
}

#[test]
fn a_tool_search_loads_a_deferred_tool_without_moving_the_prompt_head() {
    let first = claude_first_history();
    let searched = format!("{first}{SEARCH_TURN}");
    for qwen4 in [true, false] {
        let before = messages(&claude(&search_tools(false), &first), qwen4).unwrap();
        let after = messages(&claude(&search_tools(true), &searched), qwen4).unwrap();
        assert_eq!(names(&before), ["Bash", "ToolSearch"]);
        // The loaded tool can be called, and comes after the declared ones.
        assert_eq!(names(&after), ["Bash", "ToolSearch", "SendMessage"]);
        // The tool list at the top of the prompt is the one from before the search.
        assert_eq!(
            dump(after.render.find("tools").unwrap().unwrap()),
            dump(before.render.find("tools").unwrap().unwrap())
        );
        let earlier = rendered_messages(&before);
        let later = rendered_messages(&after);
        assert_eq!(later[..earlier.len()], earlier[..]);
        // The definition is rendered where the search returned it.
        let result = later.last().unwrap();
        assert!(result.contains(r#""role":"tool""#));
        assert!(result.contains(r#"<functions>\u000a<function>{\"type\": \"function\", \"function\": {\"name\": \"SendMessage\""#), "{result}");
        assert!(result.contains(r#"</function>\u000a</functions>"#));
    }
    let before = messages(&claude(&search_tools(false), &first), true).unwrap();
    let after = messages(&claude(&search_tools(true), &searched), true).unwrap();
    let head = |chat: &AdmittedChat| {
        let prompt = qwen4::render(&chat.render).unwrap().prompt;
        let end = position(&prompt, b"# Environment\n");
        prompt[..end].to_vec()
    };
    assert_eq!(head(&before), head(&after));
}

#[test]
fn a_search_result_only_shows_definitions_allowed_by_tool_choice() {
    let history = format!("{}{SEARCH_TURN}", claude_first_history());
    let mixed = history.replace(
        r#""tool_name":"SendMessage"}"#,
        r#""tool_name":"SendMessage"},{"type":"text","text":"1 match"}"#,
    );
    for (choice, count) in [
        (r#"{"type":"none"}"#, 0),
        (r#"{"type":"tool","name":"Bash"}"#, 0),
        (r#"{"type":"tool","name":"SendMessage"}"#, 1),
        (r#"{"type":"auto"}"#, 1),
        (r#"{"type":"any"}"#, 1),
    ] {
        let request = |turns| {
            claude(&search_tools(true), turns).replacen(
                '{',
                &format!(r#"{{"tool_choice":{choice},"#),
                1,
            )
        };
        for qwen4 in [true, false] {
            for turns in [&history, &mixed] {
                let chat = messages(&request(turns), qwen4).unwrap();
                let prompt = if qwen4 {
                    qwen4::render(&chat.render).unwrap().prompt
                } else {
                    flash_next_renderer().render(&chat.render).unwrap().prompt
                };
                let prompt = String::from_utf8(prompt).unwrap();
                assert_eq!(prompt.matches("Send a message.").count(), count, "{choice}");
                assert!(prompt.contains("select:SendMessage"));
                let result = rendered_messages(&chat).pop().unwrap();
                assert!(result.contains(r#""role":"tool""#));
                if turns == &mixed {
                    assert!(result.contains(r#""content":"1 match"#), "{result}");
                }
            }
            let broken =
                request(&history).replace(r#""tool_reference""#, r#""tool_reference","extra":1"#);
            assert!(refusal(messages(&broken, qwen4)).contains("field 'extra'"));
        }
    }
}

#[test]
fn a_compacted_search_leaves_one_definition_with_the_first_surviving_result() {
    let turn = r#",
    {"role":"assistant","content":[{"type":"tool_use","id":"msg","name":"SendMessage","input":{"to":"main","message":"hello"}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"msg","content":"sent"}]}"#;
    let first = claude_first_history();
    let repeated = format!("{turn}{}", turn.replace("\"msg\"", "\"again\""));
    for (choice, count) in [
        (r#"{"type":"none"}"#, 0),
        (r#"{"type":"tool","name":"Bash"}"#, 0),
        (r#"{"type":"tool","name":"SendMessage"}"#, 1),
        (r#"{"type":"auto"}"#, 1),
        (r#"{"type":"any"}"#, 1),
    ] {
        for qwen4 in [true, false] {
            for search in ["", SEARCH_TURN] {
                let history = format!("{first}{search}{repeated}");
                let body = claude(&search_tools(true), &history).replacen(
                    '{',
                    &format!(r#"{{"tool_choice":{choice},"#),
                    1,
                );
                let chat = messages(&body, qwen4).unwrap();
                let prompt = if qwen4 {
                    qwen4::render(&chat.render).unwrap().prompt
                } else {
                    flash_next_renderer().render(&chat.render).unwrap().prompt
                };
                let text = String::from_utf8(prompt).unwrap();
                assert_eq!(text.matches("Send a message.").count(), count, "{choice}");
                let rendered = rendered_messages(&chat);
                let result = &rendered[rendered.len() - 3];
                if search.is_empty() {
                    let next = body.replace(&repeated, &format!("{repeated}{SEARCH_TURN}"));
                    let after = messages(&next, qwen4).unwrap();
                    assert_eq!(rendered_messages(&after)[..rendered.len()], rendered);
                }
                assert!(result.contains(r#""content":"sent"#));
                assert_eq!(
                    result.contains("Send a message."),
                    search.is_empty() && count == 1 && !chat.named_tool_choice
                );
            }
        }
    }
}

#[test]
fn enum_and_const_values_must_meet_the_whole_intersection() {
    for (property, valid) in [
        (
            r#"{"type":"string","enum":["a","b"],"allOf":[{"pattern":"^a$"}]}"#,
            false,
        ),
        (
            r#"{"type":"string","pattern":"^a$","allOf":[{"enum":["a","b"]}]}"#,
            false,
        ),
        (
            r#"{"type":"string","allOf":[{"enum":["a","b"]},{"pattern":"^a$"}]}"#,
            false,
        ),
        (
            r#"{"type":"string","allOf":[{"pattern":"^a$"},{"const":"b"}]}"#,
            false,
        ),
        (
            r#"{"type":"string","pattern":"^a$","allOf":[{"enum":["a"]},{"const":"a"}]}"#,
            true,
        ),
    ] {
        let schema = format!(r#"{{"type":"object","properties":{{"p":{property}}}}}"#);
        let function = format!(r#"{{"type":"function","name":"t","parameters":{schema}}}"#);
        let tool = format!(r#"{{"name":"t","input_schema":{schema}}}"#);
        for qwen4 in [true, false] {
            for result in [
                responses(&codex(CODEX_FIRST_INPUT, &function, ""), qwen4),
                messages(&claude(&tool, &claude_first_history()), qwen4),
            ] {
                if valid {
                    result.unwrap();
                } else {
                    assert!(
                        refusal(result).contains("tool string does not match pattern"),
                        "{property}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_loaded_tool_can_be_selected_by_name() {
    let searched = format!("{}{SEARCH_TURN}", claude_first_history());
    let body = claude(&search_tools(true), &searched).replacen(
        '{',
        r#"{"tool_choice":{"type":"tool","name":"SendMessage"},"#,
        1,
    );
    for qwen4 in [true, false] {
        let chat = messages(&body, qwen4).unwrap();
        assert_eq!(names(&chat), ["SendMessage"]);
        let tools = chat.render.find("tools").unwrap().unwrap().array().unwrap();
        assert_eq!(tools.len(), 1);
        assert!(dump(&tools[0]).contains(r#""name":"SendMessage""#));
    }
}

#[test]
fn tool_references_share_an_expansion_limit_across_results() {
    let tools = search_tools(true).replace("Send a message.", &"x".repeat(16_384));
    let attempt = |count| {
        let mut history = claude_first_history();
        for i in 0..count {
            history.push_str(&SEARCH_TURN.replace("toolu_1_0", &format!("toolu_{i}_0")));
        }
        admit_messages_for_model(
            &parse(&claude(&tools, &history)),
            b"tokspur",
            ToolEnumValidation::Strict,
            ToolArgValidation::Strict,
            8_192,
            true,
            false,
        )
    };
    // Sixteen descriptions alone fill the 256 KiB budget, before the schemas and tags.
    attempt(15).unwrap();
    assert!(refusal(attempt(16)).contains("tool reference expansion bound"));
}

#[test]
fn all_of_intersects_parent_and_branch_bounds() {
    for (property, valid) in [
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000,"multipleOf":0.5},{"exclusiveMaximum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001}]}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000,"multipleOf":0.5},{"exclusiveMaximum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002}]}"#,
            true,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000},{"exclusiveMaximum":10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001}]}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":-1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001,"multipleOf":0.5},{"exclusiveMaximum":-1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000}]}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":-1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002,"multipleOf":0.5},{"exclusiveMaximum":-1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000}]}"#,
            true,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0,"allOf":[{"multipleOf":99999999999999999},{"multipleOf":99999999999999997},{"multipleOf":99999999999999991},{"multipleOf":99999999999999989},{"multipleOf":99999999999999983},{"multipleOf":99999999999999979},{"multipleOf":99999999999999977},{"multipleOf":99999999999999973}]}"#,
            false,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0,"allOf":[{"multipleOf":9999999999999999},{"multipleOf":9999999999999997},{"multipleOf":9999999999999991},{"multipleOf":9999999999999989},{"multipleOf":9999999999999983},{"multipleOf":9999999999999979},{"multipleOf":9999999999999973},{"multipleOf":9999999999999967}]}"#,
            true,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":1e299,"multipleOf":1e289},{"exclusiveMaximum":1.01e299}]}"#,
            true,
        ),
        (
            r#"{"type":"number","allOf":[{"exclusiveMinimum":0},{"exclusiveMaximum":4e-324}]}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":1.00000000000000001e300,"multipleOf":1.00000000000000001e300}"#,
            true,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":1e300,"multipleOf":1e300}"#,
            false,
        ),
        (
            r#"{"type":"number","exclusiveMaximum":-1e300,"multipleOf":1e300}"#,
            false,
        ),
        (
            r#"{"type":"number","maximum":-1.00000000000000001e300,"multipleOf":1.00000000000000001e300}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":0.1,"maximum":0.5,"multipleOf":0.6}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"minimum":0.1,"multipleOf":0.2},{"maximum":0.5,"multipleOf":0.3}]}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"minimum":0.1,"multipleOf":0.2},{"maximum":0.6,"multipleOf":0.3}]}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":-0.6,"exclusiveMaximum":0,"multipleOf":0.2,"allOf":[{"multipleOf":0.3}]}"#,
            true,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":-0.6,"exclusiveMaximum":0,"multipleOf":0.2,"allOf":[{"multipleOf":0.3}]}"#,
            false,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0.6,"exclusiveMaximum":1.2,"multipleOf":0.6}"#,
            false,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0.6,"exclusiveMaximum":1.2000000000000000001,"multipleOf":0.6}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":0.01,"maximum":1.49,"multipleOf":0.125,"allOf":[{"multipleOf":0.3}]}"#,
            false,
        ),
        (
            r#"{"type":"number","minimum":1.5,"maximum":1.5,"multipleOf":0.125,"allOf":[{"multipleOf":0.3}]}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":-1e-300,"maximum":1e-300,"multipleOf":1e300}"#,
            true,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0,"multipleOf":1e300,"allOf":[{"multipleOf":3e-300}]}"#,
            false,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":0,"multipleOf":1e300,"allOf":[{"multipleOf":5e-300}]}"#,
            true,
        ),
        (
            r#"{"type":"number","exclusiveMinimum":9e299,"maximum":1e300,"multipleOf":1e-300}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":1e-300,"maximum":1e-300,"multipleOf":3e-301}"#,
            false,
        ),
        (
            r#"{"type":"number","minimum":0,"maximum":0,"multipleOf":3e-301}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":1,"maximum":1e32,"multipleOf":999999999999999999,"allOf":[{"multipleOf":999999999999999998}]}"#,
            false,
        ),
        (
            r#"{"type":"number","minimum":999999999999999997000000000000000002,"maximum":999999999999999997000000000000000002,"multipleOf":999999999999999999,"allOf":[{"multipleOf":999999999999999998}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":1,"maximum":5,"multipleOf":6}"#,
            false,
        ),
        (
            r#"{"type":"integer","allOf":[{"minimum":1,"multipleOf":2},{"maximum":5,"multipleOf":3}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","allOf":[{"minimum":1,"multipleOf":2},{"maximum":6,"multipleOf":3}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":-14,"maximum":-1,"multipleOf":1.5,"allOf":[{"multipleOf":25e-1}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","minimum":-15,"maximum":-1,"multipleOf":1.5,"allOf":[{"multipleOf":25e-1}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":6,"maximum":6,"multipleOf":1.2,"allOf":[{"multipleOf":3e-1}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":1,"maximum":1,"multipleOf":0.125}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":1,"exclusiveMaximum":30,"multipleOf":3e1}"#,
            false,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":0,"multipleOf":1e300}"#,
            false,
        ),
        (
            r#"{"type":"integer","minimum":0,"maximum":0,"multipleOf":1e300}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":1,"multipleOf":9007199254740991,"allOf":[{"multipleOf":9007199254740990}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","minimum":-1,"maximum":1,"multipleOf":9007199254740991,"allOf":[{"multipleOf":9007199254740990}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":9007199254740991,"multipleOf":9007199254740991}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":0.1,"maximum":0.9,"multipleOf":0.5}"#,
            true,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":1}"#,
            false,
        ),
        (
            r#"{"type":"integer","allOf":[{"exclusiveMinimum":0},{"exclusiveMaximum":1}]}"#,
            false,
        ),
        (r#"{"type":"integer","minimum":0.1,"maximum":0.9}"#, false),
        (
            r#"{"type":"integer","minimum":-1e300,"maximum":1e300}"#,
            true,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":9007199254740991}"#,
            false,
        ),
        (
            r#"{"type":"integer","minimum":9007199254740990.99,"maximum":9007199254740991}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":9007199254740991.00000000000001}"#,
            false,
        ),
        (r#"{"type":"integer","maximum":-9007199254740992}"#, false),
        (
            r#"{"type":"integer","exclusiveMaximum":-9007199254740991}"#,
            false,
        ),
        (r#"{"type":"integer","maximum":-9007199254740990.99}"#, true),
        (r#"{"type":"integer","minimum":1e300}"#, false),
        (r#"{"type":"integer","maximum":-1e300}"#, false),
        (
            r#"{"type":"integer","minimum":-0.9,"allOf":[{"maximum":-0.1}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":-1,"allOf":[{"maximum":-1e-300}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":-1e-300,"exclusiveMaximum":1e-300}"#,
            true,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":-0,"maximum":1e-300}"#,
            false,
        ),
        (
            r#"{"type":"integer","minimum":0.999999999999999999,"exclusiveMaximum":1.000000000000000001}"#,
            true,
        ),
        (
            r#"{"type":"integer","minimum":0.000000000000000001,"allOf":[{"exclusiveMaximum":1.0}]}"#,
            false,
        ),
        (
            r#"{"type":"integer","allOf":[{"maximum":-0.1},{"minimum":-1.1}]}"#,
            true,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":-3.00,"exclusiveMaximum":-20e-1}"#,
            false,
        ),
        (
            r#"{"type":"integer","exclusiveMinimum":-101e-2,"maximum":-1}"#,
            true,
        ),
        (
            r#"{"type":"integer","allOf":[{"minimum":2},{"maximum":1}]}"#,
            false,
        ),
        (
            r#"{"type":"number","maximum":1,"allOf":[{"exclusiveMinimum":1}]}"#,
            false,
        ),
        (
            r#"{"type":"string","allOf":[{"maxLength":3},{"minLength":4}]}"#,
            false,
        ),
        (
            r#"{"type":"number","allOf":[{"minimum":1},{"maximum":1.0}]}"#,
            true,
        ),
        (
            r#"{"type":"number","minimum":1,"allOf":[{"exclusiveMaximum":1.0000000000000000001}]}"#,
            true,
        ),
        (
            r#"{"type":"string","allOf":[{"minLength":3},{"maxLength":3}]}"#,
            true,
        ),
    ] {
        let schema =
            format!(r#"{{"type":"object","properties":{{"x":{property}}},"required":["x"]}}"#);
        let function = format!(r#"{{"type":"function","name":"f","parameters":{schema}}}"#);
        let tool = format!(r#"{{"name":"f","input_schema":{schema}}}"#);
        for qwen4 in [true, false] {
            for result in [
                responses(&codex(CODEX_FIRST_INPUT, &function, ""), qwen4),
                messages(&claude(&tool, &claude_first_history()), qwen4),
            ] {
                if valid {
                    result.unwrap();
                } else {
                    assert!(
                        refusal(result).contains("inverted schema bounds"),
                        "{property}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_loaded_tool_is_validated_like_any_other() {
    let call = |to: &str| {
        format!(
            r#"{}{SEARCH_TURN},
    {{"role":"assistant","content":[{{"type":"tool_use","id":"toolu_2_0","name":"SendMessage","input":{{"to":{to},"message":"hello"}}}}]}},
    {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_2_0","content":"sent"}}]}}"#,
            claude_first_history()
        )
    };
    messages(&claude(&search_tools(true), &call(r#""main""#)), true).unwrap();
    // Both `allOf` patterns bind: no line break, and at most 300 characters.
    assert!(messages(&claude(&search_tools(true), &call(r#""a\nb""#)), true).is_err());
    let long = format!(r#""{}""#, "x".repeat(301));
    assert!(messages(&claude(&search_tools(true), &call(&long)), true).is_err());
    assert!(messages(&claude(&search_tools(true), &call("7")), true).is_err());

    // A deferred tool that history already calls counts as loaded even when the search result is gone.
    let compacted = call(r#""main""#).replace(SEARCH_TURN, "");
    let chat = messages(&claude(&search_tools(true), &compacted), true).unwrap();
    assert_eq!(names(&chat), ["Bash", "ToolSearch", "SendMessage"]);

    // A loaded tool satisfies an "any" choice even when no tools appear at the start of the prompt.
    let any = |tools: &str, history: &str| {
        claude(tools, history).replacen('{', r#"{"tool_choice":{"type":"any"},"#, 1)
    };
    let search = TOOL_SEARCH_TOOL.replacen('{', r#"{"defer_loading":true,"#, 1);
    let deferred = format!("{search},{SEND_MESSAGE_TOOL}");
    let first = claude_first_history();
    let searched = format!("{first}{SEARCH_TURN}");
    for qwen4 in [true, false] {
        let chat = messages(&any(SEND_MESSAGE_TOOL, &compacted), qwen4).unwrap();
        assert_eq!(names(&chat), ["SendMessage"]);
        assert_eq!(chat.tool_choice, b"required");
        assert_eq!(dump(chat.render.find("tools").unwrap().unwrap()), "[]");
        let chat = messages(&any(&deferred, &searched), qwen4).unwrap();
        assert_eq!(names(&chat), ["ToolSearch", "SendMessage"]);
        assert_eq!(dump(chat.render.find("tools").unwrap().unwrap()), "[]");
        assert_eq!(
            refusal(messages(&any(&deferred, &first), qwen4)),
            "tool_choice: tool choice requires tools"
        );
    }

    let schema = parse(r#"{"type":"string","allOf":[{"pattern":"^[^\\n\\r]*$"},{"maxLength":3}]}"#);
    validate_tool_value(&schema, &parse(r#""abc""#)).unwrap();
    assert!(validate_tool_value(&schema, &parse(r#""abcd""#)).is_err());
    assert!(validate_tool_value(&schema, &parse(r#""a\nb""#)).is_err());
}

#[test]
fn a_claude_session_outlives_a_tool_it_has_loaded_and_called() {
    let history = format!(
        r#"{}{SEARCH_TURN},
    {{"role":"assistant","content":[{{"type":"tool_use","id":"toolu_2_0","name":"SendMessage","input":{{"to":"main","message":"hello"}}}}]}},
    {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_2_0","content":"sent"}}]}}"#,
        claude_first_history()
    );
    for qwen4 in [true, false] {
        // The tool has gone: its definition cannot be shown again, but the search and the call stay.
        let chat = messages(&claude(&search_tools(false), &history), qwen4).unwrap();
        assert_eq!(names(&chat), ["Bash", "ToolSearch"]);
        assert_eq!(chat.notes.unlisted_tool_calls, 1);
        assert_eq!(chat.notes.tool_references_ignored, 1);
        assert_eq!(chat.notes.tools_loaded, 0);
        let rendered = rendered_messages(&chat);
        assert!(
            rendered
                .iter()
                .any(|m| m.contains(r#""name":"SendMessage""#))
        );
        assert!(!rendered.iter().any(|m| m.contains("<functions>")));

        // No tools at all.
        let chat = messages(&claude("", &history), qwen4).unwrap();
        assert!(chat.names.is_empty());
        assert_eq!(chat.notes.unlisted_tool_calls, 2);

        // Now sent without `defer_loading`: it is declared at the start of the prompt instead.
        let eager = search_tools(true).replacen(r#","defer_loading":true"#, "", 1);
        let chat = messages(&claude(&eager, &history), qwen4).unwrap();
        assert_eq!(names(&chat), ["Bash", "SendMessage", "ToolSearch"]);
        assert_eq!(chat.notes.unlisted_tool_calls, 0);
        assert_eq!(chat.notes.tool_references_ignored, 1);
    }
}

#[test]
fn a_tool_reference_that_names_no_deferred_tool_adds_nothing() {
    let history = |reference: &str| {
        format!(
            "{}{}",
            claude_first_history(),
            SEARCH_TURN.replace(
                r#"{"type":"tool_reference","tool_name":"SendMessage"}"#,
                reference
            )
        )
    };
    let admit = |reference: &str| messages(&claude(&search_tools(true), &history(reference)), true);
    let with = |reference: &str| refusal(admit(reference));
    // A tool the request does not list, and one that is already at the top of the prompt.
    for name in ["Missing", "Bash"] {
        let reference = format!(r#"{{"type":"tool_reference","tool_name":"{name}"}}"#);
        let chat = admit(&reference).unwrap();
        assert_eq!(names(&chat), ["Bash", "ToolSearch"]);
        assert_eq!(chat.notes.tool_references_ignored, 1);
        assert!(
            rendered_messages(&chat)
                .last()
                .unwrap()
                .contains(r#""content":"""#)
        );
        // One that names a deferred tool still brings its definition.
        let both = format!(r#"{reference},{{"type":"tool_reference","tool_name":"SendMessage"}}"#);
        let chat = admit(&both).unwrap();
        assert_eq!(names(&chat), ["Bash", "ToolSearch", "SendMessage"]);
        assert_eq!(chat.notes.tool_references_ignored, 1);
        assert!(
            rendered_messages(&chat)
                .last()
                .unwrap()
                .contains(r#""content":"<functions>\u000a<function>"#)
        );
    }
    assert!(with(r#"{"type":"tool_reference","tool_name":7}"#).contains("messages[3]"));
    assert!(with(r#"{"type":"tool_reference"}"#).contains("field 'tool_name'"));
    assert!(
        with(r#"{"type":"tool_reference","tool_name":"SendMessage","extra":1}"#)
            .contains("field 'extra'")
    );

    // Text and references in one result: text first, then the definitions.
    let mixed = history(
        r#"{"type":"text","text":"1 match"},{"type":"tool_reference","tool_name":"SendMessage"}"#,
    );
    let chat = messages(&claude(&search_tools(true), &mixed), true).unwrap();
    assert!(
        rendered_messages(&chat)
            .last()
            .unwrap()
            .contains(r#"1 match\u000a<functions>\u000a<function>"#)
    );

    // Only text blocks introduce separators, even when a reference precedes the first one.
    for model in [true, false] {
        let result =
            |parts: &str| messages(&claude(&search_tools(true), &history(parts)), model).unwrap();
        let text = r#"{"type":"text","text":"1 match"}"#;
        let empty = r#"{"type":"text","text":""}"#;
        let plain = result(text);
        for name in ["Missing", "Bash", "SendMessage"] {
            let reference = format!(r#"{{"type":"tool_reference","tool_name":"{name}"}}"#);
            let first = result(&format!("{reference},{text}"));
            let last = result(&format!("{text},{reference}"));
            assert_eq!(rendered_messages(&first), rendered_messages(&last));
            assert_eq!(prompt(&first, model), prompt(&last, model));
            if name != "SendMessage" {
                assert_eq!(prompt(&first, model), prompt(&plain, model));
            }
        }
        let with_empty = result(&format!("{empty},{text}"));
        assert!(
            rendered_messages(&with_empty)
                .last()
                .unwrap()
                .contains(r#""content":"\u000a1 match""#)
        );
    }
}

#[test]
fn all_of_narrows_a_scalar() {
    let tool = |property: &str| {
        format!(
            r#"{{"type":"function","name":"t","parameters":{{"type":"object","properties":{{"p":{property}}}}}}}"#
        )
    };
    let with = |property: &str| {
        refusal(responses(
            &codex(CODEX_FIRST_INPUT, &tool(property), ""),
            true,
        ))
    };
    responses(
        &codex(
            CODEX_FIRST_INPUT,
            &tool(r#"{"type":"integer","allOf":[{"minimum":0},{"type":"integer","maximum":9}]}"#),
            "",
        ),
        true,
    )
    .unwrap();
    assert_eq!(
        with(r#"{"type":"object","properties":{},"allOf":[{"required":[]}]}"#),
        "tools[0].properties.p: allOf is supported on scalar schemas only"
    );
    assert_eq!(
        with(r#"{"type":"string","allOf":[{"type":"integer"}]}"#),
        "tools[0].properties.p.allOf[0]: allOf branch changes the type"
    );
    assert_eq!(
        with(r#"{"type":"string","allOf":[{"anyOf":[{"type":"string"}]}]}"#),
        "tools[0].properties.p.allOf[0]: nested schema combination in allOf"
    );
    assert_eq!(
        with(r#"{"type":"string","allOf":[]}"#),
        "tools[0].properties.p: schema intersection bound"
    );
    // A branch is admitted as a schema of the parent's type, so a keyword for another type is refused.
    assert_eq!(
        with(r#"{"type":"string","allOf":[{"minimum":1}]}"#),
        "tools[0].properties.p.allOf[0]: numeric bound on other schema type"
    );
    assert!(with(r#"{"allOf":[{"type":"string"}]}"#).contains("field 'allOf'"));
}

#[test]
fn loaded_tool_count_follows_tool_choice() {
    let search = TOOL_SEARCH_TOOL.replacen('{', r#"{"defer_loading":true,"#, 1);
    let tools = format!("{BASH_TOOL},{search},{SEND_MESSAGE_TOOL},{DEFERRED_TOOL}");
    let body = claude(&tools, &format!("{}{SEARCH_TURN}", claude_first_history()));
    for (choice, count) in [
        (r#"{"type":"none"}"#, 0),
        (r#"{"type":"tool","name":"Bash"}"#, 0),
        (r#"{"type":"tool","name":"SendMessage"}"#, 1),
        (r#"{"type":"auto"}"#, 2),
        (r#"{"type":"any"}"#, 2),
    ] {
        let request = body.replacen('{', &format!(r#"{{"tool_choice":{choice},"#), 1);
        for qwen4 in [true, false] {
            let chat = messages(&request, qwen4).unwrap();
            assert_eq!(chat.notes.tools_loaded, count, "{choice}");
            assert_eq!(chat.notes.tools_deferred, 1, "{choice}");
        }
    }
}

#[test]
fn declared_namespace_members_follow_tool_choice() {
    let tools = format!("{EXEC_TOOL},{MCP_NAMESPACE},{NAMESPACE_TOOL}");
    let body = codex(CODEX_FIRST_INPUT, &tools, "");
    for (choice, count) in [
        (r#""auto""#, 2),
        (r#""none""#, 0),
        (r#"{"type":"function","name":"exec_command"}"#, 0),
        (r#"{"type":"function","name":"mcp__probe__echo"}"#, 1),
    ] {
        let request = body.replace(
            r#""tool_choice":"auto""#,
            &format!(r#""tool_choice":{choice}"#),
        );
        for qwen4 in [true, false] {
            let chat = responses(&request, qwen4).unwrap();
            assert_eq!(chat.notes.namespace_members_declared, count, "{choice}");
            assert_eq!(chat.namespaced.len(), count as usize);
            assert!(
                chat.namespaced
                    .iter()
                    .all(|tool| chat.names.contains(&tool.qualified))
            );
        }
    }
}

#[test]
fn admission_notes_count_what_was_ignored_or_left_out() {
    // Codex as sent: the metadata is ignored and the one namespace member is declared.
    let chat = responses(&codex_as_sent(CODEX_FIRST_INPUT), true).unwrap();
    assert_eq!(
        chat.notes,
        AdmissionNotes {
            client_metadata_ignored: true,
            namespace_members_declared: 1,
            thinking_cap: 1024,
            ..AdmissionNotes::default()
        }
    );
    let odd = MCP_NAMESPACE.replace(
        r#"{"type":"function","name":"echo""#,
        r#"{"type":"function","name":"has space","parameters":{"type":"object","properties":{}}},{"type":"function","name":"echo""#,
    );
    let chat = responses(&codex(CODEX_FIRST_INPUT, &odd, ""), true).unwrap();
    assert_eq!(chat.notes.namespace_members_declared, 1);
    assert_eq!(chat.notes.namespace_members_unnameable, 1);

    // Claude Code as sent: one deferred tool is left out and one system message is late.
    for (qwen4, hoisted) in [(true, false), (false, true)] {
        let chat = messages(&claude_as_sent(&claude_first_history()), qwen4).unwrap();
        assert_eq!(
            chat.notes,
            AdmissionNotes {
                tools_deferred: 1,
                late_system_messages: 1,
                late_system_hoisted: hoisted,
                thinking_cap: 2048,
                ..AdmissionNotes::default()
            }
        );
    }
    let searched = format!("{}{SEARCH_TURN}", claude_first_history());
    let chat = messages(&claude(&search_tools(true), &searched), true).unwrap();
    assert_eq!(chat.notes.tools_loaded, 1);
    assert_eq!(chat.notes.tools_deferred, 1);

    // Nothing to note on a request that uses none of these and leaves thinking off.
    let plain = claude(BASH_TOOL, CLAUDE_USER_TURN).replacen(
        r#""output_config":{"effort":"high"},"#,
        "",
        1,
    );
    assert!(!messages(&plain, true).unwrap().notes.any());
    let plain = codex(CODEX_FIRST_INPUT, EXEC_TOOL, "").replacen(
        r#""effort":"low""#,
        r#""effort":"none""#,
        1,
    );
    assert!(!responses(&plain, true).unwrap().notes.any());
}

#[test]
fn the_timing_record_carries_admission_notes_only_when_there_are_any() {
    let now = Instant::now();
    let timing = RequestTiming::new(now, now, true);
    let record = |admission: AdmissionNotes| {
        let phases = PhaseStamps {
            admission,
            ..PhaseStamps::default()
        };
        timing.record(Some(b"resp_1"), Outcome::Ok, &phases, now)
    };

    let quiet = record(AdmissionNotes::default());
    assert!(quiet.find("admission").unwrap().is_none());
    // Absent, not unavailable: `admission_us` is a different member.
    assert!(!dump(quiet.find("unavailable").unwrap().unwrap()).contains(r#""admission""#));

    let noted = record(AdmissionNotes {
        client_metadata_ignored: true,
        context_management_ignored: true,
        thinking_display_ignored: true,
        thinking_cap: 4096,
        tools_deferred: 1,
        tools_loaded: 2,
        namespace_members_declared: 3,
        namespace_members_unnameable: 4,
        unlisted_tool_calls: 5,
        tool_references_ignored: 6,
        late_system_messages: 7,
        late_system_hoisted: true,
    });
    assert_eq!(
        dump(noted.find("admission").unwrap().unwrap()),
        r#"{"client_metadata_ignored":true,"context_management_ignored":true,"thinking_display_ignored":true,"thinking_cap":4096,"tools_deferred":1,"tools_loaded":2,"namespace_members_declared":3,"namespace_members_unnameable":4,"unlisted_tool_calls":5,"tool_references_ignored":6,"late_system_messages":7,"late_system_hoisted":true}"#
    );
    // The record is still schema 1: the member is optional, like the others that appear only when set.
    assert_eq!(dump(noted.find("schema").unwrap().unwrap()), "1");

    // Whether the limit closed the reasoning is a member of its own, written only when it did.
    assert!(noted.find("thinking_closed").unwrap().is_none());
    let closed = timing.record(
        Some(b"resp_1"),
        Outcome::Ok,
        &PhaseStamps {
            thinking_closed: true,
            ..PhaseStamps::default()
        },
        now,
    );
    assert_eq!(
        dump(closed.find("thinking_closed").unwrap().unwrap()),
        "true"
    );
}

#[test]
fn an_untyped_property_is_any_value_on_responses_and_messages() {
    let untyped = r#"{"description":"Anything."}"#;
    let tool = |property: &str| {
        format!(
            r#"{{"type":"function","name":"t","parameters":{{"type":"object","properties":{{"args":{property}}}}}}}"#
        )
    };
    let chat = responses(&codex(CODEX_FIRST_INPUT, &tool(untyped), ""), true).unwrap();
    assert!(matches!(
        chat.manifest[0].parameters[0].r#type,
        ParameterType::JsonValue
    ));
    // Under an array and inside a union.
    responses(
        &codex(
            CODEX_FIRST_INPUT,
            &tool(r#"{"type":"array","items":{}}"#),
            "",
        ),
        true,
    )
    .unwrap();
    responses(
        &codex(
            CODEX_FIRST_INPUT,
            &tool(r#"{"anyOf":[{"type":"null"},{"title":"Any"}]}"#),
            "",
        ),
        true,
    )
    .unwrap();

    // A constraint without a type is not something this server would enforce.
    let with = |property: &str| {
        refusal(responses(
            &codex(CODEX_FIRST_INPUT, &tool(property), ""),
            true,
        ))
    };
    assert!(with(r#"{"enum":["a","b"]}"#).contains("field 'enum'"));
    assert!(with(r#"{"minimum":1}"#).contains("field 'minimum'"));
    assert!(with(r#"{"properties":{}}"#).contains("field 'properties'"));
    // The parameters themselves must still be an object schema.
    let bare = r#"{"type":"function","name":"t","parameters":{"description":"x"}}"#;
    assert_eq!(
        refusal(responses(&codex(CODEX_FIRST_INPUT, bare, ""), true)),
        "tools[0]: function parameters must be object"
    );

    for value in [
        r#""text""#,
        "7",
        "true",
        "null",
        r#"{"a":[1,{"b":null}]}"#,
        "[]",
    ] {
        validate_tool_value(&parse(untyped), &parse(value)).unwrap();
    }
}

#[test]
fn chat_completions_admits_the_same_schemas() {
    // The C++ oracle admits them too, so the differential tests still compare like with like.
    for property in [
        r#"{"description":"Anything."}"#,
        r#"{"type":"string","allOf":[{"maxLength":3}]}"#,
    ] {
        let request = parse(&format!(
            r#"{{"model":"tokspur","messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"t","parameters":{{"type":"object","properties":{{"p":{property}}}}}}}}}]}}"#
        ));
        admit_chat(&request, b"tokspur").unwrap();
    }
}

#[test]
fn chat_history_keeps_untyped_strings_distinct_after_tool_choice() {
    let body = r#"{"model":"tokspur","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{},"text":{"type":"string"}}}}}],"messages":[
        {"role":"user","content":"Use f"},
        {"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":\"true\",\"text\":\"true\"}"}}]},
        {"role":"tool","tool_call_id":"a","content":"ok"}]}"#;
    for choice in ["auto", "none"] {
        let request = parse(&body.replacen('{', &format!(r#"{{"tool_choice":"{choice}","#), 1));
        let chat = admit_chat(&request, b"tokspur").unwrap();
        for rendered in [
            flash_next_renderer().render(&chat.render),
            qwen4::render(&chat.render),
        ] {
            let prompt = String::from_utf8(rendered.unwrap().prompt).unwrap();
            assert!(prompt.contains("<parameter=x>\n\"true\"\n</parameter>"));
            assert!(prompt.contains("<parameter=text>\ntrue\n</parameter>"));
        }
    }
}

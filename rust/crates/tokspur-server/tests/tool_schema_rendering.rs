use tokspur_json::parse_json;
use tokspur_server::admission::{ToolArgValidation, ToolEnumValidation, validate_tool_value};
use tokspur_server::protocols::{admit_messages_for_model, admit_responses_for_model};
use tokspur_text::chat::{ChatRenderer, ChatStrings, qwen4, template_json};

fn template() -> ChatStrings {
    ChatStrings {
        reasoning_xhigh: b"XHIGH".to_vec(),
        reasoning_low: b"LOW".to_vec(),
        tools_header: b"# Tools\n\n<tools>".to_vec(),
        tool_instructions: b"\n\nINSTRUCTIONS".to_vec(),
    }
}

#[test]
fn declared_and_deferred_tools_show_the_exact_bounds_used_for_validation() {
    let schema = r#"{
        "type":"object","required":["x","y"],"properties":{
            "x":{"type":"number","exclusiveMinimum":0.6,"exclusiveMaximum":1.2000000000000000001,"multipleOf":0.6},
            "y":{"type":"number","allOf":[{"minimum":1.0000000000000001},{"maximum":1.0000000000000001}]}
        }
    }"#;
    let request = |body: &str| parse_json(body.replace("SCHEMA", schema).as_bytes()).unwrap();
    let plain = request(
        r#"{"model":"tokspur","max_tokens":64,"messages":[{"role":"user","content":"Use f"}],"tools":[{"name":"f","input_schema":SCHEMA}]}"#,
    );
    let deferred = request(
        r#"{
        "model":"tokspur","max_tokens":64,"messages":[
            {"role":"user","content":"Use f"},
            {"role":"assistant","content":[{"type":"tool_use","id":"tr","name":"ToolSearch","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"tr","content":[{"type":"tool_reference","tool_name":"f"}]}]}
        ],
        "tools":[{"name":"ToolSearch","input_schema":{"type":"object"}},{"name":"f","defer_loading":true,"input_schema":SCHEMA}]
    }"#,
    );
    let responses = request(
        r#"{"model":"tokspur","input":"Use f","tools":[{"type":"function","name":"f","parameters":SCHEMA}]}"#,
    );
    let flash = ChatRenderer::new(template()).unwrap();

    let valid = parse_json(br#"{"x":1.2,"y":1.0000000000000001}"#).unwrap();
    let rounded = parse_json(br#"{"x":1.2,"y":1.0}"#).unwrap();
    assert_eq!(
        template_json(&valid).unwrap(),
        template_json(&rounded).unwrap()
    );
    for qwen in [false, true] {
        let enums = ToolEnumValidation::Strict;
        let args = ToolArgValidation::Strict;
        let messages = |body| {
            admit_messages_for_model(body, b"tokspur", enums, args, 65_536, qwen, false).unwrap()
        };
        let response =
            admit_responses_for_model(&responses, b"tokspur", enums, args, 65_536, qwen).unwrap();
        for chat in [messages(&plain), messages(&deferred), response] {
            let tool = chat.schemas.last().unwrap();
            validate_tool_value(tool, &valid).unwrap();
            assert!(validate_tool_value(tool, &rounded).is_err());
            let rendered = if qwen {
                qwen4::render(&chat.render)
            } else {
                flash.render(&chat.render)
            }
            .unwrap();
            let prompt = String::from_utf8(rendered.prompt).unwrap();
            assert!(prompt.contains(r#""exclusiveMaximum": 1.2000000000000000001,"#));
            assert!(prompt.contains(r#""minimum": 1.0000000000000001}"#));
            assert!(prompt.contains(r#""maximum": 1.0000000000000001}"#));
        }
    }
}

#[test]
fn a_loaded_tool_uses_its_parameter_types_in_history_without_a_header() {
    let body = parse_json(br#"{
        "model":"tokspur","max_tokens":64,"messages":[
            {"role":"user","content":"Use f"},
            {"role":"assistant","content":[{"type":"tool_use","id":"tr","name":"ToolSearch","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"tr","content":[{"type":"tool_reference","tool_name":"f"}]}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"call","name":"f","input":{"x":"true","text":"true"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call","content":"ok"}]}
        ],
        "tools":[{"name":"ToolSearch","input_schema":{"type":"object"}},
                 {"name":"f","defer_loading":true,"input_schema":{"type":"object","properties":{"x":{},"text":{"type":"string"}}}}]
    }"#).unwrap();
    for qwen in [false, true] {
        let chat = admit_messages_for_model(
            &body,
            b"tokspur",
            ToolEnumValidation::Strict,
            ToolArgValidation::Strict,
            65_536,
            qwen,
            false,
        )
        .unwrap();
        assert_eq!(
            chat.render
                .find("tools")
                .unwrap()
                .unwrap()
                .array()
                .unwrap()
                .len(),
            1
        );
        let output = if qwen {
            qwen4::render(&chat.render)
        } else {
            ChatRenderer::new(template()).unwrap().render(&chat.render)
        }
        .unwrap();
        let prompt = String::from_utf8(output.prompt).unwrap();
        assert!(prompt.contains("<parameter=x>\n\"true\"\n</parameter>"));
        assert!(prompt.contains("<parameter=text>\ntrue\n</parameter>"));
    }
}

//! Native Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`) and OpenAI Responses (`/v1/responses`) admission, canonical lowering, and buffered/SSE response formatting.

use std::collections::BTreeSet;

use tokspur_json::{Json, Kind, parse_json};
use tokspur_text::response::{ParameterSpec, ToolSpec};

use crate::admission::{
    AdmissionError, AdmittedChat, DUMP_GROWTH, ToolArgValidation, ToolEnumValidation,
    admit_stop_sequences, context_request_limits, field, history, keys, number, parameter_type,
    real, require, safe_name, schema_admit, schema_type, short_escape_savings,
};

type Result<T> = std::result::Result<T, AdmissionError>;

/// Which HTTP wire dialect a generation request speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApiProtocol {
    #[default]
    ChatCompletions,
    AnthropicMessages,
    OpenAiResponses,
}

impl ApiProtocol {
    /// Generates a response identifier matching the endpoint's convention (`chatcmpl-...`, `msg_...`, `resp_...`).
    pub fn format_response_id(self, hex32: &str) -> String {
        match self {
            Self::ChatCompletions => format!("chatcmpl-{hex32}"),
            Self::AnthropicMessages => format!("msg_{hex32}"),
            Self::OpenAiResponses => format!("resp_{hex32}"),
        }
    }

    /// Formats a tool-call identifier for the endpoint (`<resp>_call_<i>`, `toolu_..._<i>`, `call_..._<i>`).
    pub fn format_tool_call_id(self, response_id: &[u8], ordinal: usize) -> Vec<u8> {
        match self {
            Self::ChatCompletions => {
                let mut id = response_id.to_vec();
                id.extend_from_slice(format!("_call_{ordinal}").as_bytes());
                id
            }
            Self::AnthropicMessages => {
                let suffix = response_id.strip_prefix(b"msg_").unwrap_or(response_id);
                let mut id = b"toolu_".to_vec();
                id.extend_from_slice(suffix);
                id.extend_from_slice(format!("_{ordinal}").as_bytes());
                id
            }
            Self::OpenAiResponses => {
                let suffix = response_id.strip_prefix(b"resp_").unwrap_or(response_id);
                let mut id = b"call_".to_vec();
                id.extend_from_slice(suffix);
                id.extend_from_slice(format!("_{ordinal}").as_bytes());
                id
            }
        }
    }

    /// Default terse HTTP `400` message when `--diagnostic-errors` is `off`.
    pub const fn default_bad_request_message(self) -> &'static [u8] {
        match self {
            Self::ChatCompletions => b"invalid chat request",
            Self::AnthropicMessages => b"invalid messages request",
            Self::OpenAiResponses => b"invalid responses request",
        }
    }
}

/// Builds Anthropic's `{"type":"error","error":{"type":"...","message":"..."}}` error envelope.
pub fn anthropic_error_json(message: &[u8], kind: &str) -> Json {
    let mapped_kind = match kind {
        "queue_full" | "server_busy" => "rate_limit_error",
        "worker_unavailable" | "host_memory_pressure" => "overloaded_error",
        "not_found" => "not_found_error",
        "origin_refused" => "permission_error",
        "authentication_error" => "authentication_error",
        "invalid_request_error" | "http_error" | "unsupported_media_type" => {
            "invalid_request_error"
        }
        _ => "api_error",
    };
    Json::new_object([
        ("type", Json::from("error")),
        (
            "error",
            Json::new_object([
                ("type", Json::from(mapped_kind)),
                ("message", Json::from(message)),
            ]),
        ),
    ])
}

/// Validated tool call produced at the end of generation.
#[derive(Debug, Clone)]
pub struct CompletedToolCall {
    pub id: Vec<u8>,
    pub name: Vec<u8>,
    pub arguments_object: Json,
    pub arguments_json: Vec<u8>,
}

/// Validates an optional Anthropic `cache_control` hint (`{"type": "ephemeral", "ttl"?: ...}`).
fn admit_cache_control(value: Option<&Json>) -> Result<()> {
    let Some(cc) = value else {
        return Ok(());
    };
    if cc.is_null() {
        return Ok(());
    }
    (|| -> Result<()> {
        keys(cc, &["type", "ttl"])?;
        require(
            field(cc, "type")?.string()? == b"ephemeral",
            "unsupported cache_control type",
        )?;
        if let Some(ttl) = cc.find("ttl")?
            && !ttl.is_null()
        {
            require(
                matches!(ttl.string()?, b"5m" | b"1h"),
                "unsupported cache_control ttl",
            )?;
        }
        Ok(())
    })()
    .map_err(|e| e.in_scope("cache_control"))
}

fn collapse_text_parts(parts: Vec<Json>) -> Json {
    if parts.is_empty() {
        Json::from("")
    } else if parts.len() == 1 {
        if let Ok(Some(txt)) = parts[0].find("text") {
            txt.clone()
        } else {
            Json::Array(parts)
        }
    } else {
        Json::Array(parts)
    }
}

fn admit_single_tool_schema(
    name: Vec<u8>,
    description: Option<&Json>,
    strict: Option<&Json>,
    parameters: Option<&Json>,
    names: &mut BTreeSet<Vec<u8>>,
    out: &mut AdmittedChat,
    declarations: &mut Vec<Json>,
) -> Result<()> {
    safe_name(&name, true).map_err(|e| e.in_scope("name"))?;
    require(names.insert(name.clone()), "duplicate tool name").map_err(|e| e.in_scope("name"))?;
    let mut fn_fields = vec![(b"name".to_vec(), Json::String(name.clone()))];
    if let Some(desc) = description
        && !desc.is_null()
    {
        let text = desc
            .string()
            .map_err(|e| AdmissionError::from(e).in_scope("description"))?;
        require(text.len() <= 16384, "tool description bound")
            .map_err(|e| e.in_scope("description"))?;
        fn_fields.push((b"description".to_vec(), Json::String(text.to_vec())));
    }
    if let Some(strict_val) = strict
        && !strict_val.is_null()
    {
        let b = strict_val
            .boolean()
            .map_err(|e| AdmissionError::from(e).in_scope("strict"))?;
        fn_fields.push((b"strict".to_vec(), Json::Bool(b)));
    }
    let schema = match parameters {
        Some(param) if !param.is_null() => param.clone(),
        _ => parse_json(br#"{"type":"object","properties":{},"additionalProperties":false}"#)?,
    };
    let mut nodes = 0;
    schema_admit(&schema, 0, &mut nodes)?;
    require(
        schema_type(&schema)? == b"object",
        "function parameters must be object",
    )?;
    fn_fields.push((b"parameters".to_vec(), schema.clone()));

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
    declarations.push(Json::new_object([
        ("type", Json::from("function")),
        ("function", Json::Object(fn_fields)),
    ]));
    Ok(())
}

fn finalize_tool_choice_and_render(
    mut out: AdmittedChat,
    mut rendered_messages: Vec<Json>,
    mut declarations: Vec<Json>,
    reasoning_effort: Option<&[u8]>,
    qwen4: bool,
) -> Result<AdmittedChat> {
    let choice = out.tool_choice.clone();
    require(
        choice == b"auto" || choice == b"none" || !declarations.is_empty(),
        "tool choice requires tools",
    )
    .map_err(|e| e.in_scope("tool_choice"))?;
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
            return Err(
                AdmissionError::Refused("unknown named tool_choice").in_scope("tool_choice")
            );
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
    if let Some(effort) = reasoning_effort {
        let normalized = if qwen4 && effort == b"medium" {
            Json::from("high")
        } else {
            Json::from(effort)
        };
        render.push((b"reasoning_effort".to_vec(), normalized));
    }
    out.render = Json::Object(render);
    Ok(out)
}

/// Validates one Anthropic `/v1/messages` (or `/v1/messages/count_tokens`) request under default policies.
pub fn admit_messages(
    request: &Json,
    alias: &[u8],
    count_tokens_only: bool,
) -> Result<AdmittedChat> {
    admit_messages_for_model(
        request,
        alias,
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        false,
        count_tokens_only,
    )
}

/// Validates and lowers one Anthropic `/v1/messages` or `/v1/messages/count_tokens` request onto [`AdmittedChat`].
pub fn admit_messages_for_model(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
    qwen4: bool,
    count_tokens_only: bool,
) -> Result<AdmittedChat> {
    let Some((max_request_bytes, _)) = context_request_limits(context_length) else {
        return Err(AdmissionError::Refused(
            "unsupported serving context length",
        ));
    };
    let dumped = request.dump_limited(DUMP_GROWTH * max_request_bytes)?;
    require(
        dumped.len() - short_escape_savings(request) <= max_request_bytes,
        "chat request exceeds byte limit",
    )?;
    keys(
        request,
        &[
            "model",
            "max_tokens",
            "system",
            "messages",
            "tools",
            "tool_choice",
            "thinking",
            "output_config",
            "stop_sequences",
            "temperature",
            "top_p",
            "top_k",
            "stream",
            "metadata",
            "service_tier",
        ],
    )?;
    require(
        field(request, "model")?.string()? == alias,
        "unknown model alias",
    )
    .map_err(|e| e.in_scope("model"))?;

    let mut out = AdmittedChat {
        render: Json::Null,
        sampling: Json::Null,
        manifest: Vec::new(),
        schemas: Vec::new(),
        names: Vec::new(),
        seed: None,
        tool_choice: b"auto".to_vec(),
        named_tool_choice: false,
        single_tool_call: false,
        stream: false,
        include_usage: false,
        // Extended thinking on `/v1/messages` is opt-in via `thinking` or `output_config.effort`.
        thinking: false,
        thinking_budget: None,
        maximum_tokens: 8192,
        stop_sequences: Vec::new(),
    };

    if count_tokens_only {
        if let Some(limit) = request.find("max_tokens")?
            && !limit.is_null()
        {
            let n = limit
                .unsigned_integer()
                .map_err(|e| AdmissionError::from(e).in_scope("max_tokens"))?;
            require(n != 0 && n <= 32768, "output limit must be 1..32768")
                .map_err(|e| e.in_scope("max_tokens"))?;
            out.maximum_tokens = n as u32;
        }
    } else {
        let limit = field(request, "max_tokens")?;
        let n = limit
            .unsigned_integer()
            .map_err(|e| AdmissionError::from(e).in_scope("max_tokens"))?;
        require(n != 0 && n <= 32768, "output limit must be 1..32768")
            .map_err(|e| e.in_scope("max_tokens"))?;
        out.maximum_tokens = n as u32;
    }

    if let Some(stream) = request.find("stream")?
        && !stream.is_null()
    {
        out.stream = stream
            .boolean()
            .map_err(|e| AdmissionError::from(e).in_scope("stream"))?;
    }

    if let Some(stops) = request.find("stop_sequences")? {
        out.stop_sequences =
            admit_stop_sequences(stops, false).map_err(|e| e.in_scope("stop_sequences"))?;
    }

    if let Some(meta) = request.find("metadata")?
        && !meta.is_null()
    {
        (|| -> Result<()> {
            keys(meta, &["user_id"])?;
            if let Some(uid) = meta.find("user_id")?
                && !uid.is_null()
            {
                require(uid.string()?.len() <= 256, "metadata user_id bound")
                    .map_err(|e| e.in_scope("user_id"))?;
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("metadata"))?;
    }

    if let Some(tier) = request.find("service_tier")?
        && !tier.is_null()
    {
        let val = tier
            .string()
            .map_err(|e| AdmissionError::from(e).in_scope("service_tier"))?;
        require(
            matches!(val, b"auto" | b"standard_only" | b"default"),
            "unsupported service_tier",
        )
        .map_err(|e| e.in_scope("service_tier"))?;
    }

    let mut explicit_thinking_disabled = false;
    if let Some(th) = request.find("thinking")?
        && !th.is_null()
    {
        (|| -> Result<()> {
            let kind = field(th, "type")?.string()?;
            match kind {
                b"enabled" => {
                    keys(th, &["type", "budget_tokens"])?;
                    let budget = field(th, "budget_tokens")?.unsigned_integer()?;
                    require(
                        budget != 0 && budget <= 32768,
                        "thinking budget must be 1..32768",
                    )
                    .map_err(|e| e.in_scope("budget_tokens"))?;
                    out.thinking = true;
                    out.thinking_budget = Some(budget as u32);
                }
                b"disabled" => {
                    keys(th, &["type"])?;
                    out.thinking = false;
                    out.thinking_budget = None;
                    explicit_thinking_disabled = true;
                }
                b"adaptive" => {
                    keys(th, &["type", "budget_tokens"])?;
                    out.thinking = true;
                    if let Some(b) = th.find("budget_tokens")?
                        && !b.is_null()
                    {
                        let budget = b.unsigned_integer()?;
                        require(
                            budget != 0 && budget <= 32768,
                            "thinking budget must be 1..32768",
                        )
                        .map_err(|e| e.in_scope("budget_tokens"))?;
                        out.thinking_budget = Some(budget as u32);
                    }
                }
                _ => return Err(AdmissionError::Refused("unsupported thinking type")),
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("thinking"))?;
    }

    let mut mapped_effort: Option<&'static [u8]> = None;
    if let Some(oc) = request.find("output_config")?
        && !oc.is_null()
    {
        (|| -> Result<()> {
            keys(oc, &["effort"])?;
            if let Some(eff) = oc.find("effort")?
                && !eff.is_null()
            {
                let effort_bytes = eff.string()?;
                let canonical: &'static [u8] = match effort_bytes {
                    b"low" => b"low",
                    b"medium" => b"medium",
                    b"high" => b"high",
                    b"max" | b"xhigh" => b"xhigh",
                    _ => return Err(AdmissionError::Refused("unsupported reasoning effort")),
                };
                if !explicit_thinking_disabled {
                    out.thinking = true;
                    mapped_effort = Some(canonical);
                }
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("output_config"))?;
    }

    let temperature = match request.find("temperature")? {
        Some(value) if !value.is_null() => {
            number(value, 0.0, 100.0).map_err(|e| e.in_scope("temperature"))?
        }
        _ => 0.0,
    };
    let top_p = match request.find("top_p")? {
        Some(value) if !value.is_null() => {
            number(value, 0.0, 1.0).map_err(|e| e.in_scope("top_p"))?
        }
        _ => 1.0,
    };
    require(top_p > 0.0, "top_p must be positive").map_err(|e| e.in_scope("top_p"))?;
    let top_k = match request.find("top_k")? {
        Some(value) if !value.is_null() => value
            .unsigned_integer()
            .map_err(|e| AdmissionError::from(e).in_scope("top_k"))?,
        _ => 0,
    };
    require(top_k <= 248_320, "top_k bound").map_err(|e| e.in_scope("top_k"))?;
    out.sampling = Json::new_object([
        ("temperature", real(temperature)?),
        ("top_k", Json::integer(top_k)),
        ("top_p", real(top_p)?),
        ("min_p", real(0.0)?),
    ]);

    let mut declarations: Vec<Json> = Vec::new();
    let mut names: BTreeSet<Vec<u8>> = BTreeSet::new();
    if let Some(tools) = request.find("tools")?
        && !tools.is_null()
    {
        let items = tools
            .array()
            .map_err(|e| AdmissionError::from(e).in_scope("tools"))?;
        require(items.len() <= 64, "API tool limit").map_err(|e| e.in_scope("tools"))?;
        for (idx, tool) in items.iter().enumerate() {
            (|| -> Result<()> {
                keys(
                    tool,
                    &[
                        "name",
                        "description",
                        "input_schema",
                        "type",
                        "cache_control",
                    ],
                )?;
                if let Some(kind) = tool.find("type")?
                    && !kind.is_null()
                {
                    require(kind.string()? == b"custom", "unsupported tool type")
                        .map_err(|e| e.in_scope("type"))?;
                }
                admit_cache_control(tool.find("cache_control")?)?;
                let name = field(tool, "name")?.string()?.to_vec();
                let schema = field(tool, "input_schema")?;
                admit_single_tool_schema(
                    name,
                    tool.find("description")?,
                    None,
                    Some(schema),
                    &mut names,
                    &mut out,
                    &mut declarations,
                )
                .map_err(|e| e.in_scope("input_schema"))
            })()
            .map_err(|e| e.in_scope(&format!("tools[{idx}]")))?;
        }
    }

    if let Some(choice) = request.find("tool_choice")?
        && !choice.is_null()
    {
        (|| -> Result<()> {
            keys(choice, &["type", "name", "disable_parallel_tool_use"])?;
            if let Some(disable) = choice.find("disable_parallel_tool_use")?
                && !disable.is_null()
            {
                out.single_tool_call = disable
                    .boolean()
                    .map_err(|e| AdmissionError::from(e).in_scope("disable_parallel_tool_use"))?;
            }
            let kind = field(choice, "type")?.string()?;
            match kind {
                b"auto" => {
                    require(
                        choice.find("name")?.is_none(),
                        "unexpected tool name on auto tool_choice",
                    )?;
                    out.tool_choice = b"auto".to_vec();
                }
                b"any" => {
                    require(
                        choice.find("name")?.is_none(),
                        "unexpected tool name on any tool_choice",
                    )?;
                    out.tool_choice = b"required".to_vec();
                }
                b"none" => {
                    require(
                        choice.find("name")?.is_none(),
                        "unexpected tool name on none tool_choice",
                    )?;
                    out.tool_choice = b"none".to_vec();
                }
                b"tool" => {
                    let tool_name = field(choice, "name")?.string()?.to_vec();
                    require(names.contains(&tool_name), "unknown named tool_choice")
                        .map_err(|e| e.in_scope("name"))?;
                    out.named_tool_choice = true;
                    out.tool_choice = tool_name;
                }
                _ => return Err(AdmissionError::Refused("unsupported tool_choice")),
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("tool_choice"))?;
    }

    let mut canonical_messages: Vec<Json> = Vec::new();
    if let Some(system) = request.find("system")?
        && !system.is_null()
    {
        (|| -> Result<()> {
            match system {
                Json::String(s) => {
                    canonical_messages.push(Json::new_object([
                        ("role", Json::from("system")),
                        ("content", Json::String(s.clone())),
                    ]));
                }
                Json::Array(blocks) => {
                    require(blocks.len() <= 4096, "text content part bound")?;
                    let mut parts = Vec::with_capacity(blocks.len());
                    for (b_idx, block) in blocks.iter().enumerate() {
                        (|| -> Result<()> {
                            keys(block, &["type", "text", "cache_control"])?;
                            require(
                                field(block, "type")?.string()? == b"text",
                                "only text content parts supported",
                            )?;
                            admit_cache_control(block.find("cache_control")?)?;
                            let txt = field(block, "text")?.string()?;
                            parts.push(Json::new_object([
                                ("type", Json::from("text")),
                                ("text", Json::String(txt.to_vec())),
                            ]));
                            Ok(())
                        })()
                        .map_err(|e| e.in_scope(&format!("[{b_idx}]")))?;
                    }
                    if !parts.is_empty() {
                        canonical_messages.push(Json::new_object([
                            ("role", Json::from("system")),
                            ("content", collapse_text_parts(parts)),
                        ]));
                    }
                }
                _ => return Err(AdmissionError::Refused("unsupported system prompt format")),
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("system"))?;
    }

    let raw_messages = field(request, "messages")?;
    let msg_items = raw_messages
        .array()
        .map_err(|e| AdmissionError::from(e).in_scope("messages"))?;
    require(
        !msg_items.is_empty() && msg_items.len() <= 4096,
        "API history bound",
    )
    .map_err(|e| e.in_scope("messages"))?;

    for (msg_idx, msg) in msg_items.iter().enumerate() {
        (|| -> Result<()> {
            keys(msg, &["role", "content"])?;
            let role = field(msg, "role")?.string()?;
            let content = field(msg, "content")?;
            match role {
                b"user" => match content {
                    Json::String(s) => {
                        canonical_messages.push(Json::new_object([
                            ("role", Json::from("user")),
                            ("content", Json::String(s.clone())),
                        ]));
                    }
                    Json::Array(blocks) => {
                        require(
                            !blocks.is_empty() && blocks.len() <= 4096,
                            "text content part bound",
                        )
                        .map_err(|e| e.in_scope("content"))?;
                        let mut tool_results = Vec::new();
                        let mut text_parts = Vec::new();
                        for (b_idx, block) in blocks.iter().enumerate() {
                            (|| -> Result<()> {
                                let btype = field(block, "type")?.string()?;
                                match btype {
                                    b"text" => {
                                        keys(block, &["type", "text", "cache_control"])?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        let txt = field(block, "text")?.string()?;
                                        text_parts.push(Json::new_object([
                                            ("type", Json::from("text")),
                                            ("text", Json::String(txt.to_vec())),
                                        ]));
                                    }
                                    b"tool_result" => {
                                        keys(
                                            block,
                                            &[
                                                "type",
                                                "tool_use_id",
                                                "content",
                                                "is_error",
                                                "cache_control",
                                            ],
                                        )?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        let id = field(block, "tool_use_id")?.string()?.to_vec();
                                        let is_error = match block.find("is_error")? {
                                            Some(v) if !v.is_null() => v.boolean()?,
                                            _ => false,
                                        };
                                        let out_bytes = match block.find("content")? {
                                            None | Some(Json::Null) => {
                                                if is_error {
                                                    b"Error".to_vec()
                                                } else {
                                                    Vec::new()
                                                }
                                            }
                                            Some(Json::String(s)) => s.clone(),
                                            Some(Json::Array(sub)) => {
                                                require(
                                                    sub.len() <= 4096,
                                                    "text content part bound",
                                                )?;
                                                let mut joined = Vec::new();
                                                for (s_idx, part) in sub.iter().enumerate() {
                                                    (|| -> Result<()> {
                                                        keys(
                                                            part,
                                                            &["type", "text", "cache_control"],
                                                        )?;
                                                        require(
                                                            field(part, "type")?.string()?
                                                                == b"text",
                                                            "only text content parts supported",
                                                        )?;
                                                        admit_cache_control(
                                                            part.find("cache_control")?,
                                                        )?;
                                                        let t = field(part, "text")?.string()?;
                                                        if s_idx > 0 {
                                                            joined.push(b'\n');
                                                        }
                                                        joined.extend_from_slice(t);
                                                        Ok(())
                                                    })(
                                                    )
                                                    .map_err(|e| {
                                                        e.in_scope(&format!("content[{s_idx}]"))
                                                    })?;
                                                }
                                                joined
                                            }
                                            _ => {
                                                return Err(AdmissionError::Refused(
                                                    "unsupported message content",
                                                ));
                                            }
                                        };
                                        tool_results.push(Json::new_object([
                                            ("role", Json::from("tool")),
                                            ("tool_call_id", Json::String(id)),
                                            ("content", Json::String(out_bytes)),
                                        ]));
                                    }
                                    _ => {
                                        return Err(AdmissionError::Refused(
                                            "only text content parts supported",
                                        ));
                                    }
                                }
                                Ok(())
                            })()
                            .map_err(|e| e.in_scope(&format!("content[{b_idx}]")))?;
                        }
                        canonical_messages.extend(tool_results);
                        if !text_parts.is_empty() {
                            canonical_messages.push(Json::new_object([
                                ("role", Json::from("user")),
                                ("content", collapse_text_parts(text_parts)),
                            ]));
                        }
                    }
                    _ => {
                        return Err(AdmissionError::Refused("unsupported message content")
                            .in_scope("content"));
                    }
                },
                b"assistant" => match content {
                    Json::String(s) => {
                        canonical_messages.push(Json::new_object([
                            ("role", Json::from("assistant")),
                            ("content", Json::String(s.clone())),
                        ]));
                    }
                    Json::Array(blocks) => {
                        require(
                            !blocks.is_empty() && blocks.len() <= 4096,
                            "text content part bound",
                        )
                        .map_err(|e| e.in_scope("content"))?;
                        let mut reasoning = Vec::new();
                        let mut text_parts = Vec::new();
                        let mut tool_calls = Vec::new();
                        for (b_idx, block) in blocks.iter().enumerate() {
                            (|| -> Result<()> {
                                let btype = field(block, "type")?.string()?;
                                match btype {
                                    b"thinking" => {
                                        keys(
                                            block,
                                            &["type", "thinking", "signature", "cache_control"],
                                        )?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        if let Some(sig) = block.find("signature")?
                                            && !sig.is_null()
                                        {
                                            require(
                                                sig.string()?.len() <= 16384,
                                                "thinking signature bound",
                                            )?;
                                        }
                                        let th = field(block, "thinking")?.string()?;
                                        require(
                                            th.len()
                                                <= max_request_bytes
                                                    .saturating_sub(reasoning.len()),
                                            "thinking history bound",
                                        )?;
                                        reasoning.extend_from_slice(th);
                                    }
                                    b"redacted_thinking" => {
                                        keys(block, &["type", "data", "cache_control"])?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        require(
                                            field(block, "data")?.string()?.len()
                                                <= max_request_bytes,
                                            "thinking history bound",
                                        )?;
                                    }
                                    b"text" => {
                                        keys(
                                            block,
                                            &["type", "text", "cache_control", "citations"],
                                        )?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        let txt = field(block, "text")?.string()?;
                                        text_parts.push(Json::new_object([
                                            ("type", Json::from("text")),
                                            ("text", Json::String(txt.to_vec())),
                                        ]));
                                    }
                                    b"tool_use" => {
                                        keys(
                                            block,
                                            &["type", "id", "name", "input", "cache_control"],
                                        )?;
                                        admit_cache_control(block.find("cache_control")?)?;
                                        let id = field(block, "id")?.string()?.to_vec();
                                        let name = field(block, "name")?.string()?.to_vec();
                                        let input = field(block, "input")?;
                                        require(
                                            input.kind() == Kind::Object,
                                            "invalid historical tool arguments",
                                        )
                                        .map_err(|e| e.in_scope("input"))?;
                                        let args_json = input.dump()?;
                                        tool_calls.push(Json::new_object([
                                            ("id", Json::String(id)),
                                            ("type", Json::from("function")),
                                            (
                                                "function",
                                                Json::new_object([
                                                    ("name", Json::String(name)),
                                                    ("arguments", Json::String(args_json)),
                                                ]),
                                            ),
                                        ]));
                                    }
                                    _ => {
                                        return Err(AdmissionError::Refused(
                                            "only text content parts supported",
                                        ));
                                    }
                                }
                                Ok(())
                            })()
                            .map_err(|e| e.in_scope(&format!("content[{b_idx}]")))?;
                        }
                        let mut fields = vec![
                            (b"role".to_vec(), Json::from("assistant")),
                            (b"content".to_vec(), collapse_text_parts(text_parts)),
                        ];
                        if !reasoning.is_empty() {
                            fields.push((b"reasoning_content".to_vec(), Json::String(reasoning)));
                        }
                        if !tool_calls.is_empty() {
                            fields.push((b"tool_calls".to_vec(), Json::Array(tool_calls)));
                        }
                        canonical_messages.push(Json::Object(fields));
                    }
                    _ => {
                        return Err(AdmissionError::Refused("unsupported message content")
                            .in_scope("content"));
                    }
                },
                _ => {
                    return Err(
                        AdmissionError::Refused("unsupported API message role").in_scope("role")
                    );
                }
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope(&format!("messages[{msg_idx}]")))?;
    }

    let lowered_array = Json::Array(canonical_messages.clone());
    history(
        &lowered_array,
        &out.names,
        &out.schemas,
        tool_enums,
        tool_args,
        max_request_bytes,
    )?;

    finalize_tool_choice_and_render(out, canonical_messages, declarations, mapped_effort, qwen4)
}

/// Validates one OpenAI `/v1/responses` request under default policies.
pub fn admit_responses(request: &Json, alias: &[u8]) -> Result<AdmittedChat> {
    admit_responses_for_model(
        request,
        alias,
        ToolEnumValidation::Strict,
        ToolArgValidation::Strict,
        65_536,
        false,
    )
}

#[derive(Default)]
struct PendingAssistantTurn {
    active: bool,
    reasoning: Vec<u8>,
    text_parts: Vec<Json>,
    tool_calls: Vec<Json>,
}

impl PendingAssistantTurn {
    fn flush_into(&mut self, out: &mut Vec<Json>) {
        if !self.active {
            return;
        }
        let mut fields = vec![
            (b"role".to_vec(), Json::from("assistant")),
            (
                b"content".to_vec(),
                collapse_text_parts(std::mem::take(&mut self.text_parts)),
            ),
        ];
        if !self.reasoning.is_empty() {
            fields.push((
                b"reasoning_content".to_vec(),
                Json::String(std::mem::take(&mut self.reasoning)),
            ));
        }
        if !self.tool_calls.is_empty() {
            fields.push((
                b"tool_calls".to_vec(),
                Json::Array(std::mem::take(&mut self.tool_calls)),
            ));
        }
        out.push(Json::Object(fields));
        self.active = false;
    }
}

/// Validates and lowers one OpenAI `/v1/responses` request onto [`AdmittedChat`].
pub fn admit_responses_for_model(
    request: &Json,
    alias: &[u8],
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
    qwen4: bool,
) -> Result<AdmittedChat> {
    let Some((max_request_bytes, _)) = context_request_limits(context_length) else {
        return Err(AdmissionError::Refused(
            "unsupported serving context length",
        ));
    };
    let dumped = request.dump_limited(DUMP_GROWTH * max_request_bytes)?;
    require(
        dumped.len() - short_escape_savings(request) <= max_request_bytes,
        "chat request exceeds byte limit",
    )?;
    keys(
        request,
        &[
            "model",
            "input",
            "instructions",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning",
            "max_output_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "seed",
            "stop",
            "stream",
            "store",
            "include",
            "prompt_cache_key",
            "service_tier",
            "metadata",
            "text",
            "truncation",
            "user",
        ],
    )?;
    require(
        field(request, "model")?.string()? == alias,
        "unknown model alias",
    )
    .map_err(|e| e.in_scope("model"))?;

    let mut out = AdmittedChat {
        render: Json::Null,
        sampling: Json::Null,
        manifest: Vec::new(),
        schemas: Vec::new(),
        names: Vec::new(),
        seed: None,
        tool_choice: b"auto".to_vec(),
        named_tool_choice: false,
        single_tool_call: false,
        stream: false,
        include_usage: false,
        thinking: true,
        thinking_budget: None,
        maximum_tokens: 8192,
        stop_sequences: Vec::new(),
    };

    if let Some(parallel) = request.find("parallel_tool_calls")?
        && !parallel.is_null()
    {
        out.single_tool_call = !parallel
            .boolean()
            .map_err(|e| AdmissionError::from(e).in_scope("parallel_tool_calls"))?;
    }

    if let Some(stream) = request.find("stream")?
        && !stream.is_null()
    {
        out.stream = stream
            .boolean()
            .map_err(|e| AdmissionError::from(e).in_scope("stream"))?;
    }

    if let Some(store) = request.find("store")?
        && !store.is_null()
    {
        store
            .boolean()
            .map_err(|e| AdmissionError::from(e).in_scope("store"))?;
    }

    if let Some(include) = request.find("include")?
        && !include.is_null()
    {
        let arr = include
            .array()
            .map_err(|e| AdmissionError::from(e).in_scope("include"))?;
        require(arr.len() <= 32, "include item bound").map_err(|e| e.in_scope("include"))?;
        for (i, item) in arr.iter().enumerate() {
            require(item.string()?.len() <= 128, "include entry bound")
                .map_err(|e| e.in_scope(&format!("include[{i}]")))?;
        }
    }

    for str_opt in ["prompt_cache_key", "service_tier", "user"] {
        if let Some(val) = request.find(str_opt)?
            && !val.is_null()
        {
            let s = val
                .string()
                .map_err(|e| AdmissionError::from(e).in_scope(str_opt))?;
            require(s.len() <= 256, "API string option bound").map_err(|e| e.in_scope(str_opt))?;
        }
    }

    if let Some(trunc) = request.find("truncation")?
        && !trunc.is_null()
    {
        let s = trunc
            .string()
            .map_err(|e| AdmissionError::from(e).in_scope("truncation"))?;
        require(
            matches!(s, b"auto" | b"disabled"),
            "unsupported truncation policy",
        )
        .map_err(|e| e.in_scope("truncation"))?;
    }

    if let Some(meta) = request.find("metadata")?
        && !meta.is_null()
    {
        let obj = meta
            .object()
            .map_err(|e| AdmissionError::from(e).in_scope("metadata"))?;
        require(obj.len() <= 64, "metadata field count bound")
            .map_err(|e| e.in_scope("metadata"))?;
        for (k, v) in obj {
            require(k.len() <= 64, "metadata key bound").map_err(|e| e.in_scope("metadata"))?;
            if !v.is_null() {
                require(v.string()?.len() <= 512, "metadata value bound")
                    .map_err(|e| e.in_scope("metadata"))?;
            }
        }
    }

    if let Some(text_cfg) = request.find("text")?
        && !text_cfg.is_null()
    {
        (|| -> Result<()> {
            keys(text_cfg, &["format", "verbosity"])?;
            if let Some(verb) = text_cfg.find("verbosity")?
                && !verb.is_null()
            {
                require(
                    matches!(verb.string()?, b"low" | b"medium" | b"high"),
                    "unsupported text verbosity",
                )
                .map_err(|e| e.in_scope("verbosity"))?;
            }
            if let Some(fmt_obj) = text_cfg.find("format")?
                && !fmt_obj.is_null()
            {
                (|| -> Result<()> {
                    keys(fmt_obj, &["type"])?;
                    require(
                        field(fmt_obj, "type")?.string()? == b"text",
                        "only text output format is supported",
                    )?;
                    Ok(())
                })()
                .map_err(|e| e.in_scope("format"))?;
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("text"))?;
    }

    let mut mapped_effort: Option<&'static [u8]> = None;
    if let Some(reasoning) = request.find("reasoning")?
        && !reasoning.is_null()
    {
        (|| -> Result<()> {
            keys(reasoning, &["effort", "summary", "generate_summary"])?;
            for sum_key in ["summary", "generate_summary"] {
                if let Some(sum) = reasoning.find(sum_key)?
                    && !sum.is_null()
                {
                    require(
                        matches!(sum.string()?, b"auto" | b"concise" | b"detailed" | b"none"),
                        "unsupported reasoning summary mode",
                    )
                    .map_err(|e| e.in_scope(sum_key))?;
                }
            }
            if let Some(eff) = reasoning.find("effort")?
                && !eff.is_null()
            {
                match eff.string()? {
                    b"none" | b"off" => {
                        out.thinking = false;
                        out.thinking_budget = None;
                        if qwen4 {
                            mapped_effort = Some(b"off");
                        }
                    }
                    b"minimal" | b"low" => {
                        out.thinking = true;
                        mapped_effort = Some(b"low");
                    }
                    b"medium" => {
                        out.thinking = true;
                        mapped_effort = Some(b"medium");
                    }
                    b"high" => {
                        out.thinking = true;
                        mapped_effort = Some(b"high");
                    }
                    b"xhigh" => {
                        out.thinking = true;
                        mapped_effort = Some(b"xhigh");
                    }
                    _ => {
                        return Err(AdmissionError::Refused("unsupported reasoning effort")
                            .in_scope("effort"));
                    }
                }
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("reasoning"))?;
    }

    if let Some(limit) = request.find("max_output_tokens")?
        && !limit.is_null()
    {
        let n = limit
            .unsigned_integer()
            .map_err(|e| AdmissionError::from(e).in_scope("max_output_tokens"))?;
        require(n != 0 && n <= 32768, "output limit must be 1..32768")
            .map_err(|e| e.in_scope("max_output_tokens"))?;
        out.maximum_tokens = n as u32;
    }

    if let Some(stop) = request.find("stop")? {
        out.stop_sequences = admit_stop_sequences(stop, true).map_err(|e| e.in_scope("stop"))?;
    }

    let temperature = match request.find("temperature")? {
        Some(value) if !value.is_null() => {
            number(value, 0.0, 100.0).map_err(|e| e.in_scope("temperature"))?
        }
        _ => 0.0,
    };
    let top_p = match request.find("top_p")? {
        Some(value) if !value.is_null() => {
            number(value, 0.0, 1.0).map_err(|e| e.in_scope("top_p"))?
        }
        _ => 1.0,
    };
    require(top_p > 0.0, "top_p must be positive").map_err(|e| e.in_scope("top_p"))?;
    let min_p = match request.find("min_p")? {
        Some(value) if !value.is_null() => {
            number(value, 0.0, 1.0).map_err(|e| e.in_scope("min_p"))?
        }
        _ => 0.0,
    };
    let top_k = match request.find("top_k")? {
        Some(value) if !value.is_null() => value
            .unsigned_integer()
            .map_err(|e| AdmissionError::from(e).in_scope("top_k"))?,
        _ => 0,
    };
    require(top_k <= 248_320, "top_k bound").map_err(|e| e.in_scope("top_k"))?;
    out.sampling = Json::new_object([
        ("temperature", real(temperature)?),
        ("top_k", Json::integer(top_k)),
        ("top_p", real(top_p)?),
        ("min_p", real(min_p)?),
    ]);
    if let Some(seed) = request.find("seed")?
        && !seed.is_null()
    {
        out.seed = Some(
            seed.unsigned_integer()
                .map_err(|e| AdmissionError::from(e).in_scope("seed"))?,
        );
    }

    let mut declarations: Vec<Json> = Vec::new();
    let mut names: BTreeSet<Vec<u8>> = BTreeSet::new();
    if let Some(tools) = request.find("tools")?
        && !tools.is_null()
    {
        let items = tools
            .array()
            .map_err(|e| AdmissionError::from(e).in_scope("tools"))?;
        require(items.len() <= 64, "API tool limit").map_err(|e| e.in_scope("tools"))?;
        for (idx, decl) in items.iter().enumerate() {
            (|| -> Result<()> {
                require(
                    field(decl, "type")?.string()? == b"function",
                    "unsupported tool type",
                )?;
                if let Some(function) = decl.find("function")? {
                    keys(decl, &["type", "function"])?;
                    keys(function, &["name", "description", "parameters", "strict"])
                        .map_err(|e| e.in_scope("function"))?;
                    let name = field(function, "name")
                        .map_err(|e| e.in_scope("function"))?
                        .string()?
                        .to_vec();
                    admit_single_tool_schema(
                        name,
                        function.find("description")?,
                        function.find("strict")?,
                        function.find("parameters")?,
                        &mut names,
                        &mut out,
                        &mut declarations,
                    )
                    .map_err(|e| e.in_scope("function"))
                } else {
                    keys(
                        decl,
                        &["type", "name", "description", "parameters", "strict"],
                    )?;
                    let name = field(decl, "name")?.string()?.to_vec();
                    admit_single_tool_schema(
                        name,
                        decl.find("description")?,
                        decl.find("strict")?,
                        decl.find("parameters")?,
                        &mut names,
                        &mut out,
                        &mut declarations,
                    )
                }
            })()
            .map_err(|e| e.in_scope(&format!("tools[{idx}]")))?;
        }
    }

    if let Some(choice) = request.find("tool_choice")?
        && !choice.is_null()
    {
        (|| -> Result<()> {
            if choice.kind() == Kind::String {
                out.tool_choice = choice.string()?.to_vec();
                require(
                    matches!(out.tool_choice.as_slice(), b"auto" | b"none" | b"required"),
                    "unsupported tool_choice",
                )?;
            } else {
                out.named_tool_choice = true;
                require(
                    field(choice, "type")?.string()? == b"function",
                    "unsupported named tool_choice",
                )?;
                let chosen = if let Some(function) = choice.find("function")? {
                    keys(choice, &["type", "function"])?;
                    keys(function, &["name"]).map_err(|e| e.in_scope("function"))?;
                    field(function, "name")
                        .map_err(|e| e.in_scope("function"))?
                        .string()?
                        .to_vec()
                } else {
                    keys(choice, &["type", "name"])?;
                    field(choice, "name")?.string()?.to_vec()
                };
                require(names.contains(&chosen), "unknown named tool_choice")?;
                out.tool_choice = chosen;
            }
            Ok(())
        })()
        .map_err(|e| e.in_scope("tool_choice"))?;
    }

    let mut canonical_messages: Vec<Json> = Vec::new();
    if let Some(instr) = request.find("instructions")?
        && !instr.is_null()
    {
        let text = instr
            .string()
            .map_err(|e| AdmissionError::from(e).in_scope("instructions"))?;
        canonical_messages.push(Json::new_object([
            ("role", Json::from("system")),
            ("content", Json::String(text.to_vec())),
        ]));
    }

    let input = field(request, "input")?;
    match input {
        Json::String(s) => {
            canonical_messages.push(Json::new_object([
                ("role", Json::from("user")),
                ("content", Json::String(s.clone())),
            ]));
        }
        Json::Array(items) => {
            require(
                !items.is_empty() && items.len() <= 4096,
                "API history bound",
            )
            .map_err(|e| e.in_scope("input"))?;
            let mut pending_assistant = PendingAssistantTurn::default();
            for (idx, item) in items.iter().enumerate() {
                (|| -> Result<()> {
                    let item_type = match item.find("type")? {
                        Some(v) => Some(v.string()?),
                        None if item.find("role")?.is_some() => Some(b"message".as_slice()),
                        None => {
                            return Err(field(item, "type")
                                .err()
                                .unwrap_or(AdmissionError::Refused("missing required API field")));
                        }
                    };
                    match item_type {
                        Some(b"message") => {
                            keys(item, &["type", "id", "status", "role", "content", "phase"])?;
                            let role = field(item, "role")?.string()?;
                            require(
                                matches!(role, b"user" | b"assistant" | b"system" | b"developer"),
                                "unsupported API message role",
                            )
                            .map_err(|e| e.in_scope("role"))?;
                            let content = field(item, "content")?;
                            let mut parts: Vec<Json> = Vec::new();
                            match content {
                                Json::String(s) => {
                                    parts.push(Json::new_object([
                                        ("type", Json::from("text")),
                                        ("text", Json::String(s.clone())),
                                    ]));
                                }
                                Json::Array(arr) => {
                                    require(arr.len() <= 4096, "text content part bound")
                                        .map_err(|e| e.in_scope("content"))?;
                                    for (p_idx, part) in arr.iter().enumerate() {
                                        (|| -> Result<()> {
                                            keys(
                                                part,
                                                &["type", "text", "annotations", "logprobs"],
                                            )?;
                                            let ptype = field(part, "type")?.string()?;
                                            require(
                                                matches!(
                                                    ptype,
                                                    b"input_text" | b"output_text" | b"text"
                                                ),
                                                "only text content parts supported",
                                            )?;
                                            let txt = field(part, "text")?.string()?;
                                            parts.push(Json::new_object([
                                                ("type", Json::from("text")),
                                                ("text", Json::String(txt.to_vec())),
                                            ]));
                                            Ok(())
                                        })()
                                        .map_err(|e| e.in_scope(&format!("content[{p_idx}]")))?;
                                    }
                                }
                                _ => {
                                    return Err(AdmissionError::Refused(
                                        "unsupported message content",
                                    )
                                    .in_scope("content"));
                                }
                            }
                            if role == b"assistant" {
                                pending_assistant.active = true;
                                pending_assistant.text_parts.extend(parts);
                            } else {
                                pending_assistant.flush_into(&mut canonical_messages);
                                canonical_messages.push(Json::new_object([
                                    ("role", Json::from(role)),
                                    ("content", collapse_text_parts(parts)),
                                ]));
                            }
                        }
                        Some(b"reasoning") => {
                            keys(
                                item,
                                &[
                                    "type",
                                    "id",
                                    "status",
                                    "summary",
                                    "content",
                                    "encrypted_content",
                                ],
                            )?;
                            if let Some(enc) = item.find("encrypted_content")?
                                && !enc.is_null()
                            {
                                require(
                                    enc.string()?.len() <= max_request_bytes,
                                    "thinking history bound",
                                )?;
                            }
                            let mut extracted = Vec::new();
                            if let Some(rc) = item.find("content")?
                                && !rc.is_null()
                            {
                                let arr = rc.array()?;
                                require(arr.len() <= 4096, "thinking block count bound")?;
                                for part in arr {
                                    keys(part, &["type", "text"])?;
                                    require(
                                        matches!(
                                            field(part, "type")?.string()?,
                                            b"reasoning_text" | b"text"
                                        ),
                                        "unsupported thinking block type",
                                    )?;
                                    let t = field(part, "text")?.string()?;
                                    require(
                                        t.len()
                                            <= max_request_bytes.saturating_sub(extracted.len()),
                                        "thinking history bound",
                                    )?;
                                    extracted.extend_from_slice(t);
                                }
                            }
                            if let Some(sum) = item.find("summary")?
                                && !sum.is_null()
                            {
                                let arr = sum.array()?;
                                require(arr.len() <= 4096, "thinking block count bound")?;
                                let use_summary = extracted.is_empty();
                                for part in arr {
                                    keys(part, &["type", "text"])?;
                                    require(
                                        matches!(
                                            field(part, "type")?.string()?,
                                            b"summary_text" | b"text"
                                        ),
                                        "unsupported thinking block type",
                                    )?;
                                    let t = field(part, "text")?.string()?;
                                    if use_summary {
                                        require(
                                            t.len()
                                                <= max_request_bytes
                                                    .saturating_sub(extracted.len()),
                                            "thinking history bound",
                                        )?;
                                        extracted.extend_from_slice(t);
                                    }
                                }
                            }
                            pending_assistant.active = true;
                            require(
                                extracted.len()
                                    <= max_request_bytes
                                        .saturating_sub(pending_assistant.reasoning.len()),
                                "thinking history bound",
                            )?;
                            pending_assistant.reasoning.extend_from_slice(&extracted);
                        }
                        Some(b"function_call") => {
                            keys(
                                item,
                                &["type", "id", "call_id", "name", "arguments", "status"],
                            )?;
                            let call_id = match item.find("call_id")? {
                                Some(cid) => cid.string()?.to_vec(),
                                None => field(item, "id")?.string()?.to_vec(),
                            };
                            let name = field(item, "name")?.string()?.to_vec();
                            let args = field(item, "arguments")?;
                            let args_str = match args {
                                Json::String(s) => s.clone(),
                                Json::Object(_) => args.dump()?,
                                _ => {
                                    return Err(AdmissionError::Refused(
                                        "invalid historical tool arguments",
                                    )
                                    .in_scope("arguments"));
                                }
                            };
                            pending_assistant.active = true;
                            pending_assistant.tool_calls.push(Json::new_object([
                                ("id", Json::String(call_id)),
                                ("type", Json::from("function")),
                                (
                                    "function",
                                    Json::new_object([
                                        ("name", Json::String(name)),
                                        ("arguments", Json::String(args_str)),
                                    ]),
                                ),
                            ]));
                        }
                        Some(b"function_call_output") => {
                            keys(item, &["type", "id", "call_id", "output", "status"])?;
                            pending_assistant.flush_into(&mut canonical_messages);
                            let call_id = field(item, "call_id")?.string()?.to_vec();
                            let output_val = field(item, "output")?;
                            let output_bytes = match output_val {
                                Json::String(s) => s.clone(),
                                Json::Array(arr) => {
                                    require(arr.len() <= 4096, "text content part bound")?;
                                    let mut joined = Vec::new();
                                    for (o_idx, part) in arr.iter().enumerate() {
                                        keys(part, &["type", "text"])?;
                                        require(
                                            matches!(
                                                field(part, "type")?.string()?,
                                                b"input_text" | b"output_text" | b"text"
                                            ),
                                            "only text content parts supported",
                                        )?;
                                        let t = field(part, "text")?.string()?;
                                        if o_idx > 0 {
                                            joined.push(b'\n');
                                        }
                                        joined.extend_from_slice(t);
                                    }
                                    joined
                                }
                                _ => {
                                    return Err(AdmissionError::Refused(
                                        "tool result requires text content",
                                    )
                                    .in_scope("output"));
                                }
                            };
                            canonical_messages.push(Json::new_object([
                                ("role", Json::from("tool")),
                                ("tool_call_id", Json::String(call_id)),
                                ("content", Json::String(output_bytes)),
                            ]));
                        }
                        _ => {
                            return Err(AdmissionError::Refused(
                                "unsupported Responses input item",
                            ));
                        }
                    }
                    Ok(())
                })()
                .map_err(|e| e.in_scope(&format!("input[{idx}]")))?;
            }
            pending_assistant.flush_into(&mut canonical_messages);
        }
        _ => {
            return Err(AdmissionError::Refused("unsupported Responses input").in_scope("input"));
        }
    }

    let lowered_array = Json::Array(canonical_messages.clone());
    history(
        &lowered_array,
        &out.names,
        &out.schemas,
        tool_enums,
        tool_args,
        max_request_bytes,
    )?;

    finalize_tool_choice_and_render(out, canonical_messages, declarations, mapped_effort, qwen4)
}

/// Builds the buffered Anthropic `/v1/messages` JSON response.
#[allow(clippy::too_many_arguments)]
pub fn build_messages_response(
    response_id: &[u8],
    model: &[u8],
    thinking: &[u8],
    content: &[u8],
    calls: &[CompletedToolCall],
    stopped_on_eos: bool,
    matched_stop: Option<&[u8]>,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
) -> Json {
    let mut blocks = Vec::new();
    if !thinking.is_empty() {
        blocks.push(Json::new_object([
            ("type", Json::from("thinking")),
            ("thinking", Json::from(thinking)),
            ("signature", Json::from("tokspur")),
        ]));
    }
    if !content.is_empty() || (thinking.is_empty() && calls.is_empty()) {
        blocks.push(Json::new_object([
            ("type", Json::from("text")),
            ("text", Json::from(content)),
        ]));
    }
    for call in calls {
        blocks.push(Json::new_object([
            ("type", Json::from("tool_use")),
            ("id", Json::from(call.id.as_slice())),
            ("name", Json::from(call.name.as_slice())),
            ("input", call.arguments_object.clone()),
        ]));
    }
    let (stop_reason, stop_sequence) = if !calls.is_empty() {
        ("tool_use", Json::Null)
    } else if let Some(seq) = matched_stop {
        ("stop_sequence", Json::from(seq))
    } else if stopped_on_eos {
        ("end_turn", Json::Null)
    } else {
        ("max_tokens", Json::Null)
    };
    Json::new_object([
        ("id", Json::from(response_id)),
        ("type", Json::from("message")),
        ("role", Json::from("assistant")),
        ("model", Json::from(model)),
        ("content", Json::Array(blocks)),
        ("stop_reason", Json::from(stop_reason)),
        ("stop_sequence", stop_sequence),
        (
            "usage",
            Json::new_object([
                ("input_tokens", Json::integer(prompt_tokens)),
                ("cache_creation_input_tokens", Json::integer(0)),
                ("cache_read_input_tokens", Json::integer(cached_tokens)),
                ("output_tokens", Json::integer(completion_tokens)),
            ]),
        ),
    ])
}

/// Builds the buffered OpenAI `/v1/responses` JSON response.
#[allow(clippy::too_many_arguments)]
pub fn build_responses_response(
    response_id: &[u8],
    created: u64,
    model: &[u8],
    parallel_tool_calls: bool,
    thinking: &[u8],
    content: &[u8],
    calls: &[CompletedToolCall],
    stopped_on_eos: bool,
    matched_stop: Option<&[u8]>,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
) -> Json {
    let suffix = response_id.strip_prefix(b"resp_").unwrap_or(response_id);
    let completed = !calls.is_empty() || stopped_on_eos || matched_stop.is_some();
    let status = if completed { "completed" } else { "incomplete" };
    let incomplete_details = if completed {
        Json::Null
    } else {
        Json::new_object([("reason", Json::from("max_output_tokens"))])
    };
    let mut output = Vec::new();
    if !thinking.is_empty() {
        let mut rs_id = b"rs_".to_vec();
        rs_id.extend_from_slice(suffix);
        output.push(Json::new_object([
            ("id", Json::String(rs_id)),
            ("type", Json::from("reasoning")),
            ("status", Json::from("completed")),
            (
                "summary",
                Json::Array(vec![Json::new_object([
                    ("type", Json::from("summary_text")),
                    ("text", Json::from(thinking)),
                ])]),
            ),
        ]));
    }
    if !content.is_empty() || (thinking.is_empty() && calls.is_empty()) {
        let mut msg_id = b"msg_".to_vec();
        msg_id.extend_from_slice(suffix);
        output.push(Json::new_object([
            ("id", Json::String(msg_id)),
            ("type", Json::from("message")),
            ("status", Json::from("completed")),
            ("role", Json::from("assistant")),
            (
                "content",
                Json::Array(vec![Json::new_object([
                    ("type", Json::from("output_text")),
                    ("text", Json::from(content)),
                    ("annotations", Json::Array(Vec::new())),
                ])]),
            ),
        ]));
    }
    for (idx, call) in calls.iter().enumerate() {
        let mut fc_id = b"fc_".to_vec();
        fc_id.extend_from_slice(suffix);
        fc_id.extend_from_slice(format!("_{idx}").as_bytes());
        output.push(Json::new_object([
            ("id", Json::String(fc_id)),
            ("type", Json::from("function_call")),
            ("status", Json::from("completed")),
            ("call_id", Json::from(call.id.as_slice())),
            ("name", Json::from(call.name.as_slice())),
            ("arguments", Json::from(call.arguments_json.as_slice())),
        ]));
    }
    Json::new_object([
        ("id", Json::from(response_id)),
        ("object", Json::from("response")),
        ("created_at", Json::integer(created)),
        ("status", Json::from(status)),
        ("error", Json::Null),
        ("incomplete_details", incomplete_details),
        ("model", Json::from(model)),
        ("output", Json::Array(output)),
        ("parallel_tool_calls", Json::Bool(parallel_tool_calls)),
        (
            "usage",
            Json::new_object([
                ("input_tokens", Json::integer(prompt_tokens)),
                (
                    "input_tokens_details",
                    Json::new_object([("cached_tokens", Json::integer(cached_tokens))]),
                ),
                ("output_tokens", Json::integer(completion_tokens)),
                (
                    "output_tokens_details",
                    Json::new_object([("reasoning_tokens", Json::integer(reasoning_tokens))]),
                ),
                (
                    "total_tokens",
                    Json::integer(prompt_tokens + completion_tokens),
                ),
            ]),
        ),
    ])
}

/// Callback receiving one named SSE event (`(event_name, json_payload)`).
pub type NamedEventSend<'a, E> =
    &'a mut dyn FnMut(&'static [u8], &Json) -> std::result::Result<(), E>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenAnthropicBlock {
    None,
    Thinking(usize),
    Text(usize),
}

/// Stateful named-SSE emitter for Anthropic `/v1/messages`.
pub struct AnthropicStreamEmitter {
    response_id: Vec<u8>,
    model: Vec<u8>,
    started: bool,
    next_index: usize,
    open: OpenAnthropicBlock,
}

impl AnthropicStreamEmitter {
    pub fn new(response_id: &[u8], model: &[u8]) -> Self {
        Self {
            response_id: response_id.to_vec(),
            model: model.to_vec(),
            started: false,
            next_index: 0,
            open: OpenAnthropicBlock::None,
        }
    }

    pub fn ensure_started<E>(
        &mut self,
        prompt_tokens: u64,
        cached_tokens: u64,
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        if self.started {
            return Ok(());
        }
        self.started = true;
        let event = Json::new_object([
            ("type", Json::from("message_start")),
            (
                "message",
                Json::new_object([
                    ("id", Json::from(self.response_id.as_slice())),
                    ("type", Json::from("message")),
                    ("role", Json::from("assistant")),
                    ("model", Json::from(self.model.as_slice())),
                    ("content", Json::Array(Vec::new())),
                    ("stop_reason", Json::Null),
                    ("stop_sequence", Json::Null),
                    (
                        "usage",
                        Json::new_object([
                            ("input_tokens", Json::integer(prompt_tokens)),
                            ("cache_creation_input_tokens", Json::integer(0)),
                            ("cache_read_input_tokens", Json::integer(cached_tokens)),
                            ("output_tokens", Json::integer(0)),
                        ]),
                    ),
                ]),
            ),
        ]);
        send(b"message_start", &event)
    }

    fn close_open<E>(&mut self, send: NamedEventSend<'_, E>) -> std::result::Result<(), E> {
        match self.open {
            OpenAnthropicBlock::None => Ok(()),
            OpenAnthropicBlock::Thinking(idx) => {
                let sig = Json::new_object([
                    ("type", Json::from("content_block_delta")),
                    ("index", Json::integer(idx as u64)),
                    (
                        "delta",
                        Json::new_object([
                            ("type", Json::from("signature_delta")),
                            ("signature", Json::from("tokspur")),
                        ]),
                    ),
                ]);
                send(b"content_block_delta", &sig)?;
                let stop = Json::new_object([
                    ("type", Json::from("content_block_stop")),
                    ("index", Json::integer(idx as u64)),
                ]);
                self.open = OpenAnthropicBlock::None;
                send(b"content_block_stop", &stop)
            }
            OpenAnthropicBlock::Text(idx) => {
                let stop = Json::new_object([
                    ("type", Json::from("content_block_stop")),
                    ("index", Json::integer(idx as u64)),
                ]);
                self.open = OpenAnthropicBlock::None;
                send(b"content_block_stop", &stop)
            }
        }
    }

    pub fn emit_thinking<E>(
        &mut self,
        delta: &[u8],
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        if delta.is_empty() {
            return Ok(());
        }
        let idx = match self.open {
            OpenAnthropicBlock::Thinking(idx) => idx,
            _ => {
                self.close_open(send)?;
                let idx = self.next_index;
                self.next_index += 1;
                self.open = OpenAnthropicBlock::Thinking(idx);
                let start = Json::new_object([
                    ("type", Json::from("content_block_start")),
                    ("index", Json::integer(idx as u64)),
                    (
                        "content_block",
                        Json::new_object([
                            ("type", Json::from("thinking")),
                            ("thinking", Json::from("")),
                        ]),
                    ),
                ]);
                send(b"content_block_start", &start)?;
                idx
            }
        };
        let ev = Json::new_object([
            ("type", Json::from("content_block_delta")),
            ("index", Json::integer(idx as u64)),
            (
                "delta",
                Json::new_object([
                    ("type", Json::from("thinking_delta")),
                    ("thinking", Json::from(delta)),
                ]),
            ),
        ]);
        send(b"content_block_delta", &ev)
    }

    pub fn emit_text<E>(
        &mut self,
        delta: &[u8],
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        if delta.is_empty() {
            return Ok(());
        }
        let idx = match self.open {
            OpenAnthropicBlock::Text(idx) => idx,
            _ => {
                self.close_open(send)?;
                let idx = self.next_index;
                self.next_index += 1;
                self.open = OpenAnthropicBlock::Text(idx);
                let start = Json::new_object([
                    ("type", Json::from("content_block_start")),
                    ("index", Json::integer(idx as u64)),
                    (
                        "content_block",
                        Json::new_object([("type", Json::from("text")), ("text", Json::from(""))]),
                    ),
                ]);
                send(b"content_block_start", &start)?;
                idx
            }
        };
        let ev = Json::new_object([
            ("type", Json::from("content_block_delta")),
            ("index", Json::integer(idx as u64)),
            (
                "delta",
                Json::new_object([
                    ("type", Json::from("text_delta")),
                    ("text", Json::from(delta)),
                ]),
            ),
        ]);
        send(b"content_block_delta", &ev)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish<E>(
        &mut self,
        prompt_tokens: u64,
        cached_tokens: u64,
        calls: &[CompletedToolCall],
        stopped_on_eos: bool,
        matched_stop: Option<&[u8]>,
        completion_tokens: u64,
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        self.ensure_started(prompt_tokens, cached_tokens, send)?;
        self.close_open(send)?;
        if self.next_index == 0 && calls.is_empty() {
            let idx = self.next_index;
            self.next_index += 1;
            let start = Json::new_object([
                ("type", Json::from("content_block_start")),
                ("index", Json::integer(idx as u64)),
                (
                    "content_block",
                    Json::new_object([("type", Json::from("text")), ("text", Json::from(""))]),
                ),
            ]);
            send(b"content_block_start", &start)?;
            let stop = Json::new_object([
                ("type", Json::from("content_block_stop")),
                ("index", Json::integer(idx as u64)),
            ]);
            send(b"content_block_stop", &stop)?;
        }
        for call in calls {
            let idx = self.next_index;
            self.next_index += 1;
            let start = Json::new_object([
                ("type", Json::from("content_block_start")),
                ("index", Json::integer(idx as u64)),
                (
                    "content_block",
                    Json::new_object([
                        ("type", Json::from("tool_use")),
                        ("id", Json::from(call.id.as_slice())),
                        ("name", Json::from(call.name.as_slice())),
                        ("input", Json::Object(Vec::new())),
                    ]),
                ),
            ]);
            send(b"content_block_start", &start)?;
            let delta = Json::new_object([
                ("type", Json::from("content_block_delta")),
                ("index", Json::integer(idx as u64)),
                (
                    "delta",
                    Json::new_object([
                        ("type", Json::from("input_json_delta")),
                        ("partial_json", Json::from(call.arguments_json.as_slice())),
                    ]),
                ),
            ]);
            send(b"content_block_delta", &delta)?;
            let stop = Json::new_object([
                ("type", Json::from("content_block_stop")),
                ("index", Json::integer(idx as u64)),
            ]);
            send(b"content_block_stop", &stop)?;
        }
        let (stop_reason, stop_sequence) = if !calls.is_empty() {
            ("tool_use", Json::Null)
        } else if let Some(seq) = matched_stop {
            ("stop_sequence", Json::from(seq))
        } else if stopped_on_eos {
            ("end_turn", Json::Null)
        } else {
            ("max_tokens", Json::Null)
        };
        let msg_delta = Json::new_object([
            ("type", Json::from("message_delta")),
            (
                "delta",
                Json::new_object([
                    ("stop_reason", Json::from(stop_reason)),
                    ("stop_sequence", stop_sequence),
                ]),
            ),
            (
                "usage",
                Json::new_object([("output_tokens", Json::integer(completion_tokens))]),
            ),
        ]);
        send(b"message_delta", &msg_delta)?;
        let msg_stop = Json::new_object([("type", Json::from("message_stop"))]);
        send(b"message_stop", &msg_stop)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenResponsesItem {
    None,
    Reasoning(usize),
    Message(usize),
}

/// Stateful named-SSE emitter for OpenAI `/v1/responses` with monotonic `sequence_number`.
pub struct ResponsesStreamEmitter {
    response_id: Vec<u8>,
    rs_id: Vec<u8>,
    msg_id: Vec<u8>,
    created: u64,
    model: Vec<u8>,
    parallel_tool_calls: bool,
    started: bool,
    seq: u64,
    next_output_index: usize,
    open: OpenResponsesItem,
    accumulated_thinking: Vec<u8>,
    accumulated_content: Vec<u8>,
}

impl ResponsesStreamEmitter {
    pub fn new(response_id: &[u8], created: u64, model: &[u8], parallel_tool_calls: bool) -> Self {
        let suffix = response_id.strip_prefix(b"resp_").unwrap_or(response_id);
        let mut rs_id = b"rs_".to_vec();
        rs_id.extend_from_slice(suffix);
        let mut msg_id = b"msg_".to_vec();
        msg_id.extend_from_slice(suffix);
        Self {
            response_id: response_id.to_vec(),
            rs_id,
            msg_id,
            created,
            model: model.to_vec(),
            parallel_tool_calls,
            started: false,
            seq: 0,
            next_output_index: 0,
            open: OpenResponsesItem::None,
            accumulated_thinking: Vec::new(),
            accumulated_content: Vec::new(),
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    pub fn ensure_started<E>(&mut self, send: NamedEventSend<'_, E>) -> std::result::Result<(), E> {
        if self.started {
            return Ok(());
        }
        self.started = true;
        let initial = Json::new_object([
            ("id", Json::from(self.response_id.as_slice())),
            ("object", Json::from("response")),
            ("created_at", Json::integer(self.created)),
            ("status", Json::from("in_progress")),
            ("error", Json::Null),
            ("incomplete_details", Json::Null),
            ("model", Json::from(self.model.as_slice())),
            ("output", Json::Array(Vec::new())),
            ("parallel_tool_calls", Json::Bool(self.parallel_tool_calls)),
            ("usage", Json::Null),
        ]);
        let s0 = self.next_seq();
        let created_ev = Json::new_object([
            ("type", Json::from("response.created")),
            ("sequence_number", Json::integer(s0)),
            ("response", initial.clone()),
        ]);
        send(b"response.created", &created_ev)?;
        let s1 = self.next_seq();
        let in_prog = Json::new_object([
            ("type", Json::from("response.in_progress")),
            ("sequence_number", Json::integer(s1)),
            ("response", initial),
        ]);
        send(b"response.in_progress", &in_prog)
    }

    fn close_open<E>(&mut self, send: NamedEventSend<'_, E>) -> std::result::Result<(), E> {
        match self.open {
            OpenResponsesItem::None => Ok(()),
            OpenResponsesItem::Reasoning(out_idx) => {
                let s0 = self.next_seq();
                let text_done = Json::new_object([
                    ("type", Json::from("response.reasoning_summary_text.done")),
                    ("sequence_number", Json::integer(s0)),
                    ("item_id", Json::from(self.rs_id.as_slice())),
                    ("output_index", Json::integer(out_idx as u64)),
                    ("summary_index", Json::integer(0)),
                    ("text", Json::from(self.accumulated_thinking.as_slice())),
                ]);
                send(b"response.reasoning_summary_text.done", &text_done)?;
                let s1 = self.next_seq();
                let part_done = Json::new_object([
                    ("type", Json::from("response.reasoning_summary_part.done")),
                    ("sequence_number", Json::integer(s1)),
                    ("item_id", Json::from(self.rs_id.as_slice())),
                    ("output_index", Json::integer(out_idx as u64)),
                    ("summary_index", Json::integer(0)),
                    (
                        "part",
                        Json::new_object([
                            ("type", Json::from("summary_text")),
                            ("text", Json::from(self.accumulated_thinking.as_slice())),
                        ]),
                    ),
                ]);
                send(b"response.reasoning_summary_part.done", &part_done)?;
                let s2 = self.next_seq();
                let item_done = Json::new_object([
                    ("type", Json::from("response.output_item.done")),
                    ("sequence_number", Json::integer(s2)),
                    ("output_index", Json::integer(out_idx as u64)),
                    (
                        "item",
                        Json::new_object([
                            ("id", Json::from(self.rs_id.as_slice())),
                            ("type", Json::from("reasoning")),
                            ("status", Json::from("completed")),
                            (
                                "summary",
                                Json::Array(vec![Json::new_object([
                                    ("type", Json::from("summary_text")),
                                    ("text", Json::from(self.accumulated_thinking.as_slice())),
                                ])]),
                            ),
                        ]),
                    ),
                ]);
                self.open = OpenResponsesItem::None;
                send(b"response.output_item.done", &item_done)
            }
            OpenResponsesItem::Message(out_idx) => {
                let s0 = self.next_seq();
                let text_done = Json::new_object([
                    ("type", Json::from("response.output_text.done")),
                    ("sequence_number", Json::integer(s0)),
                    ("item_id", Json::from(self.msg_id.as_slice())),
                    ("output_index", Json::integer(out_idx as u64)),
                    ("content_index", Json::integer(0)),
                    ("text", Json::from(self.accumulated_content.as_slice())),
                ]);
                send(b"response.output_text.done", &text_done)?;
                let s1 = self.next_seq();
                let part_done = Json::new_object([
                    ("type", Json::from("response.content_part.done")),
                    ("sequence_number", Json::integer(s1)),
                    ("item_id", Json::from(self.msg_id.as_slice())),
                    ("output_index", Json::integer(out_idx as u64)),
                    ("content_index", Json::integer(0)),
                    (
                        "part",
                        Json::new_object([
                            ("type", Json::from("output_text")),
                            ("text", Json::from(self.accumulated_content.as_slice())),
                            ("annotations", Json::Array(Vec::new())),
                        ]),
                    ),
                ]);
                send(b"response.content_part.done", &part_done)?;
                let s2 = self.next_seq();
                let item_done = Json::new_object([
                    ("type", Json::from("response.output_item.done")),
                    ("sequence_number", Json::integer(s2)),
                    ("output_index", Json::integer(out_idx as u64)),
                    (
                        "item",
                        Json::new_object([
                            ("id", Json::from(self.msg_id.as_slice())),
                            ("type", Json::from("message")),
                            ("status", Json::from("completed")),
                            ("role", Json::from("assistant")),
                            (
                                "content",
                                Json::Array(vec![Json::new_object([
                                    ("type", Json::from("output_text")),
                                    ("text", Json::from(self.accumulated_content.as_slice())),
                                    ("annotations", Json::Array(Vec::new())),
                                ])]),
                            ),
                        ]),
                    ),
                ]);
                self.open = OpenResponsesItem::None;
                send(b"response.output_item.done", &item_done)
            }
        }
    }

    pub fn emit_thinking<E>(
        &mut self,
        delta: &[u8],
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        if delta.is_empty() {
            return Ok(());
        }
        self.ensure_started(send)?;
        let out_idx = match self.open {
            OpenResponsesItem::Reasoning(idx) => idx,
            _ => {
                self.close_open(send)?;
                let idx = self.next_output_index;
                self.next_output_index += 1;
                self.open = OpenResponsesItem::Reasoning(idx);
                let s0 = self.next_seq();
                let added = Json::new_object([
                    ("type", Json::from("response.output_item.added")),
                    ("sequence_number", Json::integer(s0)),
                    ("output_index", Json::integer(idx as u64)),
                    (
                        "item",
                        Json::new_object([
                            ("id", Json::from(self.rs_id.as_slice())),
                            ("type", Json::from("reasoning")),
                            ("status", Json::from("in_progress")),
                            ("summary", Json::Array(Vec::new())),
                        ]),
                    ),
                ]);
                send(b"response.output_item.added", &added)?;
                let s1 = self.next_seq();
                let part = Json::new_object([
                    ("type", Json::from("response.reasoning_summary_part.added")),
                    ("sequence_number", Json::integer(s1)),
                    ("item_id", Json::from(self.rs_id.as_slice())),
                    ("output_index", Json::integer(idx as u64)),
                    ("summary_index", Json::integer(0)),
                    (
                        "part",
                        Json::new_object([
                            ("type", Json::from("summary_text")),
                            ("text", Json::from("")),
                        ]),
                    ),
                ]);
                send(b"response.reasoning_summary_part.added", &part)?;
                idx
            }
        };
        self.accumulated_thinking.extend_from_slice(delta);
        let s = self.next_seq();
        let ev = Json::new_object([
            ("type", Json::from("response.reasoning_summary_text.delta")),
            ("sequence_number", Json::integer(s)),
            ("item_id", Json::from(self.rs_id.as_slice())),
            ("output_index", Json::integer(out_idx as u64)),
            ("summary_index", Json::integer(0)),
            ("delta", Json::from(delta)),
        ]);
        send(b"response.reasoning_summary_text.delta", &ev)
    }

    pub fn emit_text<E>(
        &mut self,
        delta: &[u8],
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        if delta.is_empty() {
            return Ok(());
        }
        self.ensure_started(send)?;
        let out_idx = match self.open {
            OpenResponsesItem::Message(idx) => idx,
            _ => {
                self.close_open(send)?;
                let idx = self.next_output_index;
                self.next_output_index += 1;
                self.open = OpenResponsesItem::Message(idx);
                let s0 = self.next_seq();
                let added = Json::new_object([
                    ("type", Json::from("response.output_item.added")),
                    ("sequence_number", Json::integer(s0)),
                    ("output_index", Json::integer(idx as u64)),
                    (
                        "item",
                        Json::new_object([
                            ("id", Json::from(self.msg_id.as_slice())),
                            ("type", Json::from("message")),
                            ("status", Json::from("in_progress")),
                            ("role", Json::from("assistant")),
                            ("content", Json::Array(Vec::new())),
                        ]),
                    ),
                ]);
                send(b"response.output_item.added", &added)?;
                let s1 = self.next_seq();
                let part = Json::new_object([
                    ("type", Json::from("response.content_part.added")),
                    ("sequence_number", Json::integer(s1)),
                    ("item_id", Json::from(self.msg_id.as_slice())),
                    ("output_index", Json::integer(idx as u64)),
                    ("content_index", Json::integer(0)),
                    (
                        "part",
                        Json::new_object([
                            ("type", Json::from("output_text")),
                            ("text", Json::from("")),
                            ("annotations", Json::Array(Vec::new())),
                        ]),
                    ),
                ]);
                send(b"response.content_part.added", &part)?;
                idx
            }
        };
        self.accumulated_content.extend_from_slice(delta);
        let s = self.next_seq();
        let ev = Json::new_object([
            ("type", Json::from("response.output_text.delta")),
            ("sequence_number", Json::integer(s)),
            ("item_id", Json::from(self.msg_id.as_slice())),
            ("output_index", Json::integer(out_idx as u64)),
            ("content_index", Json::integer(0)),
            ("delta", Json::from(delta)),
        ]);
        send(b"response.output_text.delta", &ev)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish<E>(
        &mut self,
        calls: &[CompletedToolCall],
        stopped_on_eos: bool,
        matched_stop: Option<&[u8]>,
        final_response: &Json,
        send: NamedEventSend<'_, E>,
    ) -> std::result::Result<(), E> {
        self.ensure_started(send)?;
        self.close_open(send)?;
        if self.next_output_index == 0 && calls.is_empty() {
            // Emit a completed empty assistant message item to match the buffered response's `output`.
            let idx = self.next_output_index;
            self.next_output_index += 1;
            let s0 = self.next_seq();
            let added = Json::new_object([
                ("type", Json::from("response.output_item.added")),
                ("sequence_number", Json::integer(s0)),
                ("output_index", Json::integer(idx as u64)),
                (
                    "item",
                    Json::new_object([
                        ("id", Json::from(self.msg_id.as_slice())),
                        ("type", Json::from("message")),
                        ("status", Json::from("in_progress")),
                        ("role", Json::from("assistant")),
                        ("content", Json::Array(Vec::new())),
                    ]),
                ),
            ]);
            send(b"response.output_item.added", &added)?;
            let s1 = self.next_seq();
            let done = Json::new_object([
                ("type", Json::from("response.output_item.done")),
                ("sequence_number", Json::integer(s1)),
                ("output_index", Json::integer(idx as u64)),
                (
                    "item",
                    Json::new_object([
                        ("id", Json::from(self.msg_id.as_slice())),
                        ("type", Json::from("message")),
                        ("status", Json::from("completed")),
                        ("role", Json::from("assistant")),
                        (
                            "content",
                            Json::Array(vec![Json::new_object([
                                ("type", Json::from("output_text")),
                                ("text", Json::from("")),
                                ("annotations", Json::Array(Vec::new())),
                            ])]),
                        ),
                    ]),
                ),
            ]);
            send(b"response.output_item.done", &done)?;
        }
        let suffix = self
            .response_id
            .strip_prefix(b"resp_")
            .unwrap_or(self.response_id.as_slice())
            .to_vec();
        for (call_idx, call) in calls.iter().enumerate() {
            let out_idx = self.next_output_index;
            self.next_output_index += 1;
            let mut fc_id = b"fc_".to_vec();
            fc_id.extend_from_slice(&suffix);
            fc_id.extend_from_slice(format!("_{call_idx}").as_bytes());

            let s0 = self.next_seq();
            let added = Json::new_object([
                ("type", Json::from("response.output_item.added")),
                ("sequence_number", Json::integer(s0)),
                ("output_index", Json::integer(out_idx as u64)),
                (
                    "item",
                    Json::new_object([
                        ("id", Json::from(fc_id.as_slice())),
                        ("type", Json::from("function_call")),
                        ("status", Json::from("in_progress")),
                        ("call_id", Json::from(call.id.as_slice())),
                        ("name", Json::from(call.name.as_slice())),
                        ("arguments", Json::from("")),
                    ]),
                ),
            ]);
            send(b"response.output_item.added", &added)?;

            let s1 = self.next_seq();
            let delta = Json::new_object([
                ("type", Json::from("response.function_call_arguments.delta")),
                ("sequence_number", Json::integer(s1)),
                ("item_id", Json::from(fc_id.as_slice())),
                ("output_index", Json::integer(out_idx as u64)),
                ("delta", Json::from(call.arguments_json.as_slice())),
            ]);
            send(b"response.function_call_arguments.delta", &delta)?;

            let s2 = self.next_seq();
            let args_done = Json::new_object([
                ("type", Json::from("response.function_call_arguments.done")),
                ("sequence_number", Json::integer(s2)),
                ("item_id", Json::from(fc_id.as_slice())),
                ("output_index", Json::integer(out_idx as u64)),
                ("arguments", Json::from(call.arguments_json.as_slice())),
            ]);
            send(b"response.function_call_arguments.done", &args_done)?;

            let s3 = self.next_seq();
            let item_done = Json::new_object([
                ("type", Json::from("response.output_item.done")),
                ("sequence_number", Json::integer(s3)),
                ("output_index", Json::integer(out_idx as u64)),
                (
                    "item",
                    Json::new_object([
                        ("id", Json::from(fc_id.as_slice())),
                        ("type", Json::from("function_call")),
                        ("status", Json::from("completed")),
                        ("call_id", Json::from(call.id.as_slice())),
                        ("name", Json::from(call.name.as_slice())),
                        ("arguments", Json::from(call.arguments_json.as_slice())),
                    ]),
                ),
            ]);
            send(b"response.output_item.done", &item_done)?;
        }

        let completed = !calls.is_empty() || stopped_on_eos || matched_stop.is_some();
        let (event_name, type_str): (&'static [u8], &str) = if completed {
            (b"response.completed", "response.completed")
        } else {
            (b"response.incomplete", "response.incomplete")
        };
        let s_end = self.next_seq();
        let terminal = Json::new_object([
            ("type", Json::from(type_str)),
            ("sequence_number", Json::integer(s_end)),
            ("response", final_response.clone()),
        ]);
        send(event_name, &terminal)
    }
}

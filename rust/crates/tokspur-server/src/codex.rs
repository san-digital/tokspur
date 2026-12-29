//! Codex sends a summary request without tool declarations, then resumes without the completed calls. Restore the declarations for rendering the summary and mark a verified file read as complete in the matching handoff.

mod discovery;

use crate::admission::AdmittedChat;
use crate::protocols::CompletedToolCall;
use std::borrow::Cow;
use std::collections::HashSet;
use tokspur_json::{Json, parse_json};
use tokspur_text::sha256::Sha256;

fn text<'a>(json: &'a Json, key: &str) -> Option<&'a [u8]> {
    json.find(key).ok()??.string().ok()
}

fn user_text(message: &Json) -> Option<Cow<'_, [u8]>> {
    if text(message, "role")? != b"user" {
        return None;
    }
    tokspur_text::chat::content(message.find("content").ok()?).ok()
}

// Append to the last part so the renderer keeps every existing text boundary.
fn text_end(message: &mut Json) -> Option<&mut Vec<u8>> {
    let Json::Object(fields) = message else {
        return None;
    };
    let (_, content) = fields.iter_mut().find(|(k, _)| k == b"content")?;
    match content {
        Json::String(text) => Some(text),
        Json::Array(parts) => {
            let Json::Object(part) = parts.last_mut()? else {
                return None;
            };
            let (_, Json::String(text)) = part.iter_mut().find(|(k, _)| k == b"text")? else {
                return None;
            };
            Some(text)
        }
        _ => None,
    }
}

struct ShellResult {
    succeeded: bool,
    clipped: bool,
}

// The client repeats the original token count in its warning. A warning quoted later in the output is ordinary text.
fn shell_result(message: &Json) -> Option<ShellResult> {
    if text(message, "role")? != b"tool" {
        return None;
    }
    let mut lines = std::str::from_utf8(text(message, "content")?).ok()?.lines();
    lines.next()?.strip_prefix("Chunk ID: ")?;
    lines.next()?.strip_prefix("Wall time: ")?;
    let status = lines.next()?.strip_prefix("Process ")?;
    let count = lines.next()?.strip_prefix("Original token count: ")?;
    if count.is_empty() || !count.bytes().all(|b| b.is_ascii_digit()) || lines.next()? != "Output:"
    {
        return None;
    }
    let first = lines.next().or_else(|| (count == "0").then_some(""))?;
    let clipped = match first.strip_prefix("Warning: truncated output") {
        None => false,
        Some(warning)
            if warning
                .strip_prefix(" (original token count: ")?
                .strip_suffix(')')?
                == count =>
        {
            true
        }
        _ => return None,
    };
    Some(ShellResult {
        succeeded: status == "exited with code 0",
        clipped,
    })
}

#[derive(Clone, PartialEq)]
struct Scope {
    thread: Vec<u8>,
    turn: Vec<u8>,
    window: Vec<u8>,
}

#[derive(Clone)]
pub(crate) struct CodexTurn {
    scope: Scope,
    summary: bool,
    discovery: Option<discovery::Wire>,
    tool_history: ToolHistory,
    // Together with the exact qualified name this identifies the original pair even when either part contains "__".
    pub(crate) last_namespace_len: Option<usize>,
}

fn completed(item: &Json) -> bool {
    matches!(item.find("status"), Ok(None)) || text(item, "status") == Some(b"completed")
}

// Compaction checks both parts. The next window keeps only the records before the last user message.
#[derive(Clone, Copy, PartialEq)]
struct ToolHistory {
    retained: [u8; 32],
    current: [u8; 32],
}

// Rendering can hide argument types, call IDs, namespace splits and result statuses. Bind the original records without storing tool output. Reasoning can be omitted and restored separately.
fn tool_history(input: &Json, summary: bool) -> Option<ToolHistory> {
    let prior: &[Json] = match input {
        Json::String(_) if !summary => &[],
        Json::Array(items) if !summary => items.as_slice(),
        Json::Array(items) => {
            let [prior @ .., call, result, _] = items.as_slice() else {
                return None;
            };
            if text(call, "type")? != b"function_call"
                || text(result, "type")? != b"function_call_output"
                || !completed(call)
                || !completed(result)
            {
                return None;
            }
            prior
        }
        _ => return None,
    };
    let boundary = prior
        .iter()
        .rposition(|item| text(item, "role") == Some(b"user"))
        .unwrap_or(0);
    Some(ToolHistory {
        retained: tool_digest(&prior[..boundary])?,
        current: tool_digest(&prior[boundary..])?,
    })
}

fn tool_digest(items: &[Json]) -> Option<[u8; 32]> {
    let mut hash = Sha256::new();
    for item in items {
        if matches!(
            text(item, "type"),
            Some(b"function_call" | b"function_call_output")
        ) {
            let bytes = item.dump_limited(1 << 20).ok()?;
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(&bytes);
        }
    }
    Some(hash.finalize())
}

impl CodexTurn {
    pub(crate) fn read(request: &Json, meta: &Json) -> Option<Self> {
        if text(meta, "originator")? != b"codex_exec" {
            return None;
        }
        let details = parse_json(text(meta, "x-codex-turn-metadata")?).ok()?;
        let thread = text(meta, "thread_id")?;
        let turn = text(meta, "turn_id")?;
        let window = text(meta, "x-codex-window-id")?;
        if [thread, turn, window]
            .iter()
            .any(|s| s.is_empty() || s.len() > 128)
            || text(meta, "session_id")? != thread
            || text(request, "prompt_cache_key")? != thread
            || text(&details, "session_id")? != thread
            || text(&details, "thread_id")? != thread
            || text(&details, "turn_id")? != turn
            || text(&details, "window_id")? != window
            || text(request, "tool_choice")? != b"auto"
        {
            return None;
        }
        let empty = request.find("tools").ok()??.array().ok()?.is_empty();
        let summary = match text(&details, "request_kind")? {
            b"turn" if !empty => false,
            b"compaction" if empty => {
                let info = details.find("compaction").ok()??;
                if text(info, "implementation")? != b"responses"
                    || text(info, "phase")? != b"mid_turn"
                    || request.find("parallel_tool_calls").ok()??.boolean().ok()?
                {
                    return None;
                }
                true
            }
            _ => return None,
        };
        Some(Self {
            scope: Scope {
                thread: thread.to_vec(),
                turn: turn.to_vec(),
                window: window.to_vec(),
            },
            summary,
            tool_history: tool_history(request.find("input").ok()??, summary)?,
            last_namespace_len: None,
            discovery: None,
        })
    }
}

pub(crate) struct SavedTools {
    discovery: Option<discovery::Record>,
    scope: Scope,
    declarations: Vec<u8>,
    tool_history: ToolHistory,
    tool_identity: [u8; 32],
    call_id: Vec<u8>,
    name: Vec<u8>,
    namespace_len: Option<usize>,
    arguments: Vec<u8>,
    pub(crate) prompt_len: usize,
    pub(crate) prior_reasoning: usize,
}

// A direct name and several namespace splits can render as the same declaration. Admitted names contain no zero bytes.
fn tool_identity(request: &AdmittedChat, declarations: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(declarations);
    for tool in &request.namespaced {
        hash.update(&[0]);
        hash.update(&tool.namespace);
        hash.update(&[0]);
        hash.update(&tool.member);
    }
    hash.finalize()
}

impl SavedTools {
    pub(crate) fn capture(
        request: &AdmittedChat,
        calls: &[CompletedToolCall],
        prompt_len: usize,
        prior_reasoning: usize,
    ) -> Option<Self> {
        let turn = request.codex.as_ref()?;
        let [call] = calls else { return None };
        if turn.summary || call.arguments_json.len() > 65536 || prompt_len == 0 {
            return None;
        }
        let name = match &call.namespace {
            None => call.name.clone(),
            Some(ns) => crate::protocols::qualified_tool_name(ns, &call.name),
        };
        let declarations = request
            .render
            .find("tools")
            .ok()??
            .dump_limited(65536)
            .ok()?;
        Some(Self {
            scope: turn.scope.clone(),
            discovery: None,
            tool_history: turn.tool_history,
            tool_identity: tool_identity(request, &declarations),
            declarations,
            call_id: call.id.clone(),
            name,
            namespace_len: call.namespace.as_ref().map(Vec::len),
            arguments: call.arguments_json.clone(),
            prompt_len,
            prior_reasoning,
        })
    }

    fn summary_turn<'a>(&self, request: &'a AdmittedChat) -> Option<&'a CodexTurn> {
        let turn = request.codex.as_ref()?;
        (turn.summary
            && self.scope == turn.scope
            && self.tool_history == turn.tool_history
            && request.manifest.is_empty())
        .then_some(turn)
    }

    // Only the renderer sees this copy. The summary's parser and stream emitter keep their empty manifests.
    pub(crate) fn render_summary(
        &self,
        request: &AdmittedChat,
    ) -> Option<(Json, Option<Vec<usize>>)> {
        let turn = self.summary_turn(request)?;
        let messages = request.render.find("messages").ok()??.array().ok()?;
        let [.., assistant, result, instruction] = messages.as_slice() else {
            return None;
        };
        let [call] = assistant.find("tool_calls").ok()??.array().ok()?.as_slice() else {
            return None;
        };
        let function = call.find("function").ok()??;
        if text(instruction, "role")? != b"user"
            || text(result, "tool_call_id")? != self.call_id
            || text(call, "id")? != self.call_id
            || turn.last_namespace_len != self.namespace_len
            || text(function, "name")? != self.name
            || text(function, "arguments")? != self.arguments
        {
            return None;
        }
        let truncated = messages.iter().filter_map(shell_result).any(|r| r.clipped);
        let mut render = request.render.object().ok()?.clone();
        let (_, tools) = render.iter_mut().find(|(k, _)| k == b"tools")?;
        *tools = parse_json(&self.declarations).ok()?;
        // Qwen4's tool header invites calls. State the current restriction at the end so the shared prefix stays intact.
        let (_, Json::Array(messages)) = render.iter_mut().find(|(k, _)| k == b"messages")? else {
            return None;
        };
        let instruction = text_end(messages.last_mut()?)?;
        instruction.extend_from_slice(b"\n\nThe tools listed above are unavailable during compaction. Return only the handoff summary.");
        if truncated {
            instruction.extend_from_slice(b"\n\nSome tool output was truncated. Preserve facts verified elsewhere. If needed evidence is missing, mark it unknown and tell the next agent to read the omitted section directly before acting. Do not guess from surrounding data or repeat a read that hides the same text.");
        }
        Some((Json::Object(render), self.summary_positions()))
    }
}

pub(crate) const HANDOFF_PREFIX: &str = "Another language model started to solve this problem and produced a summary of its thinking process. You also have access to the state of the tools that were used by that language model. Use this to build on the work that has already been done and avoid duplicating work. Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:\n";

// A local compaction keeps the initial instruction but drops the completed call. Bind the next window to the exact handoff and its original inputs without retaining shell output.
pub(crate) struct Handoff {
    scope: Scope,
    at: usize,
    quoted: std::ops::Range<usize>,
    fingerprint: [u8; 32],
}

fn fingerprint(
    request: &AdmittedChat,
    tools: &[u8; 32],
    prefix: &[Json],
    summary: &[u8],
) -> Option<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(tools);
    hash.update(&request.codex.as_ref()?.tool_history.retained);
    let render = &request.render;
    for key in ["enable_thinking", "reasoning_effort"] {
        let value = render.find(key).ok()?.unwrap_or(&Json::Null);
        hash.update(&value.dump_limited(128).ok()?);
    }
    hash.update(&(prefix.len() as u64).to_le_bytes());
    for message in prefix {
        if let Some(body) = user_text(message) {
            if body.len() > 1 << 20 {
                return None;
            }
            hash.update(b"user");
            hash.update(&(body.len() as u64).to_le_bytes());
            hash.update(&body);
        } else {
            hash.update(&message.dump_limited(1 << 20).ok()?);
        }
    }
    hash.update(summary);
    Some(hash.finalize())
}

impl Scope {
    fn successor(&self) -> Option<Self> {
        let number = self
            .window
            .strip_prefix(self.thread.as_slice())?
            .strip_prefix(b":")?;
        let n = std::str::from_utf8(number).ok()?.parse::<u32>().ok()?;
        if n.to_string().as_bytes() != number {
            return None;
        }
        let mut next = self.clone();
        next.window = self.thread.clone();
        next.window
            .extend_from_slice(format!(":{}", n.checked_add(1)?).as_bytes());
        Some(next)
    }
}

const REMINDER: &[u8] = b"\n\nThe requested command has already finished. Use the findings above to complete the remaining work directly. Avoid another full read of unchanged inputs.";

#[derive(PartialEq)]
enum FileRead {
    Original,
    SuccessfulRetry,
    Superseded,
}

// Repeated spaces between plain words do not change a read. Never interpret shell syntax.
fn plain_words(cmd: &[u8]) -> Option<impl Iterator<Item = &[u8]> + Clone> {
    if cmd.len() > 4096
        || !cmd
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b" _./-".contains(b))
    {
        return None;
    }
    Some(cmd.split(|&b| b == b' ').filter(|word| !word.is_empty()))
}

// The macOS tools stop parsing options at the first operand. Decline a hint when the arguments are ambiguous.
fn file_names<'a>(
    command: &[u8],
    words: impl Iterator<Item = &'a [u8]> + Clone,
) -> Option<impl Iterator<Item = Vec<u8>>> {
    let mut words = words.peekable();
    while let Some(option) = words.next_if(|word| word.starts_with(b"-") && *word != b"-") {
        if option == b"--" {
            break;
        }
        let flags: &[u8] = match command {
            b"cat" => b"belnstuv",
            b"wc" => b"Lclmw",
            b"tail" => b"Ffqrv",
            b"head" => b"",
            _ => return None,
        };
        let mut rest = &option[1..];
        while let Some((flag, more)) = rest.split_first()
            && flags.contains(flag)
        {
            rest = more;
        }
        if rest.is_empty() {
            continue;
        }
        if !matches!(command, b"head" | b"tail") {
            return None;
        }
        let count = match rest {
            b"-lines" | b"-bytes" | b"n" | b"c" => words.next()?,
            b"-blocks" | b"b" if command == b"tail" => words.next()?,
            [b'n' | b'c', value @ ..] => value,
            [b'b', value @ ..] if command == b"tail" => value,
            [b'0'..=b'9', ..] => rest,
            _ => return None,
        };
        let count = if command == b"tail" {
            count.strip_prefix(b"-").unwrap_or(count)
        } else {
            count
        };
        if count.is_empty() || !count.iter().all(u8::is_ascii_digit) {
            return None;
        }
    }
    if words.clone().any(|word| word == b"-") {
        return None;
    }
    // A retry may name just one file or spell its path differently.
    Some(words.filter_map(|word| {
        word.rsplit(|&b| b == b'/')
            .find(|part| !matches!(*part, b"" | b"." | b".."))
            .map(<[u8]>::to_ascii_lowercase)
    }))
}

impl Handoff {
    pub(crate) fn capture(
        saved: &SavedTools,
        request: &AdmittedChat,
        summary: &[u8],
    ) -> Option<Self> {
        saved.summary_turn(request)?;
        if saved.name != b"exec_command" || summary.is_empty() || summary.len() > 65536 {
            return None;
        }
        let args = parse_json(&saved.arguments).ok()?;
        let cmd = text(&args, "cmd")?;
        if args.object().ok()?.len() != 1 {
            return None;
        }
        let messages = request.render.find("messages").ok()??.array().ok()?;
        let [prefix @ .., _, result, _] = messages.as_slice() else {
            return None;
        };
        // Limit the reminder to a single plain file read quoted in both the task and the returned summary.
        let mut words = plain_words(cmd)?;
        let command = words.next()?;
        if !matches!(command, b"cat" | b"head" | b"tail" | b"wc")
            || file_names(command, words)?.next().is_none()
        {
            return None;
        }
        let quoted = format!("`{}`", std::str::from_utf8(cmd).ok()?);
        let prefix = match prefix {
            [earlier @ .., prior]
                if user_text(prior)
                    .is_some_and(|body| body.starts_with(HANDOFF_PREFIX.as_bytes())) =>
            {
                earlier
            }
            _ => prefix,
        };
        let instruction = user_text(prefix.last()?)?;
        let start = std::str::from_utf8(&instruction).ok()?.find(&quoted)?;
        let status = shell_result(result)?;
        if !status.succeeded || !std::str::from_utf8(summary).ok()?.contains(&quoted) {
            return None;
        }
        Some(Self {
            scope: saved.scope.successor()?,
            at: prefix.len(),
            quoted: start..start + quoted.len(),
            fingerprint: fingerprint(request, &saved.tool_identity, prefix, summary)?,
        })
    }

    fn check(&self, request: &AdmittedChat, tools: &[u8; 32]) -> Option<FileRead> {
        let render = &request.render;
        let turn = request.codex.as_ref()?;
        if self.scope != turn.scope {
            return None;
        }
        let messages = render.find("messages").ok()??.array().ok()?;
        let body = user_text(messages.get(self.at)?)?;
        let summary = body.strip_prefix(HANDOFF_PREFIX.as_bytes())?;
        if fingerprint(request, tools, &messages[..self.at], summary)? != self.fingerprint {
            return None;
        }
        let end = messages.len().checked_sub(usize::from(turn.summary))?;
        if messages
            .get(self.at + 1..end)?
            .iter()
            .any(|m| !matches!(text(m, "role"), Some(b"assistant" | b"tool")))
        {
            return None;
        }
        let task = user_text(messages[..self.at].last()?)?;
        let quoted = task.get(self.quoted.clone())?;
        let mut words = plain_words(quoted.strip_prefix(b"`")?.strip_suffix(b"`")?)?;
        let command = words.next()?;
        let files: HashSet<_> = file_names(command, words.clone())?.collect();
        for (idx, message) in messages[..end].iter().enumerate().skip(self.at + 1) {
            let Some(calls) = message.find("tool_calls").ok()? else {
                continue;
            };
            for call in calls.array().ok()? {
                let function = call.find("function").ok()??;
                if text(function, "name")? != b"exec_command" {
                    continue;
                }
                let args = parse_json(text(function, "arguments")?).ok()?;
                let Some(mut retry) = plain_words(text(&args, "cmd")?) else {
                    return Some(FileRead::Superseded);
                };
                let retry_command = retry.next()?;
                // A summary has already matched its final single call and result against SavedTools.
                if turn.summary
                    && retry_command == command
                    && retry.clone().eq(words.clone())
                    && idx + 2 == end
                    && args.object().ok()?.len() == 1
                    && shell_result(&messages[idx + 1]).is_some_and(|r| r.succeeded)
                {
                    return Some(FileRead::SuccessfulRetry);
                }
                if file_names(retry_command, retry)
                    .is_none_or(|mut names| names.any(|name| files.contains(&name)))
                {
                    return Some(FileRead::Superseded);
                }
            }
        }
        Some(FileRead::Original)
    }

    // A retry needs a fresh capture. Only an unrelated call can carry the original read forward.
    pub(crate) fn advance(
        &self,
        saved: &SavedTools,
        request: &AdmittedChat,
        summary: &[u8],
    ) -> Option<Self> {
        saved.summary_turn(request)?;
        if self.scope != saved.scope
            || summary.len() > 65536
            || self.check(request, &saved.tool_identity)? != FileRead::Original
        {
            return None;
        }
        let messages = request.render.find("messages").ok()??.array().ok()?;
        let prefix = messages.get(..self.at)?;
        let task = user_text(prefix.last()?)?;
        let quoted = task.get(self.quoted.clone())?;
        if !std::str::from_utf8(summary)
            .ok()?
            .contains(std::str::from_utf8(quoted).ok()?)
        {
            return None;
        }
        Some(Self {
            scope: saved.scope.successor()?,
            at: self.at,
            quoted: self.quoted.clone(),
            fingerprint: fingerprint(request, &saved.tool_identity, prefix, summary)?,
        })
    }

    fn body<'a>(&self, render: &'a mut Json) -> Option<&'a mut Vec<u8>> {
        let Json::Object(values) = render else {
            return None;
        };
        let (_, Json::Array(history)) = values.iter_mut().find(|(k, _)| k == b"messages")? else {
            return None;
        };
        text_end(history.get_mut(self.at)?)
    }

    // Reconstruct the prefix seen by the last call and report whether to remove the reminder after checking it.
    pub(crate) fn restore_prefix(
        &self,
        saved: &SavedTools,
        request: &AdmittedChat,
        render: &mut Json,
    ) -> Option<bool> {
        let read = self.check(request, &saved.tool_identity)?;
        self.body(render)?.extend_from_slice(REMINDER);
        Some(read == FileRead::Superseded)
    }

    pub(crate) fn remove_reminder(&self, render: &mut Json) -> Option<()> {
        let body = self.body(render)?;
        body.truncate(body.strip_suffix(REMINDER)?.len());
        Some(())
    }

    pub(crate) fn render(&self, request: &AdmittedChat) -> Option<Json> {
        let tools = request
            .render
            .find("tools")
            .ok()??
            .dump_limited(65536)
            .ok()?;
        if self.check(request, &tool_identity(request, &tools))? != FileRead::Original {
            return None;
        }
        let mut render = request.render.clone();
        self.body(&mut render)?.extend_from_slice(REMINDER);
        Some(render)
    }
}

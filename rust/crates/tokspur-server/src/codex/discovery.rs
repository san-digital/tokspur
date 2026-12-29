//! Only an admitted, same-turn Responses replay can supply a placement candidate.
//! Bind the wire identities too. Rendering alone drops call IDs and flattens namespaces.

use super::{CodexTurn, SavedTools, completed, text};
use crate::admission::AdmittedChat;
use std::borrow::Cow;
use tokspur_json::Json;
use tokspur_text::sha256::Sha256;

type Digest = [u8; 32];

#[derive(Clone)]
pub(super) struct Wire {
    history: Digest,
    parent: Option<Digest>,
    declarations: Vec<Digest>,
    // Each namespace lists the indices and original description lengths of members with room for its description.
    descriptions: Vec<Vec<(usize, usize)>>,
}

pub(super) struct Record {
    history: Option<Digest>,
    tools: Vec<(Digest, usize)>,
}

fn extend(previous: Digest, item: &Json) -> Option<Digest> {
    let mut hash = Sha256::new();
    hash.update(&previous);
    hash.update(&item.dump_limited(1 << 20).ok()?);
    Some(hash.finalize())
}

fn replay_start(input: &[Json]) -> Option<usize> {
    let [prior @ .., call, result] = input else {
        return None;
    };
    let id = text(call, "call_id")?;
    if text(call, "type")? != b"function_call"
        || text(result, "type")? != b"function_call_output"
        || text(result, "call_id")? != id
        || !completed(call)
        || !completed(result)
        || prior.iter().any(|item| text(item, "call_id") == Some(id))
    {
        return None;
    }
    let reasoning = prior
        .last()
        .is_some_and(|item| text(item, "type") == Some(b"reasoning"));
    Some(prior.len() - usize::from(reasoning))
}

impl Wire {
    fn read(input: &Json, count: usize) -> Option<Self> {
        let tools = input.find("tools").ok()??;
        if count == 0 || count > 64 || tools.dump_limited(65536).is_err() {
            return None;
        }
        let mut declarations = Vec::with_capacity(count);
        let mut descriptions = Vec::new();
        for tool in tools.array().ok()? {
            if text(tool, "type")? == b"namespace" {
                let members = tool.find("tools").ok()??.array().ok()?;
                if members.is_empty() || members.len() > count - declarations.len() {
                    return None;
                }
                let mut header = tool.object().ok()?.clone();
                header.retain(|(key, _)| key != b"tools");
                let prefix = extend([0; 32], &Json::Object(header))?;
                let label = text(tool, "description").unwrap_or_default();
                let mut eligible = Vec::new();
                for member in members {
                    if !label.is_empty() {
                        let function = member.find("function").ok()?.unwrap_or(member);
                        let description = text(function, "description").unwrap_or_default();
                        if crate::protocols::namespace_description_fits(description, label) {
                            eligible.push((declarations.len(), description.len()));
                        }
                    }
                    declarations.push(extend(prefix, member)?);
                }
                if eligible.len() > 1 {
                    descriptions.push(eligible);
                }
            } else {
                if declarations.len() == count {
                    return None;
                }
                declarations.push(extend([0; 32], tool)?);
            }
        }
        if declarations.len() != count {
            return None;
        }
        let items = input.find("input").ok()??.array().ok()?;
        let start = replay_start(items);
        let mut parent = None;
        let mut history = [0; 32];
        for key in ["instructions", "reasoning", "parallel_tool_calls"] {
            history = extend(history, input.find(key).ok()?.unwrap_or(&Json::Null))?;
        }
        for (i, item) in items.iter().enumerate() {
            if Some(i) == start {
                parent = Some(history);
            }
            history = extend(history, item)?;
        }
        Some(Self {
            history,
            parent,
            declarations,
            descriptions,
        })
    }
}

fn member_fields(tool: &mut Json) -> Option<&mut Vec<(Vec<u8>, Json)>> {
    let Json::Object(fields) = tool else {
        return None;
    };
    let (_, Json::Object(function)) = fields.iter_mut().find(|(key, _)| key == b"function")? else {
        return None;
    };
    Some(function)
}

impl CodexTurn {
    // Admission attaches a namespace description to the first eligible member in wire order. Keep it on the first member in prompt order when a new tool precedes an earlier one.
    pub(crate) fn discovery_render<'a>(
        &self,
        render: &'a Json,
        positions: &[usize],
    ) -> Option<Cow<'a, Json>> {
        let wire = self.discovery.as_ref()?;
        if positions.len() != wire.declarations.len() {
            return None;
        }
        let mut candidate = Cow::Borrowed(render);
        for eligible in &wire.descriptions {
            let &(source, len) = eligible.first()?;
            let &(target, _) = eligible.iter().min_by_key(|(i, _)| positions[*i])?;
            if source == target {
                continue;
            }
            let Json::Object(fields) = candidate.to_mut() else {
                return None;
            };
            let (_, Json::Array(tools)) = fields.iter_mut().find(|(key, _)| key == b"tools")?
            else {
                return None;
            };
            let old = member_fields(tools.get_mut(source)?)?;
            let (_, Json::String(description)) =
                old.iter_mut().find(|(key, _)| key == b"description")?
            else {
                return None;
            };
            let label = description
                .get(if len == 0 { 0 } else { len + 2 }..)?
                .to_vec();
            description.truncate(len);
            if len == 0 {
                old.retain(|(key, _)| key != b"description");
            }
            let new = member_fields(tools.get_mut(target)?)?;
            if let Some((_, Json::String(description))) =
                new.iter_mut().find(|(key, _)| key == b"description")
            {
                description.extend_from_slice(b"\n\n");
                description.extend_from_slice(&label);
            } else {
                // Template JSON preserves the order of the admitted fields.
                new.insert(1, (b"description".to_vec(), Json::String(label)));
            }
        }
        Some(candidate)
    }

    pub(crate) fn observe_discovery(&mut self, input: &Json, count: usize) {
        if !self.summary {
            self.discovery = Wire::read(input, count);
        }
    }
}

impl SavedTools {
    pub(crate) fn remember_discovery(
        &mut self,
        request: &AdmittedChat,
        positions: Option<Vec<usize>>,
        content: &[u8],
    ) {
        if !content.is_empty() && positions.is_none() {
            return;
        }
        let Some(turn) = request.codex.as_ref() else {
            return;
        };
        let Some(wire) = turn.discovery.as_ref() else {
            return;
        };
        let positions = positions.unwrap_or_else(|| vec![0; wire.declarations.len()]);
        // Compaction replays the placed declarations. Keep the wire identity for checking the resumed request.
        let Some(render) = turn.discovery_render(&request.render, &positions) else {
            return;
        };
        if let Cow::Owned(render) = render {
            let Some(tools) = render
                .find("tools")
                .ok()
                .flatten()
                .and_then(|tools| tools.dump_limited(65536).ok())
            else {
                return;
            };
            self.declarations = tools;
        }
        self.discovery = Some(Record {
            // A reply with text can restore existing positions for a summary. Only a bare tool call can extend them.
            history: content.is_empty().then_some(wire.history),
            tools: wire.declarations.iter().copied().zip(positions).collect(),
        });
    }

    pub(super) fn summary_positions(&self) -> Option<Vec<usize>> {
        let tools = &self.discovery.as_ref()?.tools;
        tools
            .iter()
            .any(|(_, at)| *at != 0)
            .then(|| tools.iter().map(|(_, at)| *at).collect())
    }

    pub(crate) fn discovery_positions(&self, request: &AdmittedChat) -> Option<Vec<usize>> {
        let turn = request.codex.as_ref()?;
        let wire = turn.discovery.as_ref()?;
        let record = self.discovery.as_ref()?;
        if turn.summary
            || self.scope != turn.scope
            || wire.parent? != record.history?
            || request.named_tool_choice
            || request.tool_choice != b"auto"
            || turn.last_namespace_len != self.namespace_len
        {
            return None;
        }
        let messages = request.render.find("messages").ok()??.array().ok()?;
        let [.., assistant, result] = messages.as_slice() else {
            return None;
        };
        let [call] = assistant.find("tool_calls").ok()??.array().ok()?.as_slice() else {
            return None;
        };
        let function = call.find("function").ok()??;
        if text(result, "role")? != b"tool"
            || text(result, "tool_call_id")? != self.call_id
            || text(call, "id")? != self.call_id
            || text(function, "name")? != self.name
            || text(function, "arguments")? != self.arguments
        {
            return None;
        }
        // Names are unique after admission. The previous list must be an unchanged subsequence.
        let mut previous = record.tools.iter().peekable();
        let mut positions = Vec::with_capacity(wire.declarations.len());
        for tool in &wire.declarations {
            let position = previous
                .next_if(|(key, _)| key == tool)
                .map_or(messages.len(), |(_, at)| *at);
            positions.push(position);
        }
        (previous.next().is_none() && positions.iter().any(|&p| p != 0)).then_some(positions)
    }
}

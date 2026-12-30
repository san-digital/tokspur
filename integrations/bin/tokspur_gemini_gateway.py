#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local zero-egress Google Gemini `/v1beta` -> tokspur OpenAI Gateway.

Allows Google Antigravity CLI (`agy` via `GOOGLE_GEMINI_BASE_URL`) and any
Google GenAI / Gemini REST or SSE client to run directly on local Apple Silicon
Metal via `tokspur serve` (`http://127.0.0.1:18081/v1`).

Supported routes:
  - GET  /healthz
  - GET  /v1beta/models
  - GET  /v1beta/models/{model}
  - POST /v1beta/models/{model}:countTokens
  - POST /v1beta/models/{model}:generateContent
  - POST /v1beta/models/{model}:streamGenerateContent (?alt=sse & JSON array)

Security:
  - Listens strictly on loopback `127.0.0.1` by default.
  - Rejects browser requests carrying an `Origin` header (`403 Forbidden`),
    preserving tokspur's anti-CSRF local security boundary.
  - Automatically loads tokspur's `0600` bearer token from `TOKSPUR_API_KEY`
    or `tokspur key` for upstream loopback calls.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

GATEWAY_VERSION = "1.2.0"

# Bypass ambient HTTP_PROXY/ALL_PROXY so strict 127.0.0.1 traffic never routes via an external proxy.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


_GEMINI_TYPE_MAP = {
    "TYPE_UNSPECIFIED": "string",
    "STRING": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
    "ARRAY": "array",
    "OBJECT": "object",
    "NULL": "null",
}

_UNSUPPORTED_SCHEMA_KEYS = {
    "propertyOrdering",
    "example",
    "maxItems",
    "minItems",
}


def normalize_gemini_schema(schema: Any) -> dict[str, Any]:
    """Recursively convert Gemini `Schema` (uppercase types, nullable) into standard JSON Schema."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    out: dict[str, Any] = {}
    nullable = bool(schema.get("nullable", False))

    for key, val in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS or key == "nullable":
            continue
        if key == "type":
            if isinstance(val, str):
                mapped = _GEMINI_TYPE_MAP.get(val.upper(), val.lower())
                out["type"] = [mapped, "null"] if (nullable and mapped != "null") else mapped
            elif isinstance(val, list):
                mapped_list = [
                    _GEMINI_TYPE_MAP.get(str(x).upper(), str(x).lower()) for x in val
                ]
                if nullable and "null" not in mapped_list:
                    mapped_list.append("null")
                out["type"] = mapped_list
        elif key == "properties" and isinstance(val, dict):
            out["properties"] = {
                prop_name: normalize_gemini_schema(prop_schema)
                for prop_name, prop_schema in val.items()
            }
        elif key == "items":
            if isinstance(val, dict):
                out["items"] = normalize_gemini_schema(val)
            elif isinstance(val, list):
                out["items"] = [normalize_gemini_schema(item) for item in val]
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(val, list):
            out[key] = [normalize_gemini_schema(item) for item in val]
        elif key == "additionalProperties" and isinstance(val, dict):
            out[key] = normalize_gemini_schema(val)
        elif key in ("$defs", "definitions") and isinstance(val, dict):
            out[key] = {
                def_name: normalize_gemini_schema(def_schema)
                for def_name, def_schema in val.items()
            }
        else:
            out[key] = val

    if "type" not in out and "properties" in out:
        out["type"] = ["object", "null"] if nullable else "object"
    return out


def _extract_system_text(sys_inst: Any) -> str:
    if isinstance(sys_inst, str):
        return sys_inst
    if isinstance(sys_inst, dict):
        parts = sys_inst.get("parts", [])
        if isinstance(parts, dict):
            parts = [parts]
        if isinstance(parts, list):
            texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and "text" in p]
            return "\n".join(t for t in texts if t)
    return ""


def gemini_to_openai_request(body: dict[str, Any], target_model: str = "tokspur", stream: bool = False) -> dict[str, Any]:
    """Translate a Gemini `GenerateContentRequest` dict into an OpenAI `/v1/chat/completions` payload."""
    messages: list[dict[str, Any]] = []

    sys_text = _extract_system_text(body.get("systemInstruction") or body.get("system_instruction"))
    if sys_text:
        messages.append({"role": "system", "content": sys_text})

    # Track FIFO queue of tool_call_ids by function name so `functionResponse` without explicit `id` links cleanly.
    pending_ids_by_name: dict[str, deque[str]] = defaultdict(deque)
    call_seq = 0

    contents = body.get("contents", [])
    if isinstance(contents, dict):
        contents = [contents]

    for turn in contents if isinstance(contents, list) else []:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("role") or "user").lower()
        parts = turn.get("parts", [])
        if isinstance(parts, dict):
            parts = [parts]
        if not isinstance(parts, list):
            continue

        if raw_role == "model":
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if part.get("thought") is True:
                    # Skip replaying internal model thought parts into prompt text
                    continue
                if "text" in part and part["text"] is not None:
                    text_chunks.append(str(part["text"]))
                fc = part.get("functionCall") or part.get("function_call")
                if isinstance(fc, dict):
                    call_seq += 1
                    fn_name = str(fc.get("name") or f"tool_{call_seq}")
                    call_id = str(fc.get("id") or f"call_{call_seq}_{fn_name}")
                    fn_args = fc.get("args", {})
                    args_json = fn_args if isinstance(fn_args, str) else json.dumps(fn_args or {})
                    pending_ids_by_name[fn_name].append(call_id)
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": args_json,
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            joined_text = "".join(text_chunks)
            if tool_calls:
                assistant_msg["content"] = joined_text if joined_text else None
                assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)
            elif joined_text:
                if (
                    messages
                    and messages[-1].get("role") == "assistant"
                    and not messages[-1].get("tool_calls")
                    and isinstance(messages[-1].get("content"), str)
                ):
                    prev_a = messages[-1]["content"]
                    messages[-1]["content"] = f"{prev_a}\n\n{joined_text}" if prev_a else joined_text
                else:
                    assistant_msg["content"] = joined_text
                    messages.append(assistant_msg)
        else:
            # `user` or `function` / `tool` role
            user_texts: list[str] = []
            tool_msgs: list[dict[str, Any]] = []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if "text" in part and part["text"] is not None:
                    user_texts.append(str(part["text"]))
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict):
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
                    b64_data = inline.get("data")
                    if isinstance(b64_data, str) and (mime.startswith("text/") or mime == "application/json"):
                        import base64

                        try:
                            decoded = base64.b64decode(b64_data).decode("utf-8", errors="replace")
                            user_texts.append(decoded)
                        except Exception:
                            pass
                fr = part.get("functionResponse") or part.get("function_response")
                if isinstance(fr, dict):
                    fn_name = str(fr.get("name") or "tool")
                    explicit_id = fr.get("id")
                    if explicit_id:
                        matched_id = str(explicit_id)
                        # Remove from deque if present
                        if matched_id in pending_ids_by_name[fn_name]:
                            pending_ids_by_name[fn_name].remove(matched_id)
                    elif pending_ids_by_name[fn_name]:
                        matched_id = pending_ids_by_name[fn_name].popleft()
                    else:
                        call_seq += 1
                        matched_id = f"call_{call_seq}_{fn_name}"
                    resp_obj = fr.get("response", {})
                    if isinstance(resp_obj, dict) and set(resp_obj.keys()) == {"output"} and isinstance(resp_obj["output"], str):
                        resp_str = resp_obj["output"]
                    elif isinstance(resp_obj, str):
                        resp_str = resp_obj
                    else:
                        resp_str = json.dumps(resp_obj)
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": matched_id,
                            "content": resp_str,
                        }
                    )
            # Emit tool messages first (immediately following assistant tool_calls), then any user text
            messages.extend(tool_msgs)
            non_empty_texts = [t for t in user_texts if t]
            if non_empty_texts:
                merged_user = "\n".join(non_empty_texts)
                if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
                    prev_u = messages[-1]["content"]
                    messages[-1]["content"] = f"{prev_u}\n\n{merged_user}" if prev_u else merged_user
                else:
                    messages.append({"role": "user", "content": merged_user})
            elif user_texts and not tool_msgs:
                if not (messages and messages[-1].get("role") == "user"):
                    messages.append({"role": "user", "content": ""})

    if not messages:
        messages.append({"role": "user", "content": ""})

    openai_req: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "stream": stream,
    }
    if stream:
        openai_req["stream_options"] = {"include_usage": True}

    # Tools translation
    openai_tools: list[dict[str, Any]] = []
    for tool_group in body.get("tools", []) if isinstance(body.get("tools"), list) else []:
        if not isinstance(tool_group, dict):
            continue
        decls = tool_group.get("functionDeclarations") or tool_group.get("function_declarations") or []
        for decl in decls if isinstance(decls, list) else []:
            if not isinstance(decl, dict) or not decl.get("name"):
                continue
            raw_params = decl.get("parametersJsonSchema") or decl.get("parameters_json_schema")
            if isinstance(raw_params, dict):
                params_schema = raw_params
            elif "parameters" in decl and isinstance(decl["parameters"], dict):
                params_schema = normalize_gemini_schema(decl["parameters"])
            else:
                params_schema = {"type": "object", "properties": {}}
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(decl["name"]),
                        "description": str(decl.get("description") or ""),
                        "parameters": params_schema,
                    },
                }
            )
    if openai_tools:
        openai_req["tools"] = openai_tools

        tool_cfg = body.get("toolConfig") or body.get("tool_config")
        if isinstance(tool_cfg, dict):
            fc_cfg = tool_cfg.get("functionCallingConfig") or tool_cfg.get("function_calling_config")
            if isinstance(fc_cfg, dict):
                mode = str(fc_cfg.get("mode") or "AUTO").upper()
                allowed = fc_cfg.get("allowedFunctionNames") or fc_cfg.get("allowed_function_names") or []
                if mode == "NONE":
                    openai_req["tool_choice"] = "none"
                elif mode == "ANY":
                    if isinstance(allowed, list) and len(allowed) == 1:
                        openai_req["tool_choice"] = {
                            "type": "function",
                            "function": {"name": str(allowed[0])},
                        }
                    else:
                        openai_req["tool_choice"] = "required"
                else:
                    openai_req["tool_choice"] = "auto"

    # Generation config translation
    gen = body.get("generationConfig") or body.get("generation_config")
    if isinstance(gen, dict):
        if "temperature" in gen and gen["temperature"] is not None:
            openai_req["temperature"] = float(gen["temperature"])
        if ("topP" in gen and gen["topP"] is not None) or ("top_p" in gen and gen["top_p"] is not None):
            openai_req["top_p"] = float(gen.get("topP") if gen.get("topP") is not None else gen["top_p"])
        max_out = gen.get("maxOutputTokens") if gen.get("maxOutputTokens") is not None else gen.get("max_output_tokens")
        if max_out is not None:
            openai_req["max_tokens"] = int(max_out)
        stops = gen.get("stopSequences") if gen.get("stopSequences") is not None else gen.get("stop_sequences")
        if isinstance(stops, list) and stops:
            openai_req["stop"] = [str(s) for s in stops]
        resp_mime = gen.get("responseMimeType") or gen.get("response_mime_type")
        if resp_mime == "application/json":
            resp_schema = (
                gen.get("responseJsonSchema")
                or gen.get("response_json_schema")
                or (normalize_gemini_schema(gen["responseSchema"]) if isinstance(gen.get("responseSchema"), dict) else None)
            )
            json_hint = "Respond strictly with valid JSON only (no markdown code fences)."
            if isinstance(resp_schema, dict):
                openai_req["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "gemini_response", "schema": resp_schema},
                }
                json_hint += f" Schema: {json.dumps(resp_schema)}"
            else:
                openai_req["response_format"] = {"type": "json_object"}
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] = f"{messages[0]['content']}\n\n{json_hint}"
            else:
                messages.insert(0, {"role": "system", "content": json_hint})

        think_cfg = gen.get("thinkingConfig") or gen.get("thinking_config")
        if isinstance(think_cfg, dict):
            budget = think_cfg.get("thinkingBudget") if "thinkingBudget" in think_cfg else think_cfg.get("thinking_budget")
            level = think_cfg.get("thinkingLevel") or think_cfg.get("thinking_level")
            if budget == 0:
                openai_req["reasoning_effort"] = "none"
            elif isinstance(level, str) and level.lower() in ("none", "low", "medium", "high"):
                openai_req["reasoning_effort"] = level.lower()


    return openai_req


def _map_finish_reason(reason: str | None) -> str:
    if not reason:
        return "STOP"
    r = reason.lower()
    if r == "length":
        return "MAX_TOKENS"
    if r == "content_filter":
        return "SAFETY"
    # Note: in Gemini API, tool_calls still use finishReason "STOP"
    return "STOP"


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {}


def openai_to_gemini_response(data: dict[str, Any], model_version: str = "tokspur") -> dict[str, Any]:
    """Translate a non-streaming OpenAI chat completion response into a Gemini `GenerateContentResponse`."""
    choices = data.get("choices", [])
    choice = choices[0] if choices else {}
    msg = choice.get("message", {}) if isinstance(choice, dict) else {}

    parts: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append({"text": reasoning, "thought": True})

    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append({"text": content})
    elif isinstance(content, list):
        joined_blocks = "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("text") is not None
        )
        if joined_blocks:
            parts.append({"text": joined_blocks})

    for tc in msg.get("tool_calls", []) if isinstance(msg.get("tool_calls"), list) else []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", {}) if isinstance(tc.get("function"), dict) else {}
        fc_obj: dict[str, Any] = {
            "name": str(fn.get("name") or "tool"),
            "args": _parse_tool_args(fn.get("arguments")),
        }
        if tc.get("id"):
            fc_obj["id"] = str(tc["id"])
        parts.append({"functionCall": fc_obj})

    if not parts:
        parts.append({"text": ""})

    usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))

    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": _map_finish_reason(choice.get("finish_reason")),
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": p_tok,
            "candidatesTokenCount": c_tok,
            "totalTokenCount": t_tok,
        },
        "modelVersion": data.get("model") or model_version,
    }


def estimate_gemini_tokens(body: dict[str, Any]) -> int:
    serialized = json.dumps(body, ensure_ascii=False)
    # Fast deterministic ~3.6 chars/token BPE approximation for local preflight countTokens calls
    return max(1, (len(serialized) + 3) // 4)


class GatewayConfig:
    def __init__(
        self,
        tokspur_url: str,
        upstream_model: str = "tokspur",
        state_root: str | None = None,
        tokspur_bin: str | None = None,
        allow_non_loopback: bool = False,
    ) -> None:
        self.tokspur_url = tokspur_url.rstrip("/")
        self.upstream_model = upstream_model
        self.state_root = state_root
        self.tokspur_bin = tokspur_bin or self._discover_bin()
        self.allow_non_loopback = allow_non_loopback
        self.started_at = time.time()
        self.requests_served = 0
        self._key_lock = threading.Lock()
        self._cached_key: str | None = None
        self._cached_key_ts: float = 0.0

    @staticmethod
    def _discover_bin() -> str | None:
        for cand in (
            os.environ.get("TOKSPUR_BIN"),
            str(Path.home() / ".local" / "bin" / "tokspur"),
            shutil.which("tokspur"),
        ):
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                return cand
        return None

    def invalidate_cached_key(self) -> None:
        with self._key_lock:
            self._cached_key = None
            self._cached_key_ts = 0.0

    def resolve_upstream_key(self, client_key: str | None = None) -> str | None:
        env_key = os.environ.get("TOKSPUR_API_KEY", "").strip()
        if env_key:
            return env_key

        now = time.monotonic()
        with self._key_lock:
            if self._cached_key and (now - self._cached_key_ts) < 30.0:
                return self._cached_key

        resolved: str | None = None
        sr_base = Path(self.state_root) if self.state_root else (Path.home() / "Library/Application Support/tokspur/data")
        candidates: list[Path] = [sr_base / ".tokspur-qwen4-35b/state/api-key"]
        if sr_base.is_dir():
            for child in sorted(sr_base.glob(".tokspur*/state/api-key")):
                if child not in candidates:
                    candidates.append(child)
        candidates.extend([sr_base / ".tokspur/state/api-key", sr_base / "state/api-key"])
        for p in candidates:
            if p.is_file():
                try:
                    val = p.read_text(encoding="utf-8").strip()
                    if val:
                        resolved = val
                        break
                except OSError:
                    pass

        if not resolved and self.tokspur_bin:
            cmd = [self.tokspur_bin]
            if self.state_root:
                cmd.extend(["--state-root", self.state_root])
            cmd.append("key")
            env = dict(os.environ)
            env["TOKSPUR_AUTO_UPDATE"] = "0"
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, env=env, check=False)
                if res.returncode == 0 and res.stdout.strip():
                    first = res.stdout.strip().splitlines()[0].strip()
                    if first and " " not in first:
                        resolved = first
            except Exception:
                pass

        if resolved:
            with self._key_lock:
                self._cached_key = resolved
                self._cached_key_ts = time.monotonic()
            return resolved
        return client_key


def _model_descriptor(model_id: str) -> dict[str, Any]:
    clean = model_id.removeprefix("models/")
    return {
        "name": f"models/{clean}",
        "baseModelId": clean,
        "version": "1.4",
        "displayName": f"tokspur Local Metal ({clean})",
        "description": "Zero-egress Apple Silicon Metal inference via tokspur.",
        "inputTokenLimit": 131072,
        "outputTokenLimit": 16384,
        "supportedGenerationMethods": [
            "generateContent",
            "streamGenerateContent",
            "countTokens",
        ],
        "temperature": 0.0,
        "maxTemperature": 2.0,
    }


_KNOWN_MODEL_ACTIONS = {
    "generateContent",
    "streamGenerateContent",
    "countTokens",
    "embedContent",
    "batchEmbedContents",
}


def _parse_models_route(path: str, is_post: bool) -> tuple[str, str | None] | None:
    """Parse `/v1beta/models/{model}[:{action}]` (also `/v1/models/...` or `/models/...`)
    while preserving colons inside model tags such as `qwen4:35b`.
    """
    m = re.match(r"^(?:/v1(?:beta)?)?/models/(.+)$", path)
    if not m:
        return None
    tail = m.group(1)
    if "/" in tail:
        return None
    if ":" in tail:
        base, suffix = tail.rsplit(":", 1)
        if base and (is_post or suffix in _KNOWN_MODEL_ACTIONS):
            return (urllib.parse.unquote(base), suffix)
    if is_post:
        return None
    return (urllib.parse.unquote(tail), None)


def _read_http_body(headers: Any, rfile: Any, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    """Read an HTTP request body supporting both Content-Length and Transfer-Encoding: chunked."""
    te = str(headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = rfile.readline(65536)
            if not size_line:
                break
            size_token = size_line.split(b";", 1)[0].strip()
            if not size_token:
                continue
            chunk_len = int(size_token, 16)
            if chunk_len == 0:
                while True:
                    trailer = rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_len
            if total > max_bytes:
                raise ValueError(f"Chunked body exceeds {max_bytes} bytes limit")
            chunks.append(rfile.read(chunk_len))
            rfile.read(2)
        return b"".join(chunks)

    raw_len = headers.get("Content-Length")
    if raw_len is None or str(raw_len).strip() == "":
        return b""
    length = int(str(raw_len).strip())
    if length < 0:
        raise ValueError(f"Negative Content-Length: {length}")
    if length > max_bytes:
        raise ValueError(f"Content-Length {length} exceeds {max_bytes} bytes limit")
    return rfile.read(length) if length > 0 else b""


def _is_loopback_host(raw_host: str | None) -> bool:
    if not raw_host:
        return False
    h = raw_host.strip().lower()
    if not h:
        return False
    if h.startswith("["):
        end = h.find("]")
        if end == -1:
            return False
        rest = h[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
        bare = h[1:end]
    elif h.count(":") == 1:
        host_part, port_part = h.rsplit(":", 1)
        if not port_part.isdigit():
            return False
        bare = host_part
    else:
        bare = h
    return bare in ("127.0.0.1", "localhost", "::1")


class GeminiGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def cfg(self) -> GatewayConfig:
        return self.server.gateway_cfg  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[tokspur-gemini-gw] {self.address_string()} - {fmt % args}\n")

    def _reject_browser_origin(self) -> bool:
        if self.headers.get("Origin"):
            self._send_json(
                403,
                {
                    "error": {
                        "code": 403,
                        "message": "Requests with an Origin header are rejected by tokspur loopback security policy.",
                        "status": "PERMISSION_DENIED",
                    }
                },
            )
            return True
        if not self.cfg.allow_non_loopback and not _is_loopback_host(self.headers.get("Host")):
            self._send_json(
                403,
                {
                    "error": {
                        "code": 403,
                        "message": "Disallowed Host header (DNS-rebinding protection).",
                        "status": "PERMISSION_DENIED",
                    }
                },
            )
            return True
        return False

    def _extract_client_key(self, query: dict[str, list[str]]) -> str | None:
        hdr = self.headers.get("x-goog-api-key")
        if hdr:
            return hdr.strip()
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        if "key" in query and query["key"]:
            return query["key"][0].strip()
        return None

    def _send_json(self, status: int, payload: Any) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_gemini_error(self, status: int, message: str, gemini_status: str = "INTERNAL") -> None:
        self._send_json(
            status,
            {
                "error": {
                    "code": status,
                    "message": message,
                    "status": gemini_status,
                }
            },
        )

    def do_GET(self) -> None:
        if self._reject_browser_origin():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/healthz":
            upstream_ok = False
            try:
                key = self.cfg.resolve_upstream_key()
                hdrs = {"Accept": "application/json"}
                if key:
                    hdrs["Authorization"] = f"Bearer {key}"
                req = urllib.request.Request(f"{self.cfg.tokspur_url}/models", headers=hdrs, method="GET")
                with _LOOPBACK_OPENER.open(req, timeout=1.0) as resp:
                    upstream_ok = resp.status == 200
            except urllib.error.HTTPError as exc:
                upstream_ok = exc.code in (401, 403)
            except Exception:
                upstream_ok = False

            self._send_json(
                200,
                {
                    "status": "ok",
                    "version": GATEWAY_VERSION,
                    "upstream_url": self.cfg.tokspur_url,
                    "upstream_reachable": upstream_ok,
                    "uptime_seconds": round(time.time() - self.cfg.started_at, 1),
                    "requests_served": self.cfg.requests_served,
                },
            )
            return

        if path in ("/v1beta/models", "/v1/models", "/models"):
            catalog_ids = [
                "tokspur",
                "gemini-2.5-pro",
                "gemini-2.5-flash",
            ]
            self._send_json(200, {"models": [_model_descriptor(m) for m in catalog_ids]})
            return

        route = _parse_models_route(path, is_post=False)
        if route and route[1] is None:
            self._send_json(200, _model_descriptor(route[0]))
            return

        self._send_gemini_error(404, f"Unknown endpoint: {path}", "NOT_FOUND")

    def do_POST(self) -> None:
        if self._reject_browser_origin():
            return

        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        route = _parse_models_route(parsed.path, is_post=True)
        if not route or not route[1]:
            self._send_gemini_error(404, f"Unknown POST endpoint: {parsed.path}", "NOT_FOUND")
            return

        requested_model, action = route[0], route[1]

        try:
            raw_body = _read_http_body(self.headers, self.rfile)
            body = json.loads(raw_body.decode("utf-8", errors="replace")) if raw_body.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            is_too_large = "exceeds" in str(exc)
            self._send_gemini_error(
                413 if is_too_large else 400,
                f"Invalid JSON request body: {exc}",
                "RESOURCE_EXHAUSTED" if is_too_large else "INVALID_ARGUMENT",
            )
            return

        self.cfg.requests_served += 1

        if action == "countTokens":
            total = estimate_gemini_tokens(body)
            self._send_json(200, {"totalTokens": total})
            return

        client_key = self._extract_client_key(query)
        upstream_key = self.cfg.resolve_upstream_key(client_key)

        if action == "generateContent":
            self._handle_generate_content(body, requested_model, upstream_key)
            return

        if action == "streamGenerateContent":
            use_sse = query.get("alt", [""])[0].lower() == "sse"
            self._handle_stream_generate_content(body, requested_model, upstream_key, use_sse=use_sse)
            return

        self._send_gemini_error(404, f"Unsupported model action: {action}", "NOT_FOUND")

    def _upstream_headers(self, upstream_key: str | None) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if upstream_key:
            hdrs["Authorization"] = f"Bearer {upstream_key}"
        return hdrs

    def _handle_generate_content(
        self,
        body: dict[str, Any],
        requested_model: str,
        upstream_key: str | None,
    ) -> None:
        openai_payload = gemini_to_openai_request(
            body,
            target_model=self.cfg.upstream_model,
            stream=False,
        )
        req = urllib.request.Request(
            f"{self.cfg.tokspur_url}/chat/completions",
            data=json.dumps(openai_payload).encode("utf-8"),
            headers=self._upstream_headers(upstream_key),
            method="POST",
        )
        try:
            with _LOOPBACK_OPENER.open(req, timeout=300.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                self.cfg.invalidate_cached_key()
            err_text = exc.read().decode("utf-8", errors="replace")
            self._send_gemini_error(
                exc.code,
                f"tokspur upstream HTTP {exc.code}: {err_text[:600]}",
                "UNAUTHENTICATED" if exc.code == 401 else "FAILED_PRECONDITION",
            )
            return
        except urllib.error.URLError as exc:
            self._send_gemini_error(
                503,
                f"Cannot reach tokspur server at {self.cfg.tokspur_url} ({exc.reason}). Start `tokspur serve` first.",
                "UNAVAILABLE",
            )
            return

        gemini_resp = openai_to_gemini_response(resp_data, model_version=requested_model)
        self._send_json(200, gemini_resp)

    def _handle_stream_generate_content(
        self,
        body: dict[str, Any],
        requested_model: str,
        upstream_key: str | None,
        use_sse: bool,
    ) -> None:
        openai_payload = gemini_to_openai_request(
            body,
            target_model=self.cfg.upstream_model,
            stream=True,
        )
        req = urllib.request.Request(
            f"{self.cfg.tokspur_url}/chat/completions",
            data=json.dumps(openai_payload).encode("utf-8"),
            headers=self._upstream_headers(upstream_key),
            method="POST",
        )
        try:
            upstream = _LOOPBACK_OPENER.open(req, timeout=300.0)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                self.cfg.invalidate_cached_key()
            err_text = exc.read().decode("utf-8", errors="replace")
            self._send_gemini_error(
                exc.code,
                f"tokspur upstream HTTP {exc.code}: {err_text[:600]}",
                "UNAUTHENTICATED" if exc.code == 401 else "FAILED_PRECONDITION",
            )
            return
        except urllib.error.URLError as exc:
            self._send_gemini_error(
                503,
                f"Cannot reach tokspur server at {self.cfg.tokspur_url} ({exc.reason}). Start `tokspur serve` first.",
                "UNAVAILABLE",
            )
            return

        self.send_response(200)
        if use_sse:
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        else:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def write_chunk(raw_bytes: bytes) -> None:
            size_hex = f"{len(raw_bytes):X}\r\n".encode("ascii")
            self.wfile.write(size_hex + raw_bytes + b"\r\n")
            self.wfile.flush()

        first_array_item = True
        if not use_sse:
            write_chunk(b"[")

        def emit_event(event_obj: dict[str, Any]) -> None:
            nonlocal first_array_item
            serialized = json.dumps(event_obj, ensure_ascii=False).encode("utf-8")
            if use_sse:
                write_chunk(b"data: " + serialized + b"\r\n\r\n")
            else:
                prefix = b"\n" if first_array_item else b",\n"
                first_array_item = False
                write_chunk(prefix + serialized)

        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage_meta = {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0}
        emitted_any = False
        emitted_finish = False

        try:
            with upstream:
                content_type = upstream.headers.get("Content-Type", "")
                if "text/event-stream" not in content_type:
                    # Fallback if upstream returned a single JSON object instead of SSE
                    full_data = json.loads(upstream.read().decode("utf-8", errors="replace"))
                    emit_event(openai_to_gemini_response(full_data, model_version=requested_model))
                    emitted_any = True
                    emitted_finish = True
                else:
                    for raw_line in upstream:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if isinstance(chunk.get("usage"), dict):
                            u = chunk["usage"]
                            p_tok = int(u.get("prompt_tokens") or 0)
                            c_tok = int(u.get("completion_tokens") or 0)
                            usage_meta = {
                                "promptTokenCount": p_tok,
                                "candidatesTokenCount": c_tok,
                                "totalTokenCount": int(u.get("total_tokens") or (p_tok + c_tok)),
                            }

                        choices = chunk.get("choices", [])
                        if not choices:
                            continue
                        ch = choices[0]
                        delta = ch.get("delta", {}) if isinstance(ch.get("delta"), dict) else {}
                        if ch.get("finish_reason"):
                            finish_reason = str(ch["finish_reason"])

                        chunk_parts: list[dict[str, Any]] = []
                        if delta.get("reasoning_content"):
                            chunk_parts.append({"text": str(delta["reasoning_content"]), "thought": True})
                        if delta.get("content"):
                            chunk_parts.append({"text": str(delta["content"])})

                        for tc_delta in delta.get("tool_calls", []) if isinstance(delta.get("tool_calls"), list) else []:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = int(tc_delta.get("index") or 0)
                            slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc_delta.get("id"):
                                slot["id"] = str(tc_delta["id"])
                            fn_d = tc_delta.get("function", {})
                            if isinstance(fn_d, dict):
                                if fn_d.get("name"):
                                    slot["name"] += str(fn_d["name"])
                                if fn_d.get("arguments"):
                                    slot["arguments"] += str(fn_d["arguments"])

                        if chunk_parts:
                            emitted_any = True
                            ev: dict[str, Any] = {
                                "candidates": [
                                    {
                                        "content": {"role": "model", "parts": chunk_parts},
                                        "index": 0,
                                    }
                                ],
                                "modelVersion": requested_model,
                            }
                            if finish_reason and not tool_acc and isinstance(chunk.get("usage"), dict):
                                ev["candidates"][0]["finishReason"] = _map_finish_reason(finish_reason)
                                ev["usageMetadata"] = usage_meta
                                emitted_finish = True
                            emit_event(ev)

                    # Emit accumulated tool calls (or final usage/finish chunk if not already attached)
                    if tool_acc:
                        tc_parts = []
                        for idx in sorted(tool_acc):
                            slot = tool_acc[idx]
                            fc: dict[str, Any] = {
                                "name": slot["name"] or f"tool_{idx}",
                                "args": _parse_tool_args(slot["arguments"]),
                            }
                            if slot["id"]:
                                fc["id"] = slot["id"]
                            tc_parts.append({"functionCall": fc})
                        emitted_any = True
                        emitted_finish = True
                        emit_event(
                            {
                                "candidates": [
                                    {
                                        "content": {"role": "model", "parts": tc_parts},
                                        "finishReason": "STOP",
                                        "index": 0,
                                    }
                                ],
                                "usageMetadata": usage_meta,
                                "modelVersion": requested_model,
                            }
                        )
                    elif not emitted_finish:
                        emitted_finish = True
                        emit_event(
                            {
                                "candidates": [
                                    {
                                        "content": {"role": "model", "parts": [{"text": ""}]},
                                        "finishReason": _map_finish_reason(finish_reason),
                                        "index": 0,
                                    }
                                ],
                                "usageMetadata": usage_meta,
                                "modelVersion": requested_model,
                            }
                        )

            if not use_sse:
                write_chunk(b"\n]\n")
            # Terminate HTTP/1.1 chunked response
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_gateway_server(
    host: str = "127.0.0.1",
    port: int = 18082,
    tokspur_url: str = "http://127.0.0.1:18081/v1",
    upstream_model: str = "tokspur",
    state_root: str | None = None,
    allow_non_loopback: bool = False,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1") and not allow_non_loopback:
        raise ValueError(f"Refusing non-loopback bind host {host!r} without --allow-non-loopback")
    httpd = ThreadingHTTPServer((host, port), GeminiGatewayHandler)
    httpd.gateway_cfg = GatewayConfig(  # type: ignore[attr-defined]
        tokspur_url=tokspur_url,
        upstream_model=upstream_model,
        state_root=state_root,
        allow_non_loopback=allow_non_loopback,
    )
    return httpd


def main() -> int:
    parser = argparse.ArgumentParser(description="tokspur Gemini /v1beta Local Gateway")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18082, help="Loopback TCP port (default 18082)")
    parser.add_argument(
        "--tokspur-url",
        default="http://127.0.0.1:18081/v1",
        help="Upstream tokspur OpenAI-compatible base URL",
    )
    parser.add_argument("--model", default="tokspur", help="Upstream tokspur model ID (default tokspur)")
    parser.add_argument("--state-root", default=None, help="Optional tokspur state root override")
    parser.add_argument("--allow-non-loopback", action="store_true", help="Allow binding outside loopback")
    args = parser.parse_args()

    httpd = create_gateway_server(
        host=args.host,
        port=args.port,
        tokspur_url=args.tokspur_url,
        upstream_model=args.model,
        state_root=args.state_root,
        allow_non_loopback=args.allow_non_loopback,
    )
    actual_host, actual_port = httpd.server_address[:2]
    sys.stderr.write(
        f"[tokspur-gemini-gw] Listening on http://{actual_host}:{actual_port} -> {args.tokspur_url}\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

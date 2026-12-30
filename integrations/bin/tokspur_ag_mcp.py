#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local MCP server, interactive MCP panel and client bridge for tokspur.

Supports Google Antigravity, Anthropic Claude (Claude Desktop & Claude Code),
OpenAI ChatGPT (Apps SDK / Developer Mode Connectors via Streamable HTTP), and
OpenAI Codex.

Zero external Python dependencies (pure Python 3.10+ standard library).
Transports:
  - `stdio` (default): Zero-egress local IPC for Antigravity, Claude Desktop,
    Claude Code, and OpenAI Codex.
  - `streamable-http` (`127.0.0.1:18083/mcp`): MCP 2025-03-26 Streamable HTTP
    endpoint for ChatGPT Connectors with mandatory `0600` Bearer authentication,
    DNS-rebinding `Host`/`Origin` allowlists, and default-ON `--cloud-redaction`
    so raw confidential agreement text stays on Apple Silicon Metal.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

APP_URI = "ui://tokspur/app.html"
STATUS_URI = "tokspur://status"
SERVER_VERSION = "1.2.0"

# Bypass any ambient HTTP_PROXY/ALL_PROXY for strict 127.0.0.1 loopback calls.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Cross-host UI metadata recognized simultaneously by:
#  - Standard MCP Apps (SEP-1865): Claude Desktop, Claude.ai, Antigravity, ChatGPT
#  - OpenAI Apps SDK compatibility: `openai/outputTemplate` + invocation labels
#  - Google Antigravity extensions: `aux_pane` and `global` entrypoints
PANE_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "openai/outputTemplate": APP_URI,
    "openai/toolInvocation/invoking": "Opening tokspur...",
    "openai/toolInvocation/invoked": "tokspur ready",
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "tokspur", "hideFloatingComposer": True},
            {"type": "global", "title": "tokspur"},
        ]
    },
}
UI_RESOURCE_META: dict[str, Any] = {
    "ui": {
        "prefersBorder": False,
        "permissions": {"clipboardWrite": True},
    },
    "com.google.antigravity/ui": {"appOrigin": "agy-mcp-app"},
}
APP_ONLY_META: dict[str, Any] = {"ui": {"visibility": ["app"]}}


_HOST_HARDWARE_CACHE: dict[str, Any] | None = None


def _detect_host_hardware() -> dict[str, Any]:
    """Detect the actual host Mac's Apple Silicon chip, GPU core count, and unified memory."""
    global _HOST_HARDWARE_CACHE
    if _HOST_HARDWARE_CACHE is not None:
        return dict(_HOST_HARDWARE_CACHE)

    info: dict[str, Any] = {}
    if sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu", "hw.model"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines()] if res.returncode == 0 else []
            if len(lines) >= 1 and lines[0]:
                info["chip"] = lines[0]
            if len(lines) >= 2 and lines[1].isdigit():
                info["unified_memory_gib"] = int(round(int(lines[1]) / (1024 ** 3)))
            if len(lines) >= 3 and lines[2].isdigit():
                info["cpu_cores"] = int(lines[2])
            if len(lines) >= 4 and lines[3]:
                info["machine_model"] = lines[3]
        except Exception:
            pass

        try:
            io_res = subprocess.run(
                ["/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if io_res.returncode == 0 and io_res.stdout:
                m_gpu = re.search(r'"gpu-core-count"\s*=\s*(\d+)', io_res.stdout)
                if m_gpu:
                    info["gpu_cores"] = int(m_gpu.group(1))
                if not info.get("chip"):
                    m_model = re.search(r'"model"\s*=\s*"([^"]+)"', io_res.stdout)
                    if m_model and m_model.group(1).strip():
                        info["chip"] = m_model.group(1).strip()
        except Exception:
            pass

    _HOST_HARDWARE_CACHE = info
    return dict(info)


def _tail_file(path: Path, max_lines: int = 40, max_bytes: int = 16384) -> str:
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def _pid_alive(pid: Any, expect_substr: str | tuple[str, ...] | None = None) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    if expect_substr:
        try:
            res = subprocess.run(
                ["/bin/ps", "-p", str(pid), "-o", "command="],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode != 0:
                return False
            cmd_line = res.stdout.strip().lower()
            if not cmd_line:
                return False
            needles = (expect_substr,) if isinstance(expect_substr, str) else expect_substr
            if not any(n.lower() in cmd_line for n in needles):
                return False
        except Exception:
            return False
    return True


def _read_http_request_body(headers: Any, rfile: Any, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    te = str(headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = rfile.readline(65536)
            if not size_line:
                break
            size_hex = size_line.split(b";", 1)[0].strip()
            if not size_hex:
                continue
            chunk_len = int(size_hex, 16)
            if chunk_len < 0:
                raise ValueError("Negative chunk size")
            if chunk_len == 0:
                # Consume trailing CRLF / trailer headers
                while True:
                    trailer = rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_len
            if total > max_bytes:
                raise ValueError(f"Chunked body exceeds {max_bytes} bytes limit")
            chunks.append(rfile.read(chunk_len))
            rfile.readline(64)
        return b"".join(chunks)
    raw_len = headers.get("Content-Length")
    if raw_len is None or str(raw_len).strip() == "":
        return b""
    length = int(str(raw_len).strip())
    if length < 0 or length > max_bytes:
        raise ValueError(f"Invalid Content-Length: {length}")
    return rfile.read(length) if length > 0 else b""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_text_0600_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    tmp.replace(path)


def _write_json_atomic(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    tmp.replace(path)


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


_NATIVE_PATH_KEYS = {
    "path",
    "corpus_path",
    "session_dir",
    "source_docx",
    "output_docx",
    "document_path",
    "rubric_path",
    "export_docx_path",
}


def _normalize_macos_path(raw: str) -> str:
    """Expand `file://` URIs, `~`/relative paths, and macOS `/tmp` & `/var` aliases without dereferencing user symlinks."""
    if not raw:
        return raw
    cleaned = raw.strip()
    if cleaned.startswith("file://"):
        parsed_uri = urllib.parse.urlsplit(cleaned)
        cleaned = urllib.request.url2pathname(parsed_uri.path)
    expanded = os.path.abspath(os.path.expanduser(cleaned))
    for prefix in ("/tmp/", "/var/", "/etc/"):
        if expanded.startswith(prefix):
            return "/private" + expanded
    if expanded in ("/tmp", "/var", "/etc"):
        return "/private" + expanded
    return expanded


_PROSE_FIELD_KEYS = {
    "text",
    "full_text",
    "raw_text",
    "body",
    "quote",
    "snippet",
    "excerpt",
    "content",
    "preview",
    "proposed_text",
    "proposed_replacement",
    "original_text",
    "replacement",
    "rewrite",
    "redline",
    "rationale",
    "explanation",
    "finding",
    "recommendation",
    "comment",
    "note",
    "summary",
    "heading",
    "title",
}


def _scrub_prose_fields(node: Any) -> Any:
    if isinstance(node, list):
        return [_scrub_prose_fields(item) for item in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _PROSE_FIELD_KEYS and isinstance(v, str):
                out[k] = f"[REDACTED_IN_CLOUD_MODE len={len(v)} sha256={_sha12(v)}]"
            else:
                out[k] = _scrub_prose_fields(v)
        return out
    return node


def _redact_contract_result(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Redact raw clause/corpus/review prose when running over cloud-routed HTTP MCP (`--cloud-redaction`)."""
    if result.get("isError"):
        return result

    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        redacted_sc = _scrub_prose_fields(sc)
        redacted_sc["cloud_redacted"] = True
        return {
            "content": [{"type": "text", "text": json.dumps(redacted_sc, indent=2)}],
            "structuredContent": redacted_sc,
        }

    # Fallback if native tool returned non-JSON prose
    raw_texts = [
        c.get("text", "")
        for c in result.get("content", [])
        if isinstance(c, dict) and isinstance(c.get("text"), str)
    ]
    joined = "\n".join(raw_texts)
    summary = (
        f"[Zero-Egress Cloud Redaction Active] `{tool_name}` completed locally "
        f"(len={len(joined)} chars, sha256={_sha12(joined)}). "
        "Use local `stdio` MCP (Claude Desktop, Claude Code, Codex, or Antigravity) or `--allow-cloud-egress` "
        "to view verbatim clause text."
    )
    return {
        "content": [{"type": "text", "text": summary}],
        "structuredContent": {
            "cloud_redacted": True,
            "tool": tool_name,
            "char_length": len(joined),
            "sha256_prefix": _sha12(joined),
        },
    }


class NativeTokspurMcpBridge:
    """Thread-safe JSON-RPC stdio client bridging to `tokspur mcp`."""

    def __init__(self, tokspur_bin: str | None, base_env: dict[str, str]) -> None:
        self._tokspur_bin = tokspur_bin
        self._base_env = dict(base_env)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active_config: tuple[int | None, str | None] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=60)
        self._next_id = 100
        self._cached_tools: list[dict[str, Any]] | None = None
        self._cached_tools_sr: str | None = None

    def update_binary(self, tokspur_bin: str | None) -> None:
        with self._lock:
            if tokspur_bin != self._tokspur_bin:
                self._close_locked()
                self._tokspur_bin = tokspur_bin
                self._cached_tools = None
                self._cached_tools_sr = None

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._active_config = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _ensure_started_locked(self, port: int | None = None, state_root: str | None = None) -> subprocess.Popen[str]:
        if not self._tokspur_bin:
            raise RuntimeError("tokspur binary not found in ~/.local/bin/tokspur or PATH")
        eff_port = int(port) if port else 18081
        desired_cfg = (eff_port, state_root or None)
        if self._proc is not None and self._proc.poll() is None:
            if self._active_config == desired_cfg:
                return self._proc
            self._close_locked()

        cmd = [self._tokspur_bin]
        if state_root:
            cmd.extend(["--state-root", state_root])
        cmd.append("mcp")
        cmd.extend(["--port", str(eff_port)])

        env = dict(self._base_env)
        env["TOKSPUR_AUTO_UPDATE"] = "0"
        self._stderr_lines.clear()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._proc = proc
        self._active_config = desired_cfg

        # Continuously drain stderr so long `run_review` sessions can never fill OS pipe buffers
        stderr_pipe = proc.stderr
        stderr_buf = self._stderr_lines

        def _drain_stderr() -> None:
            if stderr_pipe is None:
                return
            try:
                for err_line in stderr_pipe:
                    stripped = err_line.rstrip()
                    if stripped:
                        stderr_buf.append(stripped)
            except Exception:
                pass

        threading.Thread(target=_drain_stderr, name="tokspur-mcp-stderr", daemon=True).start()

        init_id = self._next_id
        self._next_id += 1
        init_req = {
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "tokspur-mcp-bridge", "version": SERVER_VERSION},
            },
        }
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        line = proc.stdout.readline()
        if not line:
            time.sleep(0.05)
            err = "\n".join(self._stderr_lines)
            self._close_locked()
            raise RuntimeError(f"tokspur mcp exited during initialize: {err.strip()}")
        resp = json.loads(line)
        if "error" in resp:
            self._close_locked()
            raise RuntimeError(f"tokspur mcp initialize error: {resp['error']}")
        return proc

    def _rpc_locked(
        self,
        method: str,
        params: dict[str, Any],
        port: int | None = None,
        state_root: str | None = None,
    ) -> dict[str, Any]:
        for attempt in range(2):
            proc = self._ensure_started_locked(port=port, state_root=state_root)
            req_id = self._next_id
            self._next_id += 1
            req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise EOFError("EOF from tokspur mcp")
                    msg = json.loads(line)
                    if msg.get("id") == req_id:
                        return msg
            except (OSError, EOFError, json.JSONDecodeError):
                self._close_locked()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def list_tools(self, state_root: str | None = None) -> list[dict[str, Any]]:
        norm_sr = state_root or None
        with self._lock:
            if self._cached_tools is not None and self._cached_tools_sr == norm_sr:
                return list(self._cached_tools)
            if not self._tokspur_bin:
                return []
            try:
                cur_port = self._active_config[0] if self._active_config else None
                resp = self._rpc_locked("tools/list", {}, port=cur_port, state_root=norm_sr)
                tools = resp.get("result", {}).get("tools", [])
                if isinstance(tools, list):
                    self._cached_tools = tools
                    self._cached_tools_sr = norm_sr
                    return list(tools)
            except Exception as exc:
                sys.stderr.write(f"[tokspur-mcp] native tools/list warning: {exc}\n")
            return []

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        port: int | None = None,
        state_root: str | None = None,
    ) -> dict[str, Any]:
        norm_args = dict(arguments)
        for key in _NATIVE_PATH_KEYS:
            val = norm_args.get(key)
            if isinstance(val, str) and val.strip():
                norm_args[key] = _normalize_macos_path(val.strip())

        with self._lock:
            resp = self._rpc_locked(
                "tools/call",
                {"name": name, "arguments": norm_args},
                port=port,
                state_root=state_root,
            )
            if "error" in resp:
                err = resp["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": f"tokspur mcp error calling {name}: {msg}"}],
                }
            result = resp.get("result", {})
            if isinstance(result, dict) and "structuredContent" not in result:
                content = result.get("content", [])
                if isinstance(content, list) and content:
                    first_text = content[0].get("text") if isinstance(content[0], dict) else None
                    if isinstance(first_text, str):
                        stripped = first_text.strip()
                        if stripped.startswith("{") or stripped.startswith("["):
                            try:
                                parsed = json.loads(stripped)
                                result["structuredContent"] = (
                                    parsed if isinstance(parsed, dict) else {"items": parsed}
                                )
                            except json.JSONDecodeError:
                                pass
            return result if isinstance(result, dict) else {"content": [{"type": "text", "text": str(result)}]}


class TokspurRuntime:
    """Manages tokspur CLI inspection, background serve/pull jobs, local chat, Gemini gateway, and ChatGPT connector."""

    def __init__(
        self,
        plugin_root: Path,
        data_dir: Path,
        transport_mode: str = "stdio",
        cloud_redaction: bool = False,
    ) -> None:
        self.plugin_root = plugin_root
        self.data_dir = data_dir
        self.transport_mode = transport_mode
        self.cloud_redaction = cloud_redaction
        self.logs_dir = data_dir / "logs"
        self.redacted_dir = data_dir / "redacted-outputs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.redacted_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.data_dir, 0o700)
            os.chmod(self.logs_dir, 0o700)
            os.chmod(self.redacted_dir, 0o700)
        except OSError:
            pass

        self.settings_file = data_dir / "settings.json"
        self.serve_receipt = data_dir / "serve-daemon.json"
        self.pull_receipt = data_dir / "pull-job.json"
        self.gateway_receipt = data_dir / "gateway-daemon.json"
        self.connector_receipt = data_dir / "chatgpt-connector.json"
        self.connector_token_file = data_dir / "chatgpt-connector-token"

        self._base_env = dict(os.environ)
        self._base_env["TOKSPUR_AUTO_UPDATE"] = "0"
        self.bridge = NativeTokspurMcpBridge(self.find_tokspur_bin(), self._base_env)

    def find_tokspur_bin(self) -> str | None:
        candidates = [
            os.environ.get("TOKSPUR_BIN"),
            str(Path.home() / ".local" / "bin" / "tokspur"),
            shutil.which("tokspur"),
        ]
        for cand in candidates:
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                return cand
        return None

    def ensure_connector_token(self, rotate: bool = False) -> str:
        if not rotate and self.connector_token_file.is_file():
            existing = self.connector_token_file.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        token = "ts_mcp_" + secrets.token_urlsafe(32)
        _write_text_0600_atomic(self.connector_token_file, token + "\n")
        return token

    def load_settings(self) -> dict[str, Any]:
        raw_env_sr = (os.environ.get("TOKSPUR_STATE_ROOT") or "").strip()
        if raw_env_sr.startswith("${"):
            raw_env_sr = ""
        defaults: dict[str, Any] = {
            "model": None,
            "state_root": raw_env_sr or None,
            "port": 18081,
            "gateway_port": 18082,
            "connector_port": 18083,
            "drafter": "dflash2",
            "speed_preset": True,
            "context_length": 65536,
        }
        saved = _read_json(self.settings_file)
        defaults.update({k: v for k, v in saved.items() if v is not None})
        if raw_env_sr:
            defaults["state_root"] = raw_env_sr
        return defaults

    def save_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        current = _read_json(self.settings_file)
        for key, val in updates.items():
            if val == "":
                current.pop(key, None)
            elif val is not None:
                current[key] = val
        _write_json_atomic(self.settings_file, current)
        return self.load_settings()

    def run_cli(
        self,
        args: list[str],
        model: str | None = None,
        state_root: str | None = None,
        timeout: float = 20.0,
    ) -> tuple[int, str, str]:
        tokspur_bin = self.find_tokspur_bin()
        self.bridge.update_binary(tokspur_bin)
        if not tokspur_bin:
            return (127, "", "tokspur executable not found at ~/.local/bin/tokspur or PATH")

        cmd = [tokspur_bin]
        if model:
            cmd.extend(["--model", model])
        if state_root:
            cmd.extend(["--state-root", state_root])
        cmd.extend(args)

        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._base_env,
                check=False,
            )
            return (completed.returncode, completed.stdout.strip(), completed.stderr.strip())
        except subprocess.TimeoutExpired:
            return (124, "", f"tokspur {' '.join(args)} timed out after {timeout}s")
        except OSError as exc:
            return (1, "", str(exc))

    def get_api_key(self, model: str | None = None, state_root: str | None = None) -> str | None:
        env_key = os.environ.get("TOKSPUR_API_KEY", "").strip()
        if env_key:
            return env_key

        settings = self.load_settings()
        eff_model = model or settings.get("model")
        eff_sr = state_root or settings.get("state_root")

        code, out, _ = self.run_cli(["key"], model=eff_model, state_root=eff_sr, timeout=5.0)
        if code == 0 and out:
            first_line = out.splitlines()[0].strip()
            if first_line and " " not in first_line:
                return first_line

        sr_base = Path(eff_sr) if eff_sr else (Path.home() / "Library/Application Support/tokspur/data")
        rel_candidates: list[Path] = []
        if eff_model == "flash-next":
            rel_candidates.append(sr_base / ".tokspur-flash-next/state/api-key")
        elif eff_model == "qwen4":
            rel_candidates.append(sr_base / ".tokspur-qwen4-35b/state/api-key")
        if sr_base.is_dir():
            for child in sorted(sr_base.glob(".tokspur*/state/api-key")):
                if child not in rel_candidates:
                    rel_candidates.append(child)
        rel_candidates.extend([sr_base / ".tokspur/state/api-key", sr_base / "state/api-key"])
        for candidate in rel_candidates:
            if candidate.is_file():
                try:
                    val = candidate.read_text(encoding="utf-8").strip()
                    if val:
                        return val
                except OSError:
                    pass
        return None

    def probe_server_http(
        self,
        port: int = 18081,
        model: str | None = None,
        state_root: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        url = f"http://127.0.0.1:{port}/v1/models"
        headers: dict[str, str] = {"Accept": "application/json"}
        key = api_key if api_key is not None else self.get_api_key(model=model, state_root=state_root)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with _LOOPBACK_OPENER.open(req, timeout=1.5) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(body) if body else {}
                models = [
                    m.get("id")
                    for m in parsed.get("data", [])
                    if isinstance(m, dict) and m.get("id")
                ]
                return {
                    "listening": True,
                    "authenticated": True,
                    "http_status": resp.status,
                    "models": models or ["tokspur"],
                    "base_url": f"http://127.0.0.1:{port}/v1",
                }
        except urllib.error.HTTPError as exc:
            return {
                "listening": True,
                "authenticated": exc.code not in (401, 403),
                "http_status": exc.code,
                "models": ["tokspur"],
                "base_url": f"http://127.0.0.1:{port}/v1",
            }
        except Exception:
            return {
                "listening": False,
                "authenticated": False,
                "http_status": None,
                "models": [],
                "base_url": f"http://127.0.0.1:{port}/v1",
            }

    def probe_gateway_http(self, gateway_port: int = 18082) -> dict[str, Any]:
        url = f"http://127.0.0.1:{gateway_port}/healthz"
        req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with _LOOPBACK_OPENER.open(req, timeout=1.2) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return {
                    "running": True,
                    "port": gateway_port,
                    "base_url": f"http://127.0.0.1:{gateway_port}",
                    "details": data,
                }
        except Exception:
            return {
                "running": False,
                "port": gateway_port,
                "base_url": f"http://127.0.0.1:{gateway_port}",
                "details": {},
            }

    def probe_connector_http(self, connector_port: int = 18083) -> dict[str, Any]:
        url = f"http://127.0.0.1:{connector_port}/healthz"
        req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        token = self.ensure_connector_token(rotate=False)
        masked = f"{token[:10]}...{token[-4:]}" if len(token) > 14 else "configured"
        try:
            with _LOOPBACK_OPENER.open(req, timeout=1.2) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return {
                    "running": True,
                    "port": connector_port,
                    "mcp_url": f"http://127.0.0.1:{connector_port}/mcp",
                    "cloud_redaction": bool(data.get("cloud_redaction", True)),
                    "token_masked": masked,
                    "token_file": str(self.connector_token_file),
                }
        except Exception:
            return {
                "running": False,
                "port": connector_port,
                "mcp_url": f"http://127.0.0.1:{connector_port}/mcp",
                "cloud_redaction": True,
                "token_masked": masked,
                "token_file": str(self.connector_token_file),
            }

    def inspect_agy_cli_config(self, gateway_port: int = 18082) -> dict[str, Any]:
        cli_settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
        cfg = _read_json(cli_settings_path)
        provider = cfg.get("modelProvider")
        custom_models = (
            cfg.get("customModelsConfig", {}).get("customModels", {})
            if isinstance(cfg.get("customModelsConfig"), dict)
            else {}
        )
        return {
            "settings_path": str(cli_settings_path),
            "exists": cli_settings_path.is_file(),
            "model_provider": provider,
            "has_tokspur_custom_model": "tokspur" in custom_models if isinstance(custom_models, dict) else False,
            "recommended_env": (
                f'export GEMINI_API_KEY="$(tokspur key 2>/dev/null || echo tokspur-local)"\n'
                f'export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:{gateway_port}"'
            ),
        }

    def inspect_host_registrations(self) -> dict[str, Any]:
        claude_desktop_cfg = Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
        cd_json = _read_json(claude_desktop_cfg)
        cd_registered = "tokspur" in (cd_json.get("mcpServers") or {}) if isinstance(cd_json.get("mcpServers"), dict) else False

        codex_cfg_path = Path.home() / ".codex" / "config.toml"
        codex_mcp = False
        codex_profile = False
        if codex_cfg_path.is_file():
            codex_text = codex_cfg_path.read_text(encoding="utf-8", errors="replace")
            try:
                import tomllib

                parsed_toml = tomllib.loads(codex_text)
                codex_mcp = "tokspur" in (parsed_toml.get("mcp_servers") or {})
                codex_profile = "tokspur" in (parsed_toml.get("profiles") or {})
            except Exception:
                codex_mcp = "[mcp_servers.tokspur]" in codex_text
                codex_profile = "[profiles.tokspur]" in codex_text

        mcpb_path = self.plugin_root / "dist" / "tokspur.mcpb"
        vsix_path = self.plugin_root / "dist" / "tokspur-vscode.vsix"

        cursor_cfg = Path.home() / ".cursor" / "mcp.json"
        cur_json = _read_json(cursor_cfg)
        cursor_mcp = "tokspur" in (cur_json.get("mcpServers") or {}) if isinstance(cur_json.get("mcpServers"), dict) else False

        vscode_cfg = Path.home() / "Library/Application Support/Code/User/mcp.json"
        vs_json = _read_json(vscode_cfg)
        vscode_mcp = "tokspur" in (vs_json.get("servers") or {}) if isinstance(vs_json.get("servers"), dict) else False

        windsurf_cfg = Path.home() / ".codeium/windsurf/mcp_config.json"
        ws_json = _read_json(windsurf_cfg)
        windsurf_mcp = "tokspur" in (ws_json.get("mcpServers") or {}) if isinstance(ws_json.get("mcpServers"), dict) else False

        zed_cfg = Path.home() / ".config/zed/settings.json"
        zed_json = _read_json(zed_cfg)
        zed_mcp = "tokspur" in (zed_json.get("context_servers") or {}) if isinstance(zed_json.get("context_servers"), dict) else False

        return {
            "claude_desktop_registered": cd_registered,
            "claude_desktop_config": str(claude_desktop_cfg),
            "claude_mcpb_built": mcpb_path.is_file(),
            "claude_code_cli_installed": shutil.which("claude") is not None or (Path.home() / ".local/bin/claude").is_file(),
            "codex_mcp_registered": codex_mcp,
            "codex_profile_registered": codex_profile,
            "codex_config": str(codex_cfg_path),
            "cursor_mcp_registered": cursor_mcp,
            "vscode_mcp_registered": vscode_mcp,
            "vscode_vsix_built": vsix_path.is_file(),
            "windsurf_mcp_registered": windsurf_mcp,
            "zed_mcp_registered": zed_mcp,
            "aider_cli_installed": shutil.which("aider") is not None or (Path.home() / ".local/bin/aider").is_file(),
            "gemini_cli_installed": shutil.which("gemini") is not None,
            "opencode_cli_installed": shutil.which("opencode") is not None,
        }

    def collect_state(self, model: str | None = None, state_root: str | None = None) -> dict[str, Any]:
        settings = self.load_settings()
        eff_model = model or settings.get("model")
        eff_sr = state_root or settings.get("state_root")
        port = int(settings.get("port") or 18081)
        gateway_port = int(settings.get("gateway_port") or 18082)
        connector_port = int(settings.get("connector_port") or 18083)

        host_hw = _detect_host_hardware()
        tokspur_bin = self.find_tokspur_bin()
        if not tokspur_bin:
            return {
                "installed": False,
                "tokspur_bin": None,
                "transport": self.transport_mode,
                "cloud_redaction": self.cloud_redaction,
                "host_hardware": host_hw,
                "error": "tokspur is not installed at ~/.local/bin/tokspur or on PATH.",
                "install_hint": "curl -fsSL https://tokspur.com/install.sh | sh",
                "settings": settings,
            }

        _, status_out, _ = self.run_cli(["status"], state_root=eff_sr, timeout=5.0)
        doc_code, doc_out, doc_err = self.run_cli(["doctor"], model=eff_model, state_root=eff_sr, timeout=10.0)
        doctor: dict[str, Any] = {}
        if doc_code == 0 and doc_out:
            try:
                doctor = json.loads(doc_out)
            except json.JSONDecodeError:
                doctor = {"raw": doc_out}
        elif doc_err:
            doctor = {"error": doc_err}

        ver_out = doctor.get("version")
        if not ver_out:
            _, ver_out, _ = self.run_cli(["--version"], timeout=5.0)

        resolved_model = eff_model or doctor.get("selected_model") or "qwen4"
        plan_code, plan_out, _ = self.run_cli(["plan"], model=resolved_model, state_root=eff_sr, timeout=8.0)
        plan: dict[str, Any] = {}
        if plan_code == 0 and plan_out:
            try:
                plan = json.loads(plan_out)
            except json.JSONDecodeError:
                plan = {"raw": plan_out}

        # `tokspur plan` embeds the reference machine of the selected memory-tier profile
        # (e.g. `m5-max-64.json` -> "Apple M5 Max", 40 GPU cores). Preserve that under
        # `policy_reference_hardware` and expose the actual detected Mac SoC & GPU cores.
        if isinstance(plan.get("hardware"), dict) and host_hw.get("chip"):
            ref_hw = dict(plan["hardware"])
            plan["policy_reference_hardware"] = ref_hw
            actual_hw = dict(ref_hw)
            actual_hw["chip"] = host_hw["chip"]
            if host_hw.get("unified_memory_gib"):
                actual_hw["unified_memory_gib"] = host_hw["unified_memory_gib"]
            if host_hw.get("gpu_cores"):
                actual_hw["gpu_cores"] = host_hw["gpu_cores"]
            else:
                actual_hw.pop("gpu_cores", None)
            plan["hardware"] = actual_hw

        resolved_key = self.get_api_key(model=resolved_model, state_root=eff_sr)
        server_probe = self.probe_server_http(
            port=port,
            model=resolved_model,
            state_root=eff_sr,
            api_key=resolved_key or "",
        )
        serve_meta = _read_json(self.serve_receipt)
        serve_pid = serve_meta.get("pid")
        serve_pid_alive = _pid_alive(serve_pid, expect_substr="tokspur")

        gateway_probe = self.probe_gateway_http(gateway_port=gateway_port)
        gw_meta = _read_json(self.gateway_receipt)
        gw_pid = gw_meta.get("pid")
        gw_pid_alive = _pid_alive(gw_pid, expect_substr="tokspur_gemini_gateway")

        connector_probe = self.probe_connector_http(connector_port=connector_port)
        conn_meta = _read_json(self.connector_receipt)
        conn_pid = conn_meta.get("pid")
        conn_pid_alive = _pid_alive(conn_pid, expect_substr="tokspur_ag_mcp")
        tunnel_pid_alive = _pid_alive(conn_meta.get("tunnel_pid"), expect_substr=("cloudflared", "tailscale"))

        pull_meta = _read_json(self.pull_receipt)
        pull_pid = pull_meta.get("pid")
        pull_alive = _pid_alive(pull_pid, expect_substr="tokspur")

        mem_gib = doctor.get("host_memory_gib") or plan.get("hardware", {}).get("unified_memory_gib") or 0
        if mem_gib and mem_gib < 128:
            rec_pull = "tokspur --model qwen4 pull --dflash2"
            rec_serve = "tokspur --model qwen4 serve --speed-preset --drafter dflash2"
        else:
            rec_pull = "tokspur pull --dflash2"
            rec_serve = "tokspur serve --speed-preset --drafter dflash2"

        has_api_key = resolved_key is not None
        native_tools = [t.get("name") for t in self.bridge.list_tools(state_root=eff_sr) if isinstance(t, dict)]

        def _safe_tail(log_file: Path, max_lines: int) -> str:
            if self.cloud_redaction:
                return "[REDACTED_IN_CLOUD_MODE]" if log_file.is_file() else ""
            return _tail_file(log_file, max_lines=max_lines)

        return {
            "installed": True,
            "tokspur_bin": tokspur_bin,
            "version": ver_out or "unknown",
            "transport": self.transport_mode,
            "cloud_redaction": self.cloud_redaction,
            "host_hardware": host_hw,
            "selected_model": resolved_model,
            "cli_status": status_out.splitlines() if status_out else [],
            "doctor": doctor,
            "plan": plan,
            "has_api_key": has_api_key,
            "server": {
                **server_probe,
                "port": port,
                "managed_pid": serve_pid if serve_pid_alive else None,
                "starting": bool(serve_pid_alive and not server_probe["listening"]),
                "log_tail": _safe_tail(self.logs_dir / "tokspur-serve.log", max_lines=25),
            },
            "gateway": {
                **gateway_probe,
                "managed_pid": gw_pid if gw_pid_alive else None,
                "cli": self.inspect_agy_cli_config(gateway_port=gateway_port),
                "log_tail": _safe_tail(self.logs_dir / "gemini-gateway.log", max_lines=20),
            },
            "connector": {
                **connector_probe,
                "managed_pid": conn_pid if conn_pid_alive else None,
                "tunnel_url": conn_meta.get("tunnel_url") if tunnel_pid_alive else None,
                "log_tail": _safe_tail(self.logs_dir / "chatgpt-connector.log", max_lines=20),
            },
            "hosts": self.inspect_host_registrations(),
            "pull_job": {
                "running": pull_alive,
                "pid": pull_pid if pull_alive else None,
                "model": pull_meta.get("model"),
                "drafter": pull_meta.get("drafter"),
                "started_at": pull_meta.get("started_at"),
                "log_tail": _safe_tail(self.logs_dir / "tokspur-pull.log", max_lines=25),
            },
            "native_mcp_tools": native_tools,
            "recommendations": {
                "pull_command": rec_pull,
                "serve_command": rec_serve,
            },
            "settings": settings,
        }

    def start_serve(
        self,
        model: str | None = None,
        port: int | None = None,
        drafter: str | None = None,
        speed_preset: bool | None = None,
        context_length: int | None = None,
        streamed_tool_arrivals: bool = False,
        agents: int | None = None,
        model_dir: str | None = None,
        derived_pack: str | None = None,
        extra_args: list[str] | None = None,
        state_root: str | None = None,
        wait_seconds: float = 10.0,
    ) -> dict[str, Any]:
        tokspur_bin = self.find_tokspur_bin()
        if not tokspur_bin:
            return {"ok": False, "error": "tokspur executable not found at ~/.local/bin/tokspur"}

        settings = self.load_settings()
        eff_sr = state_root or settings.get("state_root")
        eff_port = int(port or settings.get("port") or 18081)

        existing = self.probe_server_http(port=eff_port, model=model, state_root=eff_sr)
        if existing["listening"]:
            return {
                "ok": True,
                "already_running": True,
                "message": f"tokspur server is already running at {existing['base_url']}.",
                "state": self.collect_state(model=model, state_root=eff_sr),
            }

        prev_serve = _read_json(self.serve_receipt)
        if _pid_alive(prev_serve.get("pid"), expect_substr="tokspur") and int(prev_serve.get("port") or eff_port) == eff_port:
            return {
                "ok": True,
                "already_running": True,
                "starting": True,
                "pid": prev_serve.get("pid"),
                "message": f"tokspur server (pid {prev_serve.get('pid')}) is already loading Metal weights on port {eff_port}.",
                "state": self.collect_state(model=model, state_root=eff_sr),
            }

        doc_code, doc_out, _ = self.run_cli(["doctor"], model=model, state_root=eff_sr, timeout=10.0)
        doctor: dict[str, Any] = {}
        if doc_code == 0 and doc_out:
            try:
                doctor = json.loads(doc_out)
            except json.JSONDecodeError:
                pass

        eff_model = model or settings.get("model") or doctor.get("selected_model") or "qwen4"
        if not model_dir and not derived_pack:
            if doctor and not doctor.get("weights_adopted") and not doctor.get("configured"):
                mem_gib = doctor.get("host_memory_gib") or 64
                pull_cmd = (
                    f"tokspur --model {eff_model} pull --dflash2"
                    if eff_model == "qwen4" or mem_gib < 128
                    else "tokspur pull --dflash2"
                )
                return {
                    "ok": False,
                    "reason": "weights_not_configured",
                    "error": (
                        f"Model weights for '{eff_model}' are not adopted or configured yet in "
                        f"{eff_sr or '~/Library/Application Support/tokspur/data'}."
                    ),
                    "next_steps": [
                        f"Pull pinned weights: `{pull_cmd}` (or run the `tokspur_pull` tool)",
                        "Or adopt existing local weights: `tokspur adopt --target /abs/path/to/target --draft /abs/path/to/draft && tokspur configure`",
                    ],
                    "state": self.collect_state(model=eff_model, state_root=eff_sr),
                }

        eff_drafter = drafter if drafter is not None else settings.get("drafter", "dflash2")
        eff_speed = speed_preset if speed_preset is not None else bool(settings.get("speed_preset", True))
        eff_ctx = int(context_length or settings.get("context_length") or 65536)

        cmd = [tokspur_bin, "--model", eff_model]
        if eff_sr:
            cmd.extend(["--state-root", eff_sr])
        cmd.append("serve")
        if model_dir:
            cmd.append(model_dir)
        cmd.extend(["--port", str(eff_port)])
        if derived_pack:
            cmd.extend(["--derived-pack", derived_pack])
        if eff_speed:
            cmd.append("--speed-preset")
        if eff_drafter in ("off", "mtp", "dflash2"):
            cmd.extend(["--drafter", eff_drafter])
        if eff_ctx:
            cmd.extend(["--context-length", str(eff_ctx)])
        if streamed_tool_arrivals:
            cmd.append("--streamed-tool-arrivals")
        if agents in (1, 4, 8):
            cmd.extend(["--agents", str(agents)])
        if extra_args:
            cmd.extend([str(a) for a in extra_args])

        log_path = self.logs_dir / "tokspur-serve.log"
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n--- [{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] Starting: {' '.join(cmd)} ---\n")
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=self._base_env,
            )

        _write_json_atomic(
            self.serve_receipt,
            {
                "pid": proc.pid,
                "model": eff_model,
                "port": eff_port,
                "command": cmd,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        self.save_settings({"model": eff_model, "port": eff_port, "drafter": eff_drafter, "context_length": eff_ctx})

        deadline = time.monotonic() + max(1.0, wait_seconds)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return {
                    "ok": False,
                    "reason": "exited_early",
                    "exit_code": proc.returncode,
                    "error": "tokspur serve exited during startup.",
                    "log_tail": _tail_file(log_path, max_lines=35),
                    "state": self.collect_state(model=eff_model, state_root=eff_sr),
                }
            probe = self.probe_server_http(port=eff_port, model=eff_model, state_root=eff_sr)
            if probe["listening"]:
                return {
                    "ok": True,
                    "pid": proc.pid,
                    "message": f"tokspur ({eff_model}) is live at {probe['base_url']}.",
                    "state": self.collect_state(model=eff_model, state_root=eff_sr),
                }
            time.sleep(0.4)

        return {
            "ok": True,
            "starting": True,
            "pid": proc.pid,
            "message": (
                f"tokspur ({eff_model}, pid {proc.pid}) is loading Metal weights in the background; "
                f"check `tokspur_status` in a few seconds."
            ),
            "log_tail": _tail_file(log_path, max_lines=25),
            "state": self.collect_state(model=eff_model, state_root=eff_sr),
        }

    def stop_serve(self, model: str | None = None, state_root: str | None = None) -> dict[str, Any]:
        settings = self.load_settings()
        eff_model = model or settings.get("model")
        eff_sr = state_root or settings.get("state_root")

        code, out, err = self.run_cli(["stop"], model=eff_model, state_root=eff_sr, timeout=65.0)
        meta = _read_json(self.serve_receipt)
        pid = meta.get("pid")
        if _pid_alive(pid, expect_substr="tokspur"):
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
            time.sleep(0.5)
        if not _pid_alive(pid, expect_substr="tokspur"):
            try:
                self.serve_receipt.unlink(missing_ok=True)
            except OSError:
                pass

        return {
            "ok": True,
            "cli_exit_code": code,
            "cli_output": out or err or "Stopped tokspur server.",
            "state": self.collect_state(model=eff_model, state_root=eff_sr),
        }

    def start_pull(
        self,
        model: str | None = None,
        drafter: str = "dflash2",
        dflash2_variant: str | None = None,
        state_root: str | None = None,
    ) -> dict[str, Any]:
        tokspur_bin = self.find_tokspur_bin()
        if not tokspur_bin:
            return {"ok": False, "error": "tokspur executable not found"}

        existing = _read_json(self.pull_receipt)
        if _pid_alive(existing.get("pid"), expect_substr="tokspur"):
            return {
                "ok": True,
                "already_running": True,
                "pid": existing.get("pid"),
                "message": f"A tokspur pull job (pid {existing.get('pid')}) is already running.",
                "log_tail": _tail_file(self.logs_dir / "tokspur-pull.log", max_lines=30),
                "state": self.collect_state(model=model, state_root=state_root),
            }

        settings = self.load_settings()
        eff_sr = state_root or settings.get("state_root")
        doc_code, doc_out, _ = self.run_cli(["doctor"], model=model, state_root=eff_sr, timeout=8.0)
        doctor = json.loads(doc_out) if (doc_code == 0 and doc_out.startswith("{")) else {}
        eff_model = model or settings.get("model") or doctor.get("selected_model") or "qwen4"

        cmd = [tokspur_bin, "--model", eff_model]
        if eff_sr:
            cmd.extend(["--state-root", eff_sr])
        cmd.append("pull")
        if drafter == "dflash2":
            cmd.append("--dflash2")
            if dflash2_variant in ("japanese", "default"):
                cmd.extend(["--dflash2-variant", dflash2_variant])
        elif drafter == "mtp":
            cmd.append("--mtp")

        log_path = self.logs_dir / "tokspur-pull.log"
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n--- [{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] Pulling: {' '.join(cmd)} ---\n")
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=self._base_env,
            )

        _write_json_atomic(
            self.pull_receipt,
            {
                "pid": proc.pid,
                "model": eff_model,
                "drafter": drafter,
                "command": cmd,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        time.sleep(0.5)
        return {
            "ok": True,
            "pid": proc.pid,
            "model": eff_model,
            "drafter": drafter,
            "message": f"Started background `{' '.join(cmd[1:])}` (pid {proc.pid}). Monitor progress via `tokspur_status` or the tokspur panel.",
            "log_tail": _tail_file(log_path, max_lines=20),
            "state": self.collect_state(model=eff_model, state_root=eff_sr),
        }

    def manage_gateway(
        self,
        action: str = "status",
        gateway_port: int | None = None,
        tokspur_port: int | None = None,
        write_cli_settings: bool = False,
    ) -> dict[str, Any]:
        settings = self.load_settings()
        gw_port = int(gateway_port or settings.get("gateway_port") or 18082)
        up_port = int(tokspur_port or settings.get("port") or 18081)
        gateway_script = self.plugin_root / "bin" / "tokspur_gemini_gateway.py"

        if action == "stop":
            meta = _read_json(self.gateway_receipt)
            pid = meta.get("pid")
            if _pid_alive(pid, expect_substr="tokspur_gemini_gateway"):
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except OSError:
                    pass
                for _ in range(15):
                    if not _pid_alive(pid, expect_substr="tokspur_gemini_gateway"):
                        break
                    time.sleep(0.1)
            try:
                self.gateway_receipt.unlink(missing_ok=True)
            except OSError:
                pass
            return {
                "ok": True,
                "message": f"Stopped tokspur Gemini /v1beta gateway on port {gw_port}.",
                "gateway": self.probe_gateway_http(gw_port),
            }

        if action == "start":
            probe = self.probe_gateway_http(gw_port)
            if not probe["running"]:
                if not gateway_script.is_file():
                    return {"ok": False, "error": f"Gateway script missing at {gateway_script}"}
                log_path = self.logs_dir / "gemini-gateway.log"
                cmd = [
                    sys.executable,
                    str(gateway_script),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(gw_port),
                    "--tokspur-url",
                    f"http://127.0.0.1:{up_port}/v1",
                ]
                if settings.get("state_root"):
                    cmd.extend(["--state-root", str(settings["state_root"])])
                with log_path.open("a", encoding="utf-8") as log_fh:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=self._base_env,
                    )
                _write_json_atomic(
                    self.gateway_receipt,
                    {
                        "pid": proc.pid,
                        "port": gw_port,
                        "tokspur_port": up_port,
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
                self.save_settings({"gateway_port": gw_port, "port": up_port})
                for _ in range(25):
                    probe = self.probe_gateway_http(gw_port)
                    if probe["running"]:
                        break
                    time.sleep(0.12)
                if not probe["running"]:
                    return {
                        "ok": False,
                        "error": f"Gemini gateway failed to bind 127.0.0.1:{gw_port}",
                        "log_tail": _tail_file(log_path, max_lines=30),
                    }

        cli_updated = False
        if write_cli_settings or action == "configure_cli":
            cli_settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
            existing = _read_json(cli_settings_path)
            existing["modelProvider"] = "gemini"
            custom_cfg = existing.get("customModelsConfig")
            if not isinstance(custom_cfg, dict):
                custom_cfg = {}
            custom_models = custom_cfg.get("customModels")
            if not isinstance(custom_models, dict):
                custom_models = {}
            custom_models["tokspur"] = {
                "modelName": f"gemini-api://127.0.0.1:{gw_port}/models/tokspur"
            }
            custom_cfg["customModels"] = custom_models
            existing["customModelsConfig"] = custom_cfg
            _write_json_atomic(cli_settings_path, existing, mode=0o600)
            cli_updated = True

        return {
            "ok": True,
            "cli_settings_updated": cli_updated,
            "gateway": self.probe_gateway_http(gw_port),
            "cli": self.inspect_agy_cli_config(gw_port),
        }

    def manage_connector(
        self,
        action: str = "status",
        connector_port: int | None = None,
        allow_cloud_egress: bool = False,
    ) -> dict[str, Any]:
        settings = self.load_settings()
        c_port = int(connector_port or settings.get("connector_port") or 18083)
        self.ensure_connector_token(rotate=False)

        if action == "stop":
            meta = _read_json(self.connector_receipt)
            for key, expected in (("tunnel_pid", ("cloudflared", "tailscale")), ("pid", "tokspur_ag_mcp")):
                pid = meta.get(key)
                if _pid_alive(pid, expect_substr=expected):
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except OSError:
                        pass
            for _ in range(15):
                if not _pid_alive(meta.get("pid"), expect_substr="tokspur_ag_mcp"):
                    break
                time.sleep(0.1)
            try:
                self.connector_receipt.unlink(missing_ok=True)
            except OSError:
                pass
            return {
                "ok": True,
                "message": f"Stopped ChatGPT Streamable HTTP MCP connector on port {c_port}.",
                "connector": self.probe_connector_http(c_port),
            }

        if action == "start":
            probe = self.probe_connector_http(c_port)
            if not probe["running"]:
                log_path = self.logs_dir / "chatgpt-connector.log"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--transport",
                    "streamable-http",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(c_port),
                    "--data-dir",
                    str(self.data_dir),
                    "--allow-tunnel-hosts",
                ]
                if allow_cloud_egress:
                    cmd.append("--allow-cloud-egress")
                with log_path.open("a", encoding="utf-8") as log_fh:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=self._base_env,
                    )
                _write_json_atomic(
                    self.connector_receipt,
                    {
                        "pid": proc.pid,
                        "port": c_port,
                        "cloud_redaction": not allow_cloud_egress,
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
                self.save_settings({"connector_port": c_port})
                for _ in range(25):
                    probe = self.probe_connector_http(c_port)
                    if probe["running"]:
                        break
                    time.sleep(0.12)
                if not probe["running"]:
                    return {
                        "ok": False,
                        "error": f"ChatGPT Streamable HTTP connector failed to bind 127.0.0.1:{c_port}",
                        "log_tail": _tail_file(log_path, max_lines=30),
                    }

        return {
            "ok": True,
            "connector": self.probe_connector_http(c_port),
        }

    def local_chat(
        self,
        prompt: str,
        system: str | None = None,
        attach_files: list[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        port: int | None = None,
        save_output_to: str | None = None,
        redact_output_from_model: bool = False,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        settings = self.load_settings()
        eff_port = int(port or settings.get("port") or 18081)
        eff_model = settings.get("model")
        eff_sr = settings.get("state_root")

        # Enforce automatic cloud redaction when running over cloud-facing HTTP transport
        effective_redact = bool(redact_output_from_model or self.cloud_redaction)
        home_resolved = Path.home().resolve()
        blocked_read_roots = (
            home_resolved / ".ssh",
            home_resolved / ".gnupg",
            home_resolved / ".aws",
        )
        blocked_write_paths = {
            home_resolved / ".zshrc",
            home_resolved / ".bashrc",
            home_resolved / ".zprofile",
            home_resolved / ".profile",
            home_resolved / ".gitconfig",
        }
        blocked_write_roots = (
            *blocked_read_roots,
            Path("/etc"),
            Path("/private/etc"),
            Path("/System"),
            Path("/usr"),
            Path("/bin"),
            Path("/sbin"),
        )
        conn_tok_resolved = self.connector_token_file.resolve()

        attached_meta: list[dict[str, Any]] = []
        blocks: list[str] = []
        for raw_path in attach_files or []:
            fpath = Path(_normalize_macos_path(raw_path)).resolve()
            if not fpath.is_file():
                return {"ok": False, "error": f"Attached file does not exist: {fpath}"}
            if (
                fpath == conn_tok_resolved
                or (fpath.name == "api-key" and fpath.parent.name == "state")
                or any(fpath == root or root in fpath.parents for root in blocked_read_roots)
            ):
                return {"ok": False, "error": f"Refusing to attach protected credential file: {fpath}"}
            raw_bytes = fpath.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            text = raw_bytes.decode("utf-8", errors="replace")
            attached_meta.append(
                {"path": str(fpath), "bytes": len(raw_bytes), "sha256": digest}
            )
            blocks.append(f'<file path="{fpath.name}" sha256="{digest}">\n{text}\n</file>')

        user_content = "\n\n".join([*blocks, prompt]) if blocks else prompt
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": "tokspur",
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        key = api_key_override or self.get_api_key(model=eff_model, state_root=eff_sr)
        if key:
            headers["Authorization"] = f"Bearer {key}"

        url = f"http://127.0.0.1:{eff_port}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with _LOOPBACK_OPENER.open(req, timeout=300.0) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            return {
                "ok": False,
                "http_status": exc.code,
                "error": f"tokspur server returned HTTP {exc.code}: {err_body[:600]}",
            }
        except urllib.error.URLError as exc:
            return {
                "ok": False,
                "error": (
                    f"Could not connect to tokspur at {url} ({exc.reason}). "
                    "Start the server first with `tokspur_serve`."
                ),
            }

        elapsed = max(0.001, time.monotonic() - t0)
        try:
            data = json.loads(raw_resp)
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": f"Invalid JSON from tokspur server at {url}: {exc}",
            }
        choices = data.get("choices", [])
        msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            reply_text = "".join(
                str(part.get("text", ""))
                for part in raw_content
                if isinstance(part, dict) and part.get("text") is not None
            )
        elif raw_content is None:
            reply_text = ""
        else:
            reply_text = str(raw_content)
        reasoning = msg.get("reasoning_content")
        usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
        comp_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        tok_per_sec = round(comp_tokens / elapsed, 2) if comp_tokens > 0 else None
        reply_sha256 = hashlib.sha256(reply_text.encode("utf-8")).hexdigest()

        saved_path: str | None = None
        if save_output_to:
            raw_expanded = Path(
                urllib.request.url2pathname(urllib.parse.urlsplit(save_output_to.strip()).path)
                if save_output_to.strip().startswith("file://")
                else save_output_to.strip()
            ).expanduser()
            if self.transport_mode == "streamable-http" or self.cloud_redaction:
                # Confine remote Streamable HTTP / cloud-redacted writes strictly within redacted_dir
                redacted_root = self.redacted_dir.resolve()
                safe_name = Path(raw_expanded.name).name
                if safe_name in ("", ".", ".."):
                    safe_name = f"chat-{reply_sha256[:12]}.md"
                raw_cand = self.redacted_dir / safe_name
                if raw_cand.is_symlink():
                    out_path: Path | None = self.redacted_dir / f"chat-{reply_sha256[:12]}.md"
                else:
                    resolved_cand = raw_cand.resolve()
                    if redacted_root not in resolved_cand.parents:
                        out_path = self.redacted_dir / f"chat-{reply_sha256[:12]}.md"
                    else:
                        out_path = resolved_cand
            else:
                if raw_expanded.is_symlink():
                    return {"ok": False, "error": f"Refusing to write output through symlink: {raw_expanded}"}
                candidate_out = Path(_normalize_macos_path(str(raw_expanded))).resolve()
                if candidate_out.is_dir():
                    return {"ok": False, "error": f"save_output_to points to a directory: {candidate_out}"}
                if candidate_out in blocked_write_paths or any(
                    candidate_out == root or root in candidate_out.parents for root in blocked_write_roots
                ):
                    return {"ok": False, "error": f"Refusing to overwrite protected path: {candidate_out}"}
                out_path = candidate_out
        elif effective_redact:
            stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
            out_path = self.redacted_dir / f"chat-{stamp}-{reply_sha256[:12]}.md"
        else:
            out_path = None

        if out_path is not None:
            _write_text_0600_atomic(out_path, reply_text)
            saved_path = str(out_path)

        return {
            "ok": True,
            "model": data.get("model", "tokspur"),
            "response": "[REDACTED_FROM_CLOUD_CONTEXT]" if effective_redact else reply_text,
            "ui_response": "[REDACTED_IN_CLOUD_MODE]" if self.cloud_redaction else reply_text,
            "reasoning": None if effective_redact else reasoning,
            "redacted_from_model": effective_redact,
            "cloud_redaction_enforced": self.cloud_redaction,
            "saved_output_to": saved_path,
            "response_sha256": reply_sha256,
            "attached_files": attached_meta,
            "metrics": {
                "elapsed_ms": round(elapsed * 1000, 1),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "tokens_per_second": tok_per_sec,
            },
        }


class TokspurAntigravityMcpServer:
    """MCP 2025-03-26 + SEP-1865 MCP Apps core supporting both stdio and Streamable HTTP."""

    def __init__(self, runtime: TokspurRuntime) -> None:
        self.runtime = runtime
        self._write_lock = threading.Lock()
        self._use_content_length = False

    def _app_html_path(self) -> Path:
        env_override = os.environ.get("TOKSPUR_APP_HTML")
        if env_override and Path(env_override).is_file():
            return Path(env_override)
        return self.runtime.plugin_root / "ui" / "dist" / "app.html"

    def _builtin_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "open_tokspur",
                "title": "tokspur",
                "description": (
                    "Open the interactive tokspur panel showing live Apple silicon Metal "
                    "server readiness, start/stop controls, zero-egress local chat, contract review "
                    "inspector, and Antigravity / Claude / ChatGPT / Codex client controls."
                ),
                "_meta": PANE_META,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tab": {
                            "type": "string",
                            "enum": ["engine", "chat", "contracts", "integrations"],
                            "description": "Optional initial tab to focus in the tokspur panel.",
                        },
                        "model": {
                            "type": "string",
                            "enum": ["qwen4", "flash-next"],
                            "description": "Optional model profile to inspect.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_status",
                "title": "tokspur Status & Doctor",
                "description": (
                    "Inspect local tokspur installation, hardware profile (Apple Silicon Metal plan), "
                    "adopted weights readiness (`tokspur doctor`), live server status on 127.0.0.1:18081, "
                    "Gemini /v1beta gateway on 127.0.0.1:18082, and ChatGPT Streamable HTTP connector on 127.0.0.1:18083."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "enum": ["qwen4", "flash-next"],
                            "description": "Optional model profile override.",
                        },
                        "state_root": {
                            "type": "string",
                            "description": "Optional absolute state root path override.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_serve",
                "title": "Start tokspur Local Metal Server",
                "description": (
                    "Start `tokspur serve` in the background on loopback 127.0.0.1 (default port 18081) "
                    "with DFlash2/MTP speculative decoding and hardware-tuned presets."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "enum": ["qwen4", "flash-next"],
                            "description": "Model profile (`qwen4` for 32-96 GB Macs; `flash-next` for 128+ GB Macs).",
                        },
                        "port": {
                            "type": "integer",
                            "minimum": 1024,
                            "maximum": 65535,
                            "description": "Loopback TCP port (default 18081).",
                        },
                        "drafter": {
                            "type": "string",
                            "enum": ["dflash2", "mtp", "off"],
                            "description": "Speculative drafter mode (default `dflash2`).",
                        },
                        "speed_preset": {
                            "type": "boolean",
                            "description": "Enable `--speed-preset` (default true).",
                        },
                        "context_length": {
                            "type": "integer",
                            "enum": [8192, 32768, 65536, 131072, 262144, 524288, 1048576],
                            "description": "Context window tokens (default 65536).",
                        },
                        "streamed_tool_arrivals": {
                            "type": "boolean",
                            "description": "Enable `--streamed-tool-arrivals` for streamed agent tool calls.",
                        },
                        "agents": {
                            "type": "integer",
                            "enum": [1, 4, 8],
                            "description": "Concurrent agent lane count (`--agents`).",
                        },
                        "model_dir": {
                            "type": "string",
                            "description": "Optional explicit model directory path.",
                        },
                        "derived_pack": {
                            "type": "string",
                            "description": "Optional Planar Pack v3 path (`--derived-pack`).",
                        },
                        "state_root": {
                            "type": "string",
                            "description": "Optional state root override.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_stop",
                "title": "Stop tokspur Server",
                "description": "Cooperatively stop a running local tokspur server (`tokspur stop`) and release unified memory.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "enum": ["qwen4", "flash-next"],
                        },
                        "state_root": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_pull",
                "title": "Pull Pinned tokspur Weights",
                "description": (
                    "Start a background `tokspur pull` job to download and SHA-256 verify pinned model "
                    "and speculative drafter weights."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "enum": ["qwen4", "flash-next"],
                            "description": "Target model (`qwen4` for 32+ GB Macs, `flash-next` for 128+ GB Macs).",
                        },
                        "drafter": {
                            "type": "string",
                            "enum": ["dflash2", "mtp", "none"],
                            "description": "Drafter weights to pull (default `dflash2`).",
                        },
                        "dflash2_variant": {
                            "type": "string",
                            "enum": ["default", "japanese"],
                            "description": "Optional DFlash2 language variant.",
                        },
                        "state_root": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_chat",
                "title": "Zero-Egress Local Inference",
                "description": (
                    "Run a zero-egress prompt on local tokspur (`127.0.0.1:18081/v1/chat/completions`). "
                    "Supports attaching local files directly on loopback without reading them into cloud context, "
                    "and writing output directly to disk with `redact_output_from_model: true`."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Instruction or question for local tokspur inference.",
                        },
                        "system": {
                            "type": "string",
                            "description": "Optional system prompt.",
                        },
                        "attach_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional local file paths read directly by the local MCP server and sent only over 127.0.0.1.",
                        },
                        "temperature": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 2.0,
                            "description": "Sampling temperature (default 0.0).",
                        },
                        "max_tokens": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 32768,
                            "description": "Maximum completion tokens (default 2048).",
                        },
                        "port": {
                            "type": "integer",
                            "minimum": 1024,
                            "maximum": 65535,
                            "description": "Optional tokspur port override (default 18081).",
                        },
                        "save_output_to": {
                            "type": "string",
                            "description": "Optional local file path to save the full local model response.",
                        },
                        "redact_output_from_model": {
                            "type": "boolean",
                            "description": "When true, redacts the raw response text from cloud context and returns only SHA-256 + saved path + throughput metrics.",
                        },
                    },
                    "required": ["prompt"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "tokspur_gateway",
                "title": "tokspur Gemini /v1beta Gateway",
                "description": (
                    "Start, stop, check, or configure the local Gemini /v1beta wire-protocol gateway "
                    "(default `127.0.0.1:18082`) so Antigravity CLI (`agy`) and Gemini SDKs can run "
                    "directly against local tokspur."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["status", "start", "stop", "configure_cli"],
                            "description": "Gateway lifecycle action.",
                        },
                        "gateway_port": {
                            "type": "integer",
                            "minimum": 1024,
                            "maximum": 65535,
                            "description": "Loopback port for the Gemini /v1beta gateway (default 18082).",
                        },
                        "tokspur_port": {
                            "type": "integer",
                            "minimum": 1024,
                            "maximum": 65535,
                            "description": "Upstream tokspur server port (default 18081).",
                        },
                        "write_cli_settings": {
                            "type": "boolean",
                            "description": "Also update ~/.gemini/antigravity-cli/settings.json with modelProvider='gemini' and customModelsConfig for tokspur.",
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            # App-only tools for the MCP App UI (`visibility: ["app"]`)
            {
                "name": "app_get_state",
                "description": "Poll live tokspur server, pull job, gateway, and connector state for the tokspur UI.",
                "_meta": APP_ONLY_META,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "app_control",
                "description": "Execute server, pull, gateway, connector, or settings actions from the tokspur UI.",
                "_meta": APP_ONLY_META,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": [
                                "serve_start",
                                "serve_stop",
                                "pull_start",
                                "gateway_start",
                                "gateway_stop",
                                "connector_start",
                                "connector_stop",
                                "configure_cli",
                                "save_settings",
                                "resolve_file_uri",
                            ],
                        },
                        "params": {"type": "object"},
                    },
                    "required": ["operation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "app_local_chat",
                "description": "Send a zero-egress chat turn directly from the tokspur UI to 127.0.0.1:18081.",
                "_meta": APP_ONLY_META,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "system": {"type": "string"},
                        "temperature": {"type": "number"},
                        "max_tokens": {"type": "integer"},
                    },
                    "required": ["prompt"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "app_contract_action",
                "description": "Invoke zero-egress contract inspection/search/status from the tokspur UI.",
                "_meta": APP_ONLY_META,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tool": {
                            "type": "string",
                            "enum": ["inspect_document", "inspect_clause", "search_corpus", "review_status"],
                        },
                        "arguments": {"type": "object"},
                    },
                    "required": ["tool", "arguments"],
                    "additionalProperties": False,
                },
            },
        ]

    def _all_tools(self) -> list[dict[str, Any]]:
        builtin = self._builtin_tools()
        builtin_names = {t["name"] for t in builtin}
        native = self.runtime.bridge.list_tools(state_root=self.runtime.load_settings().get("state_root"))
        combined = list(builtin)
        for tool in native:
            name = tool.get("name")
            if name and name not in builtin_names:
                normalized = dict(tool)
                for key in ("title", "description"):
                    if isinstance(normalized.get(key), str):
                        normalized[key] = re.sub(r"\bTokspur\b", "tokspur", normalized[key])
                combined.append(normalized)
        return combined

    def _format_state_summary(self, state: dict[str, Any]) -> str:
        if not state.get("installed"):
            return f"tokspur is not installed: {state.get('error')} (Install: `{state.get('install_hint')}`)"

        doc = state.get("doctor", {})
        plan = state.get("plan", {})
        host_hw = state.get("host_hardware", {})
        hw = plan.get("hardware", {})
        srv = state.get("server", {})
        gw = state.get("gateway", {})
        conn = state.get("connector", {})
        pull = state.get("pull_job", {})

        chip = host_hw.get("chip") or hw.get("chip") or "Apple silicon"
        mem = host_hw.get("unified_memory_gib") or doc.get("host_memory_gib") or hw.get("unified_memory_gib") or "?"
        cores = host_hw.get("gpu_cores") if host_hw.get("chip") else hw.get("gpu_cores")
        hw_str = f"{chip} ({mem} GiB unified memory" + (f", {cores} GPU cores)" if cores else ")")

        srv_status = (
            f"RUNNING at {srv.get('base_url')}"
            if srv.get("listening")
            else ("STARTING (loading Metal weights)" if srv.get("starting") else f"STOPPED (port {srv.get('port')})")
        )
        gw_status = (
            f"RUNNING at {gw.get('base_url')}"
            if gw.get("running")
            else f"STOPPED (port {gw.get('port')})"
        )
        conn_status = (
            f"RUNNING at {conn.get('mcp_url')} (cloud_redaction={conn.get('cloud_redaction')})"
            if conn.get("running")
            else f"STOPPED (port {conn.get('port')})"
        )
        weights_ok = bool(doc.get("weights_adopted") or doc.get("configured"))

        policy_mem = (plan.get("policy_reference_hardware") or hw).get("unified_memory_gib") or mem
        lines = [
            f"tokspur v{state.get('version')} ({hw_str})",
            f"- Active MCP transport: `{state.get('transport')}` (cloud_redaction={state.get('cloud_redaction')})",
            f"- Selected model profile: `{state.get('selected_model')}` ({policy_mem} GiB Metal tier, `{doc.get('selected_hardware_profile', 'auto')}`, context {plan.get('context_tokens', 65536)} tokens)",
            f"- Weights configured/adopted: {'YES' if weights_ok else 'NO (run `' + state.get('recommendations', {}).get('pull_command', 'tokspur pull --dflash2') + '`)'}",
            f"- Local Metal API server (`/v1/messages`, `/v1/responses`, `/v1/chat/completions`): {srv_status}",
            f"- Gemini `/v1beta` gateway (`agy` CLI bridge): {gw_status}",
            f"- ChatGPT Streamable HTTP connector (`/mcp`): {conn_status}",
            f"- Native zero-egress MCP contract tools: {', '.join(state.get('native_mcp_tools', [])) or 'none'}",
        ]
        if pull.get("running"):
            lines.append(f"- Active background pull job: pid {pull.get('pid')} (`{pull.get('model')}` / `{pull.get('drafter')}`)")
        return "\n".join(lines)

    def _handle_tool_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}

        if name == "open_tokspur":
            state = self.runtime.collect_state(model=args.get("model"))
            ui_payload = {
                "initialTab": args.get("tab") or "engine",
                "state": state,
            }
            return {
                "content": [{"type": "text", "text": self._format_state_summary(state)}],
                "structuredContent": ui_payload,
            }

        if name == "tokspur_status":
            state = self.runtime.collect_state(model=args.get("model"), state_root=args.get("state_root"))
            return {
                "content": [
                    {
                        "type": "text",
                        "text": self._format_state_summary(state) + "\n\n```json\n" + json.dumps(state, indent=2) + "\n```",
                    }
                ],
                "structuredContent": state,
            }

        if name == "tokspur_serve":
            res = self.runtime.start_serve(
                model=args.get("model"),
                port=args.get("port"),
                drafter=args.get("drafter"),
                speed_preset=args.get("speed_preset"),
                context_length=args.get("context_length"),
                streamed_tool_arrivals=bool(args.get("streamed_tool_arrivals", False)),
                agents=args.get("agents"),
                model_dir=args.get("model_dir"),
                derived_pack=args.get("derived_pack"),
                state_root=args.get("state_root"),
            )
            is_err = not res.get("ok", False)
            text = res.get("message") or res.get("error") or json.dumps(res, indent=2)
            if res.get("next_steps"):
                text += "\n\nNext steps:\n" + "\n".join(f"- {s}" for s in res["next_steps"])
            if res.get("log_tail"):
                text += f"\n\nRecent server log:\n```\n{res['log_tail']}\n```"
            return {
                "isError": is_err,
                "content": [{"type": "text", "text": text}],
                "structuredContent": res,
            }

        if name == "tokspur_stop":
            res = self.runtime.stop_serve(model=args.get("model"), state_root=args.get("state_root"))
            return {
                "content": [{"type": "text", "text": res.get("cli_output", "Stopped.")}],
                "structuredContent": res,
            }

        if name == "tokspur_pull":
            res = self.runtime.start_pull(
                model=args.get("model"),
                drafter=args.get("drafter", "dflash2"),
                dflash2_variant=args.get("dflash2_variant"),
                state_root=args.get("state_root"),
            )
            return {
                "isError": not res.get("ok", False),
                "content": [{"type": "text", "text": res.get("message") or res.get("error") or json.dumps(res)}],
                "structuredContent": res,
            }

        if name == "tokspur_chat":
            res = self.runtime.local_chat(
                prompt=str(args.get("prompt", "")),
                system=args.get("system"),
                attach_files=args.get("attach_files"),
                temperature=float(args.get("temperature", 0.0)),
                max_tokens=int(args.get("max_tokens", 2048)),
                port=args.get("port"),
                save_output_to=args.get("save_output_to"),
                redact_output_from_model=bool(args.get("redact_output_from_model", False)),
            )
            if not res.get("ok"):
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": res.get("error", "Local chat failed.")}],
                    "structuredContent": res,
                }
            metrics = res.get("metrics", {})
            tps = f", {metrics['tokens_per_second']} tok/s" if metrics.get("tokens_per_second") else ""
            header = (
                f"[tokspur local inference: {metrics.get('completion_tokens', 0)} tokens in "
                f"{metrics.get('elapsed_ms', 0)} ms{tps}, sha256:{res.get('response_sha256', '')[:12]}]"
            )
            if res.get("redacted_from_model"):
                body = f"{header}\nSaved full local response directly to `{res.get('saved_output_to')}` (redacted from cloud model context)."
            else:
                body = f"{header}\n\n{res.get('response', '')}"
            safe_struct = dict(res)
            if res.get("redacted_from_model"):
                safe_struct.pop("ui_response", None)
            return {
                "content": [{"type": "text", "text": body}],
                "structuredContent": safe_struct,
            }

        if name == "tokspur_gateway":
            res = self.runtime.manage_gateway(
                action=str(args.get("action", "status")),
                gateway_port=args.get("gateway_port"),
                tokspur_port=args.get("tokspur_port"),
                write_cli_settings=bool(args.get("write_cli_settings", False)),
            )
            gw = res.get("gateway", {})
            cli = res.get("cli", {})
            summary = (
                f"Gemini `/v1beta` gateway: {'RUNNING at ' + gw.get('base_url', '') if gw.get('running') else 'STOPPED'}\n"
                f"Antigravity CLI settings (`{cli.get('settings_path')}`): "
                f"modelProvider={cli.get('model_provider')!r}, tokspurCustomModel={cli.get('has_tokspur_custom_model')}\n\n"
                f"Shell setup for `agy` CLI:\n```sh\n{cli.get('recommended_env', '')}\nagy --model tokspur\n```"
            )
            return {
                "isError": not res.get("ok", False),
                "content": [{"type": "text", "text": res.get("error") or summary}],
                "structuredContent": res,
            }

        # App-only UI endpoints
        if name == "app_get_state":
            state = self.runtime.collect_state(model=args.get("model"))
            return {
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": {"state": state},
            }

        if name == "app_control":
            op = args.get("operation")
            p = args.get("params") if isinstance(args.get("params"), dict) else {}
            if op == "serve_start":
                res = self.runtime.start_serve(
                    model=p.get("model"),
                    port=p.get("port"),
                    drafter=p.get("drafter"),
                    speed_preset=p.get("speed_preset"),
                    context_length=p.get("context_length"),
                    streamed_tool_arrivals=bool(p.get("streamed_tool_arrivals", False)),
                    wait_seconds=4.0,
                )
            elif op == "serve_stop":
                res = self.runtime.stop_serve(model=p.get("model"))
            elif op == "pull_start":
                res = self.runtime.start_pull(model=p.get("model"), drafter=p.get("drafter", "dflash2"))
            elif op == "gateway_start":
                res = self.runtime.manage_gateway("start", gateway_port=p.get("gateway_port"), tokspur_port=p.get("tokspur_port"))
                res["state"] = self.runtime.collect_state()
            elif op == "gateway_stop":
                res = self.runtime.manage_gateway("stop", gateway_port=p.get("gateway_port"))
                res["state"] = self.runtime.collect_state()
            elif op == "connector_start":
                res = self.runtime.manage_connector("start", connector_port=p.get("connector_port"))
                res["state"] = self.runtime.collect_state()
            elif op == "connector_stop":
                res = self.runtime.manage_connector("stop", connector_port=p.get("connector_port"))
                res["state"] = self.runtime.collect_state()
            elif op == "configure_cli":
                res = self.runtime.manage_gateway("configure_cli", gateway_port=p.get("gateway_port"), write_cli_settings=True)
                res["state"] = self.runtime.collect_state()
            elif op == "save_settings":
                self.runtime.save_settings(p)
                res = {"ok": True, "state": self.runtime.collect_state()}
            elif op == "resolve_file_uri":
                raw_path = str(p.get("path") or "").strip()
                if not raw_path:
                    res = {"ok": False, "error": "Missing file path."}
                else:
                    if raw_path.startswith("file://"):
                        parsed_u = urllib.parse.urlsplit(raw_path)
                        norm_p = Path(urllib.parse.unquote(parsed_u.path)).expanduser().resolve()
                    else:
                        norm_p = Path(_normalize_macos_path(raw_path))
                    res = {
                        "ok": True,
                        "path": str(norm_p),
                        "exists": norm_p.exists(),
                        "uri": norm_p.as_uri(),
                    }
            else:
                res = {"ok": False, "error": f"Unknown operation: {op}"}
            return {
                "isError": not res.get("ok", False),
                "content": [{"type": "text", "text": res.get("message") or res.get("error") or "ok"}],
                "structuredContent": res,
            }

        if name == "app_local_chat":
            res = self.runtime.local_chat(
                prompt=str(args.get("prompt", "")),
                system=args.get("system"),
                temperature=float(args.get("temperature", 0.0)),
                max_tokens=int(args.get("max_tokens", 2048)),
            )
            return {
                "isError": not res.get("ok", False),
                "content": [{"type": "text", "text": res.get("error") or "ok"}],
                "structuredContent": res,
            }

        if name == "app_contract_action":
            subtool = str(args.get("tool", ""))
            subargs = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
            settings = self.runtime.load_settings()
            res = self.runtime.bridge.call_tool(
                subtool,
                subargs,
                port=settings.get("port"),
                state_root=settings.get("state_root"),
            )
            return _redact_contract_result(subtool, res) if self.runtime.cloud_redaction else res

        # Forward to native `tokspur mcp`
        native_names = {
            t.get("name")
            for t in self.runtime.bridge.list_tools(state_root=self.runtime.load_settings().get("state_root"))
            if isinstance(t, dict)
        }
        if name in native_names:
            settings = self.runtime.load_settings()
            port_override = args.get("port") or settings.get("port")
            res = self.runtime.bridge.call_tool(
                name,
                args,
                port=int(port_override) if port_override else None,
                state_root=settings.get("state_root"),
            )
            return _redact_contract_result(name, res) if self.runtime.cloud_redaction else res

        return {
            "isError": True,
            "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
        }

    def _log_rpc(self, event: str) -> None:
        try:
            log_file = self.runtime.logs_dir / "mcp-rpc.log"
            if log_file.is_file() and log_file.stat().st_size > 512 * 1024:
                log_file.replace(self.runtime.logs_dir / "mcp-rpc.log.1")
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] pid={os.getpid()} {event}\n")
            os.chmod(log_file, 0o600)
        except OSError:
            pass

    def handle_jsonrpc_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        detail = params.get("name") or params.get("uri") or ""
        self._log_rpc(f"method={method} id={req_id} target={detail}")

        if req_id is None:
            return None

        if method == "initialize":
            client_ver = params.get("protocolVersion", "2025-03-26")
            negotiated = client_ver if client_ver in ("2024-11-05", "2025-03-26", "2025-06-18") else "2025-03-26"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "tokspur-mcp",
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self._all_tools()},
            }

        if method == "tools/call":
            t_name = str(params.get("name", ""))
            t_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                result = self._handle_tool_call(t_name, t_args)
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Tool execution error ({t_name}): {exc}"}],
                    },
                }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": APP_URI,
                            "name": "tokspur",
                            "description": "Local Apple silicon Metal inference, contract review and client panel.",
                            "mimeType": "text/html;profile=mcp-app",
                            "_meta": UI_RESOURCE_META,
                        },
                        {
                            "uri": STATUS_URI,
                            "name": "tokspur Live Status",
                            "description": "JSON snapshot of tokspur doctor, hardware policy plan, server status, and gateways.",
                            "mimeType": "application/json",
                        },
                    ]
                },
            }

        if method == "resources/templates/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resourceTemplates": []}}

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if uri == APP_URI:
                html_path = self._app_html_path()
                if not html_path.is_file():
                    html = "<!doctype html><html><body><p>tokspur UI bundle missing. Run <code>npm run build:ui</code>.</p></body></html>"
                else:
                    html = html_path.read_text(encoding="utf-8")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [
                            {
                                "uri": APP_URI,
                                "mimeType": "text/html;profile=mcp-app",
                                "text": html,
                                "_meta": UI_RESOURCE_META,
                            }
                        ]
                    },
                }
            if uri == STATUS_URI:
                state = self.runtime.collect_state()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [
                            {
                                "uri": STATUS_URI,
                                "mimeType": "application/json",
                                "text": json.dumps(state, indent=2),
                            }
                        ]
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
            }

        if method == "prompts/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "prompts": [
                        {
                            "name": "tokspur-dashboard",
                            "description": "Open the tokspur panel and verify local Metal server and gateway readiness.",
                        },
                        {
                            "name": "tokspur-contract-review",
                            "description": "Run a zero-egress clause-by-clause review on a local .docx, .pdf, or .md contract.",
                            "arguments": [
                                {"name": "document_path", "description": "Path to the local contract file", "required": True}
                            ],
                        },
                    ]
                },
            }

        if method == "prompts/get":
            pname = params.get("name")
            pargs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if pname == "tokspur-dashboard":
                text = "Call `open_tokspur` to open the tokspur panel and summarize local Metal readiness."
            elif pname == "tokspur-contract-review":
                doc_path = pargs.get("document_path", "<path>")
                text = (
                    f"Use tokspur's zero-egress MCP contract tools (`inspect_document`, `inspect_clause`, "
                    f"and `run_review` if `tokspur serve` is running) to review `{doc_path}` without "
                    "uploading confidential clauses externally."
                )
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown prompt: {pname}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "messages": [
                        {"role": "user", "content": {"type": "text", "text": text}}
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _send_stdio(self, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with self._write_lock:
            out = sys.stdout.buffer
            if self._use_content_length:
                header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
                out.write(header + encoded)
            else:
                out.write(encoded + b"\n")
            out.flush()

    def serve_stdio_forever(self) -> None:
        inp = sys.stdin.buffer
        try:
            while True:
                line = inp.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith(b"content-length:"):
                    self._use_content_length = True
                    try:
                        length = int(stripped.split(b":", 1)[1].strip())
                        if length < 0 or length > 32 * 1024 * 1024:
                            raise ValueError("Content-Length out of bounds")
                    except ValueError:
                        self._send_stdio(
                            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}}
                        )
                        continue
                    while True:
                        hline = inp.readline()
                        if not hline or hline in (b"\r\n", b"\n"):
                            break
                    buf = bytearray()
                    while len(buf) < length:
                        chunk = inp.read(length - len(buf))
                        if not chunk:
                            break
                        buf.extend(chunk)
                    if not buf:
                        break
                    raw_msg = bytes(buf).decode("utf-8", errors="replace")
                else:
                    raw_msg = stripped.decode("utf-8", errors="replace")

                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError as exc:
                    self._send_stdio(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        }
                    )
                    continue

                if isinstance(msg, list):
                    if not msg:
                        self._send_stdio(
                            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty JSON-RPC batch"}}
                        )
                        continue
                    responses = []
                    for item in msg:
                        if isinstance(item, dict):
                            resp = self.handle_jsonrpc_message(item)
                            if resp is not None:
                                responses.append(resp)
                        else:
                            responses.append(
                                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                            )
                    if responses:
                        self._send_stdio(responses)
                elif isinstance(msg, dict):
                    threading.Thread(target=self._dispatch_stdio_one, args=(msg,), daemon=True).start()
                else:
                    self._send_stdio(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                    )
        finally:
            self.runtime.bridge.close()

    def _dispatch_stdio_one(self, msg: dict[str, Any]) -> None:
        resp = self.handle_jsonrpc_message(msg)
        if resp is not None:
            self._send_stdio(resp)


_TUNNEL_HOST_SUFFIXES = (
    ".trycloudflare.com",
    ".ts.net",
    ".ngrok-free.app",
    ".ngrok.app",
    ".tunnl.gg",
)


def _extract_host_name(raw_host: str | None) -> str:
    """Parse an HTTP `Host` header (IPv4, hostname, or bracketed/bare IPv6) into a lowercase bare host."""
    if not raw_host:
        return ""
    h = raw_host.strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        if end == -1:
            return ""
        rest = h[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return ""
        return h[1:end]
    if h.count(":") == 1:
        host_part, port_part = h.rsplit(":", 1)
        if port_part.isdigit():
            return host_part
        return ""
    return h


def create_streamable_http_mcp_server(
    mcp_server: TokspurAntigravityMcpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 18083,
    bearer_token: str | None = None,
    require_auth: bool = True,
    allowed_hosts: list[str] | None = None,
    allow_tunnel_hosts: bool = False,
    allowed_origins: list[str] | None = None,
    allow_non_loopback: bool = False,
) -> ThreadingHTTPServer:
    """Create an MCP 2025-03-26 Streamable HTTP server for ChatGPT Connectors & remote MCP clients."""
    if host not in ("127.0.0.1", "localhost", "::1") and not allow_non_loopback:
        raise ValueError(f"Refusing non-loopback bind host {host!r} without --allow-non-loopback")

    expected_token = bearer_token or mcp_server.runtime.ensure_connector_token(rotate=False)
    explicit_hosts = {h.strip().lower() for h in (allowed_hosts or []) if h and h.strip()}
    explicit_origins = {o.strip().lower() for o in (allowed_origins or []) if o and o.strip()}
    terminated_sessions: set[str] = set()
    active_sessions: set[str] = set()
    sess_lock = threading.Lock()

    def _host_allowed(raw_host: str | None) -> bool:
        bare = _extract_host_name(raw_host)
        if not bare:
            return False
        if bare in ("127.0.0.1", "localhost", "::1"):
            return True
        if bare in explicit_hosts or (raw_host and raw_host.strip().lower() in explicit_hosts):
            return True
        if allow_tunnel_hosts and not bare.startswith("."):
            if any(len(bare) > len(sfx) and bare.endswith(sfx) for sfx in _TUNNEL_HOST_SUFFIXES):
                return True
        return False

    def _origin_allowed(raw_origin: str | None) -> bool:
        if not raw_origin:
            return True
        return raw_origin.lower() in explicit_origins

    class StreamableHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[tokspur-http-mcp] {self.address_string()} - {fmt % args}\n")

        def _send_raw(
            self,
            status: int,
            body: bytes,
            content_type: str = "application/json; charset=utf-8",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for hk, hv in (extra_headers or {}).items():
                self.send_header(hk, hv)
            self.end_headers()
            if body:
                self.wfile.write(body)
            self.wfile.flush()

        def _check_security(self) -> bool:
            if not _host_allowed(self.headers.get("Host")):
                self._send_raw(
                    403,
                    json.dumps({"error": "Disallowed Host header (DNS-rebinding protection)"}).encode("utf-8"),
                )
                return False
            if not _origin_allowed(self.headers.get("Origin")):
                self._send_raw(
                    403,
                    json.dumps({"error": "Browser Origin header rejected by tokspur zero-CSRF policy"}).encode("utf-8"),
                )
                return False
            if require_auth:
                auth = self.headers.get("Authorization", "")
                provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                if not provided or not hmac.compare_digest(provided, expected_token):
                    self._send_raw(
                        401,
                        json.dumps({"error": "Missing or invalid MCP Connector Bearer token"}).encode("utf-8"),
                        extra_headers={"WWW-Authenticate": 'Bearer realm="tokspur-mcp"'},
                    )
                    return False
            return True

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/healthz":
                if not _host_allowed(self.headers.get("Host")) or not _origin_allowed(self.headers.get("Origin")):
                    self._send_raw(403, b'{"error":"forbidden"}')
                    return
                payload = {
                    "status": "ok",
                    "version": SERVER_VERSION,
                    "transport": "streamable-http",
                    "cloud_redaction": mcp_server.runtime.cloud_redaction,
                }
                self._send_raw(200, (json.dumps(payload) + "\n").encode("utf-8"))
                return

            if path == "/mcp":
                if not self._check_security():
                    return
                # MCP 2025-03-26 Streamable HTTP: 405 indicates no unsolicited server-push SSE stream on GET.
                self._send_raw(
                    405,
                    b'{"error":"Server does not push unsolicited SSE streams on GET /mcp; use POST /mcp."}',
                    extra_headers={"Allow": "POST, DELETE"},
                )
                return

            self._send_raw(404, b'{"error":"not found"}')

        def do_DELETE(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path != "/mcp":
                self._send_raw(404, b'{"error":"not found"}')
                return
            if not self._check_security():
                return
            sid = self.headers.get("Mcp-Session-Id")
            if sid:
                with sess_lock:
                    active_sessions.discard(sid)
                    terminated_sessions.add(sid)
            self._send_raw(204, b"")

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path != "/mcp":
                self._send_raw(404, b'{"error":"not found"}')
                return
            if not self._check_security():
                return

            sid = self.headers.get("Mcp-Session-Id")
            if sid:
                with sess_lock:
                    if sid in terminated_sessions:
                        self._send_raw(404, b'{"error":"Mcp-Session-Id was terminated"}')
                        return

            try:
                raw = _read_http_request_body(self.headers, self.rfile)
            except ValueError as exc:
                status_code = 413 if "exceeds" in str(exc) else 400
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid HTTP body: {exc}"}}
                self._send_raw(status_code, json.dumps(err_resp).encode("utf-8"))
                return
            try:
                msg = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                self._send_raw(400, json.dumps(err_resp).encode("utf-8"))
                return

            if not isinstance(msg, (dict, list)) or (isinstance(msg, list) and not msg):
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid JSON-RPC Request"}}
                self._send_raw(400, json.dumps(err_resp).encode("utf-8"))
                return

            resp_headers: dict[str, str] = {}
            is_batch = isinstance(msg, list)
            items = msg if is_batch else [msg]

            responses: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    responses.append(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                    )
                    continue
                if item.get("method") == "initialize" and item.get("id") is not None:
                    new_sid = secrets.token_hex(16)
                    with sess_lock:
                        active_sessions.add(new_sid)
                    sid = new_sid
                out = mcp_server.handle_jsonrpc_message(item)
                if out is not None:
                    responses.append(out)

            if sid:
                resp_headers["Mcp-Session-Id"] = sid

            # Notifications/responses only -> 202 Accepted with empty body per MCP 2025-03-26
            if not responses:
                self._send_raw(202, b"", extra_headers=resp_headers)
                return

            accept = self.headers.get("Accept", "application/json")
            wants_sse_only = "text/event-stream" in accept and "application/json" not in accept

            if wants_sse_only:
                sse_body = "".join(f"event: message\ndata: {json.dumps(r)}\n\n" for r in responses).encode("utf-8")
                self._send_raw(200, sse_body, content_type="text/event-stream; charset=utf-8", extra_headers=resp_headers)
            else:
                out_payload: Any = responses if is_batch else responses[0]
                self._send_raw(
                    200,
                    (json.dumps(out_payload, ensure_ascii=False) + "\n").encode("utf-8"),
                    content_type="application/json; charset=utf-8",
                    extra_headers=resp_headers,
                )

    return ThreadingHTTPServer((host, port), StreamableHttpHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="tokspur MCP server and local model controls")
    parser.add_argument(
        "--data-dir",
        default=str(Path.home() / ".gemini" / "antigravity" / "plugin_data" / "tokspur"),
        help="Persistent plugin data directory",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport (`stdio` for local clients, `streamable-http` for ChatGPT Connectors)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for streamable-http (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18083, help="TCP port for streamable-http (default 18083)")
    parser.add_argument(
        "--cloud-redaction",
        action="store_true",
        help="Force zero-egress cloud redaction (automatic default on streamable-http unless --allow-cloud-egress is set)",
    )
    parser.add_argument(
        "--allow-cloud-egress",
        action="store_true",
        help="Disable automatic cloud redaction on streamable-http (opt-in only)",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional allowed Host header value for streamable-http tunnel domain",
    )
    parser.add_argument(
        "--allow-tunnel-hosts",
        action="store_true",
        help="Allow recognized HTTPS tunnel Host suffixes (*.trycloudflare.com, *.ts.net, *.ngrok-free.app)",
    )
    parser.add_argument("--allow-non-loopback", action="store_true", help="Allow binding outside 127.0.0.1")
    args = parser.parse_args()

    plugin_root = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir).expanduser().resolve()

    if args.transport == "streamable-http":
        cloud_redaction = not args.allow_cloud_egress
    else:
        cloud_redaction = bool(args.cloud_redaction)

    runtime = TokspurRuntime(
        plugin_root=plugin_root,
        data_dir=data_dir,
        transport_mode=args.transport,
        cloud_redaction=cloud_redaction,
    )
    server = TokspurAntigravityMcpServer(runtime=runtime)

    if args.transport == "stdio":
        server.serve_stdio_forever()
        return 0

    httpd = create_streamable_http_mcp_server(
        server,
        host=args.host,
        port=args.port,
        allowed_hosts=args.allowed_host,
        allow_tunnel_hosts=args.allow_tunnel_hosts,
        allow_non_loopback=args.allow_non_loopback,
    )
    actual_host, actual_port = httpd.server_address[:2]
    sys.stderr.write(
        f"[tokspur-http-mcp] Streamable HTTP MCP listening on http://{actual_host}:{actual_port}/mcp "
        f"(cloud_redaction={cloud_redaction})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        runtime.bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

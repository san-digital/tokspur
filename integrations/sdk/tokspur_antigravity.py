# SPDX-License-Identifier: Apache-2.0
"""Google Antigravity Python SDK (`google-antigravity`) adapter for tokspur.

Connects `google.antigravity.Agent` (`LocalOpenAIAgentConfig`) to a local
`tokspur serve` instance (`http://127.0.0.1:18081/v1`) while handling tokspur's
mandatory `0600` local Bearer authentication and anti-CSRF `Origin` header rules
automatically.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any
import urllib.error
import urllib.request

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _ensure_loopback_no_proxy() -> None:
    for var in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(var, "")
        parts = [p.strip() for p in cur.split(",") if p.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in parts:
                parts.append(host)
                changed = True
        if changed:
            os.environ[var] = ",".join(parts)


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



def get_tokspur_api_key(
    model: str | None = None,
    state_root: str | None = None,
    tokspur_bin: str | None = None,
) -> str | None:
    """Resolve the local `0600` Bearer API key for tokspur without exposing it to logs."""
    env_key = os.environ.get("TOKSPUR_API_KEY", "").strip()
    if env_key:
        return env_key

    exe = tokspur_bin
    if not exe:
        for cand in (
            os.environ.get("TOKSPUR_BIN"),
            str(Path.home() / ".local" / "bin" / "tokspur"),
            shutil.which("tokspur"),
        ):
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                exe = cand
                break

    if exe:
        cmd = [exe]
        if model:
            cmd.extend(["--model", model])
        if state_root:
            cmd.extend(["--state-root", state_root])
        cmd.append("key")
        env = dict(os.environ)
        env["TOKSPUR_AUTO_UPDATE"] = "0"
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, env=env, check=False)
            if res.returncode == 0 and res.stdout.strip():
                first = res.stdout.strip().splitlines()[0].strip()
                if first and " " not in first:
                    return first
        except Exception:
            pass

    sr_base = Path(state_root) if state_root else (Path.home() / "Library/Application Support/tokspur/data")
    rel_candidates: list[Path] = []
    if model == "flash-next":
        rel_candidates.append(sr_base / ".tokspur-flash-next/state/api-key")
    elif model == "qwen4":
        rel_candidates.append(sr_base / ".tokspur-qwen4-35b/state/api-key")
    if sr_base.is_dir():
        for child in sorted(sr_base.glob(".tokspur*/state/api-key")):
            if child not in rel_candidates:
                rel_candidates.append(child)
    rel_candidates.extend([sr_base / ".tokspur/state/api-key", sr_base / "state/api-key"])
    for cand_path in rel_candidates:
        if cand_path.is_file():
            try:
                val = cand_path.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
    return None


def _read_http_request_body(headers: Any, rfile: Any, max_bytes: int = 32 * 1024 * 1024) -> bytes | None:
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
        return None
    length = int(str(raw_len).strip())
    if length < 0:
        raise ValueError(f"Negative Content-Length: {length}")
    if length > max_bytes:
        raise ValueError(f"Content-Length {length} exceeds {max_bytes} bytes limit")
    return rfile.read(length) if length > 0 else b""


class LocalBearerAuthBridge:
    """In-process loopback forwarder that injects `Authorization: Bearer <key>` for clients
    (such as unauthenticated `LocalOpenAIAgentConfig` harnesses) that omit auth headers.
    """

    def __init__(self, upstream_base_url: str, api_key: str) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.api_key = api_key
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if not self._httpd:
            raise RuntimeError("Bridge has not been started")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> str:
        if self._httpd is not None:
            return self.base_url

        upstream_root = self.upstream_base_url.removesuffix("/v1")
        api_key = self.api_key

        class _ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _forward(self, method: str) -> None:
                if self.headers.get("Origin") or not _is_loopback_host(self.headers.get("Host")):
                    err_403 = b'{"error":{"message":"Forbidden origin or non-loopback Host header","type":"permission_error"}}'
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_403)))
                    self.end_headers()
                    self.wfile.write(err_403)
                    return

                try:
                    body = _read_http_request_body(self.headers, self.rfile)
                except ValueError as exc:
                    import json as _json

                    status = 413 if "exceeds" in str(exc) else 400
                    err_raw = _json.dumps({"error": {"message": f"Invalid HTTP body: {exc}"}}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_raw)))
                    self.end_headers()
                    self.wfile.write(err_raw)
                    return
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "origin", "connection", "transfer-encoding", "content-length"):
                        continue
                    fwd_headers[k] = v
                if api_key and "authorization" not in {k.lower() for k in fwd_headers}:
                    fwd_headers["Authorization"] = f"Bearer {api_key}"

                target = f"{upstream_root}{self.path}"
                req = urllib.request.Request(target, data=body, headers=fwd_headers, method=method)
                try:
                    resp_ctx = _LOOPBACK_OPENER.open(req, timeout=300.0)
                except urllib.error.HTTPError as exc:
                    err_bytes = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return
                except urllib.error.URLError as exc:
                    import json as _json

                    err_payload = _json.dumps(
                        {
                            "error": {
                                "message": f"Cannot connect to tokspur server at {target} ({exc.reason}). Start `tokspur serve` first.",
                                "type": "server_error",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.end_headers()
                    self.wfile.write(err_payload)
                    return

                try:
                    with resp_ctx as resp:
                        ct = resp.headers.get("Content-Type", "application/json")
                        if "text/event-stream" in ct:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ct)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Transfer-Encoding", "chunked")
                            self.end_headers()
                            while True:
                                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.readline()
                                if not chunk:
                                    break
                                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        else:
                            data = resp.read()
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ct)
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="tokspur-auth-bridge", daemon=True)
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


_SHARED_BRIDGES: dict[tuple[str, str], LocalBearerAuthBridge] = {}
_BRIDGE_LOCK = threading.Lock()


def ensure_authenticated_base_url(
    base_url: str = "http://127.0.0.1:18081/v1",
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
) -> str:
    """Return an OpenAI-compatible loopback `base_url` with tokspur Bearer auth pre-wired."""
    _ensure_loopback_no_proxy()
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root)
    if not resolved_key:
        return base_url

    os.environ.setdefault("OPENAI_API_KEY", resolved_key)
    cache_key = (base_url.rstrip("/"), resolved_key)
    with _BRIDGE_LOCK:
        bridge = _SHARED_BRIDGES.get(cache_key)
        if bridge is None:
            bridge = LocalBearerAuthBridge(upstream_base_url=base_url, api_key=resolved_key)
            bridge.start()
            _SHARED_BRIDGES[cache_key] = bridge
        return bridge.base_url


def tokspur_mcp_server(
    *,
    name: str = "tokspur",
    use_plugin_server: bool = True,
    data_dir: str | None = None,
) -> Any:
    """Create a `google.antigravity.types.McpStdioServer` for tokspur MCP tools."""
    from google.antigravity import types as ag_types  # type: ignore[import-not-found]

    here = Path(__file__).resolve().parent.parent
    plugin_script = here / "bin" / "tokspur_ag_mcp.py"
    installed_script = Path.home() / ".gemini/config/plugins/tokspur/bin/tokspur_ag_mcp.py"

    if use_plugin_server and (plugin_script.is_file() or installed_script.is_file()):
        target_script = plugin_script if plugin_script.is_file() else installed_script
        eff_data = data_dir or str(Path.home() / ".gemini/antigravity/plugin_data/tokspur")
        return ag_types.McpStdioServer(
            name=name,
            command=os.environ.get("PYTHON", "python3"),
            args=[str(target_script), "--data-dir", eff_data],
            env={"PYTHONUNBUFFERED": "1", "TOKSPUR_AUTO_UPDATE": "0"},
        )

    tokspur_exe = shutil.which("tokspur") or str(Path.home() / ".local/bin/tokspur")
    return ag_types.McpStdioServer(
        name=name,
        command=tokspur_exe,
        args=["mcp"],
        env={"TOKSPUR_AUTO_UPDATE": "0"},
    )


def tokspur_agent_config(
    *,
    model: str = "tokspur",
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    use_auth_bridge: bool = True,
    include_tokspur_mcp: bool = False,
    **extra_kwargs: Any,
) -> Any:
    """Build a `google.antigravity.LocalOpenAIAgentConfig` pre-configured for local tokspur.

    Automatically resolves tokspur's `0600` Bearer key and wires an in-process
    loopback auth bridge because `LocalOpenAIAgentConfig` (`GemmaEndpoint`) does
    not send `Authorization: Bearer` headers natively.
    """
    try:
        from google.antigravity import LocalOpenAIAgentConfig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The Google Antigravity Python SDK (`google-antigravity`) is not installed in this Python "
            "environment. Install it with: pip install google-antigravity"
        ) from exc

    _ensure_loopback_no_proxy()
    target_url = (base_url or f"http://127.0.0.1:{port}/v1").rstrip("/")
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root)
    if resolved_key:
        os.environ.setdefault("OPENAI_API_KEY", resolved_key)

    sig = inspect.signature(LocalOpenAIAgentConfig)
    accepts_api_key = "api_key" in sig.parameters

    effective_url = target_url
    kwargs: dict[str, Any] = dict(extra_kwargs)
    kwargs["model"] = model

    if include_tokspur_mcp:
        mcp_list = list(kwargs.get("mcp_servers") or [])
        mcp_list.append(tokspur_mcp_server())
        kwargs["mcp_servers"] = mcp_list

    if resolved_key and accepts_api_key:
        kwargs["api_key"] = resolved_key
    elif resolved_key and use_auth_bridge:
        effective_url = ensure_authenticated_base_url(
            base_url=target_url,
            api_key=resolved_key,
            model_profile=model_profile,
            state_root=state_root,
        )

    kwargs["base_url"] = effective_url
    return LocalOpenAIAgentConfig(**kwargs)


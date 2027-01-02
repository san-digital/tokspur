# SPDX-License-Identifier: Apache-2.0
"""Anthropic Python SDK (`anthropic`) & Claude Agent SDK (`claude-agent-sdk`) adapters for tokspur.

Connects `anthropic.Anthropic`, `anthropic.AsyncAnthropic`, and `claude-agent-sdk`
directly to `tokspur-server`'s native signed-Rust `/v1/messages` endpoint on
`http://127.0.0.1:18081`, automatically resolving tokspur's `0600` Bearer key and
bypassing ambient `HTTP_PROXY` variables (`trust_env=False`).
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

from .tokspur_antigravity import get_tokspur_api_key


def _resolve_sdk_httpx(sdk_module: Any) -> Any | None:
    base_client = getattr(sdk_module, "_base_client", None)
    bundled = getattr(base_client, "httpx", None)
    if bundled is not None:
        return bundled
    for mod_name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            pass
    return None


def _ensure_loopback_no_proxy() -> None:
    for var in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(var, "")
        parts = [p.strip() for p in cur.split(",") if p.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
                changed = True
        if changed:
            os.environ[var] = ",".join(parts)


def tokspur_anthropic_client(
    *,
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    timeout: float = 300.0,
    **extra_kwargs: Any,
) -> Any:
    """Create a synchronous `anthropic.Anthropic` client pre-wired to local tokspur Metal."""
    try:
        import anthropic  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The Anthropic Python SDK (`anthropic`) is not installed. Install with: pip install anthropic"
        ) from exc

    _ensure_loopback_no_proxy()
    target_url = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root) or "tokspur-local"

    kwargs: dict[str, Any] = dict(extra_kwargs)
    if "http_client" not in kwargs:
        httpx_mod = _resolve_sdk_httpx(anthropic)
        if httpx_mod is not None and hasattr(httpx_mod, "Client"):
            kwargs["http_client"] = httpx_mod.Client(trust_env=False, timeout=timeout)

    return anthropic.Anthropic(
        base_url=target_url,
        auth_token=resolved_key,
        api_key=None,
        timeout=timeout,
        **kwargs,
    )


def tokspur_async_anthropic_client(
    *,
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    timeout: float = 300.0,
    **extra_kwargs: Any,
) -> Any:
    """Create an asynchronous `anthropic.AsyncAnthropic` client pre-wired to local tokspur Metal."""
    try:
        import anthropic  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The Anthropic Python SDK (`anthropic`) is not installed. Install with: pip install anthropic"
        ) from exc

    _ensure_loopback_no_proxy()
    target_url = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root) or "tokspur-local"

    kwargs: dict[str, Any] = dict(extra_kwargs)
    if "http_client" not in kwargs:
        httpx_mod = _resolve_sdk_httpx(anthropic)
        if httpx_mod is not None and hasattr(httpx_mod, "AsyncClient"):
            kwargs["http_client"] = httpx_mod.AsyncClient(trust_env=False, timeout=timeout)

    return anthropic.AsyncAnthropic(
        base_url=target_url,
        auth_token=resolved_key,
        api_key=None,
        timeout=timeout,
        **kwargs,
    )


def tokspur_claude_agent_options(
    *,
    port: int = 18081,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    include_tokspur_mcp: bool = True,
    **extra_kwargs: Any,
) -> Any:
    """Build `ClaudeAgentOptions` (or a compatible dict if `claude-agent-sdk` is not installed)
    routed 100% locally to tokspur Metal + tokspur MCP tools.
    """
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root) or "tokspur-local"
    here = Path(__file__).resolve().parent.parent
    mcp_script = here / "bin" / "tokspur_ag_mcp.py"
    if not mcp_script.is_file():
        mcp_script = Path.home() / ".gemini/config/plugins/tokspur/bin/tokspur_ag_mcp.py"

    env = dict(extra_kwargs.pop("env", None) or {})
    existing_np = [p.strip() for p in str(env.get("NO_PROXY") or os.environ.get("NO_PROXY") or "").split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing_np:
            existing_np.append(host)
    merged_np = ",".join(existing_np)
    env.update(
        {
            "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
            "ANTHROPIC_AUTH_TOKEN": resolved_key,
            "ANTHROPIC_MODEL": "tokspur",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "tokspur",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "tokspur",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "tokspur",
            "CLAUDE_CODE_SUBAGENT_MODEL": "tokspur",
            "NO_PROXY": merged_np,
            "no_proxy": merged_np,
        }
    )

    mcp_servers = dict(extra_kwargs.pop("mcp_servers", None) or {})
    if include_tokspur_mcp and mcp_script.is_file():
        mcp_servers["tokspur"] = {
            "command": os.environ.get("PYTHON", "python3"),
            "args": [str(mcp_script)],
            "env": {"PYTHONUNBUFFERED": "1", "TOKSPUR_AUTO_UPDATE": "0"},
        }

    payload = {
        "model": "tokspur",
        "env": env,
        "mcp_servers": mcp_servers,
        **extra_kwargs,
    }
    try:
        from claude_agent_sdk import ClaudeAgentOptions  # type: ignore[import-not-found]

        return ClaudeAgentOptions(**payload)
    except ImportError:
        return payload

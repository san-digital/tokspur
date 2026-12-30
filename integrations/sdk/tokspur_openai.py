# SPDX-License-Identifier: Apache-2.0
"""OpenAI Python SDK (`openai`) & OpenAI Agents SDK (`openai-agents`) adapters for tokspur.

Connects `openai.OpenAI`, `openai.AsyncOpenAI` (supporting both Chat Completions
`/v1/chat/completions` and Responses API `/v1/responses`), and `openai-agents`
(`OpenAIResponsesModel`, `OpenAIChatCompletionsModel`, `MCPServerStdio`) directly
to local Apple Silicon Metal on `http://127.0.0.1:18081/v1` with automatic `0600`
Bearer authentication and `HTTP_PROXY` bypass (`trust_env=False`).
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


def tokspur_openai_client(
    *,
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    timeout: float = 300.0,
    **extra_kwargs: Any,
) -> Any:
    """Create a synchronous `openai.OpenAI` client pre-wired to local tokspur Metal."""
    try:
        import openai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The OpenAI Python SDK (`openai`) is not installed. Install with: pip install openai"
        ) from exc

    _ensure_loopback_no_proxy()
    target_url = (base_url or f"http://127.0.0.1:{port}/v1").rstrip("/")
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root) or "tokspur-local"

    kwargs: dict[str, Any] = dict(extra_kwargs)
    if "http_client" not in kwargs:
        httpx_mod = _resolve_sdk_httpx(openai)
        if httpx_mod is not None and hasattr(httpx_mod, "Client"):
            kwargs["http_client"] = httpx_mod.Client(trust_env=False, timeout=timeout)

    return openai.OpenAI(
        base_url=target_url,
        api_key=resolved_key,
        timeout=timeout,
        **kwargs,
    )


def tokspur_async_openai_client(
    *,
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    timeout: float = 300.0,
    **extra_kwargs: Any,
) -> Any:
    """Create an asynchronous `openai.AsyncOpenAI` client pre-wired to local tokspur Metal."""
    try:
        import openai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The OpenAI Python SDK (`openai`) is not installed. Install with: pip install openai"
        ) from exc

    _ensure_loopback_no_proxy()
    target_url = (base_url or f"http://127.0.0.1:{port}/v1").rstrip("/")
    resolved_key = api_key or get_tokspur_api_key(model=model_profile, state_root=state_root) or "tokspur-local"

    kwargs: dict[str, Any] = dict(extra_kwargs)
    if "http_client" not in kwargs:
        httpx_mod = _resolve_sdk_httpx(openai)
        if httpx_mod is not None and hasattr(httpx_mod, "AsyncClient"):
            kwargs["http_client"] = httpx_mod.AsyncClient(trust_env=False, timeout=timeout)

    return openai.AsyncOpenAI(
        base_url=target_url,
        api_key=resolved_key,
        timeout=timeout,
        **kwargs,
    )


def tokspur_openai_agents_model(
    *,
    model: str = "tokspur",
    port: int = 18081,
    base_url: str | None = None,
    api_key: str | None = None,
    model_profile: str | None = None,
    state_root: str | None = None,
    use_responses: bool = True,
) -> Any:
    """Create an `openai-agents` `Model` (`OpenAIResponsesModel` or `OpenAIChatCompletionsModel`)
    backed by local tokspur Metal without polluting global OpenAI tracing/keys.
    """
    try:
        from agents import (  # type: ignore[import-not-found]
            OpenAIChatCompletionsModel,
            OpenAIResponsesModel,
            set_tracing_disabled,
        )
    except ImportError as exc:
        raise ImportError(
            "The OpenAI Agents SDK (`openai-agents`) is not installed. Install with: pip install openai-agents"
        ) from exc

    # Disable cloud trace upload by default to honor tokspur's zero-egress privacy model.
    set_tracing_disabled(True)
    async_client = tokspur_async_openai_client(
        port=port,
        base_url=base_url,
        api_key=api_key,
        model_profile=model_profile,
        state_root=state_root,
    )
    if use_responses:
        return OpenAIResponsesModel(model=model, openai_client=async_client)
    return OpenAIChatCompletionsModel(model=model, openai_client=async_client)


def tokspur_openai_mcp_server(*, name: str = "tokspur", data_dir: str | None = None) -> Any:
    """Create an `openai-agents` `MCPServerStdio` attached to tokspur's local MCP server."""
    try:
        from agents.mcp import MCPServerStdio  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The OpenAI Agents SDK (`openai-agents`) is not installed. Install with: pip install openai-agents"
        ) from exc

    here = Path(__file__).resolve().parent.parent
    mcp_script = here / "bin" / "tokspur_ag_mcp.py"
    if not mcp_script.is_file():
        mcp_script = Path.home() / ".gemini/config/plugins/tokspur/bin/tokspur_ag_mcp.py"

    args = [str(mcp_script)]
    if data_dir:
        args.extend(["--data-dir", data_dir])

    return MCPServerStdio(
        name=name,
        params={
            "command": os.environ.get("PYTHON", "python3"),
            "args": args,
            "env": {"PYTHONUNBUFFERED": "1", "TOKSPUR_AUTO_UPDATE": "0"},
        },
    )

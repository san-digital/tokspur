#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Non-destructive multi-host installer for tokspur across:
  1. Google Antigravity (`~/.gemini/config/plugins/tokspur`)
  2. Anthropic Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json` + `.mcpb`)
  3. Anthropic Claude Code (`~/.claude/skills/tokspur` + user-scoped MCP registration)
  4. OpenAI ChatGPT Desktop / Codex (`~/.codex/config.toml`, `~/.codex/skills/tokspur`, `~/.agents/skills/tokspur`)
  5. Cursor (`~/.cursor/mcp.json`, `~/.cursor/skills/tokspur`, `~/.cursor/agents/tokspur-reviewer.md`)
  6. Visual Studio Code (`~/Library/Application Support/Code/User/mcp.json` + `dist/tokspur-vscode.vsix`)
  7. Windsurf (`~/.codeium/windsurf/mcp_config.json`)
  8. Zed (`~/.config/zed/settings.json` context server & local Metal OpenAI-compatible provider)
  9. OpenCode (`~/.config/opencode/opencode.json`) & Google Gemini CLI (`~/.gemini/settings.json`)
 10. Local CLI Launchers (`~/.local/bin/tokspur-{agy,claude,codex,aider,gemini,opencode,chatgpt-connector}`)

Validates all JSON and TOML writes (`tomllib.loads`) before atomic replacement and
creates `.tokspur.bak` backups prior to modifying pre-existing user configuration files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

BEGIN_MARK = "# >>> tokspur-managed >>>"
END_MARK = "# <<< tokspur-managed <<<"

LAUNCHERS = (
    "tokspur-agy",
    "tokspur-claude",
    "tokspur-codex",
    "tokspur-aider",
    "tokspur-gemini",
    "tokspur-opencode",
    "tokspur-chatgpt-connector",
    "tokspur-profile",
)


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )


def _write_atomic(target: Path, text: str, backup_once: bool = True, mode: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    preserved_mode = mode
    if target.is_file():
        if preserved_mode is None:
            try:
                preserved_mode = target.stat().st_mode & 0o777
            except OSError:
                preserved_mode = None
        if backup_once:
            bak = target.with_name(target.name + ".tokspur.bak")
            if not bak.exists():
                shutil.copy2(target, bak)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    if preserved_mode is not None:
        try:
            os.chmod(tmp, preserved_mode)
        except OSError:
            pass
    tmp.replace(target)


def _stdio_mcp_entry(mcp_script: Path, include_type: bool = False) -> dict:
    entry: dict = {
        "command": "python3",
        "args": [str(mcp_script)],
        "env": {
            "PYTHONUNBUFFERED": "1",
            "TOKSPUR_AUTO_UPDATE": "0",
        },
    }
    if include_type:
        entry = {"type": "stdio", **entry}
    return entry


def install_antigravity_and_core_bundle(repo_root: Path, home: Path) -> Path:
    ag_dir = Path(os.environ.get("ANTIGRAVITY_PLUGINS_DIR", str(home / ".gemini/config/plugins"))) / "tokspur"
    ag_dir.mkdir(parents=True, exist_ok=True)

    synced_folders = (
        "assets",
        "bin",
        "sdk",
        "skills",
        "agents",
        "rules",
        "commands",
        "configs",
        "extensions",
        ".claude-plugin",
        ".cursor-plugin",
        ".codex-plugin",
    )
    synced_files = ("plugin.json", "mcp_config.json", ".mcp.json", "server.json", "LICENSE", "README.md")

    # Guard against running install_hosts.py directly inside ~/.gemini/config/plugins/tokspur
    if repo_root.resolve() != ag_dir.resolve():
        for sub in (*synced_folders, "ui", "dist"):
            target_sub = ag_dir / sub
            if target_sub.is_symlink() or target_sub.is_file():
                target_sub.unlink()
            elif target_sub.exists():
                shutil.rmtree(target_sub)

        for fname in synced_files:
            src_f = repo_root / fname
            dst_f = ag_dir / fname
            if src_f.is_file():
                if dst_f.is_symlink():
                    dst_f.unlink()
                shutil.copy2(src_f, dst_f)

        for folder in synced_folders:
            src_d = repo_root / folder
            if src_d.is_dir():
                _copy_tree_clean(src_d, ag_dir / folder)

        (ag_dir / "ui" / "dist").mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / "ui" / "dist" / "app.html", ag_dir / "ui" / "dist" / "app.html")

        for artifact_name in ("tokspur.mcpb", "tokspur-vscode.vsix"):
            art = repo_root / "dist" / artifact_name
            if art.is_file():
                (ag_dir / "dist").mkdir(parents=True, exist_ok=True)
                shutil.copy2(art, ag_dir / "dist" / artifact_name)

    for exe in (ag_dir / "bin").iterdir():
        if exe.is_file():
            os.chmod(exe, 0o755)

    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    for launcher in LAUNCHERS:
        src_exe = ag_dir / "bin" / launcher
        link_path = local_bin / launcher
        if src_exe.is_file():
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(src_exe)

    return ag_dir


def _merge_mcp_servers_json(cfg_path: Path, mcp_script: Path, top_key: str = "mcpServers", include_type: bool = False, default_mode: int | None = None) -> Path:
    existing: dict = {}
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding="utf-8").strip()
        if raw:
            existing = json.loads(raw)

    servers = existing.get(top_key)
    if not isinstance(servers, dict):
        servers = {}
        existing[top_key] = servers

    servers["tokspur"] = _stdio_mcp_entry(mcp_script, include_type=include_type)
    serialized = json.dumps(existing, indent=2) + "\n"
    json.loads(serialized)
    _write_atomic(cfg_path, serialized, mode=default_mode)
    return cfg_path


def install_claude_desktop(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    cfg_path = config_override or (home / "Library/Application Support/Claude/claude_desktop_config.json")
    return _merge_mcp_servers_json(cfg_path, mcp_script, top_key="mcpServers")


def install_claude_code(repo_root: Path, mcp_script: Path, home: Path, register_cli_mcp: bool = True) -> Path:
    claude_skill_dir = home / ".claude" / "skills" / "tokspur"
    _copy_tree_clean(repo_root / "skills" / "tokspur", claude_skill_dir)

    claude_agents_dir = home / ".claude" / "agents"
    claude_agents_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "agents" / "tokspur-reviewer.md", claude_agents_dir / "tokspur-reviewer.md")

    claude_cmds_dir = home / ".claude" / "commands"
    claude_cmds_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "commands" / "tokspur.md", claude_cmds_dir / "tokspur.md")

    if register_cli_mcp:
        claude_bin = shutil.which("claude") or str(home / ".local/bin/claude")
        if Path(claude_bin).is_file() and os.access(claude_bin, os.X_OK):
            spec_json = json.dumps(_stdio_mcp_entry(mcp_script, include_type=True))
            subprocess.run([claude_bin, "mcp", "remove", "--scope", "user", "tokspur"], capture_output=True, check=False)
            subprocess.run([claude_bin, "mcp", "add-json", "--scope", "user", "tokspur", spec_json], capture_output=True, check=False)
    return claude_skill_dir


def merge_codex_toml_text(existing_toml: str, mcp_script: Path) -> str:
    """Idempotently inject or update the tokspur managed block in Codex `config.toml`."""
    pattern = re.compile(
        rf"\n?{re.escape(BEGIN_MARK)}.*?{re.escape(END_MARK)}\n?",
        flags=re.DOTALL,
    )
    cleaned = pattern.sub("\n", existing_toml).rstrip()

    escaped_script = str(mcp_script).replace("\\", "\\\\").replace('"', '\\"')
    block = (
        f"{BEGIN_MARK}\n"
        f"[mcp_servers.tokspur]\n"
        f'command = "python3"\n'
        f'args = ["{escaped_script}"]\n'
        f"startup_timeout_sec = 30\n\n"
        f"[mcp_servers.tokspur.env]\n"
        f'PYTHONUNBUFFERED = "1"\n'
        f'TOKSPUR_AUTO_UPDATE = "0"\n\n'
        f"[model_providers.tokspur-local]\n"
        f'name = "tokspur Local Metal"\n'
        f'base_url = "http://127.0.0.1:18081/v1"\n'
        f'wire_api = "responses"\n'
        f'env_key = "TOKSPUR_API_KEY"\n\n'
        f"[profiles.tokspur]\n"
        f'model = "tokspur"\n'
        f'model_provider = "tokspur-local"\n'
        f"{END_MARK}\n"
    )

    merged = (cleaned + "\n\n" + block) if cleaned else block
    parsed = tomllib.loads(merged)
    assert "tokspur" in parsed.get("mcp_servers", {}), "TOML merge missing mcp_servers.tokspur"
    assert "tokspur" in parsed.get("profiles", {}), "TOML merge missing profiles.tokspur"
    return merged


def install_codex_and_agents(repo_root: Path, mcp_script: Path, home: Path, codex_cfg_override: Path | None = None) -> Path:
    codex_cfg = codex_cfg_override or (home / ".codex" / "config.toml")
    existing_text = codex_cfg.read_text(encoding="utf-8") if codex_cfg.is_file() else ""
    merged_text = merge_codex_toml_text(existing_text, mcp_script=mcp_script)
    _write_atomic(codex_cfg, merged_text)

    for skill_root in (home / ".codex" / "skills" / "tokspur", home / ".agents" / "skills" / "tokspur"):
        _copy_tree_clean(repo_root / "skills" / "tokspur", skill_root)
    return codex_cfg


def install_cursor(repo_root: Path, mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    cfg_path = config_override or (home / ".cursor" / "mcp.json")
    _merge_mcp_servers_json(cfg_path, mcp_script, top_key="mcpServers", default_mode=0o600)
    if (repo_root / "skills" / "tokspur").is_dir():
        _copy_tree_clean(repo_root / "skills" / "tokspur", home / ".cursor" / "skills" / "tokspur")
    if (repo_root / "agents" / "tokspur-reviewer.md").is_file():
        cursor_agents = home / ".cursor" / "agents"
        cursor_agents.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / "agents" / "tokspur-reviewer.md", cursor_agents / "tokspur-reviewer.md")
    return cfg_path


def install_vscode(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    # VS Code 1.99+ user MCP configuration uses top-level `"servers"` (preserving `"inputs"`).
    cfg_path = config_override or (home / "Library/Application Support/Code/User/mcp.json")
    return _merge_mcp_servers_json(cfg_path, mcp_script, top_key="servers", include_type=True)


def install_windsurf(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    cfg_path = config_override or (home / ".codeium/windsurf/mcp_config.json")
    return _merge_mcp_servers_json(cfg_path, mcp_script, top_key="mcpServers")


def install_zed(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path | None:
    cfg_path = config_override or (home / ".config/zed/settings.json")
    existing: dict = {}
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding="utf-8").strip()
        if raw:
            try:
                existing = json.loads(raw)
            except json.JSONDecodeError:
                # Preserve complex user JSONC files untouched rather than stripping comments.
                return None

    ctx_servers = existing.get("context_servers")
    if not isinstance(ctx_servers, dict):
        ctx_servers = {}
        existing["context_servers"] = ctx_servers
    ctx_servers["tokspur"] = {
        "source": "custom",
        "command": "python3",
        "args": [str(mcp_script)],
        "env": {"PYTHONUNBUFFERED": "1", "TOKSPUR_AUTO_UPDATE": "0"},
    }

    lm = existing.get("language_models")
    if not isinstance(lm, dict):
        lm = {}
        existing["language_models"] = lm
    oai = lm.get("openai_compatible")
    if not isinstance(oai, dict):
        oai = {}
        lm["openai_compatible"] = oai
    oai["tokspur"] = {
        "api_url": "http://127.0.0.1:18081/v1",
        "available_models": [
            {
                "name": "tokspur",
                "display_name": "tokspur (Apple Silicon Metal)",
                "max_tokens": 65536,
                "max_output_tokens": 16384,
                "capabilities": {
                    "tools": True,
                    "images": False,
                    "parallel_tool_calls": True,
                    "prompt_cache_key": False,
                },
            }
        ],
    }

    serialized = json.dumps(existing, indent=2) + "\n"
    json.loads(serialized)
    _write_atomic(cfg_path, serialized)
    return cfg_path


def install_opencode(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    cfg_path = config_override or (home / ".config/opencode/opencode.json")
    existing: dict = {}
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding="utf-8").strip()
        if raw:
            existing = json.loads(raw)

    existing.setdefault("$schema", "https://opencode.ai/config.json")
    providers = existing.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        existing["provider"] = providers
    providers["tokspur"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "tokspur Local Metal",
        "options": {
            "baseURL": "http://127.0.0.1:18081/v1",
            "apiKey": "{env:TOKSPUR_API_KEY}",
        },
        "models": {
            "tokspur": {
                "name": "tokspur (Apple Silicon Metal)",
                "limit": {"context": 65536, "output": 16384},
            }
        },
    }

    mcp_map = existing.get("mcp")
    if not isinstance(mcp_map, dict):
        mcp_map = {}
        existing["mcp"] = mcp_map
    mcp_map["tokspur"] = {
        "type": "local",
        "command": ["python3", str(mcp_script)],
        "enabled": True,
        "environment": {"PYTHONUNBUFFERED": "1", "TOKSPUR_AUTO_UPDATE": "0"},
    }

    serialized = json.dumps(existing, indent=2) + "\n"
    json.loads(serialized)
    _write_atomic(cfg_path, serialized)
    return cfg_path


def install_gemini_cli(mcp_script: Path, home: Path, config_override: Path | None = None) -> Path:
    # Note: `~/.gemini/settings.json` is standalone Gemini CLI; NEVER touch `~/.gemini/config/config.json`.
    cfg_path = config_override or (home / ".gemini/settings.json")
    return _merge_mcp_servers_json(cfg_path, mcp_script, top_key="mcpServers")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install tokspur across Antigravity, Claude, ChatGPT/Codex, Cursor, VS Code, Windsurf, Zed, OpenCode, and Gemini CLI"
    )
    parser.add_argument(
        "--target",
        choices=[
            "all",
            "antigravity",
            "claude",
            "codex",
            "cursor",
            "vscode",
            "windsurf",
            "zed",
            "opencode",
            "gemini-cli",
        ],
        default="all",
        help="Target host environment(s) to configure (default: all detected hosts)",
    )
    parser.add_argument("--home", default=str(Path.home()), help="Home directory override (for isolated testing)")
    parser.add_argument("--skip-claude-cli", action="store_true", help="Skip `claude mcp add-json` subprocess")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    home = Path(args.home).expanduser().resolve()

    if not (repo_root / "ui" / "dist" / "app.html").is_file():
        sys.stderr.write('tokspur: ui/dist/app.html missing; run "npm run build:ui" first.\n')
        return 1

    steps_done: list[str] = []
    ag_dir = install_antigravity_and_core_bundle(repo_root, home)
    mcp_script = ag_dir / "bin" / "tokspur_ag_mcp.py"
    steps_done.append(f"Installed core plugin bundle & 7 CLI launchers -> {ag_dir}")

    if args.target in ("all", "claude"):
        cd_cfg = install_claude_desktop(mcp_script, home)
        cc_dir = install_claude_code(repo_root, mcp_script, home, register_cli_mcp=not args.skip_claude_cli)
        steps_done.append(f"Configured Claude Desktop MCP -> {cd_cfg}")
        steps_done.append(f"Configured Claude Code skill, agent & user MCP -> {cc_dir}")

    if args.target in ("all", "codex"):
        cx_cfg = install_codex_and_agents(repo_root, mcp_script, home)
        steps_done.append(f"Configured ChatGPT Desktop / Codex MCP, profile & skills -> {cx_cfg}")

    has_cursor = (home / ".cursor").is_dir() or Path("/Applications/Cursor.app").is_dir()
    if args.target == "cursor" or (args.target == "all" and has_cursor):
        cur_cfg = install_cursor(repo_root, mcp_script, home)
        steps_done.append(f"Configured Cursor MCP, skill & reviewer agent -> {cur_cfg}")

    has_vscode = (
        (home / "Library/Application Support/Code/User").is_dir()
        or (home / ".vscode").is_dir()
        or Path("/Applications/Visual Studio Code.app").is_dir()
    )
    if args.target == "vscode" or (args.target == "all" and has_vscode):
        vs_cfg = install_vscode(mcp_script, home)
        steps_done.append(f"Configured VS Code / GitHub Copilot user MCP -> {vs_cfg}")

    has_windsurf = (home / ".codeium/windsurf").is_dir() or Path("/Applications/Windsurf.app").is_dir()
    if args.target == "windsurf" or (args.target == "all" and has_windsurf):
        ws_cfg = install_windsurf(mcp_script, home)
        steps_done.append(f"Configured Windsurf MCP -> {ws_cfg}")

    has_zed = (home / ".config/zed").is_dir() or Path("/Applications/Zed.app").is_dir()
    if args.target == "zed" or (args.target == "all" and has_zed):
        zed_cfg = install_zed(mcp_script, home)
        if zed_cfg:
            steps_done.append(f"Configured Zed context server & local Metal provider -> {zed_cfg}")

    has_opencode = (home / ".config/opencode").is_dir() or shutil.which("opencode") is not None
    if args.target == "opencode" or (args.target == "all" and has_opencode):
        oc_cfg = install_opencode(mcp_script, home)
        steps_done.append(f"Configured OpenCode provider & MCP -> {oc_cfg}")

    has_gemini_cli = (home / ".gemini/settings.json").is_file() or shutil.which("gemini") is not None
    if args.target == "gemini-cli" or (args.target == "all" and has_gemini_cli):
        gm_cfg = install_gemini_cli(mcp_script, home)
        steps_done.append(f"Configured Google Gemini CLI MCP -> {gm_cfg}")

    for idx, msg in enumerate(steps_done, start=1):
        print(f"[{idx}/{len(steps_done)}] {msg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

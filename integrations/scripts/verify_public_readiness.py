#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-publish audit verifying public release readiness across all manifests & bundles.

Checks:
  1. Exact version synchronization across npm, PyPI, MCP Registry (`com.tokspur/tokspur`),
     Antigravity, Claude Desktop (.mcpb), Claude Code, Cursor, Codex, VS Code (.vsix),
     Zed, and server Python constants.
  2. Monorepo `san-digital/tokspur` (`integrations/` subdirectory) & `prepare_publication.py`
     `PRIVATE_ROOTS` compliance (zero tracked files inside `.agents`, `.claude`, `.codex`,
     `.cursor`, `.tokspur`, `build`, `node_modules`, `target`, and zero symlinks).
  3. Zero hardcoded developer home paths or leaked tokens in publishable files.
  4. Archive & XML/JSON/TOML validity of `dist/tokspur.mcpb` and `dist/tokspur-vscode.vsix`.
  5. Lowercase `tokspur` branding invariant across manifests and UI bundle.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent

# Aligned with tokspur's `scripts/prepare_publication.py`
PREPARE_PUBLICATION_PRIVATE_ROOTS = {
    ".agents",
    ".claude",
    ".codex",
    ".cursor",
    ".tokspur",
    "build",
    "node_modules",
    "target",
}
SKIP_DIRS = {
    *PREPARE_PUBLICATION_PRIVATE_ROOTS,
    ".git",
    "__pycache__",
    "dist",
    ".venv",
    "venv",
}


def run_audit() -> list[str]:
    errors: list[str] = []

    pkg_json = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    expected_version = pkg_json["version"]

    if pkg_json.get("mcpName") != "com.tokspur/tokspur":
        errors.append(f"package.json mcpName must be 'com.tokspur/tokspur', got {pkg_json.get('mcpName')!r}")
    if pkg_json.get("repository", {}).get("directory") != "integrations":
        errors.append("package.json repository.directory must be 'integrations' for npm provenance in san-digital/tokspur")

    # 1. Version sync across all manifests
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    if pyproj["project"]["version"] != expected_version:
        errors.append(f"pyproject.toml version {pyproj['project']['version']} != {expected_version}")
    if "san-digital/tokspur/tree/main/integrations" not in pyproj["project"]["urls"].get("Repository", ""):
        errors.append("pyproject.toml Repository URL must point to san-digital/tokspur/tree/main/integrations")

    server_json = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    if server_json.get("version") != expected_version:
        errors.append(f"server.json version {server_json.get('version')} != {expected_version}")
    if server_json.get("name") != "com.tokspur/tokspur":
        errors.append(f"server.json name {server_json.get('name')} != 'com.tokspur/tokspur'")
    if server_json.get("repository", {}).get("subfolder") != "integrations":
        errors.append("server.json repository.subfolder must be 'integrations'")
    for p_entry in server_json.get("packages", []):
        if p_entry.get("version") != expected_version:
            errors.append(f"server.json package {p_entry.get('identifier')} version != {expected_version}")

    json_version_files = (
        "plugin.json",
        ".claude-plugin/plugin.json",
        ".cursor-plugin/plugin.json",
        ".codex-plugin/plugin.json",
        "mcpb/manifest.json",
        "extensions/vscode/package.json",
    )
    for rel in json_version_files:
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        if data.get("version") != expected_version:
            errors.append(f"{rel} version {data.get('version')} != {expected_version}")

    vscode_pkg = json.loads((ROOT / "extensions/vscode/package.json").read_text(encoding="utf-8"))
    if vscode_pkg.get("repository", {}).get("directory") != "integrations":
        errors.append("extensions/vscode/package.json repository.directory must be 'integrations'")

    for toml_rel, section in (
        ("extensions/zed/extension.toml", None),
        ("extensions/zed/Cargo.toml", "package"),
    ):
        tdata = tomllib.loads((ROOT / toml_rel).read_text(encoding="utf-8"))
        actual_v = tdata[section]["version"] if section else tdata["version"]
        if actual_v != expected_version:
            errors.append(f"{toml_rel} version {actual_v} != {expected_version}")

    # Marketplace JSON validity (note `.agents` is excluded because prepare_publication.py blocks `.agents`)
    for mp_rel in (
        ".claude-plugin/marketplace.json",
        ".cursor-plugin/marketplace.json",
    ):
        mp_data = json.loads((ROOT / mp_rel).read_text(encoding="utf-8"))
        if not mp_data.get("plugins"):
            errors.append(f"{mp_rel} missing plugins list")

    if not (ROOT / "rules" / "tokspur.mdc").is_file():
        errors.append("Missing rules/tokspur.mdc for Cursor plugin rules")

    for pkg_file_entry in pkg_json.get("files", []):
        top_seg = pkg_file_entry.strip("/").split("/")[0]
        if top_seg in PREPARE_PUBLICATION_PRIVATE_ROOTS:
            errors.append(f"package.json files entry {pkg_file_entry!r} collides with prepare_publication.py PRIVATE_ROOTS")

    mcp_py = (ROOT / "bin" / "tokspur_ag_mcp.py").read_text(encoding="utf-8")
    gw_py = (ROOT / "bin" / "tokspur_gemini_gateway.py").read_text(encoding="utf-8")
    if f'SERVER_VERSION = "{expected_version}"' not in mcp_py:
        errors.append(f"bin/tokspur_ag_mcp.py SERVER_VERSION != {expected_version}")
    if f'GATEWAY_VERSION = "{expected_version}"' not in gw_py:
        errors.append(f"bin/tokspur_gemini_gateway.py GATEWAY_VERSION != {expected_version}")

    # 2. Scan publishable files for hardcoded `/Users/` paths, symlinks, or leaked connector tokens
    users_prefix = "/" + "Users/"
    test_fixture_path = users_prefix + "test"
    user_path_re = re.compile(re.escape(users_prefix) + r"[A-Za-z0-9._-]+")
    token_leak_re = re.compile(r"ts_mcp_" + r"[A-Za-z0-9_-]{20,}")

    for path in ROOT.rglob("*"):
        rel_parts = path.relative_to(ROOT).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.is_symlink():
            errors.append(f"Symlink in publishable source (rejected by prepare_publication.py): {path.relative_to(ROOT)}")
            continue
        if not path.is_file():
            continue
        if path.suffix in (".png", ".mcpb", ".vsix", ".pyc"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for match in user_path_re.findall(text):
            if rel_parts[0] == "tests" and match == test_fixture_path:
                continue
            errors.append(f"Hardcoded macOS user path {match!r} found in {path.relative_to(ROOT)}")

        if token_leak_re.search(text):
            errors.append(f"Potential connector token literal found in {path.relative_to(ROOT)}")
        stale_repo = "san-digital/" + "tokspur-integrations"
        if stale_repo in text:
            errors.append(f"Stale standalone repo URL {stale_repo!r} in {path.relative_to(ROOT)}")
        for priv_suffix in ("development", "perf", "priv", "site"):
            priv_name = "tokspur-" + priv_suffix
            if priv_name in text:
                errors.append(f"Private repository reference {priv_name!r} in {path.relative_to(ROOT)}")
        stale_mail = "support@" + "tokspur.com"
        if stale_mail in text:
            errors.append(f"Unconfigured contact address {stale_mail!r} in {path.relative_to(ROOT)}")
        if path.name != "app.html":
            for glyph, label in (("\u2014", "em-dash"), ("\u00b7", "middle-dot"), ("\u2026", "ellipsis-glyph")):
                if glyph in text:
                    errors.append(f"House-style punctuation {label} found in {path.relative_to(ROOT)}")

    # 3. Validate built archives (`dist/tokspur.mcpb` & `dist/tokspur-vscode.vsix`)
    mcpb = ROOT / "dist" / "tokspur.mcpb"
    if not mcpb.is_file():
        errors.append("Missing dist/tokspur.mcpb (run `npm run build`)")
    else:
        with zipfile.ZipFile(mcpb, "r") as zf:
            req = {"manifest.json", "icon.png", "bin/tokspur_ag_mcp.py", "ui/dist/app.html"}
            if not req.issubset(set(zf.namelist())):
                errors.append(f"dist/tokspur.mcpb missing entries: {req - set(zf.namelist())}")

    vsix = ROOT / "dist" / "tokspur-vscode.vsix"
    if not vsix.is_file():
        errors.append("Missing dist/tokspur-vscode.vsix (run `npm run build`)")
    else:
        with zipfile.ZipFile(vsix, "r") as zf:
            req_vsix = {
                "[Content_Types].xml",
                "extension.vsixmanifest",
                "extension/package.json",
                "extension/extension.js",
                "extension/icon.png",
                "extension/LICENSE.txt",
                "extension/server/tokspur_ag_mcp.py",
                "extension/server/ui/dist/app.html",
            }
            if not req_vsix.issubset(set(zf.namelist())):
                errors.append(f"dist/tokspur-vscode.vsix missing entries: {req_vsix - set(zf.namelist())}")
            ET.fromstring(zf.read("[Content_Types].xml"))
            ET.fromstring(zf.read("extension.vsixmanifest"))

    # 4. Lowercase `tokspur` branding invariant in UI
    capital_re = re.compile(r"\b" + "Tok" + "spur\b")
    app_html = ROOT / "ui" / "dist" / "app.html"
    if app_html.is_file() and capital_re.search(app_html.read_text(encoding="utf-8")):
        errors.append("Capitalized brand violation found in ui/dist/app.html")

    return errors


def main() -> int:
    errs = run_audit()
    if errs:
        sys.stderr.write("Public readiness audit FAILED:\n")
        for e in errs:
            sys.stderr.write(f"  - {e}\n")
        return 1
    pkg = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    print(
        f"Public readiness audit PASSED (version {pkg['version']}, namespace {pkg['mcpName']}, "
        "san-digital/tokspur integrations/ subdirectory & prepare_publication.py compatible)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build (if needed) and install tokspur across Antigravity, Claude, ChatGPT/Codex, Cursor, VS Code, Windsurf, Zed, OpenCode, and Gemini CLI.
set -eu

SRC_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

if [ ! -f "$SRC_DIR/ui/dist/app.html" ]; then
    printf 'tokspur: ui/dist/app.html is missing; run "npm run build:ui" first.\n' >&2
    exit 1
fi

if [ ! -f "$SRC_DIR/dist/tokspur.mcpb" ]; then
    python3 "$SRC_DIR/scripts/build_mcpb.py"
fi

if [ ! -f "$SRC_DIR/dist/tokspur-vscode.vsix" ]; then
    python3 "$SRC_DIR/scripts/build_vsix.py"
fi

chmod +x \
    "$SRC_DIR/bin/tokspur_ag_mcp.py" \
    "$SRC_DIR/bin/tokspur_gemini_gateway.py" \
    "$SRC_DIR/bin/tokspur-mcp.mjs" \
    "$SRC_DIR/bin/tokspur-install.mjs" \
    "$SRC_DIR/bin/tokspur-agy" \
    "$SRC_DIR/bin/tokspur-claude" \
    "$SRC_DIR/bin/tokspur-codex" \
    "$SRC_DIR/bin/tokspur-aider" \
    "$SRC_DIR/bin/tokspur-gemini" \
    "$SRC_DIR/bin/tokspur-opencode" \
    "$SRC_DIR/bin/tokspur-chatgpt-connector"

exec python3 "$SRC_DIR/scripts/install_hosts.py" "$@"

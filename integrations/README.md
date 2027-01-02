# Client integrations for tokspur

Connect [tokspur](https://tokspur.com) on Apple silicon to desktop editors, coding agents, Model Context Protocol (MCP) hosts and Python applications. All model requests and contract checks run over `127.0.0.1` unless you explicitly start an external tunnel.

<!-- mcp-name: com.tokspur/tokspur -->

## Install

To add the local `stdio` MCP server to an existing client (`mcp.json`, VS Code, Claude Desktop, Grok Build, Windsurf, Cline, Kilo Code or Zed), point the client at `@tokspur/mcp`:

```json
{
  "mcpServers": {
    "tokspur": {
      "command": "npx",
      "args": ["-y", "@tokspur/mcp"]
    }
  }
}
```

Or run the Python package without external Python dependencies:

```sh
uvx tokspur-mcp
uvx --from tokspur-mcp tokspur-install
```

From a local checkout of `tokspur`, build the bundles and register installed editors and terminal agents on your Mac:

```sh
cd integrations
npm install
npm run build
./install.sh
```

## Supported clients

| Client | Files | Connection |
| :--- | :--- | :--- |
| Google Antigravity | `plugin.json`, `mcp_config.json`, `tokspur-agy`, `sdk.tokspur_antigravity` | `stdio` MCP (`tokspur_mcp`), side-pane and full-view `tokspur` panel (`SEP-1865`), local Gemini `/v1beta` gateway on `127.0.0.1:18082` |
| Claude Desktop | `dist/tokspur.mcpb`, `claude_desktop_config.json` | `.mcpb` desktop extension (`manifest_version: "0.3"`), `stdio` MCP and inline `tokspur` panel (`SEP-1865`) |
| Claude Code | `.claude-plugin/`, `.mcp.json`, `tokspur-claude`, `sdk.tokspur_claude` | Anthropic Messages API (`POST http://127.0.0.1:18081/v1/messages` and `/v1/messages/count_tokens`), `stdio` MCP and `/tokspur` command |
| Codex CLI and ChatGPT | `.codex-plugin/plugin.json`, `tokspur-codex`, `tokspur-chatgpt-connector`, `sdk.tokspur_openai` | OpenAI Responses API (`POST http://127.0.0.1:18081/v1/responses`), `stdio` MCP for Codex, opt-in Streamable HTTP on `127.0.0.1:18083/mcp` with `0600` bearer auth and cloud redaction on by default |
| VS Code | `extensions/vscode/`, `dist/tokspur-vscode.vsix` | Native language model provider (`vscode.lm.registerLanguageModelChatProvider`), automatic MCP registration (`tokspur.mcp`), status bar item and local status view |
| Grok Build (formerly Cursor) | `.cursor-plugin/`, `rules/tokspur.mdc`, `dist/tokspur-vscode.vsix` | `~/.cursor/mcp.json` (`stdio`), skill, `tokspur-reviewer` subagent and Open VSX `.vsix` |
| Windsurf | `~/.codeium/windsurf/mcp_config.json`, `dist/tokspur-vscode.vsix` | `stdio` MCP and Open VSX `.vsix` |
| Zed | `extensions/zed/`, `configs/zed-settings.json` | `context_servers.tokspur` and `language_models.openai_compatible.tokspur` |
| JetBrains IDEs | `configs/jetbrains-mcp.json` | MCP JSON configuration and OpenAI-compatible provider (`http://127.0.0.1:18081/v1`) |
| Apple Xcode | `configs/xcode-local-model.json` | Locally hosted Chat Completions settings (`http://127.0.0.1:18081` with `$(tokspur key)`) |
| Cline, Kilo Code and Goose | `configs/cline-mcp-settings.json`, `configs/goose-config.yaml` | `npx -y @tokspur/mcp` (`stdio`) and `http://127.0.0.1:18081/v1` |
| Aider, Gemini CLI and OpenCode | `tokspur-aider`, `tokspur-gemini`, `tokspur-opencode` | Per-command terminal wrappers that leave your existing provider files untouched |

## Terminal launchers

Download a model and start the local server (`tokspur pull --dflash2 && tokspur serve --drafter dflash2 --shared-prefix-cache`), then run a client against the local endpoint:

```sh
tokspur-claude     # Claude Code on /v1/messages with the tokspur plugin
tokspur-codex      # Codex CLI on /v1/responses with the tokspur profile
tokspur-agy        # Antigravity CLI via the local Gemini /v1beta gateway (:18082)
tokspur-aider      # Aider with --model openai/tokspur and local context settings
tokspur-gemini     # Gemini CLI via the local Gemini /v1beta gateway (:18082)
tokspur-opencode   # OpenCode with --model tokspur/tokspur and local MCP
tokspur-profile    # Apple silicon Metal TTFT, decode, IOReport power and Roofline profiler
```

For an opt-in ChatGPT custom MCP connector over HTTPS (cloud redaction stays on unless you pass `--allow-cloud-egress`):

```sh
tokspur-chatgpt-connector start --tunnel cloudflared
tokspur-chatgpt-connector token | pbcopy
```

## Build and test

```sh
npm run build           # Build ui/dist/app.html, dist/tokspur.mcpb and dist/tokspur-vscode.vsix
npm test                # Run the unit and integration tests
npm run verify:public   # Check version parity, paths, schemas and archive structure
```

## Licence

Apache License 2.0. Copyright San Digital.

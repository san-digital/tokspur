# Running Antigravity, Claude and Codex on local tokspur

## Anthropic Claude

### Claude Desktop (`stdio` MCP and `.mcpb` extension)

- `./install.sh` registers `tokspur` in `~/Library/Application Support/Claude/claude_desktop_config.json` and builds `dist/tokspur.mcpb` (`Settings -> Extensions -> Install Extension...`).
- Call `open_tokspur` in Claude Desktop to open the `tokspur` panel (`SEP-1865` `ui://tokspur/app.html`).

### Claude Code (`tokspur-claude` and plugin)

`tokspur-server` (`127.0.0.1:18081`) serves `POST /v1/messages` and `POST /v1/messages/count_tokens` directly:

```sh
tokspur-claude
```

Your normal `claude` command keeps its existing settings and can still call the `tokspur` MCP tools.

### Anthropic Python SDK (`sdk.tokspur_claude`)

```python
from sdk.tokspur_claude import tokspur_anthropic_client

client = tokspur_anthropic_client(port=18081)
msg = client.messages.create(
    model="tokspur",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Summarise clause 4."}],
)
print(msg.content[0].text)
```

## OpenAI Codex and ChatGPT

### Codex CLI and ChatGPT Desktop (`tokspur-codex`)

`./install.sh` adds `[mcp_servers.tokspur]`, `[model_providers.tokspur-local]` (`wire_api = "responses"`) and `[profiles.tokspur]` to `~/.codex/config.toml`, alongside `~/.codex/skills/tokspur/`:

```sh
tokspur-codex
```

### ChatGPT custom MCP connector (opt-in Streamable HTTP)

ChatGPT web connectors reach MCP servers over HTTPS from OpenAI infrastructure, so the Streamable HTTP listener (`127.0.0.1:18083/mcp`) is opt-in and enables cloud redaction by default (raw contract text stays on your Mac unless you pass `--allow-cloud-egress`):

```sh
tokspur-chatgpt-connector start --tunnel cloudflared
tokspur-chatgpt-connector token | pbcopy
```

Paste the HTTPS `/mcp` URL and bearer token into `ChatGPT -> Settings -> Connectors -> Create`.

### OpenAI Python SDK and Agents SDK (`sdk.tokspur_openai`)

```python
from agents import Agent, Runner
from sdk.tokspur_openai import tokspur_openai_agents_model, tokspur_openai_mcp_server

async def run_local_agent() -> None:
    async with tokspur_openai_mcp_server() as mcp:
        agent = Agent(
            name="tokspur local",
            model=tokspur_openai_agents_model(port=18081),
            mcp_servers=[mcp],
        )
        result = await Runner.run(agent, "Check tokspur status and summarise readiness.")
        print(result.final_output)
```

## Google Antigravity

### Antigravity CLI (`tokspur-agy`)

Routes `agy` through the local Gemini `/v1beta` bridge (`127.0.0.1:18082`):

```sh
tokspur-agy
```

### Antigravity Python SDK (`sdk.tokspur_antigravity`)

```python
from google.antigravity import Agent, CapabilitiesConfig
from sdk.tokspur_antigravity import tokspur_agent_config

async def main() -> None:
    config = tokspur_agent_config(port=18081, include_tokspur_mcp=True, capabilities=CapabilitiesConfig())
    async with Agent(config) as agent:
        async for token in await agent.chat("Check main.py locally."):
            print(token, end="", flush=True)
```

# tokspur for VS Code and compatible editors

Local Apple silicon Metal inference (`127.0.0.1:18081`), clause-by-clause contract review and automatic MCP registration (`tokspur.mcp`) for VS Code 1.99 or later, GitHub Copilot chat, Grok Build, Windsurf and VSCodium.

## Setup on Apple silicon

```sh
curl -fsSL https://tokspur.com/install.sh | sh
tokspur --model qwen4 pull --dflash2
```

## Included features

- Registers `tokspur` as a language model provider in the VS Code model picker (`vscode.lm.registerLanguageModelChatProvider`) with streaming text and tool calls over `127.0.0.1:18081`.
- Registers the local `tokspur` MCP server (`tokspur.mcp`) with server controls and `.docx` or `.pdf` contract review tools.
- Adds a status bar indicator (`tokspur :18081`) and commands to open the local status view, start or stop `tokspur serve` and copy the loopback URL.

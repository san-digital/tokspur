// SPDX-License-Identifier: Apache-2.0
'use strict';

const vscode = require('vscode');
const cp = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');

function findTokspurBin() {
  const candidates = [
    process.env.TOKSPUR_BIN,
    path.join(os.homedir(), '.local', 'bin', 'tokspur'),
    '/opt/homebrew/bin/tokspur',
    '/usr/local/bin/tokspur',
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      fs.accessSync(c, fs.constants.X_OK);
      return c;
    } catch {
      // continue
    }
  }
  return 'tokspur';
}

function resolveApiKey(tokspurBin) {
  if (process.env.TOKSPUR_API_KEY) {
    return process.env.TOKSPUR_API_KEY.trim();
  }
  try {
    const out = cp.execFileSync(tokspurBin, ['key'], {
      encoding: 'utf8',
      timeout: 3000,
      env: { ...process.env, TOKSPUR_AUTO_UPDATE: '0' },
    });
    const first = (out.split('\n')[0] || '').trim();
    if (first && !first.includes(' ')) {
      return first;
    }
  } catch {
    // fallback to state file scan
  }
  const sr = process.env.TOKSPUR_STATE_ROOT || path.join(os.homedir(), 'Library', 'Application Support', 'tokspur', 'data');
  try {
    for (const entry of fs.readdirSync(sr)) {
      if (entry.startsWith('.tokspur')) {
        const kp = path.join(sr, entry, 'state', 'api-key');
        if (fs.existsSync(kp)) {
          return fs.readFileSync(kp, 'utf8').trim();
        }
      }
    }
  } catch {
    // ignore
  }
  return '';
}

function translateVsCodeMessages(messages) {
  const out = [];
  for (const m of messages || []) {
    const roleNum = m.role;
    const isUser = roleNum === (vscode.LanguageModelChatMessageRole ? vscode.LanguageModelChatMessageRole.User : 1);
    const parts = Array.isArray(m.content) ? m.content : (typeof m.content === 'string' ? [{ value: m.content }] : []);
    let textBuf = '';
    const toolCalls = [];
    const toolResults = [];

    for (const part of parts) {
      if (!part) continue;
      if (typeof part.value === 'string') {
        textBuf += part.value;
      } else if (part.callId && part.name && part.input !== undefined) {
        toolCalls.push({
          id: String(part.callId),
          type: 'function',
          function: {
            name: String(part.name),
            arguments: typeof part.input === 'string' ? part.input : JSON.stringify(part.input || {}),
          },
        });
      } else if (part.callId && Array.isArray(part.content)) {
        const resText = part.content.map((c) => (typeof c?.value === 'string' ? c.value : JSON.stringify(c))).join('\n');
        toolResults.push({
          role: 'tool',
          tool_call_id: String(part.callId),
          content: resText,
        });
      }
    }

    if (toolResults.length > 0) {
      for (const tr of toolResults) out.push(tr);
    }
    if (toolCalls.length > 0) {
      out.push({ role: 'assistant', content: textBuf || null, tool_calls: toolCalls });
    } else if (textBuf || toolResults.length === 0) {
      out.push({ role: isUser ? 'user' : 'assistant', content: textBuf });
    }
  }
  return out;
}

function streamTokspurChat(port, apiKey, payload, progress, cancellationToken) {
  return new Promise((resolve, reject) => {
    const rawBody = Buffer.from(JSON.stringify(payload), 'utf8');
    const headers = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      'Content-Length': String(rawBody.length),
    };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path: '/v1/chat/completions',
        method: 'POST',
        headers,
      },
      (res) => {
        if (res.statusCode && res.statusCode >= 400) {
          let errBuf = '';
          res.setEncoding('utf8');
          res.on('data', (d) => { errBuf += d; });
          res.on('end', () => reject(new Error(`tokspur HTTP ${res.statusCode}: ${errBuf.slice(0, 400)}`)));
          return;
        }

        res.setEncoding('utf8');
        let lineBuf = '';
        const toolAcc = new Map();

        res.on('data', (chunk) => {
          lineBuf += chunk;
          let nl;
          while ((nl = lineBuf.indexOf('\n')) !== -1) {
            const line = lineBuf.slice(0, nl).trim();
            lineBuf = lineBuf.slice(nl + 1);
            if (!line.startsWith('data:')) continue;
            const dataStr = line.slice(5).trim();
            if (dataStr === '[DONE]') continue;
            try {
              const evt = JSON.parse(dataStr);
              const delta = evt?.choices?.[0]?.delta;
              if (!delta) continue;
              if (typeof delta.content === 'string' && delta.content.length > 0 && vscode.LanguageModelTextPart) {
                progress.report(new vscode.LanguageModelTextPart(delta.content));
              }
              if (Array.isArray(delta.tool_calls)) {
                for (const tc of delta.tool_calls) {
                  const idx = tc.index ?? 0;
                  const slot = toolAcc.get(idx) || { id: '', name: '', args: '' };
                  if (tc.id) slot.id = tc.id;
                  if (tc.function?.name) slot.name += tc.function.name;
                  if (tc.function?.arguments) slot.args += tc.function.arguments;
                  toolAcc.set(idx, slot);
                }
              }
            } catch {
              // ignore partial SSE line
            }
          }
        });

        res.on('end', () => {
          if (vscode.LanguageModelToolCallPart) {
            for (const [idx, slot] of toolAcc.entries()) {
              let parsedArgs = {};
              try {
                parsedArgs = slot.args ? JSON.parse(slot.args) : {};
              } catch {
                parsedArgs = { _raw: slot.args };
              }
              progress.report(
                new vscode.LanguageModelToolCallPart(
                  slot.id || `call_${idx}`,
                  slot.name || `tool_${idx}`,
                  parsedArgs,
                ),
              );
            }
          }
          resolve();
        });
      },
    );

    if (cancellationToken && typeof cancellationToken.onCancellationRequested === 'function') {
      cancellationToken.onCancellationRequested(() => req.destroy());
    }
    req.on('error', (err) => reject(new Error(`Cannot connect to tokspur on 127.0.0.1:${port} (${err.message}). Start tokspur serve first.`)));
    req.write(rawBody);
    req.end();
  });
}

function probeServer(port, apiKey) {
  return new Promise((resolve) => {
    const headers = { Accept: 'application/json' };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }
    const req = http.get(
      {
        host: '127.0.0.1',
        port,
        path: '/v1/models',
        headers,
        timeout: 1200,
      },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200 || res.statusCode === 401 || res.statusCode === 403);
      },
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

function activate(context) {
  const bundledMcp = path.join(context.extensionPath, 'server', 'tokspur_ag_mcp.py');
  const installedMcp = path.join(os.homedir(), '.gemini', 'config', 'plugins', 'tokspur', 'bin', 'tokspur_ag_mcp.py');
  const mcpScript = fs.existsSync(bundledMcp) ? bundledMcp : installedMcp;

  // Register MCP Server Definition Provider for VS Code 1.99+ / GitHub Copilot Agent Mode
  if (vscode.lm && typeof vscode.lm.registerMcpServerDefinitionProvider === 'function' && vscode.McpStdioServerDefinition) {
    const changeEmitter = new vscode.EventEmitter();
    const provider = vscode.lm.registerMcpServerDefinitionProvider('tokspur.mcp', {
      onDidChangeMcpServerDefinitions: changeEmitter.event,
      provideMcpServerDefinitions: async () => {
        const cfg = vscode.workspace.getConfiguration('tokspur');
        const py = cfg.get('pythonPath') || 'python3';
        return [
          new vscode.McpStdioServerDefinition(
            'tokspur',
            py,
            [mcpScript],
            { PYTHONUNBUFFERED: '1', TOKSPUR_AUTO_UPDATE: '0' },
            '1.2.0',
          ),
        ];
      },
    });
    context.subscriptions.push(provider, changeEmitter);
  }

  // Register Native Chat & Agent Model Provider (`tokspur` in VS Code Model Picker)
  if (vscode.lm && typeof vscode.lm.registerLanguageModelChatProvider === 'function') {
    const chatProvider = vscode.lm.registerLanguageModelChatProvider('tokspur', {
      provideLanguageModelChatInformation: async () => [
        {
          id: 'tokspur',
          name: 'tokspur (Apple silicon Metal)',
          family: 'qwen4',
          version: '1.4.0',
          tooltip: 'Local Apple silicon Metal inference on 127.0.0.1:18081',
          maxInputTokens: 65536,
          maxOutputTokens: 16384,
          isUserSelectable: true,
          capabilities: {
            toolCalling: true,
            imageInput: false,
          },
        },
      ],
      provideLanguageModelChatResponse: async (_model, messages, options, progress, token) => {
        const port = vscode.workspace.getConfiguration('tokspur').get('port') || 18081;
        const key = resolveApiKey(findTokspurBin());
        const openaiTools = Array.isArray(options?.tools) && options.tools.length > 0
          ? options.tools.map((t) => ({
              type: 'function',
              function: {
                name: t.name,
                description: t.description || '',
                parameters: t.inputSchema || { type: 'object', properties: {} },
              },
            }))
          : undefined;
        const payload = {
          model: 'tokspur',
          messages: translateVsCodeMessages(messages),
          stream: true,
          temperature: 0.0,
        };
        if (openaiTools) {
          payload.tools = openaiTools;
        }
        await streamTokspurChat(port, key, payload, progress, token);
      },
      provideTokenCount: async (_model, text) => {
        const raw = typeof text === 'string' ? text : JSON.stringify(text || '');
        return Math.max(1, Math.ceil(raw.length / 4));
      },
    });
    context.subscriptions.push(chatProvider);
  }

  // Live loopback status bar pill
  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 95);
  statusBar.command = 'tokspur.openDashboard';
  statusBar.text = '$(chip) tokspur';
  statusBar.tooltip = 'tokspur local Apple silicon Metal status';
  statusBar.show();
  context.subscriptions.push(statusBar);

  async function refreshStatus() {
    const port = vscode.workspace.getConfiguration('tokspur').get('port') || 18081;
    const key = resolveApiKey(findTokspurBin());
    const live = await probeServer(port, key);
    statusBar.text = live ? `$(pass-filled) tokspur :${port}` : `$(circle-outline) tokspur off`;
  }
  void refreshStatus();
  const timer = setInterval(() => void refreshStatus(), 8000);
  context.subscriptions.push({ dispose: () => clearInterval(timer) });

  context.subscriptions.push(
    vscode.commands.registerCommand('tokspur.copyEndpoint', async () => {
      const port = vscode.workspace.getConfiguration('tokspur').get('port') || 18081;
      const url = `http://127.0.0.1:${port}/v1`;
      await vscode.env.clipboard.writeText(url);
      vscode.window.showInformationMessage(`Copied tokspur loopback endpoint: ${url}`);
    }),
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('tokspur.startServer', async () => {
      const cfg = vscode.workspace.getConfiguration('tokspur');
      const model = cfg.get('model') || 'qwen4';
      const drafter = cfg.get('drafter') || 'dflash2';
      const port = cfg.get('port') || 18081;
      const term = vscode.window.createTerminal({ name: 'tokspur serve' });
      const speedFlag = drafter === 'dflash2' ? ' --speed-preset' : '';
      term.show(true);
      term.sendText(`"${findTokspurBin()}" --model ${model} serve --port ${port}${speedFlag} --drafter ${drafter} --streamed-tool-arrivals`);
      setTimeout(() => void refreshStatus(), 3000);
    }),
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('tokspur.stopServer', async () => {
      cp.execFile(findTokspurBin(), ['stop'], { env: { ...process.env, TOKSPUR_AUTO_UPDATE: '0' } }, () => {
        void refreshStatus();
        vscode.window.showInformationMessage('Stopped local tokspur Metal server.');
      });
    }),
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('tokspur.openDashboard', async () => {
      const cfg = vscode.workspace.getConfiguration('tokspur');
      const port = cfg.get('port') || 18081;
      const bin = findTokspurBin();
      const live = await probeServer(port, resolveApiKey(bin));
      let doctorText = 'Run `tokspur doctor` after installing https://tokspur.com/install.sh';
      try {
        doctorText = cp.execFileSync(bin, ['doctor'], {
          encoding: 'utf8',
          timeout: 5000,
          env: { ...process.env, TOKSPUR_AUTO_UPDATE: '0' },
        });
      } catch (e) {
        doctorText = String(e.message || e);
      }

      const panel = vscode.window.createWebviewPanel(
        'tokspurDashboard',
        'tokspur',
        vscode.ViewColumn.Beside,
        { enableScripts: true },
      );
      panel.webview.html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  body { font-family: var(--vscode-font-family); color: var(--vscode-foreground); background: var(--vscode-editor-background); padding: 20px; line-height: 1.5; }
  .header { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--vscode-panel-border); padding-bottom: 12px; margin-bottom: 16px; }
  .badge { padding: 3px 10px; border-radius: 999px; font-size: 12px; background: var(--vscode-badge-background); color: var(--vscode-badge-foreground); }
  .btns { display: flex; gap: 8px; flex-wrap: wrap; margin: 14px 0; }
  button { background: var(--vscode-button-background); color: var(--vscode-button-foreground); border: none; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; }
  button.sec { background: var(--vscode-button-secondaryBackground); color: var(--vscode-button-secondaryForeground); }
  pre { background: var(--vscode-textCodeBlock-background); padding: 12px; border-radius: 8px; overflow-x: auto; font-family: var(--vscode-editor-font-family); font-size: 12px; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <strong style="font-size:18px;">tokspur</strong>
      <div style="opacity:0.8;font-size:12px;">Local Apple silicon Metal inference and contract review</div>
    </div>
    <span class="badge">${live ? `Live on 127.0.0.1:${port}` : `Stopped on :${port}`}</span>
  </div>
  <div class="btns">
    <button onclick="act('start')">Start server</button>
    <button class="sec" onclick="act('stop')">Stop server</button>
    <button class="sec" onclick="act('copy')">Copy OpenAI /v1 URL</button>
  </div>
  <h4>tokspur doctor</h4>
  <pre>${doctorText.replace(/[<>&]/g, (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' }[c]))}</pre>
  <h4>MCP &amp; Local Endpoints</h4>
  <pre>OpenAI / Responses / Chat : http://127.0.0.1:${port}/v1
Anthropic Messages API    : http://127.0.0.1:${port}/v1/messages
Bearer Token              : $(tokspur key)</pre>
  <script>
    const vscode = acquireVsCodeApi();
    function act(cmd) { vscode.postMessage({ cmd }); }
  </script>
</body>
</html>`;
      panel.webview.onDidReceiveMessage((msg) => {
        if (msg.cmd === 'start') vscode.commands.executeCommand('tokspur.startServer');
        if (msg.cmd === 'stop') vscode.commands.executeCommand('tokspur.stopServer');
        if (msg.cmd === 'copy') vscode.commands.executeCommand('tokspur.copyEndpoint');
      });
    }),
  );
}

function deactivate() {}

module.exports = { activate, deactivate };

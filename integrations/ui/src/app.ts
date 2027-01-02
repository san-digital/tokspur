import {
  App,
  applyDocumentTheme,
  applyHostFonts,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';

type AnyRecord = Record<string, any>;

const TAB_ORDER = ['engine', 'chat', 'contracts', 'integrations'] as const;
const app = new App({ name: 'tokspur', version: '1.2.0' }, {});

let currentState: AnyRecord | null = null;
let lastLocalReply = '';
let currentEndpointUrl = 'http://127.0.0.1:18081/v1';
let canMessageHost = false;
let canUpdateContext = false;
let auxPaneSupported = true;
let appliedHostVarKeys = new Set<string>();
let hostConnected = false;
let connectPromise: Promise<boolean> | null = null;
let pollTimerId: number | null = null;

function syncHostTheme(ctx: AnyRecord | undefined): void {
  if (!ctx) return;
  if (ctx.theme === 'light' || ctx.theme === 'dark') {
    applyDocumentTheme(ctx.theme);
  }
  const vars = ctx.styles?.variables;
  if (vars && typeof vars === 'object') {
    const rootStyle = document.documentElement.style;
    const nextKeys = new Set<string>(
      Object.entries(vars)
        .filter(([, v]) => typeof v === 'string' && v.length > 0)
        .map(([k]) => k),
    );
    for (const oldKey of appliedHostVarKeys) {
      if (!nextKeys.has(oldKey)) {
        rootStyle.removeProperty(oldKey);
      }
    }
    applyHostStyleVariables(vars);
    appliedHostVarKeys = nextKeys;
  }
  if (typeof ctx.styles?.css?.fonts === 'string' && ctx.styles.css.fonts.trim()) {
    applyHostFonts(ctx.styles.css.fonts);
  }
}

function $(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el;
}

function showBanner(text: string, kind: 'ok' | 'warn' | 'err' = 'ok'): void {
  const banner = $('flashBanner');
  $('flashBannerText').textContent = text;
  banner.setAttribute('role', kind === 'err' ? 'alert' : 'status');
  banner.className = `banner ${kind}`;
}

function hideBanner(): void {
  $('flashBanner').className = 'banner hidden';
}

function switchTab(tab: string, focusButton = false): void {
  const normalized = (TAB_ORDER as readonly string[]).includes(tab) ? tab : 'engine';
  document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
    const isActive = btn.dataset.tab === normalized;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
    btn.tabIndex = isActive ? 0 : -1;
    if (isActive && focusButton) {
      btn.focus();
    }
  });
  TAB_ORDER.forEach((name) => {
    const pane = document.getElementById(`tab-${name}`);
    if (pane) pane.classList.toggle('hidden', name !== normalized);
  });
}

async function copyTextWithFeedback(text: string, triggerBtn: HTMLButtonElement): Promise<void> {
  const trimmed = text.trim();
  if (!trimmed) return;

  let copied = false;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try {
      await navigator.clipboard.writeText(trimmed);
      copied = true;
    } catch {
      copied = false;
    }
  }
  if (!copied) {
    // Fallback for isolated/opaque-origin MCP App iframes without clipboard-write permission
    const ta = document.createElement('textarea');
    ta.value = trimmed;
    ta.setAttribute('readonly', 'true');
    ta.style.position = 'fixed';
    ta.style.top = '-9999px';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      copied = document.execCommand('copy');
    } catch {
      copied = false;
    } finally {
      ta.remove();
    }
  }

  if (!copied) {
    showBanner('Clipboard access is restricted in this frame; select and copy manually.', 'warn');
    return;
  }

  const prevLabel = triggerBtn.dataset.origLabel || triggerBtn.textContent || 'Copy';
  triggerBtn.dataset.origLabel = prevLabel;
  triggerBtn.dataset.copied = 'true';
  triggerBtn.textContent = 'Copied';
  window.setTimeout(() => {
    if (triggerBtn.dataset.copied === 'true') {
      delete triggerBtn.dataset.copied;
      triggerBtn.textContent = prevLabel;
    }
  }, 1500);
}

async function runBusy(btn: HTMLButtonElement, task: () => Promise<void>): Promise<void> {
  if (btn.getAttribute('aria-busy') === 'true') return;
  btn.disabled = true;
  btn.setAttribute('aria-busy', 'true');
  try {
    await task();
  } catch (err: any) {
    showBanner(`Action failed: ${err?.message || String(err)}`, 'err');
  } finally {
    btn.removeAttribute('aria-busy');
    btn.disabled = Boolean(btn.dataset.stateDisabled);
  }
}

function setSelectValueSafe(sel: HTMLSelectElement, desired: string | undefined | null): void {
  if (!desired) return;
  if (document.activeElement === sel) return;
  const hasOption = Array.from(sel.options).some((opt) => opt.value === desired);
  if (hasOption) {
    sel.value = desired;
  }
}
function setStateDisabled(btn: HTMLButtonElement, disabled: boolean): void {
  if (disabled) {
    btn.dataset.stateDisabled = 'true';
    btn.disabled = true;
  } else {
    delete btn.dataset.stateDisabled;
    if (btn.getAttribute('aria-busy') !== 'true') {
      btn.disabled = false;
    }
  }
}

function applyCapabilities(): void {
  const caps: AnyRecord = (app.getHostCapabilities() as AnyRecord) || {};
  canMessageHost = Boolean(caps.message);
  canUpdateContext = Boolean(caps.updateModelContext);

  const cloudRedacted = Boolean(currentState?.cloud_redaction);
  $('attachStatusBtn').classList.toggle('hidden', !canUpdateContext);
  $('attachReplyBtn').classList.toggle('hidden', !canUpdateContext || !lastLocalReply || cloudRedacted);
  $('askAgentReviewBtn').classList.toggle('hidden', !canMessageHost);
  $('openDocPaneBtn').classList.toggle('hidden', !auxPaneSupported || cloudRedacted);
}

async function attachContextSafe(text: string, label: string, description: string): Promise<void> {
  if (!canUpdateContext) return;
  try {
    await app.updateModelContext({
      content: [
        {
          type: 'text',
          text,
          _meta: {
            'com.google.antigravity/ui': { label, description },
          },
        } as any,
      ],
    });
  } catch {
    // Fallback to pure SEP-1865 block without vendor _meta for strict hosts (Claude / ChatGPT)
    await app.updateModelContext({
      content: [{ type: 'text', text }],
    });
  }
}

function populateSnippets(srvPort = 18081, gwPort = 18082, connPort = 18083, tokenMasked = 'ready'): void {
  $('claudeSnippet').textContent = [
    '# Claude Code on local Apple silicon Metal (/v1/messages and plugin):',
    'tokspur-claude',
    '',
    '# Anthropic Python SDK:',
    'import os, sys; sys.path.insert(0, os.path.expanduser("~/.gemini/config/plugins/tokspur"))',
    'from sdk.tokspur_claude import tokspur_anthropic_client',
    `client = tokspur_anthropic_client(port=${srvPort})`,
    'msg = client.messages.create(model="tokspur", max_tokens=1024, messages=[{"role":"user","content":"Hello"}])',
  ].join('\n');

  $('openaiSnippet').textContent = [
    '# Codex CLI on local Apple silicon Metal (/v1/responses and stdio MCP):',
    'tokspur-codex',
    '',
    `# ChatGPT connector (Streamable HTTP on 127.0.0.1:${connPort}/mcp, token ${tokenMasked}):`,
    'tokspur-chatgpt-connector start --tunnel cloudflared',
    '',
    '# OpenAI Python and Agents SDK:',
    'import os, sys; sys.path.insert(0, os.path.expanduser("~/.gemini/config/plugins/tokspur"))',
    'from sdk.tokspur_openai import tokspur_openai_client',
    `client = tokspur_openai_client(port=${srvPort})`,
    'res = client.responses.create(model="tokspur", input="Check this module locally")',
  ].join('\n');

  $('agySnippet').textContent = [
    `# Antigravity CLI (agy) via local Gemini /v1beta gateway (127.0.0.1:${gwPort}):`,
    'tokspur-agy',
    '',
    '# Antigravity Python SDK (LocalOpenAIAgentConfig with local bearer auth):',
    'import os, sys; sys.path.insert(0, os.path.expanduser("~/.gemini/config/plugins/tokspur"))',
    'from sdk.tokspur_antigravity import tokspur_agent_config',
    'from google.antigravity import Agent',
    `async with Agent(tokspur_agent_config(port=${srvPort}, include_tokspur_mcp=True)) as agent:`,
    '    resp = await agent.chat("Inspect clauses locally on Metal")',
  ].join('\n');

  $('ideSnippet').textContent = [
    '# Local stdio MCP command (VS Code, Grok Build, Windsurf, Cline, Kilo Code, Zed):',
    'npx -y @tokspur/mcp   # or: uvx tokspur-mcp',
    '',
    '# Install standalone .vsix extension (VS Code, Grok Build, Windsurf, VSCodium):',
    'code --install-extension ~/.gemini/config/plugins/tokspur/dist/tokspur-vscode.vsix',
  ].join('\n');

  $('extraClientsSnippet').textContent = [
    '# Terminal coding agents on local Apple silicon Metal:',
    'tokspur-aider      # Aider (--model openai/tokspur)',
    'tokspur-gemini     # Gemini CLI (via local :18082 /v1beta gateway)',
    'tokspur-opencode   # OpenCode (--model tokspur/tokspur with local MCP)',
    '',
    '# Xcode, JetBrains AI Assistant, Cline, Kilo Code and Goose:',
    `# Base URL: http://127.0.0.1:${srvPort}/v1   Model: tokspur   Bearer key: $(tokspur key)`,
  ].join('\n');
}

function renderState(state: AnyRecord): void {
  currentState = state;
  if (!state || !state.installed) {
    $('serverBadgeText').textContent = 'Not installed';
    showBanner(state?.error || 'tokspur CLI not found at ~/.local/bin/tokspur.', 'err');
    return;
  }

  const doc = state.doctor || {};
  const plan = state.plan || {};
  const hostHw = state.host_hardware || {};
  const hw = plan.hardware || {};
  const refHw = plan.policy_reference_hardware || hw;
  const srv = state.server || {};
  const gw = state.gateway || {};
  const conn = state.connector || {};
  const hosts = state.hosts || {};
  const pull = state.pull_job || {};

  $('brandTitle').textContent = `tokspur v${state.version || '1.4'}`;
  const chip = hostHw.chip || hw.chip || 'Apple silicon';
  const mem = hostHw.unified_memory_gib || doc.host_memory_gib || hw.unified_memory_gib || '?';
  const gpuCores = hostHw.chip ? hostHw.gpu_cores : hw.gpu_cores;
  const cores = gpuCores ? `, ${gpuCores} GPU cores` : '';
  $('brandSub').textContent = `${chip}, ${mem} GB unified memory${cores}`;

  // Cloud redaction indicator
  const redBadge = $('redactionBadge');
  redBadge.className = state.cloud_redaction ? 'pill live' : 'pill hidden';

  // Server pill
  const serverBadge = $('serverBadge');
  const srvPort = srv.port || 18081;
  if (srv.listening) {
    serverBadge.className = 'pill live';
    $('serverBadgeText').textContent = `Metal :${srvPort}`;
  } else if (srv.starting) {
    serverBadge.className = 'pill starting';
    $('serverBadgeText').textContent = 'Loading Metal...';
  } else {
    serverBadge.className = 'pill';
    $('serverBadgeText').textContent = `Stopped :${srvPort}`;
  }

  // Gemini Gateway pill & buttons
  const gwBadge = $('gatewayBadge');
  const gwDetail = $('gwDetailBadge');
  const gwPort = gw.port || 18082;
  if (gw.running) {
    gwBadge.className = 'pill live';
    $('gatewayBadgeText').textContent = `Gemini :${gwPort}`;
    gwDetail.className = 'pill live';
    gwDetail.textContent = `Live :${gwPort}`;
  } else {
    gwBadge.className = 'pill';
    $('gatewayBadgeText').textContent = 'Gemini off';
    gwDetail.className = 'pill';
    gwDetail.textContent = 'Stopped';
  }
  setStateDisabled($('startGatewayBtn') as HTMLButtonElement, Boolean(gw.running));
  setStateDisabled($('stopGatewayBtn') as HTMLButtonElement, !gw.running);

  // ChatGPT Streamable HTTP Connector pill & buttons
  const connBadge = $('connectorBadge');
  const connDetail = $('connDetailBadge');
  const connPort = conn.port || 18083;
  if (conn.running) {
    connBadge.className = 'pill live';
    $('connectorBadgeText').textContent = `HTTP :${connPort}`;
    connDetail.className = 'pill live';
    connDetail.textContent = `Live :${connPort}/mcp`;
  } else {
    connBadge.className = 'pill';
    $('connectorBadgeText').textContent = 'HTTP off';
    connDetail.className = 'pill';
    connDetail.textContent = `Codex: ${hosts.codex_mcp_registered ? 'MCP ready' : 'Not configured'}, HTTP off`;
  }
  setStateDisabled($('startConnectorBtn') as HTMLButtonElement, Boolean(conn.running));
  setStateDisabled($('stopConnectorBtn') as HTMLButtonElement, !conn.running);

  // Claude host badge
  const claudeBadge = $('claudeHostBadge');
  if (hosts.claude_desktop_registered) {
    claudeBadge.className = 'pill live';
    claudeBadge.textContent = `Desktop MCP ready${hosts.claude_mcpb_built ? ', .mcpb built' : ''}`;
  } else {
    claudeBadge.className = 'pill';
    claudeBadge.textContent = hosts.claude_mcpb_built ? '.mcpb built' : 'Run ./install.sh';
  }

  // IDE host badge (Grok Build, VS Code, Windsurf, Zed)
  const ideBadge = $('ideHostBadge');
  const readyIdes = [
    hosts.cursor_mcp_registered ? 'Grok Build' : '',
    hosts.vscode_mcp_registered ? 'VS Code' : '',
    hosts.windsurf_mcp_registered ? 'Windsurf' : '',
    hosts.zed_mcp_registered ? 'Zed' : '',
  ].filter(Boolean);
  if (readyIdes.length > 0) {
    ideBadge.className = 'pill live';
    ideBadge.textContent = `${readyIdes.join(', ')} ready${hosts.vscode_vsix_built ? ', .vsix' : ''}`;
  } else {
    ideBadge.className = 'pill';
    ideBadge.textContent = hosts.vscode_vsix_built ? '.vsix built' : 'Presets ready';
  }

  // Terminal & native IDE agents badge
  const cliBadge = $('cliAgentsBadge');
  const readyClis = [
    hosts.aider_cli_installed ? 'Aider' : '',
    hosts.gemini_cli_installed ? 'Gemini CLI' : '',
    hosts.opencode_cli_installed ? 'OpenCode' : '',
  ].filter(Boolean);
  cliBadge.className = readyClis.length > 0 ? 'pill live' : 'pill';
  cliBadge.textContent = readyClis.length > 0 ? `${readyClis.join(', ')}, Xcode and JetBrains` : 'Xcode, JetBrains and presets';

  // Stats
  const tierMem = refHw.unified_memory_gib || mem;
  const kvTag = plan.kv_format ? `, ${plan.kv_format}` : '';
  $('statHardware').textContent = `${chip} (${tierMem} GB tier${kvTag})`;
  $('statModel').textContent = `${state.selected_model || 'qwen4'} (${doc.model_licence || 'Apache-2.0'})`;
  currentEndpointUrl = srv.base_url || `http://127.0.0.1:${srvPort}/v1`;
  $('statEndpoint').textContent = currentEndpointUrl;
  $('statMemory').textContent = `${plan.native_memory_gib || '?'} GB Metal, ${(plan.context_tokens || 65536).toLocaleString()} tokens`;

  const weightsReady = Boolean(doc.weights_adopted || doc.configured);
  const wBadge = $('weightsBadge');
  wBadge.textContent = weightsReady ? 'Weights ready' : 'Weights needed';
  wBadge.className = weightsReady ? 'pill live' : 'pill starting';

  const wCallout = $('weightsCallout');
  if (!weightsReady) {
    const cmd = state.recommendations?.pull_command || 'tokspur --model qwen4 pull --dflash2';
    $('weightsCalloutText').textContent = `Model weights are not configured in the active state root yet. Click "Pull weights" below or run: ${cmd}`;
    wCallout.classList.remove('hidden');
  } else {
    wCallout.classList.add('hidden');
  }

  setSelectValueSafe($('cfgModel') as HTMLSelectElement, state.selected_model);
  setSelectValueSafe($('cfgDrafter') as HTMLSelectElement, state.settings?.drafter);
  setSelectValueSafe(
    $('cfgContext') as HTMLSelectElement,
    state.settings?.context_length ? String(state.settings.context_length) : null,
  );

  setStateDisabled($('startServeBtn') as HTMLButtonElement, Boolean(srv.listening || srv.starting));
  setStateDisabled($('stopServeBtn') as HTMLButtonElement, !srv.listening && !srv.starting);
  setStateDisabled($('pullWeightsBtn') as HTMLButtonElement, Boolean(pull.running));

  // Logs
  $('pullJobLabel').textContent = pull.running ? `Pulling ${pull.model} (pid ${pull.pid})...` : '';
  const logs = [
    pull.log_tail ? `[pull log]\n${pull.log_tail}` : '',
    srv.log_tail ? `[serve log]\n${srv.log_tail}` : '',
    gw.log_tail ? `[gemini gateway log]\n${gw.log_tail}` : '',
    conn.log_tail ? `[chatgpt http mcp log]\n${conn.log_tail}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');
  $('engineLogs').textContent = logs || 'No server or pull logs yet.';

  const nTools: string[] = state.native_mcp_tools || [];
  $('nativeToolsCount').textContent = `${nTools.length || 6} native tools`;

  populateSnippets(srvPort, gwPort, connPort, conn.token_masked || 'ready');
  applyCapabilities();
  syncBackgroundPoll(Boolean(srv.starting) || Boolean(pull.running));
}

function syncBackgroundPoll(shouldPoll: boolean): void {
  if (shouldPoll) {
    if (pollTimerId === null) {
      pollTimerId = window.setInterval(() => {
        if (hostConnected) {
          void refreshState(true);
        }
      }, 2500);
    }
  } else if (pollTimerId !== null) {
    window.clearInterval(pollTimerId);
    pollTimerId = null;
  }
}

async function ensureConnected(): Promise<void> {
  if (hostConnected) return;
  if (connectPromise) {
    const ok = await connectPromise;
    if (ok) return;
  }
  throw new Error('MCP host bridge is not connected. Re-open tokspur from the side pane (+) menu.');
}

async function callServer(name: string, args: AnyRecord = {}): Promise<AnyRecord> {
  await ensureConnected();
  const res: AnyRecord = await app.callServerTool({ name, arguments: args });
  return res || {};
}

async function refreshState(silent = false): Promise<void> {
  try {
    const res = await callServer('app_get_state', {});
    if (res.structuredContent?.state) {
      renderState(res.structuredContent.state);
    }
  } catch (err: any) {
    if (!silent) {
      showBanner(`Refresh failed: ${err?.message || err}`, 'err');
    }
  }
}

function appendChatBubble(
  role: 'user' | 'assistant' | 'pending',
  metaRight: string,
  text: string,
): HTMLElement {
  const log = $('chatHistory');
  // Remove initial empty-state hint once a real conversation begins
  log.querySelector('[data-empty-hint="true"]')?.remove();

  const div = document.createElement('div');
  div.className = `msg ${role === 'user' ? 'user' : role === 'pending' ? 'pending' : ''}`;

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  const leftSpan = document.createElement('span');
  leftSpan.textContent = role === 'user' ? 'You (local)' : 'tokspur Metal';

  const rightWrap = document.createElement('span');
  rightWrap.className = 'msg-meta-right';
  const rightSpan = document.createElement('span');
  rightSpan.textContent = metaRight;
  rightWrap.appendChild(rightSpan);

  if (role === 'assistant' && text.trim()) {
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn ghost compact';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', () => {
      void copyTextWithFeedback(text, copyBtn);
    });
    rightWrap.appendChild(copyBtn);
  }

  meta.append(leftSpan, rightWrap);

  const body = document.createElement('div');
  body.className = 'msg-body';
  body.textContent = text;

  div.append(meta, body);
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function resetChatEmptyState(): void {
  const log = $('chatHistory');
  log.innerHTML = '';
  const empty = document.createElement('div');
  empty.className = 'msg';
  empty.dataset.emptyHint = 'true';
  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  const l = document.createElement('span');
  l.textContent = 'tokspur';
  const r = document.createElement('span');
  r.textContent = 'Cleared';
  meta.append(l, r);
  const body = document.createElement('div');
  body.className = 'msg-body';
  body.textContent = 'Local chat history cleared. Prompts sent here stay strictly on 127.0.0.1:18081.';
  empty.append(meta, body);
  log.appendChild(empty);
}

function wireEvents(): void {
  populateSnippets();

  // WAI-ARIA Tabs: click + ArrowLeft / ArrowRight / Home / End keyboard roving
  const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab-btn'));
  tabButtons.forEach((btn, index) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.tab) switchTab(btn.dataset.tab);
    });
    btn.addEventListener('keydown', (ev: KeyboardEvent) => {
      let nextIdx: number | null = null;
      if (ev.key === 'ArrowRight') nextIdx = (index + 1) % tabButtons.length;
      else if (ev.key === 'ArrowLeft') nextIdx = (index - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === 'Home') nextIdx = 0;
      else if (ev.key === 'End') nextIdx = tabButtons.length - 1;
      if (nextIdx !== null) {
        ev.preventDefault();
        const targetTab = tabButtons[nextIdx].dataset.tab;
        if (targetTab) switchTab(targetTab, true);
      }
    });
  });

  $('dismissBannerBtn').addEventListener('click', () => {
    hideBanner();
  });

  // Declarative copy buttons for code panels + loopback endpoint
  $('copyEndpointBtn').addEventListener('click', () => {
    void copyTextWithFeedback(currentEndpointUrl, $('copyEndpointBtn') as HTMLButtonElement);
  });

  document.querySelectorAll<HTMLButtonElement>('[data-copy-target]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetId = btn.dataset.copyTarget;
      if (!targetId) return;
      const el = document.getElementById(targetId);
      if (el) {
        void copyTextWithFeedback(el.textContent || '', btn);
      }
    });
  });

  const refreshBtn = $('refreshBtn') as HTMLButtonElement;
  refreshBtn.addEventListener('click', () => {
    hideBanner();
    void runBusy(refreshBtn, async () => {
      await refreshState();
    });
  });

  // Persist config changes immediately so hardware/weights badges update on selection
  const syncSelectedSettings = async (): Promise<void> => {
    if (!hostConnected) return;
    try {
      const model = ($('cfgModel') as HTMLSelectElement).value;
      const drafter = ($('cfgDrafter') as HTMLSelectElement).value;
      const context_length = Number(($('cfgContext') as HTMLSelectElement).value) || 65536;
      const res = await callServer('app_control', {
        operation: 'save_settings',
        params: { model, drafter, context_length },
      });
      if (res.structuredContent?.state) {
        renderState(res.structuredContent.state);
      }
    } catch {
      // Keep dropdown selection responsive even if server settings write fails
    }
  };
  for (const cfgId of ['cfgModel', 'cfgDrafter', 'cfgContext']) {
    $(cfgId).addEventListener('change', () => {
      void syncSelectedSettings();
    });
  }

  const startServeBtn = $('startServeBtn') as HTMLButtonElement;
  startServeBtn.addEventListener('click', () => {
    void runBusy(startServeBtn, async () => {
      const model = ($('cfgModel') as HTMLSelectElement).value;
      const drafter = ($('cfgDrafter') as HTMLSelectElement).value;
      const context_length = Number(($('cfgContext') as HTMLSelectElement).value) || 65536;
      showBanner(`Starting tokspur serve (${model}, drafter=${drafter})...`, 'warn');
      const res = await callServer('app_control', {
        operation: 'serve_start',
        params: { model, drafter, speed_preset: drafter === 'dflash2', context_length },
      });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      if (sc.ok) {
        showBanner(sc.message || 'tokspur server started.', sc.starting ? 'warn' : 'ok');
      } else {
        showBanner(sc.error || 'Could not start tokspur server.', 'err');
      }
    });
  });

  const stopServeBtn = $('stopServeBtn') as HTMLButtonElement;
  stopServeBtn.addEventListener('click', () => {
    void runBusy(stopServeBtn, async () => {
      showBanner('Stopping tokspur server...', 'warn');
      const res = await callServer('app_control', { operation: 'serve_stop', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      showBanner('tokspur server stopped.', 'ok');
    });
  });

  const pullWeightsBtn = $('pullWeightsBtn') as HTMLButtonElement;
  pullWeightsBtn.addEventListener('click', () => {
    void runBusy(pullWeightsBtn, async () => {
      const model = ($('cfgModel') as HTMLSelectElement).value;
      const drafter = ($('cfgDrafter') as HTMLSelectElement).value;
      showBanner(`Starting background tokspur pull (${model}, ${drafter})...`, 'warn');
      const res = await callServer('app_control', {
        operation: 'pull_start',
        params: { model, drafter: drafter === 'off' ? 'none' : drafter },
      });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      showBanner(sc.message || sc.error || 'Pull started.', sc.ok ? 'ok' : 'err');
    });
  });

  const attachStatusBtn = $('attachStatusBtn') as HTMLButtonElement;
  attachStatusBtn.addEventListener('click', () => {
    void runBusy(attachStatusBtn, async () => {
      if (!canUpdateContext || !currentState) return;
      await attachContextSafe(
        JSON.stringify(currentState, null, 2),
        `tokspur Status (${currentState.selected_model})`,
        'Live Apple Silicon Metal readiness & multi-client snapshot',
      );
      showBanner('Attached tokspur status to your next message.', 'ok');
    });
  });

  // Local Chat (supports button click + Cmd/Ctrl+Enter)
  const submitLocalChat = async (): Promise<void> => {
    const input = $('chatInput') as HTMLTextAreaElement;
    const prompt = input.value.trim();
    if (!prompt) {
      input.focus();
      return;
    }
    const btn = $('sendChatBtn') as HTMLButtonElement;
    await runBusy(btn, async () => {
      input.value = '';
      appendChatBubble('user', '127.0.0.1', prompt);
      const pendingEl = appendChatBubble('pending', 'Generating...', 'Running local Metal inference...');
      try {
        const res = await callServer('app_local_chat', { prompt });
        pendingEl.remove();
        const sc = res.structuredContent || {};
        if (!sc.ok) {
          appendChatBubble('assistant', 'Error', sc.error || 'Request failed');
        } else {
          const m = sc.metrics || {};
          const tps = m.tokens_per_second ? `${m.tokens_per_second} tok/s, ` : '';
          if (sc.cloud_redaction_enforced) {
            lastLocalReply = '';
            appendChatBubble(
              'assistant',
              `${tps}${m.elapsed_ms || 0} ms, cloud redacted`,
              `Output saved privately on Mac to ${sc.saved_output_to} (sha256: ${String(sc.response_sha256 || '').slice(0, 12)}).`,
            );
          } else {
            lastLocalReply = sc.ui_response || sc.response || '';
            appendChatBubble('assistant', `${tps}${m.elapsed_ms || 0} ms`, lastLocalReply);
          }
          applyCapabilities();
        }
      } catch (err: any) {
        pendingEl.remove();
        appendChatBubble('assistant', 'Error', err?.message || String(err));
      }
    });
  };

  $('sendChatBtn').addEventListener('click', () => {
    void submitLocalChat();
  });

  $('chatInput').addEventListener('keydown', (ev: KeyboardEvent) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
      ev.preventDefault();
      void submitLocalChat();
    }
  });

  $('clearChatBtn').addEventListener('click', () => {
    resetChatEmptyState();
    lastLocalReply = '';
    applyCapabilities();
  });

  const attachReplyBtn = $('attachReplyBtn') as HTMLButtonElement;
  attachReplyBtn.addEventListener('click', () => {
    void runBusy(attachReplyBtn, async () => {
      if (!canUpdateContext || !lastLocalReply) return;
      await attachContextSafe(
        lastLocalReply,
        'tokspur Local Inference Output',
        'Generated locally on Apple Silicon Metal',
      );
      showBanner('Attached local Metal output to your next message.', 'ok');
    });
  });

  // Contracts tab
  const runContract = (
    triggerBtn: HTMLButtonElement,
    tool: string,
    buildArgs: (p: string, q: string) => AnyRecord,
  ) => {
    const pathVal = ($('contractPath') as HTMLInputElement).value.trim();
    const paramVal = ($('contractParam') as HTMLInputElement).value.trim();
    if (!pathVal) {
      showBanner('Enter a local file or session directory path first.', 'warn');
      ($('contractPath') as HTMLInputElement).focus();
      return;
    }
    void runBusy(triggerBtn, async () => {
      $('contractResultLabel').textContent = `${tool}, running...`;
      $('contractResult').textContent = `Running ${tool}...`;
      const res = await callServer('app_contract_action', {
        tool,
        arguments: buildArgs(pathVal, paramVal),
      });
      const text = res.content?.[0]?.text || JSON.stringify(res.structuredContent || res, null, 2);
      $('contractResultLabel').textContent = `${tool}, ${res.isError ? 'error' : 'ready'}`;
      $('contractResult').textContent = text;
    });
  };

  const inspectDocBtn = $('inspectDocBtn') as HTMLButtonElement;
  inspectDocBtn.addEventListener('click', () =>
    runContract(inspectDocBtn, 'inspect_document', (path) => ({ path })),
  );
  const inspectClauseBtn = $('inspectClauseBtn') as HTMLButtonElement;
  inspectClauseBtn.addEventListener('click', () =>
    runContract(inspectClauseBtn, 'inspect_clause', (path, q) => ({ path, clause_id: q || '1' })),
  );
  const searchCorpusBtn = $('searchCorpusBtn') as HTMLButtonElement;
  searchCorpusBtn.addEventListener('click', () =>
    runContract(searchCorpusBtn, 'search_corpus', (corpus_path, q) => ({ corpus_path, query: q || 'agreement' })),
  );
  const reviewStatusBtn = $('reviewStatusBtn') as HTMLButtonElement;
  reviewStatusBtn.addEventListener('click', () =>
    runContract(reviewStatusBtn, 'review_status', (session_dir) => ({ session_dir })),
  );

  $('openDocPaneBtn').addEventListener('click', async () => {
    const pathVal = ($('contractPath') as HTMLInputElement).value.trim();
    if (!pathVal) {
      showBanner('Enter a local file path to open.', 'warn');
      ($('contractPath') as HTMLInputElement).focus();
      return;
    }
    let uri = pathVal;
    try {
      const resolved = await callServer('app_control', {
        operation: 'resolve_file_uri',
        params: { path: pathVal },
      });
      const rsc = resolved.structuredContent || {};
      if (rsc.ok && typeof rsc.uri === 'string') {
        if (rsc.exists === false) {
          showBanner(`File not found on disk: ${rsc.path}`, 'warn');
          return;
        }
        uri = rsc.uri;
      } else if (!pathVal.startsWith('file://')) {
        const encoded = pathVal
          .split('/')
          .map((seg) => encodeURIComponent(seg))
          .join('/');
        uri = encoded.startsWith('/') ? `file://${encoded}` : `file:///${encoded}`;
      }
    } catch {
      if (!pathVal.startsWith('file://')) {
        const encoded = pathVal
          .split('/')
          .map((seg) => encodeURIComponent(seg))
          .join('/');
        uri = encoded.startsWith('/') ? `file://${encoded}` : `file:///${encoded}`;
      }
    }
    try {
      const out: AnyRecord = await (app as any).request(
        {
          method: 'com.google.antigravity/toggle-aux-pane',
          params: { tabType: 'fileView', uri },
        },
        { parse: (v: unknown) => v },
      );
      if (out?.isError) {
        showBanner('Side-pane file view is only available in an active Antigravity workspace.', 'warn');
      }
    } catch {
      auxPaneSupported = false;
      applyCapabilities();
      showBanner('In-pane file preview is an Antigravity-specific extension (unavailable in this host).', 'warn');
    }
  });

  $('askAgentReviewBtn').addEventListener('click', async () => {
    if (!canMessageHost) return;
    const pathVal = ($('contractPath') as HTMLInputElement).value.trim();
    if (!pathVal) {
      showBanner('Enter a contract path first.', 'warn');
      ($('contractPath') as HTMLInputElement).focus();
      return;
    }
    try {
      await app.sendMessage({
        role: 'user',
        content: [
          {
            type: 'text',
            text: `Inspect and review the local contract at ${pathVal} using tokspur's local MCP tools.`,
          },
        ],
      });
    } catch (err: any) {
      showBanner(`Could not message host conversation: ${err?.message || err}`, 'err');
    }
  });

  // Clients & SDKs tab
  const startConnectorBtn = $('startConnectorBtn') as HTMLButtonElement;
  startConnectorBtn.addEventListener('click', () => {
    void runBusy(startConnectorBtn, async () => {
      showBanner('Starting ChatGPT Streamable HTTP connector...', 'warn');
      const res = await callServer('app_control', { operation: 'connector_start', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      const cPort = sc.connector?.port || sc.state?.connector?.port || 18083;
      showBanner(
        sc.ok ? `ChatGPT Streamable HTTP MCP live on 127.0.0.1:${cPort}/mcp (cloud redaction on).` : sc.error || 'Failed',
        sc.ok ? 'ok' : 'err',
      );
    });
  });

  const stopConnectorBtn = $('stopConnectorBtn') as HTMLButtonElement;
  stopConnectorBtn.addEventListener('click', () => {
    void runBusy(stopConnectorBtn, async () => {
      const res = await callServer('app_control', { operation: 'connector_stop', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      showBanner('Stopped ChatGPT Streamable HTTP connector.', 'ok');
    });
  });

  const startGatewayBtn = $('startGatewayBtn') as HTMLButtonElement;
  startGatewayBtn.addEventListener('click', () => {
    void runBusy(startGatewayBtn, async () => {
      showBanner('Starting Gemini /v1beta gateway...', 'warn');
      const res = await callServer('app_control', { operation: 'gateway_start', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      const gPort = sc.gateway?.port || sc.state?.gateway?.port || 18082;
      showBanner(sc.ok ? `Gemini /v1beta gateway is live on 127.0.0.1:${gPort}.` : sc.error || 'Failed', sc.ok ? 'ok' : 'err');
    });
  });

  const stopGatewayBtn = $('stopGatewayBtn') as HTMLButtonElement;
  stopGatewayBtn.addEventListener('click', () => {
    void runBusy(stopGatewayBtn, async () => {
      const res = await callServer('app_control', { operation: 'gateway_stop', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      showBanner('Stopped Gemini /v1beta gateway.', 'ok');
    });
  });

  const configureCliBtn = $('configureCliBtn') as HTMLButtonElement;
  configureCliBtn.addEventListener('click', () => {
    void runBusy(configureCliBtn, async () => {
      const res = await callServer('app_control', { operation: 'configure_cli', params: {} });
      const sc = res.structuredContent || {};
      if (sc.state) renderState(sc.state);
      showBanner('Updated ~/.gemini/antigravity-cli/settings.json for tokspur.', sc.ok ? 'ok' : 'err');
    });
  });
}

// Register MCP App lifecycle handlers BEFORE app.connect() so no initial notifications are missed.
app.ontoolinput = ({ arguments: args }: AnyRecord) => {
  if (args?.tab) switchTab(String(args.tab));
};

app.ontoolresult = (result: AnyRecord) => {
  const sc = result?.structuredContent;
  if (sc?.initialTab) switchTab(String(sc.initialTab));
  if (sc?.state) {
    renderState(sc.state);
  } else if (sc?.installed !== undefined) {
    renderState(sc);
  }
};

app.onhostcontextchanged = (ctx: AnyRecord) => {
  syncHostTheme(ctx);
};

async function boot(): Promise<void> {
  wireEvents();
  connectPromise = (async () => {
    try {
      await app.connect();
      hostConnected = true;
      return true;
    } catch {
      hostConnected = false;
      return false;
    }
  })();

  const connected = await connectPromise;
  if (connected) {
    syncHostTheme((app.getHostContext() as AnyRecord) || {});
    applyCapabilities();
    if (!currentState) {
      await refreshState();
    }
  }
}

void boot();

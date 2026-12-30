#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Zero-dependency `npx -y @tokspur/mcp` launcher for Cursor, VS Code, Claude, Windsurf, Cline, and Zed.
import { spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pyScript = resolve(here, 'tokspur_ag_mcp.py');
const pyBin = process.env.PYTHON || 'python3';

const child = spawn(pyBin, [pyScript, ...process.argv.slice(2)], {
  stdio: 'inherit',
  env: {
    ...process.env,
    PYTHONUNBUFFERED: '1',
    TOKSPUR_AUTO_UPDATE: '0',
  },
});

child.on('error', (err) => {
  process.stderr.write(`tokspur-mcp: failed to spawn ${pyBin}: ${err.message}\n`);
  process.exit(1);
});

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code ?? 0);
  }
});

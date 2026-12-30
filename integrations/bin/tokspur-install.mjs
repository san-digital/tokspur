#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Cross-IDE installer entrypoint (`npx -y -p @tokspur/mcp tokspur-install`).
import { spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const script = resolve(here, '..', 'scripts', 'install_hosts.py');
const pyBin = process.env.PYTHON || 'python3';

const child = spawn(pyBin, [script, ...process.argv.slice(2)], { stdio: 'inherit' });
child.on('exit', (code) => process.exit(code ?? 0));

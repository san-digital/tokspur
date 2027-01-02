import { build } from 'esbuild';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const MARKER = '<!-- INLINE_BUNDLE -->';

async function main() {
  const entry = path.join(root, 'ui', 'src', 'app.ts');
  const templatePath = path.join(root, 'ui', 'src', 'template.html');
  const outDir = path.join(root, 'ui', 'dist');
  const outFile = path.join(outDir, 'app.html');

  const result = await build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    format: 'iife',
    platform: 'browser',
    target: ['es2022'],
    minify: true,
  });

  const jsCode = result.outputFiles[0].text;
  const template = await fs.readFile(templatePath, 'utf8');
  if (!template.includes(MARKER)) {
    throw new Error(`Template ${templatePath} is missing ${MARKER}`);
  }

  // Escape closing script tags inside bundled JS so HTML parser never terminates <script> early.
  const safeJs = jsCode.replace(/<\/script>/gi, '<\\/script>');

  // Compile-check the exact inlined JS payload so minified syntax issues never ship.
  new vm.Script(safeJs, { filename: 'tokspur-app.inline.js' });

  // Always pass a function replacement so `$&` / `$'` sequences in minified code are not expanded!
  const html = template.replace(MARKER, () => `<script>${safeJs}</script>`);
  if (html.includes(MARKER)) {
    throw new Error(`Output ${outFile} still contains unreplaced ${MARKER}`);
  }

  await fs.mkdir(outDir, { recursive: true });
  await fs.writeFile(outFile, html, 'utf8');
  const stat = await fs.stat(outFile);
  console.log(`Built single-file MCP App: ${outFile} (${(stat.size / 1024).toFixed(1)} KiB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

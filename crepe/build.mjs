// Builds crepe/ from entry.js: run `npm install @milkdown/crepe@7.26.1 esbuild` here, then `node build.mjs`.
// Writes index.js (+ chunks/ that load on demand), index.css, fonts/ (KaTeX, woff2 only) and LICENSES.txt.
import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : here;
for (const old of ['index.js', 'index.css', 'chunks', 'fonts']) fs.rmSync(path.join(out, old), { recursive: true, force: true });

const result = await build({
  entryPoints: [path.join(here, 'entry.js')], bundle: true, format: 'esm', minify: true, splitting: true,
  external: ['vue'], loader: { '.woff2': 'file', '.woff': 'file', '.ttf': 'file' },
  assetNames: 'fonts/[name]', chunkNames: 'chunks/[name]-[hash]', entryNames: 'index',
  legalComments: 'none', metafile: true, outdir: out,
});

// Chromium (WebView2) uses the woff2 fonts, so the older woff and ttf copies are left out.
const css = path.join(out, 'index.css');
fs.writeFileSync(css, fs.readFileSync(css, 'utf8').replace(/,url\("?[^)"]*\.(woff|ttf)"?\) format\("(woff|truetype)"\)/g, ''));
for (const font of fs.readdirSync(path.join(out, 'fonts'))) {
  if (!font.endsWith('.woff2')) fs.rmSync(path.join(out, 'fonts', font));
}

const packages = new Set();
for (const input of Object.keys(result.metafile.inputs)) {
  const found = input.match(/node_modules\/((?:@[^/]+\/)?[^/]+)/g);
  if (found) packages.add(found.at(-1).replace('node_modules/', ''));
}
let notice = 'Third-party code bundled in crepe/ (built from entry.js with build.mjs). Vue itself comes from NiceGUI.\n';
for (const name of [...packages].sort()) {
  const dir = path.join('node_modules', name);
  const pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8'));
  const file = fs.readdirSync(dir).find((f) => /^(licen[cs]e|copying)(\.|$)/i.test(f));
  notice += `\n${'='.repeat(78)}\n${name} ${pkg.version} (${pkg.license || 'see below'})\n${'='.repeat(78)}\n`;
  notice += file ? fs.readFileSync(path.join(dir, file), 'utf8').trim() + '\n' : `License: ${pkg.license}\n`;
}
fs.writeFileSync(path.join(out, 'LICENSES.txt'), notice);
console.log(`built ${packages.size} packages into ${out}`);

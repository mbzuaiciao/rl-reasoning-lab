// Base R via the existing local WebR distribution. No installs or network calls.
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const [moduleArg] = process.argv.slice(2);
if (!moduleArg) throw new Error('Pass the existing WebR 0.6.1 dist/webr.mjs path');
const here = dirname(fileURLToPath(import.meta.url));
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected WebR 0.6.1');
const { WebR } = await import(pathToFileURL(resolve(moduleArg)).href);
const r = new WebR({ interactive: false });
await r.init();
try {
  await r.FS.mkdir('/qualification');
  for (const name of ['fixtures.csv', 'paired-tables.csv']) {
    await r.FS.writeFile(`/qualification/${name}`, new Uint8Array(await readFile(`${here}/${name}`)));
  }
  await r.evalRVoid(await readFile(`${here}/reference.R`, 'utf8'));
  for (const name of ['r-fixtures.tsv', 'r-power.tsv', 'r-intervals.tsv', 'r-fallback.tsv']) {
    await writeFile(`${here}/${name}`, await r.FS.readFile(`/qualification/${name}`));
  }
  const provenance = { backend: 'base R/stats on WebR CPU WebAssembly, not native R',
    R: await r.evalRString('R.version.string'), webr: pkg.version, node: process.version,
    wasm_sha256: createHash('sha256').update(await readFile(`${packageRoot}/dist/R.wasm`)).digest('hex') };
  await writeFile(`${here}/r-runtime.json`, JSON.stringify(provenance, null, 2) + '\n');
  console.log(JSON.stringify(provenance));
} finally { await r.close(); }

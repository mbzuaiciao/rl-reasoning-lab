// Existing CPU WebR only. Read old development profiles; write new evidence only.
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const [moduleArg] = process.argv.slice(2);
if (!moduleArg) throw new Error('Pass existing WebR 0.6.1 dist/webr.mjs');
const here = dirname(fileURLToPath(import.meta.url));
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected WebR 0.6.1');
const { WebR } = await import(pathToFileURL(resolve(moduleArg)).href);
const r = new WebR({ interactive: false });
await r.init();
try {
  await r.FS.mkdir('/qualification');
  await r.FS.writeFile('/qualification/paired-tables.csv', new Uint8Array(await readFile(`${here}/../fisher_r1_phase2_qualification/paired-tables.csv`)));
  await r.evalRVoid(await readFile(`${here}/reference.R`, 'utf8'));
  await writeFile(`${here}/r-intervals.tsv`, await r.FS.readFile('/qualification/r-intervals.tsv'));
  const provenance = { backend: 'base R/stats through CPU WebR WebAssembly, not native R',
    R: await r.evalRString('R.version.string'), webr: pkg.version, node: process.version,
    wasm_sha256: createHash('sha256').update(await readFile(`${packageRoot}/dist/R.wasm`)).digest('hex') };
  await writeFile(`${here}/r-runtime.json`, JSON.stringify(provenance, null, 2) + '\n');
  console.log(JSON.stringify(provenance));
} finally { await r.close(); }

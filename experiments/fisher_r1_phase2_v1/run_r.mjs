// CPU references only; no package installation, model, job or resource API.
import { readFile, writeFile, access } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const [moduleArg] = process.argv.slice(2);
if (!moduleArg) throw new Error('Pass existing WebR 0.6.1 dist/webr.mjs');
const here = dirname(fileURLToPath(import.meta.url));
const bank = `${here}/bank`;
for (const name of ['reference-r.tsv', 'tails-r.tsv', 'r-runtime.json']) {
  try { await access(`${bank}/private/${name}`); throw new Error('Reference attempt already exists; preserve evidence'); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
}
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected WebR 0.6.1');
const { WebR } = await import(pathToFileURL(resolve(moduleArg)).href);
const r = new WebR({ interactive: false });
await r.init();
try {
  await r.FS.mkdir('/bank');
  await r.FS.mkdir('/bank/public');
  const index = await readFile(`${bank}/private/index.tsv`);
  await r.FS.writeFile('/bank/index.tsv', new Uint8Array(index));
  const hashes = {};
  for (const line of index.toString('utf8').trim().split('\n').slice(1)) {
    const [id, , expected] = line.split('\t');
    if (!/^p2t\d{4}$/.test(id)) throw new Error('Invalid task ID');
    const bytes = await readFile(`${bank}/public/${id}/dataset.csv`);
    const hash = createHash('sha256').update(bytes).digest('hex');
    if (hash !== expected) throw new Error('Input digest mismatch');
    hashes[id] = hash;
    await r.FS.mkdir(`/bank/public/${id}`);
    await r.FS.writeFile(`/bank/public/${id}/dataset.csv`, new Uint8Array(bytes));
    if (!Buffer.from(await r.FS.readFile(`/bank/public/${id}/dataset.csv`)).equals(bytes)) throw new Error('R input byte mismatch');
  }
  await r.FS.writeFile('/bank/tail-fixtures.tsv', new Uint8Array(await readFile(`${bank}/private/tail-fixtures.tsv`)));
  await r.evalRVoid(await readFile(`${here}/reference.R`, 'utf8'));
  for (const name of ['reference-r.tsv', 'tails-r.tsv']) {
    await writeFile(`${bank}/private/${name}`, await r.FS.readFile(`/bank/${name}`), { flag: 'wx' });
  }
  const provenance = { backend: 'base R/stats on CPU WebR WebAssembly, not native R',
    R: await r.evalRString('R.version.string'), webr: pkg.version, node: process.version,
    wasm_sha256: createHash('sha256').update(await readFile(`${packageRoot}/dist/R.wasm`)).digest('hex'),
    inputs_sha256: hashes };
  await writeFile(`${bank}/private/r-runtime.json`, JSON.stringify(provenance, null, 2)+'\n', {flag:'wx'});
  console.log(JSON.stringify({R:provenance.R, inputs_verified:Object.keys(hashes).length}));
} finally { await r.close(); }

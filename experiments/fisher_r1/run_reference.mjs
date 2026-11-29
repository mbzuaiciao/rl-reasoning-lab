// CPU reference bridge only: no model APIs, serving, or generated-code execution.
import { readFile, writeFile, access } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { createHash } from 'node:crypto';
import { pathToFileURL, fileURLToPath } from 'node:url';
const [bankArg, moduleArg] = process.argv.slice(2);
if (!bankArg || !moduleArg) throw new Error('Usage: node run_reference.mjs BANK WEBR_MODULE');
const bank = resolve(bankArg);
try {
  await access(`${bank}/freeze.json`);
  throw new Error('Frozen bank: refusing to overwrite references');
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected pinned WebR 0.6.1');
const { WebR } = await import(pathToFileURL(resolve(moduleArg)).href);
const webR = new WebR({ interactive: false });
await webR.init();
try {
  const index = await readFile(`${bank}/private/index.tsv`, 'utf8');
  const inputHash = createHash('sha256').update(index);
  await webR.FS.mkdir('/bank');
  await webR.FS.mkdir('/bank/private');
  await webR.FS.mkdir('/bank/public');
  await webR.FS.writeFile('/bank/private/index.tsv', new TextEncoder().encode(index));
  for (const line of index.trim().split('\n').slice(1)) {
    const [id, , csv] = line.split('\t');
    await webR.FS.mkdir(`/bank/public/${id}`);
    const bytes = await readFile(`${bank}/${csv}`);
    inputHash.update(bytes);
    await webR.FS.writeFile(`/bank/${csv}`, new Uint8Array(bytes));
  }
  const here = dirname(fileURLToPath(import.meta.url));
  const source = await readFile(`${here}/reference.R`, 'utf8');
  await webR.evalRVoid(`bank_root <- "/bank"\n${source}`);
  for (const name of ['r_reference.tsv', 'r_version.txt']) {
    await writeFile(`${bank}/private/${name}`, await webR.FS.readFile(`/bank/private/${name}`));
  }
  const runtime = { backend: 'WebR CPU WebAssembly', webr: pkg.version, node: process.version,
    inputs_sha256: inputHash.digest('hex'),
    R_source_sha256: createHash('sha256').update(source).digest('hex'),
    wasm_sha256: createHash('sha256').update(await readFile(`${packageRoot}/dist/R.wasm`)).digest('hex') };
  await writeFile(`${bank}/private/r_runtime.json`, JSON.stringify(runtime, null, 2) + '\n');
  console.log(await webR.evalRString('R.version.string'));
} finally {
  await webR.close();
}

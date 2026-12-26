// Reuse the qualified, unmodified base-R t.test oracle with the new fixed raw vectors.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const [moduleArg] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const output = `${here}/reference-check`;
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected installed WebR 0.6.1');
await mkdir(output); // No overwrite.
const bytes = await readFile(`${here}/reference-fixtures.json`);
let tsv = 'id\tgroup\tpaired\tvalue\n';
for (const f of JSON.parse(bytes).fixtures) {
  for (const group of ['x', 'y']) {
    for (const value of f[group]) {
      tsv += `${f.id}\t${group}\t${Number(f.summary.design === 'paired_gaussian')}\t${value}\n`;
    }
  }
}
const { WebR } = await import(pathToFileURL(resolve(moduleArg)).href);
const webR = new WebR({ interactive: false });
await webR.init();
try {
  await webR.FS.mkdir('/qualification');
  await webR.FS.writeFile('/qualification/raw.tsv', new TextEncoder().encode(tsv));
  const source = await readFile(`${here}/../statistical_verifier/reference.R`);
  await webR.evalRVoid(new TextDecoder().decode(source));
  for (const name of ['r_reference.tsv', 'r_version.txt']) {
    await writeFile(`${output}/${name}`, await webR.FS.readFile(`/qualification/${name}`));
  }
  const sha = b => createHash('sha256').update(b).digest('hex');
  await writeFile(`${output}/raw.tsv`, tsv);
  await writeFile(`${output}/runtime.json`, JSON.stringify({
    backend: 'WebR CPU WebAssembly', webr: pkg.version, node: process.version,
    fixtures_sha256: sha(bytes), R_source_sha256: sha(source),
    bridge_sha256: sha(await readFile(fileURLToPath(import.meta.url))),
    wasm_sha256: sha(await readFile(`${packageRoot}/dist/R.wasm`)),
    raw_tsv_sha256: sha(tsv),
    reference_sha256: sha(await readFile(`${output}/r_reference.tsv`)),
  }, null, 2) + '\n');
  console.log(await webR.evalRString('R.version.string'));
} finally { await webR.close(); }

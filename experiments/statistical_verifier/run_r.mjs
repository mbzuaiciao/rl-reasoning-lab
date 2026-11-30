// Fixed fixture-only R bridge; reuses an explicitly supplied installed WebR.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
const [moduleArg, outputArg] = process.argv.slice(2);
if (!moduleArg || !outputArg) throw new Error('Usage: node run_r.mjs WEBR_MODULE NEW_OUTPUT_DIR');
const here = dirname(fileURLToPath(import.meta.url));
const output = resolve(outputArg);
await mkdir(output); // Never overwrite an existing qualification run.
const packageRoot = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${packageRoot}/package.json`, 'utf8'));
if (pkg.version !== '0.6.1') throw new Error('Expected cached WebR 0.6.1');
const fixturesBytes = await readFile(`${here}/fixtures.json`);
const fixtures = JSON.parse(fixturesBytes).fixtures;
let tsv = 'id\tgroup\tpaired\tvalue\n';
for (const f of fixtures) {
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
  const source = await readFile(`${here}/reference.R`);
  await webR.evalRVoid(new TextDecoder().decode(source));
  for (const name of ['r_reference.tsv', 'r_version.txt']) {
    await writeFile(`${output}/${name}`, await webR.FS.readFile(`/qualification/${name}`));
  }
  const sha = bytes => createHash('sha256').update(bytes).digest('hex');
  const metadata = {
    backend: 'WebR CPU WebAssembly', webr: pkg.version, node: process.version,
    fixtures_sha256: sha(fixturesBytes), R_source_sha256: sha(source),
    bridge_sha256: sha(await readFile(fileURLToPath(import.meta.url))),
    wasm_sha256: sha(await readFile(`${packageRoot}/dist/R.wasm`)),
    raw_tsv_sha256: sha(tsv),
    reference_sha256: sha(await readFile(`${output}/r_reference.tsv`)),
  };
  await writeFile(`${output}/runtime.json`, JSON.stringify(metadata, null, 2) + '\n');
  console.log(await webR.evalRString('R.version.string'));
  console.log(`Independent R results: ${output}`);
} finally {
  await webR.close();
}

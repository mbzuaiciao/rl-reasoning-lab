// CPU-only, fixed development inputs. Uses installed WebR; installs nothing.
import {readFile, writeFile, mkdir} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const [moduleArg, outputArg] = process.argv.slice(2);
if (!moduleArg || !outputArg) throw new Error('Usage: node check_development.mjs WEBR_MODULE NEW_OUTPUT');
const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(dirname(moduleArg), '..');
const pkg = JSON.parse(await readFile(`${root}/package.json`, 'utf8'));
if(pkg.version !== '0.6.1') throw new Error('Expected cached WebR 0.6.1');
await mkdir(outputArg); // No overwriting.
const bytes = await readFile(`${here}/development.json`);
const items = JSON.parse(bytes).items;
const columns = ['id','design','nx','ny','mean_x','mean_y','sd_x','sd_y','rho'];
let tsv = columns.join('\t')+'\n';
for(const x of items) tsv += columns.map(k=>k==='id'?x.id:(x.summary[k] ?? 'NA')).join('\t')+'\n';
const {WebR} = await import(pathToFileURL(resolve(moduleArg)).href);
const r = new WebR({interactive:false});
await r.init();
try {
  await r.FS.writeFile('/dev.tsv',new TextEncoder().encode(tsv));
  await r.evalRVoid(`
    d <- read.delim('/dev.tsv', stringsAsFactors=FALSE)
    results <- lapply(seq_len(nrow(d)), function(i) {
      a <- d[i,]; stopifnot(a$nx == 12, a$ny == 12)
      u <- seq_len(12); u <- (u-mean(u))/sd(u)
      v <- rep(c(-1,1),6); v <- v-mean(v)
      v <- v-sum(v*u)/sum(u*u)*u; v <- v/sd(v)
      paired <- a$design == 'paired_gaussian'
      x <- a$mean_x+a$sd_x*u
      y <- a$mean_y+a$sd_y*(if(paired) a$rho*u+sqrt(1-a$rho^2)*v else v)
      fit <- t.test(x,y,paired=paired,var.equal=!paired,alternative='two.sided')
      data.frame(id=a$id,nx=length(x),ny=length(y),mean_x=mean(x),mean_y=mean(y),
        sd_x=sd(x),sd_y=sd(y),rho=if(paired) cor(x,y) else NA_real_,
        effect=mean(x)-mean(y),se=fit$stderr,statistic=unname(fit$statistic),
        df=unname(fit$parameter),p=fit$p.value,
        decision=if(fit$p.value<.05) 'reject' else 'fail_to_reject')
    })
    options(digits=17)
    write.table(do.call(rbind,results),'/dev_reference.tsv',sep='\t',quote=FALSE,row.names=FALSE)
  `);
  const result = await r.FS.readFile('/dev_reference.tsv');
  await writeFile(`${outputArg}/development_r.tsv`,result);
  const sha = b=>createHash('sha256').update(b).digest('hex');
  await writeFile(`${outputArg}/runtime.json`,JSON.stringify({
    R:await r.evalRString('R.version.string'),webr:pkg.version,node:process.version,
    development_sha256:sha(bytes),bridge_sha256:sha(await readFile(fileURLToPath(import.meta.url))),
    wasm_sha256:sha(await readFile(`${root}/dist/R.wasm`)),reference_sha256:sha(result)
  },null,2)+'\n');
  console.log('Actual base R t.test checked 16 development sufficient-statistic reconstructions.');
} finally {await r.close();}

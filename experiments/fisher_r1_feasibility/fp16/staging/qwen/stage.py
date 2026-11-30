"""CPU-only pinned checkpoint staging and FP16 cast-finiteness check; no inference."""
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
REQUIREMENTS = ''
work = Path('/kaggle/working')
report = {'model': MODEL, 'revision': REVISION, 'gpu_requested': False,
          'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'STAGING'}
start = time.monotonic()
def save():
    report['elapsed_seconds'] = time.monotonic()-start
    (work/'staging-receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
try:
    save()
    if REQUIREMENTS:
        (work/'offline-requirements.txt').write_text(REQUIREMENTS)
        (work/'wheels').mkdir()
        with (work/'wheel-download.log').open('w') as log:
            r=subprocess.run([sys.executable,'-m','pip','download','--no-deps','--only-binary=:all:',
                              '--dest',str(work/'wheels'),'-r',str(work/'offline-requirements.txt')],
                             stdout=log,stderr=subprocess.STDOUT,timeout=600)
        if r.returncode: raise RuntimeError('Pinned offline wheel download failed; inspect wheel-download.log')
        report['wheel_bytes']=sum(p.stat().st_size for p in (work/'wheels').glob('*'))
        save()
    from huggingface_hub import snapshot_download, model_info
    assert model_info(MODEL,revision=REVISION,token=False).sha==REVISION
    dest=work/'checkpoint'
    snapshot_download(MODEL,revision=REVISION,local_dir=dest,token=False,max_workers=4,
                      allow_patterns=['*.safetensors','*.json','*.txt','*.model','*.jinja','merges.txt'])
    report['checkpoint_bytes']=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
    # Remove staging-only download receipts, never any model tensor.
    import shutil
    shutil.rmtree(dest/'.cache',ignore_errors=True)
    if sum(p.stat().st_size for p in work.rglob('*') if p.is_file())>20_000_000_000:
        raise RuntimeError('Staging output exceeds conservative 20 GB export ceiling')
    save()
    import torch
    from safetensors import safe_open
    count=0;nonfinite_source=0;nonfinite_cast=0;underflow=0;maximum=0.0
    for p in sorted(dest.glob('*.safetensors')):
        with safe_open(str(p),framework='pt',device='cpu') as f:
            for key in f.keys():
                tensor=f.get_tensor(key).reshape(-1)
                for chunk in tensor.split(4_000_000):
                    y=chunk.to(torch.float16)
                    count+=chunk.numel()
                    nonfinite_source+=int((~torch.isfinite(chunk)).sum())
                    nonfinite_cast+=int((~torch.isfinite(y)).sum())
                    underflow+=int(((chunk!=0)&(y==0)).sum())
                    maximum=max(maximum,float(chunk.abs().max()))
                del tensor
    report['conversion']={'torch':torch.__version__,'elements':count,'nonfinite_source':nonfinite_source,
                           'nonfinite_fp16':nonfinite_cast,'nonzero_to_zero':underflow,'max_source_abs':maximum,
                           'scope':'CPU cast check only; no model loading, forward pass or inference. Original BF16 weights retained.'}
    report['files']={str(p.relative_to(work)):{'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()}
                     for p in sorted(work.rglob('*')) if p.is_file() and p.suffix in ('.safetensors','.whl','.json','.txt','.model','.jinja') and p.name!='staging-receipt.json'}
    report['status']='STAGED_CAST_FINITE' if nonfinite_source==0 and nonfinite_cast==0 else 'BLOCKED_NONFINITE_CHECKPOINT_CAST'
except Exception as e:
    report['status']='BLOCKED_CPU_STAGING'
    report['error']=type(e).__name__+': '+str(e)
finally:
    report['finished_utc']=datetime.now(timezone.utc).isoformat()
    save()

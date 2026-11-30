"""CPU-only pinned checkpoint staging and FP16 cast-finiteness check; no inference."""
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODEL = 'May2222/Fisher-R1-7B'
REVISION = '9da72c15ac1420737e6d1283d99a3b76138f7dc5'
REQUIREMENTS = 'PyNvVideoCodec==2.0.4\nagent-detector==2.0.0\nanthropic==2.14.0\napache-tvm-ffi==0.1.10\nastor==0.8.1\ncbor2==6.3.0\ncompressed-tensors==0.17.0\ncuda-tile==1.8.1\ndepyf==0.20.0\ndetect-installer==0.2.1\nfastapi==0.136.3\nfastapi-cli==0.0.34\nfastapi-cloud-cli==0.28.1\nfastar==0.12.0\nfastsafetensors==0.5.0\nflashinfer-python==0.6.14\nhumming-kernels==0.1.10\nijson==3.6.0\ninteregular==0.3.3\nlark==1.2.2\nllguidance==1.7.6\nllvmlite==0.47.0\nlm-format-enforcer==0.11.3\nloguru==0.8.0\nmcp==2.3.0\nmcp-types==2.3.0\nmistral_common==1.13.1\nmodel-hosting-container-standards==0.1.16\nmsgspec==0.23.0\nnumba==0.65.0\nnvidia-cuda-nvdisasm==13.5.37\nnvidia-cudnn-frontend==1.28.0\nnvidia-cutlass-dsl==4.6.0\nnvidia-cutlass-dsl-libs-base==4.6.0\nnvidia-cutlass-dsl-libs-core==4.6.0\nnvidia-cutlass-dsl-libs-cu12==4.6.0\nnvidia-cutlass-dsl-libs-cu13==4.6.0\nnvtx==0.2.15\nopenai-harmony==0.0.8\nopentelemetry-api==1.45.2\nopentelemetry-exporter-http-transport==0.66b2\nopentelemetry-exporter-otlp==1.45.2\nopentelemetry-exporter-otlp-common==0.66b2\nopentelemetry-exporter-otlp-proto-common==1.45.2\nopentelemetry-exporter-otlp-proto-grpc==1.45.2\nopentelemetry-exporter-otlp-proto-http==1.45.2\nopentelemetry-proto==1.45.2\nopentelemetry-sdk==1.45.2\nopentelemetry-semantic-conventions==0.66b2\nopentelemetry-semantic-conventions-ai==0.5.1\noutlines_core==0.2.14\npartial-json-parser==0.2.1.1.post7\nprometheus-fastapi-instrumentator==8.1.0\nprotobuf==6.33.6\npybase64==1.5.2\npycountry==26.2.16\npydantic-extra-types==2.11.1\npyelftools==0.33\nquack-kernels==0.6.3\nrich-toolkit==0.20.6\nrignore==0.8.1\nsetproctitle==1.3.8\nsetuptools==80.10.2\nsse-starlette==3.7.1\nsupervisor==4.3.0\ntilelang==0.1.9\ntokenspeed-mla==0.1.8\ntokenspeed-triton==3.9.10.post20261028\ntorch-c-dlpack-ext==0.1.5\ntorchcodec==0.17.0\nvllm==0.26.0\nxgrammar==0.2.7\nz3-solver==4.15.4.0\n'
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

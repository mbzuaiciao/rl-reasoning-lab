"""Standard vLLM package/FP16 preflight only; no model weights or inference."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

out = Path('/kaggle/working/backend-runtime.json')
started = time.monotonic()
r = {'started_utc': datetime.now(timezone.utc).isoformat(), 'vllm_pin': '0.26.0',
     'model_weights_downloaded': False, 'model_inference_executed': False}

def save():
    r['elapsed_seconds'] = time.monotonic() - started
    out.write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps(r), flush=True)

try:
    r['disk_before'] = subprocess.run(['df', '-B1', '/', '/kaggle/working', '/tmp'], capture_output=True, text=True).stdout
    save()
    log = Path('/kaggle/working/vllm-install.log')
    with log.open('w') as f:
        p = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', 'vllm==0.26.0'],
                           stdout=f, stderr=subprocess.STDOUT, timeout=360)
    r['install_returncode'] = p.returncode
    save()
    if p.returncode:
        r['status'] = 'BLOCKED_STANDARD_BACKEND_INSTALL'
    else:
        code = '''
import json, torch, vllm
from vllm.platforms import current_platform
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
r={'torch':torch.__version__,'cuda':torch.version.cuda,'vllm':vllm.__version__,'gpus':[]}
current_platform.check_if_supports_dtype(torch.float16)
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        a=torch.ones((32,32),device=f'cuda:{i}',dtype=torch.float16)
        b=a@a
        torch.cuda.synchronize()
        r['gpus'].append({'index':i,'fp16_matmul_finite':bool(torch.isfinite(b).all()),
                         'value':b[0,0].item(),'memory_allocated':torch.cuda.memory_allocated(i),
                         'memory_reserved':torch.cuda.memory_reserved(i)})
print('BACKEND_RECEIPT '+json.dumps(r))
'''
        p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120,
                           env={**os.environ, 'VLLM_NO_USAGE_STATS':'1','DO_NOT_TRACK':'1'})
        r['backend_returncode'] = p.returncode
        r['backend_stdout'] = p.stdout[-20000:]
        r['backend_stderr'] = p.stderr[-20000:]
        r['status'] = 'BACKEND_IMPORT_AND_FP16_OBSERVED' if p.returncode == 0 else 'BLOCKED_BACKEND_IMPORT_OR_FP16'
except Exception as e:
    r['status'] = 'BLOCKED_BACKEND_PREFLIGHT'
    r['error'] = type(e).__name__ + ': ' + str(e)
finally:
    r['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save()

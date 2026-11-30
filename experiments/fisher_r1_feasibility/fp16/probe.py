"""Bounded environment probe only: no weights, model execution or benchmark inputs."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

started = time.monotonic()
receipt = {"started_utc": datetime.now(timezone.utc).isoformat(),
           "purpose": "environment preflight; no model execution",
           "python": platform.python_version(), "packages": {}, "checks": {}}
output = Path('/kaggle/working/fp16-runtime.json')

def save():
    receipt['elapsed_seconds'] = time.monotonic() - started
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)

def command(argv, timeout=30, input_text=None):
    r = subprocess.run(argv, input=input_text, capture_output=True, text=True, timeout=timeout)
    return {'returncode': r.returncode, 'stdout': r.stdout[-12000:], 'stderr': r.stderr[-4000:]}

try:
    # Do not enumerate environment variables or authentication material.
    receipt['inputs_top_level_count'] = len(list(Path('/kaggle/input').iterdir()))
    receipt['checks']['no_attached_inputs'] = receipt['inputs_top_level_count'] == 0
    for pkg in ['torch', 'vllm', 'triton', 'transformers', 'ray', 'accelerate']:
        try:
            receipt['packages'][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            receipt['packages'][pkg] = None
    receipt['nvidia_smi'] = command(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap', '--format=csv,noheader,nounits'])
    receipt['gpu_topology'] = command(['nvidia-smi', 'topo', '-m'])
    receipt['r_executable'] = shutil.which('R')
    if receipt['r_executable']:
        receipt['r_roundtrip'] = command([receipt['r_executable'], '--no-save', '--no-restore', '--quiet', '--slave'], input_text='cat(R.version.string,"\\n"); library(stats); cat("R_TOOL_OK",sum(1:4),"\\n"); q()\n')
    else:
        receipt['r_roundtrip'] = None
    receipt['checks']['r_available'] = bool(receipt['r_executable'])
    save()
    import torch
    receipt['torch_cuda_version'] = torch.version.cuda
    receipt['gpu_count'] = torch.cuda.device_count()
    receipt['devices'] = []
    for i in range(receipt['gpu_count']):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        receipt['devices'].append({'index': i, 'name': p.name, 'capability': [p.major, p.minor],
                                   'total_bytes': total, 'free_bytes_after_context': free,
                                   'allocated_bytes': torch.cuda.memory_allocated(i),
                                   'reserved_bytes': torch.cuda.memory_reserved(i)})
    receipt['checks']['two_t4s'] = receipt['gpu_count'] == 2 and all('T4' in d['name'] for d in receipt['devices'])
    receipt['host_memory'] = command(['free', '-b'])
    receipt['disk'] = command(['df', '-B1', '/kaggle/working', '/dev/shm'])
    receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['status'] = 'ENVIRONMENT_OBSERVED_NOT_MODEL_ADMITTED'
except Exception as exc:
    receipt['status'] = 'PROBE_ERROR'
    receipt['error'] = type(exc).__name__ + ': ' + str(exc)
finally:
    save()

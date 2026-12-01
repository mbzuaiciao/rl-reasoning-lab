"""Assemble only the approved runtime/dev bytes; no job submission or bank data."""

import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
RUNTIME = HERE.parents[1] / "fisher_r1_phase2_runtime"
FROZEN = HERE.parents[1] / "fisher_r1_phase2_v1"
files = {
    name: (RUNTIME / name).read_bytes()
    for name in (
        "runtime.py",
        "backend.py",
        "r_tool.py",
        "sandbox.sh",
        "interface.py",
        "isolation-probes.R",
        "dev/independent.csv",
        "dev/independent.txt",
        "dev/paired.csv",
        "dev/paired.txt",
    )
}
files["driver.py"] = (HERE / "driver.py").read_bytes()
files["system-prompt.txt"] = (FROZEN / "system-prompt.txt").read_bytes()
bundle = {
    n: {"sha256": hashlib.sha256(data).hexdigest(), "base64": base64.b64encode(data).decode()}
    for n, data in files.items()
}
wrapper = '''"""Single authorized Kaggle T4x2 technical smoke; no retry or scored inputs."""
import base64,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
SUBMITTED_EPOCH = __SUBMITTED_EPOCH__
BUNDLE = __BUNDLE__
os.umask(0o077)
root=Path('/kaggle/working/private-host');root.mkdir(mode=0o700)
package=root/'experiments/fisher_r1_phase2_runtime';package.mkdir(parents=True,mode=0o700)
receipt={'started_epoch':time.time(),'status':'BOOTSTRAP','submitted_epoch':SUBMITTED_EPOCH}
child=None
def save():
    Path('/kaggle/working/smoke-bootstrap.json').write_text(json.dumps(receipt,indent=2)+'\\n')
try:
    for name,item in BUNDLE.items():
        data=base64.b64decode(item['base64'])
        assert hashlib.sha256(data).hexdigest()==item['sha256']
        dest=package/name;dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700);dest.write_bytes(data)
    receipt['payload_sha256']={n:i['sha256'] for n,i in BUNDLE.items()};save()
    left=SUBMITTED_EPOCH+4680-time.time()
    assert left>4500,'Queue consumed the conservative full-smoke/shutdown allowance'
    env={**os.environ,'SMOKE_SUBMITTED_EPOCH':str(SUBMITTED_EPOCH),
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','DO_NOT_TRACK':'1'}
    with Path('/kaggle/working/driver.log').open('x') as stream:
        child=subprocess.Popen([sys.executable,'-u','-m','experiments.fisher_r1_phase2_runtime.driver'],
                               cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        receipt['driver_pid']=child.pid;save()
        child.wait(timeout=left)
        receipt['driver_returncode']=child.returncode
        assert child.returncode==0,'Driver exited abnormally'
    receipt['status']='DRIVER_TERMINAL'
except BaseException as e:
    receipt['status']='NO_GO';receipt['error']=type(e).__name__+': '+str(e);receipt['traceback']=traceback.format_exc()
finally:
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
    receipt['finished_epoch']=time.time();save()
'''
(HERE / "submission/run.py.template").write_text(wrapper.replace("__BUNDLE__", repr(bundle)))
manifest = {n: i["sha256"] for n, i in bundle.items()}
(HERE / "payload-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
metadata = {
    "id": "chingchao/fisher-r1-phase2-technical-smoke",
    "title": "Fisher R1 Phase2 Technical Smoke",
    "code_file": "run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": False,
    "docker_image_pinning_type": "original",
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
    "dataset_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "kernel_sources": [
        "chingchao/fisher-r1-fp16-stage-qwen",
        "chingchao/fisher-r1-fp16-stage-fisher",
    ],
}
(HERE / "submission/kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(
    "Prepared 12 allowlisted runtime/dev files; no bank, references, private review or scored seeds."
)

"""Operator-only status watch: 15-minute checks; no inference or result analysis."""
import json, time, threading
from datetime import datetime, timezone
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
ROOT=Path(__file__).resolve().parent
attempt=json.loads((ROOT/'attempt.json').read_text())
api=KaggleApi();api.authenticate()
ref='chingchao/fisher-r1-scored-comparison'
deadline=attempt['submitted_epoch']+19800
finished=threading.Event()
def cancel(reason):
    req=ApiCancelKernelSessionRequest();req.kernel_session_id=attempt['kernel_session_id']
    event={'utc':datetime.now(timezone.utc).isoformat(),'reason':reason,'kernel_session_id':req.kernel_session_id}
    (ROOT/'cancellation.json').write_text(json.dumps(event,indent=2)+'\n')
    with api.build_kaggle_client() as client:client.kernels.kernels_api_client.cancel_kernel_session(req)
def watchdog():
    if not finished.wait(max(0,deadline-time.time())):
        cancel('Conservative two-device allocation/controller deadline reached')
threading.Thread(target=watchdog,daemon=True).start()
try:
    while True:
        try:
            status=api.kernels_status(ref)
            quota=api.quota_view().gpu_quota
            event={'utc':datetime.now(timezone.utc).isoformat(),'status':status.status.name,'failure_message':status.failure_message,'elapsed_since_submission_seconds':time.time()-attempt['submitted_epoch'],'quota_used_seconds':quota.time_used.total_seconds(),'quota_reserved_seconds':quota.time_reserved.total_seconds(),'paid_scaling_enabled':quota.is_pay_to_scale_enabled}
            with (ROOT/'monitor.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            if status.status.name not in ('QUEUED','RUNNING'):
                (ROOT/'terminal.json').write_text(json.dumps(event,indent=2)+'\n');print(json.dumps(event),flush=True);break
            if quota.is_pay_to_scale_enabled:
                cancel('Paid allocation is not authorized');print('MATERIAL_BLOCKER: paid scaling enabled',flush=True);break
        except Exception as e:
            cancel('Loss of status/resource visibility: '+type(e).__name__)
            raise
        if time.time()>=deadline:
            print('CONTROLLER_DEADLINE: cancellation requested by watchdog',flush=True);break
        finished.wait(min(900,max(0,deadline-time.time())))
finally:finished.set()

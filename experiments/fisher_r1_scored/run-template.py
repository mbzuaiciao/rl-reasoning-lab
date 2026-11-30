"""Authorized scored run: unchanged PR40 prompt/backend with input-only staging.
Budget guards use time only. Scientific references/scoring remain off the runtime.
"""
import hashlib
import importlib.util
import json
import math
import statistics
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = __EXPECTED__
PLAN = __PLAN__
SUBMITTED_EPOCH = __SUBMITTED_EPOCH__
SESSION_EPOCH = 1796005805.449791
os.umask(0o077)
WORK=Path('/kaggle/working/private-results'); WORK.mkdir(mode=0o700,exist_ok=True)
INPUT=Path('/kaggle/input'); started=time.monotonic()
report={'started_utc':datetime.now(timezone.utc).isoformat(),'models':[], 'status':'PREFLIGHT',
        'precision':'float16','pipeline_parallel_size':2,'tensor_parallel_size':1,
        'context_tokens':24576,'scored_tasks_executed':0,'trajectories_started':0,'task_order':PLAN['task_order'],'budget_events':[],'infrastructure_failures':[]}
stop_monitor=threading.Event()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save():
    report['elapsed_seconds']=time.monotonic()-started
    (WORK/'scored-receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'elapsed_seconds':report['elapsed_seconds'],'trajectories_started':report['trajectories_started']}),flush=True)
def gpu_monitor():
    with (WORK/'gpu-memory.csv').open('w') as f:
        while not stop_monitor.is_set():
            p=subprocess.run(['nvidia-smi','--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            f.write(p.stdout);f.flush();stop_monitor.wait(1)
trajectory_expired=False
def alarm_handler(*_):
    global trajectory_expired
    trajectory_expired=True
    raise TimeoutError('720-second trajectory wall cap')
class BudgetStop(Exception):pass
def budget_guard():
    elapsed=time.time()-SUBMITTED_EPOCH
    remaining_device=PLAN['remaining_device_gpu_seconds']-2*elapsed
    remaining_wall=16*3600-PLAN['prior_wall_seconds']-(time.time()-SESSION_EPOCH)
    effective_elapsed_left=min(remaining_device/2-120,19200-elapsed-120,remaining_wall-120)
    future=0
    details={}
    for label in PLAN['model_order']:
        records=[t for m in report['models'] if m['model']==label for t in m['trajectories'] if 'wall_seconds' in t]
        measured=[t['wall_seconds'] for t in records if t.get('availability')!='infrastructure_missing']
        rate=PLAN['initial_smoke_means_seconds'][label]
        if len(measured)>=4:rate=max(rate,statistics.mean(measured))
        left=96-len(records)
        future+=left*rate
        details[label]={'completed_attempts':len(records),'remaining':left,'forecast_seconds_each':rate}
        if not any(m['model']==label for m in report['models']):future+=PLAN['initial_load_means_seconds'][label]
        if left:future+=30
    projected=1.25*(future+120)
    event={'elapsed_since_submission':elapsed,'remaining_device_gpu_seconds':remaining_device,'projected_remaining_device_gpu_seconds':2*projected,'remaining_effective_elapsed_seconds':effective_elapsed_left,'per_model':details}
    report['budget_events'].append(event)
    if projected>effective_elapsed_left or effective_elapsed_left<840:
        save()
        raise BudgetStop('Remaining workload/capped trajectory cannot fit approved remaining allocation with headroom and shutdown reserve')
signal.signal(signal.SIGALRM,alarm_handler)
server=None
try:
    mounts={}
    for filename in ['staging-receipt.json','inputs-receipt.json']:
        for p in INPUT.rglob(filename):
            h=digest(p)
            if h in EXPECTED.values():mounts[h]=p.parent
    assert set(mounts)==set(EXPECTED.values()),'Missing or changed admitted artifact receipts'
    helpers_root=mounts[EXPECTED['inputs']]
    ir=json.loads((helpers_root/'inputs-receipt.json').read_text())
    for name,x in ir['files'].items():assert digest(helpers_root/name)==x['sha256'],name
    for label in ['fisher','qwen']:
        base=mounts[EXPECTED[label]];r=json.loads((base/'staging-receipt.json').read_text())
        assert r['status']=='STAGED_CAST_FINITE' and r['conversion']['nonfinite_fp16']==0
        for name,x in r['files'].items():assert digest(base/name)==x['sha256'],name
    assert not list(INPUT.rglob('answer_key.json')) and not list(INPUT.rglob('references.json'))
    spec=importlib.util.spec_from_file_location('author_helpers',helpers_root/'author_helpers.py')
    H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
    assert (WORK.stat().st_mode & 0o777)==0o700
    r=H.RSession(str(helpers_root/'public'/PLAN['task_order'][0]/'dataset.csv'))
    try:
        ok,text=r.execute('cat("UID",system2("id","-u",stdout=TRUE),"WRITE",file.access("'+str(helpers_root/'public'/PLAN['task_order'][0]/'dataset.csv')+'",2),"\\n"); library(stats); cat("R_TOOL_OK",sum(1:4),"PRIVATE",file.access("/kaggle/working/private-results",4),"\\n")',timeout=30)
        report['r_isolation_probe']={'success':ok,'stdout':text,'uid_expected':65534,'input_write_access_expected':-1,'internet':'Disabled by Kaggle metadata; no keys or bank attached.'}
        assert ok and '65534' in text and '-1' in text and 'R_TOOL_OK 10 PRIVATE -1' in text,'R/isolation gate failed'
    finally:r.close()
    with (WORK/'offline-install.log').open('w') as f:
        p=subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--find-links',str(mounts[EXPECTED['fisher']]/'wheels'),'-r',str(mounts[EXPECTED['fisher']]/'offline-requirements.txt')],stdout=f,stderr=subprocess.STDOUT,timeout=360)
    assert p.returncode==0,'Offline standard backend install failed'
    gpu_rows=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.strip().splitlines()
    report['gpu_hardware']=gpu_rows
    assert len(gpu_rows)==2 and all('T4' in row and float(row.split(',')[1])>=15000 for row in gpu_rows),'Expected two unexpanded T4 GPUs'
    from transformers import AutoTokenizer
    from openai import OpenAI
    import importlib.metadata
    report['packages']={p:importlib.metadata.version(p) for p in ['vllm','torch','transformers','ray','triton','openai']}
    assert report['packages']=={'vllm':'0.26.0','torch':'2.11.0+cu130','transformers':'5.20.2','ray':'2.60.0','triton':'3.6.0','openai':'2.54.0'},'Runtime package versions differ from PR40'
    monitor=threading.Thread(target=gpu_monitor,daemon=True);monitor.start()
    report['status']='RUNTIME_GATES_PASSED_LOADING';save()
    consecutive_infra=0
    for label in PLAN['model_order']:
        budget_guard()
        base=mounts[EXPECTED[label]];checkpoint=base/'checkpoint'
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        mr={'model':label,'loading_started_utc':datetime.now(timezone.utc).isoformat(),'trajectories':[]}
        report['models'].append(mr);save()
        log_path=WORK/(label+'-server.log');log=log_path.open('w')
        args=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',str(checkpoint),'--served-model-name','fisher-pilot','--dtype','half','--kv-cache-dtype','auto','--pipeline-parallel-size','2','--tensor-parallel-size','1','--distributed-executor-backend','ray','--max-model-len','24576','--max-num-seqs','1','--max-num-batched-tokens','1024','--enable-chunked-prefill','--enforce-eager','--attention-backend','TRITON_ATTN','--gpu-memory-utilization','0.85','--host','127.0.0.1','--port','8000']
        mr['server_args']=args
        server=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','VLLM_NO_USAGE_STATS':'1','DO_NOT_TRACK':'1','RAY_DEDUP_LOGS':'0'})
        load_start=time.monotonic()
        while True:
            if server.poll() is not None:raise RuntimeError(label+' standard PP2 server exited; inspect server log')
            if time.monotonic()-load_start>600:raise TimeoutError(label+' backend loading exceeded 600 seconds')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2) as response:
                    if response.status==200:break
            except Exception:time.sleep(1)
        mr['load_seconds']=time.monotonic()-load_start
        mr['post_load_memory']=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
        client=OpenAI(base_url='http://127.0.0.1:8000/v1',api_key='unused',max_retries=0,timeout=720)
        for index,task in enumerate(PLAN['task_order']):
            budget_guard()
            report['trajectories_started']+=1
            assert report['trajectories_started']<=192
            tr={'task':task,'seed':PLAN['sampling_seeds'][task],'turns':[],'generated_tokens':0,'prefill_tokens':0,'status':'STARTED'}
            mr['trajectories'].append(tr);save();t0=time.monotonic();rs=None;trajectory_expired=False
            tr['availability']='observed'
            signal.alarm(720)
            try:
                messages=[{'role':'system','content':H.SYSTEM_PROMPT},{'role':'user','content':H.build_user_prompt(helpers_root/'public'/task)}]
                rs=H.RSession(str(helpers_root/'public'/task/'dataset.csv'))
                for turn in range(10):
                    if time.time()-SUBMITTED_EPOCH>19080:raise BudgetStop('Allocation shutdown reserve reached')
                    limit=min(2048,8192-tr['generated_tokens'])
                    if limit<=0:tr['status']='GENERATED_TOKEN_CAP';break
                    prompt=H._render_prompt(tokenizer,messages)
                    ids=tokenizer.encode(prompt,add_special_tokens=False)
                    if len(ids)+limit>24576:tr['status']='CONTEXT_EXHAUSTED';break
                    step={'turn':turn+1,'prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'rendered_tokens':len(ids)}
                    api_start=time.monotonic()
                    resp=client.completions.create(model='fisher-pilot',prompt=prompt,max_tokens=limit,temperature=0.3,top_p=0.9,seed=tr['seed']+turn,stop=['</code>','</answer>'])
                    step['api_wall_seconds']=time.monotonic()-api_start;step['usage']=resp.usage.model_dump()
                    tr['generated_tokens']+=resp.usage.completion_tokens;tr['prefill_tokens']+=resp.usage.prompt_tokens
                    assert tr['generated_tokens']<=8192
                    text=H._restore_stop_tag(resp.choices[0].text or '')
                    step['content']=text;step['finish_reason']=resp.choices[0].finish_reason;tr['turns'].append(step)
                    code=H._extract_code(text)
                    if code:
                        messages.append({'role':'assistant','content':text.split('</code>')[0]+'</code>'})
                        rt=time.monotonic();ok,stdout=rs.execute(code,timeout=30)
                        step['tool']={'code':code,'success':ok,'stdout':stdout,'wall_seconds':time.monotonic()-rt,'nonfinite_text':bool(re.search(r'\b(?:NaN|Inf)\b',stdout))}
                        messages.append({'role':'user','content':'<observation>\n'+H.truncate_output(stdout)+'\n</observation>'})
                    elif re.search(r'<answer>|FINAL\s+ANSWER\s*:',text,re.I):tr['status']='FINAL_REPORT';break
                    else:messages.append({'role':'assistant','content':text});messages.append({'role':'user','content':'Continue using the required code or final-answer structure.'})
                    save()
                else:tr['status']='TURN_CAP'
                tr['parsed']=H._extract_final_answer(tr['turns']);tr['parse_success']=set(tr['parsed'])>={'p_value','conclusion'}
            except BudgetStop:
                tr['status']='RESOURCE_STOP';tr['availability']='infrastructure_missing'
                raise
            except Exception as e:
                tr['error']=type(e).__name__+': '+str(e)
                if trajectory_expired or isinstance(e,TimeoutError):
                    tr['status']='TIMEOUT';tr['availability']='model_failure'
                elif type(e).__name__ in ('APIConnectionError','APITimeoutError','InternalServerError'):
                    tr['status']='INFRASTRUCTURE_MISSING';tr['availability']='infrastructure_missing'
                    consecutive_infra+=1
                    report['infrastructure_failures'].append({'model':label,'task':task,'error':tr['error']})
                    if re.search(r'out of memory|nan|non.?finite|probability.*(?:inf|invalid)',str(e),re.I) or consecutive_infra>=3:raise
                else:
                    tr['status']='MODEL_EXECUTION_ERROR';tr['availability']='model_failure'
                    if server.poll() is not None:raise RuntimeError('Backend died; material execution blocker')
            finally:
                signal.alarm(0)
                if rs:rs.close()
                tr['wall_seconds']=time.monotonic()-t0
                if tr.get('availability')!='infrastructure_missing':consecutive_infra=0
                if tr['status'] in ('TURN_CAP','GENERATED_TOKEN_CAP','CONTEXT_EXHAUSTED'):tr['availability']='model_failure'
                tr.setdefault('parsed',H._extract_final_answer(tr['turns']));tr.setdefault('parse_success',set(tr['parsed'])>={'p_value','conclusion'})
                dest=WORK/'traces'/label;dest.mkdir(parents=True,exist_ok=True)
                (dest/(task+'.json')).write_text(json.dumps(tr,indent=2)+'\n')
                print('TRAJECTORY_RECORD '+json.dumps({'model':label,'record':tr}),flush=True)
                save()
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait(timeout=10)
        server=None;log.close()
        subprocess.run(['ray','stop','--force'],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=60)
        mr['post_unload_memory']=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
        if any(float(line.split(',')[1])>2048 for line in mr['post_unload_memory'].splitlines()):raise RuntimeError('GPU residency remains after unload; refusing next model')
    report['status']='SCORED_RUN_COMPLETE'
    report['scored_tasks_executed']=sum(len(m['trajectories']) for m in report['models'])
except BudgetStop as e:
    report['status']='BUDGET_STOP';report['error']=str(e)
except Exception as e:
    report['status']='BLOCKED_OPERATIONAL';report['error']=type(e).__name__+': '+str(e)
finally:
    if server and server.poll() is None:
        os.killpg(server.pid,signal.SIGKILL)
    try:subprocess.run(['ray','stop','--force'],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=60)
    except Exception as e:report['cleanup_error']=type(e).__name__+': '+str(e)
    stop_monitor.set();signal.alarm(0)
    report['scored_tasks_executed']=sum(len(m['trajectories']) for m in report['models'])
    report['finished_utc']=datetime.now(timezone.utc).isoformat();save()

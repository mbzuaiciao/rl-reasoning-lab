"""CPU-only public development inputs and pinned authors' tool/prompt helpers."""
import ast
import csv
import hashlib
import json
import random
import urllib.request
from pathlib import Path

root=Path('/kaggle/working');public=root/'public';public.mkdir()
rng=random.Random(260807440)
tasks=[
 ('d01','Each row is one independent unit sampled from a Gaussian population. The two measurements are paired within that unit. Test whether the population mean of followup minus initial is zero, against a two-sided alternative, at alpha 0.05. Use every complete pair.', ['unit','initial','followup'], [[i, x:=rng.gauss(0,1),x+rng.gauss(0.2,0.8)] for i in range(1,41)]),
 ('d02','Rows are independent participants measured twice. Values 0 and 1 indicate absence and presence of the same event. Test equality of the two population discordant-transition probabilities against a two-sided alternative at alpha 0.05. Use every pair.', ['participant','first','second'], [[i,int(rng.random()<0.25),int(rng.random()<0.30)] for i in range(1,51)]),
 ('d03','Independent sampled units follow an additive model: score = intercept + beta*exposed + gamma*baseline + error, with independent constant-variance Gaussian errors conditional on the predictors. Exposure is observational and may depend on baseline. Test beta=0 against beta!=0, conditioning on baseline, at alpha 0.05. Interpret this as conditional association.', ['unit','baseline','exposed','score'], [[i,z:=rng.gauss(0,1),a:=int(rng.random()<(0.65 if z>0 else 0.35)),0.3*a+0.7*z+rng.gauss(0,1)] for i in range(1,81)]),
 ('d04','Rows are independent sampled units. Both variables are ordered categories, with higher codes meaning higher categories. Test the independence null using average-rank correlation and a two-sided large-sample reference at alpha 0.05. Retain ties and all rows; the target is monotone rank association.', ['unit','rating_one','rating_two'], [[i,rng.randint(1,5),rng.randint(1,5)] for i in range(1,61)])]
for name,question,columns,rows in tasks:
 p=public/name;p.mkdir()
 (p/'question.txt').write_text(question+'\n')
 with (p/'dataset.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(columns);w.writerows(rows)
url='https://raw.githubusercontent.com/jmu27/FisherR1/968dd38bea50102a313d7d36843aba564eabc33f/evaluation/run_benchmark.py'
source=urllib.request.urlopen(url,timeout=30).read().decode();tree=ast.parse(source)
names={'RSession','build_user_prompt','truncate_output','_extract_final_answer','_extract_code','_restore_stop_tag','_render_prompt'}
assigns={'SYSTEM_PROMPT','TOOL_SCHEMA','_CODE_RE'}
parts=['import os, re, subprocess, tempfile, time, uuid\nfrom pathlib import Path\n']
for node in tree.body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:parts.append(ast.get_source_segment(source,node))
 elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in assigns for t in node.targets):parts.append(ast.get_source_segment(source,node))
helper='\n\n'.join(parts)+'\n'
# Minimal OS-level changes: unprivileged R, sanitized environment and read access to its temporary code.
helper=helper.replace('os.close(self._out_fd)','os.close(self._out_fd)\n        os.chmod(self._out_path, 0o666)')
helper=helper.replace('stderr=subprocess.STDOUT,','stderr=subprocess.STDOUT,\n            user=65534, group=65534, extra_groups=[],\n            env={"PATH": os.environ["PATH"], "HOME": "/tmp", "TMPDIR": "/tmp"},')
helper=helper.replace('with os.fdopen(fd, "w") as handle:', 'os.chmod(code_path, 0o644)\n        with os.fdopen(fd, "w") as handle:')
ast.parse(helper);(root/'author_helpers.py').write_text(helper)
files={str(p.relative_to(root)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in [*sorted(public.rglob('*.*')),root/'author_helpers.py']}
receipt={'seed':260807440,'rng':'Python random.Random/MT19937','purpose':'Four separate unscored operational problems, no benchmark tasks or answer keys.','author_source':url,'author_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'helper_selection':sorted(names|assigns),'helper_modifications':'Run R as UID/GID65534 with sanitized environment; temporary stdout/code file permissions adjusted for that UID. No reference/scoring functions or keys extracted.','files':files,'model_order':random.Random(260807441).sample(['fisher','qwen'],2),'task_order':['d01','d02','d03','d04'],'sampling_seeds':[260807442+i for i in range(4)]}
(root/'inputs-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))

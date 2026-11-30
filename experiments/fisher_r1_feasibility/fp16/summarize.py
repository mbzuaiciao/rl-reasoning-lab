"""Read saved receipts only. No downloads, model calls or job submissions.
The full rendered-prompt receipt is retained locally and in the private Kaggle
smoke output; this summary publishes compact traces plus its SHA-256.
"""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
raw = ROOT / 'smoke/smoke-receipt.json'
r = json.loads(raw.read_text())
assert r['status'] == 'SMOKE_COMPLETE_UNSCORED'
assert r['trajectories_started'] == 8 and len(r['models']) == 2
assert [m['model'] for m in r['models']] == ['qwen', 'fisher']
models = []
for m in r['models']:
    ts = m['trajectories']
    assert len(ts) == 4
    tools = [s['tool'] for t in ts for s in t['turns'] if 'tool' in s]
    api = sum(s['api_wall_seconds'] for t in ts for s in t['turns'])
    wall = sum(t['wall_seconds'] for t in ts)
    generated = sum(t['generated_tokens'] for t in ts)
    for t in ts:
        assert len(t['turns']) <= 10 and t['generated_tokens'] <= 8192 and t['wall_seconds'] <= 720
        for s in t['turns']:
            assert s['usage']['completion_tokens'] <= 2048
            assert s['usage']['prompt_tokens'] + s['usage']['completion_tokens'] <= 24576
            if 'tool' in s:
                assert s['tool']['wall_seconds'] <= 30
    models.append({'model': m['model'], 'trajectories': len(ts),
                   'final_reports': sum(t['status'] == 'FINAL_REPORT' for t in ts),
                   'parse_successes': sum(t['parse_success'] for t in ts),
                   'generated_tokens': generated, 'prefill_tokens': sum(t['prefill_tokens'] for t in ts),
                   'load_warmup_seconds': m['load_seconds'], 'trajectory_wall_seconds': wall,
                   'mean_trajectory_seconds': wall / 4, 'max_trajectory_seconds': max(t['wall_seconds'] for t in ts),
                   'max_prompt_tokens': max(z['usage']['prompt_tokens'] for t in ts for z in t['turns']),
                   'max_prompt_plus_completion_tokens': max(z['usage']['prompt_tokens'] + z['usage']['completion_tokens'] for t in ts for z in t['turns']),
                   'api_wall_seconds': api, 'output_tokens_per_api_second': generated / api,
                   'output_tokens_per_trajectory_second': generated / wall,
                   'r_calls': len(tools), 'r_errors': sum(not t['success'] for t in tools),
                   'r_wall_seconds': sum(t['wall_seconds'] for t in tools),
                   'r_nonfinite_text_flags': sum(t['nonfinite_text'] for t in tools)})
rows = list(csv.reader((ROOT / 'smoke/gpu-memory.csv').open()))
peaks = {str(i): max(float(row[2]) for row in rows if row[1].strip() == str(i)) for i in range(2)}
terminals = [json.loads((p / 'terminal.json').read_text()) for p in [ROOT, ROOT/'backend', ROOT/'smoke']]
attempts = [json.loads((p / 'attempt.json').read_text()) for p in [ROOT, ROOT/'backend', ROOT/'smoke']]
assert all(t['status'].endswith('.COMPLETE') for t in terminals)
charge = sum(t['conservative_two_device_gpu_seconds_charged'] for t in terminals)
wall_used = terminals[-1]['observed_epoch'] - attempts[0]['submitted_epoch']
fixed = r['elapsed_seconds'] - sum(m['trajectory_wall_seconds'] for m in models)
base = fixed + 96 * sum(m['mean_trajectory_seconds'] for m in models)
padded = 1.25 * base
max_scenario = 1.25 * (fixed + 96 * sum(m['max_trajectory_seconds'] for m in models))
remaining_gpu = 12 - charge / 3600
remaining_wall = 16 - wall_used / 3600
initial_prompts = {a['task']: a['turns'][0]['prompt_sha256'] == b['turns'][0]['prompt_sha256']
                   and a['turns'][0]['rendered_tokens'] == b['turns'][0]['rendered_tokens']
                   for a, b in zip(r['models'][0]['trajectories'], r['models'][1]['trajectories'])}
assert all(initial_prompts.values())
# A budget sensitivity calculation, not a measured full-bank workload.
rates = [m['output_tokens_per_api_second'] for m in models]
token_scenarios = {str(n): 2 * 1.25 * (fixed + sum(96*n/rate for rate in rates)) / 3600
                   for n in [2000, 4000, 8192]}
summary = {'status': r['status'], 'scope': 'Operational evidence only; no statistical validity scores or benchmark conclusions.',
           'raw_receipt_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
           'private_notebook': 'https://www.kaggle.com/code/chingchao/fisher-r1-fp16-unscored-smoke',
           'private_raw_filename': 'smoke-receipt.json',
           'models': models, 'initial_prompt_text_and_length_equal': initial_prompts,
           'gpu_peak_sampled_mib': peaks, 'gpu_samples_per_card': len(rows)//2,
           'sampling_note': 'Approximately one-second NVML observations; not an instantaneous allocator peak or full-context stress trace.',
           'resource_accounting': {'conservative_device_gpu_seconds_charged': charge,
                                   'conservative_device_gpu_hours_charged': charge/3600,
                                   'accounted_session_wall_seconds': wall_used,
                                   'gpu_hours_remaining': remaining_gpu, 'wall_hours_remaining': remaining_wall,
                                   'platform_quota_delta_seconds': terminals[-1]['quota_after']['used_seconds']-attempts[0]['quota_before']['used_seconds'],
                                   'platform_quota_note': 'Raw provider quota units retained separately; never substituted for both-device budget accounting.',
                                   'gpu_reserved_seconds_at_terminal': terminals[-1]['quota_after']['reserved_seconds'],
                                   'paid_spend_usd': 0},
           'projection': {'additional_scored_trajectories': 192, 'per_model': 96, 'headroom_fraction': 0.25,
                          'fixed_setup_load_unload_seconds': fixed,
                          'formula': '1.25 * [observed fixed session overhead + 96*mean(Qwen trajectory wall) + 96*mean(Fisher trajectory wall)]',
                          'base_wall_seconds': base, 'wall_hours_with_headroom': padded/3600,
                          'device_gpu_hours_with_headroom': 2*padded/3600,
                          'total_device_gpu_hours_including_consumed': charge/3600+2*padded/3600,
                          'max_observed_duration_scenario_device_gpu_hours': 2*max_scenario/3600,
                          'token_count_sensitivity_device_gpu_hours': token_scenarios,
                          'token_scenario_disposition': 'REVISE under the prior 2000-4000 tokens/trajectory planning range: these scenarios exceed remaining GPU allocation. The primary observed-workload projection fits; no scenario authorizes execution.',
                          'token_sensitivity_note': 'Uses observed combined API output rate (includes observed prefill/latency), fixed overhead and 25% headroom; hypothetical lengths, not guarantees or separate pure-decode measurements. Future longer prompts/tool time can add cost.',
                          'paid_cost_usd_if_free_quota_available': 0,
                          'fits_remaining_gpu_budget': 2*padded/3600 <= remaining_gpu,
                          'fits_remaining_wall_budget': padded/3600 <= remaining_wall},
           'recommendation': 'GO for operational feasibility under observed-workload projection, conditional on later human statistical review and separate scored-run authorization; no further inference authorized now.'}
assert summary['projection']['fits_remaining_gpu_budget'] and summary['projection']['fits_remaining_wall_budget']
(ROOT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
# Remove redundant rendered-prompt bodies from the review copy, preserving all
# assistant outputs, tool code/stdout, usage, prompt hashes and original raw file.
compact = json.loads(raw.read_text())
for m in compact['models']:
    for t in m['trajectories']:
        for s in t['turns']:
            del s['prompt']
compact['rendered_prompts'] = {'storage': 'Unmodified full raw receipt remains in private Kaggle output and local smoke-receipt.json.', 'raw_sha256': summary['raw_receipt_sha256']}
(ROOT/'smoke/trajectory-records.json').write_text(json.dumps(compact, indent=2)+'\n')
print(json.dumps(summary, indent=2))

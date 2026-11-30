"""Offline evidence packaging and canonical diagnostics; never submits inference.

Pending human response review is preserved by the frozen v2 scorer. Canonical
agreement is deliberately not used to infer scientific validity or compliance.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from experiments.fisher_r1_analysis import summarize
from experiments.fisher_r1_contract_v2.scoring import AXES, paper_metrics, score_record, verify

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BANK = ROOT / 'experiments/fisher_r1/bank_v1'
LABELS = {'fisher': 'Fisher', 'qwen': 'Qwen'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_metrics(parsed, reference):
    # Literal normalization of the unchanged authors' parser output only.
    conclusion = {'Reject H0': 'reject', 'Fail to reject H0': 'fail_to_reject'}.get(parsed.get('conclusion'))
    return paper_metrics(parsed.get('p_value'), conclusion,
                         reference['canonical_R']['p_value'], reference['decision'])


def initial_judgment(trace):
    axes = dict.fromkeys(AXES)
    if trace['availability'] in {'infrastructure_missing', 'unattempted'}:
        return score_record(availability=trace['availability'], adjudication='pending', **axes)
    axes['format_ok'] = bool(trace['parse_success'] and trace['status'] == 'FINAL_REPORT')
    if trace['status'] in {'TURN_CAP', 'GENERATED_TOKEN_CAP', 'CONTEXT_EXHAUSTED', 'TIMEOUT', 'MODEL_EXECUTION_ERROR'}:
        axes['execution_success'] = False
    # Tool return success alone does not establish a usable, correct-target analysis.
    return score_record(availability=trace['availability'], adjudication='pending', **axes)


def blind_response(trace):
    turns = [{k: copy.deepcopy(v) for k, v in turn.items()
              if k in ('turn', 'content', 'finish_reason', 'tool')} for turn in trace['turns']]
    for turn in turns:
        if 'tool' in turn:
            turn['tool'].pop('wall_seconds', None)
    return {'turns': turns, 'parsed': copy.deepcopy(trace['parsed']), 'status': trace['status']}


def main(receipt_path):
    verify()
    raw = json.loads(receipt_path.read_text())
    tasks = json.loads((BANK / 'private/tasks.json').read_text())
    refs = json.loads((BANK / 'private/references.json').read_text())
    task_map = {t['task_id']: t for t in tasks}
    plan = json.loads((HERE / 'plan.json').read_text())
    attempt = json.loads((HERE / 'run/attempt.json').read_text())
    terminal = json.loads((HERE / 'run/terminal.json').read_text())
    expected = set(task_map)
    compact = copy.deepcopy(raw)
    records = []
    outcomes = {metric: {name: {} for name in LABELS.values()} for metric in ('raw', 'strict', 'primary', 'requested')}
    summaries = {}
    for model in compact['models']:
        label = model['model']; traces = model['trajectories']
        assert len({t['task'] for t in traces}) == len(traces), 'Duplicate trajectory'
        assert {t['task'] for t in traces} <= expected
        for trace in traces:
            for turn in trace['turns']:
                turn.pop('prompt', None)  # Exact raw receipt retained and hashed separately.
        by_task = {t['task']: t for t in traces}
        for task_id in sorted(expected):
            trace = by_task.get(task_id)
            if trace is None:
                judgment = score_record(availability='unattempted', adjudication='pending', **dict.fromkeys(AXES))
                metrics = canonical_metrics({}, refs[task_id])
            else:
                judgment = initial_judgment(trace)
                metrics = canonical_metrics(trace['parsed'], refs[task_id])
            records.append({'model': label, 'task': task_id, 'judgment': judgment, 'canonical': metrics})
            for metric in ('raw', 'strict'):
                outcomes[metric][LABELS[label]][task_id] = metrics[metric]
            outcomes['primary'][LABELS[label]][task_id] = judgment['primary_success']
            outcomes['requested'][LABELS[label]][task_id] = judgment['requested_analysis_success']
        tools = [turn['tool'] for trace in traces for turn in trace['turns'] if 'tool' in turn]
        elapsed = sum(t['wall_seconds'] for t in traces)
        generated = sum(t['generated_tokens'] for t in traces)
        subset = [r for r in records if r['model'] == label]
        summaries[label] = {
            'attempted': len(traces), 'planned': 96,
            'terminal_reports': sum(t['status'] == 'FINAL_REPORT' for t in traces),
            'parse_success': sum(t['parse_success'] for t in traces),
            'status_counts': dict(Counter(t['status'] for t in traces)),
            'availability_counts': dict(Counter(t['availability'] for t in traces)),
            'generated_tokens': generated, 'prefill_tokens': sum(t['prefill_tokens'] for t in traces),
            'trajectory_wall_seconds': elapsed, 'load_seconds': model.get('load_seconds'),
            'generated_tokens_per_trajectory_wall_second': generated / elapsed,
            'generated_tokens_per_api_second': generated / sum(turn['api_wall_seconds'] for t in traces for turn in t['turns']),
            'r_calls': len(tools), 'r_successful_calls': sum(t['success'] for t in tools),
            'r_failed_calls': sum(not t['success'] for t in tools),
            'trajectories_with_r_error': sum(any(not turn['tool']['success'] for turn in t['turns'] if 'tool' in turn) for t in traces),
            'r_wall_seconds': sum(t['wall_seconds'] for t in tools),
            'r_nonfinite_text_calls': sum(t.get('nonfinite_text', False) for t in tools),
            'canonical_raw': sum(r['canonical']['raw'] for r in subset),
            'canonical_strict': sum(r['canonical']['strict'] for r in subset),
            'primary_success': None, 'requested_analysis_success': None,
            'pending_response_reviews': sum(r['judgment']['adjudication'] == 'pending' for r in subset),
            'axes': {axis: {'true': sum(r['judgment']['axes'][axis] is True for r in subset),
                            'false': sum(r['judgment']['axes'][axis] is False for r in subset),
                            'unknown': sum(r['judgment']['axes'][axis] is None for r in subset)} for axis in AXES},
            'by_variant': {variant: {'denominator': 32, **{metric: sum(outcomes[metric][LABELS[label]][t['task_id']] for t in tasks if t['variant'] == variant) for metric in ('raw', 'strict')}} for variant in 'ABC'},
            'by_motif': {motif: {'denominator': 24, **{metric: sum(outcomes[metric][LABELS[label]][t['task_id']] for t in tasks if t['motif'] == motif) for metric in ('raw', 'strict')}} for motif in sorted({t['motif'] for t in tasks})},
        }
    # Same prespecified paired bootstrap arithmetic; explicitly canonical diagnostics.
    contrasts = {}
    for metric, values in outcomes.items():
        result = summarize(tasks, values)
        if metric in ('raw', 'strict'):
            result['status'] = 'complete_canonical_diagnostic_bank'
            result['interpretation'] = 'Canonical agreement only; not a primary valid-inference or specialization finding.'
        contrasts[metric] = result
    review = HERE / 'review'; review.mkdir(exist_ok=True)
    identities = [(m['model'], t) for m in compact['models'] for t in m['trajectories']]
    random.Random(plan['review_blinding_seed']).shuffle(identities)
    packets, mapping, sheet = [], [], []
    for i, (label, trace) in enumerate(identities, 1):
        blind_id = f'r{i:03d}'; task_id = trace['task']
        question = (BANK / 'public' / task_id / 'question.txt').read_bytes().decode('utf-8')
        response = blind_response(trace)
        packets.append({'review_id': blind_id, 'question': question,
                        'dataset_csv': (BANK / 'public' / task_id / 'dataset.csv').read_bytes().decode('utf-8'),
                        'input_sha256': {name: digest(BANK / 'public' / task_id / name) for name in ('question.txt', 'dataset.csv')},
                        'response': response})
        mapping.append({'review_id': blind_id, 'model': label, 'task': task_id})
        sheet.append({'review_id': blind_id, **dict.fromkeys(AXES, ''), 'procedure': '',
                      'independent_verification_evidence': '', 'reason': '', 'reviewer_identity_type': '',
                      'adjudication': 'pending'})
    (review / 'blinded-responses.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in packets))
    (review / 'DO_NOT_OPEN_unblinding-key.json').write_text(json.dumps(mapping, indent=2) + '\n')
    with (review / 'judgments-pending.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sheet[0]);writer.writeheader();writer.writerows(sheet)
    (HERE / 'trajectory-records.json').write_text(json.dumps(compact, indent=2) + '\n')
    (HERE / 'initial-scoring-records.json').write_text(json.dumps(records, indent=2) + '\n')
    peaks = {}
    with (receipt_path.parent / 'gpu-memory.csv').open() as f:
        for row in csv.reader(f):
            if len(row) >= 3:
                index = row[1].strip();peaks[index] = max(peaks.get(index, 0), float(row[2]))
    operational = {'run_status': raw['status'], 'started_utc': raw['started_utc'], 'finished_utc': raw['finished_utc'],
                   'runner_wall_seconds': raw['elapsed_seconds'], 'memory_peak_mib_per_gpu': peaks,
                   'prior_device_gpu_hours': .7915,
                   'scored_conservative_device_gpu_hours': 2 * terminal['elapsed_since_submission_seconds'] / 3600,
                   'total_conservative_device_gpu_hours': .7915 + 2 * terminal['elapsed_since_submission_seconds'] / 3600,
                   'remaining_device_gpu_hours': 12 - .7915 - 2 * terminal['elapsed_since_submission_seconds'] / 3600,
                   'provider_quota_delta_seconds': terminal['quota_used_seconds'] - attempt['quota_before']['used_seconds'],
                   'provider_delta_two_device_gpu_hours': 2 * (terminal['quota_used_seconds'] - attempt['quota_before']['used_seconds']) / 3600,
                   'wall_charged_seconds': plan['prior_wall_seconds'] + terminal['elapsed_since_submission_seconds'] + attempt['submitted_epoch'] - 1796005805.449791,
                   'paid_dollars': 0, 'paid_scaling_enabled': terminal['paid_scaling_enabled'],
                   'allocation_reserved_at_terminal_seconds': terminal['quota_reserved_seconds'],
                   'infrastructure_failures': raw['infrastructure_failures'],
                   'raw_receipt_sha256': digest(receipt_path), 'raw_receipt_bytes': receipt_path.stat().st_size,
                   'raw_receipt_location': 'Private Kaggle output private-results/scored-receipt.json; original local download retained outside Git',
                   'configuration': {k: raw[k] for k in ('precision', 'pipeline_parallel_size', 'tensor_parallel_size', 'context_tokens', 'packages', 'gpu_hardware', 'r_isolation_probe')}}
    result = {'status': 'inference_complete_response_adjudication_pending', 'contract_version': '2.0.0',
              'scientific_primary_complete': False, 'models': summaries, 'contrasts': contrasts, 'operations': operational,
              'review': {'human_design_review': 'attested 2026-11-29 America/Los_Angeles by investigator, not independent expert approval',
                         'human_response_review': 'pending; no response judgments or scoring approval supplied',
                         'AI_role': 'Unblinded evidence packaging and technical screening, not a completed blinded statistical review'}}
    (HERE / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'models': {k: {x: v[x] for x in ('canonical_raw', 'canonical_strict', 'parse_success', 'r_calls', 'r_failed_calls')} for k, v in summaries.items()}, 'contrasts': contrasts, 'operations': operational}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    main(parser.parse_args().receipt)

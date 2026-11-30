"""Offline aggregation of locked review records; no inference or statistical replay.

Frozen-contract outcomes and supplementary logical outer bounds are separate.
The latter retain negative judgments without clearing pending adjudications.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from experiments.fisher_r1_contract_v2.scoring import CONTRACT, score_record, verify

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/fisher_r1_scored'
REVIEW = HERE / 'review/case-adjudication-2026-11-30'
MODELS = ('fisher', 'qwen')
MOTIFS = ('continuous', 'binary', 'adjustment', 'association')
METRICS = {
    'primary': CONTRACT['metrics']['primary'],
    'secondary': CONTRACT['metrics']['secondary_requested_analysis_success'],
}
WEIGHTS = {
    'overall_advantage': np.array([1 / 3, 1 / 3, 1 / 3]),
    'familiar_advantage': np.array([1, 0, 0]),
    'shifted_advantage': np.array([0, .5, .5]),
    'paired_attenuation': np.array([1, -.5, -.5]),
    'B_minus_A': np.array([-1, 1, 0]),
    'C_minus_B': np.array([0, -1, 1]),
}
SEED = 260807438


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome_bounds(value, axes, fields):
    """Supplementary restriction, never a replacement frozen-contract outcome."""
    if value is not None:
        return [int(value), int(value)]
    return [0, 0 if any(axes[a] is False for a in fields) else 1]


def contrast_bounds(difference_bounds, weights):
    """Optimize each signed linear contrast over its cellwise interval box."""
    low, high = np.moveaxis(difference_bounds, -1, 0)
    return (
        np.sum(np.where(weights >= 0, low, high) * weights, axis=-1),
        np.sum(np.where(weights >= 0, high, low) * weights, axis=-1),
    )


def cluster_endpoint_samples(endpoint, indices):
    """Endpoint is four motifs by eight instances; variants/models already paired."""
    if endpoint.shape != (4, 8) or indices.shape[1:] != (4, 8):
        raise ValueError('Expected four fixed motifs and eight instance clusters each')
    return endpoint[np.arange(4)[None, :, None], indices].mean(axis=(1, 2))


def verify_review():
    manifest = read(REVIEW / 'locked/adjudication-lock-manifest.json')
    for name, expected in manifest['files_sha256'].items():
        path = (REVIEW / name).resolve()
        assert path.is_relative_to(REVIEW.resolve())
        assert digest(path) == expected, name
    coverage = read(REVIEW / 'locked/review-summary.json')
    records = [json.loads(s) for s in
               (REVIEW / 'locked/judgments-consolidated-blinded.jsonl').read_text().splitlines()]
    plan = read(REVIEW / 'review-plan.json')
    first = REVIEW.parent / 'first-review-2026-11-30'
    numerical = REVIEW.parent / 'numerical-verification-2026-11-30'
    for path, name in [(first / 'lock-manifest.json', 'first_review'),
                       (first / 'sample-selection.json', 'sample_selection'),
                       (numerical / 'evidence-manifest.json', 'numerical_manifest'),
                       (numerical / 'proposed-numerical-axis-sidecar.json', 'numerical_sidecar')]:
        assert digest(path) == plan['source_locks'][name], name
    for base, filename in [(first, 'lock-manifest.json'), (numerical, 'evidence-manifest.json')]:
        for name, metadata in read(base / filename)['files'].items():
            path = (base / name).resolve()
            assert path.is_relative_to(base.resolve())
            assert digest(path) == (metadata['sha256'] if isinstance(metadata, dict) else metadata)
    sample = read(first / 'sample-selection.json')
    assert sample['fixed_nominal_25_percent_sample_ids'] == plan['fixed_second_review_sample_ids']
    approved_ids = []
    for path in (REVIEW / 'approved').glob('Group*.json'):
        approved_ids.extend(x['review_id'] for x in read(path)['case_judgments'])
    assert len(approved_ids) == len(set(approved_ids)) == 127
    assert set(approved_ids) == set(plan['required_ids'])
    assert set(plan['original_unresolved_ids']) | set(plan['fixed_second_review_sample_ids']) == set(approved_ids)
    assert len(plan['original_unresolved_ids']) == 105
    assert len(plan['fixed_second_review_sample_ids']) == 22
    assert coverage['completed_investigator_coverage'] == 127
    assert coverage['first_review_coverage'] == len(records) == 192
    assert len({x['review_id'] for x in records}) == 192
    verify()  # Hash-only frozen bank/contract integrity check, no reference calculations.
    return records, coverage


def load_mapping():
    private_key = HERE / 'review/DO_NOT_OPEN_unblinding-key.json'
    published = HERE / 'adjudicated/unblinded-records.jsonl'
    mapping = (read(private_key) if private_key.exists() else
               [json.loads(s) for s in published.read_text().splitlines()])
    key = {x['review_id']: {k: x[k] for k in ('review_id', 'model', 'task')} for x in mapping}
    return mapping, key


def analyze(*, published=False):
    if published:
        # Reproduce from the already authorized compact release, not a new unblinding.
        release = read(HERE / 'adjudicated/evidence-manifest.json')
        path = HERE / 'adjudicated/unblinded-records.jsonl'
        assert digest(path) == release['files'][str(path.relative_to(ROOT))]
        records = [json.loads(line) for line in path.read_text().splitlines()]
        previous = read(HERE / 'adjudicated/analysis.json')
        coverage = previous['coverage']
        authorization = read(HERE / 'adjudicated/authorization.json')
        assert authorization['pre_key_checks']['adjudication_lock_sha256'] == previous['provenance']['judgment_lock_sha256']
        assert len(records) == 192 and coverage['completed_investigator_coverage'] == 127
        assert sum(x['investigator_approval'] is not None for x in records) == 127
        verify()
        mapping = records
        key = {x['review_id']: {k: x[k] for k in ('review_id', 'model', 'task')} for x in records}
        first = {x['review_id']: {'flags': x['archived_first_review_flags']} for x in records}
        lock_digest = authorization['pre_key_checks']['adjudication_lock_sha256']
    else:
        records, coverage = verify_review()
        # First private-key access follows full retained-archive verification.
        mapping, key = load_mapping()
        first = {x['review_id']: x for x in map(json.loads,
                 (REVIEW.parent / 'first-review-2026-11-30/judgments-first-review.jsonl').read_text().splitlines())}
        lock_digest = digest(REVIEW / 'locked/adjudication-lock-manifest.json')
    assert len(mapping) == len(key) == 192
    assert set(key) == {x['review_id'] for x in records}
    tasks = {x['task_id']: x for x in read(ROOT / 'experiments/fisher_r1/bank_v1/private/tasks.json')}
    initial = {(x['model'], x['task']): x['canonical'] for x in read(HERE / 'initial-scoring-records.json')}
    rows = []
    for x in records:
        k = key[x['review_id']]
        task = tasks[k['task']]
        scored = score_record(
            availability=x['availability_unchanged'],
            adjudication='pending' if x['status'] == 'adjudication_pending' else 'resolved',
            **x['axes'],
        )
        values = {'primary': scored['primary_success'], 'secondary': scored['requested_analysis_success']}
        rows.append({**x, **k, 'motif': task['motif'], 'instance': task['instance'],
                     'variant': task['variant'], 'contract_primary': values['primary'],
                     'contract_secondary': values['secondary'],
                     'supplementary_bounds': {m: outcome_bounds(values[m], x['axes'], fields)
                                               for m, fields in METRICS.items()},
                     'canonical': initial[k['model'], k['task']],
                     'archived_first_review_flags': first[x['review_id']]['flags']})
    assert len({(x['model'], x['task']) for x in rows}) == 192
    result = {
        'status': 'completed_full_bank_primary_unavailable', 'coverage': coverage,
        'models': {}, 'supplementary_partial_identification': {},
        'sampling_note': 'Endpoint percentile ranges from 10000 motif-stratified instance-cluster '
                         'resamples, PCG64 seed260807438. Both models/all variants retained. '
                         'These describe sampling variability of identification endpoints, not '
                         'identification uncertainty or guaranteed confidence regions. Fixed motifs '
                         'and the small task grid limit population interpretation.',
    }
    for model in MODELS:
        subset = [x for x in rows if x['model'] == model]
        assert len(subset) == 96
        result['models'][model] = {
            'axes': {a: {str(v): sum(x['axes'][a] is v for x in subset) for v in (True, False, None)}
                     for a in records[0]['axes']},
            'outcomes': {m: {str(v): sum(x['contract_' + m] is v for x in subset)
                            for v in (True, False, None)} for m in METRICS},
            'canonical': {m: sum(x['canonical'][m] for x in subset) for m in ('raw', 'strict')},
            'archived_first_review_flags': {
                flag: sum(flag in first[x['review_id']]['flags'] for x in subset)
                for flag in sorted({f for x in subset for f in first[x['review_id']]['flags']})
            },
        }
    indices = np.random.Generator(np.random.PCG64(SEED)).integers(0, 8, size=(10000, 4, 8))
    for metric in METRICS:
        cube = np.full((2, 4, 8, 3, 2), np.nan)
        for x in rows:
            index = (MODELS.index(x['model']), MOTIFS.index(x['motif']), x['instance'], 'ABC'.index(x['variant']))
            assert np.isnan(cube[index]).all(), 'Duplicate design cell'
            cube[index] = x['supplementary_bounds'][metric]
        assert np.isfinite(cube).all()
        differences = np.stack([cube[0, ..., 0] - cube[1, ..., 1],
                                cube[0, ..., 1] - cube[1, ..., 0]], axis=-1)
        output = {}
        for label, weights in WEIGHTS.items():
            low, high = contrast_bounds(differences, weights)
            output[label] = {
                'identification_bounds': [float(low.mean()), float(high.mean())],
                'motif_bounds': {m: [float(low[i].mean()), float(high[i].mean())] for i, m in enumerate(MOTIFS)},
                'lower_endpoint_bootstrap_percentiles': np.quantile(cluster_endpoint_samples(low, indices), [.025, .975]).tolist(),
                'upper_endpoint_bootstrap_percentiles': np.quantile(cluster_endpoint_samples(high, indices), [.025, .975]).tolist(),
            }
        output['rates'] = {
            model: {scope: cube[i, :, :, selection, :].mean(axis=(0, 1, 2)).tolist()
                    for scope, selection in [('all', slice(None)), ('A', slice(0, 1)), ('BC', slice(1, 3))]}
            for i, model in enumerate(MODELS)
        }
        result['supplementary_partial_identification'][metric] = output
    result['bounds_assumptions'] = (
        'No imputation. Frozen-contract pending outcomes remain unknown. Supplementary conservative '
        'outer bounds fix resolved outcomes and enforce locked negative required axes as upper=0; '
        'all other pending outcomes allow [0,1]. They do not assert sharpness under additional '
        'cross-response/adjudication restrictions. Signed linear optimization preserves paired '
        'model/task coordinates. Marginal contrast extrema need not occur jointly.'
    )
    result['provenance'] = {
        'judgment_lock_sha256': lock_digest,
        'verification_mode': 'published_scored_records' if published else 'retained_review_archive',
        'canonical_records_sha256': digest(HERE / 'initial-scoring-records.json'),
        'canonical_summary_sha256': digest(HERE / 'summary.json'),
        'python': platform.python_version(), 'numpy': np.__version__,
        'bootstrap_seed': SEED, 'bootstrap_resamples': len(indices),
        'bootstrap_indices_sha256': hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),
    }
    destination = HERE / 'adjudicated'
    destination.mkdir(exist_ok=True)
    (destination / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    (destination / 'unblinded-records.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published', action='store_true', help='Reproduce using compact published records; does not reverify the unpublished review archive')
    parser.add_argument('--review-bundle', type=Path, help='Path to retained case-adjudication bundle for full source-lock verification')
    args = parser.parse_args()
    if args.review_bundle is not None:
        REVIEW = args.review_bundle
    analysis = analyze(published=args.published)
    print(json.dumps({'status': analysis['status'], 'models': analysis['models']}, indent=2))

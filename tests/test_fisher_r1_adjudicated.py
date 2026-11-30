"""Checks of the offline analysis contract, signed bounds and cluster unit."""
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.fisher_r1_contract_v2.scoring import score_record
from experiments.fisher_r1_scored.adjudicated_analysis import (
    cluster_endpoint_samples,
    contrast_bounds,
    outcome_bounds,
)


def test_pending_negative_tightens_only_supplementary_bound():
    axes = dict(statistical_validity=False, requested_compliance=True, execution_success=True,
                numerical_accuracy=False, conclusion_correct=True, format_ok=True)
    scored = score_record(adjudication='pending', **axes)
    assert scored['primary_success'] is None
    assert outcome_bounds(scored['primary_success'], axes, ['statistical_validity']) == [0, 0]
    assert outcome_bounds(None, axes, ['requested_compliance']) == [0, 1]


def test_actual_signed_attenuation_function_matches_exhaustive_completions():
    # Two models, three variants; all completions of a small interval box.
    cells = [(0, 1), (0, 0), (1, 1), (0, 1), (0, 1), (1, 1)]
    difference = np.array([[cells[i][0] - cells[i + 3][1],
                            cells[i][1] - cells[i + 3][0]] for i in range(3)])
    low, high = contrast_bounds(difference, np.array([1, -.5, -.5]))
    values = [a - (b + c) / 2 - d + (e + f) / 2
              for a, b, c, d, e, f in itertools.product(*cells)]
    assert (low, high) == (min(values), max(values))


def test_stratified_bootstrap_keeps_instance_as_resampling_unit():
    # Choosing one repeated instance per motif must retain its whole contrast.
    endpoint = np.arange(32).reshape(4, 8)
    indices = np.array([[[2] * 8, [3] * 8, [4] * 8, [5] * 8]])
    assert cluster_endpoint_samples(endpoint, indices).tolist() == [15.5]


def test_all_generated_outcomes_keep_full_denominator_and_known_negatives():
    root = Path(__file__).resolve().parents[1] / 'experiments/fisher_r1_scored'
    rows = [json.loads(line) for line in (root / 'adjudicated/unblinded-records.jsonl').read_text().splitlines()]
    assert len(rows) == 192
    for model in ('fisher', 'qwen'):
        subset = [row for row in rows if row['model'] == model]
        assert len(subset) == len({row['task'] for row in subset}) == 96
        assert len({(row['motif'], row['instance']) for row in subset}) == 32
    for row in rows:
        for metric in ('primary', 'secondary'):
            low, high = row['supplementary_bounds'][metric]
            assert 0 <= low <= high <= 1
            if row['axes']['numerical_accuracy'] is False:
                assert high == 0
            value = row['contract_' + metric]
            if value is not None:
                assert [low, high] == [int(value)] * 2
            if row['status'] == 'adjudication_pending':
                assert value is None


def test_published_mapping_reproduces_without_private_key(tmp_path, monkeypatch):
    import experiments.fisher_r1_scored.adjudicated_analysis as analysis
    destination = tmp_path / 'adjudicated'
    destination.mkdir()
    record = {'review_id': 'r001', 'model': 'fisher', 'task': 't0001', 'axes': {}}
    (destination / 'unblinded-records.jsonl').write_text(json.dumps(record) + '\n')
    monkeypatch.setattr(analysis, 'HERE', tmp_path)
    _, key = analysis.load_mapping()
    assert key == {'r001': {'review_id': 'r001', 'model': 'fisher', 'task': 't0001'}}

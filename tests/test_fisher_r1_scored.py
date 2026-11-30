"""Focused safeguards for actual-run packaging, not new scoring rules."""
from experiments.fisher_r1_scored.analyze import blind_response, canonical_metrics, initial_judgment


def trace(**updates):
    value = {'availability': 'observed', 'status': 'FINAL_REPORT', 'parse_success': True,
             'parsed': {'p_value': .2, 'conclusion': 'Fail to reject H0'}, 'model': 'fisher',
             'seed': 123, 'wall_seconds': 90,
             'turns': [{'turn': 1, 'prompt': 'private repeated prompt', 'usage': {'completion_tokens': 10},
                        'content': '<answer>example</answer>', 'api_wall_seconds': 12,
                        'tool': {'code': 'sum(1:2)', 'stdout': '3', 'success': True, 'wall_seconds': .1}}]}
    value.update(updates)
    return value


def test_canonical_agreement_does_not_resolve_validity_or_primary():
    value = trace()
    metrics = canonical_metrics(value['parsed'], {'canonical_R': {'p_value': .2}, 'decision': 'fail_to_reject'})
    assert metrics == {'raw': True, 'strict': True}
    judgment = initial_judgment(value)
    assert judgment['axes']['format_ok'] is True
    assert judgment['axes']['statistical_validity'] is None
    assert judgment['axes']['execution_success'] is None
    assert judgment['primary_success'] is None
    assert judgment['requested_analysis_success'] is None


def test_author_parser_labels_and_missing_fields_are_not_reinterpreted():
    reference = {'canonical_R': {'p_value': .2}, 'decision': 'fail_to_reject'}
    assert canonical_metrics({'conclusion': 'Fail to reject H0'}, reference) == {'raw': True, 'strict': False}
    assert canonical_metrics({'p_value': .2, 'conclusion': r'Fail to reject \(H_0\)'}, reference) == {'raw': False, 'strict': False}


def test_missingness_and_cap_remain_distinct_and_review_pending():
    missing = initial_judgment(trace(availability='infrastructure_missing', parse_success=False))
    assert all(v is None for v in missing['axes'].values())
    cap = initial_judgment(trace(availability='model_failure', status='TURN_CAP', parse_success=False))
    assert cap['axes']['execution_success'] is False
    assert cap['axes']['statistical_validity'] is None
    assert cap['primary_success'] is None  # No fabricated human review, even on a known failure.


def test_blinded_packet_removes_identity_performance_and_repeated_prompts_without_mutating_trace():
    original = trace(); blinded = blind_response(original)
    assert set(blinded) == {'turns', 'parsed', 'status'}
    assert set(blinded['turns'][0]) == {'turn', 'content', 'tool'}
    assert 'wall_seconds' not in blinded['turns'][0]['tool']
    assert original['turns'][0]['tool']['wall_seconds'] == .1
    assert 'prompt' in original['turns'][0]

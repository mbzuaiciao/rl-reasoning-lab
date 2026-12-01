"""Tests only the one prespecified final method and existing development profiles."""

import numpy as np
import pytest

from experiments.fisher_r1_phase2_final_method.check import SIZES, interval, verify_r


def ordinary():
    counts = np.array([[n // 4] * 4 for n in SIZES])
    counts[:, 1] += 1
    counts[:, 2] -= 1
    return counts


def test_independent_base_r():
    assert len(verify_r()) == 16


def test_pair_sign_reversal():
    first = interval(ordinary())
    second = interval(ordinary()[:, [0, 2, 1, 3]])
    assert first["estimate"] == pytest.approx(-second["estimate"])
    assert first["low"] == pytest.approx(-second["high"])
    assert first["high"] == pytest.approx(-second["low"])
    assert first["variance"] == pytest.approx(second["variance"])
    assert first["df"] == pytest.approx(second["df"])


def test_zero_variance_never_claims_certainty():
    for cell in range(4):
        counts = np.zeros((6, 4))
        counts[:, cell] = SIZES
        result = interval(counts)
        assert not result["estimable"]
        assert result["variance"] == 0
        assert result["low"] == -1 and result["high"] == 1


def test_weighted_sample_variance_and_effective_df():
    counts = ordinary()
    raw = [np.repeat([0, -1, 1, 0], row) for row in counts]
    v = np.array([(n / 128) ** 2 * np.var(x, ddof=1) / n for x, n in zip(raw, SIZES, strict=True)])
    result = interval(counts)
    assert result["variance"] == pytest.approx(sum(v))
    assert result["df"] == pytest.approx(sum(v) ** 2 / sum(v * v / (SIZES - 1)))
    assert 15 <= result["df"] <= sum(SIZES - 1)


def test_batch_and_confidence_order():
    batch = np.stack([ordinary(), ordinary()[:, [0, 2, 1, 3]]])
    first, wider = interval(batch), interval(batch, 0.975)
    assert np.all(wider["low"] <= first["low"])
    assert np.all(wider["high"] >= first["high"])
    assert first["estimate"].shape == (2,)


def test_allocation_and_invalid_counts():
    for counts in [
        ordinary() + 1,
        ordinary() + 0.5,
        np.full((6, 4), np.nan),
        np.full((6, 4), -1),
        ordinary()[:5],
    ]:
        with pytest.raises(ValueError):
            interval(counts)
    with pytest.raises(ValueError):
        interval(ordinary(), 0.9)

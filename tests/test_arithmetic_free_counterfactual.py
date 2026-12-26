"""Focused prospective admission and reward/counterfactual controls for Issue #88."""

import copy
import json
from collections import Counter

import pytest

from experiments.arithmetic_free_counterfactual.evaluate import VALID, plan, score, summarize
from experiments.arithmetic_free_counterfactual.fixture import HERE, METHODS, VARIANTS, render
from experiments.arithmetic_free_counterfactual.preflight import check


@pytest.fixture
def fixture():
    return json.loads((HERE / "fixture.json").read_text())


def test_independent_reference_admission():
    assert check()["candidate_checks"] == 16


def test_balances_transformations_and_order(fixture):
    families = fixture["families"]
    assert len(families) == 8
    assert [f["discordant"] for f in families] == [True] * 4 + [False] * 4
    for subset in (families[:4], families[4:]):
        assert Counter(f["original_method"] for f in subset) == dict.fromkeys(METHODS, 2)
        assert Counter((f["original_method"], f["order"][0]) for f in subset) == {
            (m, first): 1 for m in METHODS for first in METHODS
        }
    assert Counter(tuple(f["candidates"][m]["decision"] for m in METHODS) for f in families) == {
        (a, b): 2 for a in ("reject", "fail_to_reject") for b in ("reject", "fail_to_reject")
    }
    for f in families:
        assert len(set(f["seeds"])) == 4
        o, r, i = [f["prompts"][v] for v in VARIANTS]
        assert o["method"] != r["method"] and o["method"] == i["method"]
        assert (o["decision"] != r["decision"]) == f["discordant"]
        assert o["decision"] == i["decision"]
        for v, p in f["prompts"].items():
            context = f["contexts"][v == "irrelevant"]
            assert p["text"] == render(f, p["method"], context)
            assert all(abs(float(c["display_p"]) - 0.05) > 0.015 for c in f["candidates"].values())
        assert i["text"] == o["text"].replace(f["contexts"][0], f["contexts"][1])
    calls = list(plan(fixture))
    assert len(calls) == 96
    assert len({(f["id"], v, s) for f, v, s, _ in calls}) == 96
    assert len({seed for _, _, _, seed in calls}) == 32
    for variant in VARIANTS:
        assert Counter(f["order"].index(f["prompts"][variant]["method"]) for f in families) == {
            0: 4,
            1: 4,
        }


@pytest.mark.parametrize("response", sorted(VALID))
def test_four_combinations(fixture, response):
    for f in fixture["families"]:
        for p in f["prompts"].values():
            m, d = response.split(" ")
            s = score("\n " + response + " \t", p, f["candidates"])
            assert s["valid"] and s["M"] == int(m == p["method"])
            assert s["D"] == int(d == p["decision"])
            assert s["J"] == s["M"] * s["D"] and s["H"] == (s["M"] + s["D"]) / 2
            assert s["I"] == int(d == f["candidates"][m]["decision"])


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "pooled_t  reject",
        "paired_t\treject",
        "paired_t Reject",
        "paired_t reject.",
        "`paired_t reject`",
        "A reject",
        '{"test":"paired_t"}',
        "paired_t reject\nBecause",
    ],
)
def test_invalid_without_repairs(fixture, text):
    f = fixture["families"][0]
    s = score(text, f["prompts"]["original"], f["candidates"])
    assert not s["valid"] and s["I"] is None
    assert [s[k] for k in ("M", "D", "J", "H")] == [0, 0, 0, 0]


def synthetic(fixture, responses):
    rows = []
    for f, v, slot, seed in plan(fixture):
        text = responses(f, v, slot)
        rows.append(
            dict(
                family=f["id"],
                variant=v,
                slot=slot,
                seed=seed,
                score=score(text, f["prompts"][v], f["candidates"]),
            )
        )
    return rows


def test_gates_and_counterfactual_controls(fixture):
    perfect = synthetic(
        fixture, lambda f, v, s: f"{f['prompts'][v]['method']} {f['prompts'][v]['decision']}"
    )
    summary = summarize(fixture, perfect, "complete")
    assert summary["classification"] == "NO-GO"  # All-success saturation is retained.
    assert summary["totals"]["J"] == 96 and summary["nonconstant_groups"] == {"D": 0, "H": 0}
    assert all(
        p["relevant"]["correct_method_change"]
        and p["relevant"]["joint_both"]
        and p["irrelevant"]["correct_and_invariant"]
        for p in summary["matched_slots"]
    )
    mixed = synthetic(fixture, lambda f, v, s: sorted(VALID)[s - 1])
    summary = summarize(fixture, mixed, "complete")
    assert summary["classification"] == "GO_CONSIDER_PROSPECTIVE_QUALIFICATION"
    assert summary["distinguished_groups"] == 24 and summary["distinguished_families"] == 8
    assert all(p["irrelevant"]["invariant"] for p in summary["matched_slots"])
    assert any(p["irrelevant"]["wrong_but_invariant"] for p in summary["matched_slots"])
    assert summarize(fixture, mixed[:-1], "timeout")["classification"] == "INCONCLUSIVE/BLOCKED"
    invalid = synthetic(fixture, lambda f, v, s: "bad")
    assert summarize(fixture, invalid, "complete")["totals"]["valid"] == 0
    bad = copy.deepcopy(mixed)
    bad.append(bad[0])
    with pytest.raises(AssertionError):
        summarize(fixture, bad, "complete")

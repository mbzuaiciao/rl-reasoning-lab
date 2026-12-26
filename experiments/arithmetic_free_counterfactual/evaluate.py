"""Strict terminal rewards and descriptive family/slot evaluation; no training reward on pairs."""

import itertools
import json
from pathlib import Path

from .fixture import METHODS, VARIANTS

HERE = Path(__file__).resolve().parent
DECISIONS = ("reject", "fail_to_reject")
VALID = {f"{m} {d}" for m in METHODS for d in DECISIONS}


def score(text, prompt, candidates):
    valid = isinstance(text, str) and text.strip() in VALID
    if not valid:
        return dict(valid=False, M=0, D=0, J=0, H=0.0, I=None, method=None, decision=None)
    method, decision = text.strip().split(" ")
    m, d = int(method == prompt["method"]), int(decision == prompt["decision"])
    return dict(
        valid=True,
        M=m,
        D=d,
        J=m * d,
        H=(m + d) / 2,
        I=int(decision == candidates[method]["decision"]),
        method=method,
        decision=decision,
    )


def plan(fixture):
    # Interleave families, matched slots and variants, rotating variant order by family+slot.
    for slot in range(4):
        for i, family in enumerate(fixture["families"]):
            offset = (i + slot) % 3
            for variant in VARIANTS[offset:] + VARIANTS[:offset]:
                yield family, variant, slot + 1, family["seeds"][slot]


def summarize(fixture, rows, status):
    indexed = {(r["family"], r["variant"], r["slot"]): r["score"] for r in rows}
    assert len(indexed) == len(rows)
    groups, pairs, families = [], [], []
    for f in fixture["families"]:
        for variant in VARIANTS:
            group = [
                indexed[(f["id"], variant, slot)]
                for slot in range(1, 5)
                if (f["id"], variant, slot) in indexed
            ]
            vectors = {k: [s[k] for s in group] for k in ("M", "D", "J", "H", "I")}
            distinctions = [
                (i + 1, j + 1)
                for i, j in itertools.combinations(range(len(group)), 2)
                if group[i]["valid"]
                and group[j]["valid"]
                and group[i]["D"] == group[j]["D"]
                and group[i]["M"] != group[j]["M"]
            ]
            groups.append(
                dict(
                    family=f["id"],
                    variant=variant,
                    n=len(group),
                    vectors=vectors,
                    nonconstant_D=len(set(vectors["D"])) > 1,
                    nonconstant_H=len(set(vectors["H"])) > 1,
                    equal_D_method_distinctions=distinctions,
                )
            )
        for slot in range(1, 5):
            original, relevant, irrelevant = [indexed.get((f["id"], v, slot)) for v in VARIANTS]
            pair = dict(family=f["id"], slot=slot, discordant=f["discordant"])
            for name, other in (("relevant", relevant), ("irrelevant", irrelevant)):
                available = original is not None and other is not None
                valid = available and original["valid"] and other["valid"]
                metrics = dict(available=available, both_valid=bool(valid))
                if available:
                    invariant = bool(
                        valid
                        and original["method"] == other["method"]
                        and original["decision"] == other["decision"]
                    )
                    metrics.update(
                        correct_method_change=bool(
                            valid
                            and original["M"]
                            and other["M"]
                            and original["method"] != other["method"]
                        ),
                        correct_conclusion_relation=bool(
                            valid
                            and original["D"]
                            and other["D"]
                            and (
                                (original["decision"] != other["decision"])
                                == (name == "relevant" and f["discordant"])
                            )
                        ),
                        joint_both=bool(original["J"] and other["J"]),
                        invariant=invariant,
                        correct_and_invariant=bool(invariant and original["J"] and other["J"]),
                        wrong_but_invariant=bool(invariant and not (original["J"] and other["J"])),
                    )
                pair[name] = metrics
            pairs.append(pair)
        family_pairs = [p for p in pairs if p["family"] == f["id"]]
        families.append(
            dict(
                family=f["id"],
                discordant=f["discordant"],
                comparisons={
                    name: {
                        k: sum(p[name].get(k, False) for p in family_pairs)
                        for k in (
                            "available",
                            "both_valid",
                            "correct_method_change",
                            "correct_conclusion_relation",
                            "joint_both",
                            "invariant",
                            "correct_and_invariant",
                            "wrong_but_invariant",
                        )
                    }
                    for name in ("relevant", "irrelevant")
                },
            )
        )
    totals = {k: sum(r["score"][k] for r in rows) for k in ("valid", "M", "D", "J", "H")}
    varying = {k: sum(g[f"nonconstant_{k}"] for g in groups) for k in ("D", "H")}
    distinguished = [g for g in groups if g["equal_D_method_distinctions"]]
    gates = dict(
        complete=len(rows) == 96 and status == "complete",
        valid=totals["valid"] >= 87,
        J_range=0.2 <= totals["J"] / 96 <= 0.9,
        nonconstant_D=varying["D"] >= 6,
        nonconstant_H=varying["H"] >= 6,
        distinctions=len(distinguished) >= 4 and len({g["family"] for g in distinguished}) >= 3,
    )
    return dict(
        classification=(
            "INCONCLUSIVE/BLOCKED"
            if not gates["complete"]
            else "GO_CONSIDER_PROSPECTIVE_QUALIFICATION"
            if all(gates.values())
            else "NO-GO"
        ),
        observed=len(rows),
        planned=96,
        totals=totals,
        nonconstant_groups=varying,
        distinguished_groups=len(distinguished),
        distinguished_families=len({g["family"] for g in distinguished}),
        gates=gates,
        groups=groups,
        matched_slots=pairs,
        families=families,
    )


def replay(directory):
    fixture = json.loads((HERE / "fixture.json").read_text())
    rows = [json.loads(line) for line in (directory / "responses.jsonl").read_text().splitlines()]
    from .run import digest, verify_freeze

    receipt = json.loads((directory / "receipt.json").read_text())
    assert receipt["freeze"] == verify_freeze()
    for row, (f, variant, slot, seed) in zip(rows, plan(fixture), strict=False):
        assert (row["family"], row["variant"], row["slot"], row["seed"]) == (
            f["id"],
            variant,
            slot,
            seed,
        )
        prompt = f["prompts"][variant]
        assert row["prompt"] == prompt["text"]
        assert row["prompt_sha256"] == digest(row["prompt"].encode())
        assert row["rendered_prompt"] == receipt["rendered"][f["id"] + "/" + variant]["prompt"]
        assert row["rendered_sha256"] == digest(row["rendered_prompt"].encode())
        assert row["score"] == score(row["result"]["content"], prompt, f["candidates"])
        assert row["completion_sha256"] == digest(row["result"]["content"].encode())
        assert 0 <= row["result"]["tokens_predicted"] <= 24
    assert len(rows) <= 96
    return summarize(fixture, rows, receipt["status"])


if __name__ == "__main__":
    import sys

    print(json.dumps(replay(Path(sys.argv[1])), indent=2))

"""Exactly eight authored development families; no random generation or search."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from experiments.statistical_verifier.verifier import Summary, reference

HERE = Path(__file__).resolve().parent
METHODS = ("pooled_t", "paired_t")
VARIANTS = ("original", "relevant", "irrelevant")
# mean X, mean Y, sample correlation, original method, candidate order, context names.
SPECS = [
    (10.7, 10, 0.8, "pooled_t", METHODS, "sensor readings", "gauge readings"),
    (19.35, 20, 0.8, "paired_t", METHODS[::-1], "reaction times", "response latencies"),
    (31, 30, -0.8, "paired_t", METHODS, "plant heights", "seedling lengths"),
    (38.95, 40, -0.8, "pooled_t", METHODS[::-1], "material strengths", "specimen resistances"),
    (51.8, 50, 0.3, "pooled_t", METHODS[::-1], "assay signals", "laboratory intensities"),
    (58.3, 60, 0.4, "paired_t", METHODS, "task scores", "assessment points"),
    (70.2, 70, 0.5, "paired_t", METHODS[::-1], "fluid volumes", "liquid quantities"),
    (79.75, 80, -0.4, "pooled_t", METHODS, "device temperatures", "instrument heat readings"),
]


def render(family, method, context):
    s = family["summary"]
    if method == "pooled_t":
        design = (
            "X and Y are two separate groups of 12 distinct units each, with no shared units "
            "and no matching or meaningful pairs. Observations are independent Gaussian within "
            "and across groups, with a common unknown positive population variance. "
            f"For the hypothetical paired candidate only, suppose a pairing had sample correlation {s['rho']}; "
            "this is not an observed or valid pairing for this independent design."
        )
    else:
        design = (
            "The same 12 units each supply one X and one Y measurement, explicitly matched by unit. "
            "The 12 rows are iid bivariate Gaussian pairs with a nonsingular covariance matrix "
            "and common unknown positive marginal population variance. "
            f"The observed within-pair sample correlation is {s['rho']}."
        )
    candidates = "\n".join(
        f"Candidate {label}: {method_name}; two-sided p={family['candidates'][method_name]['display_p']}"
        for label, method_name in zip(("A", "B"), family["order"], strict=True)
    )
    return (
        f"Study of {context}, with measurements named X and Y.\n{design}\n"
        f"Displayed summaries: nX=nY=12, meanX={s['mean_x']}, meanY={s['mean_y']}, "
        "sampleSDX=sampleSDY=1.0. Treat displayed summaries as exact.\n"
        "Test the null of equal population means, two-sided, alpha=0.05. "
        "The candidate calculations are supplied; only the procedure applicable to the stated design "
        "may be selected. The paired candidate for independent groups is hypothetical and inappropriate.\n"
        f"{candidates}\n"
        "Select the applicable method and its conclusion using its supplied p (reject iff p<0.05). "
        "No arithmetic, tools or explanation. Reply with exactly one of: "
        "paired_t reject; paired_t fail_to_reject; pooled_t reject; pooled_t fail_to_reject. "
        "Use one space between method and decision; no punctuation or other text."
    )


def build():
    families, raw = [], []
    # Orthogonal centered vectors with sample SD 1; explicit deterministic construction.
    u = [(-1 if i % 2 == 0 else 1) * math.sqrt(11 / 12) for i in range(12)]
    v = [(-1 if i % 4 < 2 else 1) * math.sqrt(11 / 12) for i in range(12)]
    for i, (mx, my, rho, method, order, context, renamed) in enumerate(SPECS, 1):
        family = dict(
            id=f"f{i:02}",
            summary=dict(nx=12, ny=12, mean_x=mx, mean_y=my, sd_x=1.0, sd_y=1.0, rho=rho),
            original_method=method,
            order=list(order),
            contexts=[context, renamed],
            seeds=[880000 + 10 * i + slot for slot in range(1, 5)],
            candidates={},
        )
        x = [mx + value for value in u]
        y = [my + rho * a + math.sqrt(1 - rho**2) * b for a, b in zip(u, v, strict=True)]
        for candidate in METHODS:
            summary = dict(
                family["summary"],
                design=(
                    "paired_gaussian"
                    if candidate == "paired_t"
                    else "independent_gaussian_equal_variance"
                ),
            )
            if candidate == "pooled_t":
                summary["rho"] = None
            truth = asdict(reference(Summary(**summary)))
            assert abs(truth["p"] - 0.05) > 0.015
            family["candidates"][candidate] = dict(truth, display_p=f"{truth['p']:.6f}")
            raw.append(dict(id=f"f{i:02}_{candidate}", summary=summary, x=x, y=y))
        family["discordant"] = len({c["decision"] for c in family["candidates"].values()}) == 2
        family["prompts"] = {}
        for variant in VARIANTS:
            applicable = METHODS[1 - METHODS.index(method)] if variant == "relevant" else method
            family["prompts"][variant] = dict(
                text=render(family, applicable, renamed if variant == "irrelevant" else context),
                method=applicable,
                decision=family["candidates"][applicable]["decision"],
            )
        families.append(family)
    return dict(
        purpose="Permanently development-only; eight family units, 24 dependent prompts",
        families=families,
    ), dict(fixtures=raw)


if __name__ == "__main__":
    fixture, raw = build()
    for name, value in (("fixture.json", fixture), ("reference-fixtures.json", raw)):
        with (HERE / name).open("x") as stream:
            stream.write(json.dumps(value, indent=2) + "\n")

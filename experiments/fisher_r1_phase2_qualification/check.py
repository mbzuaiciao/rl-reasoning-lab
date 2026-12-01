"""Issue 73 only: eight development fixtures and a fixed paired-endpoint simulation.

No model APIs, bank generator, scorer runner, cloud access or general inference API.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
from pathlib import Path

import numpy as np
import scipy
from scipy import special, stats

HERE = Path(__file__).resolve().parent
SIZES = np.array([32, 16, 16, 32, 16, 16])
WEIGHTS = SIZES / 128
NUMBERS = ("estimate", "se", "statistic", "df", "p_value")


def scalar_reference(x, y, design):
    """Separate scalar formulas, not scipy.stats.ttest; t tail via incomplete beta."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Fixture inclusion/length")
    if not all(math.isfinite(v) for v in [*x, *y]):
        raise ValueError("Nonfinite fixture")
    if design == "pooled":
        nx, ny = len(x), len(y)
        df = nx + ny - 2
        pooled = ((nx - 1) * statistics.variance(x) + (ny - 1) * statistics.variance(y)) / df
        estimate = statistics.fmean(y) - statistics.fmean(x)
        se = math.sqrt(pooled * (1 / nx + 1 / ny))
    elif design == "paired":
        differences = [b - a for a, b in zip(x, y, strict=True)]
        estimate = statistics.fmean(differences)
        df = len(differences) - 1
        se = math.sqrt(statistics.variance(differences) / len(differences))
    else:
        raise ValueError("Unknown fixture design")
    if se <= 0:
        raise ValueError("Degenerate variance")
    t = estimate / se
    p = float(special.betainc(df / 2, 0.5, df / (df + t * t)))
    return dict(zip(NUMBERS, [estimate, se, t, df, p], strict=True))


def wilson(p, n, z):
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return np.maximum(0, center - half), np.minimum(1, center + half)


def paired_interval(counts, confidence=0.95):
    """Fixed six-stratum Newcombe-10 / MOVER candidate; no optimizer or fitting.

    Counts have axes [..., six strata, 00/01/10/11], F first, Q second.
    Marginal Wilson intervals and corrected phi follow Newcombe (1998) method 10.
    Independent-stratum asymmetric variance recovery is an approximate extension.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape[-2:] != (6, 4) or np.any(counts < 0):
        raise ValueError("Expected six nonnegative paired tables")
    n = counts.sum(axis=-1)
    if not np.all(n == SIZES):
        raise ValueError("Expected fixed 32/16/16 allocations")
    a, b, c, d = np.moveaxis(counts, -1, 0)
    p, q = (c + d) / n, (b + d) / n
    det = a * d - b * c
    denominator = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    numerator = np.where(det > 0, np.maximum(det - n / 2, 0), det)
    rho = np.divide(numerator, denominator, out=np.zeros_like(det), where=denominator > 0)
    z = float(special.ndtri((1 + confidence) / 2))
    lp, up = wilson(p, n, z)
    lq, uq = wilson(q, n, z)
    low_width = np.sqrt(
        np.maximum(0, (p - lp) ** 2 + (uq - q) ** 2 - 2 * rho * (p - lp) * (uq - q))
    )
    high_width = np.sqrt(
        np.maximum(0, (up - p) ** 2 + (q - lq) ** 2 - 2 * rho * (up - p) * (q - lq))
    )
    estimate = np.sum(WEIGHTS * (p - q), axis=-1)
    low = np.maximum(-1, estimate - np.sqrt(np.sum((WEIGHTS * low_width) ** 2, axis=-1)))
    high = np.minimum(1, estimate + np.sqrt(np.sum((WEIGHTS * high_width) ** 2, axis=-1)))
    return estimate, low, high


def mc_summary(events):
    k, n = int(np.count_nonzero(events)), len(events)
    low, high = wilson(k / n, n, float(special.ndtri(0.975)))
    return {
        "successes": k,
        "replicates": n,
        "rate": k / n,
        "MC_95_Wilson": [float(low), float(high)],
    }


def probabilities(delta, q, share=0.5):
    delta, q = np.broadcast_arrays(np.asarray(delta) + np.zeros(6), np.asarray(q) + np.zeros(6))
    result = np.stack(
        [(1 - q) * (1 - share), (q - delta) / 2, (q + delta) / 2, (1 - q) * share], axis=-1
    )
    if np.any(result < -1e-14) or not np.allclose(result.sum(axis=1), 1):
        raise ValueError("Incompatible paired probabilities")
    return np.maximum(result, 0)


def draw(rng, reps, probs):
    return np.stack(
        [rng.multinomial(int(n), p, size=reps) for n, p in zip(SIZES, probs, strict=True)], axis=1
    )


def hoeffding_half_width(confidence=0.95):
    """Established bounded independent-mean inequality, d_i in [-1,1]."""
    return math.sqrt(2 * math.log(2 / (1 - confidence)) / 128)


def fallback_exact_power(probs, confidence=0.95):
    """Finite trinomial convolution, not simulation or another candidate fit.

    Added after the prespecified interval failed; conservative fallback is
    diagnostic only, not a post-hoc replacement qualification success.
    """
    distribution = np.array([1.0])
    for n, p in zip(SIZES, probs, strict=True):
        step = np.array([p[1], p[0] + p[3], p[2]])  # d=-1,0,+1
        for _ in range(int(n)):
            distribution = np.convolve(distribution, step)
    sums = np.arange(-128, 129)
    assert abs(distribution.sum() - 1) < 1e-12
    return float(distribution[sums / 128 + hoeffding_half_width(confidence) < 0].sum())


def prepare():
    """Tiny hand-constructed cases, never the 128-dataset experimental bank."""
    v = np.array([-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    cases = [
        ("pooled_positive", "pooled", v, v[::-1] + 1.5),
        ("pooled_reversed", "pooled", v[::-1] + 1.5, v),
    ]
    for name, t in [
        ("paired_positive", 2.0),
        ("paired_reversed", -2.0),
        ("alpha_below", float(special.stdtrit(7, 0.975)) * 1.00001),
        ("alpha_above", float(special.stdtrit(7, 0.975)) * 0.99999),
        ("small_p", 50.0),
        ("constant", None),
    ]:
        before = v / 4 + 10
        diff = np.ones(8) if t is None else v + t * statistics.stdev(v) / math.sqrt(8)
        cases.append((name, "paired", before, before + diff))
    with (HERE / "fixtures.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["fixture", "design", "unit", "x", "y"])
        for name, design, x, y in cases:
            for i, (a, b) in enumerate(zip(x, y, strict=True)):
                writer.writerow([name, design, i, format(a, ".17g"), format(b, ".17g")])
    profiles = {
        "ordinary": [[12, 8, 4, 8], [6, 4, 2, 4]],
        "all_success": [[0, 0, 0, 32], [0, 0, 0, 16]],
        "all_failure": [[32, 0, 0, 0], [16, 0, 0, 0]],
        "all_negative": [[0, 32, 0, 0], [0, 16, 0, 0]],
        "all_positive": [[0, 0, 32, 0], [0, 0, 16, 0]],
        "perfect_concordance": [[16, 0, 0, 16], [8, 0, 0, 8]],
        "one_discordant": [[15, 1, 0, 16], [7, 1, 0, 8]],
        "negative_correlation": [[0, 20, 12, 0], [0, 10, 6, 0]],
    }
    with (HERE / "paired-tables.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["fixture", "stratum", "n00", "n01", "n10", "n11"])
        for name, rows in profiles.items():
            for i, n in enumerate(SIZES):
                writer.writerow([name, i, *rows[0 if n == 32 else 1]])


def references():
    grouped = {}
    for row in csv.DictReader((HERE / "fixtures.csv").open()):
        item = grouped.setdefault(row["fixture"], {"design": row["design"], "x": [], "y": []})
        item["x"].append(float(row["x"]))
        item["y"].append(float(row["y"]))
    result = {}
    for name, data in grouped.items():
        try:
            result[name] = scalar_reference(**data)
        except ValueError as error:
            result[name] = {"blocked": str(error)}
    r = {x["fixture"]: x for x in csv.DictReader((HERE / "r-fixtures.tsv").open(), delimiter="\t")}
    for name, values in result.items():
        if "blocked" in values:
            assert r[name]["status"] == "blocked", name
            continue
        for key, value in values.items():
            observed = float(r[name][key])
            assert abs(value - observed) <= 1e-8 + 1e-6 * abs(observed), (name, key)
        assert (values["p_value"] < 0.05) == (float(r[name]["p_value"]) < 0.05)
    return result


def verify_tables():
    groups = {}
    for row in csv.DictReader((HERE / "paired-tables.csv").open()):
        groups.setdefault(row["fixture"], []).append(
            [int(row[k]) for k in ["n00", "n01", "n10", "n11"]]
        )
    rows = list(csv.DictReader((HERE / "r-intervals.tsv").open(), delimiter="\t"))
    for row in rows:
        actual = paired_interval(groups[row["fixture"]], float(row["confidence"]))
        assert np.allclose(
            actual, [float(row[k]) for k in ["estimate", "low", "high"]], atol=1e-12, rtol=1e-12
        )
    return {"independent_R_tables": len(rows), "tolerance": "1e-12 absolute + relative"}


def qualification():
    plan = json.loads((HERE / "plan.json").read_text())
    refs = references()
    tables = verify_tables()
    analytic = {}
    r_power = {
        x["design"]: x for x in csv.DictReader((HERE / "r-power.tsv").open(), delimiter="\t")
    }
    for name, df, ncp in [
        ("independent", 78, 0.8 * math.sqrt(20)),
        ("paired", 39, 0.55 * math.sqrt(40)),
    ]:
        critical = float(special.stdtrit(df, 0.975))
        power = float(stats.nct.cdf(-critical, df, ncp) + stats.nct.sf(critical, df, ncp))
        assert abs(power - float(r_power[name]["power"])) < 1e-8
        analytic[name] = {
            "df": df,
            "ncp": ncp,
            "power": power,
            "base_R_power": float(r_power[name]["power"]),
            "expected_rejection_fraction": 0.5 * 0.05 + 0.5 * power,
        }
    rng = np.random.Generator(np.random.PCG64(plan["seed"]))
    reps = plan["replicates_per_scenario"]
    scenarios = []
    for spec in plan["scenarios"]:
        probs = probabilities(spec["delta"], spec["q"], spec.get("concordant_success_share", 0.5))
        truth = float(WEIGHTS @ (probs[:, 2] - probs[:, 1]))
        counts = draw(rng, reps, probs)
        row = {"name": spec["name"], "true_delta": truth}
        for confidence in [0.95, 0.975]:
            _, low, high = paired_interval(counts, confidence)
            row[str(confidence)] = {
                "coverage": mc_summary((low <= truth + 1e-14) & (high >= truth - 1e-14)),
                "negative_claim": mc_summary(high < 0),
                "mean_width": float(np.mean(high - low)),
            }
        scenarios.append(row)
    joint = []
    for spec in plan["joint_scenarios"]:
        pr = probabilities(spec["R_delta"], spec["R_q"])
        pd = probabilities(spec["D_delta"], spec["D_q"])
        if spec.get("coupling") == "shared_uniform":
            cr, cd = [], []
            for h, n in enumerate(SIZES):
                u = rng.random((reps, int(n)))
                cr.append(
                    np.stack(
                        [(np.searchsorted(pr[h].cumsum(), u) == k).sum(axis=1) for k in range(4)],
                        axis=1,
                    )
                )
                cd.append(
                    np.stack(
                        [(np.searchsorted(pd[h].cumsum(), u) == k).sum(axis=1) for k in range(4)],
                        axis=1,
                    )
                )
            r_counts, d_counts = np.stack(cr, axis=1), np.stack(cd, axis=1)
        else:
            r_counts, d_counts = draw(rng, reps, pr), draw(rng, reps, pd)
        _, _, rhigh = paired_interval(r_counts, 0.975)
        _, dlow, _ = paired_interval(d_counts, 0.975)
        joint.append(
            {
                "name": spec["name"],
                "evidence_sign": mc_summary(rhigh < 0),
                "decision_sign": mc_summary(dlow > 0),
                "tradeoff": mc_summary((rhigh < 0) & (dlow > 0)),
            }
        )
    coverage_go = all(
        x[str(c)]["coverage"]["MC_95_Wilson"][0] >= threshold
        for x in scenarios
        for c, threshold in [(0.95, 0.94), (0.975, 0.965)]
    )
    power_go = all(
        x["0.95"]["negative_claim"]["MC_95_Wilson"][0] >= 0.8
        for x in scenarios
        if x["name"] in ["deficit_q02", "deficit_q05", "deficit_q065"]
    )
    fallback = {
        "status": "Post-failure conservative diagnostic; no method-selection GO",
        "half_width_95": hoeffding_half_width(0.95),
        "half_width_975": hoeffding_half_width(0.975),
        "exact_primary_power": {
            x["name"]: fallback_exact_power(
                probabilities(x["delta"], x["q"], x.get("concordant_success_share", 0.5))
            )
            for x in plan["scenarios"]
            if x["name"].startswith("deficit_") or x["name"] == "heterogeneous_deficit"
        },
    }
    for row in csv.DictReader((HERE / "r-fallback.tsv").open(), delimiter="\t"):
        q = float(row["q"])
        python_power = fallback_exact_power(probabilities(-0.2, q))
        assert abs(python_power - float(row["power"])) < 1e-12
    fallback["independent_R_conditional_binomial_crosscheck"] = (
        "four homogeneous q scenarios, tolerance 1e-12"
    )
    sources = [
        "plan.json",
        "check.py",
        "reference.R",
        "run_r.mjs",
        "fixtures.csv",
        "paired-tables.csv",
        "r-fixtures.tsv",
        "r-power.tsv",
        "r-intervals.tsv",
        "r-runtime.json",
        "r-fallback.tsv",
        "report_checks.py",
    ]
    result = {
        "scope": "Development-only CPU qualification, no experimental bank",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "plan_sha256": hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest(),
        "gaussian_power": analytic,
        "reference_fixtures": refs,
        "paired_interval_crosscheck": tables,
        "coverage_and_primary_power": scenarios,
        "joint_power": joint,
        "conservative_fallback": fallback,
        "gates": {
            "coverage": coverage_go,
            "power": power_go,
            "overall": "GO" if coverage_go and power_go else "NO-GO",
        },
        "sources_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sources},
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "gaussian_power": analytic,
                "gates": result["gates"],
                "scenarios": [
                    {
                        "name": x["name"],
                        "coverage": x["0.95"]["coverage"]["rate"],
                        "negative_claim": x["0.95"]["negative_claim"]["rate"],
                    }
                    for x in scenarios
                ],
                "fallback": fallback,
                "joint": joint,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare-development", "qualify"])
    args = parser.parse_args()
    if args.mode == "prepare-development":
        prepare()
    else:
        qualification()

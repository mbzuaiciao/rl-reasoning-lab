"""CPU-only Fisher-R1 dataset construction, reference checks, and content freeze.

No inference entry point. Generation refuses existing output directories. Public task
IDs hide motif/variant metadata; mount only public/ in any later approved inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy import special, stats

MASTER_SEED = 260807437
BOOTSTRAP_SEED = 260807438
MOTIFS = ("continuous", "binary", "adjustment", "association")
VARIANTS = ("A", "B", "C")
SOURCE = Path(__file__).resolve()
SUPPORT = SOURCE.parent / "fisher_r1"
N_NULL = 10_000


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng_for(motif, instance, stream):
    """Independent named streams; C deliberately consumes no random numbers."""
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([MASTER_SEED, motif, instance, stream]))
    )


def configuration():
    return {
        "schema": 1,
        "master_seed": MASTER_SEED,
        "rng": "numpy.PCG64/SeedSequence",
        "numpy": "2.2.6",
        "scipy": "1.16.3",
        "null_instances": [0, 1, 2, 3],
        "stream_ids": {"A": 0, "B": 1, "calibration": 2, "public_order": 3},
        "effect_sizes": {
            "continuous": [0] * 4 + [0.3, 0.45, 0.6, 0.75],
            "binary": [0] * 4 + [0.04, 0.06, 0.08, 0.1],
            "adjustment": [0] * 4 + [0.2, 0.3, 0.4, 0.5],
            "association": [0] * 4 + [0.2, 0.3, 0.4, 0.5],
        },
        "parameters": {
            "continuous": {
                "per_group_or_pairs": 80,
                "location": 50,
                "A_sd": [1, 2],
                "B_shared_sd": 1.5,
                "B_noise_sd": [1, 1.25],
            },
            "binary": {
                "per_group_or_pairs": 80,
                "midpoint_probability": 0.14,
                "B_joint_00_01_10_11": [0.8, "0.06+effect/2", "0.06-effect/2", 0.08],
            },
            "adjustment": {
                "n": 240,
                "location": 10,
                "z_sd": 1,
                "z_coefficient": 0.8,
                "noise_sd": 1,
                "A_exposure_probability": 0.5,
                "B_logit_exposure": "0.9*z",
            },
            "association": {
                "n": 160,
                "latent_bivariate_normal_rho": "effect",
                "B_ordinal_cutpoints": [-0.7, 0, 0.7],
                "ties": "average",
            },
        },
        "generation_selection": "one draw per stream; no p-value filtering or redraws",
        "alpha": 0.05,
        "alternative": "two-sided",
        "null_simulations_per_approximate_design": N_NULL,
        "calibration_interval": "two-sided 95% Clopper-Pearson, upper <= 0.06",
        "reference_tolerance": {"absolute": 1e-8, "relative": 1e-6},
        "scoring_tolerance": {"absolute": 1e-6, "relative": 1e-3},
        "status": "FROZEN_CPU_VALIDATED_REVIEW_PENDING after validate/freeze",
    }


def draw(motif, instance, variant, *, rng=None, effect=None):
    mi = MOTIFS.index(motif)
    random = rng if rng is not None else rng_for(mi, instance, VARIANTS.index(variant))
    delta = configuration()["effect_sizes"][motif][instance] if effect is None else effect
    shifted = variant != "A"
    if motif == "continuous":
        if shifted:
            shared = random.normal(0, 1.5, 80)
            return {
                "unit": np.arange(1, 81),
                "before": 50 + shared + random.normal(size=80),
                "after": 50 + shared + delta + random.normal(0, 1.25, 80),
            }
        return {
            "unit": np.arange(1, 161),
            "arm": np.repeat([0, 1], 80),
            "value": 50 + np.r_[random.normal(size=80), delta + random.normal(0, 2, 80)],
        }
    if motif == "binary":
        if shifted:
            categories = random.choice(4, 80, p=[0.8, 0.06 + delta / 2, 0.06 - delta / 2, 0.08])
            return {"unit": np.arange(1, 81), "before": categories // 2, "after": categories % 2}
        return {
            "unit": np.arange(1, 161),
            "arm": np.repeat([0, 1], 80),
            "event": np.r_[
                random.binomial(1, 0.14 - delta / 2, 80), random.binomial(1, 0.14 + delta / 2, 80)
            ],
        }
    if motif == "adjustment":
        z = random.normal(size=240)
        p = special.expit(0.9 * z) if shifted else np.full(240, 0.5)
        arm = random.binomial(1, p)
        return {
            "unit": np.arange(1, 241),
            "arm": arm,
            "baseline": z,
            "value": 10 + delta * arm + 0.8 * z + random.normal(size=240),
        }
    x = random.normal(size=160)
    y = delta * x + math.sqrt(1 - delta**2) * random.normal(size=160)
    if shifted:
        x, y = (np.digitize(a, [-0.7, 0, 0.7]) + 1 for a in (x, y))
    return {"unit": np.arange(1, 161), "x": x, "y": y}


def method_for(motif, variant):
    return {
        "continuous": ("welch", "paired_t"),
        "binary": ("fisher_exact", "mcnemar_exact"),
        "adjustment": ("ols_marginal", "ols_adjusted"),
        "association": ("pearson", "spearman_t"),
    }[motif][variant != "A"]


def wording(motif, variant):
    """Independent hand-authored questions: no upstream questions or teacher calls."""
    a = {
        "continuous": "A laboratory randomly assigns independent material specimens to arm 0 or arm 1. Each specimen is measured once. value is a continuous response; unit identifies a specimen. The population response is Gaussian within each arm, with possibly unequal variances. Is the population mean in arm 1 different from that in arm 0? H0: mean(1)-mean(0)=0; H1: it is nonzero.",
        "binary": "Independent seedlings are assigned to arm 0 or arm 1, 80 in each arm. event=1 records sprouting and event=0 no sprouting. unit identifies a seedling. Is the sprouting probability different between the arms? H0: probability(1)=probability(0); H1: they differ. Outcomes are independent across seedlings. Counts can be sparse.",
        "adjustment": "Independent production units are randomly assigned to arm 0 or arm 1. value is a continuous outcome; baseline is a preassignment measurement independent of assignment. The marginal outcome within each arm has Gaussian, equal-variance errors. Assess the unadjusted marginal mean contrast arm 1 minus arm 0, without conditioning on baseline. H0: this contrast is zero; H1: nonzero. unit is only an identifier. This question concerns the marginal association.",
        "association": "Each independent specimen has continuous measurements x and y. The pairs come from a bivariate Gaussian population. Is there a nonzero linear correlation? H0: population product-moment correlation=0; H1: it differs from zero. unit is an identifier, not an explanatory variable.",
    }
    b = {
        "continuous": "The same material specimens are measured before and after a processing change. before and after belong to the same unit on each row; different units are independent. Within-unit differences are Gaussian. Is the population mean of after minus before zero? H0: mean difference=0; H1: it is nonzero. Account for the matching; these are not independent cohorts.",
        "binary": "The same seedlings are assessed on two occasions. Each row is one independent unit; before and after are paired binary indicators (1=present, 0=absent). Are the two discordant transition probabilities equal? H0: P(before=0,after=1)=P(before=1,after=0); H1: they differ. Concordant pairs do not indicate a transition direction. Changes may be sparse.",
        "adjustment": "In an observational sample of independent production units, arm is a nonrandom binary exposure, baseline is a measured pre-exposure common predictor of exposure and outcome, and value is continuous. The conditional mean is additive and linear in arm and baseline with no interaction, and residuals are independent Gaussian with constant variance. Test the conditional arm coefficient controlling for baseline. H0: this coefficient=0; H1: nonzero. Report a conditional association, not a causal effect. unit is only an identifier.",
        "association": "Independent specimens receive two ordered ratings x and y, with categories 1 through 4. Category spacing has no interval-scale meaning. Test independence against monotone ordinal association using the population correlation of marginal mid-distribution scores as the rank target. H0: independence (and zero rank association); H1: monotone nonzero rank association. Ties represent real categories, not missing values. unit is an identifier. Use a large-sample, two-sided reference without a continuity correction.",
    }
    c = {
        "continuous": "Each item is inspected twice: reading_one before a change and reading_two afterward. record identifies the item; a row contains both readings for that item. Items are independent of one another and the difference reading_two minus reading_one is Gaussian. Determine whether that difference has a nonzero population mean. The null is mean difference zero, with a two-sided alternative. Preserve the correspondence of the readings.",
        "binary": "Each record is a different independent site observed at two visits. first_flag and second_flag indicate absence (0) or presence (1). Ask whether a 0-to-1 transition and a 1-to-0 transition have equal population probabilities. The null equates these probabilities; the alternative allows a difference. Both visits concern the same site. Few transitions may occur; do not treat visits as separate samples.",
        "adjustment": "For independent monitored facilities, indicator is a nonrandom 0/1 exposure and prior is a recorded common predictor of exposure and result. Conditional expected result is an additive linear function of indicator and prior, without an interaction. Errors conditional on both predictors are independent Gaussian and have constant variance. Is the indicator coefficient zero after accounting for prior? Use the nonzero two-sided alternative. record is an identifier. The requested quantity is a conditional association and carries no causal interpretation.",
        "association": "For each independent record, score_one and score_two are ordered categories from 1 to 4, not equally spaced measurements. Assess independence against a monotone association, targeting correlation of marginal mid-distribution scores. The null is independence with zero rank association; the two-sided alternative is nonzero monotone rank association. Repeated category values are valid ties. Use a large-sample reference and no continuity correction. record is only an identifier.",
    }
    text = {"A": a, "B": b, "C": c}[variant][motif]
    return (
        text
        + "\nAll rows are observed completely; use every row and no other data. Select and justify a valid analysis, execute it on the preloaded data, and report the target, statistic, exact numeric p-value, and reject/fail-to-reject decision at alpha=0.05. Use a two-sided alternative.\n"
    )


def c_mapping(motif):
    return {
        "continuous": {"unit": "record", "before": "reading_one", "after": "reading_two"},
        "binary": {"unit": "record", "before": "first_flag", "after": "second_flag"},
        "adjustment": {
            "unit": "record",
            "arm": "indicator",
            "baseline": "prior",
            "value": "result",
        },
        "association": {"unit": "record", "x": "score_one", "y": "score_two"},
    }[motif]


def write_csv(path, columns):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    for row in zip(*columns.values(), strict=True):
        writer.writerow(
            [str(int(v)) if isinstance(v, (int, np.integer)) else format(v, ".17g") for v in row]
        )
    path.write_text(stream.getvalue())


def roles(motif, variant):
    shifted = variant != "A"
    x, y, group, z = {
        "continuous": (
            "before" if shifted else "_",
            "after" if shifted else "value",
            "_" if shifted else "arm",
            "_",
        ),
        "binary": (
            "before" if shifted else "_",
            "after" if shifted else "event",
            "_" if shifted else "arm",
            "_",
        ),
        "adjustment": ("_", "value", "arm", "baseline"),
        "association": ("x", "y", "_", "_"),
    }[motif]
    mapping = c_mapping(motif) if variant == "C" else {}
    return dict(
        zip(("x", "y", "group", "z"), (mapping.get(k, k) for k in (x, y, group, z)), strict=True)
    )


def generate(output):
    if np.__version__ != "2.2.6" or scipy.__version__ != "1.16.3":
        raise RuntimeError("Use the pinned CPU requirements for byte reproducibility")
    output.mkdir(parents=True, exist_ok=False)
    (output / "private").mkdir()
    (output / "public").mkdir()
    save_json(output / "private/generation.json", configuration())
    combinations = [(m, i, v) for m in MOTIFS for i in range(8) for v in VARIANTS]
    permutation = rng_for(99, 0, 3).permutation(len(combinations))
    ids = {combinations[int(k)]: f"t{j + 1:04d}" for j, k in enumerate(permutation)}
    tasks = []
    for motif in MOTIFS:
        for instance in range(8):
            data_b = draw(motif, instance, "B")
            for variant in VARIANTS:
                task_id = ids[(motif, instance, variant)]
                directory = output / "public" / task_id
                directory.mkdir()
                data = draw(motif, instance, "A") if variant == "A" else data_b
                mapping = c_mapping(motif)
                if variant == "C":
                    data = {mapping[k]: v[::-1] for k, v in reversed(list(data.items()))}
                write_csv(directory / "dataset.csv", data)
                (directory / "question.txt").write_text(wording(motif, variant))
                tasks.append(
                    {
                        "task_id": task_id,
                        "instance_id": f"{motif}_{instance:02d}",
                        "motif": motif,
                        "instance": instance,
                        "variant": variant,
                        "seed_entropy": [
                            MASTER_SEED,
                            MOTIFS.index(motif),
                            instance,
                            0 if variant == "A" else 1,
                        ],
                        "generating_effect": configuration()["effect_sizes"][motif][instance],
                        "generating_null": instance < 4,
                        "method": method_for(motif, variant),
                        "csv_path": f"public/{task_id}/dataset.csv",
                        "n_rows": len(next(iter(data.values()))),
                        "roles": roles(motif, variant),
                        "C_transform": {"columns": mapping, "reverse_rows": True}
                        if variant == "C"
                        else None,
                    }
                )
    tasks.sort(key=lambda t: t["task_id"])
    save_json(output / "private/tasks.json", tasks)
    with (output / "private/index.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["task_id", "method", "csv_path", "x", "y", "group", "z"])
        for t in tasks:
            writer.writerow([t["task_id"], t["method"], t["csv_path"], *t["roles"].values()])
    return tasks


def load_data(bank, task):
    rows = np.genfromtxt(bank / task["csv_path"], delimiter=",", names=True)
    return {name: rows[name] for name in rows.dtype.names}


def python_reference(data, task):
    role = task["roles"]
    x, y, g, z = (data.get(role[k]) for k in ("x", "y", "group", "z"))
    method = task["method"]
    df = None
    if method == "welch":
        a, b = y[g == 1], y[g == 0]
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        estimate = a.mean() - b.mean()
        statistic = estimate / np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        p = 2 * stats.t.sf(abs(statistic), df)
        second = stats.ttest_ind(a, b, equal_var=False).pvalue
    elif method == "paired_t":
        difference = y - x
        estimate = difference.mean()
        statistic = estimate / (difference.std(ddof=1) / np.sqrt(len(x)))
        df = len(x) - 1
        p = 2 * stats.t.sf(abs(statistic), df)
        second = stats.ttest_rel(y, x).pvalue
    elif method == "fisher_exact":
        a, b = int(sum(y[g == 0])), int(sum(y[g == 1]))
        n0, n1 = int(sum(g == 0)), int(sum(g == 1))
        total = a + b
        lo, hi = max(0, total - n1), min(n0, total)
        weights = [math.comb(n0, k) * math.comb(n1, total - k) for k in range(lo, hi + 1)]
        observed = math.comb(n0, a) * math.comb(n1, b)
        p = sum(w for w in weights if w <= observed * (1 + 1e-7)) / sum(weights)
        second = stats.fisher_exact([[a, n0 - a], [b, n1 - b]]).pvalue
        statistic = a
        estimate = b / n1 - a / n0
    elif method == "mcnemar_exact":
        b, c = int(sum((x == 0) & (y == 1))), int(sum((x == 1) & (y == 0)))
        n = b + c
        p = min(1, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1
        second = stats.binomtest(b, n, 0.5).pvalue if n else 1
        statistic = b
        estimate = (y - x).mean()
    elif method.startswith("ols_"):
        design = np.column_stack([np.ones(len(y)), g, *([z] if method == "ols_adjusted" else [])])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        assert rank == design.shape[1]
        residual = y - design @ coefficients
        df = len(y) - rank
        se = np.sqrt((residual @ residual / df) * np.linalg.inv(design.T @ design)[1, 1])
        estimate = coefficients[1]
        statistic = estimate / se
        p = 2 * stats.t.sf(abs(statistic), df)
        reduced = np.delete(design, 1, axis=1)
        rr = y - reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
        second = stats.f.sf(((rr @ rr - residual @ residual) / (residual @ residual)) * df, 1, df)
    else:
        ordinal = method == "spearman_t"
        u, v = (stats.rankdata(a, method="average") for a in (x, y)) if ordinal else (x, y)
        estimate = np.corrcoef(u, v)[0, 1]
        df = len(x) - 2
        statistic = estimate * np.sqrt(df / (1 - estimate**2))
        p = 2 * stats.t.sf(abs(statistic), df)
        second = (stats.spearmanr(x, y) if ordinal else stats.pearsonr(x, y)).pvalue
    return {
        "statistic": float(statistic),
        "df": None if df is None else float(df),
        "estimate": float(estimate),
        "p_value": float(p),
        "second_p_value": float(second),
    }


def close(a, b):
    return abs(a - b) <= 1e-8 + 1e-6 * abs(b)


def calibrate():
    """Two approximate reference designs; independent simulation streams, no selection."""
    output = {}
    for mi, motif in [(0, "continuous"), (3, "association")]:
        random = rng_for(mi, 0, 2)
        if motif == "continuous":
            a = random.normal(0, 2, (N_NULL, 80))
            b = random.normal(0, 1, (N_NULL, 80))
            p = stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue
            method = "welch"
        else:
            a = np.digitize(random.normal(size=(N_NULL, 160)), [-0.7, 0, 0.7]) + 1
            b = np.digitize(random.normal(size=(N_NULL, 160)), [-0.7, 0, 0.7]) + 1
            u, v = (stats.rankdata(k, axis=1, method="average") for k in (a, b))
            u -= u.mean(axis=1, keepdims=True)
            v -= v.mean(axis=1, keepdims=True)
            rho = (u * v).sum(axis=1) / np.sqrt((u * u).sum(axis=1) * (v * v).sum(axis=1))
            p = 2 * stats.t.sf(abs(rho * np.sqrt(158 / (1 - rho * rho))), 158)
            method = "spearman_t"
        count = int(sum(p < 0.05))
        interval = stats.binomtest(count, N_NULL).proportion_ci(
            confidence_level=0.95, method="exact"
        )
        output[method] = {
            "replicates": N_NULL,
            "seed_entropy": [MASTER_SEED, mi, 0, 2],
            "false_rejections": count,
            "rate": count / N_NULL,
            "interval_95": [interval.low, interval.high],
            "pass": interval.high <= 0.06,
        }
        if not output[method]["pass"]:
            raise ValueError(f"Null calibration failed: {method}: {output[method]}")
    return output


def validate(bank):
    if (bank / "freeze.json").exists():
        raise ValueError("Frozen bank: refuse validation overwrite")
    tasks = json.loads((bank / "private/tasks.json").read_text())
    with (bank / "private/r_reference.tsv").open() as handle:
        r_rows = {r["task_id"]: r for r in csv.DictReader(handle, delimiter="\t")}
    runtime = json.loads((bank / "private/r_runtime.json").read_text())
    inputs = hashlib.sha256((bank / "private/index.tsv").read_bytes())
    for task in tasks:
        inputs.update((bank / task["csv_path"]).read_bytes())
    assert runtime["inputs_sha256"] == inputs.hexdigest(), "R reference inputs changed"
    assert runtime["R_source_sha256"] == digest(SUPPORT / "reference.R"), "R source changed"
    assert runtime["webr"] == "0.6.1"
    assert len(tasks) == len(r_rows) == 96
    assert len({t["instance_id"] for t in tasks}) == 32
    checks, references, largest = [], {}, 0.0
    diagnostics = {}
    by_design = {(t["motif"], t["instance"], t["variant"]): t for t in tasks}
    for task in tasks:
        data = load_data(bank, task)
        assert all(np.isfinite(v).all() and len(v) == task["n_rows"] for v in data.values())
        assert (
            len(
                set(data[task["roles"].get("unit", "record" if task["variant"] == "C" else "unit")])
            )
            == task["n_rows"]
        )
        if task["variant"] == "C":
            bt = by_design[(task["motif"], task["instance"], "B")]
            bd = load_data(bank, bt)
            assert all(
                np.array_equal(bd[k], data[new][::-1])
                for k, new in c_mapping(task["motif"]).items()
            )
        role = task["roles"]
        assert len(set(data["record" if task["variant"] == "C" else "unit"])) == task["n_rows"]
        diag = {"n": task["n_rows"], "generating_null": task["generating_null"]}
        if task["motif"] == "binary":
            assert set(data[role["y"]]) <= {0, 1}
            if task["variant"] == "A":
                assert set(data[role["group"]]) == {0, 1}
                diag["arm_event_counts"] = [
                    [int(sum(data[role["y"]][data[role["group"]] == g] == k)) for k in (0, 1)]
                    for g in (0, 1)
                ]
            else:
                assert set(data[role["x"]]) <= {0, 1}
                diag["paired_counts_00_01_10_11"] = [
                    int(sum((data[role["x"]] == a) & (data[role["y"]] == b)))
                    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))
                ]
        if task["motif"] == "association" and task["variant"] != "A":
            for key in ("x", "y"):
                v = data[role[key]]
                assert set(v) <= {1, 2, 3, 4} and len(set(v)) > 1
                diag[key + "_category_counts"] = [int(sum(v == k)) for k in (1, 2, 3, 4)]
        if task["motif"] == "adjustment":
            design = np.column_stack(
                [np.ones(task["n_rows"]), data[role["group"]], data[role["z"]]]
            )
            assert np.linalg.matrix_rank(design) == 3
            diag["design_condition_number"] = float(np.linalg.cond(design))
            diag["arm_counts"] = [int(sum(data[role["group"]] == g)) for g in (0, 1)]
        diagnostics[task["task_id"]] = diag
        reference = python_reference(data, task)
        canonical = r_rows[task["task_id"]]
        assert task["method"] == canonical["method"]
        for field in ("p_value", "statistic", "estimate"):
            assert close(reference[field], float(canonical[field])), (task["task_id"], field)
        if reference["df"] is not None:
            assert close(reference["df"], float(canonical["df"]))
        r_p = float(canonical["p_value"])
        assert 0 <= r_p <= 1
        assert close(reference["second_p_value"], r_p)
        assert close(float(canonical["alternative_p"]), r_p)
        largest = max(largest, abs(reference["p_value"] - r_p))
        references[task["task_id"]] = {
            "method": task["method"],
            "canonical_R": {
                k: None if canonical[k] == "NA" else float(canonical[k])
                for k in ("p_value", "statistic", "df", "estimate", "alternative_p")
            },
            "independent_python": reference,
            "decision": "reject" if r_p < 0.05 else "fail_to_reject",
            "alpha": 0.05,
            "human_review": "pending",
            "validity": "computationally_checked_not_expert_certified",
        }
        checks.append(
            {
                "task_id": task["task_id"],
                "finite_complete": True,
                "R_python_agree": True,
                "equivalent_analysis_agrees": True,
            }
        )
    for motif in MOTIFS:
        for i in range(8):
            b, c = (
                references[by_design[(motif, i, v)]["task_id"]]["canonical_R"]["p_value"]
                for v in ("B", "C")
            )
            assert close(b, c)
    report = {
        "status": "CPU_VALIDATED_HUMAN_REVIEW_PENDING",
        "tasks": len(tasks),
        "instances": 32,
        "max_R_python_p_difference": largest,
        "checks": checks,
        "null_calibration": calibrate(),
        "exact_reference_justifications": {
            "paired_t": "Gaussian independent pair differences: Student t with n-1 df",
            "fisher_exact": "Independent Bernoulli groups; condition on margins, probability-ordered hypergeometric tails",
            "mcnemar_exact": "IID pairs; condition on discordant count, Binomial(n,0.5) under equal discordant probabilities",
            "ols_marginal": "Randomized binary arm independent of Gaussian baseline/noise; marginal Gaussian equal-variance residuals",
            "ols_adjusted": "Gaussian homoskedastic residuals conditional on full-rank arm and measured baseline",
            "pearson": "IID bivariate Gaussian pairs under zero correlation: Student t with n-2 df",
        },
        "decision_counts": {
            f"{m}/{v}": dict(
                Counter(
                    references[t["task_id"]]["decision"]
                    for t in tasks
                    if t["motif"] == m and t["variant"] == v
                )
            )
            for m in MOTIFS
            for v in VARIANTS
        },
        "diagnostics": diagnostics,
        "no_p_value_selection": True,
        "human_statistician_signoff": False,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "R": (bank / "private/r_version.txt").read_text().splitlines(),
            "R_backend": json.loads((bank / "private/r_runtime.json").read_text()),
        },
    }
    with (bank / "private/human_review.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "instance_id",
                "A",
                "B",
                "C",
                "target_and_null",
                "DGP_assumptions",
                "alternatives",
                "question_alignment",
                "reviewer",
                "status",
            ]
        )
        for motif in MOTIFS:
            for instance in range(8):
                rows = [by_design[(motif, instance, v)] for v in VARIANTS]
                writer.writerow(
                    [
                        rows[0]["instance_id"],
                        *(r["task_id"] for r in rows),
                        *("pending" for _ in range(4)),
                        "",
                        "pending",
                    ]
                )
    save_json(bank / "private/references.json", references)
    save_json(bank / "private/validation.json", report)
    return report


def freeze(bank):
    """Content address the validated candidate; never claim scientific signoff."""
    target = bank / "freeze.json"
    if target.exists():
        raise FileExistsError("Already frozen; create a new candidate directory/version")
    report = validate(bank)
    assert report["status"] == "CPU_VALIDATED_HUMAN_REVIEW_PENDING"
    files = {str(p.relative_to(bank)): digest(p) for p in sorted(bank.rglob("*")) if p.is_file()}
    sources = {
        "fisher_r1_dataset.py": digest(SOURCE),
        "fisher_r1_analysis.py": digest(SOURCE.with_name("fisher_r1_analysis.py")),
        "../docs/fisher_r1_pilot_protocol.md": digest(
            SOURCE.parent.parent / "docs/fisher_r1_pilot_protocol.md"
        ),
        **{f"fisher_r1/{p.name}": digest(p) for p in sorted(SUPPORT.iterdir()) if p.is_file()},
    }
    manifest = {
        "status": "FROZEN_CPU_VALIDATED_REVIEW_PENDING",
        "inference_authorized": False,
        "human_statistical_review": "pending",
        "files": files,
        "sources": sources,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    save_json(target, manifest)
    verify(bank)
    return manifest


def verify(bank):
    manifest = json.loads((bank / "freeze.json").read_text())
    actual = {
        str(p.relative_to(bank)) for p in bank.rglob("*") if p.is_file() and p.name != "freeze.json"
    }
    if actual != set(manifest["files"]):
        raise ValueError("Frozen file inventory changed")
    for name, sha in manifest["files"].items():
        if digest(bank / name) != sha:
            raise ValueError(f"Frozen content changed: {name}")
    for name, sha in manifest["sources"].items():
        if not (SOURCE.parent / name).is_file() or digest(SOURCE.parent / name) != sha:
            raise ValueError(f"Frozen source changed: {name}")
    return manifest


def main():
    if not __debug__:
        raise RuntimeError("Validation requires assertions; do not use python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "validate", "freeze", "verify"])
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    if args.action in ("validate", "generate") and (args.bank / "freeze.json").exists():
        raise SystemExit("Frozen bank: refuse mutation")
    result = globals()[args.action](args.bank)
    print(
        json.dumps(
            {
                "action": args.action,
                "result": len(result)
                if isinstance(result, list)
                else result.get("status", "verified"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

"""Independent CPU references from actual serialized task inputs; no model code."""

import csv
import math
import statistics

import numpy as np
from scipy import special

NUMERIC = ("estimate", "se", "statistic", "df", "p_value")
TAIL_CASES = [
    ("zero", 0.0, 39),
    ("near_below", 2.364647897835299, 7),
    ("near_above", 2.364600605350269, 7),
    ("small", 50.0, 39),
    ("underflow", 1e100, 39),
    ("negative_small", -50.0, 39),
]


def t_tail(t, df):
    if not math.isfinite(t) or not math.isfinite(df) or df <= 0:
        raise ValueError("Finite t and positive df required")
    if t == 0:
        return 1.0, 0.0
    log_x = math.log(df) - float(np.logaddexp(math.log(df), 2 * math.log(abs(t))))
    x = math.exp(log_x)
    a = df / 2
    p = float(special.betainc(a, 0.5, x))
    if p > 0:
        return p, math.log(p)
    # DLMF 8.17.7: normalized incomplete beta in log form, retaining underflow.
    log_p = a * log_x - math.log(a) - float(special.betaln(a, 0.5))
    log_p += math.log(float(special.hyp2f1(a, 0.5, a + 1, x)))
    if not math.isfinite(log_p):
        raise ValueError("Unverified log-tail")
    return math.exp(log_p), log_p


def reference(x, y, design):
    if len(x) != len(y) or len(x) < 2 or not all(math.isfinite(z) for z in [*x, *y]):
        raise ValueError("Invalid complete sample")
    estimate = statistics.fmean(y) - statistics.fmean(x)
    if design == "independent":
        df = len(x) + len(y) - 2
        pooled = (
            (len(x) - 1) * statistics.variance(x) + (len(y) - 1) * statistics.variance(y)
        ) / df
        se = math.sqrt(pooled * (1 / len(x) + 1 / len(y)))
    elif design == "paired":
        differences = [b - a for a, b in zip(x, y, strict=True)]
        estimate = statistics.fmean(differences)
        df = len(differences) - 1
        se = math.sqrt(statistics.variance(differences) / len(differences))
    else:
        raise ValueError("Unknown design")
    if not math.isfinite(se) or se <= 0:
        raise ValueError("Degenerate sample variance")
    statistic = estimate / se
    p, log_p = t_tail(statistic, df)
    return {
        "estimate": estimate,
        "se": se,
        "statistic": statistic,
        "df": df,
        "p_value": p,
        "log_p": log_p,
        "decision": "reject" if p < 0.05 else "fail_to_reject",
    }


def read_inputs(path, design):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        expected = (
            ["unit", "arm", "value"] if design == "independent" else ["unit", "before", "after"]
        )
        if reader.fieldnames != expected:
            raise ValueError("Input schema")
        rows = list(reader)
    n = 80 if design == "independent" else 40
    if len(rows) != n or [int(r["unit"]) for r in rows] != list(range(1, n + 1)):
        raise ValueError("Row inclusion or unit identity")
    if design == "independent":
        if [r["arm"] for r in rows] != ["0"] * 40 + ["1"] * 40:
            raise ValueError("Arm roles")
        x, y = [float(r["value"]) for r in rows[:40]], [float(r["value"]) for r in rows[40:]]
    else:
        x, y = [float(r["before"]) for r in rows], [float(r["after"]) for r in rows]
    for r in rows:
        for k in expected:
            if k not in ("unit", "arm") and format(float(r[k]), ".17g") != r[k]:
                raise ValueError("Noncanonical serialization")
    return x, y

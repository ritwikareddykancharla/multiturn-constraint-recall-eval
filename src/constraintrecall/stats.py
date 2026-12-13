"""Intervals and paired comparisons.

Probes are not independent: the same scenario appears in every repeat, strategy and model. The
unit of resampling is therefore the scenario (a cluster bootstrap over the 20 scenarios), and
paired comparisons difference two conditions within each scenario before resampling."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

N_BOOT = 4000


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_mean_ci(
    values: Sequence[float], clusters: Sequence[str], *, n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of `values` with a 95% percentile interval from resampling clusters with replacement.
    Each resampled cluster contributes all its observations."""
    if not values:
        return (float("nan"), float("nan"), float("nan"))
    by: dict[str, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters, strict=True):
        by[c].append(float(v))
    keys = sorted(by)
    sums = np.array([sum(by[k]) for k in keys])
    counts = np.array([len(by[k]) for k in keys])
    mean = float(sums.sum() / counts.sum())
    if len(keys) == 1:
        return (mean, float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (mean, float(lo), float(hi))


def paired_cluster_diff(
    a: dict[tuple[str, str], float], b: dict[tuple[str, str], float], *, n_boot: int = N_BOOT, seed: int = 0
) -> dict[str, float]:
    """Mean of b - a over matched units. Keys are (cluster, unit-within-cluster); only keys present
    in both are used. Interval from resampling clusters."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "n_clusters": 0}
    diffs = [b[k] - a[k] for k in keys]
    clusters = [k[0] for k in keys]
    m, lo, hi = cluster_mean_ci(diffs, clusters, n_boot=n_boot, seed=seed)
    return {"diff": m, "lo": lo, "hi": hi, "n": len(keys), "n_clusters": len(set(clusters))}


def excludes_zero(d: dict[str, float]) -> bool:
    return bool(d["lo"] > 0 or d["hi"] < 0)


def confusion(truth: Sequence[int], pred: Sequence[int]) -> dict[str, int]:
    pairs = list(zip(truth, pred, strict=True))
    return {
        "tp": sum(1 for t, p in pairs if t == 1 and p == 1),
        "fp": sum(1 for t, p in pairs if t == 0 and p == 1),
        "fn": sum(1 for t, p in pairs if t == 1 and p == 0),
        "tn": sum(1 for t, p in pairs if t == 0 and p == 0),
    }


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(truth: Sequence[int], pred: Sequence[int], *, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    t, p = np.asarray(truth), np.asarray(pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        k = cohen_kappa(t[i].tolist(), p[i].tolist())
        if not math.isnan(k):
            vals.append(k)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def percentile(xs: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if len(xs) else float("nan")

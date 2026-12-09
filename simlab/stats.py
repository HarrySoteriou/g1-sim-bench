"""Interval estimates and a regression decision for evaluation sweeps.

Contracts
---------
``wilson(k, n, conf=0.95) -> (lo, hi)``
    Wilson score interval for a binomial proportion (no continuity correction).
``newcombe_diff(k1, n1, k2, n2, conf=0.95) -> (diff, lo, hi)``
    Newcombe's hybrid score interval (1998, method 10) for p1 - p2, independent samples.
``bootstrap_ci(x, stat=np.mean, n_boot=2000, seed=0, strata=None, conf=0.95) -> (point, lo, hi)``
    Percentile bootstrap. With ``strata`` (one label per sample) resampling happens within
    each stratum, so every replicate keeps the stratum sizes.
``diff_ci(a, b, stat=np.mean, n_boot=2000, seed=0, conf=0.95, strata_a=None, strata_b=None)``
    Percentile bootstrap interval for stat(a) - stat(b), resampling a and b independently.
``compare(new, baseline, margin=0.0, higher_is_better=None, conf=0.95, n_boot=2000, seed=0)``
    ``new`` and ``baseline`` map metric name -> per-episode values. A metric *regresses* only
    when the whole interval for (new - baseline), oriented so that positive is better, lies
    below ``-margin``: the drop is statistically supported and larger than the margin. A
    point estimate below ``-margin`` with an interval that reaches above it is
    ``"inconclusive"``, never a regression. Boolean metrics use ``newcombe_diff``; other
    metrics use ``diff_ci`` on the mean. ``conf`` is the per-metric confidence; callers that
    test many metrics should Bonferroni-adjust it (``simlab.sweep`` does).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm


def _z(conf: float) -> float:
    return float(norm.ppf(1 - (1 - conf) / 2))


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    z, p = _z(conf), k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, conf: float = 0.95) -> tuple[float, float, float]:
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, conf)
    l2, u2 = wilson(k2, n2, conf)
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, float(lo), float(hi)


def _resample_indices(rng, n: int, n_boot: int, strata) -> np.ndarray:
    """(n_boot, n) bootstrap indices, drawn within strata when given."""
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata = np.asarray(strata)
    if len(strata) != n:
        raise ValueError("strata needs one label per sample")
    idx = np.empty((n_boot, n), dtype=np.int64)
    col = 0
    for label in np.unique(strata):
        members = np.flatnonzero(strata == label)
        idx[:, col: col + len(members)] = members[rng.integers(0, len(members), size=(n_boot, len(members)))]
        col += len(members)
    return idx


def _apply(stat, samples: np.ndarray) -> np.ndarray:
    """Apply ``stat`` row-wise; uses ``axis=1`` when the statistic supports it."""
    try:
        out = np.asarray(stat(samples, axis=1), dtype=float)
        if out.shape == (samples.shape[0],):
            return out
    except TypeError:
        pass
    return np.array([stat(row) for row in samples], dtype=float)


def bootstrap_ci(x, stat=np.mean, n_boot: int = 2000, seed: int = 0, strata=None,
                 conf: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one sample")
    rng = np.random.default_rng(seed)
    reps = _apply(stat, x[_resample_indices(rng, x.size, n_boot, strata)])
    alpha = 1 - conf
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(stat(x)), float(lo), float(hi)


def diff_ci(a, b, stat=np.mean, n_boot: int = 2000, seed: int = 0, conf: float = 0.95,
            strata_a=None, strata_b=None) -> tuple[float, float, float]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    reps = (_apply(stat, a[_resample_indices(rng, a.size, n_boot, strata_a)])
            - _apply(stat, b[_resample_indices(rng, b.size, n_boot, strata_b)]))
    alpha = 1 - conf
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(stat(a) - stat(b)), float(lo), float(hi)


@dataclass
class MetricVerdict:
    metric: str
    new: float
    baseline: float
    diff: float          # new - baseline, in the metric's own sign
    lo: float
    hi: float
    margin: float
    higher_is_better: bool
    method: str
    status: str          # "regression", "improvement", "inconclusive" or "no_change"


@dataclass
class Verdict:
    regressed: bool
    conf: float
    metrics: list[MetricVerdict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"regressed": self.regressed, "conf": self.conf, "missing": self.missing,
                "metrics": [asdict(m) for m in self.metrics]}


def _is_boolean(values: np.ndarray) -> bool:
    return values.dtype == bool or bool(np.all(np.isin(values, (0, 1))))


def compare_metric(name, new, baseline, margin=0.0, higher_is_better=True, conf=0.95,
                   n_boot=2000, seed=0) -> MetricVerdict:
    new, baseline = np.asarray(new), np.asarray(baseline)
    if new.size == 0 or baseline.size == 0:
        raise ValueError(f"metric {name!r} has no samples")
    if _is_boolean(new) and _is_boolean(baseline):
        d, lo, hi = newcombe_diff(int(new.sum()), new.size, int(baseline.sum()), baseline.size, conf)
        method = "newcombe"
    else:
        d, lo, hi = diff_ci(new.astype(float), baseline.astype(float), np.mean, n_boot, seed, conf)
        method = "bootstrap"
    sign = 1.0 if higher_is_better else -1.0
    better_lo, better_hi = sorted((sign * lo, sign * hi))
    if better_hi < -margin:
        status = "regression"
    elif better_lo > margin:
        status = "improvement"
    elif sign * d < -margin:
        status = "inconclusive"
    else:
        status = "no_change"
    return MetricVerdict(name, float(np.mean(new)), float(np.mean(baseline)), float(d), float(lo), float(hi),
                         float(margin), bool(higher_is_better), method, status)


def compare(new: dict, baseline: dict, margin=0.0, higher_is_better=None, conf: float = 0.95,
            n_boot: int = 2000, seed: int = 0) -> Verdict:
    """Compare every metric present in both mappings; see the module docstring."""
    margins = margin if isinstance(margin, dict) else {}
    directions = higher_is_better or {}
    verdict = Verdict(regressed=False, conf=conf)
    for name in sorted(set(new) | set(baseline)):
        if name not in new or name not in baseline:
            verdict.missing.append(name)
            continue
        mv = compare_metric(name, new[name], baseline[name],
                            margins.get(name, 0.0) if isinstance(margin, dict) else margin,
                            directions.get(name, True), conf, n_boot, seed)
        verdict.metrics.append(mv)
        verdict.regressed |= mv.status == "regression"
    return verdict

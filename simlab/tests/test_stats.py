"""Tests for simlab.stats against textbook values and by coverage simulation."""

import numpy as np
import pytest

from simlab import stats


# Newcombe (1998), Statistics in Medicine 17:857-872, Table I, method 3 (Wilson score).
@pytest.mark.parametrize("k,n,lo,hi", [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0, 0.1611),
    (1, 29, 0.0061, 0.1718),
])
def test_wilson_textbook(k, n, lo, hi):
    got = stats.wilson(k, n)
    assert got == pytest.approx((lo, hi), abs=1e-4)


# Newcombe (1998), Statistics in Medicine 17:873-890, Table II, method 10 (hybrid score).
@pytest.mark.parametrize("k1,n1,k2,n2,lo,hi", [
    (56, 70, 48, 80, 0.0524, 0.3339),
    (9, 10, 3, 10, 0.1705, 0.8090),
    (6, 7, 2, 7, 0.0582, 0.8062),
    (5, 56, 0, 29, -0.0381, 0.1926),
])
def test_newcombe_textbook(k1, n1, k2, n2, lo, hi):
    _, got_lo, got_hi = stats.newcombe_diff(k1, n1, k2, n2)
    assert (got_lo, got_hi) == pytest.approx((lo, hi), abs=1e-4)


def test_wilson_edge_cases():
    assert stats.wilson(0, 0) == (0.0, 1.0)
    lo, hi = stats.wilson(29, 29)
    assert hi == 1.0 and 0.88 < lo < 0.89
    with pytest.raises(ValueError):
        stats.wilson(5, 3)


def test_wilson_coverage_on_bernoulli_draws():
    rng = np.random.default_rng(1)
    for p, n in ((0.3, 50), (0.9, 100)):
        ks = rng.binomial(n, p, size=4000)
        covered = np.mean([lo <= p <= hi for lo, hi in (stats.wilson(int(k), n) for k in ks)])
        assert 0.925 <= covered <= 0.975, (p, n, covered)


def test_bootstrap_coverage_of_a_mean():
    rng = np.random.default_rng(2)
    covered = []
    for rep in range(300):
        x = rng.normal(1.0, 2.0, size=40)
        _, lo, hi = stats.bootstrap_ci(x, np.mean, n_boot=1000, seed=rep)
        covered.append(lo <= 1.0 <= hi)
    # Percentile bootstrap under-covers slightly at n=40; 300 reps give +-2.5% noise.
    assert 0.89 <= np.mean(covered) <= 0.98


def test_bootstrap_is_seeded_and_accepts_plain_callables():
    x = np.arange(20.0)
    assert stats.bootstrap_ci(x, seed=3) == stats.bootstrap_ci(x, seed=3)
    point, lo, hi = stats.bootstrap_ci(x, lambda v: float(np.median(v)), n_boot=500, seed=0)
    assert point == 9.5 and lo < point < hi


def test_strata_preserve_group_sizes():
    x = np.array([0.0] * 10 + [1.0] * 30)
    _, lo, hi = stats.bootstrap_ci(x, np.mean, n_boot=500, seed=0, strata=x)
    assert lo == hi == 0.75          # every replicate keeps 10 zeros and 30 ones
    _, lo_u, hi_u = stats.bootstrap_ci(x, np.mean, n_boot=500, seed=0)
    assert hi_u - lo_u > 0.1


def test_diff_ci_detects_shift_and_not_noise():
    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 300)
    _, lo, hi = stats.diff_ci(a, a, seed=0)
    assert lo < 0 < hi
    d, lo, hi = stats.diff_ci(a + 1.0, rng.normal(0, 1, 300), seed=0)
    assert lo > 0.5 and abs(d - 1.0) < 0.3   # excludes no-change; coverage is tested above


def test_compare_identical_is_not_a_regression():
    success = [True] * 80 + [False] * 20
    verdict = stats.compare({"success": success}, {"success": success})
    assert not verdict.regressed
    assert verdict.metrics[0].status == "no_change"


def test_compare_flags_planted_regression():
    verdict = stats.compare({"success": [True] * 50 + [False] * 50},
                            {"success": [True] * 90 + [False] * 10})
    assert verdict.regressed and verdict.metrics[0].status == "regression"
    assert verdict.metrics[0].method == "newcombe"


def test_compare_small_drop_is_inconclusive_not_regression():
    verdict = stats.compare({"success": [True] * 85 + [False] * 15},
                            {"success": [True] * 90 + [False] * 10})
    assert not verdict.regressed and verdict.metrics[0].status == "inconclusive"


def test_compare_respects_direction_and_margin():
    rng = np.random.default_rng(5)
    base = rng.normal(1.0, 0.1, 200)
    worse = base + 0.2                       # higher error is worse when lower_is_better
    v = stats.compare({"err": worse}, {"err": base}, higher_is_better={"err": False})
    assert v.regressed and v.metrics[0].method == "bootstrap"
    v = stats.compare({"err": worse}, {"err": base}, margin={"err": 0.5}, higher_is_better={"err": False})
    assert not v.regressed                   # drop is real but within the stated margin
    v = stats.compare({"err": base - 0.2}, {"err": base}, higher_is_better={"err": False})
    assert v.metrics[0].status == "improvement"


def test_compare_reports_missing_metrics():
    v = stats.compare({"success": [True], "a": [1.0]}, {"success": [True], "b": [1.0]})
    assert v.missing == ["a", "b"]

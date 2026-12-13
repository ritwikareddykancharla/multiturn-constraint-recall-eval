import math

from constraintrecall.stats import cluster_mean_ci, cohen_kappa, paired_cluster_diff, wilson


def test_wilson():
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert math.isnan(wilson(0, 0)[0])


def test_cluster_ci_contains_mean_and_widens_with_cluster_spread():
    vals = [1, 1, 1, 0, 0, 0] * 5
    cl = [f"s{i // 6}" for i in range(30)]
    m, lo, hi = cluster_mean_ci(vals, cl)
    assert m == 0.5 and lo <= m <= hi
    # all variation between clusters -> wider interval
    vals2 = [1] * 6 + [0] * 6 + [1] * 6 + [0] * 6 + [1] * 6
    m2, lo2, hi2 = cluster_mean_ci(vals2, cl)
    assert hi2 - lo2 > hi - lo


def test_paired_diff():
    a = {(f"s{i}", "u"): 0.0 for i in range(10)}
    b = {(f"s{i}", "u"): 1.0 for i in range(10)}
    d = paired_cluster_diff(a, b)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["n_clusters"] == 10


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9

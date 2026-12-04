import numpy as np
from bsf_text.stage1_gpe import growth_rates, localize_zone, cohens_d
from bsf_text.stage2_cdla import gini, divergence_index, concentration


def test_gini_bounds():
    assert abs(gini(np.ones(1000))) < 1e-6            # perfect equality -> 0
    x = np.zeros(1000); x[0] = 1.0
    assert gini(x) > 0.99                              # perfect inequality -> ~1


def test_gini_pareto_like():
    rng = np.random.default_rng(0)
    assert gini(rng.pareto(1.0, 100000)) > 0.6


def test_growth_sign_tracks_increment():
    """A rising dE must give positive gamma even when dE_{l-1} is negative."""
    dE = np.array([-5.0, -1.0, 3.0, 50.0, 400.0])
    g = growth_rates(dE)
    assert np.isnan(g[0])
    assert np.all(g[1:] > 0), g          # naive Eq.4 would flip sign on g[1]


def test_growth_zero_denominator_no_offbyone():
    """A near-zero stable phase must not nan-out the onset layer."""
    dE = np.concatenate([np.zeros(5), [10.0, 100.0, 1000.0]])
    g = growth_rates(dE)
    assert np.isfinite(g[5]) and g[5] > 0


def test_localize_synthetic_zone():
    dE = np.concatenate([np.zeros(23) + 1e-12, np.geomspace(5862, 121245, 13), np.full(6, 121000.)])
    s, e, _ = localize_zone(dE, 3, 0.0)
    assert s == 23 and e == 35


def test_cohens_d():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 5000), rng.normal(0, 1, 5000)
    assert 0.9 < cohens_d(a, b) < 1.1


def test_divergence():
    assert divergence_index([1, 2, 9], [1, 2, 3]) == 2
    assert divergence_index([9, 2, 3], [1, 2, 3]) == 0


def test_concentration_keys():
    c = concentration(np.abs(np.random.default_rng(0).normal(size=131072)))
    assert set(c) >= {"gini", "top_0.1pct_share", "top_1pct_share"}

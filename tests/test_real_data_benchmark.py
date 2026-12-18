"""Tests for the real-logistics-data study components."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from strip_packing.benchmark.real_data import (
    DEFAULT_REAL_DATA_JSON,
    direct_context,
    fit_parametric_params,
    fitted_context,
    generate_real_study_categories,
    make_fitted_sampler,
    pool_fingerprint,
    real_holdout_key,
)
from strip_packing.benchmark.study import ParametricSampler, category_seed
from strip_packing.environment.config import QUANTIZATION_STEP
from strip_packing.instances.samplers import RealItemEpisodeSampler

REAL_JSON = DEFAULT_REAL_DATA_JSON
STRIP_WIDTH = 1200

pytestmark = pytest.mark.skipif(
    not Path(REAL_JSON).exists(), reason="real data JSON not present",
)


# ── ParametricSampler backward compatibility ──────────────────────────

def test_parametric_sampler_defaults_unchanged():
    """New kwargs must not change the default sampling behaviour."""
    old_style = ParametricSampler(mean_width_m=1.0, std_width_m=0.3,
                                  mean_ar=2.0, std_ar=0.5)
    assert old_style.quantization_step == QUANTIZATION_STEP
    assert old_style.min_ar == 0.3 and old_style.max_ar == 10.0

    rng = np.random.RandomState(123)
    items = [old_style.sample_item(rng) for _ in range(200)]
    # Reference behaviour: 2 normals per item, meters -> px at 0.05 m/px.
    ref_rng = np.random.RandomState(123)
    for it in items:
        w_m = np.clip(ref_rng.normal(1.0, 0.3), 0.1, 3.0)
        ar = np.clip(ref_rng.normal(2.0, 0.5), 0.3, 10.0)
        h_m = np.clip(w_m * ar, 0.1, 3.0)
        assert it.width == max(1, round(w_m / 0.05))
        assert it.height == max(1, round(h_m / 0.05))


def test_parametric_sampler_raw_units():
    s = ParametricSampler(mean_width_m=235.4, std_width_m=110.2,
                          mean_ar=0.71, std_ar=0.18,
                          min_dim_m=100, max_dim_m=600,
                          quantization_step=1.0, min_ar=0.40, max_ar=1.00)
    rng = np.random.RandomState(0)
    for _ in range(500):
        it = s.sample_item(rng)
        assert 100 <= it.width <= 600
        assert 100 <= it.height <= 600
        # AR clip: heights never exceed widths (max_ar = 1.0), up to rounding.
        assert it.height <= it.width


# ── Fitted parameters ─────────────────────────────────────────────────

def test_fit_parametric_params_values():
    p = fit_parametric_params(REAL_JSON, STRIP_WIDTH)
    assert p.n_types == 59
    assert p.strip_width == STRIP_WIDTH
    assert p.mean_width == pytest.approx(235.38983, abs=1e-4)
    assert p.std_width == pytest.approx(110.19419, abs=1e-4)
    assert p.mean_ar == pytest.approx(0.71192, abs=1e-4)
    assert p.std_ar == pytest.approx(0.17822, abs=1e-4)
    assert p.min_dim == 100.0 and p.max_dim == 600.0
    assert p.min_ar == pytest.approx(0.4) and p.max_ar == pytest.approx(1.0)
    assert p.source_sha256


def test_fitted_sampler_respects_bounds():
    p = fit_parametric_params(REAL_JSON, STRIP_WIDTH)
    s = make_fitted_sampler(p)
    rng = np.random.RandomState(7)
    inst = s.generate_instance(200, STRIP_WIDTH, "t", rng)
    for it in inst.items:
        assert 100 <= it.width <= 600
        assert 100 <= it.height <= 600


# ── RealItemEpisodeSampler ────────────────────────────────────────────

def test_real_sampler_deterministic_and_exact_count():
    for composition in ("uniform", "dirichlet"):
        s1 = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH, composition)
        s2 = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH, composition)
        seed = category_seed(42, f"test_{composition}")
        i1 = s1.generate_instance(100, STRIP_WIDTH, "a", np.random.RandomState(seed))
        i2 = s2.generate_instance(100, STRIP_WIDTH, "b", np.random.RandomState(seed))
        assert i1.num_items == 100
        assert [(it.width, it.height) for it in i1.items] == \
               [(it.width, it.height) for it in i2.items]


def test_real_sampler_items_from_catalogue():
    s = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH)
    catalogue = set(s.types)
    assert len(catalogue) == 59
    inst = s.generate_instance(500, STRIP_WIDTH, "t", np.random.RandomState(1))
    assert all((it.width, it.height) in catalogue for it in inst.items)


def test_real_sampler_dirichlet_clusters():
    s = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH, "dirichlet",
                               min_unique=2, max_unique=10)
    rng = np.random.RandomState(3)
    for _ in range(20):
        inst = s.generate_instance(100, STRIP_WIDTH, "t", rng)
        n_unique = len({(it.width, it.height) for it in inst.items})
        assert n_unique <= 10


def test_disjoint_pools_for_different_keys():
    s = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH)
    p1 = [s.generate_instance(10, STRIP_WIDTH, "e",
                              np.random.RandomState(category_seed(42, "k1")))
          for _ in range(5)]
    p2 = [s.generate_instance(10, STRIP_WIDTH, "e",
                              np.random.RandomState(category_seed(42, "k2")))
          for _ in range(5)]
    assert pool_fingerprint(p1) != pool_fingerprint(p2)


# ── Shared real holdout identity across settings/invocations ─────────

def test_shared_real_holdout_identity():
    """Two independent constructions (as fitted and direct invocations would
    do) must produce byte-identical holdout pools."""
    def build_pool():
        sampler = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH, "uniform")
        key = real_holdout_key("uniform", 10)
        rng = np.random.RandomState(category_seed(42, key))
        return [sampler.generate_instance(10, STRIP_WIDTH, f"ep{i}", rng)
                for i in range(20)]

    assert pool_fingerprint(build_pool()) == pool_fingerprint(build_pool())


# ── Prompt contexts ───────────────────────────────────────────────────

def test_fitted_context_does_not_leak_real_data():
    p = fit_parametric_params(REAL_JSON, STRIP_WIDTH)
    ctx = fitted_context(p, 100, STRIP_WIDTH).lower()
    for forbidden in ("real", "logistics", "catalog", "59", "types", "dataset"):
        assert forbidden not in ctx, f"fitted context leaks {forbidden!r}"
    assert "1200" in ctx and "100 items" in ctx


def test_direct_context_mentions_catalogue_stats_only():
    s = RealItemEpisodeSampler(REAL_JSON, STRIP_WIDTH)
    ctx = direct_context(s.catalogue_stats(), 10, STRIP_WIDTH, "uniform")
    assert "59" in ctx and "catalogue" in ctx and "uniformly" in ctx
    # Stats only: no per-item enumeration.
    assert "(" not in ctx.replace("(no lookahead", "").replace(
        "(mean", "").replace("(unbounded", "")


# ── Categories ────────────────────────────────────────────────────────

def test_generate_real_study_categories():
    cats = generate_real_study_categories(["fitted", "direct"], "uniform",
                                          [10, 100])
    names = [c.name for c in cats]
    assert names == ["real_fitted_n10", "real_fitted_n100",
                     "real_direct_uniform_n10", "real_direct_uniform_n100"]
    assert all(c.composition == "uniform" for c in cats)

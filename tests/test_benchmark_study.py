"""Tests for the parametric benchmark study."""
from __future__ import annotations

import numpy as np
import pytest

from strip_packing.benchmark.study import (
    BenchmarkCategory,
    ParametricSampler,
    generate_study_grid,
    run_rectpack_online,
    run_study,
)


class TestParametricSampler:
    def test_sample_item_returns_valid_dimensions(self):
        sampler = ParametricSampler(mean_width_m=1.0, std_width_m=0.3,
                                    mean_ar=2.0, std_ar=0.5)
        rng = np.random.RandomState(42)
        for _ in range(100):
            item = sampler.sample_item(rng)
            assert item.width >= 1  # at least 1 pixel
            assert item.height >= 1

    def test_square_items_have_ar_near_one(self):
        sampler = ParametricSampler(mean_width_m=1.0, std_width_m=0.1,
                                    mean_ar=1.0, std_ar=0.1)
        rng = np.random.RandomState(42)
        ratios = []
        for _ in range(200):
            item = sampler.sample_item(rng)
            ratios.append(item.height / item.width)
        mean_ratio = np.mean(ratios)
        assert 0.5 < mean_ratio < 1.5, f"Expected AR near 1.0, got {mean_ratio:.2f}"

    def test_elongated_items_have_high_ar(self):
        sampler = ParametricSampler(mean_width_m=0.5, std_width_m=0.1,
                                    mean_ar=4.0, std_ar=0.3)
        rng = np.random.RandomState(42)
        ratios = []
        for _ in range(200):
            item = sampler.sample_item(rng)
            ratios.append(item.height / item.width)
        mean_ratio = np.mean(ratios)
        assert mean_ratio > 2.0, f"Expected high AR, got {mean_ratio:.2f}"

    def test_generate_instance(self):
        sampler = ParametricSampler()
        rng = np.random.RandomState(0)
        inst = sampler.generate_instance(num_items=50, strip_width=128,
                                         name="test", rng=rng)
        assert inst.num_items == 50
        assert inst.strip_width == 128
        assert inst.name == "test"

    def test_reproducibility(self):
        sampler = ParametricSampler(mean_width_m=1.0, std_width_m=0.3,
                                    mean_ar=2.0, std_ar=0.5)
        inst1 = sampler.generate_instance(20, rng=np.random.RandomState(42))
        inst2 = sampler.generate_instance(20, rng=np.random.RandomState(42))
        for a, b in zip(inst1.items, inst2.items):
            assert a.width == b.width
            assert a.height == b.height


class TestStudyGrid:
    def test_grid_size(self):
        grid = generate_study_grid()
        # 3 AR × 3 area × 2 AR_var × 2 area_var × 2 lengths = 72
        assert len(grid) == 72

    def test_all_num_items_present(self):
        grid = generate_study_grid()
        num_items_set = set(c.num_items for c in grid)
        assert num_items_set == {10, 100}

    def test_all_ar_labels_present(self):
        grid = generate_study_grid()
        ar_labels = set(c.ar_label for c in grid)
        assert ar_labels == {"square", "moderate", "elongated"}

    def test_all_area_labels_present(self):
        grid = generate_study_grid()
        area_labels = set(c.area_label for c in grid)
        assert area_labels == {"small", "medium", "large"}

    def test_category_names_unique(self):
        grid = generate_study_grid()
        names = [c.name for c in grid]
        assert len(names) == len(set(names))


class TestRunStudy:
    def test_smoke_test(self, tmp_path):
        """Run a tiny study (1 category, 2 episodes) to verify end-to-end."""
        from strip_packing.heuristics.simple import BottomLeftHeuristic

        categories = [
            BenchmarkCategory(
                name="test_cat", mean_ar=1.0, std_ar=0.1,
                mean_width_m=1.0, std_width_m=0.1, num_items=5,
                ar_label="square", area_label="medium",
                ar_var_label="low", area_var_label="low",
            ),
        ]
        heuristics = [BottomLeftHeuristic()]

        df = run_study(
            heuristics=heuristics,
            categories=categories,
            n_episodes=2,
            output_dir=str(tmp_path),
            verbose=False,
        )

        # 1 category × 2 episodes × (1 heuristic + 6 rectpack) = 14 rows
        assert len(df) == 14
        assert "height" in df.columns
        assert "gap" in df.columns
        assert (tmp_path / "results.csv").exists()
        assert (tmp_path / "summary.csv").exists()
        # Check rectpack algorithms are present
        algos = set(df["heuristic"].unique())
        assert "RP-MaxRects-BL" in algos
        assert "Bottom-Left" in algos

    def test_smoke_test_no_rectpack(self, tmp_path):
        """Run without rectpack algorithms."""
        from strip_packing.heuristics.simple import BottomLeftHeuristic

        categories = [
            BenchmarkCategory(
                name="test_cat", mean_ar=1.0, std_ar=0.1,
                mean_width_m=1.0, std_width_m=0.1, num_items=5,
                ar_label="square", area_label="medium",
                ar_var_label="low", area_var_label="low",
            ),
        ]
        df = run_study(
            heuristics=[BottomLeftHeuristic()],
            categories=categories,
            n_episodes=2,
            output_dir=str(tmp_path / "no_rp"),
            verbose=False,
            include_rectpack=False,
        )
        assert len(df) == 2  # 1 heuristic × 2 episodes
        assert "RP-MaxRects-BL" not in df["heuristic"].values


class TestRectpackOnline:
    def test_returns_valid_result(self):
        """Run MaxRectsBl online on a small instance."""
        import rectpack
        sampler = ParametricSampler(mean_width_m=1.0, std_width_m=0.2,
                                    mean_ar=1.5, std_ar=0.3)
        inst = sampler.generate_instance(10, rng=np.random.RandomState(42))
        result = run_rectpack_online(inst, rectpack.MaxRectsBl)

        assert result["num_placed"] > 0
        assert result["height"] > 0
        assert 0 < result["utilization"] <= 1.0
        assert result["gap"] >= -1.0  # can be slightly negative with rotation

    def test_all_algos_run(self):
        """All 6 rectpack online algorithms produce results without error."""
        from strip_packing.benchmark.study import _get_rectpack_online_algos
        sampler = ParametricSampler(mean_width_m=0.5, std_width_m=0.1,
                                    mean_ar=1.0, std_ar=0.1)
        inst = sampler.generate_instance(5, rng=np.random.RandomState(0))

        for name, algo in _get_rectpack_online_algos():
            result = run_rectpack_online(inst, algo)
            assert result["num_placed"] > 0, f"{name} placed 0 items"
            assert result["height"] > 0, f"{name} has 0 height"

"""Parametric benchmark study for strip packing heuristics.

Provides:

* :class:`ParametricSampler` — generates items with controlled aspect
  ratio and area distributions.
* :func:`generate_study_grid` — builds all 108 benchmark categories.
* :func:`run_study` — runs heuristics on the full grid and produces
  CSV results + matplotlib charts.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from strip_packing.environment.config import DEFAULT_STRIP_WIDTH, QUANTIZATION_STEP
from strip_packing.environment.item import RectangularItem
from strip_packing.environment.simulation import run_simulation
from strip_packing.heuristics.base import Heuristic
from strip_packing.instances.instance import PackingInstance


# ──────────────────────────────────────────────────────────────────────
# ParametricSampler
# ──────────────────────────────────────────────────────────────────────

def _meters_to_px(value_m: float) -> int:
    return max(1, round(value_m / QUANTIZATION_STEP))


class ParametricSampler:
    """Generate items with controlled aspect-ratio and area distributions.

    Parameters
    ----------
    mean_width_m:
        Mean item width in metres.
    std_width_m:
        Std-dev of item width in metres.
    mean_ar:
        Mean aspect ratio (height / width).
    std_ar:
        Std-dev of aspect ratio.
    min_dim_m:
        Minimum dimension (width or height) in metres.
    max_dim_m:
        Maximum dimension in metres.
    quantization_step:
        Metres per pixel used to convert sampled dimensions to integer
        units. With ``quantization_step=1.0`` the ``*_m`` parameters are
        interpreted directly as raw pixel units (used by the real-data
        study at strip width 1200).
    min_ar / max_ar:
        Clipping bounds for the sampled aspect ratio.
    """

    def __init__(
        self,
        mean_width_m: float = 1.0,
        std_width_m: float = 0.3,
        mean_ar: float = 1.0,
        std_ar: float = 0.3,
        min_dim_m: float = 0.1,
        max_dim_m: float = 3.0,
        quantization_step: float = QUANTIZATION_STEP,
        min_ar: float = 0.3,
        max_ar: float = 10.0,
    ) -> None:
        self.mean_width_m = mean_width_m
        self.std_width_m = std_width_m
        self.mean_ar = mean_ar
        self.std_ar = std_ar
        self.min_dim_m = min_dim_m
        self.max_dim_m = max_dim_m
        self.quantization_step = quantization_step
        self.min_ar = min_ar
        self.max_ar = max_ar

    def _to_px(self, value_m: float) -> int:
        return max(1, round(value_m / self.quantization_step))

    def sample_item(self, rng: np.random.RandomState) -> RectangularItem:
        w_m = np.clip(
            rng.normal(self.mean_width_m, self.std_width_m),
            self.min_dim_m, self.max_dim_m,
        )
        ar = np.clip(rng.normal(self.mean_ar, self.std_ar), self.min_ar, self.max_ar)
        h_m = np.clip(w_m * ar, self.min_dim_m, self.max_dim_m)
        return RectangularItem(width=self._to_px(w_m), height=self._to_px(h_m))

    def generate_instance(
        self,
        num_items: int,
        strip_width: int = DEFAULT_STRIP_WIDTH,
        name: str = "",
        rng: np.random.RandomState | None = None,
    ) -> PackingInstance:
        if rng is None:
            rng = np.random.RandomState()
        items = [
            RectangularItem(
                width=(it := self.sample_item(rng)).width,
                height=it.height,
                uid=i,
            )
            for i in range(num_items)
        ]
        return PackingInstance(strip_width=strip_width, items=items, name=name)


# ──────────────────────────────────────────────────────────────────────
# Study grid
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BenchmarkCategory:
    """One cell in the benchmark grid."""
    name: str
    mean_ar: float
    std_ar: float
    mean_width_m: float
    std_width_m: float
    num_items: int

    # Human-readable labels for the factor levels
    ar_label: str = ""
    area_label: str = ""
    ar_var_label: str = ""
    area_var_label: str = ""


# Factor levels
_AR_LEVELS = [
    ("square", 1.0, 0.1),
    ("moderate", 2.0, 0.3),
    ("elongated", 4.0, 0.5),
]

_AREA_LEVELS = [
    ("small", 0.5),   # mean_width_m → area ≈ 0.25 m²
    ("medium", 1.0),   # area ≈ 1.0 m²
    ("large", 2.0),    # area ≈ 4.0 m²
]

_AR_VAR_LEVELS = [
    ("low_ar_var", 0.1),
    ("high_ar_var", 1.0),
]

_AREA_VAR_LEVELS = [
    ("low_area_var", 0.1),
    ("high_area_var", 0.5),
]

_NUM_ITEMS_LEVELS = [10, 100]


def generate_study_grid() -> list[BenchmarkCategory]:
    """Build the full 108-category benchmark grid."""
    categories = []
    for (ar_lbl, mean_ar, base_std_ar), \
        (area_lbl, mean_w), \
        (arv_lbl, std_ar_override), \
        (areav_lbl, std_w), \
        n_items in itertools.product(
            _AR_LEVELS, _AREA_LEVELS, _AR_VAR_LEVELS, _AREA_VAR_LEVELS, _NUM_ITEMS_LEVELS,
    ):
        name = f"{ar_lbl}_{area_lbl}_{arv_lbl}_{areav_lbl}_n{n_items}"
        categories.append(BenchmarkCategory(
            name=name,
            mean_ar=mean_ar,
            std_ar=std_ar_override,
            mean_width_m=mean_w,
            std_width_m=std_w,
            num_items=n_items,
            ar_label=ar_lbl,
            area_label=area_lbl,
            ar_var_label=arv_lbl,
            area_var_label=areav_lbl,
        ))
    return categories


# ──────────────────────────────────────────────────────────────────────
# Deterministic pool seeding (shared protocol)
# ──────────────────────────────────────────────────────────────────────

def category_seed(base_seed: int, key: str) -> int:
    """Deterministic 32-bit RNG seed from a base seed and a string key.

    Keying pools by name makes each pool reproducible independently of run
    order, and lets evaluation / evolution / validation pools use disjoint
    draws (different key suffixes). Identical to the private helper in
    ``scripts/run_benchmark_funsearch.py`` (same digest, same output).
    """
    import hashlib

    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# ──────────────────────────────────────────────────────────────────────
# Fair height cap (shared protocol)
# ──────────────────────────────────────────────────────────────────────

def fair_max_height(instance: PackingInstance) -> int:
    """Height cap that lets every item stack vertically without truncation.

    Returns ``max(512, sum(max(w, h) for items))`` — the *same* cap
    ``run_rectpack_online`` gives rectpack, so our candidate-scoring
    heuristics and rectpack solve an identical problem.  Because
    ``sum(max(w, h))`` upper-bounds any single-column stack of the items,
    placement candidates never run out for lack of height, so the strip is
    never truncated and ``num_placed`` always equals ``num_items``.

    Using the fixed legacy ``DEFAULT_MAX_HEIGHT = 256`` instead silently
    truncates ~30/72 categories (all n=100 with medium/large items) and
    produces physically-impossible ``gap < 0`` rows.
    """
    return max(512, sum(max(it.width, it.height) for it in instance.items))


def assert_no_truncation(result, instance: PackingInstance) -> None:
    """Guardrail: a truncated strip is an invalid-protocol bug, not a result.

    With :func:`fair_max_height` this can never trip; if it does, the cap
    was not applied somewhere and utilisation would be computed over a
    truncated prefix (the ``gap < 0`` smoking gun).  Fail loudly rather than
    silently publishing a bogus number.
    """
    if result.num_placed < instance.num_items:
        raise ValueError(
            f"Invalid protocol: only {result.num_placed}/{instance.num_items} "
            f"items placed by heuristic {result.heuristic_name!r} on "
            f"instance {instance.name!r} (strip truncated). "
            f"Pass max_height=fair_max_height(instance) to run_simulation."
        )


# ──────────────────────────────────────────────────────────────────────
# Rectpack online algorithms (true online — items packed on arrival)
# ──────────────────────────────────────────────────────────────────────

def _get_rectpack_online_algos() -> list[tuple[str, object]]:
    """Return (name, pack_algo_class) pairs for rectpack online algorithms."""
    import rectpack
    return [
        ("RP-MaxRects-BL", rectpack.MaxRectsBl),
        ("RP-MaxRects-BSSF", rectpack.MaxRectsBssf),
        ("RP-MaxRects-BAF", rectpack.MaxRectsBaf),
        ("RP-MaxRects-BLSF", rectpack.MaxRectsBlsf),
        ("RP-Skyline-BL", rectpack.SkylineBl),
        ("RP-Skyline-BLWm", rectpack.SkylineBlWm),
    ]


def run_rectpack_online(
    instance: PackingInstance,
    pack_algo: object,
) -> dict:
    """Run a rectpack algorithm in true online mode (items packed on arrival).

    Uses ``newPacker(mode=Online)`` — items are placed immediately as
    ``add_rect()`` is called, with no pre-sorting.

    Returns a dict with ``height``, ``utilization``, ``gap``, ``num_placed``.
    """
    import rectpack

    max_height = fair_max_height(instance)

    packer = rectpack.newPacker(
        mode=rectpack.PackingMode.Online,
        pack_algo=pack_algo,
        rotation=True,
    )
    packer.add_bin(instance.strip_width, max_height)

    for item in instance.items:
        packer.add_rect(item.width, item.height, rid=item.uid)

    rects = packer.rect_list()  # [(bin_idx, x, y, w, h, rid), ...]
    if not rects:
        return {"height": max_height, "utilization": 0.0,
                "gap": float("inf"), "num_placed": 0}

    height = max(y + h for _, x, y, w, h, rid in rects)
    total_area = sum(w * h for _, x, y, w, h, rid in rects)
    util = total_area / (instance.strip_width * height) if height > 0 else 0.0
    lb = instance.lower_bound_height
    gap = (height - lb) / lb if lb > 0 else 0.0

    return {"height": height, "utilization": util,
            "gap": gap, "num_placed": len(rects)}


# ──────────────────────────────────────────────────────────────────────
# Study runner
# ──────────────────────────────────────────────────────────────────────

def run_study(
    heuristics: list[Heuristic],
    categories: list[BenchmarkCategory] | None = None,
    n_episodes: int = 100,
    strip_width: int = DEFAULT_STRIP_WIDTH,
    seed: int = 0,
    output_dir: str = "results/benchmark",
    verbose: bool = True,
    include_rectpack: bool = True,
) -> pd.DataFrame:
    """Run the full parametric benchmark study.

    Parameters
    ----------
    include_rectpack:
        If True, also run rectpack's built-in online algorithms
        (MaxRects-BL, BSSF, BAF, BLSF, Skyline-BL, Skyline-BLWm)
        alongside the custom heuristics.

    Returns a DataFrame with one row per (category, heuristic, episode).
    """
    if categories is None:
        categories = generate_study_grid()

    rp_algos = _get_rectpack_online_algos() if include_rectpack else []

    rng = np.random.RandomState(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_total_algos = len(heuristics) + len(rp_algos)
    rows: list[dict] = []
    total = len(categories) * n_episodes
    if verbose:
        print(f"Benchmark: {len(categories)} categories × {n_episodes} episodes "
              f"× {n_total_algos} algorithms "
              f"({len(heuristics)} heuristics + {len(rp_algos)} rectpack)")
        print(f"Total simulations: {total * n_total_algos:,}")

    pbar = tqdm(total=total, desc="Generating & evaluating", disable=not verbose)

    for cat in categories:
        sampler = ParametricSampler(
            mean_width_m=cat.mean_width_m,
            std_width_m=cat.std_width_m,
            mean_ar=cat.mean_ar,
            std_ar=cat.std_ar,
        )

        for ep in range(n_episodes):
            instance = sampler.generate_instance(
                num_items=cat.num_items,
                strip_width=strip_width,
                name=f"{cat.name}_ep{ep}",
                rng=rng,
            )

            base_row = {
                "category": cat.name,
                "num_items": cat.num_items,
                "mean_ar": cat.mean_ar,
                "std_ar": cat.std_ar,
                "ar_label": cat.ar_label,
                "mean_width_m": cat.mean_width_m,
                "std_width_m": cat.std_width_m,
                "area_label": cat.area_label,
                "ar_var_label": cat.ar_var_label,
                "area_var_label": cat.area_var_label,
                "episode": ep,
            }

            # Our heuristics (via CornerPointsMR candidates), under the same
            # fair height cap rectpack receives — see fair_max_height().
            mh = fair_max_height(instance)
            for h in heuristics:
                result = run_simulation(instance, h, max_height=mh)
                assert_no_truncation(result, instance)
                rows.append({
                    **base_row,
                    "heuristic": h.name,
                    "height": result.strip_height,
                    "utilization": result.utilization,
                    "gap": result.gap,
                    "runtime": result.runtime_seconds,
                    "num_placed": result.num_placed,
                })

            # Rectpack built-in online algorithms
            for rp_name, rp_algo in rp_algos:
                rp_result = run_rectpack_online(instance, rp_algo)
                rows.append({
                    **base_row,
                    "heuristic": rp_name,
                    "height": rp_result["height"],
                    "utilization": rp_result["utilization"],
                    "gap": rp_result["gap"],
                    "runtime": 0.0,
                    "num_placed": rp_result["num_placed"],
                })

            pbar.update(1)

    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)

    # Summary
    summary = (
        df.groupby(["category", "num_items", "ar_label", "area_label",
                     "ar_var_label", "area_var_label", "heuristic"])
        .agg(
            mean_height=("height", "mean"),
            std_height=("height", "std"),
            mean_gap=("gap", "mean"),
            std_gap=("gap", "std"),
            mean_util=("utilization", "mean"),
            mean_runtime=("runtime", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)

    if verbose:
        print(f"\nResults saved to {out / 'results.csv'}")
        print(f"Summary saved to {out / 'summary.csv'}")

    # Charts
    _generate_charts(df, out, verbose)

    return df


# ──────────────────────────────────────────────────────────────────────
# Chart generation
# ──────────────────────────────────────────────────────────────────────

def _generate_charts(df: pd.DataFrame, out: Path, verbose: bool) -> None:
    """Generate all summary charts from the results DataFrame."""
    factors = [
        ("num_items", "gap_by_num_items.png", "Mean Gap by Episode Length"),
        ("ar_label", "gap_by_aspect_ratio.png", "Mean Gap by Aspect Ratio"),
        ("area_label", "gap_by_area.png", "Mean Gap by Item Area"),
        ("ar_var_label", "gap_by_ar_variance.png", "Mean Gap by AR Variance"),
        ("area_var_label", "gap_by_area_variance.png", "Mean Gap by Area Variance"),
    ]

    for col, filename, title in factors:
        _plot_grouped_bar(df, col, out / filename, title)

    # Heatmap: category × heuristic
    _plot_heatmap(df, out / "heatmap.png")

    if verbose:
        print(f"Charts saved to {out}")


def _plot_grouped_bar(
    df: pd.DataFrame,
    group_col: str,
    path: Path,
    title: str,
) -> None:
    """Bar chart of mean gap grouped by a factor, one bar per heuristic."""
    pivot = (
        df.groupby([group_col, "heuristic"])["gap"]
        .mean()
        .unstack("heuristic")
    )
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.8)
    ax.set_title(title)
    ax.set_ylabel("Mean Gap")
    ax.set_xlabel(group_col)
    ax.legend(title="Heuristic", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_heatmap(df: pd.DataFrame, path: Path) -> None:
    """Heatmap of mean gap: category × heuristic."""
    pivot = (
        df.groupby(["num_items", "ar_label", "area_label", "heuristic"])["gap"]
        .mean()
        .unstack("heuristic")
    )
    fig, ax = plt.subplots(figsize=(14, max(8, len(pivot) * 0.3)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")

    labels = [f"n={idx[0]} {idx[1]} {idx[2]}" for idx in pivot.index]
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)

    plt.colorbar(im, ax=ax, label="Mean Gap")
    ax.set_title("Mean Gap: Category × Heuristic")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

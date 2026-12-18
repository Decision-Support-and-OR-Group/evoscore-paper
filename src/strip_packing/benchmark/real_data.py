"""Real-logistics-data study: parameter fitting, categories, prompt contexts.

Supports the two-setting real-data experiment:

* **fitted** — evolution sees only synthetic instances drawn from a
  :class:`~strip_packing.benchmark.study.ParametricSampler` whose parameters
  are fitted to the real item catalogue (distribution knowledge only).
* **direct** — evolution sees instances sampled directly from the real item
  catalogue via :class:`~strip_packing.instances.samplers.RealItemEpisodeSampler`.

Both settings are finally evaluated on a shared, identically-seeded real
holdout pool so the comparison is exactly paired.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from strip_packing.benchmark.study import ParametricSampler
from strip_packing.instances.datasets import _extract_rect_dims

DEFAULT_REAL_DATA_JSON = (
    Path(__file__).resolve().parents[3]
    / "data" / "real" / "real_logistics_items.json"
)


@dataclass(frozen=True)
class FittedParams:
    """ParametricSampler-form parameters fitted to a real item catalogue.

    All dimensions are in raw strip units (``quantization_step=1.0``).
    Aspect ratio follows the ParametricSampler convention ``ar = height / width``
    (the sampler draws width, then sets ``height = width * ar``).
    """

    mean_width: float
    std_width: float
    mean_ar: float
    std_ar: float
    min_dim: float
    max_dim: float
    min_ar: float
    max_ar: float
    n_types: int
    strip_width: int
    quantization_step: float = 1.0
    ddof: int = 1
    source: str = ""
    source_sha256: str = ""


def fit_parametric_params(
    json_path: str | Path = DEFAULT_REAL_DATA_JSON,
    strip_width: int = 1200,
    ddof: int = 1,
) -> FittedParams:
    """Fit ParametricSampler-form distribution parameters to real item types.

    Each catalogue entry is weighted equally (all ``odds`` are 1 in the real
    logistics data). Clip bounds are the observed min/max so the fitted
    sampler cannot produce dimensions outside the real range.
    """
    path = Path(json_path)
    raw = path.read_bytes()
    data = json.loads(raw)

    scale = strip_width / data["bin"]["width"]
    dims = [
        tuple(v * scale for v in _extract_rect_dims(it["polygon"]))
        for it in data["items"]
    ]
    ws = np.array([w for w, _ in dims], dtype=float)
    hs = np.array([h for _, h in dims], dtype=float)
    ars = hs / ws

    return FittedParams(
        mean_width=float(ws.mean()),
        std_width=float(ws.std(ddof=ddof)),
        mean_ar=float(ars.mean()),
        std_ar=float(ars.std(ddof=ddof)),
        min_dim=float(min(ws.min(), hs.min())),
        max_dim=float(max(ws.max(), hs.max())),
        min_ar=float(ars.min()),
        max_ar=float(ars.max()),
        n_types=len(dims),
        strip_width=strip_width,
        ddof=ddof,
        source=str(path),
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )


def make_fitted_sampler(p: FittedParams) -> ParametricSampler:
    """Build the synthetic sampler for the fitted setting (raw units)."""
    return ParametricSampler(
        mean_width_m=p.mean_width,
        std_width_m=p.std_width,
        mean_ar=p.mean_ar,
        std_ar=p.std_ar,
        min_dim_m=p.min_dim,
        max_dim_m=p.max_dim,
        quantization_step=p.quantization_step,
        min_ar=p.min_ar,
        max_ar=p.max_ar,
    )


def fitted_params_provenance(p: FittedParams) -> dict:
    """Full provenance record for ``fitted_params.json`` (paper artifact)."""
    data = json.loads(Path(p.source).read_text())
    scale = p.strip_width / data["bin"]["width"]
    dims = [
        tuple(v * scale for v in _extract_rect_dims(it["polygon"]))
        for it in data["items"]
    ]
    ws = np.array([w for w, _ in dims], dtype=float)
    hs = np.array([h for _, h in dims], dtype=float)
    return {
        "fitted_params": asdict(p),
        "ar_convention": "aspect_ratio = height / width (sampler sets h = w * ar)",
        "raw_stats": {
            "width": {"min": float(ws.min()), "max": float(ws.max()),
                      "mean": float(ws.mean()), "std": float(ws.std(ddof=p.ddof))},
            "height": {"min": float(hs.min()), "max": float(hs.max()),
                       "mean": float(hs.mean()), "std": float(hs.std(ddof=p.ddof))},
        },
    }


def fitted_context(p: FittedParams, num_items: int, strip_width: int) -> str:
    """LLM prompt context for the fitted setting.

    Built exclusively from :class:`FittedParams` — it must describe the
    distribution the way a synthetic category would, and must not reveal
    that the parameters were fitted to a real dataset.
    """
    return (
        f"Items arrive online (no lookahead, no relocation, 90-degree rotation "
        f"allowed). Width ~ Normal(mean={p.mean_width:.1f}, sd={p.std_width:.1f}) "
        f"units, clipped to [{p.min_dim:.0f}, {p.max_dim:.0f}]; aspect ratio h/w ~ "
        f"Normal(mean={p.mean_ar:.2f}, sd={p.std_ar:.2f}), clipped to "
        f"[{p.min_ar:.2f}, {p.max_ar:.2f}]; heights also clipped to "
        f"[{p.min_dim:.0f}, {p.max_dim:.0f}]. Episode length: {num_items} items. "
        f"Strip width: {strip_width} units (unbounded height). "
        f"Goal: minimise the final strip height."
    )


def direct_context(
    stats: dict,
    num_items: int,
    strip_width: int,
    composition: str,
) -> str:
    """LLM prompt context for the direct setting (summary stats only).

    Mentions the fixed catalogue but does not list the individual item
    types (user decision: stats-only prompts, symmetric with the fitted
    setting up to the catalogue sentence).
    """
    if composition == "uniform":
        comp_sentence = (
            "Each episode draws items i.i.d. uniformly over the catalogue."
        )
    else:
        comp_sentence = (
            "Each episode uses a random subset of the catalogue types with "
            "Dirichlet-weighted frequencies."
        )
    return (
        f"Items arrive online (no lookahead, no relocation, 90-degree rotation "
        f"allowed). Every item is one of a fixed catalogue of "
        f"{stats['n_types']} rectangular types with integer dimensions: widths "
        f"{stats['width_min']:.0f}-{stats['width_max']:.0f} "
        f"(mean {stats['width_mean']:.1f}, sd {stats['width_std']:.1f}), heights "
        f"{stats['height_min']:.0f}-{stats['height_max']:.0f} "
        f"(mean {stats['height_mean']:.1f}, sd {stats['height_std']:.1f}), aspect "
        f"ratio h/w in [{stats['ar_min']:.2f}, {stats['ar_max']:.2f}]. "
        f"{comp_sentence} Episode length: {num_items} items. "
        f"Strip width: {strip_width} units (unbounded height). "
        f"Goal: minimise the final strip height."
    )


@dataclass(frozen=True)
class RealStudyCategory:
    """One evolution run in the real-data study."""

    name: str
    setting: str        # "fitted" | "direct"
    composition: str    # "uniform" | "dirichlet"
    num_items: int


def generate_real_study_categories(
    settings: list[str],
    composition: str,
    num_items_list: list[int],
) -> list[RealStudyCategory]:
    """Build the category list (one per setting x episode length)."""
    categories = []
    for setting in settings:
        for n in num_items_list:
            if setting == "fitted":
                # Composition deliberately excluded from the name: the fitted
                # sampler does not depend on it (only the real eval block does).
                name = f"real_fitted_n{n}"
            else:
                name = f"real_direct_{composition}_n{n}"
            categories.append(RealStudyCategory(
                name=name, setting=setting,
                composition=composition, num_items=n,
            ))
    return categories


def real_holdout_key(composition: str, num_items: int) -> str:
    """Seed key of the shared real holdout pool.

    Deliberately independent of the setting so the fitted and direct
    settings are evaluated on byte-identical real instances, even when the
    settings are run in separate invocations.
    """
    return f"real_holdout_{composition}_n{num_items}::real_eval"


def pool_fingerprint(pool) -> str:
    """Stable content hash of an instance pool (identity guard)."""
    payload = repr([
        (inst.strip_width, tuple((it.width, it.height) for it in inst.items))
        for inst in pool
    ]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

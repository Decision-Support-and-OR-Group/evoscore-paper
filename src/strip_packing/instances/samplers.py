"""Random item samplers for generating packing instances."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from strip_packing.environment.config import (
    DEFAULT_STRIP_WIDTH,
    DEFAULT_STRIP_WIDTH_M,
    QUANTIZATION_STEP,
)
from strip_packing.environment.item import RectangularItem
from strip_packing.instances.instance import PackingInstance


def _meters_to_px(value_m: float) -> int:
    """Convert a metric dimension to quantized pixel units."""
    return max(1, round(value_m / QUANTIZATION_STEP))


class Sampler(ABC):
    """Abstract base for item samplers."""

    @abstractmethod
    def sample_item(self) -> RectangularItem:
        """Sample a single item."""
        ...

    def generate_instance(
        self,
        num_items: int,
        strip_width: int = DEFAULT_STRIP_WIDTH,
        name: str = "",
    ) -> PackingInstance:
        """Generate a PackingInstance by sampling ``num_items`` items."""
        items = [
            RectangularItem(
                width=(it := self.sample_item()).width,
                height=it.height,
                uid=i,
            )
            for i in range(num_items)
        ]
        return PackingInstance(strip_width=strip_width, items=items, name=name)


class UniformRandomSampler(Sampler):
    """Uniform random width and height in a metric range, converted to pixels."""

    def __init__(
        self,
        min_width_m: float = 0.1,
        max_width_m: float = 2.0,
        min_height_m: float = 0.1,
        max_height_m: float = 2.0,
    ):
        self.min_width_m = min_width_m
        self.max_width_m = max_width_m
        self.min_height_m = min_height_m
        self.max_height_m = max_height_m

    def sample_item(self) -> RectangularItem:
        w_m = np.random.uniform(self.min_width_m, self.max_width_m)
        h_m = np.random.uniform(self.min_height_m, self.max_height_m)
        return RectangularItem(width=_meters_to_px(w_m), height=_meters_to_px(h_m))


class NormalSampler(Sampler):
    """Gaussian width and aspect ratio, clipped to bounds.

    Follows the legacy RandomNormalRectangularItemsSampler pattern.
    """

    def __init__(
        self,
        min_width_m: float = 0.5,
        max_width_m: float = 2.0,
        mean_width_m: float = 1.25,
        std_width_m: float = 0.5,
        max_height_m: float = 2.0,
        max_aspect_ratio: float = 3.0,
        mean_aspect_ratio: float = 1.5,
        std_aspect_ratio: float = 0.5,
    ):
        self.min_width_m = min_width_m
        self.max_width_m = max_width_m
        self.mean_width_m = mean_width_m
        self.std_width_m = std_width_m
        self.max_height_m = max_height_m
        self.max_aspect_ratio = max_aspect_ratio
        self.mean_aspect_ratio = mean_aspect_ratio
        self.std_aspect_ratio = std_aspect_ratio

    def sample_item(self) -> RectangularItem:
        w_m = np.clip(
            np.random.normal(self.mean_width_m, self.std_width_m),
            self.min_width_m,
            self.max_width_m,
        )
        ar = np.clip(
            np.random.normal(self.mean_aspect_ratio, self.std_aspect_ratio),
            1.0,
            self.max_aspect_ratio,
        )
        h_m = np.clip(w_m * ar, 0.0, self.max_height_m)
        return RectangularItem(width=_meters_to_px(w_m), height=_meters_to_px(h_m))


class BenchmarkSampler(Sampler):
    """Load item types from benchmark JSON files and sample with odds weights.

    Follows the legacy RefRectangularItemsSampler pattern: items are loaded from
    JSON, scaled to the target strip width, and sampled proportionally to their
    odds values.
    """

    def __init__(
        self,
        json_paths: list[str],
        strip_width: int = DEFAULT_STRIP_WIDTH,
    ):
        from strip_packing.instances.datasets import _extract_rect_dims

        self._items: list[RectangularItem] = []
        self._probs: list[float] = []
        self._strip_width = strip_width

        for path_str in json_paths:
            import json
            from pathlib import Path

            path = Path(path_str)
            with path.open() as f:
                data = json.load(f)

            json_bin_width = data["bin"]["width"]
            scale = strip_width / json_bin_width

            for item_dict in data["items"]:
                raw_w, raw_h = _extract_rect_dims(item_dict["polygon"])
                w_px = max(1, round(raw_w * scale))
                h_px = max(1, round(raw_h * scale))
                odds = float(item_dict.get("odds", 1))
                self._items.append(RectangularItem(width=w_px, height=h_px))
                self._probs.append(odds)

        total = sum(self._probs)
        self._probs = [p / total for p in self._probs]

    def sample_item(self) -> RectangularItem:
        idx = np.random.choice(len(self._items), p=self._probs)
        item = self._items[idx]
        return RectangularItem(width=item.width, height=item.height)


class RealItemEpisodeSampler:
    """Fixed-length episodes drawn from a catalogue of real item types.

    Unlike :class:`RealDataSampler` (legacy: global ``np.random``, area-based
    batch lengths), every draw comes from the ``RandomState`` passed to
    :meth:`generate_instance`, so pools keyed by deterministic seeds are
    byte-identical across runs and settings. Item dimensions are kept in raw
    JSON units scaled by ``strip_width / bin_width`` (scale 1.0 when the
    strip width equals the JSON bin width).

    Duck-types ``ParametricSampler.generate_instance(num_items, strip_width,
    name, rng)`` rather than subclassing :class:`Sampler`, whose interface
    has no rng parameter.
    """

    def __init__(
        self,
        json_path: str | Path,
        strip_width: int,
        composition: str = "uniform",
        min_unique: int = 2,
        max_unique: int = 10,
    ):
        import json
        from pathlib import Path

        from strip_packing.instances.datasets import _extract_rect_dims

        if composition not in ("uniform", "dirichlet"):
            raise ValueError(f"Unknown composition: {composition!r}")
        self.composition = composition
        self.min_unique = min_unique
        self.max_unique = max_unique
        self.strip_width = strip_width

        path = Path(json_path)
        with path.open() as f:
            data = json.load(f)

        scale = strip_width / data["bin"]["width"]
        types = []
        for item_dict in data["items"]:
            raw_w, raw_h = _extract_rect_dims(item_dict["polygon"])
            types.append((
                max(1, round(raw_w * scale)),
                max(1, round(raw_h * scale)),
            ))
        # Sort so pool identity does not depend on JSON file ordering.
        self.types: list[tuple[int, int]] = sorted(types)

    def generate_instance(
        self,
        num_items: int,
        strip_width: int | None = None,
        name: str = "",
        rng: np.random.RandomState | None = None,
    ) -> PackingInstance:
        if rng is None:
            rng = np.random.RandomState()
        n = len(self.types)
        if self.composition == "uniform":
            idxs = rng.randint(0, n, size=num_items)
        else:  # dirichlet: legacy-style clustered order profiles
            k = min(int(rng.randint(self.min_unique, self.max_unique + 1)), n)
            chosen = rng.choice(n, size=k, replace=False)
            alphas = np.full(n, 1e-7)
            alphas[chosen] = 1.0
            probs = rng.dirichlet(alphas)
            probs = probs / probs.sum()
            idxs = rng.choice(n, size=num_items, p=probs)
        items = [
            RectangularItem(width=self.types[i][0], height=self.types[i][1], uid=j)
            for j, i in enumerate(idxs)
        ]
        return PackingInstance(
            strip_width=strip_width or self.strip_width, items=items, name=name,
        )

    def catalogue_stats(self) -> dict:
        """Summary statistics of the catalogue (for prompts and provenance)."""
        ws = np.array([w for w, _ in self.types], dtype=float)
        hs = np.array([h for _, h in self.types], dtype=float)
        ars = hs / ws
        return {
            "n_types": len(self.types),
            "width_min": float(ws.min()), "width_max": float(ws.max()),
            "width_mean": float(ws.mean()), "width_std": float(ws.std(ddof=1)),
            "height_min": float(hs.min()), "height_max": float(hs.max()),
            "height_mean": float(hs.mean()), "height_std": float(hs.std(ddof=1)),
            "ar_min": float(ars.min()), "ar_max": float(ars.max()),
            "ar_mean": float(ars.mean()), "ar_std": float(ars.std(ddof=1)),
        }


class RealDataSampler(Sampler):
    """Real logistics data sampler with Dirichlet-weighted batch sampling.

    Follows the legacy RealDataSampler pattern: each reset selects a random
    subset of item types and samples items until a target area is reached.
    """

    def __init__(
        self,
        json_paths: list[str],
        strip_width: int = DEFAULT_STRIP_WIDTH,
        strip_width_m: float = DEFAULT_STRIP_WIDTH_M,
        min_optimal_height_m: float = 9.6,   # 1.5 * 6.4
        max_optimal_height_m: float = 19.2,   # 3.0 * 6.4
        min_unique_items: int = 2,
        max_unique_items: int = 10,
    ):
        from strip_packing.instances.datasets import _extract_rect_dims

        self._strip_width = strip_width
        self._strip_width_m = strip_width_m
        self._min_optimal_height_m = min_optimal_height_m
        self._max_optimal_height_m = max_optimal_height_m
        self._min_unique_items = min_unique_items
        self._max_unique_items = max_unique_items

        # Load all item types
        self._item_types: list[RectangularItem] = []
        self._item_areas_m: list[float] = []  # areas in meters for batch sampling

        for path_str in json_paths:
            import json
            from pathlib import Path

            path = Path(path_str)
            with path.open() as f:
                data = json.load(f)

            json_bin_width = data["bin"]["width"]
            scale_px = strip_width / json_bin_width
            scale_m = strip_width_m / json_bin_width

            for item_dict in data["items"]:
                raw_w, raw_h = _extract_rect_dims(item_dict["polygon"])
                w_px = max(1, round(raw_w * scale_px))
                h_px = max(1, round(raw_h * scale_px))
                area_m = (raw_w * scale_m) * (raw_h * scale_m)
                self._item_types.append(RectangularItem(width=w_px, height=h_px))
                self._item_areas_m.append(area_m)

        self._batch: list[RectangularItem] = []
        self._batch_idx = 0

    def sample_item(self) -> RectangularItem:
        if self._batch_idx >= len(self._batch):
            self._generate_batch()
        item = self._batch[self._batch_idx]
        self._batch_idx += 1
        return item

    def _generate_batch(self):
        """Generate a batch of items using Dirichlet sampling."""
        n_types = len(self._item_types)
        n_unique = np.random.randint(self._min_unique_items, self._max_unique_items + 1)
        n_unique = min(n_unique, n_types)

        alphas = np.full(n_types, 1e-7)
        chosen = np.random.choice(n_types, size=n_unique, replace=False)
        alphas[chosen] = 1.0
        probs = np.random.dirichlet(alphas)

        target_area = np.random.uniform(
            self._min_optimal_height_m * self._strip_width_m,
            self._max_optimal_height_m * self._strip_width_m,
        )

        self._batch = []
        total_area = 0.0
        while total_area < target_area:
            idx = np.random.choice(n_types, p=probs)
            self._batch.append(
                RectangularItem(
                    width=self._item_types[idx].width,
                    height=self._item_types[idx].height,
                )
            )
            total_area += self._item_areas_m[idx]

        np.random.shuffle(self._batch)
        self._batch_idx = 0

    def generate_instance(
        self,
        num_items: int = 0,
        strip_width: int | None = None,
        name: str = "",
    ) -> PackingInstance:
        """Generate an instance via batch sampling.

        If ``num_items`` is 0, generates a full batch (area-based).
        Otherwise samples exactly ``num_items`` items.
        """
        sw = strip_width or self._strip_width
        if num_items == 0:
            self._generate_batch()
            items = [
                RectangularItem(width=it.width, height=it.height, uid=i)
                for i, it in enumerate(self._batch)
            ]
        else:
            items = []
            for i in range(num_items):
                it = self.sample_item()
                items.append(RectangularItem(width=it.width, height=it.height, uid=i))
        return PackingInstance(strip_width=sw, items=items, name=name)

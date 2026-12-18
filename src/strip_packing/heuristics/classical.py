"""Rectpack offline baselines for comparison.

These use rectpack's built-in algorithms which see all items upfront (offline).
They serve as reference upper bounds — not directly comparable to online heuristics.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from strip_packing.environment.config import DEFAULT_MAX_HEIGHT, DEFAULT_STRIP_WIDTH
from strip_packing.environment.item import RectangularItem
from strip_packing.instances.instance import PackingInstance


@dataclass
class OfflineResult:
    """Result from running a rectpack offline algorithm."""

    algorithm_name: str
    instance_name: str
    strip_height: int
    utilization: float
    runtime_seconds: float
    num_items: int
    num_placed: int
    lower_bound: float
    gap: float
    placements: list[dict]


def run_offline_baseline(
    instance: PackingInstance,
    max_height: int = DEFAULT_MAX_HEIGHT,
) -> OfflineResult:
    """Run rectpack's built-in MaxRects Bottom-Left algorithm offline.

    Places all items using a fresh CornerPointsMR packer with bottom-left
    selection strategy (lowest y, then lowest x).
    """
    from rectpack import CornerPointsMR

    start_time = time.perf_counter()

    packer = CornerPointsMR(
        width=instance.strip_width,
        height=max_height,
        top_adjacent=100,  # generous candidate limit for offline
    )

    placements = []
    current_height = 0

    for item in instance.items:
        raw, _, _ = packer.get_candidates_and_state(
            width=item.width, height=item.height,
        )
        if raw is None or len(raw) == 0:
            break

        unique = set(raw)
        unique.discard(None)
        candidates = list(unique)

        if not candidates:
            break

        # Bottom-left selection: min y, then min x
        best = min(candidates, key=lambda c: (c.y, c.x))
        packer.place_rect(best.width, best.height, best.x, best.y)

        top = best.y + best.height
        if top > current_height:
            current_height = top

        placements.append({
            "item_uid": item.uid,
            "item_w": item.width,
            "item_h": item.height,
            "placed_x": best.x,
            "placed_y": best.y,
            "placed_w": best.width,
            "placed_h": best.height,
        })

    elapsed = time.perf_counter() - start_time
    total_placed_area = sum(p["placed_w"] * p["placed_h"] for p in placements)
    used_area = instance.strip_width * current_height
    utilization = total_placed_area / used_area if used_area > 0 else 0.0
    lb = instance.lower_bound_height

    return OfflineResult(
        algorithm_name="Offline-BL (rectpack)",
        instance_name=instance.name,
        strip_height=current_height,
        utilization=utilization,
        runtime_seconds=elapsed,
        num_items=instance.num_items,
        num_placed=len(placements),
        lower_bound=lb,
        gap=(current_height - lb) / lb if lb > 0 else 0.0,
        placements=placements,
    )

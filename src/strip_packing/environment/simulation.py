from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from strip_packing.environment.config import DEFAULT_MAX_HEIGHT, MAX_CANDIDATES
from strip_packing.environment.packing_engine import PackingEngine
from strip_packing.heuristics.base import Heuristic
from strip_packing.instances.instance import PackingInstance

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Result of running a heuristic on a single instance."""

    instance_name: str
    heuristic_name: str
    strip_height: int
    utilization: float
    runtime_seconds: float
    num_items: int
    num_placed: int
    lower_bound: float
    gap: float
    placements: list[dict] = field(default_factory=list)


def run_simulation(
    instance: PackingInstance,
    heuristic: Heuristic,
    max_height: int = DEFAULT_MAX_HEIGHT,
    max_candidates: int = MAX_CANDIDATES,
) -> SimulationResult:
    """Run a single heuristic on a single instance.

    Presents items one at a time in arrival order. For each item,
    computes candidates via PackingEngine, calls heuristic.select_placement(),
    and places the item.
    """
    engine = PackingEngine(instance.strip_width, max_height, max_candidates)

    placements: list[dict] = []
    start_time = time.perf_counter()

    for item in instance.items:
        candidates = engine.get_candidates(item)

        if not candidates:
            break

        # Build dict inputs for the heuristic
        placed_dicts = [
            {"x": p.x, "y": p.y, "w": p.width, "h": p.height}
            for _, p in engine.placed_items
        ]
        candidate_dicts = [
            {"x": c.x, "y": c.y, "w": c.width, "h": c.height, "rid": c.rid}
            for c in candidates
        ]

        # Call heuristic with error handling
        try:
            idx = heuristic.select_placement(
                item_width=item.width,
                item_height=item.height,
                strip_width=instance.strip_width,
                placed_items=placed_dicts,
                candidates=candidate_dicts,
            )
        except Exception:
            logger.warning(
                "Heuristic %s raised an exception; falling back to index 0",
                heuristic.name,
                exc_info=True,
            )
            idx = 0

        # Clamp index to valid range
        idx = max(0, min(idx, len(candidates) - 1))

        chosen = candidates[idx]
        engine.place(item, chosen)
        placements.append({
            "item_uid": item.uid,
            "item_w": item.width,
            "item_h": item.height,
            "placed_x": chosen.x,
            "placed_y": chosen.y,
            "placed_w": chosen.width,
            "placed_h": chosen.height,
        })

    elapsed = time.perf_counter() - start_time
    lb = instance.lower_bound_height

    return SimulationResult(
        instance_name=instance.name,
        heuristic_name=heuristic.name,
        strip_height=engine.current_height,
        utilization=engine.utilization,
        runtime_seconds=elapsed,
        num_items=instance.num_items,
        num_placed=len(placements),
        lower_bound=lb,
        gap=(engine.current_height - lb) / lb if lb > 0 else 0.0,
        placements=placements,
    )

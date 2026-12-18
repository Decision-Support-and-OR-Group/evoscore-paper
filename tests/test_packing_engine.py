import pytest

from strip_packing.environment.item import RectangularItem
from strip_packing.environment.packing_engine import PackingEngine


def test_engine_reset():
    engine = PackingEngine(strip_width=10, max_height=20, max_candidates=10)
    assert engine.current_height == 0
    assert engine.placed_items == []


def test_get_candidates_returns_nonempty():
    engine = PackingEngine(strip_width=10, max_height=20, max_candidates=10)
    item = RectangularItem(width=3, height=2)
    candidates = engine.get_candidates(item)
    assert len(candidates) > 0


def test_place_updates_height():
    engine = PackingEngine(strip_width=10, max_height=20, max_candidates=10)
    item = RectangularItem(width=3, height=4, uid=0)
    candidates = engine.get_candidates(item)
    assert candidates

    # Find candidate at y=0 (bottom)
    bottom = min(candidates, key=lambda c: (c.y, c.x))
    engine.place(item, bottom)

    assert engine.current_height == bottom.y + bottom.height
    assert len(engine.placed_items) == 1


def test_place_multiple_items():
    engine = PackingEngine(strip_width=10, max_height=50, max_candidates=20)
    items = [
        RectangularItem(width=3, height=2, uid=0),
        RectangularItem(width=4, height=3, uid=1),
        RectangularItem(width=2, height=5, uid=2),
    ]

    for item in items:
        candidates = engine.get_candidates(item)
        assert candidates, f"No candidates for item {item.uid}"
        bottom = min(candidates, key=lambda c: (c.y, c.x))
        engine.place(item, bottom)

    assert len(engine.placed_items) == 3
    assert engine.current_height > 0


def test_utilization():
    engine = PackingEngine(strip_width=10, max_height=20, max_candidates=10)
    item = RectangularItem(width=10, height=5, uid=0)
    candidates = engine.get_candidates(item)
    # Find a 10x5 candidate (full width)
    full = [c for c in candidates if c.width == 10 and c.height == 5]
    if full:
        engine.place(item, full[0])
        # Utilization = item_area / (strip_width * current_height)
        # current_height = placement.y + 5 (not necessarily == 5 since rectpack
        # may place at y > 0)
        assert 0 < engine.utilization <= 1.0


def test_oversized_item_no_candidates():
    engine = PackingEngine(strip_width=5, max_height=5, max_candidates=10)
    # Item wider than the strip in both orientations
    item = RectangularItem(width=6, height=6, uid=0)
    candidates = engine.get_candidates(item)
    assert len(candidates) == 0

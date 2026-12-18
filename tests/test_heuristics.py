import pytest

from strip_packing.heuristics.simple import (
    BestFitHeuristic,
    BottomLeftHeuristic,
    LowestTopHeuristic,
    RandomHeuristic,
    TouchingPerimeterHeuristic,
    get_all_online_heuristics,
    get_heuristic_by_name,
)


_CANDIDATES = [
    {"x": 0, "y": 0, "w": 3, "h": 2, "rid": None},
    {"x": 5, "y": 0, "w": 3, "h": 2, "rid": None},
    {"x": 0, "y": 5, "w": 3, "h": 2, "rid": None},
]

_PLACED = [
    {"x": 0, "y": 0, "w": 5, "h": 3},
]


@pytest.mark.parametrize("heuristic_cls", [
    BottomLeftHeuristic,
    BestFitHeuristic,
    LowestTopHeuristic,
    RandomHeuristic,
    TouchingPerimeterHeuristic,
])
def test_heuristic_returns_valid_index(heuristic_cls):
    h = heuristic_cls()
    idx = h.select_placement(
        item_width=3, item_height=2, strip_width=10,
        placed_items=_PLACED, candidates=_CANDIDATES,
    )
    assert 0 <= idx < len(_CANDIDATES)


def test_bottom_left_selects_lowest():
    h = BottomLeftHeuristic()
    candidates = [
        {"x": 5, "y": 3, "w": 2, "h": 2, "rid": None},
        {"x": 0, "y": 0, "w": 2, "h": 2, "rid": None},
        {"x": 3, "y": 0, "w": 2, "h": 2, "rid": None},
    ]
    idx = h.select_placement(2, 2, 10, [], candidates)
    # Should pick index 1 (y=0, x=0) as the lowest-leftmost
    assert idx == 1


def test_get_all_online_heuristics():
    all_h = get_all_online_heuristics()
    assert len(all_h) == 5
    names = {h.name for h in all_h}
    assert "Bottom-Left" in names
    assert "Random" in names


def test_get_heuristic_by_name():
    h = get_heuristic_by_name("bottom-left")
    assert h.name == "Bottom-Left"


def test_get_heuristic_by_name_unknown():
    with pytest.raises(ValueError):
        get_heuristic_by_name("nonexistent")


def test_heuristics_with_empty_placed():
    """All heuristics should work when no items are placed yet."""
    for h in get_all_online_heuristics():
        idx = h.select_placement(3, 2, 10, [], _CANDIDATES)
        assert 0 <= idx < len(_CANDIDATES)

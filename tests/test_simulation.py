from strip_packing.environment.item import RectangularItem
from strip_packing.environment.simulation import run_simulation
from strip_packing.heuristics.simple import BottomLeftHeuristic
from strip_packing.instances.instance import PackingInstance


def _make_small_instance():
    items = [
        RectangularItem(width=3, height=2, uid=0),
        RectangularItem(width=4, height=3, uid=1),
        RectangularItem(width=2, height=4, uid=2),
    ]
    return PackingInstance(strip_width=10, items=items, name="test_small")


def test_simulation_basic():
    inst = _make_small_instance()
    heuristic = BottomLeftHeuristic()
    result = run_simulation(inst, heuristic, max_height=50, max_candidates=20)

    assert result.instance_name == "test_small"
    assert result.heuristic_name == "Bottom-Left"
    assert result.strip_height > 0
    assert 0 < result.utilization <= 1.0
    assert result.runtime_seconds >= 0
    assert result.num_items == 3
    assert result.num_placed > 0
    assert len(result.placements) == result.num_placed


def test_simulation_all_items_placed():
    inst = _make_small_instance()
    heuristic = BottomLeftHeuristic()
    result = run_simulation(inst, heuristic, max_height=100, max_candidates=20)
    # All items should fit in a 10-wide, 100-tall strip
    assert result.num_placed == 3


def test_simulation_gap_nonnegative():
    inst = _make_small_instance()
    heuristic = BottomLeftHeuristic()
    result = run_simulation(inst, heuristic, max_height=50)
    assert result.gap >= 0
    assert result.lower_bound > 0

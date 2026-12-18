from strip_packing.environment.item import RectangularItem
from strip_packing.evaluation.evaluator import evaluate_heuristic
from strip_packing.heuristics.simple import BottomLeftHeuristic
from strip_packing.instances.instance import PackingInstance


def _make_instances(n=3):
    instances = []
    for i in range(n):
        items = [
            RectangularItem(width=3, height=2, uid=0),
            RectangularItem(width=4, height=3, uid=1),
            RectangularItem(width=2, height=4, uid=2),
        ]
        instances.append(PackingInstance(strip_width=10, items=items, name=f"test_{i}"))
    return instances


def test_evaluate_heuristic_shape():
    instances = _make_instances(3)
    metrics = evaluate_heuristic(BottomLeftHeuristic(), instances, verbose=False)

    assert metrics.heuristic_name == "Bottom-Left"
    assert metrics.num_instances == 3
    assert metrics.mean_height > 0
    assert metrics.std_height >= 0
    assert 0 < metrics.mean_utilization <= 1.0
    assert metrics.mean_gap >= 0
    assert metrics.mean_runtime >= 0
    assert metrics.total_runtime >= 0
    assert len(metrics.per_instance) == 3

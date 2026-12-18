from __future__ import annotations

import numpy as np
from tqdm import tqdm

from strip_packing.environment.config import MAX_CANDIDATES
from strip_packing.environment.simulation import SimulationResult, run_simulation
from strip_packing.evaluation.metrics import EvaluationMetrics
from strip_packing.heuristics.base import Heuristic
from strip_packing.instances.instance import PackingInstance


def evaluate_heuristic(
    heuristic: Heuristic,
    instances: list[PackingInstance],
    max_candidates: int = MAX_CANDIDATES,
    verbose: bool = True,
) -> EvaluationMetrics:
    """Run a heuristic on a set of instances and compute aggregate metrics."""
    results: list[SimulationResult] = []
    for inst in tqdm(instances, desc=heuristic.name, disable=not verbose):
        result = run_simulation(inst, heuristic, max_candidates=max_candidates)
        results.append(result)

    heights = [r.strip_height for r in results]
    utils = [r.utilization for r in results]
    gaps = [r.gap for r in results]
    runtimes = [r.runtime_seconds for r in results]

    return EvaluationMetrics(
        heuristic_name=heuristic.name,
        num_instances=len(results),
        mean_height=float(np.mean(heights)),
        std_height=float(np.std(heights)),
        mean_utilization=float(np.mean(utils)),
        std_utilization=float(np.std(utils)),
        mean_gap=float(np.mean(gaps)),
        std_gap=float(np.std(gaps)),
        mean_runtime=float(np.mean(runtimes)),
        total_runtime=float(sum(runtimes)),
        per_instance=results,
    )

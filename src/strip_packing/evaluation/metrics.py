from __future__ import annotations

from dataclasses import dataclass, field

from strip_packing.environment.simulation import SimulationResult


@dataclass
class EvaluationMetrics:
    """Aggregated metrics over multiple instances."""

    heuristic_name: str
    num_instances: int
    mean_height: float
    std_height: float
    mean_utilization: float
    std_utilization: float
    mean_gap: float
    std_gap: float
    mean_runtime: float
    total_runtime: float
    per_instance: list[SimulationResult] = field(default_factory=list)

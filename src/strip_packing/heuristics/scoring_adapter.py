"""Adapter that turns a ``score_placement`` *body* into a :class:`Heuristic`.

The FunSearch warm starts in ``strip_packing.funsearch.warm_starts`` are
stored as function **bodies** (2-space-indented, no header).  Re-implementing
them as hand-coded :class:`Heuristic` subclasses risks subtle divergence — the
audit found the hand-coded ``Lowest-Top`` baseline tie-breaks differently from
its seed (197.298 vs 197.342) and the strongest seed, ``BestFit+Contact``, was
never benchmarked at all.

Wrapping the *actual* seed body guarantees every baseline is byte-identical to
the heuristic FunSearch seeds and competes against, so head-to-head comparisons
are apples-to-apples.  The candidate-scoring + argmax logic here mirrors the
``_Discovered`` wrapper used for evolved heuristics in
``scripts/run_benchmark_funsearch.py``.
"""
from __future__ import annotations

from typing import Callable

from strip_packing.heuristics.base import Heuristic


class ScoringFunctionHeuristic(Heuristic):
    """Score every candidate with a ``score_placement`` callable, pick argmax.

    Parameters
    ----------
    name:
        Display name for the heuristic (used in result tables).
    score_fn:
        ``score_placement(strip_width, placed_items, candidate, all_candidates)
        -> float`` — higher is better.  A candidate that raises is skipped.
    """

    def __init__(self, name: str, score_fn: Callable) -> None:
        self._name = name
        self._score_fn = score_fn

    @property
    def name(self) -> str:
        return self._name

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        best_idx, best_score = 0, -float("inf")
        for i, c in enumerate(candidates):
            try:
                s = float(self._score_fn(strip_width, placed_items, c, candidates))
            except Exception:
                continue
            if s > best_score:
                best_score = s
                best_idx = i
        return best_idx


def make_warm_start_heuristic(name: str, body: str) -> ScoringFunctionHeuristic:
    """Compile a warm-start *body* into a :class:`ScoringFunctionHeuristic`."""
    from strip_packing.funsearch.scoring import compile_scoring_func

    code = (
        "def score_placement(strip_width, placed_items, candidate, all_candidates):\n"
        + body
    )
    fn = compile_scoring_func(code)
    if fn is None:
        raise ValueError(f"Warm-start body for {name!r} failed to compile.")
    return ScoringFunctionHeuristic(name, fn)


def get_warm_start_heuristics() -> list[Heuristic]:
    """Return all 6 warm starts as seed-faithful baselines.

    Bottom-Left, Best-Fit, Lowest-Top, Max-Contact, **BestFit+Contact**,
    **Relative-Rank** — every body FunSearch actually seeds, including the two
    (BFC, Relative-Rank) that were missing from the published baseline set.
    """
    from strip_packing.funsearch.warm_starts import ALL_WARM_STARTS

    return [make_warm_start_heuristic(name, body) for name, body in ALL_WARM_STARTS]

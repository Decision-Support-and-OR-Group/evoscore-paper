"""FunSearch integration for evolving strip-packing heuristics.

Usage::

    from strip_packing.funsearch import run_funsearch

    best_path = run_funsearch(
        instances=my_instances,
        model="google/gemma-3-4b-it:free",
        max_steps=100,
    )
"""
from strip_packing.funsearch.runner import run_funsearch

__all__ = ["run_funsearch"]

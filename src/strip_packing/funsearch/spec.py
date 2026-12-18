"""FunSearch problem specification for 2D online strip packing.

``SPECIFICATION`` is a self-contained Python code string that FunSearch parses
with its AST tools.  It defines:

* **preface** – imports and an inline packing simulation helper.
* **@funsearch.evolve** – ``score_placement`` — scores a single candidate
  given the full candidate list for relative reasoning.
* **@funsearch.run** – ``evaluate`` that runs the simulation and returns
  negative strip height.

The evolved function scores ONE candidate at a time (returns a float).
The simulation helper calls it on every candidate and picks argmax.

.. note::

   FunSearch's ``Function.__str__`` hard-codes 2-space indent for docstrings,
   so the entire specification uses 2-space indent for consistency.
"""
from __future__ import annotations

from strip_packing.instances.instance import PackingInstance

# ──────────────────────────────────────────────────────────────────────
# Specification string  (2-space indent — must match FunSearch convention)
# ──────────────────────────────────────────────────────────────────────

SPECIFICATION = '''\
import numpy as np
import math
from rectpack import CornerPointsMR


def _run_packing(instance_data, score_fn):
  """Run online strip packing using a scoring function.

  For each item, score every candidate placement and pick the best.
  Returns negative strip height (FunSearch maximises).
  """
  strip_width, items_raw = instance_data
  total_height = sum(max(w, h) for w, h in items_raw)
  max_height = max(512, total_height)
  packer = CornerPointsMR(width=strip_width, height=max_height, top_adjacent=40)
  placed = []
  current_height = 0
  for w, h in items_raw:
    raw, _, _ = packer.get_candidates_and_state(width=w, height=h)
    if raw is None or len(raw) == 0:
      break
    unique = set(raw)
    unique.discard(None)
    if not unique:
      break
    cands = sorted(
        [{"x": c.x, "y": c.y, "w": c.width, "h": c.height, "rid": c.rid}
         for c in unique],
        key=lambda c: (c["y"], c["x"], c["w"], c["h"]),  # identical to PackingEngine
    )
    placed_dicts = [
        {"x": p[0], "y": p[1], "w": p[2], "h": p[3]} for p in placed
    ]
    best_idx = -1
    best_score = -1e18
    for i, cand in enumerate(cands):
      try:
        s = float(score_fn(strip_width, placed_dicts, cand, cands))
      except Exception:
        continue
      if math.isnan(s):
        continue
      if s > best_score:
        best_score = s
        best_idx = i
    if best_idx < 0:
      # No candidate produced a usable score -- this program is broken
      # (returns None, raises for every candidate, or yields NaN).  Fail
      # loudly so the sandbox returns ok=False and the validator rejects
      # this program instead of silently falling back to cands[0].
      raise RuntimeError(
          "score_placement did not return a finite number for any candidate"
      )
    c = cands[best_idx]
    packer.place_rect(c["w"], c["h"], c["x"], c["y"])
    placed.append((c["x"], c["y"], c["w"], c["h"]))
    current_height = max(current_height, c["y"] + c["h"])
  return float(-current_height)


@funsearch.evolve
def score_placement(strip_width, placed_items, candidate, all_candidates):
  """Score a single candidate placement. Higher is better.

  Args:
    strip_width:    int  - width of the strip
    placed_items:   list of dicts with keys x, y, w, h
    candidate:      dict with keys x, y, w, h, rid - ONE candidate to score
    all_candidates: list of dicts - ALL candidates being considered

  Returns:
    float - higher score means better placement
  """
  return 0.0


@funsearch.run
def evaluate(instance_data):
  """Evaluate score_placement on one problem instance."""
  return _run_packing(instance_data, score_placement)
'''


# ──────────────────────────────────────────────────────────────────────
# Input builder
# ──────────────────────────────────────────────────────────────────────

def build_inputs(instances: list[PackingInstance]) -> list[tuple]:
    """Convert :class:`PackingInstance` objects to hashable tuples.

    FunSearch uses test inputs as dictionary keys, so they must be hashable.
    Each input is ``(strip_width, ((w0, h0), (w1, h1), …))``.
    """
    return [
        (
            inst.strip_width,
            tuple((item.width, item.height) for item in inst.items),
        )
        for inst in instances
    ]

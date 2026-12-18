"""Known heuristic bodies for warm-starting FunSearch evolution.

Each string is a standalone ``score_placement`` **function body** (2-space
indent, no function header).  Signature:
``score_placement(strip_width, placed_items, candidate, all_candidates) -> float``

The function scores a single candidate placement and returns a float
(higher = better).  The simulation picks argmax across all candidates.

Some heuristics use ``all_candidates`` for relative reasoning (e.g.,
comparing the candidate to the best/worst alternative).  This enables
strategies that weren't possible with the old per-candidate-only interface.
"""
from __future__ import annotations

# ──────────────────────────────────────────────────────────────────────
# Bottom-Left: lowest y, then lowest x
# ──────────────────────────────────────────────────────────────────────
BOTTOM_LEFT = """\
  return -(candidate["y"] * 10000 + candidate["x"])
"""

# ──────────────────────────────────────────────────────────────────────
# Best-Fit: minimise height increase, use all_candidates to normalise
# ──────────────────────────────────────────────────────────────────────
BEST_FIT = """\
  current_max = max((p["y"] + p["h"] for p in placed_items), default=0)
  height_increase = max(0, candidate["y"] + candidate["h"] - current_max)
  return -(height_increase * 10000 + candidate["y"] * 100 + candidate["x"])
"""

# ──────────────────────────────────────────────────────────────────────
# Lowest-Top: lowest top-edge (y + h) — equivalent to MaxRectsBl
# Uses all_candidates to compute relative rank
# ──────────────────────────────────────────────────────────────────────
LOWEST_TOP = """\
  top = candidate["y"] + candidate["h"]
  min_top = min(c["y"] + c["h"] for c in all_candidates)
  max_top = max(c["y"] + c["h"] for c in all_candidates)
  span = max_top - min_top + 1
  return -(top - min_top) / span * 10000 - candidate["x"]
"""

# ──────────────────────────────────────────────────────────────────────
# Max-Contact: maximise touching perimeter with walls & placed items
# ──────────────────────────────────────────────────────────────────────
MAX_CONTACT = """\
  cx, cy, cw, ch = candidate["x"], candidate["y"], candidate["w"], candidate["h"]
  contact = 0
  if cy == 0:
    contact += cw
  if cx == 0:
    contact += ch
  if cx + cw == strip_width:
    contact += ch
  for p in placed_items:
    px, py, pw, ph = p["x"], p["y"], p["w"], p["h"]
    h_ov = min(cx + cw, px + pw) - max(cx, px)
    if h_ov > 0:
      if cy == py + ph:
        contact += h_ov
      if cy + ch == py:
        contact += h_ov
    v_ov = min(cy + ch, py + ph) - max(cy, py)
    if v_ov > 0:
      if cx + cw == px:
        contact += v_ov
      if cx == px + pw:
        contact += v_ov
  return float(contact)
"""

# ──────────────────────────────────────────────────────────────────────
# Best-Fit + Contact: height-minimising with contact tie-breaking
# ──────────────────────────────────────────────────────────────────────
BESTFIT_CONTACT = """\
  cx, cy, cw, ch = candidate["x"], candidate["y"], candidate["w"], candidate["h"]
  current_max = max((p["y"] + p["h"] for p in placed_items), default=0)
  height_increase = max(0, cy + ch - current_max)
  contact = 0
  if cy == 0:
    contact += cw
  if cx == 0:
    contact += ch
  if cx + cw == strip_width:
    contact += ch
  for p in placed_items:
    px, py, pw, ph = p["x"], p["y"], p["w"], p["h"]
    h_ov = min(cx + cw, px + pw) - max(cx, px)
    if h_ov > 0:
      if cy == py + ph:
        contact += h_ov
      if cy + ch == py:
        contact += h_ov
    v_ov = min(cy + ch, py + ph) - max(cy, py)
    if v_ov > 0:
      if cx + cw == px:
        contact += v_ov
      if cx == px + pw:
        contact += v_ov
  return -(height_increase * 10000) + contact * 100 - cy - cx
"""

# ──────────────────────────────────────────────────────────────────────
# Relative-Rank: uses all_candidates to compute a composite rank score
# (demonstrates how to leverage the full candidate pool)
# ──────────────────────────────────────────────────────────────────────
RELATIVE_RANK = """\
  top = candidate["y"] + candidate["h"]
  tops = sorted(c["y"] + c["h"] for c in all_candidates)
  n = len(tops)
  top_rank = sum(1 for t in tops if t < top)
  x_vals = sorted(c["x"] for c in all_candidates)
  x_rank = sum(1 for x in x_vals if x < candidate["x"])
  return -(top_rank * n + x_rank)
"""

# ──────────────────────────────────────────────────────────────────────
# Ordered list — one per island (round-robin if more islands than seeds)
# ──────────────────────────────────────────────────────────────────────
ALL_WARM_STARTS: list[tuple[str, str]] = [
    ("Bottom-Left", BOTTOM_LEFT),
    ("Best-Fit", BEST_FIT),
    ("Lowest-Top", LOWEST_TOP),
    ("Max-Contact", MAX_CONTACT),
    ("BestFit+Contact", BESTFIT_CONTACT),
    ("Relative-Rank", RELATIVE_RANK),
]

# Heuristics used to **seed FunSearch islands**.  ``BestFit+Contact`` is
# deliberately excluded: it is the strongest hand-coded heuristic, so we keep
# it as a *benchmark baseline* (the bar FunSearch must beat) rather than handing
# it to the LLM as a starting point.  Seeding only from the weaker parents makes
# "beats the best seed out-of-sample" a meaningful success criterion.
#
# Note: ``ALL_WARM_STARTS`` (incl. BFC) is still what the benchmark uses for its
# baseline rows — only the *seeding* set changes here.
SEEDS_EXCLUDED_FROM_ISLANDS = {"BestFit+Contact"}
SEED_WARM_STARTS: list[tuple[str, str]] = [
    (name, body) for name, body in ALL_WARM_STARTS
    if name not in SEEDS_EXCLUDED_FROM_ISLANDS
]

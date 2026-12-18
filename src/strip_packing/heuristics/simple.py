import random

from strip_packing.heuristics.base import Heuristic


class BottomLeftHeuristic(Heuristic):
    """Bottom-Left (BL): Select the candidate with lowest y, breaking ties by lowest x."""

    @property
    def name(self) -> str:
        return "Bottom-Left"

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        return min(range(len(candidates)), key=lambda i: (candidates[i]["y"], candidates[i]["x"]))


class BestFitHeuristic(Heuristic):
    """Best-Fit: Select the candidate that minimizes the increase in strip height."""

    @property
    def name(self) -> str:
        return "Best-Fit"

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        current_max = max((p["y"] + p["h"] for p in placed_items), default=0)

        def score(c):
            new_top = c["y"] + c["h"]
            height_increase = max(0, new_top - current_max)
            return (height_increase, c["y"], c["x"])

        return min(range(len(candidates)), key=lambda i: score(candidates[i]))


class LowestTopHeuristic(Heuristic):
    """Lowest-Top: Select the candidate whose top edge (y + h) is lowest."""

    @property
    def name(self) -> str:
        return "Lowest-Top"

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        return min(range(len(candidates)), key=lambda i: (candidates[i]["y"] + candidates[i]["h"], candidates[i]["x"]))


class RandomHeuristic(Heuristic):
    """Uniformly random candidate selection."""

    @property
    def name(self) -> str:
        return "Random"

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        return random.randint(0, len(candidates) - 1)


class TouchingPerimeterHeuristic(Heuristic):
    """Select placement that maximizes contact with existing items and strip walls."""

    @property
    def name(self) -> str:
        return "Max-Contact"

    def select_placement(self, item_width, item_height, strip_width, placed_items, candidates):
        def contact_score(c):
            score = 0
            cx, cy, cw, ch = c["x"], c["y"], c["w"], c["h"]

            # Contact with bottom wall
            if cy == 0:
                score += cw
            # Contact with left wall
            if cx == 0:
                score += ch
            # Contact with right wall
            if cx + cw == strip_width:
                score += ch

            # Contact with placed items
            for p in placed_items:
                px, py, pw, ph = p["x"], p["y"], p["w"], p["h"]

                # Horizontal overlap range
                h_overlap = min(cx + cw, px + pw) - max(cx, px)
                if h_overlap > 0:
                    # Item sits on top of placed item
                    if cy == py + ph:
                        score += h_overlap
                    # Item is below placed item
                    if cy + ch == py:
                        score += h_overlap

                # Vertical overlap range
                v_overlap = min(cy + ch, py + ph) - max(cy, py)
                if v_overlap > 0:
                    # Item's right edge touches placed item's left edge
                    if cx + cw == px:
                        score += v_overlap
                    # Item's left edge touches placed item's right edge
                    if cx == px + pw:
                        score += v_overlap

            return score

        return max(range(len(candidates)), key=lambda i: contact_score(candidates[i]))


_HEURISTIC_REGISTRY: dict[str, type[Heuristic]] = {
    "bottom-left": BottomLeftHeuristic,
    "best-fit": BestFitHeuristic,
    "lowest-top": LowestTopHeuristic,
    "random": RandomHeuristic,
    "max-contact": TouchingPerimeterHeuristic,
}


def get_all_online_heuristics() -> list[Heuristic]:
    """Return instances of all built-in online heuristics."""
    return [cls() for cls in _HEURISTIC_REGISTRY.values()]


def get_heuristic_by_name(name: str) -> Heuristic:
    """Get a heuristic instance by its registry key."""
    key = name.lower()
    if key not in _HEURISTIC_REGISTRY:
        raise ValueError(f"Unknown heuristic '{name}'. Available: {list(_HEURISTIC_REGISTRY.keys())}")
    return _HEURISTIC_REGISTRY[key]()

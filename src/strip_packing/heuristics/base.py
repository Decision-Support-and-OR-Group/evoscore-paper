from abc import ABC, abstractmethod


class Heuristic(ABC):
    """Abstract base class for strip packing placement heuristics.

    A heuristic receives the current item, packing state, and candidate
    placements, then selects one candidate to place the item.

    All inputs use plain Python dicts/lists so that LLM-generated heuristic
    code does not need to import custom types.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this heuristic."""
        ...

    @abstractmethod
    def select_placement(
        self,
        item_width: int,
        item_height: int,
        strip_width: int,
        placed_items: list[dict],
        candidates: list[dict],
    ) -> int:
        """Select which candidate placement to use.

        Args:
            item_width: Width of the current item (original, before any rotation).
            item_height: Height of the current item (original).
            strip_width: Width of the strip.
            placed_items: Already-placed rectangles, each {"x", "y", "w", "h"}.
            candidates: Candidate placements, each {"x", "y", "w", "h", "rid"}.
                        w/h may differ from item_width/item_height if rotated.

        Returns:
            Index into the candidates list (0-based).
        """
        ...

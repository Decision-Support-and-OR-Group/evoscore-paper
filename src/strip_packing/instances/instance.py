from __future__ import annotations

from dataclasses import dataclass, field

from strip_packing.environment.item import RectangularItem


@dataclass
class PackingInstance:
    """A single strip packing problem instance."""

    strip_width: int
    items: list[RectangularItem]
    name: str = ""
    allow_rotation: bool = True

    @property
    def total_area(self) -> int:
        return sum(item.area for item in self.items)

    @property
    def lower_bound_height(self) -> float:
        """Area-based lower bound on strip height."""
        return self.total_area / self.strip_width

    @property
    def num_items(self) -> int:
        return len(self.items)

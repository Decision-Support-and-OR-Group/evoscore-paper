from __future__ import annotations

from dataclasses import dataclass, field

from strip_packing.environment.config import DEFAULT_MAX_HEIGHT, DEFAULT_STRIP_WIDTH, MAX_CANDIDATES
from strip_packing.environment.item import RectangularItem


@dataclass(frozen=True)
class Placement:
    """A candidate placement position for an item."""

    x: int
    y: int
    width: int     # Item width in this placement (may be rotated)
    height: int    # Item height in this placement (may be rotated)
    rid: int | None = None  # Rectpack candidate ID


@dataclass
class PackingState:
    """Current state of the strip packing."""

    placed_items: list[tuple[RectangularItem, Placement]]
    max_rects: list[tuple[int, int, int, int]]   # Free spaces: (x, y, w, h)
    current_height: int
    strip_width: int


class PackingEngine:
    """Wraps rectpack CornerPointsMR for online strip packing.

    Coordinate system: y=0 is the bottom of the strip, y grows upward.
    The strip has fixed width and bounded max height.
    """

    def __init__(
        self,
        strip_width: int = DEFAULT_STRIP_WIDTH,
        max_height: int = DEFAULT_MAX_HEIGHT,
        max_candidates: int = MAX_CANDIDATES,
    ):
        self._strip_width = strip_width
        self._max_height = max_height
        self._max_candidates = max_candidates
        self._packer = None
        self._placed: list[tuple[RectangularItem, Placement]] = []
        self._current_height = 0
        self.reset()

    def reset(self):
        """Reset to empty strip."""
        from rectpack import CornerPointsMR

        self._packer = CornerPointsMR(
            width=self._strip_width,
            height=self._max_height,
            top_adjacent=self._max_candidates,
        )
        self._placed = []
        self._current_height = 0

    def get_candidates(self, item: RectangularItem) -> list[Placement]:
        """Get all valid placement candidates for the given item.

        Rectpack returns candidates for both orientations automatically.
        Candidates are deduplicated and None entries are filtered out.
        """
        raw, _, _ = self._packer.get_candidates_and_state(
            width=item.width, height=item.height,
        )
        if raw is None or len(raw) == 0:
            return []

        # Deduplicate and filter None (matches legacy pattern)
        unique = set(raw)
        unique.discard(None)

        # Canonical (y, x, w, h) ordering.  Without this, candidates come out in
        # ``set`` hash-order, which (a) differs from the FunSearch fitness
        # simulator's (y, x) sort and (b) makes argmax tie-breaks arbitrary —
        # the two together caused tie-heavy evolved heuristics to pack ~3x
        # taller in the benchmark than in fitness.  A deterministic bottom-left
        # order makes the two simulators consistent and the index-0 fallback
        # meaningful.
        return sorted(
            (Placement(x=c.x, y=c.y, width=c.width, height=c.height, rid=c.rid)
             for c in unique),
            key=lambda p: (p.y, p.x, p.width, p.height),
        )

    def get_state(self) -> PackingState:
        """Return current packing state."""
        _, max_rects_raw, _ = self._packer.get_candidates_and_state(width=1, height=1)
        max_rects = []
        if max_rects_raw:
            max_rects = [(r.x, r.y, r.width, r.height) for r in max_rects_raw]
        return PackingState(
            placed_items=list(self._placed),
            max_rects=max_rects,
            current_height=self._current_height,
            strip_width=self._strip_width,
        )

    def place(self, item: RectangularItem, placement: Placement):
        """Place an item at the specified position."""
        self._packer.place_rect(
            placement.width, placement.height, placement.x, placement.y,
        )
        self._placed.append((item, placement))
        top = placement.y + placement.height
        if top > self._current_height:
            self._current_height = top

    @property
    def current_height(self) -> int:
        return self._current_height

    @property
    def utilization(self) -> float:
        total_item_area = sum(p.width * p.height for _, p in self._placed)
        used_area = self._strip_width * self._current_height
        return total_item_area / used_area if used_area > 0 else 0.0

    @property
    def placed_items(self) -> list[tuple[RectangularItem, Placement]]:
        return list(self._placed)

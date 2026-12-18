from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RectangularItem:
    width: int     # In quantized units (pixels)
    height: int    # In quantized units (pixels)
    uid: int = 0   # Unique identifier within episode

    @property
    def area(self) -> int:
        return self.width * self.height

    def rotated(self) -> RectangularItem:
        """Return a 90-degree rotated copy."""
        return RectangularItem(width=self.height, height=self.width, uid=self.uid)

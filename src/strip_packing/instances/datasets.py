"""Helpers for reading item catalogues stored as JSON polygon lists."""
from __future__ import annotations


def _extract_rect_dims(polygon: list[dict]) -> tuple[float, float]:
    """Extract width and height from a polygon vertex list.

    Polygons are axis-aligned rectangles starting at the origin, so the
    dimensions are simply the max x and max y coordinates.
    """
    xs = [v["x"] for v in polygon]
    ys = [v["y"] for v in polygon]
    return max(xs), max(ys)

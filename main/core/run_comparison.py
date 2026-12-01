"""Conservative comparison primitives for saved Original and inverse runs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class InverseCell:
    row_ordinal: int
    lower_radius_mm: float
    upper_radius_mm: float
    density_per_mm3_per_mm_radius: Optional[float]


def integrate_inverse_diameter_interval(cells: Sequence[InverseCell], lower_mm: float, upper_mm: float) -> Optional[float]:
    """Integrate cell-average radius density over an explicitly bounded diameter interval.

    Return None if any part of the interval is uncovered or unavailable.
    """
    lower = float(lower_mm) / 2
    upper = float(upper_mm) / 2
    if not math.isfinite(lower) or not math.isfinite(upper) or lower < 0 or upper <= lower:
        raise ValueError("diameter bounds must be finite, nonnegative and strictly increasing")
    previous = None
    identities = set()
    for cell in cells:
        start, end = float(cell.lower_radius_mm), float(cell.upper_radius_mm)
        if (not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start
                or previous is not None and start < previous or cell.row_ordinal in identities):
            raise ValueError("inverse grid must have ordered non-overlapping cells and unique row ordinals")
        previous = end
        identities.add(cell.row_ordinal)
        density = cell.density_per_mm3_per_mm_radius
        if density is not None and (not math.isfinite(float(density)) or density < 0):
            raise ValueError("available inverse density must be finite and nonnegative")
    cursor = lower
    contributions = []
    for cell in cells:
        start, end = float(cell.lower_radius_mm), float(cell.upper_radius_mm)
        density = cell.density_per_mm3_per_mm_radius
        left, right = max(start, lower), min(end, upper)
        if right <= left:
            continue
        if left > cursor or density is None:
            return None
        contributions.append(float(density) * (right - left))
        cursor = right
    if cursor < upper:
        return None
    return math.fsum(contributions)


def inverse_radius_density_for_diameter(radius_mm: float, density_per_mm3_per_mm_radius: float, unit_mm: float):
    """Return diameter in the requested unit and density per that diameter unit."""
    radius, density, scale = float(radius_mm), float(density_per_mm3_per_mm_radius), float(unit_mm)
    if not all(math.isfinite(value) for value in (radius, density, scale)) or radius < 0 or density < 0 or scale <= 0:
        raise ValueError("radius and density must be nonnegative and unit scale must be positive")
    return 2 * radius / scale, density * scale / 2

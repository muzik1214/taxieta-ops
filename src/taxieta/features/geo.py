"""Vectorised geo helpers."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_MI = 3958.8


def haversine_mi(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Great-circle distance in miles. Works on arrays of any (broadcastable) shape.

    One NumPy expression over the whole column: ~100x faster than a Python loop
    or `DataFrame.apply` on millions of rows.
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(a, dtype=np.float64)) for a in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

"""3-D Zarr CT chunk-parentage split-leakage helper.

Adapted from ``vesuvius-hunt-skill/kit/mesh/adjacent.py`` to follow
spiralcheck's ``QuadSurface`` validity semantics (``INVALID = -1.0`` on all
three coordinates and non-finite points are excluded; finite coordinates
including zero and negative synthetic scroll coordinates are retained).
"""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from .io_tifxyz import INVALID

DEFAULT_CHUNK_SIZE = 64
_MAX_CHUNK_COORD = float(2**62)


def validate_chunk_size(chunk_size: int) -> int:
    """Validate that ``chunk_size`` is a strict positive integer."""
    if (
        isinstance(chunk_size, (bool, np.bool_))
        or not isinstance(chunk_size, Integral)
        or int(chunk_size) < 1
    ):
        raise ValueError(f"chunk_size must be an int >= 1, got {chunk_size!r}")
    return int(chunk_size)


def _valid_points(zyx: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(zyx)
    if (
        arr.dtype == np.bool_
        or not np.issubdtype(arr.dtype, np.number)
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ValueError(
            f"{name} must contain real numeric (z, y, x) coordinates, got dtype {arr.dtype}"
        )
    arr = arr.astype(np.float64, copy=False)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"{name} must have shape (H, W, 3) or (N, 3) in (z, y, x) order, got {arr.shape}"
        )
    if arr.shape[0] == 0:
        return arr
    valid = np.isfinite(arr).all(axis=1) & np.any(arr != INVALID, axis=1)
    return arr[valid]


def _chunk_set(pts: np.ndarray, chunk_size: int) -> set[tuple[int, int, int]]:
    if len(pts) == 0:
        return set()
    try:
        divisor = float(chunk_size)
    except OverflowError as exc:
        raise ValueError(f"chunk_size {chunk_size!r} is too large for float64 division") from exc
    if not math.isfinite(divisor):
        raise ValueError(f"chunk_size {chunk_size!r} is too large for float64 division")
    floored = np.floor(pts / divisor)
    if not np.all(np.isfinite(floored)) or np.any(np.abs(floored) >= _MAX_CHUNK_COORD):
        raise ValueError("chunk indices exceed int64-safe range")
    keys = np.unique(floored.astype(np.int64), axis=0)
    return {(int(row[0]), int(row[1]), int(row[2])) for row in keys}


def shared_ct_chunk_fraction(
    zyx_a: np.ndarray,
    zyx_b: np.ndarray,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, int | float]:
    """Compute Jaccard, min-overlap fraction, and shared count of CT chunks.

    Points are grouped into axis-aligned ``chunk_size**3`` Zarr chunks via
    ``floor(zyx / chunk_size)``. Non-finite points and the tifxyz sentinel
    ``(-1, -1, -1)`` are ignored. Empty inputs yield zero counts and ``0.0``
    fractions rather than dividing by zero.
    """
    cs = validate_chunk_size(chunk_size)
    pts_a = _valid_points(zyx_a, "zyx_a")
    pts_b = _valid_points(zyx_b, "zyx_b")
    ca = _chunk_set(pts_a, cs)
    cb = _chunk_set(pts_b, cs)
    inter = len(ca & cb)
    union = len(ca | cb)
    denom_min = min(len(ca), len(cb))
    return {
        "chunk_size": cs,
        "chunks_a": len(ca),
        "chunks_b": len(cb),
        "shared_chunks": inter,
        "jaccard": round(inter / max(union, 1), 6),
        "overlap_min_fraction": round(inter / max(denom_min, 1), 6),
    }

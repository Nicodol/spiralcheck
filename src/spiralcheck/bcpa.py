"""Balanced Constraint-Pair Agreement (BCPA), paired bootstrap CI, and relabel invariance.

Pure stdlib + NumPy port of ``cut-and-rejoin/geometry_qa/{bcpa,interval,relabel_invariance}.py``
plus the minimal ``PairConstraint`` / ``CubeConstraints`` dataclasses from ``constraints.py``.

Public entry points:
- ``score_bcpa``: paired-arm reducer computing per-group balanced relative/same
  agreement ``BCPA_G = 0.5 * (A_rel + A_same)`` and ``delta = mean_G(BCPA_G^X - BCPA_G^Y)``
  on the non-abstained intersection, with explicit non-finite and int64-unrepresentable
  (``|w| >= 2**62``) abstention counters.
- ``leg_difference_interval``: two-sided percentile paired group-bootstrap CI over
  sorted per-group differences (``resamples >= 10000``).
- ``measure_relabel_invariance``: instance-ID relabel-invariance audit across
  ``field``, ``label``, and ``constraints`` modes under ``sampled``,
  ``all_transpositions``, or ``remap`` strategies.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import types
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from numbers import Integral
from typing import Any

import numpy as np

KIND_REL = "rel"
KIND_SAME = "same"
EXCLUDED_UMBILICUS = "umbilicus"
EXCLUDED_A1 = "a1_inconsistent"
EXCLUSION_REASONS = (EXCLUDED_UMBILICUS, EXCLUDED_A1)

UNREPRESENTABLE_ABS = float(2**62)

PURPOSE_SYNTHETIC_CONTROL = "synthetic_control"
PURPOSE_SUCCESSOR_TRIAL = "successor_trial"
_PURPOSES = (PURPOSE_SYNTHETIC_CONTROL, PURPOSE_SUCCESSOR_TRIAL)
_MIN_RESAMPLES = 10000
_UNROLLING_ROW = "unrolling_endpoint"
_UNSET_TOKENS = {"", "unset", "tbd", "none", "-", "n/a"}

MODE_FIELD = "field"
MODE_LABEL = "label"
MODE_CONSTRAINTS = "constraints"
MODES = (MODE_FIELD, MODE_LABEL, MODE_CONSTRAINTS)

STRATEGY_SAMPLED = "sampled"
STRATEGY_ALL_TRANSPOSITIONS = "all_transpositions"
STRATEGY_REMAP = "remap"
STRATEGIES = (STRATEGY_SAMPLED, STRATEGY_ALL_TRANSPOSITIONS, STRATEGY_REMAP)

OUTCOME_COMPARED = "compared"
OUTCOME_FAILED = "failed"

_DIGEST_PREFIX = b"relabel-invariance-v1\0"
_METADATA_FIELDS = (
    "admitted",
    "exclusion_reason",
    "counts",
    "shape",
    "cube_id",
    "group_id",
)

__all__ = [
    "EXCLUDED_A1",
    "EXCLUDED_UMBILICUS",
    "EXCLUSION_REASONS",
    "KIND_REL",
    "KIND_SAME",
    "MODES",
    "MODE_CONSTRAINTS",
    "MODE_FIELD",
    "MODE_LABEL",
    "OUTCOME_COMPARED",
    "OUTCOME_FAILED",
    "PURPOSE_SUCCESSOR_TRIAL",
    "PURPOSE_SYNTHETIC_CONTROL",
    "STRATEGIES",
    "STRATEGY_ALL_TRANSPOSITIONS",
    "STRATEGY_REMAP",
    "STRATEGY_SAMPLED",
    "UNREPRESENTABLE_ABS",
    "BcpaPairResult",
    "Comparison",
    "CubeConstraints",
    "LegInterval",
    "LegIntervalRefused",
    "PairConstraint",
    "PermutationRow",
    "RelabelInvarianceResult",
    "all_transpositions",
    "apply_mapping",
    "apply_permutation",
    "compare_outputs",
    "draw_permutations",
    "leg_difference_interval",
    "mapping_digest",
    "measure_relabel_invariance",
    "paired_group_bootstrap_interval",
    "permutation_digest",
    "quantize_half_even",
    "score_bcpa",
]


@dataclass(frozen=True)
class PairConstraint:
    """One ``REL`` or ``SAME`` pair constraint between cube-local ``(z, y, x)`` voxels."""

    kind: str
    p: tuple[int, int, int]
    q: tuple[int, int, int]


@dataclass(frozen=True)
class CubeConstraints:
    """Admitted or excluded constraint set and diagnostic counts for one 3-D cube."""

    cube_id: str
    group_id: str
    shape: tuple[int, int, int]
    admitted: bool
    exclusion_reason: str | None
    constraints: tuple[PairConstraint, ...]
    counts: Mapping[str, int]


@dataclass(frozen=True)
class BcpaPairResult:
    """Paired BCPA difference summary and diagnostics for arms ``(X, Y)``."""

    available: bool
    delta: float | None
    delta_by_group: Mapping[str, float]
    bcpa_by_group_x: Mapping[str, float]
    bcpa_by_group_y: Mapping[str, float]
    n_groups_defined: int
    groups_excluded_missing_class: int
    min_groups: int
    sigma: int
    n_constructed: int
    n_intersection_rel: int
    n_intersection_same: int
    coverage_x: float | None
    coverage_y: float | None
    coverage_intersection: float | None
    only_x_rel: int
    only_y_rel: int
    only_x_same: int
    only_y_same: int
    a_rel_x: float | None
    a_same_x: float | None
    bcpa_x: float | None
    mirror_rate_x: float | None
    a_rel_y: float | None
    a_same_y: float | None
    bcpa_y: float | None
    mirror_rate_y: float | None
    cubes_excluded_by_reason: Mapping[str, int]
    nonfinite_abstained_x: int
    nonfinite_abstained_y: int
    unrepresentable_abstained_x: int
    unrepresentable_abstained_y: int

    def as_dict(self) -> dict[str, Any]:
        """Serialize every field to JSON-ready Python builtins."""
        out: dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            v = getattr(self, name)
            if isinstance(v, Mapping):
                out[name] = {str(k): _plain(x) for k, x in v.items()}
            else:
                out[name] = _plain(v)
        return out


class LegIntervalRefused(ValueError):
    """Raised when ``successor_trial`` doctrine text does not define ``unrolling_endpoint``."""


@dataclass(frozen=True)
class LegInterval:
    """Paired group-bootstrap confidence interval on a ``BcpaPairResult`` difference."""

    available: bool
    lower: float | None
    upper: float | None
    n_groups: int
    member_alpha: float
    resamples: int
    seed: int
    purpose: str

    def as_dict(self) -> dict[str, Any]:
        """Serialize every field to plain Python builtins."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or v is None or isinstance(v, str):
                out[f.name] = v
            elif isinstance(v, int):
                out[f.name] = int(v)
            else:
                out[f.name] = float(v)
        return out


@dataclass(frozen=True)
class Comparison:
    """Comparison of one relabeled run's output against the identity run."""

    n_differing: int
    n_compared: int
    fraction_differing: float | None
    metadata_differences: tuple[str, ...]
    reason: str | None
    order_changed: bool | None = None

    @property
    def identical(self) -> bool:
        return self.reason is None and self.n_differing == 0 and not self.metadata_differences


@dataclass(frozen=True)
class PermutationRow:
    index: int
    permutation_digest: str
    outcome: str
    n_differing: int | None
    n_compared: int | None
    fraction_differing: float | None
    metadata_differences: tuple[str, ...]
    reason: str | None
    invariant: bool
    order_changed: bool | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "permutation_digest": self.permutation_digest,
            "outcome": self.outcome,
            "n_differing": self.n_differing,
            "n_compared": self.n_compared,
            "fraction_differing": self.fraction_differing,
            "metadata_differences": list(self.metadata_differences),
            "reason": self.reason,
            "invariant": self.invariant,
            "order_changed": self.order_changed,
        }


@dataclass(frozen=True)
class RelabelInvarianceResult:
    available: bool
    mode: str
    strategy: str
    background: int
    seed: int | None
    target_ids: tuple[int, ...] | None
    n_permutations_requested: int | None
    n_permutations_run: int | None
    n_ids: int
    rows: tuple[PermutationRow, ...]
    max_fraction_differing: float | None
    invariant: bool | None
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "mode": self.mode,
            "strategy": self.strategy,
            "background": self.background,
            "seed": self.seed,
            "target_ids": None if self.target_ids is None else list(self.target_ids),
            "n_permutations_requested": self.n_permutations_requested,
            "n_permutations_run": self.n_permutations_run,
            "n_ids": self.n_ids,
            "rows": [r.as_dict() for r in self.rows],
            "max_fraction_differing": self.max_fraction_differing,
            "invariant": self.invariant,
            "reasons": list(self.reasons),
        }


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    raise TypeError(f"unexpected result value of type {type(v).__name__}")


def _frozen(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return types.MappingProxyType(dict(d))


def _is_int(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _strict_py_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def _balanced(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else (a + b) / 2.0


def quantize_half_even(w: np.ndarray) -> np.ndarray:
    """Round half-to-even (``np.rint``) and cast finite ``|w| < 2**62`` values to ``int64``."""
    return np.rint(np.asarray(w, dtype=np.float64)).astype(np.int64)


def _check_output(name: str, cube: CubeConstraints, out: Any) -> tuple[np.ndarray, np.ndarray]:
    if not (hasattr(out, "w") and hasattr(out, "mask")):
        raise ValueError(f"{name} output for cube {cube.cube_id!r} has no .w/.mask")
    for field_name, arr in (("w", out.w), ("mask", out.mask)):
        if isinstance(arr, np.ma.MaskedArray):
            raise ValueError(  # noqa: TRY004 - preserve donor ValueError contract
                f"arm {name} output for cube {cube.cube_id!r}: {field_name} is a numpy "
                "MaskedArray; pass a plain array and put abstentions in mask"
            )
    w = np.asarray(out.w)
    if w.dtype.kind != "f":
        raise ValueError(
            f"arm {name} output for cube {cube.cube_id!r}: w must be a real floating array, "
            f"got dtype {w.dtype}"
        )
    w = w.astype(np.float64, copy=False)
    mask = np.asarray(out.mask)
    if mask.dtype != np.bool_:
        raise ValueError(
            f"{name} output for cube {cube.cube_id!r}: mask must be boolean, got {mask.dtype}"
        )
    if tuple(w.shape) != tuple(cube.shape) or tuple(mask.shape) != tuple(cube.shape):
        raise ValueError(
            f"{name} output for cube {cube.cube_id!r}: w {w.shape} / mask {mask.shape} "
            f"!= cube shape {tuple(cube.shape)}"
        )
    return w, mask


def _check_point(cube: CubeConstraints, p: tuple[int, int, int]) -> None:
    if len(p) != len(cube.shape) or not all(0 <= c < s for c, s in zip(p, cube.shape, strict=True)):
        raise ValueError(
            f"cube {cube.cube_id!r}: constraint point {p} outside shape {tuple(cube.shape)}"
        )


def score_bcpa(
    cubes: Iterable[CubeConstraints],
    outputs_x: Mapping[str, Any],
    outputs_y: Mapping[str, Any],
    *,
    sigma: int = 1,
    min_groups: int = 2,
) -> BcpaPairResult:
    """Score paired arms ``(X, Y)`` against ``CubeConstraints`` with winding sign ``sigma``.

    Each entry of ``outputs_x`` / ``outputs_y`` must expose plain array
    attributes ``.w`` (real floating) and ``.mask`` (boolean abstention mask)
    matching ``cube.shape``.
    """
    if not _is_int(sigma) or int(sigma) not in (1, -1):
        raise ValueError(f"sigma must be the int +1 or -1, got {sigma!r}")
    if not _is_int(min_groups) or int(min_groups) < 2:
        raise ValueError(f"min_groups must be an int >= 2, got {min_groups!r}")
    sigma_int = int(sigma)
    min_groups_int = int(min_groups)
    cubes_tup = tuple(cubes)

    seen: set[str] = set()
    for c in cubes_tup:
        if not isinstance(c, CubeConstraints):
            raise ValueError(  # noqa: TRY004 - preserve donor ValueError contract
                f"cubes must hold CubeConstraints, got {type(c).__name__}"
            )
        if c.cube_id in seen:
            raise ValueError(f"duplicate cube_id {c.cube_id!r}")
        if not isinstance(c.constraints, tuple):
            raise ValueError(  # noqa: TRY004 - preserve donor ValueError contract
                f"cube {c.cube_id!r}: constraints must be a tuple, got {type(c.constraints).__name__}"
            )
        seen.add(c.cube_id)

    excluded_by_reason = {r: 0 for r in EXCLUSION_REASONS}
    per_group: dict[str, list[int]] = {}
    n_constructed = 0
    own_x = own_y = 0
    inter = {KIND_REL: 0, KIND_SAME: 0}
    only = {
        ("x", KIND_REL): 0,
        ("y", KIND_REL): 0,
        ("x", KIND_SAME): 0,
        ("y", KIND_SAME): 0,
    }
    sat = {
        ("x", KIND_REL): 0,
        ("y", KIND_REL): 0,
        ("x", KIND_SAME): 0,
        ("y", KIND_SAME): 0,
    }
    mirrored = {"x": 0, "y": 0}
    nonfinite = {"x": 0, "y": 0}
    unrepresentable = {"x": 0, "y": 0}

    for cube in cubes_tup:
        if not cube.admitted:
            reason_key = str(cube.exclusion_reason)
            excluded_by_reason[reason_key] = excluded_by_reason.get(reason_key, 0) + 1
            continue
        for name, mapping in (("X", outputs_x), ("Y", outputs_y)):
            if cube.cube_id not in mapping:
                raise ValueError(f"admitted cube {cube.cube_id!r} has no arm {name} output")
        wx, mx = _check_output("X", cube, outputs_x[cube.cube_id])
        wy, my = _check_output("Y", cube, outputs_y[cube.cube_id])
        g = per_group.setdefault(cube.group_id, [0, 0, 0, 0, 0, 0])

        for con in cube.constraints:
            if con.kind not in (KIND_REL, KIND_SAME):
                raise ValueError(
                    f"cube {cube.cube_id!r}: unknown constraint kind {con.kind!r}"
                )
            _check_point(cube, con.p)
            _check_point(cube, con.q)
            n_constructed += 1
            state: dict[str, int | None] = {}
            for arm, w, m in (("x", wx, mx), ("y", wy, my)):
                masked = bool(m[con.p] or m[con.q])
                vp, vq = float(w[con.p]), float(w[con.q])
                finite = np.isfinite(vp) and np.isfinite(vq)
                if masked:
                    state[arm] = None
                elif not finite:
                    nonfinite[arm] += 1
                    state[arm] = None
                elif abs(vp) >= UNREPRESENTABLE_ABS or abs(vq) >= UNREPRESENTABLE_ABS:
                    unrepresentable[arm] += 1
                    state[arm] = None
                else:
                    qp, qq = quantize_half_even(np.array([vp, vq]))
                    state[arm] = int(qq) - int(qp)
            dx, dy = state["x"], state["y"]
            if dx is not None:
                own_x += 1
            if dy is not None:
                own_y += 1
            if dx is not None and dy is None:
                only[("x", con.kind)] += 1
            if dy is not None and dx is None:
                only[("y", con.kind)] += 1
            if dx is None or dy is None:
                continue
            inter[con.kind] += 1
            if con.kind == KIND_REL:
                g[0] += 1
                for arm, d, idx in (("x", dx, 2), ("y", dy, 4)):
                    if d == sigma_int:
                        sat[(arm, KIND_REL)] += 1
                        g[idx] += 1
                    elif d == -sigma_int:
                        mirrored[arm] += 1
            else:
                g[1] += 1
                for arm, d, idx in (("x", dx, 3), ("y", dy, 5)):
                    if d == 0:
                        sat[(arm, KIND_SAME)] += 1
                        g[idx] += 1

    delta_by_group: dict[str, float] = {}
    bx: dict[str, float] = {}
    by: dict[str, float] = {}
    missing = 0
    for gid in sorted(per_group):
        n_rel, n_same, srx, ssx, sry, ssy = per_group[gid]
        if n_rel == 0 or n_same == 0:
            missing += 1
            continue
        bx[gid] = (srx / n_rel + ssx / n_same) / 2.0
        by[gid] = (sry / n_rel + ssy / n_same) / 2.0
        delta_by_group[gid] = bx[gid] - by[gid]

    n_def = len(delta_by_group)
    available = n_def >= min_groups_int
    delta = (sum(delta_by_group.values()) / n_def) if available else None

    n_ir, n_is = inter[KIND_REL], inter[KIND_SAME]
    a_rel_x, a_same_x = _ratio(sat[("x", KIND_REL)], n_ir), _ratio(sat[("x", KIND_SAME)], n_is)
    a_rel_y, a_same_y = _ratio(sat[("y", KIND_REL)], n_ir), _ratio(sat[("y", KIND_SAME)], n_is)

    return BcpaPairResult(
        available=available,
        delta=delta,
        delta_by_group=_frozen(delta_by_group),
        bcpa_by_group_x=_frozen(bx),
        bcpa_by_group_y=_frozen(by),
        n_groups_defined=n_def,
        groups_excluded_missing_class=missing,
        min_groups=min_groups_int,
        sigma=sigma_int,
        n_constructed=n_constructed,
        n_intersection_rel=n_ir,
        n_intersection_same=n_is,
        coverage_x=_ratio(own_x, n_constructed),
        coverage_y=_ratio(own_y, n_constructed),
        coverage_intersection=_ratio(n_ir + n_is, n_constructed),
        only_x_rel=only[("x", KIND_REL)],
        only_y_rel=only[("y", KIND_REL)],
        only_x_same=only[("x", KIND_SAME)],
        only_y_same=only[("y", KIND_SAME)],
        a_rel_x=a_rel_x,
        a_same_x=a_same_x,
        bcpa_x=_balanced(a_rel_x, a_same_x),
        mirror_rate_x=_ratio(mirrored["x"], n_ir),
        a_rel_y=a_rel_y,
        a_same_y=a_same_y,
        bcpa_y=_balanced(a_rel_y, a_same_y),
        mirror_rate_y=_ratio(mirrored["y"], n_ir),
        cubes_excluded_by_reason=_frozen(excluded_by_reason),
        nonfinite_abstained_x=nonfinite["x"],
        nonfinite_abstained_y=nonfinite["y"],
        unrepresentable_abstained_x=unrepresentable["x"],
        unrepresentable_abstained_y=unrepresentable["y"],
    )


def paired_group_bootstrap_interval(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
    resamples: int = _MIN_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute percentile bootstrap bounds over group-level paired differences ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("values must be a non-empty 1-D sequence of finite floats")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not (0.0 < float(alpha) < 1.0)
        or not math.isfinite(float(alpha))
    ):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not _strict_py_int(resamples) or resamples < 1:
        raise ValueError(f"resamples must be an int >= 1, got {resamples!r}")
    if not _strict_py_int(seed) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    means = arr[idx].mean(axis=1)
    q_lo = float(alpha) / 2.0 if two_sided else float(alpha)
    q_hi = 1.0 - q_lo
    lo, hi = np.quantile(means, [q_lo, q_hi])
    return float(lo), float(hi)


def _check_unrolling_doctrine(doctrine_text: str) -> bool:
    """Parse Markdown pipe-table rows for a defined ``unrolling_endpoint`` entry."""
    rows = []
    for line in doctrine_text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [c.strip().strip("`").strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        if all(set(c) <= {"-", ":"} and len(c) > 0 for c in cells):
            continue
        rows.append(cells)

    if not rows:
        raise LegIntervalRefused(
            f"registry row {_UNROLLING_ROW!r} could not be observed: no Markdown table found"
        )

    for cells in rows:
        if cells[0] == _UNROLLING_ROW:
            definition = cells[1].strip()
            return definition.lower() not in _UNSET_TOKENS

    raise LegIntervalRefused(
        f"registry row {_UNROLLING_ROW!r} is absent from supplied doctrine table"
    )


def leg_difference_interval(
    result: BcpaPairResult,
    *,
    member_alpha: float = 0.05,
    resamples: int = _MIN_RESAMPLES,
    seed: int = 0,
    purpose: str = PURPOSE_SYNTHETIC_CONTROL,
    doctrine_text: str | None = None,
) -> LegInterval:
    """Compute a two-sided paired group-bootstrap interval on ``result``'s BCPA difference."""
    if not isinstance(result, BcpaPairResult):
        raise TypeError(f"result must be a BcpaPairResult, got {type(result).__name__}")
    if not (
        isinstance(member_alpha, (int, float))
        and not isinstance(member_alpha, bool)
        and 0.0 < member_alpha < 1.0
        and math.isfinite(member_alpha)
    ):
        raise ValueError(
            f"member_alpha must be a finite number in (0, 1), got {member_alpha!r}"
        )
    if not _strict_py_int(resamples) or resamples < _MIN_RESAMPLES:
        raise ValueError(f"resamples must be an int >= {_MIN_RESAMPLES}, got {resamples!r}")
    if not _strict_py_int(seed) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if type(purpose) is not str or purpose not in _PURPOSES:
        raise ValueError(f"purpose must be one of {_PURPOSES} as a plain str, got {purpose!r}")

    if purpose == PURPOSE_SYNTHETIC_CONTROL:
        if doctrine_text is not None:
            raise ValueError("doctrine_text must be None for purpose 'synthetic_control'")
    else:
        if not isinstance(doctrine_text, str):
            raise ValueError("doctrine_text must be a str for purpose 'successor_trial'")
        if not _check_unrolling_doctrine(doctrine_text):
            raise LegIntervalRefused(
                f"registry row {_UNROLLING_ROW!r} in supplied doctrine text is not defined"
            )

    common = {
        "n_groups": result.n_groups_defined,
        "member_alpha": float(member_alpha),
        "resamples": resamples,
        "seed": seed,
        "purpose": purpose,
    }
    if not result.available:
        return LegInterval(available=False, lower=None, upper=None, **common)

    values = [result.delta_by_group[k] for k in sorted(result.delta_by_group)]
    lower, upper = paired_group_bootstrap_interval(
        values,
        alpha=float(member_alpha),
        two_sided=True,
        resamples=resamples,
        seed=seed,
    )
    return LegInterval(available=True, lower=lower, upper=upper, **common)


def _validate_labels(labels: Any) -> np.ndarray:
    if not isinstance(labels, np.ndarray):
        raise ValueError(  # noqa: TRY004 - preserve donor ValueError contract
            f"labels must be a numpy array, got {type(labels).__name__}"
        )
    if labels.ndim < 1:
        raise ValueError("labels must have ndim >= 1")
    if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels must have a non-boolean integer dtype, got {labels.dtype}")
    if (
        labels.size
        and np.issubdtype(labels.dtype, np.unsignedinteger)
        and int(labels.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError("labels must hold no id above the int64 maximum")
    return labels


def _validate_map(ids: Any, mapped: Any, *, permutation: bool) -> tuple[np.ndarray, np.ndarray]:
    ids_arr = np.asarray(ids)
    mapped_arr = np.asarray(mapped)
    if (
        ids_arr.ndim != 1
        or mapped_arr.shape != ids_arr.shape
        or not np.issubdtype(ids_arr.dtype, np.integer)
        or not np.issubdtype(mapped_arr.dtype, np.integer)
        or ids_arr.dtype == np.bool_
        or mapped_arr.dtype == np.bool_
    ):
        raise ValueError("ids and the mapped ids must be 1-D integer arrays of one length")
    for name, values in (("ids", ids_arr), ("mapped ids", mapped_arr)):
        if (
            values.size
            and np.issubdtype(values.dtype, np.unsignedinteger)
            and int(values.max()) > int(np.iinfo(np.int64).max)
        ):
            raise ValueError(f"{name} must hold no id above the int64 maximum")
    ids_i64 = ids_arr.astype(np.int64)
    mapped_i64 = mapped_arr.astype(np.int64)
    if ids_i64.size > 1 and not np.all(ids_i64[1:] > ids_i64[:-1]):
        raise ValueError("ids must be strictly ascending")
    if permutation:
        if not np.array_equal(np.sort(mapped_i64), ids_i64):
            raise ValueError("permuted must be a permutation of ids")
    elif np.unique(mapped_i64).size != mapped_i64.size:
        raise ValueError("the mapped ids must be distinct")
    return ids_i64, mapped_i64


def draw_permutations(ids: Any, *, seed: int, n_permutations: int) -> tuple[np.ndarray, ...]:
    """Draw ``n_permutations`` seeded non-identity permutations of strictly ascending ``ids``."""
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    if not _is_int(n_permutations) or int(n_permutations) < 1:
        raise ValueError(f"n_permutations must be an int >= 1, got {n_permutations!r}")
    ids_arr, _ = _validate_map(ids, ids, permutation=True)
    if ids_arr.size < 2:
        raise ValueError("ids must hold at least 2 values to have a non-identity permutation")
    rng = np.random.default_rng(int(seed))
    identity = np.arange(ids_arr.size)
    out = []
    for _ in range(int(n_permutations)):
        draw = rng.permutation(ids_arr.size)
        while np.array_equal(draw, identity):
            draw = rng.permutation(ids_arr.size)
        out.append(ids_arr[draw])
    return tuple(out)


def all_transpositions(ids: Any) -> tuple[np.ndarray, ...]:
    """Return every 2-element transposition of strictly ascending ``ids`` in ``(i, j)`` order."""
    ids_arr, _ = _validate_map(ids, ids, permutation=True)
    out = []
    for i in range(ids_arr.size):
        for j in range(i + 1, ids_arr.size):
            p = ids_arr.copy()
            p[i], p[j] = ids_arr[j], ids_arr[i]
            out.append(p)
    return tuple(out)


def mapping_digest(ids: Any, mapped: Any) -> str:
    """Compute SHA-256 hex digest of ``relabel-invariance-v1`` over ``(ids, mapped)``."""
    ids_arr, mapped_arr = _validate_map(ids, mapped, permutation=False)
    h = hashlib.sha256()
    h.update(_DIGEST_PREFIX)
    h.update(ids_arr.astype("<i8").tobytes())
    h.update(mapped_arr.astype("<i8").tobytes())
    return h.hexdigest()


def permutation_digest(ids: Any, permuted: Any) -> str:
    """Compute ``mapping_digest`` after verifying ``permuted`` is a permutation of ``ids``."""
    _validate_map(ids, permuted, permutation=True)
    return mapping_digest(ids, permuted)


def apply_mapping(labels: Any, ids: Any, mapped: Any, *, background: int) -> np.ndarray:
    """Return a copy of ``labels`` mapping ``ids[i] -> mapped[i]`` preserving ``background``."""
    labels_arr = _validate_labels(labels)
    ids_arr, mapped_arr = _validate_map(ids, mapped, permutation=False)
    if not _is_int(background):
        raise ValueError(f"background must be an int, got {background!r}")
    bg_int = int(background)
    if np.any(ids_arr == bg_int) or np.any(mapped_arr == bg_int):
        raise ValueError(
            f"background id {background} must not be one of the ids or the mapped ids"
        )
    info = np.iinfo(labels_arr.dtype)
    if mapped_arr.size and (
        int(mapped_arr.min()) < int(info.min) or int(mapped_arr.max()) > int(info.max)
    ):
        raise ValueError(
            f"the mapped ids must be representable in the labels dtype {labels_arr.dtype}"
        )
    out = np.array(labels_arr, copy=True)
    if ids_arr.size == 0:
        return out
    flat = labels_arr.reshape(-1).astype(np.int64)
    pos = np.minimum(np.searchsorted(ids_arr, flat), ids_arr.size - 1)
    hit = (ids_arr[pos] == flat) & (flat != bg_int)
    out.flat[hit] = mapped_arr[pos[hit]].astype(labels_arr.dtype)
    return out


def apply_permutation(labels: Any, ids: Any, permuted: Any, *, background: int) -> np.ndarray:
    """Apply ``apply_mapping`` after verifying ``permuted`` is a permutation of ``ids``."""
    _validate_map(ids, permuted, permutation=True)
    return apply_mapping(labels, ids, permuted, background=background)


def _map_back(values: np.ndarray, ids: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1).astype(np.int64)
    order = np.argsort(mapped)
    sorted_mapped = mapped[order]
    pos = np.minimum(np.searchsorted(sorted_mapped, flat), sorted_mapped.size - 1)
    hit = sorted_mapped[pos] == flat
    back = flat.copy()
    back[hit] = ids[order[pos[hit]]]
    return back.reshape(values.shape)


def _plain_array(x: Any) -> bool:
    return isinstance(x, np.ndarray) and not isinstance(x, np.ma.MaskedArray)


def _field_ok(x: Any) -> bool:
    return _plain_array(x) and (
        x.dtype == np.bool_
        or np.issubdtype(x.dtype, np.integer)
        or np.issubdtype(x.dtype, np.floating)
    )


def _label_ok(x: Any) -> bool:
    if not (_plain_array(x) and x.dtype != np.bool_ and np.issubdtype(x.dtype, np.integer)):
        return False
    return not (
        x.size
        and np.issubdtype(x.dtype, np.unsignedinteger)
        and int(x.max()) > int(np.iinfo(np.int64).max)
    )


def _reference_problem(reference: Any, mode: str) -> str | None:
    if mode == MODE_FIELD and not _field_ok(reference):
        return (
            "identity output is not a plain numpy array of bool, integer or floating dtype "
            "(a MaskedArray is refused)"
        )
    if mode == MODE_LABEL and not _label_ok(reference):
        return (
            "identity output is not a plain numpy array of integer dtype holding "
            "int64-representable ids (a MaskedArray is refused)"
        )
    if mode == MODE_CONSTRAINTS and not isinstance(reference, CubeConstraints):
        return "identity output is not a CubeConstraints"
    return None


def _everything(n: int, reason: str) -> Comparison:
    return Comparison(
        n_differing=n,
        n_compared=n,
        fraction_differing=1.0,
        metadata_differences=(),
        reason=reason,
    )


def _fraction(n_diff: int, n_total: int) -> float | None:
    return None if n_total == 0 else n_diff / n_total


def _compare_arrays(
    ref: np.ndarray,
    cand: Any,
    back_map: tuple[np.ndarray, np.ndarray] | None,
    mode: str,
) -> Comparison:
    ok = _field_ok(cand) if mode == MODE_FIELD else _label_ok(cand)
    if not ok:
        n = max(int(ref.size), int(cand.size) if isinstance(cand, np.ndarray) else 0)
        return _everything(
            n,
            f"candidate output type disagrees with the identity run's ({type(cand).__name__})",
        )
    if cand.shape != ref.shape or cand.dtype != ref.dtype:
        n = max(int(ref.size), int(cand.size))
        return _everything(
            n,
            f"candidate shape/dtype {cand.shape}/{cand.dtype} disagrees with the identity "
            f"run's {ref.shape}/{ref.dtype}",
        )
    if mode == MODE_LABEL:
        assert back_map is not None
        ids, mapped = back_map
        equal = _map_back(cand, ids, mapped) == ref.astype(np.int64)
    else:
        equal = ref == cand
        if np.issubdtype(ref.dtype, np.floating):
            equal = equal | (np.isnan(ref) & np.isnan(cand))
    n_total = int(ref.size)
    n_diff = n_total - int(np.count_nonzero(equal))
    return Comparison(
        n_differing=n_diff,
        n_compared=n_total,
        fraction_differing=_fraction(n_diff, n_total),
        metadata_differences=(),
        reason=None,
    )


def _multiset(cc: CubeConstraints) -> Counter[tuple[str, tuple[int, int, int], tuple[int, int, int]]]:
    return Counter((c.kind, c.p, c.q) for c in cc.constraints)


def _compare_constraints(ref: CubeConstraints, cand: Any) -> Comparison:
    a = _multiset(ref)
    if not isinstance(cand, CubeConstraints):
        return _everything(
            sum(a.values()),
            f"candidate output is not a CubeConstraints ({type(cand).__name__})",
        )
    b = _multiset(cand)
    n_diff = sum(((a - b) + (b - a)).values())
    n_union = sum((a | b).values())
    meta = []
    for name in _METADATA_FIELDS:
        x, y = getattr(ref, name), getattr(cand, name)
        if name == "counts":
            x, y = dict(x), dict(y)
        if x != y:
            meta.append(name)
    order_changed = (tuple(ref.constraints) != tuple(cand.constraints)) if n_diff == 0 else None
    return Comparison(
        n_differing=n_diff,
        n_compared=n_union,
        fraction_differing=_fraction(n_diff, n_union),
        metadata_differences=tuple(meta),
        reason=None,
        order_changed=order_changed,
    )


def compare_outputs(
    reference: Any,
    candidate: Any,
    *,
    mode: str,
    back_map: tuple[Any, Any] | None = None,
) -> Comparison:
    """Compare ``candidate`` output with ``reference`` output under ``mode``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    checked_back_map: tuple[np.ndarray, np.ndarray] | None = None
    if mode == MODE_LABEL:
        if back_map is None:
            raise ValueError("back_map (ids, mapped) is required in label mode")
        checked_back_map = _validate_map(*back_map, permutation=False)
    elif back_map is not None:
        raise ValueError(f"back_map must be None in {mode} mode")
    problem = _reference_problem(reference, mode)
    if problem is not None:
        raise ValueError(problem)
    if mode == MODE_CONSTRAINTS:
        return _compare_constraints(reference, candidate)
    return _compare_arrays(reference, candidate, checked_back_map, mode)


def _snapshot_output(out: Any) -> Any:
    if isinstance(out, np.ma.MaskedArray):
        return out.copy()
    if isinstance(out, np.ndarray):
        return np.array(out, copy=True)
    if isinstance(out, CubeConstraints):
        return dataclasses.replace(
            out,
            constraints=tuple(out.constraints),
            counts=types.MappingProxyType(dict(out.counts)),
        )
    return out


def _call(
    f: Callable[..., Any],
    x: np.ndarray,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, str | None]:
    handed = np.array(x, copy=True)
    before = handed.copy()
    try:
        out = f(handed, *copy.deepcopy(args), **copy.deepcopy(kwargs))
    except Exception as exc:  # noqa: BLE001 - captured as failure row
        return None, f"f raised {type(exc).__name__}: {exc}"
    if (
        handed.shape != before.shape
        or handed.dtype != before.dtype
        or not np.array_equal(handed, before)
    ):
        return None, "f mutated its labels input in place"
    try:
        return _snapshot_output(out), None
    except Exception as exc:  # noqa: BLE001 - captured as failure row
        return None, f"the output could not be snapshotted ({type(exc).__name__}: {exc})"


def _validate_strategy(
    strategy: str,
    seed: int | None,
    n_permutations: int | None,
    target_ids: Any,
) -> None:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if strategy == STRATEGY_SAMPLED:
        if not _is_int(seed) or int(seed) < 0:
            raise ValueError(f"seed must be an int >= 0 for the sampled strategy, got {seed!r}")
        if not _is_int(n_permutations) or int(n_permutations) < 1:
            raise ValueError(
                f"n_permutations must be an int >= 1 for the sampled strategy, got {n_permutations!r}"
            )
    else:
        if seed is not None:
            raise ValueError(f"seed must be None for the {strategy} strategy, got {seed!r}")
        if n_permutations is not None:
            raise ValueError(
                f"n_permutations must be None for the {strategy} strategy, got {n_permutations!r}"
            )
    if strategy == STRATEGY_REMAP:
        if target_ids is None:
            raise ValueError("target_ids is required for the remap strategy")
    elif target_ids is not None:
        raise ValueError(f"target_ids must be None for the {strategy} strategy")


def _validate_target(target_ids: Any, ids: np.ndarray, background: int, dtype: Any) -> np.ndarray:
    try:
        t = np.asarray(target_ids)
    except (TypeError, ValueError):
        raise ValueError(f"target_ids must be a sequence of ints, got {target_ids!r}") from None
    if t.ndim != 1 or not (np.issubdtype(t.dtype, np.integer) and t.dtype != np.bool_):
        raise ValueError(f"target_ids must be a 1-D sequence of ints, got {target_ids!r}")
    if (
        t.size
        and np.issubdtype(t.dtype, np.unsignedinteger)
        and int(t.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError("target_ids must hold no id above the int64 maximum")
    t = t.astype(np.int64)
    if t.size != ids.size:
        raise ValueError(
            f"target_ids must hold {ids.size} values (one per present id), got {t.size}"
        )
    if t.size > 1 and not np.all(t[1:] > t[:-1]):
        raise ValueError("target_ids must be strictly ascending")
    if np.array_equal(t, ids):
        raise ValueError("target_ids must differ from the present id set")
    if np.any(t == background):
        raise ValueError(f"target_ids must not contain the background id {background}")
    info = np.iinfo(dtype)
    if t.size and (int(t.min()) < int(info.min) or int(t.max()) > int(info.max)):
        raise ValueError(f"target_ids must be representable in the labels dtype {dtype}")
    return t


def measure_relabel_invariance(
    f: Callable[..., Any],
    labels: np.ndarray,
    *,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    background: int = 0,
    seed: int | None = None,
    n_permutations: int | None = None,
    mode: str = MODE_FIELD,
    strategy: str = STRATEGY_ALL_TRANSPOSITIONS,
    target_ids: Any = None,
) -> RelabelInvarianceResult:
    """Measure invariance of ``f(labels, *args, **kwargs)`` across relabelings."""
    if not callable(f):
        raise ValueError("f must be callable")  # noqa: TRY004 - preserve donor ValueError contract
    labels_arr = _validate_labels(labels)
    if not _is_int(background):
        raise ValueError(f"background must be an int, got {background!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    _validate_strategy(strategy, seed, n_permutations, target_ids)
    if not isinstance(args, tuple):
        raise ValueError("args must be a tuple")  # noqa: TRY004 - preserve donor ValueError contract
    if kwargs is None:
        kwargs_dict: dict[str, Any] = {}
    elif not isinstance(kwargs, Mapping):
        raise ValueError("kwargs must be a mapping or None")
    else:
        kwargs_dict = dict(kwargs)

    bg_int = int(background)
    seed_int = None if seed is None else int(seed)
    n_perm_int = None if n_permutations is None else int(n_permutations)

    snapshot = np.array(labels_arr, copy=True)
    flat = snapshot.reshape(-1).astype(np.int64)
    if not np.any(flat == bg_int):
        raise ValueError(f"background id {bg_int} is absent from labels")
    ids = np.unique(flat[flat != bg_int])
    target = None
    if strategy == STRATEGY_REMAP:
        target = _validate_target(target_ids, ids, bg_int, labels_arr.dtype)

    def make_result(**kw: Any) -> RelabelInvarianceResult:
        return RelabelInvarianceResult(
            mode=mode,
            strategy=strategy,
            background=bg_int,
            seed=seed_int,
            target_ids=None if target is None else tuple(int(v) for v in target),
            n_permutations_requested=n_perm_int,
            n_ids=int(ids.size),
            **kw,
        )

    if ids.size < 2:
        return make_result(
            available=False,
            n_permutations_run=None,
            rows=(),
            max_fraction_differing=None,
            invariant=None,
            reasons=(
                f"fewer than 2 non-background ids (n={ids.size}): no non-identity relabelling",
            ),
        )

    if strategy == STRATEGY_SAMPLED:
        assert seed_int is not None and n_perm_int is not None
        maps = list(draw_permutations(ids, seed=seed_int, n_permutations=n_perm_int))
    elif strategy == STRATEGY_ALL_TRANSPOSITIONS:
        maps = list(all_transpositions(ids))
    else:
        assert target is not None
        maps = [target]

    digests = [mapping_digest(ids, m) for m in maps]
    reasons: list[str] = []

    def check_caller() -> None:
        if not (labels_arr.shape == snapshot.shape and np.array_equal(labels_arr, snapshot)):
            msg = (
                "the caller's labels array changed during the measurement "
                "(f reached it by another reference)"
            )
            if msg not in reasons:
                reasons.append(msg)

    def failed(i: int, why: str) -> PermutationRow:
        return PermutationRow(
            index=i,
            permutation_digest=digests[i],
            outcome=OUTCOME_FAILED,
            n_differing=None,
            n_compared=None,
            fraction_differing=None,
            metadata_differences=(),
            reason=f"relabelling {i} ({digests[i]}): {why}",
            invariant=False,
            order_changed=None,
        )

    reference, why = _call(f, snapshot, args, kwargs_dict)
    check_caller()
    if why is None:
        why = _reference_problem(reference, mode)
    if why is not None:
        rows = tuple(
            failed(i, f"no reference, identity run failed: {why}") for i in range(len(maps))
        )
        return make_result(
            available=True,
            n_permutations_run=0,
            rows=rows,
            max_fraction_differing=None,
            invariant=False,
            reasons=(*reasons, f"identity run failed: {why}"),
        )

    rows_list = []
    for i, mapped in enumerate(maps):
        relabelled = apply_mapping(snapshot, ids, mapped, background=bg_int)
        out, why = _call(f, relabelled, args, kwargs_dict)
        check_caller()
        if why is not None:
            rows_list.append(failed(i, why))
            continue
        cmp = compare_outputs(
            reference,
            out,
            mode=mode,
            back_map=(ids, mapped) if mode == MODE_LABEL else None,
        )
        rows_list.append(
            PermutationRow(
                index=i,
                permutation_digest=digests[i],
                outcome=OUTCOME_COMPARED,
                n_differing=cmp.n_differing,
                n_compared=cmp.n_compared,
                fraction_differing=cmp.fraction_differing,
                metadata_differences=cmp.metadata_differences,
                reason=cmp.reason,
                invariant=cmp.identical,
                order_changed=cmp.order_changed,
            )
        )
    fractions = [r.fraction_differing for r in rows_list if r.fraction_differing is not None]
    invariant = all(r.invariant for r in rows_list) and not reasons
    return make_result(
        available=True,
        n_permutations_run=len(maps),
        rows=tuple(rows_list),
        max_fraction_differing=max(fractions) if fractions else None,
        invariant=invariant,
        reasons=tuple(reasons),
    )

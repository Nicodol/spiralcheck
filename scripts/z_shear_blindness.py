"""What a fit's rows are for, and why nothing in this suite can grade them.

A fit produces two things: where the papyrus sheet sits in the scanned volume,
and how to unroll it flat. This suite grades the first thoroughly. The second
is the grid itself — rows along the sheet, columns around the spiral — and the
flattened image it defines is what ink detection runs on and what a
papyrologist reads.

Every accuracy metric here is computed from the *point set* of the fitted
surfaces. Surface distance is a nearest-point query
(``metrics.score_patch``), so it measures only the component of error normal
to the surface: slide a surface within itself and every held-out point keeps
its distance. The continuous winding coordinate is
``u = wid + (column + 0.5) / n_columns`` (``metrics.WindingFamilySoup``), a
function of the column index alone. Winding agreement compares integer winding
ids against a rounded annotation delta, so it resolves whole windings. Normal
agreement compares normals, and the intrinsic checks are radial and azimuthal.
The fitted grid's **row** index never enters any of them as a value: it enters
only as adjacency, deciding which vertices are stitched into a quad.

So a fit whose surface sits in exactly the right place, but whose rows are
assigned to the wrong positions along the sheet, scores identically to a
correct fit — while the image it flattens to is sheared, and a line of text
crossing the shear is cut in two.

Two controls with known answers, run on real fitted surfaces:

**A. The evidence displaced along the scroll axis.** The direct analogue of
``scripts/pitch_blindness.py``, which displaces the same evidence *radially*
by multiples of the run's own pitch and watches the winding channel follow it
exactly. Here the same magnitudes are applied along z instead.

This one was written expecting nothing to move, and on PHerc. Paris 4 that
expectation does not survive, which is why it is reported rather than dropped.
Only the winding channel is blind: it does not budge, while distance p50
roughly doubles and sheet consistency falls by about a quarter under two
pitches. A real fitted sheet undulates along z, so translating evidence along
the scroll axis is *not* a slide within the surface, and this experiment
cannot stand in for one. It bounds the winding channel and nothing else;
**B** is the experiment that moves the chart without moving the surface. On an
ideal synthetic scroll, whose sheets do not undulate, every channel does stay
put — so the script reports which of the two it measured rather than asserting
either.

Like ``pitch_blindness.py``, and unlike ``scripts/planted_defects_real.py``,
this moves the **evidence** and not the fit. It measures what the instrument
can resolve. It says nothing about whether any real fitter lands there.

**B. The fitted surfaces re-indexed, with every coordinate left alone.** Each
winding's grid content is re-indexed by a whole number of rows inside its own
invalid margin: not one coordinate changes, the valid vertex count does not
change, the triangulation does not change, and each winding's flattened strip
comes out offset from its neighbours' by that many rows. Here the prediction
is not "barely moves" but **byte-identical**, because no metric reads the row
index. A second pass shears the rows *within* each winding, which a pure
re-indexing cannot do: that one has to move vertices, so it is invisible only
up to an interpolation error this script measures rather than assumes.

    uv run python scripts/z_shear_blindness.py <meshes_dir> <heldout_dir> \\
        --umbilicus <umbilicus.json> --z-range 10600,10900

Nine scorings of a real winding family, so tens of minutes on one CPU and
around 3 GB at the peak; progress goes to stderr so that redirecting stdout
captures the tables alone. Exit 0 when all three controls behave as predicted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from spiralcheck.geometry import surface_distance
from spiralcheck.intrinsic import intrinsic_report, resolve_umbilicus
from spiralcheck.io_tifxyz import INVALID, QuadSurface, load_run_windings, load_tifxyz
from spiralcheck.metrics import WindingFamilySoup, score_patches

_T0 = time.time()

# Points sampled when bounding a warp's interpolation error. Small on purpose:
# the exact distance primitive allocates about twenty temporaries per
# candidate triangle, and this family's coarsest winding carries 53 columns
# around a full turn, so its triangles are wide and its candidate lists long.
# A few thousand seeded samples bound the deviation; twenty thousand exhausted
# a 12 GB machine.
DEVIATION_SAMPLE = 2000
DEVIATION_SEED = 20260809

# Below this, an aggregate has not moved: the distance percentiles of a
# rescoring wander by hundredths of a voxel on identical geometry.
AXIAL_QUIET = 0.25  # vox


# --------------------------------------------------------------------------
# A: move the evidence along the scroll axis.
# --------------------------------------------------------------------------


def displace_axial(surface: QuadSurface, dz: np.ndarray | float) -> QuadSurface:
    """Move every valid vertex along z by ``dz`` voxels.

    The axial counterpart of ``pitch_blindness.py``'s radial ``displace``: the
    same evidence, the same magnitudes, a direction the metrics do not read.
    """
    zyxs = surface.zyxs.astype(np.float64).copy()
    valid = surface.valid_vertex_mask
    block = zyxs[valid]
    block[:, 0] = block[:, 0] + (dz[valid] if isinstance(dz, np.ndarray) else dz)
    zyxs[valid] = block
    return QuadSurface(zyxs.astype(np.float32), surface.scale)


def axial_shear(surface: QuadSurface, umbilicus, amplitude: float) -> np.ndarray:
    """Per-vertex axial displacement of ``amplitude * sin(theta)`` voxels.

    A fit that loses register as it winds does not translate, it drifts with
    theta. ``sin(theta)`` rather than a ramp in theta for the same reason
    ``planted_defects_real.plant_radial_drift`` uses it: a ramp is
    discontinuous at the arctan2 branch cut, so it would plant a seam rather
    than a shear.
    """
    zyxs = surface.zyxs.astype(np.float64)
    valid = surface.valid_vertex_mask
    out = np.zeros(zyxs.shape[:2])
    block = zyxs[valid]
    centre = resolve_umbilicus(umbilicus, block[:, 0])
    yx = block[:, 1:] - centre
    out[valid] = amplitude * np.sin(np.arctan2(yx[:, 0], yx[:, 1]))
    return out


def restrict_z(surface: QuadSurface, lo: float, hi: float) -> QuadSurface | None:
    """Invalidate every vertex outside [lo, hi]; None if no valid quad is left.

    ``score_patch`` clips quad centers to the fitted z window, so displacing
    the evidence along z would silently change *which* points are scored and
    confound the comparison with a coverage change. Restricting the evidence
    first, to the window shrunk by the largest displacement applied, makes the
    scored point set identical on every row of the table by construction.
    """
    zyxs = surface.zyxs.copy()
    z = zyxs[..., 0]
    zyxs[surface.valid_vertex_mask & ((z < lo) | (z > hi))] = INVALID
    out = QuadSurface(zyxs, surface.scale)
    return out if out.valid_quad_mask.any() else None


# --------------------------------------------------------------------------
# B: re-index the fit's rows.
# --------------------------------------------------------------------------


def row_margins(surface: QuadSurface) -> tuple[int, int]:
    """All-invalid rows above and below the grid's populated span."""
    rows = surface.valid_vertex_mask.any(axis=1)
    idx = np.nonzero(rows)[0]
    if len(idx) == 0:
        return 0, 0
    return int(idx[0]), int(len(rows) - 1 - idx[-1])


def pad_rows(surface: QuadSurface, k: int) -> QuadSurface:
    """Add ``k`` all-invalid rows at each end of the grid.

    Only needed for a family whose grids have no margin of their own to
    re-index into. It grows the grid, so it moves the validity fraction the
    intrinsic block reports per winding — which is a bookkeeping change and
    not a detection, and is why the caller compares the re-indexed families
    against the padded one rather than against the run.
    """
    h, w, _ = surface.zyxs.shape
    zyxs = np.full((h + 2 * k, w, 3), INVALID, dtype=surface.zyxs.dtype)
    zyxs[k : k + h] = surface.zyxs
    return QuadSurface(zyxs, surface.scale)


def reindex_rows(surface: QuadSurface, k: int) -> QuadSurface:
    """Re-index every row of the grid by ``+k``, inside the grid's own margins.

    A pure relabeling: the grid keeps its shape, every coordinate keeps its
    value, the valid vertex count is unchanged, and row r of the flattened
    chart now carries what row r - k carried. Row order is preserved, so each
    quad is stitched from exactly the vertices it was stitched from before and
    the triangle soup is identical face for face — which is the whole point,
    since the soup and the column index are all the metrics read.

    Refuses rather than truncates if the rows rolled off the end carry
    anything: silently dropping evidence would make the comparison a coverage
    change, not a re-indexing.
    """
    if k == 0:
        return surface
    valid = surface.valid_vertex_mask
    lost = valid[-k:] if k > 0 else valid[: -k]
    if lost.any():
        raise ValueError(
            f"re-indexing by {k:+d} rows would push {int(lost.sum())} valid vertices "
            f"off the grid; the margin is only {row_margins(surface)} rows"
        )
    zyxs = np.full_like(surface.zyxs, INVALID)
    if k > 0:
        zyxs[k:] = surface.zyxs[:-k]
    else:
        zyxs[:k] = surface.zyxs[-k:]
    return QuadSurface(zyxs, surface.scale)


def warp_rows(surface: QuadSurface, peak_rows: float) -> tuple[QuadSurface, dict]:
    """Shear the row schedule *within* a winding, along the columns themselves.

    ``reindex_rows`` offsets a whole winding, which is exact because the row
    order is untouched. A shear inside one winding cannot be: rows re-scheduled
    per column re-wire the mesh, so the vertices have to move. They are moved
    *along their own column polyline* — each new vertex is a linear
    interpolation between two vertices that were already joined by a quad
    edge, so it lies exactly on the old surface — with the two ends of every
    column pinned, so the surface keeps its boundary and every column keeps its
    extent. What changes is which point of the sheet each chart row carries,
    by up to ``peak_rows`` rows, in a full cycle across the winding's columns.

    The reparameterization is ``phi(s) = s + a sin(pi s) / pi`` on the column's
    own normalized row coordinate, which fixes s=0 and s=1 and is monotone for
    |a| < 1 (``phi'= 1 + a cos(pi s)``), so rows never cross.
    """
    zyxs = surface.zyxs.astype(np.float64).copy()
    valid = surface.valid_vertex_mask
    w = zyxs.shape[1]
    n_warped = n_skipped = 0
    for c in range(w):
        idx = np.nonzero(valid[:, c])[0]
        # A column with a hole has no single polyline to slide along, and a
        # column of fewer than three vertices has no interior row to move.
        if len(idx) < 3 or idx[-1] - idx[0] + 1 != len(idx):
            n_skipped += 1
            continue
        span = float(idx[-1] - idx[0])
        a = np.clip(np.pi * peak_rows / span, -0.95, 0.95) * np.sin(
            2.0 * np.pi * c / max(w - 1, 1)
        )
        s = (idx - idx[0]) / span
        src = idx[0] + span * (s + a * np.sin(np.pi * s) / np.pi)
        rows = np.arange(idx[0], idx[-1] + 1, dtype=np.float64)
        poly = surface.zyxs[idx[0] : idx[-1] + 1, c].astype(np.float64)
        for d in range(3):
            zyxs[idx, c, d] = np.interp(src, rows, poly[:, d])
        n_warped += 1
    out = QuadSurface(zyxs.astype(np.float32), surface.scale)
    if not np.array_equal(out.valid_vertex_mask, valid):
        raise RuntimeError("the row warp changed the validity mask")
    return out, {"n_columns_warped": n_warped, "n_columns_skipped": n_skipped}


# --------------------------------------------------------------------------
# What moved: the chart, and the surface.
# --------------------------------------------------------------------------


def chart_displacement(before: dict[int, QuadSurface], after: dict[int, QuadSurface]):
    """How far each cell of the flattened chart moved, in voxels.

    Cell (row, column) of the unrolled image used to carry one point of the
    sheet and now carries another; this is the distance between the two, over
    the cells valid on both sides. It is the quantity the reader sees and the
    one no metric in this suite is a function of.
    """
    moved = []
    for wid, old in sorted(before.items()):
        new = after[wid]
        both = old.valid_vertex_mask & new.valid_vertex_mask
        if not both.any():
            continue
        moved.append(
            np.linalg.norm(
                new.zyxs[both].astype(np.float64) - old.zyxs[both].astype(np.float64),
                axis=-1,
            )
        )
    return np.concatenate(moved) if moved else np.zeros(0)


def soup_deviation(before: dict[int, QuadSurface], after: dict[int, QuadSurface]):
    """How far the re-indexed surface sits from the original one, in voxels.

    The bound the warp's invisibility has to be read against: if the surface
    itself moved, an unchanged score is not blindness to the row schedule, it
    is blindness to nothing. Measured on two seeded samples, because the two
    say different things — the new vertices against the old soup (zero by
    construction when a vertex slides along its own column, so anything but
    zero here is a bug), and the new *faces* against the old soup, which is
    where the re-wiring between columns shows up.

    Only the original family is ever built into a queryable soup: the new
    family's face centroids are computed straight off its grids, because a
    second ``TriangleSoup`` and its KD-tree would double the peak for a
    quantity nothing queries against.
    """
    rng = np.random.default_rng(DEVIATION_SEED)

    def sample(x: np.ndarray) -> np.ndarray:
        if len(x) <= DEVIATION_SAMPLE:
            return np.asarray(x, dtype=np.float64)
        take = np.sort(rng.choice(len(x), size=DEVIATION_SAMPLE, replace=False))
        return np.asarray(x[take], dtype=np.float64)

    centroids = []
    verts = []
    for _, s in sorted(after.items()):
        v, f = s.triangles()
        centroids.append(v[f].mean(axis=1))
        verts.append(s.valid_zyxs)
    old_soup = WindingFamilySoup.from_family(before).soup
    return (
        surface_distance(sample(np.concatenate(verts)), old_soup).dist,
        surface_distance(sample(np.concatenate(centroids)), old_soup).dist,
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

ROW = "{:>28s} {:>7s} {:>9.2f} {:>9.2f} {:>10.1f}% {:>7.3f} {:>8.2f} {:>14s}"
HEAD = "{:>28s} {:>7s} {:>9s} {:>9s} {:>11s} {:>7s} {:>8s} {:>14s}".format(
    "", "n pts", "dist p50", "dist p99", "within tau", "sheet", "normals", "winding shift"
)


def print_row(label: str, agg: dict, shift: str) -> None:
    print(ROW.format(
        label, str(agg["n_points"]), agg["dist_p50"], agg["dist_p99"],
        agg["frac_within_tau"] * 100, agg["mean_sheet_consistency"],
        agg["normal_angle_p90_deg"], shift,
    ), flush=True)


def note(message: str) -> None:
    """Progress, flushed: nine scorings of a real family take tens of minutes,
    and a caller redirecting stdout to a file should not be left guessing."""
    print(f"  [{time.time() - _T0:5.0f}s] {message}", file=sys.stderr, flush=True)


def payload(scores) -> dict:
    """Per-point arrays, keyed by patch: what byte-identical has to mean."""
    return {
        s.patch_id: {
            "dist": s.point_dist, "winding": s.point_winding, "u": s.point_u,
            "sheet": s.point_sheet, "angle": s.point_normal_angle, "zyx": s.point_zyx,
        }
        for s in scores
    }


def identical(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    return all(np.array_equal(a[pid][k], b[pid][k]) for pid in a for k in a[pid])


def intrinsic_row(rep) -> dict:
    return {
        "median_pitch": rep.median_pitch, "n_bins_checked": rep.n_bins_checked,
        "n_violations": rep.n_violations, "n_collapsed": rep.n_collapsed,
        "n_inflated": rep.n_inflated,
        "validity_per_winding": dict(rep.validity_per_winding),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("meshes")
    p.add_argument("heldout")
    p.add_argument("--umbilicus", default=None)
    p.add_argument("--variant", default="spliced", choices=["spliced", "plain", "any"])
    p.add_argument("--z-range", default=None)
    p.add_argument("--tau", type=float, default=6.0)
    p.add_argument("--pitch", type=float, default=None,
                   help="winding pitch in voxels (default: the run's own median)")
    p.add_argument("--offset-rows", type=int, default=None,
                   help="rows to re-index by in experiment B (default: the largest "
                        "the family's own invalid margins allow)")
    p.add_argument("--warp-rows", type=float, default=4.0,
                   help="peak in-winding row shear, in grid rows")
    args = p.parse_args(argv)

    umbilicus = None
    if args.umbilicus:
        umbilicus = json.loads(Path(args.umbilicus).read_text(encoding="utf-8"))
    z_range = None
    if args.z_range:
        lo, hi = (float(v) for v in args.z_range.split(","))
        z_range = (lo, hi)

    family = load_run_windings(Path(args.meshes), variant=args.variant)
    patches = {d.name: load_tifxyz(d) for d in sorted(Path(args.heldout).iterdir())
               if d.is_dir() and (d / "meta.json").exists()}
    base_intrinsic = intrinsic_report(family, umbilicus=umbilicus)
    pitch = args.pitch or base_intrinsic.median_pitch

    # The z step of one grid row, so a row offset can be quoted in voxels. The
    # per-winding median of the row-mean z, then the family median.
    steps = []
    for s in family.values():
        z = np.where(s.valid_vertex_mask, s.zyxs[..., 0].astype(np.float64), np.nan)
        with np.errstate(invalid="ignore"):
            rows = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in z])
        rows = rows[np.isfinite(rows)]
        if len(rows) >= 2:
            steps.append(float(np.median(np.diff(rows))))
    row_step = float(np.median(steps))

    print(f"{len(family)} winding surfaces, {len(patches)} held-out patches, "
          f"pitch {pitch:.2f} vox, one grid row {row_step:.2f} vox\n")

    # ---------------------------------------------------------------- A -----
    turns = (0.5, 1.0, 2.0)
    reach = max(turns) * pitch
    window = z_range or (
        float(min(s.valid_zyxs[:, 0].min() for s in family.values())),
        float(max(s.valid_zyxs[:, 0].max() for s in family.values())),
    )
    # A hair more than the displacement: the coordinates round-trip through
    # float32, whose spacing near z = 10,000 is about 1e-3 vox, and a point
    # landing a rounding error outside the window would be clipped away and
    # turn the comparison into a coverage change.
    margin = reach + 0.05
    inner = (window[0] + margin, window[1] - margin)
    if inner[0] >= inner[1]:
        raise SystemExit(
            f"error: the z window {window} is narrower than twice the largest "
            f"displacement ({reach:.1f} vox); pass a wider --z-range"
        )
    restricted = {pid: r for pid, v in patches.items() if (r := restrict_z(v, *inner))}
    if not restricted:
        raise SystemExit(f"error: no patch has a valid quad inside z {inner}")

    print("A. the held-out evidence displaced along the scroll axis, the fit untouched")
    print(f"   scored on the {len(restricted)} patches restricted to z "
          f"{inner[0]:.0f}..{inner[1]:.0f} (the window shrunk by the largest "
          f"displacement,\n   {reach:.1f} vox), so every row below scores the same points; "
          f"the same magnitudes\n   scripts/pitch_blindness.py applies radially.\n")
    print(HEAD)
    note("A: scoring the reference")
    a_scores, a_base = score_patches(restricted, family, tau=args.tau, z_range=window)
    a_modal = {s.patch_id: s.modal_winding for s in a_scores}
    print_row("none (reference)", a_base, "-")

    a_rows = []
    cases = [(f"{t:g} pitch along z ({t * pitch:.1f} vox)", float(t * pitch), None)
             for t in turns]
    cases.append((f"shear +/-{pitch:.1f} vox with theta", None, pitch))
    for label, dz, amp in cases:
        note(f"A: scoring {label}")
        moved = {
            k: displace_axial(v, dz if amp is None else axial_shear(v, umbilicus, amp))
            for k, v in restricted.items()
        }
        s2, agg = score_patches(moved, family, tau=args.tau, z_range=window)
        shift = float(np.median([x.modal_winding - a_modal[x.patch_id] for x in s2]))
        print_row(label, agg, f"{shift:+.1f}")
        a_rows.append((label, agg, shift))

    # The gate is the winding channel alone, and deliberately so. It is the
    # channel that follows a radial displacement of the same size *exactly*
    # (pitch_blindness.py), so it is the one with a known answer here. The
    # distance channel has no prediction attached to it: what it does is
    # measured below and reported, not gated.
    held = {agg["n_points"] for _, agg, _ in a_rows} | {a_base["n_points"]}
    a_ok = len(held) == 1 and all(abs(s) < 0.25 for _, _, s in a_rows)
    big = max(a_rows, key=lambda r: abs(r[1]["dist_p50"] - a_base["dist_p50"]))[1]
    d50 = big["dist_p50"] - a_base["dist_p50"]
    d_sheet = big["mean_sheet_consistency"] - a_base["mean_sheet_consistency"]
    print(f"\n   scored point count held at {a_base['n_points']} on every row: "
          f"{'yes' if len(held) == 1 else 'NO'}. The matched winding never moves,\n"
          f"   so the channel that follows a radial displacement of the same size exactly\n"
          f"   (scripts/pitch_blindness.py) is blind to the axial one.")
    if abs(d50) < AXIAL_QUIET:
        print(f"\n   Neither does anything else on this run: the worst row moves distance "
              f"p50 by\n   {d50:+.2f} vox and sheet consistency by {d_sheet:+.3f}. Read that "
              f"against how flat the\n   surfaces are here before generalizing it; on a "
              f"family whose sheets undulate along\n   z it does not hold, and this script "
              f"says so when it measures it.")
    else:
        print(f"\n   The distance channel is not blind, and the expectation this experiment "
              f"was\n   written to test does not survive it: the worst row moves distance "
              f"p50 by {d50:+.2f} vox\n   and sheet consistency by {d_sheet:+.3f}. A real "
              f"fitted sheet undulates along z, so\n   translating evidence along the scroll "
              f"axis is *not* a slide within the surface.\n   This experiment bounds the "
              f"winding channel and nothing else. B is the one that\n   moves the chart "
              f"without moving the surface.")

    # --------------------------------------------------------------- B1 -----
    # The reference the two re-indexed families are compared against, and the
    # one experiment C uses: the run exactly as it ships.
    note("B: scoring the run as it ships")
    ref_scores, ref_agg = score_patches(patches, family, tau=args.tau, z_range=z_range)
    ref_payload = payload(ref_scores)

    allowed = min(min(row_margins(s)) for s in family.values())
    offset_k = args.offset_rows if args.offset_rows is not None else max(allowed, 1)
    pad = max(0, offset_k - allowed)
    if pad:
        # A family with no margin of its own (an ideal synthetic scroll has
        # none) has to be given one. Growing the grid changes the per-winding
        # validity fraction the intrinsic block reports, so the padded family
        # becomes the reference here rather than the run itself: the
        # comparison stays a re-indexing and does not smuggle in a grid
        # resize.
        note(f"B: scoring the family padded by {pad} row(s)")
        b_family = {w: pad_rows(s, pad) for w, s in family.items()}
        b_scores, b_base = score_patches(patches, b_family, tau=args.tau, z_range=z_range)
        b_payload, b_intrinsic = payload(b_scores), intrinsic_report(b_family, umbilicus=umbilicus)
        how = (f"the family has only {allowed} row(s) of margin, so every grid was first "
                f"grown by {pad} invalid\n   row(s) at each end; that padded family is the "
                f"reference below")
    else:
        b_family, b_base, b_payload, b_intrinsic = family, ref_agg, ref_payload, base_intrinsic
        how = (f"re-indexed inside the grids' own invalid margins ({allowed} row(s) spare), "
                f"so the reference\n   below is the run exactly as it ships")

    print(f"\nB. the fitted surfaces re-indexed by {offset_k} grid row(s) "
          f"({offset_k * row_step:.0f} vox, "
          f"{offset_k * row_step * 9.6 / 1000:.2f} mm at 9.6 um/vox), every\n"
          f"   coordinate left alone: {how}\n")
    print(HEAD)
    print_row("none (reference)", b_base, "-")

    b_ok = True
    for label, offset in (
        (f"every winding by +{offset_k}", lambda w: offset_k),
        (f"alternating +{offset_k} / -{offset_k}",
         lambda w: offset_k if w % 2 == 0 else -offset_k),
    ):
        note(f"B: scoring {label}")
        fam = {w: reindex_rows(s, offset(w)) for w, s in b_family.items()}
        scores, agg = score_patches(patches, fam, tau=args.tau, z_range=z_range)
        rep = intrinsic_report(fam, umbilicus=umbilicus)
        same = (
            agg == b_base
            and identical(payload(scores), b_payload)
            and intrinsic_row(rep) == intrinsic_row(b_intrinsic)
        )
        b_ok = b_ok and same
        moved = chart_displacement(b_family, fam)
        print_row(label, agg, "+0.0")
        print(f"{'':>28s} chart moved p50 {np.median(moved):.1f} vox, max "
              f"{moved.max():.1f} vox; every published number identical bit for bit: "
              f"{'yes' if same else 'NO'}")

    print(f"\n   The second pattern offsets each winding's flattened strip from its "
          f"neighbours' by\n   {2 * offset_k} rows, {2 * offset_k * row_step:.0f} vox: laid "
          f"side by side, the unrolled image is a staircase\n   and every line of text is cut "
          f"at every winding boundary. Not one metric in this\n   suite is a function of the "
          f"row index, so this is invariance by construction, not a\n   measured insensitivity.")

    # --------------------------------------------------------------- B2 -----
    print(f"\nC. the row schedule sheared *within* each winding, peak {args.warp_rows:g} rows\n")
    print(HEAD)
    print_row("none (reference)", ref_agg, "-")
    warped, stats = {}, {"n_columns_warped": 0, "n_columns_skipped": 0}
    for w, s in family.items():
        warped[w], st = warp_rows(s, args.warp_rows)
        for key in stats:
            stats[key] += st[key]
    note("C: scoring the sheared family")
    _, agg = score_patches(patches, warped, tau=args.tau, z_range=z_range)
    rep = intrinsic_report(warped, umbilicus=umbilicus)
    moved = chart_displacement(family, warped)
    note("C: bounding the interpolation error")
    vert_dev, cen_dev = soup_deviation(family, warped)
    note("done")
    print_row("rows sheared with theta", agg, "+0.0")
    print(f"\n   {stats['n_columns_warped']} columns re-scheduled, "
          f"{stats['n_columns_skipped']} left alone (a hole leaves no single polyline "
          f"to slide\n   along). The chart moved by p50 {np.median(moved):.1f} vox, max "
          f"{moved.max():.1f} vox. The surface did not: every\n   re-scheduled vertex sits "
          f"{vert_dev.max():.2e} vox from the original mesh at worst, and a seeded sample "
          f"of\n   {len(cen_dev)} of its faces sits p50 {np.median(cen_dev):.3f}, max "
          f"{cen_dev.max():.3f} vox from it. That is the interpolation error\n   the "
          f"numbers below have to be read against.")
    deltas = {
        "dist p50": agg["dist_p50"] - ref_agg["dist_p50"],
        "dist p99": agg["dist_p99"] - ref_agg["dist_p99"],
        "within tau": (agg["frac_within_tau"] - ref_agg["frac_within_tau"]) * 100,
        "sheet": agg["mean_sheet_consistency"] - ref_agg["mean_sheet_consistency"],
        "normals p90": agg["normal_angle_p90_deg"] - ref_agg["normal_angle_p90_deg"],
    }
    print("   " + ", ".join(f"{name} {v:+.3f}" for name, v in deltas.items()))
    print(f"   intrinsic: violations {base_intrinsic.n_violations} -> {rep.n_violations}, "
          f"collapsed {base_intrinsic.n_collapsed} -> {rep.n_collapsed}, "
          f"inflated {base_intrinsic.n_inflated} -> {rep.n_inflated}")
    c_ok = abs(deltas["dist p50"]) < args.tau and max(np.abs(cen_dev)) < args.tau

    print(f"\nA: the winding channel is blind to the axial displacement "
          f"(the distance channel is not): {'yes' if a_ok else 'NO'}")
    print(f"B: the pure re-indexing changes nothing, bit for bit: {'yes' if b_ok else 'NO'}")
    print(f"C: the in-winding shear moves the published numbers by less than the "
          f"tolerance: {'yes' if c_ok else 'NO'}")
    print("\nB is the result. A fit can be re-indexed so that its flattened image is cut\n"
          "into a staircase, with every coordinate, every triangle and every column label\n"
          "left exactly as it was, and not one number this suite publishes moves by a bit.\n"
          "The suite grades where the sheet is, not how it is unrolled. That is a gap in\n"
          "the instrument, measured by construction; it is not a claim that any producer\n"
          "falls into it.")
    return 0 if (a_ok and b_ok and c_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

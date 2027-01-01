"""Offline tests for Zarr chunk-parentage leakage, BCPA, relabel invariance,
paired group-bootstrap intervals, and opt-in CLI --chunk-size wiring."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from spiralcheck.bcpa import (
    EXCLUDED_A1,
    EXCLUDED_UMBILICUS,
    KIND_REL,
    KIND_SAME,
    MODE_CONSTRAINTS,
    MODE_FIELD,
    MODE_LABEL,
    PURPOSE_SUCCESSOR_TRIAL,
    PURPOSE_SYNTHETIC_CONTROL,
    STRATEGY_ALL_TRANSPOSITIONS,
    STRATEGY_REMAP,
    STRATEGY_SAMPLED,
    UNREPRESENTABLE_ABS,
    CubeConstraints,
    LegIntervalRefused,
    PairConstraint,
    all_transpositions,
    apply_permutation,
    leg_difference_interval,
    measure_relabel_invariance,
    paired_group_bootstrap_interval,
    permutation_digest,
    quantize_half_even,
    score_bcpa,
)
from spiralcheck.chunk_leakage import shared_ct_chunk_fraction
from spiralcheck.cli import main
from spiralcheck.io_tifxyz import INVALID, save_tifxyz
from spiralcheck.metrics import score_patches
from spiralcheck.synthetic import make_family, sample_patch

PITCH = 10.0


def _exit_code(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    return int(excinfo.value.code)


def _tiny_run(tmp_path):
    family = make_family(num_windings=4, first_winding=10, pitch=PITCH, z_count=12)
    meshes = tmp_path / "run"
    for wid, surface in family.items():
        save_tifxyz(surface, meshes / f"w{wid:03d}", uuid=f"w{wid:03d}")
    patches = tmp_path / "patches"
    save_tifxyz(sample_patch(11, PITCH, (0.4, 1.6), (8.0, 40.0)), patches / "p0", uuid="p0")
    fit_inputs = tmp_path / "fit_inputs"
    save_tifxyz(sample_patch(13, PITCH, (2.2, 3.2), (8.0, 40.0)), fit_inputs / "i0", uuid="i0")
    return meshes, patches, fit_inputs


def _out(w: np.ndarray, mask: np.ndarray | None = None) -> types.SimpleNamespace:
    if mask is None:
        mask = np.zeros(w.shape, dtype=bool)
    return types.SimpleNamespace(w=w, mask=mask)


def _cube(
    cube_id: str,
    group_id: str,
    constraints: tuple[PairConstraint, ...],
    *,
    shape: tuple[int, int, int] = (4, 4, 4),
    admitted: bool = True,
    exclusion_reason: str | None = None,
) -> CubeConstraints:
    return CubeConstraints(
        cube_id=cube_id,
        group_id=group_id,
        shape=shape,
        admitted=admitted,
        exclusion_reason=exclusion_reason,
        constraints=constraints,
        counts={},
    )


# ---------------------------------------------------------------------------
# Zarr chunk-parentage leakage
# ---------------------------------------------------------------------------


def test_shared_ct_chunk_fraction_disjoint_partial_identical():
    # Chunks: A touches (0,0,0), (0,0,1); B touches (2,0,0).
    a = np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 64.0]])
    b_disjoint = np.array([[128.0, 5.0, 5.0]])
    res_dis = shared_ct_chunk_fraction(a, b_disjoint, chunk_size=64)
    assert res_dis == {
        "chunk_size": 64,
        "chunks_a": 2,
        "chunks_b": 1,
        "shared_chunks": 0,
        "jaccard": 0.0,
        "overlap_min_fraction": 0.0,
    }

    # Partial overlap: B touches (0,0,1), (0,0,2), (0,0,3) -> 1 shared, union=4, min=2.
    b_partial = np.array([[1.0, 1.0, 65.0], [1.0, 1.0, 130.0], [1.0, 1.0, 200.0]])
    res_part = shared_ct_chunk_fraction(a, b_partial, chunk_size=64)
    assert res_part == {
        "chunk_size": 64,
        "chunks_a": 2,
        "chunks_b": 3,
        "shared_chunks": 1,
        "jaccard": 0.25,
        "overlap_min_fraction": 0.5,
    }

    # Identical chunk coverage (different voxel positions inside same chunks).
    a_shifted = np.array([[63.9, 63.9, 63.9], [63.0, 63.0, 127.9]])
    res_same = shared_ct_chunk_fraction(a, a_shifted, chunk_size=64)
    assert res_same["shared_chunks"] == 2
    assert res_same["jaccard"] == 1.0
    assert res_same["overlap_min_fraction"] == 1.0


def test_shared_ct_chunk_fraction_grid_invalid_and_negative_coords():
    grid_a = np.array(
        [
            [[INVALID, INVALID, INVALID], [np.nan, 1.0, 2.0]],
            [[np.inf, 0.0, 0.0], [-10.0, 5.0, 5.0]],
        ]
    )
    # Only (-10, 5, 5) is valid -> chunk (-1, 0, 0).
    pts_b = np.array([[-5.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    res = shared_ct_chunk_fraction(grid_a, pts_b, chunk_size=32)
    assert res["chunks_a"] == 1
    assert res["chunks_b"] == 2
    assert res["shared_chunks"] == 1
    assert res["jaccard"] == 0.5
    assert res["overlap_min_fraction"] == 1.0

    # Empty / all-invalid inputs safely return 0.0 fractions.
    empty = np.zeros((0, 3), dtype=np.float64)
    assert shared_ct_chunk_fraction(empty, empty) == {
        "chunk_size": 64,
        "chunks_a": 0,
        "chunks_b": 0,
        "shared_chunks": 0,
        "jaccard": 0.0,
        "overlap_min_fraction": 0.0,
    }
    only_invalid = np.array([[INVALID, INVALID, INVALID]])
    assert shared_ct_chunk_fraction(only_invalid, pts_b)["shared_chunks"] == 0


@pytest.mark.parametrize(
    "bad_chunk", [0, -1, -64, True, False, 64.0, "64", None, 10**400]
)
def test_shared_ct_chunk_fraction_rejects_bad_chunk_size(bad_chunk):
    pts = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="chunk_size"):
        shared_ct_chunk_fraction(pts, pts, chunk_size=bad_chunk)


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.array([1.0, 2.0, 3.0]),
        np.zeros((2, 2)),
        np.zeros((2, 2, 2, 3)),
        np.array([[True, False, True]]),
        np.array([[1 + 2j, 0.0, 0.0]]),
        np.array([["1", "2", "3"]]),
        np.array([[1e25, 0.0, 0.0]]),
    ],
)
def test_shared_ct_chunk_fraction_rejects_bad_coords(bad_arr):
    good = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        shared_ct_chunk_fraction(bad_arr, good)


# ---------------------------------------------------------------------------
# BCPA scoring & validation
# ---------------------------------------------------------------------------


def test_quantize_half_even_ties():
    got = quantize_half_even(np.array([0.5, 1.5, 2.5, -0.5, -1.5, 1.4, 1.6]))
    assert got.dtype == np.int64
    assert got.tolist() == [0, 2, 2, 0, -2, 1, 2]


def test_score_bcpa_balanced_groups_abstentions_and_mirror():
    c1 = _cube(
        "c1",
        "g1",
        (
            PairConstraint(KIND_REL, (0, 0, 0), (0, 0, 1)),
            PairConstraint(KIND_SAME, (0, 1, 0), (0, 1, 1)),
            PairConstraint(KIND_REL, (1, 0, 0), (1, 0, 1)),  # X masked
            PairConstraint(KIND_REL, (2, 0, 0), (2, 0, 1)),  # Y non-finite
            PairConstraint(KIND_SAME, (3, 0, 0), (3, 0, 1)),  # X unrepresentable
        ),
    )
    c2 = _cube(
        "c2",
        "g2",
        (
            PairConstraint(KIND_REL, (0, 0, 0), (0, 0, 1)),
            PairConstraint(KIND_SAME, (0, 1, 0), (0, 1, 1)),
        ),
    )
    # Group missing SAME must be excluded from delta_by_group.
    c3 = _cube("c3", "g_rel_only", (PairConstraint(KIND_REL, (0, 0, 0), (0, 0, 1)),))
    c_umb = _cube("c_umb", "g1", (), admitted=False, exclusion_reason=EXCLUDED_UMBILICUS)
    c_a1 = _cube("c_a1", "g2", (), admitted=False, exclusion_reason=EXCLUDED_A1)

    wx1 = np.zeros((4, 4, 4), dtype=np.float64)
    mx1 = np.zeros((4, 4, 4), dtype=bool)
    wx1[0, 0, 1] = 1.0  # REL satisfied (+1)
    wx1[0, 1, 1] = 0.0  # SAME satisfied (0)
    mx1[1, 0, 0] = True  # masked
    wx1[2, 0, 1] = 1.0  # X only (Y non-finite)
    wx1[3, 0, 0] = UNREPRESENTABLE_ABS  # unrepresentable

    wy1 = np.zeros((4, 4, 4), dtype=np.float64)
    my1 = np.zeros((4, 4, 4), dtype=bool)
    wy1[0, 0, 1] = -1.0  # REL mirrored (-1)
    wy1[0, 1, 1] = 2.0  # SAME violated
    wy1[1, 0, 1] = 1.0  # Y only (X masked)
    wy1[2, 0, 1] = np.nan  # non-finite
    wy1[3, 0, 1] = 0.0  # Y only (X unrepresentable)

    wx2 = np.zeros((4, 4, 4), dtype=np.float64)
    wx2[0, 0, 1] = 1.0  # REL satisfied
    wx2[0, 1, 1] = 1.0  # SAME violated -> BCPA_g2^X = 0.5
    wy2 = np.zeros((4, 4, 4), dtype=np.float64)
    wy2[0, 0, 1] = 1.0  # REL satisfied
    wy2[0, 1, 1] = 0.0  # SAME satisfied -> BCPA_g2^Y = 1.0

    wx3 = np.zeros((4, 4, 4), dtype=np.float64)
    wx3[0, 0, 1] = 1.0
    wy3 = np.zeros((4, 4, 4), dtype=np.float64)
    wy3[0, 0, 1] = 1.0

    res = score_bcpa(
        [c1, c2, c3, c_umb, c_a1],
        {"c1": _out(wx1, mx1), "c2": _out(wx2), "c3": _out(wx3)},
        {"c1": _out(wy1, my1), "c2": _out(wy2), "c3": _out(wy3)},
        sigma=1,
        min_groups=2,
    )
    assert res.available is True
    assert res.n_groups_defined == 2
    assert res.groups_excluded_missing_class == 1
    assert res.delta_by_group["g1"] == pytest.approx(1.0)
    assert res.delta_by_group["g2"] == pytest.approx(-0.5)
    assert res.delta == pytest.approx(0.25)
    assert res.n_constructed == 8
    assert res.n_intersection_rel == 3
    assert res.n_intersection_same == 2
    assert res.only_x_rel == 1
    assert res.only_y_rel == 1
    assert res.only_y_same == 1
    assert res.nonfinite_abstained_y == 1
    assert res.unrepresentable_abstained_x == 1
    assert res.mirror_rate_x == 0.0
    assert res.mirror_rate_y == pytest.approx(1.0 / 3.0)
    assert dict(res.cubes_excluded_by_reason) == {EXCLUDED_UMBILICUS: 1, EXCLUDED_A1: 1}
    # JSON round-trip succeeds with plain builtins.
    roundtripped = json.loads(json.dumps(res.as_dict()))
    assert roundtripped["delta"] == pytest.approx(0.25)

    # Flipping sigma to -1 mirrors the REL sign convention.
    res_neg = score_bcpa(
        [c1, c2],
        {"c1": _out(wx1, mx1), "c2": _out(wx2)},
        {"c1": _out(wy1, my1), "c2": _out(wy2)},
        sigma=-1,
    )
    assert res_neg.mirror_rate_x == pytest.approx(1.0)
    assert res_neg.bcpa_by_group_y["g1"] == pytest.approx(0.5)


def test_score_bcpa_unavailable_and_validation():
    c1 = _cube(
        "c1",
        "g1",
        (
            PairConstraint(KIND_REL, (0, 0, 0), (0, 0, 1)),
            PairConstraint(KIND_SAME, (0, 1, 0), (0, 1, 1)),
        ),
    )
    w = np.zeros((4, 4, 4), dtype=np.float64)
    res = score_bcpa([c1], {"c1": _out(w)}, {"c1": _out(w)}, min_groups=2)
    assert res.available is False
    assert res.delta is None

    with pytest.raises(ValueError, match="sigma"):
        score_bcpa([c1], {"c1": _out(w)}, {"c1": _out(w)}, sigma=0)
    with pytest.raises(ValueError, match="min_groups"):
        score_bcpa([c1], {"c1": _out(w)}, {"c1": _out(w)}, min_groups=1)
    with pytest.raises(ValueError, match="duplicate"):
        score_bcpa([c1, c1], {"c1": _out(w)}, {"c1": _out(w)})
    with pytest.raises(ValueError, match="MaskedArray"):
        ma_w = np.ma.array(w)
        score_bcpa([c1], {"c1": _out(ma_w)}, {"c1": _out(w)})
    with pytest.raises(ValueError, match="floating"):
        score_bcpa([c1], {"c1": _out(w.astype(np.int64))}, {"c1": _out(w)})
    with pytest.raises(ValueError, match="boolean"):
        score_bcpa([c1], {"c1": _out(w, np.zeros(w.shape, dtype=np.uint8))}, {"c1": _out(w)})
    with pytest.raises(ValueError, match="shape"):
        score_bcpa([c1], {"c1": _out(np.zeros((2, 2, 2)))}, {"c1": _out(w)})
    bad_pt = _cube("bad", "g1", (PairConstraint(KIND_REL, (0, 0, 0), (9, 0, 0)),))
    with pytest.raises(ValueError, match="outside shape"):
        score_bcpa([bad_pt], {"bad": _out(w)}, {"bad": _out(w)})
    bad_kind = _cube("badk", "g1", (PairConstraint("other", (0, 0, 0), (0, 0, 1)),))
    with pytest.raises(ValueError, match="unknown constraint kind"):
        score_bcpa([bad_kind], {"badk": _out(w)}, {"badk": _out(w)})


# ---------------------------------------------------------------------------
# Paired group-bootstrap confidence interval
# ---------------------------------------------------------------------------


def test_paired_group_bootstrap_and_leg_difference_interval():
    lo1, hi1 = paired_group_bootstrap_interval(
        [0.2, 0.2, 0.2], alpha=0.05, resamples=500, seed=7
    )
    assert lo1 == pytest.approx(0.2)
    assert hi1 == pytest.approx(0.2)

    lo_a, hi_a = paired_group_bootstrap_interval([0.1, 0.3, 0.5, 0.7], resamples=1000, seed=42)
    lo_b, hi_b = paired_group_bootstrap_interval([0.1, 0.3, 0.5, 0.7], resamples=1000, seed=42)
    assert (lo_a, hi_a) == (lo_b, hi_b)
    assert lo_a <= 0.4 <= hi_a

    # Build a 4-group BcpaPairResult.
    cubes = []
    out_x, out_y = {}, {}
    for idx, x_rel in enumerate((1.0, 1.0, 1.0, 0.0)):
        cid = f"c{idx}"
        cubes.append(
            _cube(
                cid,
                f"g{idx}",
                (
                    PairConstraint(KIND_REL, (0, 0, 0), (0, 0, 1)),
                    PairConstraint(KIND_SAME, (0, 1, 0), (0, 1, 1)),
                ),
            )
        )
        wx = np.zeros((4, 4, 4), dtype=np.float64)
        wx[0, 0, 1] = x_rel
        wy = np.zeros((4, 4, 4), dtype=np.float64)
        out_x[cid] = _out(wx)
        out_y[cid] = _out(wy)
    res = score_bcpa(cubes, out_x, out_y)
    iv = leg_difference_interval(
        res,
        member_alpha=0.05,
        resamples=10000,
        seed=123,
        purpose=PURPOSE_SYNTHETIC_CONTROL,
    )
    assert iv.available is True
    assert iv.n_groups == 4
    assert iv.lower is not None and iv.upper is not None
    assert iv.lower <= res.delta <= iv.upper
    assert iv.as_dict()["purpose"] == PURPOSE_SYNTHETIC_CONTROL

    # Successor trial succeeds when doctrine table defines unrolling_endpoint.
    doctrine_ok = "| row | definition |\n|---|---|\n| unrolling_endpoint | arc_len_v1 |\n"
    iv_ok = leg_difference_interval(
        res, resamples=10000, seed=123, purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text=doctrine_ok
    )
    assert iv_ok.lower == iv.lower and iv_ok.upper == iv.upper

    # Refuses unset, absent, or table-less doctrine text.
    for bad_doc in (
        "no markdown table here",
        "| row | definition |\n|---|---|\n| other | x |\n",
        "| row | definition |\n|---|---|\n| unrolling_endpoint | TBD |\n",
    ):
        with pytest.raises(LegIntervalRefused):
            leg_difference_interval(
                res, purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text=bad_doc
            )

    with pytest.raises(ValueError, match="10000"):
        leg_difference_interval(res, resamples=999)
    with pytest.raises(ValueError, match="doctrine_text must be None"):
        leg_difference_interval(res, doctrine_text=doctrine_ok)

    # Unavailable BcpaPairResult returns unavailable LegInterval.
    unavail = score_bcpa([cubes[0]], {"c0": out_x["c0"]}, {"c0": out_y["c0"]}, min_groups=2)
    iv_unavail = leg_difference_interval(unavail)
    assert iv_unavail.available is False
    assert iv_unavail.lower is None and iv_unavail.upper is None


# ---------------------------------------------------------------------------
# Relabel invariance audit
# ---------------------------------------------------------------------------


def test_measure_relabel_invariance_modes_and_strategies():
    labels = np.array([0, 2, 2, 5, 9, 0], dtype=np.int32)

    # Field mode: background mask is invariant; raw label cast is not.
    inv_field = measure_relabel_invariance(
        lambda x: (x > 0).astype(np.float32),
        labels,
        strategy=STRATEGY_ALL_TRANSPOSITIONS,
        mode=MODE_FIELD,
    )
    assert inv_field.available is True
    assert inv_field.invariant is True
    assert inv_field.max_fraction_differing == 0.0
    assert inv_field.n_permutations_run == len(all_transpositions([2, 5, 9]))

    bad_field = measure_relabel_invariance(
        lambda x: x.astype(np.float32),
        labels,
        strategy=STRATEGY_SAMPLED,
        seed=5,
        n_permutations=3,
        mode=MODE_FIELD,
    )
    assert bad_field.invariant is False
    assert bad_field.max_fraction_differing > 0.0
    assert len(bad_field.as_dict()["rows"]) == 3

    # Label mode: identity is equivariant under remap onto target_ids.
    inv_label = measure_relabel_invariance(
        lambda x: x.copy(),
        labels,
        mode=MODE_LABEL,
        strategy=STRATEGY_REMAP,
        target_ids=[10, 20, 30],
    )
    assert inv_label.invariant is True
    assert inv_label.target_ids == (10, 20, 30)

    # Constraints mode detects order change without flagging multiset difference.
    def make_constraints(arr: np.ndarray) -> CubeConstraints:
        if int(arr[1]) > int(arr[3]):
            items = (
                PairConstraint(KIND_REL, (0, 0, 1), (0, 0, 2)),
                PairConstraint(KIND_SAME, (0, 0, 0), (0, 0, 1)),
            )
        else:
            items = (
                PairConstraint(KIND_SAME, (0, 0, 0), (0, 0, 1)),
                PairConstraint(KIND_REL, (0, 0, 1), (0, 0, 2)),
            )
        return _cube("c0", "g0", items)

    inv_con = measure_relabel_invariance(
        make_constraints,
        labels,
        mode=MODE_CONSTRAINTS,
        strategy=STRATEGY_ALL_TRANSPOSITIONS,
    )
    assert inv_con.invariant is True
    assert any(r.order_changed is True for r in inv_con.rows)

    # In-place mutation of labels is caught as a failure row.
    def mutator(x: np.ndarray) -> np.ndarray:
        x[0] = 99
        return x

    mut_res = measure_relabel_invariance(mutator, labels, mode=MODE_FIELD)
    assert mut_res.invariant is False
    assert "mutated" in mut_res.reasons[0]

    # Single non-background ID -> unavailable.
    unavail = measure_relabel_invariance(lambda x: x, np.array([0, 3, 3], dtype=np.int32))
    assert unavail.available is False
    assert unavail.invariant is None

    # Helper sanity check.
    perm = apply_permutation(labels, [2, 5, 9], [9, 2, 5], background=0)
    assert perm.tolist() == [0, 9, 9, 2, 5, 0]
    assert len(permutation_digest([2, 5, 9], [9, 2, 5])) == 64


# ---------------------------------------------------------------------------
# Opt-in metrics.py and CLI --chunk-size integration
# ---------------------------------------------------------------------------


def test_score_patches_chunk_leakage_opt_in():
    family = make_family(num_windings=4, first_winding=10, pitch=PITCH, z_count=12)
    held = sample_patch(11, PITCH, (0.4, 1.6), (8.0, 40.0))
    same_input = sample_patch(11, PITCH, (0.4, 1.6), (8.0, 40.0))
    # Negative x/y region (scroll centered at 0,0) must still yield non-zero chunks.
    neg_input = sample_patch(12, PITCH, (2.4, 3.6), (8.0, 40.0))

    _, agg_default = score_patches(
        {"h": held}, family, input_family={"i": same_input}
    )
    assert "chunk_leakage" not in agg_default

    _, agg_same = score_patches(
        {"h": held}, family, input_family={"i": same_input}, chunk_size=64
    )
    assert agg_same["chunk_leakage"]["chunk_size"] == 64
    assert agg_same["chunk_leakage"]["jaccard"] == 1.0
    assert agg_same["chunk_leakage"]["overlap_min_fraction"] == 1.0

    _, agg_neg = score_patches(
        {"h": neg_input}, family, input_family={"i": same_input}, chunk_size=32
    )
    assert agg_neg["chunk_leakage"]["chunks_a"] > 0
    assert agg_neg["chunk_leakage"]["chunks_b"] > 0

    with pytest.raises(ValueError, match="chunk_size"):
        score_patches({"h": held}, family, chunk_size=0)


def test_cli_chunk_size_opt_in_and_error_handling(tmp_path, capsys):
    meshes, patches, fit_inputs = _tiny_run(tmp_path)

    # Default run without --chunk-size leaves report JSON unchanged.
    out_default = tmp_path / "rep_default"
    assert main([
        "score", "--meshes", str(meshes), "--patches", str(patches),
        "--fit-inputs", str(fit_inputs), "--out", str(out_default),
        "--variant", "plain", "--overlays", "0", "--umbilicus", "0,0",
    ]) == 0
    rep_default = json.loads((out_default / "report.json").read_text(encoding="utf-8"))
    assert "chunk_size" not in rep_default["meta"]
    assert "chunk_leakage" not in rep_default["heldout_aggregate"]

    # Opt-in --chunk-size 64 with --fit-inputs populates both meta and aggregate.
    out_chunk = tmp_path / "rep_chunk"
    assert main([
        "score", "--meshes", str(meshes), "--patches", str(patches),
        "--fit-inputs", str(patches), "--chunk-size", "64", "--out", str(out_chunk),
        "--variant", "plain", "--overlays", "0", "--umbilicus", "0,0",
    ]) == 0
    rep_chunk = json.loads((out_chunk / "report.json").read_text(encoding="utf-8"))
    assert rep_chunk["meta"]["chunk_size"] == 64
    cl = rep_chunk["heldout_aggregate"]["chunk_leakage"]
    assert cl["chunk_size"] == 64
    assert cl["jaccard"] == 1.0
    assert cl["overlap_min_fraction"] == 1.0

    # Opt-in --chunk-size without --fit-inputs notes on stderr and omits chunk_leakage.
    out_no_inputs = tmp_path / "rep_no_inputs"
    capsys.readouterr()
    assert main([
        "score", "--meshes", str(meshes), "--patches", str(patches),
        "--chunk-size", "64", "--out", str(out_no_inputs),
        "--variant", "plain", "--overlays", "0", "--umbilicus", "0,0",
    ]) == 0
    assert "--chunk-size without --fit-inputs" in capsys.readouterr().err
    rep_no_inputs = json.loads((out_no_inputs / "report.json").read_text(encoding="utf-8"))
    assert rep_no_inputs["meta"]["chunk_size"] == 64
    assert "chunk_leakage" not in rep_no_inputs["heldout_aggregate"]

    # Invalid --chunk-size values fail early with exit 2 and a single error line.
    for bad in ("0", "-8"):
        capsys.readouterr()
        code = _exit_code([
            "score", "--meshes", str(tmp_path / "nope"), "--patches", str(tmp_path / "x"),
            "--out", str(tmp_path / "y"), "--chunk-size", bad,
        ])
        err = capsys.readouterr().err
        assert code == 2
        assert err.startswith("error: ") and "--chunk-size" in err
        assert "Traceback" not in err

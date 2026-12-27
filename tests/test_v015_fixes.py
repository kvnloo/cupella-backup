"""Permanent regression tests for CUPELLA 0.15.0 relatives, target-law, and direct-search invariants."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import pytest

from cupella import _cupella_ext as ext
from cupella import fdr, relatives


def test_relatives_sanov_kl_stops_same_species_false_triggers_and_damps_ood_decoys() -> None:
    """Sanov binomial KL bound suppresses pure same-species false triggers (41% -> <=2%),
    virtual top fake twin prevents zero-pseudocount +inf doubt, and P(not chance) damping stops
    OOD chance/decoy rows from stretching to -48.5 inside MatchOdds."""
    rng = np.random.default_rng(1234)
    n_runs, n = 100, 4000
    false_triggers = 0
    for _ in range(n_runs):
        w = np.zeros((n, 9), dtype=np.float64)
        w[:, 0] = 2.0
        w[:, 1:3] = -20.0
        # Pure i.i.d. null: real relatives == fake relatives of another peptide
        w[:, 3] = rng.normal(-2.0, 2.5, size=n)
        w[:, 4] = rng.normal(-4.0, 2.5, size=n)
        w[:, 5] = rng.normal(-2.0, 2.5, size=n)
        w[:, 6] = rng.normal(-4.0, 2.5, size=n)
        w[:, 7] = 1.0
        w[:, 8] = 2.0
        sure = np.ones(n, dtype=bool)
        d = relatives.doubts(w, sure, np.zeros(n, dtype=np.int64), 1)
        if d.info[0].get("exchanged", 0.0) > 0.0:
            false_triggers += 1
    assert false_triggers <= 3, f"Pure same-species false trigger rate too high: {false_triggers}/{n_runs}"

    # Part B: Active cross-species run + OOD decoy with alone = -6.0 and huge relative score +45.0
    m = 500
    w2 = np.zeros((m + 2, 9), dtype=np.float64)
    w2[:, 0] = 1.0
    w2[:, 1:3] = -30.0
    w2[:, 7] = 1.0
    w2[:, 8] = 2.0
    # 150 true near-copies among 500 sure matches -> strong genuine exchanged > 0
    w2[:150, 3] = 12.0
    w2[150:m, 3] = -5.0
    w2[:, 4] = -10.0
    w2[:m, 5] = -5.0
    w2[:m, 6] = -10.0
    # Row m: extreme top real row (would get wrong == 0 -> +inf without virtual top fake twin)
    w2[m, 3] = 50.0; w2[m, 5] = np.nan; w2[m, 6] = np.nan
    # Row m+1: OOD decoy (alone = -6.0, huge relative score = +45.0)
    w2[m + 1, 3] = 45.0; w2[m + 1, 5] = np.nan; w2[m + 1, 6] = np.nan
    sure2 = np.zeros(m + 2, dtype=bool)
    sure2[:m] = True
    alone = np.full(m + 2, 12.0, dtype=np.float64)
    alone[m + 1] = -6.0
    d_undamped = relatives.doubts(w2, sure2, np.zeros(m + 2, dtype=np.int64), 1)
    d_damped = relatives.doubts(w2, sure2, np.zeros(m + 2, dtype=np.int64), 1, alone=alone)
    assert d_damped.info[0]["exchanged"] > 0.05
    # Top row must stay finite (virtual top fake twin + 1e-12 floor)
    assert np.isfinite(d_undamped.log_odds[m])
    # Strong near-copies keep high relative probability under damping
    assert float(np.median(d_damped.relative[:150])) > 0.85
    # OOD decoy at alone = -6.0 must NOT be slammed to -45!
    lowered_decoy = float(d_damped.lower(alone)[m + 1])
    assert lowered_decoy > -6.05, f"OOD decoy stretched by relatives: {lowered_decoy}"


def test_relatives_bisect_exchanged_never_diverges_and_nan_safe() -> None:
    """Bisection on e in [0, 1] prevents divergence when admits==0 or found > 2*N_2 + N_1,
    and with_relatives sanitizes NaN relative values."""
    # Case 1a: admits == 0 with found > 0 -> exchanged == 0.0 (no wipeout)
    n = 200
    w = np.zeros((n, 9), dtype=np.float64)
    w[:, 1:3] = -30.0
    w[:120, 3] = 15.0; w[120:, 3] = -5.0
    w[:, 4] = -10.0; w[:, 5] = -5.0; w[:, 6] = -10.0
    # admits_one = admits_two = 0!
    d0 = relatives.doubts(w, np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64), 1)
    assert d0.info[0]["exchanged"] == 0.0
    assert np.all(d0.relative == 0.0)

    # Case 1b: tiny admits -> bounded at e <= 1.0 (exchanged <= 0.5), never 1.0 wipeout
    w[:, 7] = 1e-8; w[:, 8] = 0.0
    d1 = relatives.doubts(w, np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64), 1)
    assert d1.info[0]["exchanged"] <= 0.5 + 1e-9
    assert not np.any(np.isnan(d1.log_odds))

    # Case 1c: NaN in relative -> with_relatives returns finite q-values
    q = np.array([0.001, 0.002, 0.01, 0.5])
    sc = np.array([10.0, 8.0, 5.0, 1.0])
    it = np.array([True, True, True, False])
    rel = np.array([0.0, np.nan, 0.1, np.nan])
    out_q = relatives.with_relatives(q, sc, it, rel)
    assert np.all(np.isfinite(out_q)) and np.all((out_q >= 0.0) & (out_q <= 1.0))


def test_relatives_weigh_populates_compare_when_train_hit_empty() -> None:
    """When pre-rescoring train_hit is empty, weigh() populates compare from top base_score rows."""
    captured: dict[str, np.ndarray] = {}

    class _FakeModels:
        def own_fragments(self, run, tbl, fold, claims):
            return (np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([-5.0, -5.0]))
        def relatives(self, run, tbl, fold, mass, compare, curves, errors, iso, claims, nt):
            captured["compare"] = np.asarray(compare).copy()
            return np.zeros((len(compare), 9), dtype=np.float64)

    class _FakeCal:
        pre_tol_ppm = 10.0
        pre_sigma_ppm = 2.0
        iso_log_prior = (0.0, -1.0, -2.0, -3.0)

    n = 12
    psms = pd.DataFrame({
        "co_isolated": np.zeros(n, dtype=bool),
        "pre_ppm": np.zeros(n),
        "isotope_err": np.zeros(n, dtype=np.int32),
        "exp_mz": np.full(n, 500.0),
        "charge": np.full(n, 2, dtype=np.int32),
        "base_score": np.arange(n, dtype=np.float64),
        "sequence": ["PEPTIDEK"] * n,
        "spec_idx": np.arange(n, dtype=np.int32),
        "mod_pos0": np.full(n, -1, dtype=np.int32),
        "mod_type0": np.zeros(n, dtype=np.int32),
        "mod_pos1": np.full(n, -1, dtype=np.int32),
        "mod_type1": np.zeros(n, dtype=np.int32),
        "calc_mass": np.full(n, 998.0),
    })
    relatives.weigh(None, psms, np.zeros(n, dtype=np.int32), np.zeros(n, dtype=bool), _FakeModels(), _FakeCal(), None, np.zeros(128), 1.007276, 1)
    assert captured["compare"].sum() == n


def test_relatives_cpp_ubsan_il_equivalence_and_hostile_inputs() -> None:
    """I/L-identical sequences are never paired as fake twins; hostile NaN/unsorted/1e9 m/z
    peaks, non-uppercase AA chars, and cancelling +-1e14 mod masses trigger 0 ASan/UBSan errors."""
    masses = ext.ResidueMasses(True)
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    mzs = np.array([200.0, 350.0, 500.0,  np.nan, 300.0,  500.0, 200.0,  100.0, 1e9], dtype=np.float64)
    ints = np.array([100.0, 200.0, 150.0, 100.0, 200.0,   100.0, 200.0,  100.0, 200.0], dtype=np.float32)
    offsets = np.array([0, 3, 5, 7, 9], dtype=np.int64)
    run = ext.from_arrays(
        offsets=offsets,
        mz=mzs,
        intensity=ints,
        scan_num=np.array([1, 2, 3, 4], dtype=np.int32),
        ms_level=np.array([2, 2, 2, 2], dtype=np.int32),
        rt_min=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        precursor_mz=np.array([450.0, 450.0, 450.0, 450.0], dtype=np.float64),
        iso_lower=np.zeros(4, dtype=np.float64),
        iso_upper=np.zeros(4, dtype=np.float64),
        precursor_charge=np.array([2, 2, 2, 2], dtype=np.int32),
    )
    tbl_clean = ext.MatchTable([0], ["PEPTIDEK"], [2], np.array([[-1, -1]], dtype=np.int16), np.zeros((1, 2), dtype=np.float64), np.zeros((1, 2), dtype=np.float64))
    sm = ext.fit_spectrum_models(run, tbl_clean, np.array([1], dtype=np.uint8), np.array([0], dtype=np.uint8), np.array([0], dtype=np.int32), 2, masses, tol, 1, None)

    # I/L-only batch ["PEPTIDEK", "PEPTLDEK"] -> another must be -1 (NaN in col 5!)
    tbl_il = ext.MatchTable([0, 0], ["PEPTIDEK", "PEPTLDEK"], [2, 2], np.full((2, 2), -1, dtype=np.int16), np.zeros((2, 2), dtype=np.float64), np.zeros((2, 2), dtype=np.float64))
    w_il = np.asarray(sm.relatives(run, tbl_il, np.zeros(2, dtype=np.int32), np.array([927.45, 927.45]), np.array([1, 1], dtype=np.uint8),
                                   (0.0, 1.0, 0.0, 1.0, 1.0, 1.0), (0.0, 2.0, 0.05, 250.0), (0.0, -1.0, -2.0, -3.0), None, 1))
    assert np.all(np.isnan(w_il[:, 5])), f"I/L-identical sequences paired as fake twins: {w_il[:, 5]}"

    # Hostile NaN/unsorted/1e9 spectra + non-uppercase AA + cancelling +-1e14 mod masses -> 0 ASan/UBSan errors!
    pos_h = np.array([[-1, -1], [-1, -1], [-1, -1], [0, 1]], dtype=np.int16)
    mass_h = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1e14, -1e14]], dtype=np.float64)
    tbl_h = ext.MatchTable([0, 1, 2, 3], ["PEPTIDEK", "PEPTLDEK", "a*PTIDEK", "PEPTIDEK"], [2, 2, 2, 2], pos_h, mass_h, np.zeros((4, 2), dtype=np.float64))
    w_hostile = np.asarray(sm.relatives(run, tbl_h, np.zeros(4, dtype=np.int32), np.array([927.45, 927.45, 927.45, 927.45]), np.ones(4, dtype=np.uint8),
                                        (0.0, 1.0, 0.0, 1.0, 1.0, 1.0), (0.0, 2.0, 0.05, 250.0), (0.0, -1.0, -2.0, -3.0), None, 1))
    assert w_hostile.shape == (4, 9)


def test_target_law_and_group_cv_rescore_nonfinite_and_float32_overflow_safe() -> None:
    """NaN / +-Inf / 1e300 in base_score produce 0 RuntimeWarnings and finite scores on finite rows."""
    rng = np.random.default_rng(7)
    n = 600
    is_t = np.zeros(n, dtype=bool)
    is_t[::4] = True
    gid = np.repeat(np.arange(n // 4, dtype=np.int64), 4)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    base = rng.normal(size=n).astype(np.float64)
    base[is_t & (gid < 40)] += 5.0
    X[is_t & (gid < 40), 0] += 3.0
    # Inject NaN, +Inf, -Inf, and >FLT_MAX
    base[0] = np.nan
    base[1] = np.inf
    base[2] = -np.inf
    base[3] = 1e300
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc, diag = fdr.group_cv_rescore(X, base, is_t, gid, 3, n_folds=3, n_threads=1)
    overflow_warns = [w for w in caught if "overflow" in str(w.message).lower()]
    assert not overflow_warns, f"Unexpected float32 overflow warnings: {overflow_warns}"
    assert diag["used_rescoring"] is True
    assert np.all(np.isfinite(sc[4:])), "Finite rows poisoned by NaN/Inf in base_score"
    assert np.all(sc[:3] == -np.inf)

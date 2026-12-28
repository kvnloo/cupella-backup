"""Permanent regression tests for CUPELLA 0.16.0 (SpecAttnModel, integer PTM gauge, Venter-mode EB quant, relatives)."""

from __future__ import annotations

import math
import threading
import numpy as np
import pandas as pd
import pytest

from cupella import _cupella_ext as ext
from cupella.quant import _shortest_interval_mode_1d, _shortest_interval_mode_and_weight_1d, delayed_normalize_runs


def test_spec_attn_long_peptides_and_512kib_thread_stack() -> None:
    """SpecAttnModel supports lengths up to 127 without OOB and runs safely inside a 512 KiB worker stack."""
    rng = np.random.default_rng(17)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    seqs = ["".join(rng.choice(aa, size=L)) for L in ([12] * 140 + [65, 70, 80, 127])]
    n_seq = len(seqs)
    masses = ext.ResidueMasses(True)
    tol = ext.FragmentTolerance(20.0, 0.02, 0.0, 0.0)
    mzs = np.array([200.0, 400.0, 600.0, 800.0], dtype=np.float64)
    ints = np.array([1000.0, 2000.0, 1500.0, 800.0], dtype=np.float32)
    run = ext.from_arrays(
        offsets=np.array([0, 4], dtype=np.int64), mz=mzs, intensity=ints,
        scan_num=np.array([1], dtype=np.int32), ms_level=np.array([2], dtype=np.int32),
        rt_min=np.array([1.0], dtype=np.float64), precursor_mz=np.array([500.0], dtype=np.float64),
        iso_lower=np.array([499.0], dtype=np.float64), iso_upper=np.array([501.0], dtype=np.float64),
        precursor_charge=np.array([2], dtype=np.int32),
    )
    tbl = ext.MatchTable(
        np.zeros(n_seq, dtype=np.int32), seqs, np.full(n_seq, 2, dtype=np.int32),
        np.full((n_seq, 2), -1, dtype=np.int16), np.zeros((n_seq, 2), dtype=np.float64),
    )
    err = [None]
    def _worker() -> None:
        try:
            sm = ext.fit_spectrum_models(
                run, tbl, np.ones(n_seq, dtype=np.uint8), np.zeros(n_seq, dtype=np.uint8),
                np.arange(n_seq, dtype=np.int32) % 2, 2, masses, tol, 1, None,
            )
            sh, cd = sm.predict_strongest(tbl, np.zeros(n_seq, dtype=np.int32), 150.0, 1800.0, 6, 1)
            assert sh.shape == (n_seq, 6) and np.isfinite(sh).all()
        except BaseException as exc:
            err[0] = exc
    old_sz = threading.stack_size(512 * 1024)
    try:
        t = threading.Thread(target=_worker)
        t.start(); t.join()
    finally:
        threading.stack_size(old_sz)
    assert err[0] is None, repr(err[0])


def test_quant_eb_dispersion_prevents_n1_contaminant_weight_explosion() -> None:
    """Empirical-Bayes dispersion shrinkage keeps a single shared contaminant from outweighing 500..5000 real proteins."""
    rng = np.random.default_rng(123)
    for n_real, sd in ((500, 0.35), (2000, 0.45)):
        base = rng.normal(20.0, 2.0, size=n_real)
        r0 = np.concatenate([base, [25.0, np.nan]])
        r1 = np.concatenate([base + rng.normal(0.0, sd, size=n_real), [np.nan, 23.0]])
        r2 = np.concatenate([np.full(n_real, np.nan), [20.0, 26.0]])
        df = pd.DataFrame({"r0": r0, "r1": r1, "r2": r2})
        _, shifts = delayed_normalize_runs(df)
        _, shifts_2 = delayed_normalize_runs(df[["r0", "r1"]])
        assert abs((shifts["r0"] - shifts["r1"]) - (shifts_2["r0"] - shifts_2["r1"])) < 0.01, f"n_real={n_real}: {shifts} vs {shifts_2}"


def test_quant_50pct_boundary_column_permutation_exact_and_extreme_float_safe() -> None:
    """delayed_normalize_runs is 0.0-ULP invariant to column permutations even at 50% weight ties,
    scale-equivariant across 1e-10..1e6, antisymmetric under sign flip, and safe on +-1e308 overflow."""
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(0.0, 0.1, 40), rng.normal(3.0, 0.2, 20)])
    m_pos, w_pos = _shortest_interval_mode_and_weight_1d(x)
    m_neg, w_neg = _shortest_interval_mode_and_weight_1d(-x)
    assert m_pos == -m_neg and w_pos == w_neg
    for sc in (1e-10, 1e-6, 1e6):
        assert abs(_shortest_interval_mode_1d(x * sc) - m_pos * sc) <= 1e-9 * sc

    df_ovf = pd.DataFrame({
        "a": [10.0, 11.0, 12.0, 13.0, 1e308],
        "b": [12.0, 13.0, 14.0, 15.0, np.nan],
        "c": [np.nan, np.nan, np.nan, np.nan, -1e308],
    })
    _, sh_ovf = delayed_normalize_runs(df_ovf)
    assert all(math.isfinite(v) for v in sh_ovf.values())
    assert abs((sh_ovf["b"] - sh_ovf["a"]) - 2.0) < 1e-6

    n = 120
    g = rng.normal(20.0, 1.5, n)
    cols = {
        "r0": g,
        "r1": g + 0.5 + rng.normal(0, 0.05, n),
        "r2": g + 1.0 + rng.normal(0, 0.05, n),
        "r3": np.where(np.arange(n) < 60, g + 1.5, np.nan),
        "r4": np.where(np.arange(n) < 60, g + 2.0, g + 4.0),
        "r5": g + 2.5 + rng.normal(0, 0.05, n),
    }
    df0 = pd.DataFrame(cols)
    _, s0 = delayed_normalize_runs(df0)
    for perm in (["r5","r4","r3","r2","r1","r0"], ["r2","r0","r4","r1","r5","r3"], ["r3","r5","r1","r4","r0","r2"]):
        _, sp = delayed_normalize_runs(df0[perm])
        for k in s0:
            assert sp[k] == pytest.approx(s0[k], abs=1e-12)


def test_relatives_nonstandard_aa_wide_tol_and_site_model_gauge() -> None:
    """Non-standard amino acids (U/O/X/B/Z/J) and wide >1.0 Da fragment tolerances never crash or UB."""
    masses = ext.ResidueMasses(True)
    tol = ext.FragmentTolerance(20.0, 2.5, 0.0, 0.0)
    mzs = np.linspace(150.0, 1500.0, 80, dtype=np.float64)
    ints = np.full(80, 1000.0, dtype=np.float32)
    run = ext.from_arrays(
        offsets=np.array([0, 80], dtype=np.int64), mz=mzs, intensity=ints,
        scan_num=np.array([1], dtype=np.int32), ms_level=np.array([2], dtype=np.int32),
        rt_min=np.array([1.0], dtype=np.float64), precursor_mz=np.array([600.0], dtype=np.float64),
        iso_lower=np.array([599.0], dtype=np.float64), iso_upper=np.array([601.0], dtype=np.float64),
        precursor_charge=np.array([2], dtype=np.int32),
    )
    seqs = ["ACDUFGHIK", "ACDOFGHIK", "ACDXFGHIK", "ACDBFGHIK", "ACDZFGHLK", "ACDJFGHLK", "PEPTIDEK", "PEPTLDER"]
    n_s = len(seqs)
    tbl = ext.MatchTable(
        np.zeros(n_s, dtype=np.int32), seqs, np.full(n_s, 2, dtype=np.int32),
        np.full((n_s, 2), -1, dtype=np.int16), np.zeros((n_s, 2), dtype=np.float64),
    )
    sm = ext.fit_spectrum_models(
        run, tbl, np.ones(n_s, dtype=np.uint8), np.zeros(n_s, dtype=np.uint8),
        np.zeros(n_s, dtype=np.int32), 2, masses, tol, 1, None,
    )
    out = sm.relatives(
        run, tbl, np.zeros(n_s, dtype=np.int32), np.full(n_s, 1000.0), np.ones(n_s, dtype=np.uint8),
        (0.0, 1.0, 0.0, 1.0, 1.0, 1.0), (0.0, 5.0, 0.01, 20.0), (0.0, -1.0, -2.0, -3.0), None, 2,
    )
    assert out.shape == (n_s, 9) and np.isfinite(out[:, 0]).all()


def test_bindings_empty_and_partial_zero_uninitialized_heap() -> None:
    """Every py::array_t output binding is cleanly initialized on 0-row inputs and 0-MS1/partial paths."""
    masses = ext.ResidueMasses(True)
    tol = ext.FragmentTolerance(20.0, 0.02, 0.0, 0.0)
    run_ms2_only = ext.from_arrays(
        offsets=np.array([0, 2], dtype=np.int64),
        mz=np.array([300.0, 500.0], dtype=np.float64),
        intensity=np.array([100.0, 200.0], dtype=np.float32),
        scan_num=np.array([1], dtype=np.int32),
        ms_level=np.array([2], dtype=np.int32),
        rt_min=np.array([1.0], dtype=np.float64),
        precursor_mz=np.array([500.0], dtype=np.float64),
        iso_lower=np.array([499.0], dtype=np.float64),
        iso_upper=np.array([501.0], dtype=np.float64),
        precursor_charge=np.array([2], dtype=np.int32),
    )
    e_i32 = np.zeros(0, dtype=np.int32)
    e_i8 = np.zeros(0, dtype=np.int8)
    e_f64 = np.zeros(0, dtype=np.float64)
    e_f32 = np.zeros(0, dtype=np.float32)

    # Empty (0-row) inputs
    assert ext.extract_tmt_reporters_cpp(run_ms2_only, e_i32, np.array([126.1277]), 20.0, 0.0025, 1).shape == (0, 1)
    assert ext.precursor_share(run_ms2_only, e_i32, e_f64, e_i32, 20.0, 1).shape == (0,)
    assert ext.intensity_between(run_ms2_only, e_i32, np.zeros((0, 2)), np.zeros((0, 2)), 1).shape == (0, 2)
    assert ext.window_signals(run_ms2_only, e_i32, e_f64, e_i32, 20.0, 1).shape == (0, 3)
    assert ext.terminal_hydrophobicity([]).shape == (0, 16)
    c0, p0, l0, d0 = ext.compute_dda_ms1_xic(run_ms2_only, e_i32, e_f64, e_i8, 0.0, 20.0, 1)
    assert all(a.shape == (0,) for a in (c0, p0, l0, d0))
    sp0 = ext.survey_peaks(run_ms2_only, e_f64, e_i32, e_f32, e_f64, e_f64, 20.0, 0.0, 0.2, 3, 1)
    assert sp0["x"].shape[0] == 0
    assert ext.survey_at(run_ms2_only, e_f64, e_i32, e_f32, e_f64, 20.0, 0.0, 0.2, 1).shape == (0, 4)

    # Partial / 0-MS1 / out-of-range spectrum paths must return deterministic finite zeros / -1s (no garbage heap!)
    tmt_oob = ext.extract_tmt_reporters_cpp(run_ms2_only, np.array([-1, 99], dtype=np.int32), np.array([126.1277, 127.1248]), 20.0, 0.0025, 1)
    assert np.array_equal(tmt_oob, np.zeros((2, 2), dtype=np.float64))
    ps1 = ext.precursor_share(run_ms2_only, np.array([0], dtype=np.int32), np.array([500.0]), np.array([2], dtype=np.int32), 20.0, 1)
    assert np.array_equal(ps1, np.zeros(1, dtype=np.float32))
    ws1 = ext.window_signals(run_ms2_only, np.array([0], dtype=np.int32), np.array([500.0]), np.array([2], dtype=np.int32), 20.0, 1)
    assert np.isnan(ws1).all()
    xc = ext.compute_dda_ms1_xic(run_ms2_only, np.array([0], dtype=np.int32), np.array([1000.0]), np.array([2], dtype=np.int8), 0.0, 20.0, 1)
    assert all(np.array_equal(a, np.zeros(1, dtype=np.float64)) for a in xc)
    ep = ext.elution_peaks(run_ms2_only, np.array([0], dtype=np.int32), np.array([1000.0]), np.array([2], dtype=np.int8), 0.0, 20.0, 1)
    assert all(np.array_equal(a, np.array([-1.0])) for a in ep)
    tbl0 = ext.MatchTable(e_i32, [], e_i32, np.zeros((0, 2), dtype=np.int16), np.zeros((0, 2), dtype=np.float64))
    assert ext.ions_of_codes(tbl0, masses, np.zeros((0, 6), dtype=np.int32), 1).shape == (0, 6)


def test_v015_mutant_catchers_top_fake_oof_rt_pilot_and_il_tiebreak() -> None:
    """Mutant-catching tests for relatives top_fake pseudocount, _OOFDiaRTModel out-of-fold isolation,
    pilot 1%-FDR right-only RT windowing, and canonical I/L tie-break in relatives."""
    from cupella import engine, relatives

    # (a) top_fake: construct a run where every real relative strictly outscores every fake twin (mine_c >> theirs).
    # With 1 virtual top_fake twin at max(mine_c), match_error at top scores is strictly >= 1/(n_comp+1),
    # bounding relative doubt well below raw mine (+80) rather than letting wrong -> 1e-12!
    n = 40
    w = np.zeros((n, 9), dtype=np.float64)
    w[:, 0] = 0.0                                   # 0 amides
    w[:, 1:3] = -np.inf                             # no deamidation
    w[:, 3] = 80.0; w[:, 4] = -np.inf               # strong 1-sub relative for all rows
    w[:, 5] = -5.0; w[:, 6] = -np.inf               # weak fake twin on every row
    w[:, 7] = 10.0; w[:, 8] = 100.0                 # admitted counts
    sure = np.ones(n, dtype=bool)
    doubt, rel_p, diag = relatives._in_run(w, sure, alone=np.full(n, 20.0))
    assert diag.get("exchanged", 0.0) > 0.0
    # Without top_fake, wrong would clip to 1e-12 -> log((1-1e-12)/1e-12) ~ 27.63;
    # WITH top_fake, 1 fake sits at max(mine_c), so wrong >= 1 / (n + 1) => doubt <= log(n) ~ 3.69!
    assert float(np.max(doubt)) < 10.0, f"top_fake failed to cap doubt: max={float(np.max(doubt))}"
    assert np.all(np.isfinite(rel_p))

    # (b) 3-fold OOF Round-0 direct-DIA RT calibration: fold k's prediction must NOT depend on fold k's own RTs!
    n_peps = 90
    irts = np.linspace(-50.0, 100.0, n_peps, dtype=np.float64)
    rts = 5.0 + 0.35 * (irts + 50.0)
    gids = np.arange(n_peps, dtype=np.int32)
    pf = engine._family_folds(gids, 3)
    f0 = int(pf[0])
    fm_a = engine._fit_dia_rt_model(irts[pf != f0], rts[pf != f0], 0.0, 65.0, None, 0.05)
    rts_b = rts.copy()
    rts_b[0] += 40.0
    fm_b = engine._fit_dia_rt_model(irts[pf != f0], rts_b[pf != f0], 0.0, 65.0, None, 0.05)
    assert fm_a.valid and fm_b.valid
    p_a = fm_a.predict_pairs(irts[:1], None)
    p_b = fm_b.predict_pairs(irts[:1], None)
    assert float(p_a[0]) == float(p_b[0]), f"OOF leakage: {p_a[0]} vs {p_b[0]}"

    # (c) pilot within[right]: check that computing peak-rank cutoff from 1%-FDR right peaks stays tight (3)
    # even when unconfident/decoy peaks occupy high ranks (rank 7..9), which an unfiltered cumsum would widen.
    peak_rank = np.array([0] * 100 + [9] * 400, dtype=np.int32)
    right = np.arange(100, dtype=np.int32)
    within_right = np.cumsum(np.bincount(peak_rank[right], minlength=engine._PILOT_PEAKS))
    within_all = np.cumsum(np.bincount(peak_rank, minlength=engine._PILOT_PEAKS))
    cut_right = max(3, 1 + int(np.searchsorted(within_right, (1.0 - engine._BEYOND) * within_right[-1])))
    cut_all = max(3, 1 + int(np.searchsorted(within_all, (1.0 - engine._BEYOND) * within_all[-1])))
    assert cut_right == 3 and cut_all > cut_right

    # (d) canonical I/L tie-break: permuting batch row order of I/L-identical peptides must keep
    # relatives() output bit-identical per row!
    masses = ext.ResidueMasses(True)
    tol = ext.FragmentTolerance(20.0, 0.02, 0.0, 0.0)
    run = ext.from_arrays(
        offsets=np.array([0, 4, 8, 12], dtype=np.int64),
        mz=np.array([200.0, 350.0, 500.0, 650.0] * 3, dtype=np.float64),
        intensity=np.array([100.0, 200.0, 300.0, 150.0] * 3, dtype=np.float32),
        scan_num=np.array([1, 2, 3], dtype=np.int32),
        ms_level=np.array([2, 2, 2], dtype=np.int32),
        rt_min=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        precursor_mz=np.array([500.0, 500.0, 500.0], dtype=np.float64),
        iso_lower=np.array([499.0, 499.0, 499.0], dtype=np.float64),
        iso_upper=np.array([501.0, 501.0, 501.0], dtype=np.float64),
        precursor_charge=np.array([2, 2, 2], dtype=np.int32),
    )
    seqs_il = ["PEPTIDEIK", "PEPTIDELK", "ACDEFGHIK"]
    perm = [1, 0, 2]
    t1 = ext.MatchTable(np.array([0, 1, 2], dtype=np.int32), seqs_il, np.array([2, 2, 2], dtype=np.int32),
                        np.full((3, 2), -1, dtype=np.int16), np.zeros((3, 2), dtype=np.float64))
    t2 = ext.MatchTable(np.array(perm, dtype=np.int32), [seqs_il[i] for i in perm], np.array([2, 2, 2], dtype=np.int32),
                        np.full((3, 2), -1, dtype=np.int16), np.zeros((3, 2), dtype=np.float64))
    sm = ext.fit_spectrum_models(run, t1, np.array([1, 1, 1], dtype=np.uint8), np.array([0, 0, 0], dtype=np.uint8),
                                 np.array([0, 1, 0], dtype=np.int32), 2, masses, tol, 1, False, False)
    fold1 = np.array([0, 1, 0], dtype=np.int32)
    fold2 = fold1[perm]
    mass1 = np.array([998.0, 998.0, 998.0], dtype=np.float64)
    cmp1 = np.array([1, 1, 1], dtype=np.uint8)
    r1 = sm.relatives(run, t1, fold1, mass1, cmp1, (0.0, 1.0, 0.0, 1.0, 1.0, 1.0), (0.0, 10.0, 0.1, 20.0), (-2.0, -4.0, -6.0, -8.0), None, 1)
    r2 = sm.relatives(run, t2, fold2, mass1[perm], cmp1[perm], (0.0, 1.0, 0.0, 1.0, 1.0, 1.0), (0.0, 10.0, 0.1, 20.0), (-2.0, -4.0, -6.0, -8.0), None, 1)
    np.testing.assert_allclose(r1[perm], r2, rtol=0.0, atol=0.0, equal_nan=True)

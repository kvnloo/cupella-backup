"""Adversarial regression tests for CUPELLA v0.13.0 (multirun alignment, Promise isolation, weighted HGB, acquisition mode, peak index, complete protein grouping)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella.calibration import detect_acquisition_mode
from cupella.engine import _odds_without_a_law
from cupella.evidence import Judge, learn_promise
from cupella.fdr import infer_protein_groups, multi_knockoff_qvalues
from test_per_run_q import _build_synthetic_library, _render_dia_run


def test_multirun_tail_align_continuity_and_sparse_blanks_no_wipeout() -> None:
    """Sparser runs (0, 1, 10, 29, 30 decoys) must never outrank a fuller run, tie target vs decoy at n_dec=1, or collapse n_dec=0."""
    rng = np.random.default_rng(7)
    n_t = 150
    n_d_full = 1000
    # Run 0: full run with 150 strong targets (+10) and 1000 decoys (~N(0,1))
    sc_0 = np.concatenate([rng.normal(10.0, 0.5, n_t), rng.normal(0.0, 1.0, n_d_full)])
    it_0 = np.concatenate([np.ones(n_t, dtype=bool), np.zeros(n_d_full, dtype=bool)])
    pid_0 = np.concatenate([np.arange(n_t, dtype=np.int64), np.arange(n_d_full, dtype=np.int64)])
    r_0 = np.zeros(sc_0.size, dtype=np.int32)

    # Runs 1..5: sparse noise runs with n_dec = 0, 1, 2, 10, 29
    scs, its, pids, runs = [sc_0], [it_0], [pid_0], [r_0]
    for ri, nd in enumerate([0, 1, 2, 10, 29], start=1):
        # Include 3 targets at 50, 5, 1 (with pair 0 owning the single decoy at -10 when nd==1)
        st = np.array([50.0, 5.0, 1.0], dtype=np.float64)
        sd = np.array([-10.0], dtype=np.float64) if nd == 1 else rng.normal(0.0, 1.0, nd)
        scs.append(np.concatenate([st, sd]))
        its.append(np.concatenate([np.ones(3, dtype=bool), np.zeros(nd, dtype=bool)]))
        pids.append(np.concatenate([np.array([0, 1, 2], dtype=np.int64), np.arange(nd, dtype=np.int64)]))
        runs.append(np.full(3 + nd, ri, dtype=np.int32))

    aligned = np.concatenate([_odds_without_a_law(*run) for run in zip(scs, its, pids)])
    run_arr = np.concatenate(runs)
    it_arr = np.concatenate(its)
    full_min_t = float(aligned[(run_arr == 0) & it_arr].min())
    # Run 1 (n_dec=0): strictly ordered targets, never collapsed to 1 constant!
    r1_t = aligned[(run_arr == 1) & it_arr]
    assert r1_t[0] > r1_t[1] > r1_t[2]
    # Run 2 (n_dec=1, pair 0 target=+50 vs own decoy=-10): strictly no tie!
    r2_sc = aligned[run_arr == 2]
    assert r2_sc[0] > r2_sc[3]
    # No sparse run decoy can ever beat the full run's +10 sigma targets!
    for ri in (2, 3, 4, 5):
        blank_d_max = float(aligned[(run_arr == ri) & (~it_arr)].max())
        assert blank_d_max < full_min_t + 0.05


def test_e2e_full_plus_five_sparse_blanks_zero_wipeout_zero_blank_calls(tmp_path: Path) -> None:
    """End-to-end [full, *5_sparse_blanks] must preserve real calls and emit 0 false calls from blank runs."""
    lib, peptides = _build_synthetic_library(tmp_path, n_prots=60, peps_per_prot=3, seed=19)
    full_p = tmp_path / "full.mzML"
    _render_dia_run(full_p, peptides[:120], seed=19, n_bg_peaks=40)
    blanks = []
    for k in range(5):
        bp = tmp_path / f"blank_{k}.mzML"
        _render_dia_run(bp, [], seed=100 + k, n_bg_peaks=320)
        blanks.append(bp)

    r_alone = cupella.search(full_p, library=lib, threads=2)
    r_joint = cupella.search([full_p, *blanks], library=lib, threads=2)
    n_alone = int((r_alone.psms["is_target"] & (r_alone.psms["precursor_q"] <= 0.01)).sum())
    j_glob = r_joint.psms[r_joint.psms["is_target"] & (r_joint.psms["precursor_q"] <= 0.01)]
    j_run = r_joint.psms[r_joint.psms["is_target"] & (r_joint.psms["run_precursor_q"] <= 0.01)]
    n_joint_full = int((j_glob["run_idx"] == 0).sum())
    n_joint_blank_run = int((j_run["run_idx"] > 0).sum())
    present_seqs = {p[0] for p in peptides[:120]}
    n_blank_absent_glob = int(((j_glob["run_idx"] > 0) & (~j_glob["sequence"].isin(present_seqs))).sum())
    assert n_alone >= 30, f"n_alone={n_alone}"
    assert n_joint_full >= int(0.85 * n_alone), f"n_alone={n_alone}, n_joint_full={n_joint_full}"
    assert n_joint_blank_run == 0, f"n_joint_blank_run={n_joint_blank_run}"
    assert n_blank_absent_glob == 0, f"n_blank_absent_glob={n_blank_absent_glob}"
    assert r_joint.diagnostics["nan_count"] == 0 and r_joint.diagnostics["inf_count"] == 0


def test_evidence_lot_no_zero_bin_explosion_and_weighted_hgb_parity() -> None:
    """Canonical IEEE-754 SplitMix64 e.lot eliminates all-zero-bin 8x explosion; weighted HGB matches repeated rows with start=None and is permutation-invariant above 200k rows."""
    rng = np.random.default_rng(123)
    # 1. All-zero-bin chance mass + distinct tiny continuous values must NOT collapse to lot == 0!
    n_pos, n_neg = 400, 8000
    x_pos = rng.normal(3.0, 0.8, size=(n_pos, 4)).astype(np.float32)
    x_neg = np.vstack([
        rng.uniform(0.0, 1e-4, size=(4000, 4)).astype(np.float32),
        rng.normal(0.0, 0.5, size=(4000, 4)).astype(np.float32),
    ])
    X = np.vstack([x_pos, x_neg])
    none = np.zeros((X.shape[0], 0), dtype=np.float32)
    rows = np.arange(X.shape[0], dtype=np.int32)
    y = np.concatenate([np.ones(n_pos, dtype=np.float32), np.zeros(n_neg, dtype=np.float32)])
    cols = np.arange(4, dtype=np.int32)
    ev = ext.fit_evidence(X, none, rows, y, cols, None, 2)
    lot_zero_frac = float(np.mean(ev.lot[n_pos:n_pos + 4000] % 8 == 0))
    assert 0.08 <= lot_zero_frac <= 0.17, f"All-zero-bin lot%8==0 skewed: {lot_zero_frac}"

    # 2. Exact point-mass fallback (all identical negative rows in non-zero bin -> never 0 negatives!)
    X_pm = np.vstack([np.full((60, 2), 3.0, dtype=np.float32), np.full((2000, 2), 1.0, dtype=np.float32)])
    j_pm = Judge(X_pm, np.zeros((X_pm.shape[0], 0), dtype=np.float32), np.arange(60, dtype=np.int32), np.arange(60, 2060, dtype=np.int32), np.array([0, 1], dtype=np.int32), None, 7, 2)
    sc_pm = j_pm(np.array([0, 100], dtype=np.int32))
    assert np.all(np.isfinite(sc_pm)) and sc_pm[0] > sc_pm[1] + 1.0

    # 3. Weighted HGB with start=None and min_samples_leaf=40 matches repeated rows cleanly!
    Xw = rng.normal(size=(600, 4)).astype(np.float32)
    yw = (Xw[:, 0] + 0.5 * Xw[:, 1] + rng.normal(0, 0.8, 600) > 0.5).astype(np.float32)
    w = np.where(yw > 0.5, 1, 4).astype(np.int32)
    X_rep = np.repeat(Xw, w, axis=0)
    y_rep = np.repeat(yw, w)
    none_w = np.zeros((Xw.shape[0], 0), dtype=np.float32)
    none_r = np.zeros((X_rep.shape[0], 0), dtype=np.float32)
    t_w = ext.fit_hgb_indexed_cpp(Xw, none_w, np.arange(600, dtype=np.int32), yw, cols, 15, 0.2, 5.0, 3, 7, 40, 11, 2, None, 1.0, w.astype(np.float32))
    t_r = ext.fit_hgb_indexed_cpp(X_rep, none_r, np.arange(X_rep.shape[0], dtype=np.int32), y_rep, cols, 15, 0.2, 5.0, 3, 7, 40, 11, 2, None, 1.0, None)
    sw = ext.score_hgb_trees_indexed(Xw, none_w, np.arange(600, dtype=np.int32), *t_w, 2)
    sr = ext.score_hgb_trees_indexed(Xw, none_w, np.arange(600, dtype=np.int32), *t_r, 2)
    assert abs(t_w[-1] - t_r[-1]) < 1e-9  # exact weighted logistic baseline!
    assert float(np.median(np.abs(sw - sr))) < 0.15 and float(np.corrcoef(sw, sr)[0, 1]) > 0.99

    # 4. Row-permutation invariance above kSubCap=200,000 rows!
    n_big = 210_000
    Xb = rng.normal(size=(n_big, 3)).astype(np.float32)
    yb = (Xb[:, 0] > 1.5).astype(np.float32)
    perm = rng.permutation(n_big)
    nb = np.zeros((n_big, 0), dtype=np.float32)
    cb = np.arange(3, dtype=np.int32)
    tb1 = ext.fit_hgb_indexed_cpp(Xb, nb, np.arange(n_big, dtype=np.int32), yb, cb, 5, 0.3, 10.0, 3, 7, 40, 5, 2, None, 1.0, None)
    tb2 = ext.fit_hgb_indexed_cpp(Xb[perm], nb, np.arange(n_big, dtype=np.int32), yb[perm], cb, 5, 0.3, 10.0, 3, 7, 40, 5, 2, None, 1.0, None)
    sb1 = ext.score_hgb_trees_indexed(Xb, nb, np.arange(1000, dtype=np.int32), *tb1, 2)
    sb2 = ext.score_hgb_trees_indexed(Xb, nb, np.arange(1000, dtype=np.int32), *tb2, 2)
    assert float(np.max(np.abs(sb1 - sb2))) < 1e-6


def test_detect_acquisition_mode_15_regimes() -> None:
    """Order + concentration + coverage detector cleanly separates 300w Astral (2+ cycles), staggered DIA, AIF from PRM, HCD+CID+ETD triplet DDA, and low-complexity DDA."""
    def _meta(los, his):
        return {"ms_level": np.full(len(los), 2, dtype=np.int32), "iso_lower": np.asarray(los, dtype=np.float64), "iso_upper": np.asarray(his, dtype=np.float64)}

    # 1. 300-window 2 Th Astral DIA (2 cycles = 600 scans & 10 cycles)
    w_lo = 380.0 + 2.0 * np.arange(300)
    w_hi = w_lo + 2.0
    assert detect_acquisition_mode(_meta(np.tile(w_lo, 2), np.tile(w_hi, 2))) == "dia"
    assert detect_acquisition_mode(_meta(np.tile(w_lo, 10), np.tile(w_hi, 10))) == "dia"
    # 2. Staggered DIA (2x150 windows x 4 Th)
    st_lo = np.concatenate([380.0 + 4.0 * np.arange(150), 382.0 + 4.0 * np.arange(150)])
    assert detect_acquisition_mode(_meta(np.tile(st_lo, 4), np.tile(st_lo + 4.0, 4))) == "dia"
    # 3. AIF (1 wide window 400..1200) vs single-target PRM (1 narrow window 500..501.4)
    assert detect_acquisition_mode(_meta(np.full(50, 400.0), np.full(50, 1200.0))) == "dia"
    assert detect_acquisition_mode(_meta(np.full(50, 500.0), np.full(50, 501.4))) == "dda"
    # 4. HCD+CID+ETD triplet DDA (3 consecutive scans per random precursor) -> DDA!
    rng = np.random.default_rng(42)
    p_lo = rng.uniform(400.0, 1000.0, 2000)
    assert detect_acquisition_mode(_meta(np.repeat(p_lo, 3), np.repeat(p_lo + 1.6, 3))) == "dda"
    # 5. Targeted PRM (25 isolated 1.4-Da windows across 400..1100 cycled 20x) -> DDA!
    prm_lo = np.linspace(400.0, 1100.0, 25)
    assert detect_acquisition_mode(_meta(np.tile(prm_lo, 20), np.tile(prm_lo + 1.4, 20))) == "dda"
    # 6. Low-complexity synthetic-pool / BSA / blank DDA (random picks among 20 fixed ions) -> DDA!
    pool = np.linspace(400.0, 1000.0, 20)
    idx = rng.integers(0, 20, size=2000)
    assert detect_acquisition_mode(_meta(pool[idx], pool[idx] + 1.6)) == "dda"
    # 7. Non-finite hi (+inf) -> DDA!
    assert detect_acquisition_mode(_meta(np.full(40, 400.0), np.full(40, np.inf))) == "dda"


def test_dia_peak_index_zero_intensity_and_huge_signal_no_nan() -> None:
    """Zero-intensity centroids (0.0f) and huge finite float32 signals (8e37f) must never produce NaN/Inf features or std::sort UB."""
    n_scans = 10
    ms_level = np.array([1 if i % 2 == 0 else 2 for i in range(n_scans)], dtype=np.int32)
    rt = np.linspace(1.0, 2.0, n_scans, dtype=np.float32)
    iso_lo = np.where(ms_level == 2, 490.0, 0.0).astype(np.float32)
    iso_hi = np.where(ms_level == 2, 510.0, 0.0).astype(np.float32)
    mzs, ints, mobs, offs = [], [], [], [0]
    for s in range(n_scans):
        if ms_level[s] == 1:
            # Include two 0.0f MS1 peaks + real peak
            mzs.extend([500.0, 500.0001, 500.0002])
            ints.extend([0.0, 0.0, 1e5])
            mobs.extend([0.95, 0.95, 0.95])
        else:
            # Include 0.0f peak + huge 8e37f peak at +10 ppm offset + regular peaks
            mzs.extend([300.003, 400.004, 500.005, 600.0])
            ints.extend([8e37, 5e4, 5e4, 0.0])
            mobs.extend([0.95, 0.95, 0.95, 0.95])
        offs.append(len(mzs))
    run = ext.from_arrays(
        np.array(offs, dtype=np.int64), np.array(mzs, dtype=np.float64), np.array(ints, dtype=np.float32),
        np.arange(n_scans, dtype=np.int32), ms_level.astype(np.uint8), rt,
        np.where(ms_level == 2, 500.0, 0.0).astype(np.float64), iso_lo.astype(np.float64), iso_hi.astype(np.float64),
        np.zeros(n_scans, dtype=np.int32),
    )
    ms1_sc = np.flatnonzero(ms_level == 1).astype(np.int32)
    ms2_sc = np.flatnonzero(ms_level == 2).astype(np.int32)
    idx = ext.build_dia_run_index(run, ms1_sc, [ms2_sc], [np.zeros(ms2_sc.size, dtype=np.int8)], 2)
    h = ext.score_dia_all_strips_packed(
        idx, np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int32),
        np.array([500.0], dtype=np.float64), np.array([2], dtype=np.int32),
        np.array([0.0], dtype=np.float32), np.array([10.0], dtype=np.float32),
        np.array([0, 4], dtype=np.int64), np.array([300.0, 400.0, 500.0, 600.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        20.0, 0.0, 15.0, 0.0, 1.5, 3, 2, 0.25, np.array([0], dtype=np.int32),
        b"", np.array([0, 0], dtype=np.int32), np.array([0], dtype=np.uint8), False,
        np.array([], dtype=np.float32), 0.0, 3, 5.0, 2.0,
    )
    assert np.all(np.isfinite(h["X_base"]))


def test_complete_protein_groups_exact_fold_denominator() -> None:
    """infer_protein_groups(..., complete=True) uses exact searched-fold denominator and decoy floor under heavy pruning."""
    rng = np.random.default_rng(31)
    n_prot = 200
    per = 10
    n_pep = n_prot * per
    off = np.arange(n_pep + 1, dtype=np.int64)
    pids = np.repeat(np.arange(n_prot, dtype=np.int32), per)
    pnames = [f"P{i:04d}" for i in range(n_prot)]
    # 50 present proteins + 150 absent
    rows_pep, rows_dr, rows_sc = [], [], []
    for p in range(n_pep):
        pres = p < 50 * per
        rows_pep.append(p); rows_dr.append(0); rows_sc.append(rng.normal(6.0 if pres else 0.0, 1.0))
        for r in (1, 2, 3):
            rows_pep.append(p); rows_dr.append(r); rows_sc.append(rng.normal(0.0, 1.0))
    rows_pep = np.asarray(rows_pep, dtype=np.int32)
    rows_dr = np.asarray(rows_dr, dtype=np.int32)
    rows_sc = np.asarray(rows_sc, dtype=np.float64)
    g_full = infer_protein_groups(rows_sc, rows_dr, rows_pep, off, pids, pnames, 3, 2, complete=True).table
    keep = rows_sc > 0.5
    g_pruned = infer_protein_groups(rows_sc[keep], rows_dr[keep], rows_pep[keep], off, pids, pnames, 3, 2, complete=True).table
    t_full = g_full[g_full["is_target"]].set_index("protein_group")["score"]
    t_pruned = g_pruned[g_pruned["is_target"]].set_index("protein_group")["score"]
    common = t_full.index.intersection(t_pruned.index)
    assert float(np.median(np.abs(t_full.loc[common] - t_pruned.loc[common]))) < 0.25


def test_fit_evidence_degenerate_warmstart_like_recovers() -> None:
    """A degenerate warm-start `like` with huge penalty=1e8 and ~0 weights must not freeze fit_evidence on round 0."""
    rng = np.random.default_rng(99)
    n = 400
    x = rng.normal(size=(n, 3)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    y[:100] = 1.0
    x[:100, 0] += 3.0
    none = np.zeros((n, 0), dtype=np.float32)
    rows = np.arange(n, dtype=np.int32)
    cols = np.arange(3, dtype=np.int32)
    # Build a degenerate noise-only `like` (tiny signal -> huge penalty), then warm-start on real signal
    x_noise = rng.normal(size=(n, 3)).astype(np.float32)
    like_deg = ext.fit_evidence(x_noise, none, rows, y, cols, None, 2)
    ev_cold = ext.fit_evidence(x, none, rows, y, cols, None, 2)
    ev_warm = ext.fit_evidence(x, none, rows, y, cols, like_deg, 2)
    assert float(np.max(np.abs(ev_warm.fitted - ev_cold.fitted))) < 0.05


def test_weighted_hgb_tie_block_and_wide_ksubcap_row_order_invariance() -> None:
    """Blocker 2 regression: mixed-weight tie blocks at any n_fit and >200k rows agreeing on the first 16 cols
    must yield 0.0-diff predictions under row permutation."""
    rng = np.random.default_rng(101)
    n = 2543
    x = rng.normal(size=(n, 6)).astype(np.float32)
    x[:1800, 0] = 0.0
    x[1800:2200, 0] = 1.0
    y = (np.arange(n) < 350).astype(np.float32)
    w = np.where(y > 0.5, 1.0, np.where((np.arange(n) % 4) == 0, 8.0, 1.0)).astype(np.float32)
    none = np.zeros((n, 0), dtype=np.float32)
    rows = np.arange(n, dtype=np.int32)
    cols = np.arange(6, dtype=np.int32)
    x_eval = np.zeros((16, 6), dtype=np.float32)
    x_eval[:, 0] = np.linspace(-0.5, 1.5, 16)
    none_ev = np.zeros((16, 0), dtype=np.float32)
    ev_rows = np.arange(16, dtype=np.int32)
    t0 = ext.fit_hgb_indexed_cpp(x, none, rows, y, cols, 25, 0.1, 1.0, 4, 15, 20, 7, 1, None, 1.0, w)
    base_s = ext.score_hgb_trees_indexed(x_eval, none_ev, ev_rows, *t0, 1)
    for sd in range(6):
        perm = np.random.default_rng(200 + sd).permutation(n).astype(np.int32)
        tp_m = ext.fit_hgb_indexed_cpp(x[perm], none, rows, y[perm], cols, 25, 0.1, 1.0, 4, 15, 20, 7, 1, None, 1.0, w[perm])
        s_p = ext.score_hgb_trees_indexed(x_eval, none_ev, ev_rows, *tp_m, 1)
        assert float(np.max(np.abs(base_s - s_p))) == 0.0

    # Case B: n = 205,000, d = 40 where all rows share identical first 16 columns but vary on col 17+
    n2, d2 = 205_000, 40
    x2 = np.zeros((n2, d2), dtype=np.float32)
    x2[:, 17] = rng.normal(size=n2).astype(np.float32)
    x2[:, 35] = rng.normal(size=n2).astype(np.float32)
    y2 = ((x2[:, 17] + 0.5 * x2[:, 35]) > 1.2).astype(np.float32)
    none2 = np.zeros((n2, 0), dtype=np.float32)
    rows2 = np.arange(n2, dtype=np.int32)
    cols2 = np.arange(d2, dtype=np.int32)
    ev2 = x2[:32].copy()
    ev2_n = np.zeros((32, 0), dtype=np.float32)
    ev2_r = np.arange(32, dtype=np.int32)
    t2_a = ext.fit_hgb_indexed_cpp(x2, none2, rows2, y2, cols2, 10, 0.1, 1.0, 3, 7, 20, 11, 2, None, 1.0, None)
    s2_a = ext.score_hgb_trees_indexed(ev2, ev2_n, ev2_r, *t2_a, 2)
    perm2 = np.random.default_rng(77).permutation(n2).astype(np.int32)
    t2_b = ext.fit_hgb_indexed_cpp(x2[perm2], none2, rows2, y2[perm2], cols2, 10, 0.1, 1.0, 3, 7, 20, 11, 2, None, 1.0, None)
    s2_b = ext.score_hgb_trees_indexed(ev2, ev2_n, ev2_r, *t2_b, 2)
    assert float(np.max(np.abs(s2_a - s2_b))) == 0.0


def test_detect_acquisition_mode_huge_mz_no_runtime_warning() -> None:
    """Minor #3 regression: finite iso_lower/iso_upper = 1e20 must not emit RuntimeWarning."""
    import warnings
    meta = {
        "ms_level": np.array([2] * 20, dtype=np.uint8),
        "iso_lower": np.full(20, 1e20, dtype=np.float64),
        "iso_upper": np.full(20, 2e20, dtype=np.float64),
    }
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mode = detect_acquisition_mode(meta)
    assert mode == "dda"
    assert not any(issubclass(x.category, RuntimeWarning) for x in w)


def test_compete_dia_fragments_runs_before_stage2_pruning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Blocker 1 regression: _compete_dia_fragments must see pre-stage-2 untruncated decoys inside per-run streaming,
    not post-stage-2 right-truncated decoys."""
    from cupella import engine
    seen_ndec: list[int] = []
    orig_comp = engine._compete_dia_fragments
    def spy_comp(scores, prec_idx, pair_id, decoy_rank, *args, **kwargs):
        seen_ndec.append(int((decoy_rank > 0).sum()))
        return orig_comp(scores, prec_idx, pair_id, decoy_rank, *args, **kwargs)
    monkeypatch.setattr(engine, "_compete_dia_fragments", spy_comp)
    lib, peptides = _build_synthetic_library(tmp_path, n_prots=60, peps_per_prot=3, seed=31)
    mz_p = tmp_path / "run.mzML"
    _render_dia_run(mz_p, peptides[:90], seed=31, n_bg_peaks=120)
    res = cupella.search(mz_p, library=lib, threads=2)
    assert len(seen_ndec) == 1  # exactly once per run, never redundantly post-pruning!
    post_dec = int((~res.psms["is_target"]).sum())
    assert seen_ndec[0] >= post_dec and seen_ndec[0] > 0

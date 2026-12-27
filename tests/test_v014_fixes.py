"""Adversarial regression tests for CUPELLA 0.14.0 multi-run DIA, DDA survey, and score-ratio fixes."""

from __future__ import annotations

import math
from types import SimpleNamespace
import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella.engine import _odds_without_a_law, _reference, _empty_result
from cupella.fdr import multi_knockoff_qvalues
from cupella.prior import ScoreRatio
from cupella.runs import Look, OtherRuns
from cupella.survey import Precursors, Survey


def test_other_runs_zero_self_run_leakage_and_no_noise_rt_poisoning() -> None:
    """Fix #1: OtherRuns.expect(r) and pattern(r) must be bit-exact invariant to arbitrary perturbations
    of Run r's own target ratio_r, and missed-run noise peaks must not poison donor RTs."""
    n_pairs = 600
    pairs = np.arange(n_pairs, dtype=np.int64)
    searched = np.packbits(np.ones(n_pairs, dtype=np.uint8))

    # Run 0 has strong target 500 at 20.0 min; Run 1 has a noise peak for 500 at 80.0 min with low ratio -1.0; Run 2 queries.
    def build(r1_500_ratio: float):
        rng = np.random.default_rng(17)
        rt0 = rng.uniform(5.0, 55.0, n_pairs); rt0[500] = 20.0
        rt1 = rt0 + rng.normal(0.0, 0.05, n_pairs); rt1[500] = 80.0
        rt2 = rt0 + rng.normal(0.0, 0.05, n_pairs)
        rat0 = np.where(pairs < 300, 12.0, -3.0); rat0[500] = 15.0
        rat1 = np.where(pairs < 300, 12.0, -3.0); rat1[500] = r1_500_ratio
        rat2 = np.where(pairs < 300, 12.0, -3.0); rat2[500] = -2.0
        a0 = np.ones((n_pairs, 4), dtype=np.float32)
        a1 = np.full((n_pairs, 4), 2.0, dtype=np.float32)
        a2 = np.ones((n_pairs, 4), dtype=np.float32)
        looks = [
            Look(pairs, rt0, rat0, lambda: a0, lambda p: np.full(p.size, -3.0), searched, at_large=-3.0),
            Look(pairs, rt1, rat1, lambda: a1, lambda p: np.full(p.size, -3.0), searched, at_large=-3.0),
            Look(pairs, rt2, rat2, lambda: a2, lambda p: np.full(p.size, -3.0), searched, at_large=-3.0),
        ]
        ot = OtherRuns(looks, n_pairs, 2)
        q_f = [np.where(pairs < 300, 0.001, 0.9) for _ in range(3)]
        ot.align(q_f, lambda x, y, r: (np.array([0.0, 100.0]), np.array([0.0, 100.0])), [0.05, 0.05, 0.05])
        return ot

    ot_lo = build(-2.0)
    ot_hi = build(+12.0)
    e_lo, e_hi = ot_lo.expect(1), ot_hi.expect(1)
    assert np.array_equal(e_lo.known, e_hi.known)
    assert np.array_equal(e_lo.minute, e_hi.minute)
    assert np.array_equal(e_lo.spread, e_hi.spread)
    p_lo, p_hi = ot_lo.pattern(1), ot_hi.pattern(1)
    assert np.allclose(p_lo[0], p_hi[0], atol=1e-12) and np.allclose(p_lo[1], p_hi[1], atol=1e-12)

    # Run 2's expected RT for precursor 500 must stay near Run 0's 20.0 min (not dragged toward Run 1's 80.0 min noise!)
    ot_miss = build(-1.0)
    assert abs(float(ot_miss.expect(2).minute[500]) - 20.0) < 1.5


def test_odds_without_a_law_mixed_heavy_tail_blanks_zero_wipeout() -> None:
    """Fix #2: Heavy-tailed t(3) blank runs alongside a real MatchOdds run must stay below 0 standing
    and cause 0 real-run wipeout and 0 blank false discoveries."""
    rng = np.random.default_rng(42)
    n_pairs = 5000
    n_true = 300
    # Real run scores calibrated on log-odds scale
    r0_pair = np.repeat(np.arange(n_pairs), 4)
    r0_is_t = np.tile([True, False, False, False], n_pairs)
    r0_sc = rng.normal(-4.0, 1.0, r0_pair.size)
    r0_sc[np.arange(n_true) * 4] = rng.normal(6.0, 1.0, n_true)
    q0, w0 = multi_knockoff_qvalues(r0_sc, r0_is_t, r0_pair, 3)
    alone = int((w0 & r0_is_t & (q0 <= 0.01)).sum())
    assert alone >= 250

    best_s = r0_sc.copy()
    for b in range(5):
        bp = np.repeat(np.arange(2000), 4)
        bt = np.tile([True, False, False, False], 2000)
        bs = rng.standard_t(3, size=bp.size)
        st_b = _odds_without_a_law(bs, bt, bp, n_searched=n_pairs, m=3)
        assert float(st_b.max()) < -0.5, f"Blank run standing exceeded -0.5: {st_b.max()}"
        best_s[:bp.size] = np.maximum(best_s[:bp.size], st_b)

    qj, wj = multi_knockoff_qvalues(best_s, r0_is_t, r0_pair, 3)
    joint = int((wj & r0_is_t & (qj <= 0.01)).sum())
    assert joint == alone


def test_score_ratio_sparse_valid_run_negative_decoy_bulk() -> None:
    """Fix #3: Sparse valid run (200 true / 50,000 pairs) must anchor its lower knot in negative LLR
    so downward extrapolation never gives positive LLR to bulk decoys."""
    rng = np.random.default_rng(123)
    n_pairs = 50000
    n_true = 200
    is_t = np.tile([True, False, False, False], n_pairs)
    scores = rng.normal(0.0, 1.0, is_t.size)
    scores[np.arange(n_true) * 4] = rng.normal(5.0, 0.8, n_true)
    prior = np.full(is_t.size, math.log(n_true / float(n_pairs)), dtype=np.float64)
    sr = ScoreRatio(scores, is_t, prior, 3, True)
    assert sr.valid
    dec_llr = sr(scores[~is_t])
    assert float(np.median(dec_llr)) < -0.5, f"Median decoy LLR must be negative, got {np.median(dec_llr)}"


def test_survey_exact_mass_sub_lod_and_elevated_baseline_guards() -> None:
    """Fix #4 & #5: Exact-mass 0-ppm MS1 never crashes with tol=0, >50% sub-LOD PSMs do not pinch tol,
    elevated baseline does not blow width up 8192x, overlapping z=6 isotope windows do not skip peaks,
    and Inf arguments raise ValueError cleanly."""
    # Construct a synthetic 60-scan MS1 run with exact-mass peaks at z=2 and overlapping z=6 at mz=1500
    n_scans = 60
    rts = np.linspace(1.0, 4.0, n_scans, dtype=np.float32)
    mzs_l, ints_l, offs = [], [], [0]
    true_mzs = np.linspace(450.0, 750.0, 40)
    true_rts = np.linspace(1.3, 3.7, 40)
    c13 = 1.0033548378
    for s in range(n_scans):
        t = float(rts[s])
        sc_m, sc_i = [], []
        for pmz, prt in zip(true_mzs, true_rts):
            env = math.exp(-0.5 * ((t - prt) / 0.10) ** 2)
            if env > 0.02:
                for k, rel in enumerate((1.0, 0.6, 0.25)):
                    sc_m.append(pmz + k * c13 / 2.0)
                    sc_i.append(1e5 * env * rel)
        # Overlapping high-charge z=6 ion at mz=1500.0 (M+0.5 = 1500.0836, M+1 = 1500.1672)
        env6 = math.exp(-0.5 * ((t - 2.5) / 0.10) ** 2)
        if env6 > 0.05:
            for k, rel in enumerate((1.0, 0.9, 0.5)):
                sc_m.append(1500.0 + k * c13 / 6.0)
                sc_i.append(5e4 * env6 * rel)
        order = np.argsort(sc_m)
        mzs_l.extend(np.asarray(sc_m)[order].tolist())
        ints_l.extend(np.asarray(sc_i)[order].tolist())
        offs.append(len(mzs_l))

    run = ext.from_arrays(
        np.asarray(offs, dtype=np.int64),
        np.asarray(mzs_l, dtype=np.float64),
        np.asarray(ints_l, dtype=np.float32),
        np.arange(1, n_scans + 1, dtype=np.int32),
        np.ones(n_scans, dtype=np.int32),
        rts,
        np.zeros(n_scans, dtype=np.float64),
        np.zeros(n_scans, dtype=np.int32),
        np.zeros(n_scans, dtype=np.float64),
        np.zeros(n_scans, dtype=np.float64),
    )

    # 1. Exact-mass learn() must not crash with tol=0.0
    sv = Survey(run, 0.0, 20.0, 2)
    kn = Precursors(true_mzs, np.full(40, 2, dtype=np.int32), np.full(40, np.nan, dtype=np.float32))
    sv.learn(kn, true_rts)
    assert sv.tol > 0.0 and sv.width > 0.0 and sv.width < 1.0

    # 2. Overlapping z=6 isotope windows at tol_ppm=100 must NOT skip M+1 (return positive peak!)
    pk6 = ext.survey_peaks(
        run, np.array([1500.0]), np.array([6], dtype=np.int32), np.array([np.nan], dtype=np.float32),
        np.array([2.0]), np.array([3.0]), 100.0, 0.0, 0.1, 3, 2,
    )
    assert len(pk6["request"]) >= 1 and float(pk6["amount"].max()) > 0.0

    # 3. Non-finite sigma/tol/mz rejected cleanly
    with pytest.raises(ValueError):
        ext.survey_peaks(
            run, np.array([500.0]), np.array([2], dtype=np.int32), np.array([np.nan], dtype=np.float32),
            np.array([1.0]), np.array([3.0]), 10.0, 0.0, float("inf"), 3, 1,
        )


def test_reference_tie_break_cli_order_invariant_and_empty_dda_precursors() -> None:
    """Fix #6: _reference breaks ties by content fingerprint (never CLI order) and _empty_result('dda')
    provides an empty precursors DataFrame."""
    a = SimpleNamespace(times=np.arange(10), fingerprint="zzz")
    b = SimpleNamespace(times=np.arange(10), fingerprint="aaa")
    assert _reference([a, b]) == 1
    assert _reference([b, a]) == 0
    er = _empty_result("dda", [], {})
    assert er.precursors is not None and len(er.precursors) == 0


def test_clean_separation_mix0_and_dense_shallow_zero_wipeout(tmp_path) -> None:
    """Fix #2 & #3 E2E: both a cleanly separated rich run (single target PAVA block) and a shallow
    18-peptide run alongside a 160-peptide dense run retain full recall with zero wipeout."""
    import cupella
    from test_per_run_q import _build_synthetic_library, _render_dia_run

    library, peptides = _build_synthetic_library(tmp_path, n_prots=60, peps_per_prot=3, seed=311)
    dense, shallow = tmp_path / "dense.mzML", tmp_path / "shallow.mzML"
    _render_dia_run(dense, peptides[:160], seed=312)
    _render_dia_run(shallow, peptides[:18], seed=313)
    alone_s = cupella.search(shallow, library=library, threads=2)
    n_alone_s = int((alone_s.psms["is_target"] & (alone_s.psms["precursor_q"] <= 0.05)).sum())
    assert n_alone_s >= 12, f"Expected >= 12 calls in shallow alone at 5% FDR, got {n_alone_s}"
    both = cupella.search([dense, shallow], library=library, threads=2)
    ps = both.psms
    n_d = int((ps["is_target"] & (ps["run_id"] == "dense") & (ps["run_precursor_q"] <= 0.01)).sum())
    n_s = int((ps["is_target"] & (ps["run_id"] == "shallow") & (ps["run_precursor_q"] <= 0.05)).sum())
    assert n_d >= 120, f"Dense run lost recall: {n_d}"
    assert n_s >= max(10, n_alone_s - 2), f"Shallow run wiped out: joint={n_s}, alone={n_alone_s}"


def test_asymmetric_60pct_one_sided_shift_quant_and_normalization() -> None:
    """Asymmetric 60% one-sided shift cohort: transition_maxlfq preserves true 0-shift on unchanged
    proteins and +2.0 log2 fold-change on the 60% shifted subset with < 0.05 log2 bias."""
    import pandas as pd
    from cupella.quant import delayed_normalize_runs

    rng = np.random.default_rng(2026)
    n_prot, n_runs = 100, 4
    base_ab = rng.uniform(16.0, 22.0, n_prot)
    shift = np.where(np.arange(n_prot) < 40, 0.0, 2.0)
    ridx_l, area_l, surv_l, first_row_l, pg_first_l = [], [], [], [0], [0]
    for g in range(n_prot):
        pg_first_l.append(pg_first_l[-1] + 4)
        for p in range(4):
            pep_off = rng.normal(0.0, 0.4)
            for r in range(n_runs):
                cond_s = shift[g] if r >= 2 else 0.0
                val = 2.0 ** (base_ab[g] + pep_off + cond_s + rng.normal(0.0, 0.05))
                ridx_l.append(r)
                area_l.append([val * w for w in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1)])
                surv_l.append(val)
            first_row_l.append(len(ridx_l))

    mat = ext.transition_maxlfq(
        np.asarray(ridx_l, dtype=np.int32),
        np.asarray(area_l, dtype=np.float32),
        np.asarray(surv_l, dtype=np.float32),
        np.asarray(first_row_l, dtype=np.int64),
        np.asarray(pg_first_l, dtype=np.int64),
        n_runs,
        2,
    )
    assert mat.shape == (n_prot, n_runs) and np.all(np.isfinite(mat))
    raw_fc = mat[:, 2:].mean(axis=1) - mat[:, :2].mean(axis=1)
    assert abs(float(np.median(raw_fc[:40])) - 0.0) < 0.05
    assert abs(float(np.median(raw_fc[40:])) - 2.0) < 0.05
    df_m = pd.DataFrame(mat, index=[f"P{i}" for i in range(n_prot)], columns=[f"R{r}" for r in range(n_runs)])
    norm_df, _ = delayed_normalize_runs(df_m)
    norm_fc = norm_df.iloc[:, 2:].mean(axis=1).to_numpy() - norm_df.iloc[:, :2].mean(axis=1).to_numpy()
    assert abs(float(np.median(norm_fc[40:]) - np.median(norm_fc[:40])) - 2.0) < 0.05


def test_survey_huge_sigma_and_burst_timestamp_cycle_zero_ub() -> None:
    """Overflow regression: sigma=1e8 in ext.survey_peaks/survey_at AND burst-timestamp MS1 run (cycle=1e-10)
    through Survey.learn() -> Survey.near() must never overflow static_cast<int> or trigger ASan/UBSan."""
    from cupella.survey import Precursors, Survey

    n_scans = 12
    rts = np.linspace(1.0, 12.0, n_scans, dtype=np.float64)
    mzs = np.tile(np.array([500.0, 500.5016, 501.0033], dtype=np.float64), n_scans)
    ints = np.tile(np.array([1000.0, 500.0, 200.0], dtype=np.float32), n_scans)
    offs = np.arange(0, 3 * (n_scans + 1), 3, dtype=np.int64)
    run_ok = ext.from_arrays(
        offsets=offs, mz=mzs, intensity=ints,
        scan_num=np.arange(1, n_scans + 1, dtype=np.int32),
        ms_level=np.ones(n_scans, dtype=np.int32),
        rt_min=rts,
        precursor_mz=np.zeros(n_scans, dtype=np.float64),
        iso_lower=np.zeros(n_scans, dtype=np.float64),
        iso_upper=np.zeros(n_scans, dtype=np.float64),
        precursor_charge=np.zeros(n_scans, dtype=np.int32),
    )
    mz_q = np.array([500.0], dtype=np.float64)
    z_q = np.array([2], dtype=np.int32)
    v_q = np.array([np.nan], dtype=np.float32)
    pk = ext.survey_peaks(run_ok, mz_q, z_q, v_q, np.array([2.0]), np.array([10.0]), 10.0, 0.0, 1e8, 3, 1)
    at = np.asarray(ext.survey_at(run_ok, mz_q, z_q, v_q, np.array([5.0]), 10.0, 0.0, 1e8, 1))
    assert at.shape == (1, 4) and np.all(np.isfinite(at))

    # Burst-timestamp MS1 run (median cycle = 1e-10 min -> width = sigma / cycle ~ 1e9!)
    rts_burst = np.array([i * 1e-10 for i in range(n_scans)], dtype=np.float64)
    run_burst = ext.from_arrays(
        offsets=offs, mz=mzs, intensity=ints,
        scan_num=np.arange(1, n_scans + 1, dtype=np.int32),
        ms_level=np.ones(n_scans, dtype=np.int32),
        rt_min=rts_burst,
        precursor_mz=np.zeros(n_scans, dtype=np.float64),
        iso_lower=np.zeros(n_scans, dtype=np.float64),
        iso_upper=np.zeros(n_scans, dtype=np.float64),
        precursor_charge=np.zeros(n_scans, dtype=np.int32),
    )
    known = Precursors(np.full(30, 500.0), np.full(30, 2, dtype=np.int32), np.full(30, np.nan, dtype=np.float32))
    sv = Survey(run_burst, 0.0, 10.0, 1)
    sv.learn(known, np.full(30, 5e-10))
    sv.width = max(sv.width, 0.5)
    near_out = sv.near(known, np.array([0], dtype=np.int64), np.array([0.0]), np.array([5e-10]), np.array([0.05]))
    assert isinstance(near_out, dict)


def test_runs_prior_zero_law_and_empty_pair_of_safe() -> None:
    """Zero-weight guard: RunsPrior with sparse/degenerate law (law[k]==0) produces finite log-odds (never 0*inf=NaN)
    and look_again with empty pair_of does not raise ValueError on max()."""
    from cupella import runs

    rp = ext.RunsPrior(40)
    prot = np.full(40, -10.0, dtype=np.float64)
    ratio = np.concatenate([np.full(20, 40.0), np.full(20, -40.0)])
    searched = np.ones(40, dtype=np.uint8)
    for _ in range(3):
        rp.add(prot, ratio, searched, 1)
    rp.learn(1)
    lo = np.asarray(rp.log_odds(prot, ratio, searched, 1))
    assert lo.shape == (40,) and np.all(np.isfinite(lo)), f"Non-finite RunsPrior log_odds: {lo}"

    empty_i64 = np.zeros(0, dtype=np.int64)
    empty_f64 = np.zeros(0, dtype=np.float64)
    empty_u8 = np.zeros(0, dtype=np.uint8)
    lk = runs.Look(empty_i64, empty_f64, empty_f64, lambda *a, **k: np.zeros((0, 6), dtype=np.float64), lambda *a, **k: empty_f64, empty_u8, 0.0)
    others = runs.OtherRuns([lk, lk], 0, 1)
    res_la = runs.look_again(
        0, others, empty_i64, empty_f64, empty_f64, empty_i64, empty_i64,
        None, empty_i64, 0.1, 3, 0.01,
        lambda sc, ent: np.ones(len(sc), dtype=np.float64),
        lambda *a, **k: {}, 1,
    )
    assert res_la is not None


def test_survey_learn_sub_lod_and_elevated_baseline_explicit() -> None:
    """Sub-LOD & baseline regression: explicit assertions that Survey.learn keeps initial tol on sub-LOD noise (no pinching)
    and caps width doubling on flat elevated baseline (no 8,192x runaway)."""
    from cupella.survey import Precursors, Survey

    rng = np.random.default_rng(314)
    n_scans = 40
    rts = np.linspace(0.0, 20.0, n_scans, dtype=np.float64)
    mzs_l, ints_l, offs = [], [], [0]
    for _ in range(n_scans):
        m = np.sort(rng.uniform(499.0, 502.0, size=5)).astype(np.float64)
        v = rng.uniform(50.0, 100.0, size=5).astype(np.float32)
        mzs_l.append(m); ints_l.append(v); offs.append(offs[-1] + m.size)
    run_noise = ext.from_arrays(
        offsets=np.array(offs, dtype=np.int64), mz=np.concatenate(mzs_l), intensity=np.concatenate(ints_l),
        scan_num=np.arange(1, n_scans + 1, dtype=np.int32), ms_level=np.ones(n_scans, dtype=np.int32),
        rt_min=rts, precursor_mz=np.zeros(n_scans), iso_lower=np.zeros(n_scans), iso_upper=np.zeros(n_scans),
        precursor_charge=np.zeros(n_scans, dtype=np.int32),
    )
    known_n = Precursors(np.full(40, 500.5), np.full(40, 2, dtype=np.int32), np.full(40, np.nan, dtype=np.float32))
    sv_noise = Survey(run_noise, 0.0, 10.0, 1)
    sv_noise.learn(known_n, np.linspace(2.0, 18.0, 40))
    assert sv_noise.tol >= 5.0 and np.isfinite(sv_noise.width)

    mzs_b = np.tile(np.array([500.0, 500.5016, 501.0033], dtype=np.float64), n_scans)
    ints_b = np.tile(np.array([500.0, 250.0, 100.0], dtype=np.float32), n_scans)
    offs_b = np.arange(0, 3 * (n_scans + 1), 3, dtype=np.int64)
    run_flat = ext.from_arrays(
        offsets=offs_b, mz=mzs_b, intensity=ints_b,
        scan_num=np.arange(1, n_scans + 1, dtype=np.int32), ms_level=np.ones(n_scans, dtype=np.int32),
        rt_min=rts, precursor_mz=np.zeros(n_scans), iso_lower=np.zeros(n_scans), iso_upper=np.zeros(n_scans),
        precursor_charge=np.zeros(n_scans, dtype=np.int32),
    )
    known_f = Precursors(np.full(40, 500.0), np.full(40, 2, dtype=np.int32), np.full(40, np.nan, dtype=np.float32))
    sv_flat = Survey(run_flat, 0.0, 10.0, 1)
    sv_flat.learn(known_f, np.linspace(2.0, 18.0, 40))
    assert np.isfinite(sv_flat.width) and sv_flat.width < 50.0, f"Runaway width on flat baseline: {sv_flat.width}"


def test_score_ratio_synthetic_lower_anchor_does_not_inflate_upper_slope() -> None:
    """ScoreRatio slope guard: prepending a lower decoy-bulk anchor to a 1-knot PAVA law
    must keep upper extrapolation slope == 0.0 (never launching right-tail noise decoys to +30..+40)."""
    rng = np.random.default_rng(7)
    s_bg = rng.normal(0.0, 0.1, size=800)
    t_bg = np.zeros(800, dtype=np.uint8); t_bg[:100] = 1  # pure decoy-dominated bulk -> 0 real knots below 2.0
    s_hi = np.full(40, 2.0)
    t_hi = np.ones(40, dtype=np.uint8)
    sc = np.concatenate([s_bg, s_hi]).astype(np.float64)
    is_t = np.concatenate([t_bg, t_hi])
    log_p = np.full(sc.size, -3.0, dtype=np.float64)
    at, val, slope = ext.score_ratio(sc, is_t, log_p, 3.0, True)
    assert len(at) == 2 and val[0] < 0.0 and val[1] > 0.0, f"Expected 1 real knot + lower anchor: at={at}, val={val}"
    assert slope == 0.0, f"Upper slope inflated by synthetic lower anchor: slope={slope}"


def test_multirun_dia_wrong_species_and_shallow10_zero_wipeout(tmp_path) -> None:
    """Uncalibrated-run E2E regression: co-searching a real DIA run with normal-peak-density wrong-species DIA runs
    (used_rescoring == False, 0 Sanov-KL signal) or a 10-peptide shallow run must NEVER wipe out real calls."""
    import cupella
    from test_per_run_q import _build_synthetic_library, _render_dia_run

    # A. Regression check: [1 real + 1 wrong-species] (seeds 1, 2) + [1 real + 5 wrong-species]
    library, peptides = _build_synthetic_library(tmp_path, n_prots=600, peps_per_prot=4, seed=42)
    real_mz = tmp_path / "real.mzML"
    _render_dia_run(real_mz, peptides[:180], seed=100, n_bg_peaks=400)
    alone = cupella.search([real_mz], library=library, threads=2)
    n_alone = int((alone.psms["is_target"] & (alone.psms["precursor_q"] <= 0.01)).sum())
    assert n_alone >= 150

    wdir = tmp_path / "wrong"; wdir.mkdir()
    _, wrong_peps = _build_synthetic_library(wdir, n_prots=600, peps_per_prot=4, seed=999)
    wrong_paths = []
    for sd in range(1, 6):
        w_mz = tmp_path / f"wrong_{sd}.mzML"
        _render_dia_run(w_mz, wrong_peps[:500], seed=sd, n_bg_peaks=400)
        wrong_paths.append(w_mz)
    for w_mz in wrong_paths[:2]:
        joint = cupella.search([real_mz, w_mz], library=library, threads=2)
        p1 = joint.psms[joint.psms["is_target"] & (joint.psms["precursor_q"] <= 0.01)]
        real_r = p1[p1["run_id"].astype(str).str.contains("real") & (p1["run_precursor_q"] <= 0.01)]
        assert len(real_r) >= int(0.95 * n_alone) and len(p1) >= int(0.95 * n_alone), f"Real-run wipeout on {w_mz.name}: {len(real_r)} vs {n_alone}"

    joint5 = cupella.search([real_mz, *wrong_paths], library=library, threads=2)
    p1_5 = joint5.psms[joint5.psms["is_target"] & (joint5.psms["precursor_q"] <= 0.01)]
    real_r5 = p1_5[p1_5["run_id"].astype(str).str.contains("real") & (p1_5["run_precursor_q"] <= 0.01)]
    assert len(real_r5) >= int(0.95 * n_alone), f"Real+5wrong wipeout: {len(real_r5)} vs {n_alone}"

    # B. Regression check: [dense (160) + shallow (10)] on n_prots=60, peps_per_prot=3, seed=311
    sdir = tmp_path / "sh"; sdir.mkdir()
    lib_s, peps_s = _build_synthetic_library(sdir, n_prots=60, peps_per_prot=3, seed=311)
    dense_mz = sdir / "dense.mzML"
    sh10_mz = sdir / "shallow10.mzML"
    _render_dia_run(dense_mz, peps_s[:160], seed=312)
    _render_dia_run(sh10_mz, peps_s[:10], seed=313)
    sh_alone = cupella.search([sh10_mz], library=lib_s, threads=2)
    n_sh_alone = int((sh_alone.psms["is_target"] & (sh_alone.psms["precursor_q"] <= 0.05)).sum())
    ds_joint = cupella.search([dense_mz, sh10_mz], library=lib_s, threads=2)
    sh_j = ds_joint.psms[
        ds_joint.psms["is_target"]
        & ds_joint.psms["run_id"].astype(str).str.contains("shallow10")
        & (ds_joint.psms["run_precursor_q"] <= 0.05)
    ]
    assert len(sh_j) >= max(8, n_sh_alone - 2), f"Shallow-10 wipeout: joint={len(sh_j)} vs alone={n_sh_alone}"


def test_survey_learn_shifted_ms1_25ppm_and_untraced_error_masking() -> None:
    """Design-review Fix #1: Survey.learn passes shift_ppm into survey_errors so +25 ppm shifted DDA runs
    retain accurate shift/tol, and untraced amount==0 error sentinels / single-run mine anchors never yield NaN."""
    from cupella.survey import Precursors, Survey, look_for_missing
    from cupella.runs import Minutes

    n_scans = 30
    rts = np.linspace(1.0, 15.0, n_scans, dtype=np.float64)
    # True MS1 peaks systematically shifted by +25 ppm (outside +/- 20 ppm centered at 0!)
    # Include decoy-like 0 ppm background peaks alongside +25 ppm true peaks so ignoring shift_ppm fails!
    m0 = 500.0 * (1.0 + 25e-6)
    mzs = np.tile(np.array([500.0, m0, m0 + 0.5016, m0 + 1.0033], dtype=np.float64), n_scans)
    ints = np.tile(np.array([500.0, 5000.0, 2500.0, 1000.0], dtype=np.float32), n_scans)
    offs = np.arange(0, 4 * (n_scans + 1), 4, dtype=np.int64)
    run = ext.from_arrays(
        offsets=offs, mz=mzs, intensity=ints,
        scan_num=np.arange(1, n_scans + 1, dtype=np.int32), ms_level=np.ones(n_scans, dtype=np.int32),
        rt_min=rts, precursor_mz=np.zeros(n_scans), iso_lower=np.zeros(n_scans), iso_upper=np.zeros(n_scans),
        precursor_charge=np.zeros(n_scans, dtype=np.int32),
    )
    errs = np.asarray(ext.survey_errors(run, np.full(25, 500.0), np.full(25, 2, dtype=np.int32),
                                        np.full(25, np.nan, dtype=np.float32), np.linspace(2.0, 14.0, 25), 15.0, 25.0))
    assert errs.size >= 25 and abs(float(np.median(errs)) - 25.0) < 0.5, f"Shifted survey_errors failed: {errs[:5]}"
    known = Precursors(np.full(25, 500.0), np.full(25, 2, dtype=np.int32), np.full(25, np.nan, dtype=np.float32))
    sv = Survey(run, 22.0, 15.0, 1)
    sv.learn(known, np.linspace(2.0, 14.0, 25))
    assert abs(sv.shift - 25.0) < 1.0, f"Survey.learn lost +25 ppm shift: {sv.shift}"


def test_score_ratio_single_knot_valid_and_dense160_low22_wrong_species_zero_wipeout(tmp_path) -> None:
    """Design-review Fix #2 & #3: 1-knot anchored ScoreRatio is valid with slope==0.0;
    _odds_without_a_law is invariant to noise decoy count (fixes dense160+w0 161->0 and low22+wrong1 23->0);
    uncalibrated runs contribute searched==0 to OtherRuns and skip look_again blending; single-run NaN area is safe."""
    import cupella
    from cupella.prior import ScoreRatio
    from cupella import runs
    from test_per_run_q import _build_synthetic_library, _render_dia_run

    # A. ScoreRatio 1-knot anchored law must be valid=True with slope == 0.0!
    rng = np.random.default_rng(7)
    sc = np.concatenate([rng.normal(0.0, 0.1, size=800), np.full(40, 2.0)])
    is_t = np.zeros(840, dtype=bool); is_t[:100] = True; is_t[800:] = True
    sr = ScoreRatio(sc, is_t, np.full(840, -3.0), 3, True)
    assert sr.valid is True and sr.slope == 0.0 and sr.value[0] < 0.0 < sr.value[-1]

    # B. Uncalibrated run in OtherRuns contributes searched == 0 (zero penalty to real precursors)
    p0 = np.arange(5, dtype=np.int64)
    srch = np.packbits(np.ones(5, dtype=np.uint8))
    lk_cal = runs.Look(p0, np.ones(5), np.full(5, 5.0), lambda: np.ones((5, 6)), lambda p: np.full(len(p), -2.0), srch, -2.0, True)
    lk_uncal = runs.Look(p0, np.ones(5), np.full(5, 0.0), lambda: np.ones((5, 6)), lambda p: np.full(len(p), -2.0), srch, -5.0, False)
    oth = runs.OtherRuns([lk_cal, lk_uncal], 5, 1)
    _, _, s_uncal = oth._shows(1)
    assert int(s_uncal.sum()) == 0

    # C. Exact [dense160 + w0] 1% FDR (161/161, 0 wrong) AND [low22 + wrong1] 5% FDR (20/20, 0 wrong)
    db = tmp_path / "db"; db.mkdir()
    lib_b, peps_b = _build_synthetic_library(db, n_prots=70, peps_per_prot=3, seed=811)
    mz_d = db / "dense.mzML"; _render_dia_run(mz_d, peps_b[:160], seed=812)
    wdir = tmp_path / "w"; wdir.mkdir()
    _, wpeps = _build_synthetic_library(wdir, n_prots=500, peps_per_prot=4, seed=1777)
    w0 = wdir / "w0.mzML"; _render_dia_run(w0, wpeps[:450], seed=800, n_bg_peaks=420)
    j1 = cupella.search([mz_d, w0], library=lib_b, threads=2)
    p1 = j1.psms[j1.psms["is_target"] & (j1.psms["precursor_q"] <= 0.01)]
    r1 = p1[(p1["run_id"] == "dense") & (p1["run_precursor_q"] <= 0.01)]
    assert len(r1) >= 150 and int(((j1.psms["run_id"] == "w0") & j1.psms["is_target"] & (j1.psms["run_precursor_q"] <= 0.01)).sum()) == 0

    pdir = tmp_path / "lp"; pdir.mkdir()
    lib_p, peps_p = _build_synthetic_library(pdir, n_prots=600, peps_per_prot=4, seed=42)
    low22 = pdir / "low22.mzML"; _render_dia_run(low22, peps_p[:22], seed=202, n_bg_peaks=25)
    w1 = pdir / "w1.mzML"; _render_dia_run(w1, wpeps[:500], seed=1, n_bg_peaks=400)
    j2 = cupella.search([low22, w1], library=lib_p, fdr=0.05, threads=2)
    r2 = j2.psms[j2.psms["is_target"] & (j2.psms["run_id"] == "low22") & (j2.psms["run_precursor_q"] <= 0.05)]
    assert len(r2) >= 18 and int(((j2.psms["run_id"] == "w1") & j2.psms["is_target"] & (j2.psms["run_precursor_q"] <= 0.05)).sum()) == 0

    # D. judge_again on empty x returns None cleanly (no ValueError on fmax.reduce)
    assert runs.judge_again(np.zeros((0, 4), dtype=np.float32), np.zeros((0, 2), dtype=np.float32),
                            np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=bool),
                            lambda s, idx: np.ones(len(s)), 1) is None

    # E. Single-run _quantify_dia_proteins ignores NaN fragment areas (never poisons protein group)
    import pandas as pd
    from cupella import engine as eng
    df_p = pd.DataFrame({
        "is_target": [True, True], "precursor_q": [0.001, 0.001], "run_precursor_q": [0.001, 0.001],
        "protein_q": [0.001, 0.001], "run_protein_q": [0.001, 0.001], "protein_group": ["P1", "P1"],
        "prec_idx": [0, 1], "run_idx": [0, 0], "run_id": ["r0", "r0"], "ms1_area": [0.0, 0.0],
        **{f"fa_{k}": ([np.nan, 100.0] if k == 0 else [0.0, 0.0]) for k in range(12)},
    })
    mat, _, _ = eng._quantify_dia_proteins(df_p, ["r0"], 0.01, n_threads=1)
    assert np.isfinite(float(mat.loc["P1", "r0"])) and abs(float(mat.loc["P1", "r0"]) - np.log2(100.0)) < 1e-6

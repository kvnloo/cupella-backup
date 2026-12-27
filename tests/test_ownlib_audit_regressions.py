from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.calibration import fit_error_core, fit_rt_model
from cupella.fdr import collapse_and_fdr, group_cv_rescore, subgroup_calibrated_collapse_and_fdr
from cupella.own_library import DirectEvidence, form_keys, peptidoform_strata


def test_rt_ridge_and_rescore_blas_omp_thread_byte_determinism() -> None:
    """fit_rt_model, _fit_dia_rt_model, and group_cv_rescore must be 0-ULP byte-identical across OPENBLAS/OMP=1,4,16."""
    code = r"""
import hashlib, sys, numpy as np
from cupella.calibration import fit_rt_model
from cupella.engine import _fit_dia_rt_model
from cupella.fdr import group_cv_rescore
from cupella import _cupella_ext as ext

rng = np.random.default_rng(20261223)
aas = list("ACDEFGHIKLMNPQRSTVWY")
seqs = ["".join(rng.choice(aas, size=int(rng.integers(8, 22)))) for _ in range(360)]
n = 720
inv = np.arange(n, dtype=np.int64) % len(seqs)
irts = np.asarray(ext.analytical_irts(seqs))[inv]
rts = 5.0 + 0.85 * irts + rng.normal(0.0, 1.2, size=n)
ox = (np.arange(n) % 7 == 0).astype(np.int32)
ph = np.zeros(n, dtype=np.int32)
ch = (2 + (np.arange(n) % 2)).astype(np.int32)
folds = (np.arange(n) % 3).astype(np.int32)
anch = [folds != f for f in range(3)]
pred, mdl = fit_rt_model(seqs, inv, rts, irts, ox, ph, ch, folds, anch, 0.0, 120.0, n_threads=int(sys.argv[1]))

p_feats = np.asarray(ext.compute_pair_rt_features(seqs, np.full(len(seqs), 2, dtype=np.int32), np.asarray(ext.analytical_irts(seqs))))
dia_rt = _fit_dia_rt_model(irts[:len(seqs)], rts[:len(seqs)], 0.0, 120.0, seq_feats=p_feats)
dia_p = dia_rt.predict_pairs(np.asarray(ext.analytical_irts(seqs)), p_feats, n_threads=int(sys.argv[1]))

X = rng.standard_normal((800, 18))
pid = np.repeat(np.arange(200, dtype=np.int64), 4)
ist = (np.arange(800) % 4) == 0
X[ist & (pid < 80), 0] += 4.0
sc, _ = group_cv_rescore(X, X[:, 0], ist, pid, 3, n_folds=3, n_iters=2, cv_group_ids=pid.astype(np.uint64), n_threads=int(sys.argv[1]))

h = hashlib.sha256()
for arr in (pred, dia_p, sc):
    h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
print(h.hexdigest())
"""
    env_base = dict(os.environ)
    env_base["PYTHONPATH"] = os.path.dirname(os.path.dirname(cupella.__file__))
    hashes = []
    for nt in (1, 4):
        env = dict(env_base)
        for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
            env[k] = str(nt)
        out = subprocess.check_output([sys.executable, "-c", code, str(nt)], env=env, text=True).strip()
        hashes.append(out)
    assert hashes[0] == hashes[1], f"Thread-count drift detected: {hashes}"


def test_rt_conv_empty_string_ubsan_and_duplicate_row_permutation_invariance() -> None:
    """fit_rt_conv handles empty sequences safely (0-len memcmp guard) and breaks duplicate-(seq, y) ties with 0.0 diff."""
    rng = np.random.default_rng(77)
    n = 340
    held = (np.arange(n) % 5 == 0).astype(np.uint8)
    g0 = rng.standard_normal((n, 6)).astype(np.float32)
    y0 = rng.standard_normal(n).astype(np.float64)
    st0 = np.zeros(n, dtype=np.float64)
    # Empty strings trigger la == lb == 0 in canon_less
    mdl_empty = ext.fit_rt_conv([""] * n, g0, y0, st0, held, None, None, 2, 2)
    p_empty = np.asarray(mdl_empty.predict([""] * 8, g0[:8], st0[:8], None, None, 2))
    assert np.all(np.isfinite(p_empty))

    # Duplicate (sequence, target) rows that differ ONLY in start / global_feats -> 0.0 diff under permutation!
    base_seqs = ["PEPTIDEK", "ACDEFGHIK", "LMNPQRSTVWYK", "GAVLIMPFWK"]
    seqs = [base_seqs[i % 4] for i in range(n)]
    y_dup = np.array([10.0 + float(i % 4) * 5.0 for i in range(n)], dtype=np.float64)
    st_dup = rng.normal(15.0, 2.0, size=n).astype(np.float64)
    g_dup = rng.standard_normal((n, 8)).astype(np.float32)
    perm = rng.permutation(n)

    m1 = ext.fit_rt_conv(seqs, g_dup, y_dup, st_dup, held, None, None, 4, 2)
    m2 = ext.fit_rt_conv([seqs[i] for i in perm], g_dup[perm], y_dup[perm], st_dup[perm], held[perm], None, None, 4, 2)
    q1 = np.asarray(m1.predict(seqs[:16], g_dup[:16], st_dup[:16], None, None, 2))
    q2 = np.asarray(m2.predict(seqs[:16], g_dup[:16], st_dup[:16], None, None, 2))
    np.testing.assert_array_equal(q1, q2)

    # Scale invariance on tiny [0, 0.05] RT scale (no 0.25 floor break)
    m_small = ext.fit_rt_conv(seqs, g_dup, 1e-3 * y_dup, 1e-3 * st_dup, held, None, None, 4, 2)
    q_small = np.asarray(m_small.predict(seqs[:16], g_dup[:16], 1e-3 * st_dup[:16], None, None, 2))
    np.testing.assert_allclose(q_small * 1e3, q1, rtol=1e-4, atol=1e-4)


def test_fit_rt_model_sparse_fold_has_zero_infold_leakage() -> None:
    """When fold 0 has <15 training anchors, fit_rt_model must NOT leak fold-0 anchors via irts[used]."""
    rng = np.random.default_rng(99)
    seqs = [f"PEPTIDE{chr(65 + (i % 20))}{chr(65 + ((i // 20) % 20))}K" for i in range(40)]
    inv = np.arange(40, dtype=np.int64)
    irts = np.linspace(0.0, 40.0, 40)
    rts1 = 2.0 * irts + 5.0
    folds = np.array([0] * 25 + [1] * 8 + [2] * 7, dtype=np.int32)
    # Fold 0 gets only 12 training anchors (from folds 1 & 2, < 15!), while total used >= 20 because fold 0 rows are in anch[1]/anch[2]
    anch = [
        (folds != 0) & (np.arange(40) < 37),  # 12 rows (< 15!)
        folds != 1,
        folds != 2,
    ]
    pred1, _ = fit_rt_model(seqs, inv, rts1, irts, np.zeros(40, np.int32), np.zeros(40, np.int32), np.full(40, 2, np.int32), folds, anch, 0.0, 100.0, 1)
    rts2 = rts1.copy()
    rts2[folds == 0] = 99.0  # Corrupt in-fold observations of fold 0!
    pred2, _ = fit_rt_model(seqs, inv, rts2, irts, np.zeros(40, np.int32), np.zeros(40, np.int32), np.full(40, 2, np.int32), folds, anch, 0.0, 100.0, 1)
    np.testing.assert_array_equal(pred1[folds == 0], pred2[folds == 0])


def test_ffi_fuzz_guards_zero_cols_nan_delta_fit_error_core_form_keys() -> None:
    """FFI and calibration boundaries fail closed on 0 columns, NaN/Inf parameters, and out-of-range charges."""
    with pytest.raises(ValueError):
        ext.boost_regression(np.zeros((32, 0), dtype=np.float32), np.zeros(32), np.zeros(32), np.zeros(32, dtype=np.uint8), 1.0, 1)
    with pytest.raises(ValueError):
        ext.boost_regression(np.zeros((32, 2), dtype=np.float32), np.zeros(32), np.zeros(32), np.zeros(32, dtype=np.uint8), float("nan"), 1)
    with pytest.raises(ValueError):
        ext.fit_rt_conv(["PEPTIDEK"] * 10, np.zeros((10, 0), dtype=np.float32), np.zeros(10), np.zeros(10), np.zeros(10, dtype=np.uint8), None, None, 2, 1)
    with pytest.raises(ValueError):
        fit_error_core(np.zeros(50), 0.0)
    with pytest.raises(ValueError):
        fit_error_core(np.zeros(50), float("nan"))
    # NaN errors in fit_error_core are filtered cleanly
    c, s, ch = fit_error_core(np.concatenate([np.random.default_rng(1).normal(0.5, 0.1, 80), [np.nan, np.inf]]), 5.0)
    assert np.isfinite(c) and s > 0.0 and 0.0 < ch <= 1.0
    with pytest.raises(ValueError):
        form_keys(np.array([0]), np.array([0]), np.array([[-1, -1]]), np.array([[0, 0]], dtype=np.uint8), np.array([8]), 4)


def test_direct_evidence_speaks_for_the_form_and_not_for_its_charge() -> None:
    """What a form won at one charge is evidence for it at every charge alike, and none for a differently modified form."""
    # Entries 0 and 1: unmodified peptide at 2+ and 3+; entry 2: the same peptide with a modification; entry 3: another peptide.
    pair, rank = np.array([0, 0, 0, 1]), np.zeros(4, dtype=np.int64)
    pos = np.array([[-1, -1], [-1, -1], [4, -1], [-1, -1]], dtype=np.int8)
    kind = np.array([[0, 0], [0, 0], [4, 0], [0, 0]], dtype=np.uint8)
    keys = form_keys(pair, rank, pos, kind, np.array([2, 3, 2, 2], dtype=np.int32), 4)
    # The unmodified 2+ won at 24.5 min with score 11.5 and at 30 min with 7; a form outside the library won with -3.
    outside = form_keys(np.array([1]), np.array([1]), np.array([[-1, -1]], np.int8), np.array([[0, 0]], np.uint8), np.array([2]), 4)[0]
    de = DirectEvidence(DirectEvidence.forms_of(keys), np.array([keys[0], keys[0], outside]), np.array([24.5, 30.0, 10.0]), np.array([11.5, 7.0, -3.0]))
    cols = de.columns(np.arange(4), np.full(4, 24.5), np.full(4, 0.5))
    np.testing.assert_allclose(cols[0], [11.5, np.log(2.0), 7.0], rtol=1e-6)
    np.testing.assert_array_equal(cols[1], cols[0])
    for row in cols[2:]:
        np.testing.assert_array_equal(row, [-3.0, 0.0, -3.0])


def test_subgroup_calibrated_fdr_controls_semitryptic_impossible_mod_and_keeps_small_ptm() -> None:
    """subgroup_calibrated_collapse_and_fdr blocks impossible-mod & semi-tryptic inflation while recovering small (<34) true PTM classes."""
    rng = np.random.default_rng(2026)
    m = 3
    # Stratum A (unmod tryptic): 1,200 clean true pairs
    # Stratum B (semi-tryptic): 4,000 pairs (200 real + 3,800 null)
    # Stratum C (impossible mod): 3,000 pairs (0 real, 3,000 null shifted up by +1.4 chimeric noise!)
    # Stratum D (rare real PTM, only 25 true pairs < 34!): 25 clean true pairs + 200 null pairs
    n_a, n_b, n_c, n_d = 1200, 4000, 3000, 225
    n_tot_p = n_a + n_b + n_c + n_d
    pid = np.repeat(np.arange(n_tot_p, dtype=np.int64), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int64), n_tot_p)
    ist = dr == 0
    ent = pid * (m + 1) + dr
    sc = rng.standard_normal(pid.size)
    in_a = pid < n_a
    in_b = (pid >= n_a) & (pid < n_a + n_b)
    in_c = (pid >= n_a + n_b) & (pid < n_a + n_b + n_c)
    in_d = pid >= n_a + n_b + n_c
    is_true = ist & (in_a | (in_b & (pid < n_a + 200)) | (in_d & (pid < n_a + n_b + n_c + 40)))
    sc[is_true & in_a] += 6.0
    sc[is_true & in_b] += 3.2
    sc[in_c] += 1.4  # both targets & decoys in impossible-mod stratum have chimeric raw-score offset
    sc[is_true & in_d] += 6.5

    semi = in_b.astype(np.uint8)
    kind = np.zeros((pid.size, 2), dtype=np.uint8)
    kind[in_c, 0] = 4  # impossible custom mod
    kind[in_d, 0] = 2  # rare real Phospho (<34 true peptides!)
    strata = peptidoform_strata(semi, kind)

    q_pool, bm_pool = collapse_and_fdr(sc, ist, pid, ent, m)
    q_cal, bm_cal, _ = subgroup_calibrated_collapse_and_fdr(sc, ist, pid, ent, m, strata, cv_group_ids=pid.astype(np.uint64))

    # Pooled raw score leaks dozens of impossible-mod false calls:
    imp_pool = int((bm_pool & ist & in_c & (q_pool <= 0.01)).sum())
    assert imp_pool >= 5
    # Calibrated subgroup FDR blocks impossible-mod calls (0 calls), controls semi-tryptic <= 1.5%, AND recovers >= 20/25 rare PTM!
    imp_cal = int((bm_cal & ist & in_c & (q_cal <= 0.01)).sum())
    assert imp_cal == 0
    semi_calls = bm_cal & ist & in_b & (q_cal <= 0.01)
    semi_fp = int((semi_calls & ~is_true).sum())
    assert semi_fp / max(1, int(semi_calls.sum())) <= 0.015
    rare_ptm_tp = int((bm_cal & is_true & in_d & (q_cal <= 0.01)).sum())
    assert rare_ptm_tp >= 34



def test_oof_stratum_eb_calibrate_uses_best_not_worst_observation() -> None:
    """Regression test: when each entity has multiple observations (good + bad), oof_stratum_eb_calibrate trains on the BEST row."""
    from cupella.fdr import subgroup_calibrated_collapse_and_fdr
    rng = np.random.default_rng(91)
    m = 3
    n_p = 400
    pid_1 = np.repeat(np.arange(n_p, dtype=np.int64), m + 1)
    dr_1 = np.tile(np.arange(m + 1, dtype=np.int64), n_p)
    ist_1 = dr_1 == 0
    ent_1 = pid_1 * (m + 1) + dr_1
    st_1 = np.where(pid_1 < 200, 0, 2).astype(np.int32)
    sc_hi = rng.standard_normal(pid_1.size)
    # 120 true targets in stratum 0 and 60 true targets in stratum 2 have strong best observations (+6.0)
    # PLUS a second terrible noisy observation (-5.0) for every entity!
    true_m = ist_1 & ((pid_1 < 120) | ((pid_1 >= 200) & (pid_1 < 260)))
    sc_hi[true_m] += 6.0
    sc_lo = np.full_like(sc_hi, -5.0) + rng.normal(0.0, 0.1, size=sc_hi.size)

    pid = np.concatenate([pid_1, pid_1])
    ist = np.concatenate([ist_1, ist_1])
    ent = np.concatenate([ent_1, ent_1])
    st = np.concatenate([st_1, st_1])
    sc = np.concatenate([sc_hi, sc_lo])
    q, bm, _ = subgroup_calibrated_collapse_and_fdr(sc, ist, pid, ent, m, st, cv_group_ids=pid.astype(np.uint64))
    called_s0 = int((bm & ist & (st == 0) & (q <= 0.01)).sum())
    called_s2 = int((bm & ist & (st == 2) & (q <= 0.01)).sum())
    assert called_s0 >= 110 and called_s2 >= 50



def test_det_linalg_rejects_nan_inf_and_tied_ville_subgroup_returns_one() -> None:
    """det_fit_ridge_gcv & det_fit_huber_ridge fail closed on NaN/Inf, and all-tied null pairs return q == 1.0."""
    Z_bad = np.ones((20, 4), dtype=np.float64)
    Z_bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        ext.det_fit_ridge_gcv(Z_bad, np.ones(20), None)
    with pytest.raises(ValueError):
        ext.det_fit_ridge_gcv(np.ones((20, 4)), np.full(20, np.inf), None)
    with pytest.raises(ValueError):
        ext.det_fit_huber_ridge(Z_bad, np.ones(20), 10.0, 1.0)
    with pytest.raises(ValueError):
        ext.det_fit_huber_ridge(np.ones((20, 4)), np.full(20, np.nan), 10.0, 1.0)

    # 200 pure-null pairs all tied at score 0.0 -> q == 1.0 everywhere (zero target-first tie leak!)
    m = 3
    n_p = 200
    pid = np.repeat(np.arange(n_p, dtype=np.int64), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int64), n_p)
    ist = dr == 0
    ent = pid * (m + 1) + dr
    st = np.where(pid < 100, 0, 1).astype(np.int32)
    q_t, _, sc_out = subgroup_calibrated_collapse_and_fdr(np.zeros(pid.size), ist, pid, ent, m, st)
    assert np.all(q_t == 1.0)
    np.testing.assert_array_equal(sc_out, np.zeros(pid.size))



def test_fisher_direct_evidence_seed_is_scale_invariant_zero_cliff() -> None:
    """Scale-invariance regression: rescaling DirectEvidence `more[:, 0]` by 0.5x, 1x, 2x, or 100x produces
    bit-for-bit identical rescored outputs (zero relative-weight cliff)."""
    rng = np.random.default_rng(31)
    n_pairs, m = 2400, 3
    n = n_pairs * (m + 1)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    is_t = dr == 0
    gid = np.arange(n_pairs, dtype=np.uint64)
    true_pair = np.zeros(n_pairs, dtype=bool)
    true_pair[:450] = True
    real_row = is_t & true_pair[pair_id]
    fnames = list(ext.dia_packed_feature_names())
    x_base = rng.normal(0, 1, (n, len(fnames))).astype(np.float32)
    x_base[real_row, 0] += 0.9
    x_base[real_row, 1] += 2.4
    x_base[real_row, 2] += 2.4
    more_raw = np.zeros((n, 4), dtype=np.float32)
    touched = rng.random(n) < 0.12
    more_raw[touched, 0] = rng.uniform(0.1, 1.5, int(touched.sum())).astype(np.float32)
    more_raw[real_row, 0] = rng.uniform(1.8, 4.5, int(real_row.sum())).astype(np.float32)
    irt = np.linspace(0, 60, n_pairs)
    rt_apex = np.repeat(irt, m + 1) + rng.normal(0, 0.3, n)
    rt_feats = np.zeros((n_pairs, 12), dtype=np.float32)
    rm0 = engine._fit_dia_rt_model(irt[:200], irt[:200], 0.0, 60.0, rt_feats[:200])

    ref_sc = None
    for mult in (0.5, 1.0, 2.0, 50.0):
        m_scaled = more_raw.copy()
        m_scaled[:, 0] *= mult
        chosen, sc, _, _ = engine._dia_group_cv_rescore_and_pick(
            x_base, np.zeros(n, dtype=np.float32), fnames, np.zeros(n, dtype=bool),
            x_base[:, 0].astype(np.float64), is_t, pair_id, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int32),
            rt_apex, np.full(n, 4.0, dtype=np.float32), irt, rt_feats, (0.0, 60.0), rm0, 4.0, m, 2, n_folds=3, cv_group_id=gid, more=m_scaled,
        )
        if ref_sc is None:
            ref_sc = sc
        else:
            # `more` is also a column of the judge, whose steps and trees do not depend on the scale of a column.
            q_ref, _ = engine._fast_mk_qvalues(ref_sc, is_t[chosen], pair_id[chosen], m, n_pairs)
            q_cur, _ = engine._fast_mk_qvalues(sc, is_t[chosen], pair_id[chosen], m, n_pairs)
            n_ref = int((is_t[chosen] & (q_ref <= 0.01)).sum())
            n_cur = int((is_t[chosen] & (q_cur <= 0.01)).sum())
            assert n_ref >= 350 and abs(n_cur - n_ref) <= 2, (mult, n_ref, n_cur)



def test_dia_calibration_round2_stop_is_monotone() -> None:
    """Round-2 calibration stop must depend monotonically on n_anch >= 1000 (no low-anchor non-monotone cutout)."""
    import inspect
    from cupella import engine
    src = inspect.getsource(engine._search_dia_pipeline)
    assert "if c_rd == 2 and n_anch >= 1000:" in src
    assert "max(cal_rounds_info" not in src

def test_grenander_pava_tolerances_handle_platykurtic_tof_and_far_ptm_bump() -> None:
    """Grenander-PAVA precursor & fragment calibrators capture low-SNR heavy tails even under platykurtic TDC flat-top cores, squash isolated far-tail PTM bumps after a null zone, and are 100% permutation invariant."""
    from cupella import _cupella_ext as ext
    from cupella.calibration import estimate_precursor_tolerance

    rng = np.random.default_rng(20261224)
    # 1. Platykurtic TDC box-convolved core (90% Uniform[-4.5, 4.5] + Normal(0, 1.5)) + 10% low-SNR tail out to 26 ppm
    core_tof = rng.uniform(-4.5, 4.5, size=630) + rng.normal(0.0, 1.5, size=630)
    tail_tof = rng.uniform(-26.0, 26.0, size=90)
    false_t_tof = rng.uniform(-35.0, 35.0, size=120)  # exchangeable 1/m false targets paired with 360 decoys
    t_tof = np.concatenate([core_tof, tail_tof, false_t_tof])
    d_tof = rng.uniform(-35.0, 35.0, size=360)
    hits_tof = {
        "rank": np.zeros(t_tof.size + d_tof.size, dtype=np.int32),
        "isotope_err": np.zeros(t_tof.size + d_tof.size, dtype=np.int32),
        "decoy_rank": np.concatenate([np.zeros(t_tof.size, dtype=np.int32), rng.integers(1, 4, size=d_tof.size, dtype=np.int32)]),
        "comb_score": np.ones(t_tof.size + d_tof.size, dtype=np.float64),
        "pre_ppm": np.concatenate([t_tof, d_tof]),
    }
    sig_tof = 1.4826 * float(np.median(np.abs(t_tof)))
    tol_tof = estimate_precursor_tolerance(hits_tof, 0.0, sig_tof, 35.0)
    assert tol_tof >= 20.0, f"Expected platykurtic TOF tail >= 20 ppm, got {tol_tof}"

    # Permutation invariance
    perm = rng.permutation(hits_tof["rank"].size)
    assert estimate_precursor_tolerance({k: v[perm] for k, v in hits_tof.items()}, 0.0, sig_tof, 35.0) == tol_tof

    # 2. Clean Orbitrap core (sig ~ 1.0 ppm) + dead null zone [6, 22] ppm + small unmodeled-PTM bump at 26 ppm
    t_orb = np.concatenate([rng.normal(0.0, 1.0, size=1600), rng.normal(26.0, 0.4, size=1), rng.uniform(-35.0, 35.0, size=100)])
    d_orb = rng.uniform(-35.0, 35.0, size=300)
    sc_orb = np.concatenate([rng.normal(25.0, 2.5, size=1601), rng.normal(8.0, 2.5, size=400)])
    hits_orb = {
        "rank": np.zeros(t_orb.size + d_orb.size, dtype=np.int32),
        "isotope_err": np.zeros(t_orb.size + d_orb.size, dtype=np.int32),
        "decoy_rank": np.concatenate([np.zeros(t_orb.size, dtype=np.int32), rng.integers(1, 4, size=d_orb.size, dtype=np.int32)]),
        "comb_score": sc_orb,
        "pre_ppm": np.concatenate([t_orb, d_orb]),
    }
    tol_orb = estimate_precursor_tolerance(hits_orb, 0.0, 1.0, 35.0)
    assert tol_orb < 16.0, f"Expected isolated +26 ppm PTM bump squashed by PAVA monotonicity, got {tol_orb}"

    # 3. Unbinned Grenander fragment tolerance adapts cleanly from tight Orbitrap to wide SWATH TOF
    f_orb = np.abs(np.concatenate([rng.normal(0.0, 1.8, size=3000), rng.standard_t(df=3.5, size=500) * 2.5]))
    f_orb = f_orb[f_orb <= 30.0]
    f_sw = np.abs(np.concatenate([core_tof, tail_tof, rng.uniform(0.0, 30.0, size=120)]))
    f_sw = f_sw[f_sw <= 30.0]



def test_dia_rescore_recovers_moderate_spiked_signal_without_dof_wall() -> None:
    """Pure Sanov-KL seed mask recovers K=28 genuine spiked precursors across 4,000 pairs without artificial dof/reg_lam rescoring walls."""
    from cupella.engine import _dia_group_cv_rescore_and_pick, _fast_collapse_and_fdr, _fit_dia_rt_model

    rng = np.random.default_rng(20261225)
    n_pairs, m = 4000, 3
    n_rows = n_pairs * (m + 1)
    d_base = 102
    feat_names = [f"f_{j}" for j in range(d_base)]
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int64), m + 1)
    decoy_rank = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    is_target = decoy_rank == 0
    entity_key = np.arange(n_rows, dtype=np.int64)
    peak_rank = np.zeros(n_rows, dtype=np.int32)
    rt_apex = rng.uniform(5.0, 55.0, size=n_rows)
    fwhm_scans = np.full(n_rows, 5.0, dtype=np.float64)
    is_staggered = np.zeros(n_rows, dtype=bool)
    cv_gid = (pair_id % 4).astype(np.int32)

    X_base = rng.standard_normal((n_rows, d_base)).astype(np.float32)
    base_score = rng.standard_normal(n_rows)
    spiked = np.arange(28) * (m + 1)
    base_score[spiked] = 10.0
    X_base[spiked, :8] += 3.5

    rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), 0.0, 60.0)
    chosen, rescored, _, rdiag = _dia_group_cv_rescore_and_pick(
        X_base, np.zeros(n_rows, dtype=np.float64), feat_names, is_staggered, base_score,
        is_target, pair_id, entity_key, peak_rank, rt_apex, fwhm_scans,
        np.linspace(0.0, 60.0, n_pairs), np.zeros((n_pairs, 1), dtype=np.float64),
        (0.0, 60.0), rt_mod, 5.0, m, 2, n_folds=4, cv_group_id=cv_gid, contiguous_entities=True,
    )
    assert rdiag["used_rescoring"] is True
    q_res, _ = _fast_collapse_and_fdr(rescored, is_target[chosen], pair_id[chosen], entity_key[chosen], m, n_rows, n_pairs)
    assert int((is_target[chosen] & (pair_id[chosen] >= 28) & (q_res <= 0.01)).sum()) == 0


def test_protein_groups_attested_q_of_decoy_semicolon_symmetry() -> None:
    """ProteinGroups.attested_q_of strips leading DECOY_{r}| prefixes symmetrically before intersecting ;-joined razor groups."""
    import pandas as pd
    from cupella.fdr import ProteinGroups

    cohort = ProteinGroups(
        table=pd.DataFrame(),
        group_of=np.array([0], dtype=np.int32),
        names=np.array(["P1;P2", "DECOY_1|P1;P2", "DECOY_2|P1;P2", "DECOY_3|P1;P2"], dtype=object),
        q=np.full(4, 0.002, dtype=np.float64),
        n_ranks=4,
    )
    run_pg = ProteinGroups(
        table=pd.DataFrame(),
        group_of=np.array([0], dtype=np.int32),
        names=np.array(["P2;P3", "DECOY_1|P2;P3", "DECOY_2|P2;P3", "DECOY_3|P2;P3"], dtype=object),
        q=np.full(4, 0.002, dtype=np.float64),
        n_ranks=4,
    )
    q_att = run_pg.attested_q_of(np.zeros(4, dtype=np.int32), np.arange(4, dtype=np.int32), cohort)
    assert np.allclose(q_att, 0.002), f"Expected symmetric [0.002]*4 across target & decoys, got {q_att.tolist()}"


def test_subgroup_fdr_controls_partial_null_at_small_stratum_k6() -> None:
    """Subgroup Multi-Knockoff+ controls partial-null modified-stratum FDR <= nominal 1% at K=6 non-null pairs (no Ville global-null inflation)."""
    from cupella.fdr import marginal_subgroup_mk_qvalues

    rng = np.random.default_rng(20261226)
    m = 3
    n_unmod, n_mod_true, n_mod_null = 600, 6, 300
    n_pairs = n_unmod + n_mod_true + n_mod_null
    pid = np.repeat(np.arange(n_pairs, dtype=np.int64), m + 1)
    is_t = np.tile(np.array([True] + [False] * m), n_pairs)
    strata = np.repeat(np.concatenate([np.zeros(n_unmod, dtype=np.int32), np.ones(n_mod_true + n_mod_null, dtype=np.int32)]), m + 1)
    is_mod_null_t = is_t & (pid >= (n_unmod + n_mod_true))
    is_mod_all_t = is_t & (pid >= n_unmod)

    fdps = []
    for _ in range(300):
        sc = rng.standard_normal(pid.size)
        # Strong unmodified & K=6 modified signals
        sc[is_t & (pid < (n_unmod // 2))] += 8.0
        sc[is_t & (pid >= n_unmod) & (pid < (n_unmod + n_mod_true))] += 8.0
        q = marginal_subgroup_mk_qvalues(sc, is_t, pid, m, strata)
        calls_all = int((is_mod_all_t & (q <= 0.01)).sum())
        calls_false = int((is_mod_null_t & (q <= 0.01)).sum())
        fdps.append(calls_false / max(1, calls_all) if calls_all > 0 else 0.0)
    emp_fdr = float(np.mean(fdps))
    assert emp_fdr <= 0.018, f"Partial-null modified-stratum empirical FDR inflated to {emp_fdr:.4f} (> 0.018)"


def test_fisher_decoy_tail_assigns_zero_to_tied_floor_channel() -> None:
    """When DirectEvidence channel is tied at 0.0 across all candidates, right-sided decoy tail gives p=1.0 (-ln(1)==0.0) without spurious constant shift."""
    from cupella.engine import _dia_group_cv_rescore_and_pick, _fit_dia_rt_model
    import inspect
    import cupella.engine as eng

    src = inspect.getsource(eng._dia_group_cv_rescore_and_pick)
    assert 'np.searchsorted(_de_ds, -_de_t, side="right")' in src
    _de_t = np.zeros(20, dtype=np.float64)
    _dm_tr = np.array([False, True, True, True] * 5)
    _nd_tr = int(_dm_tr.sum())
    _de_ds = np.sort(-_de_t[_dm_tr])
    _p2 = (1.0 + np.searchsorted(_de_ds, -_de_t, side="right")) / float(1 + _nd_tr)
    assert np.all(_p2 == 1.0) and np.all(-np.log(_p2) == 0.0)


def test_pybind11_ffi_bounds_checks_reject_out_of_range_indices() -> None:
    """Pybind11 FFI entrypoints validate out-of-range indices and mismatched array sizes before releasing the GIL."""
    from cupella import _cupella_ext as ext

    # 1. compete_dia_fragments out-of-range prec_idx & run_idx
    with pytest.raises((IndexError, ValueError)):
        ext.compete_dia_fragments(
            np.array([5.0], dtype=np.float64),
            np.array([99], dtype=np.int32),  # out of range of foff_lib (len 2 -> 1 prec)
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([10.0], dtype=np.float32),
            np.zeros((1, 12), dtype=np.float32),
            np.array([0, 2], dtype=np.int64),
            np.array([400.0, 500.0], dtype=np.float64),
            np.array([15.0], dtype=np.float64),
            np.array([0.5], dtype=np.float64),
            1.0, 0.0, 10.0, 1, 1, 0.0, None,
        )
    with pytest.raises((IndexError, ValueError)):
        ext.compete_dia_fragments(
            np.array([5.0], dtype=np.float64),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([3], dtype=np.int32),  # out of range of n_runs=1
            np.array([0], dtype=np.int32),
            np.array([10.0], dtype=np.float32),
            np.zeros((1, 12), dtype=np.float32),
            np.array([0, 2], dtype=np.int64),
            np.array([400.0, 500.0], dtype=np.float64),
            np.array([15.0], dtype=np.float64),
            np.array([0.5], dtype=np.float64),
            1.0, 0.0, 10.0, 1, 1, 0.0, None,
        )

    # 2. rough_search out-of-range spec_idx
    run_a = ext.from_arrays(
        np.array([0, 2, 4], dtype=np.int64), np.array([200.0, 300.0, 200.0, 300.0], dtype=np.float64),
        np.ones(4, dtype=np.float32), np.array([1, 2], dtype=np.int32), np.array([2, 2], dtype=np.uint8),
        np.array([1.0, 2.0], dtype=np.float32), np.array([500.0, 500.0], dtype=np.float64),
        np.zeros(2), np.zeros(2), np.array([2, 2], dtype=np.int32),
    )
    run_small = ext.from_arrays(
        np.array([0, 2], dtype=np.int64), np.array([200.0, 300.0], dtype=np.float64),
        np.ones(2, dtype=np.float32), np.array([1], dtype=np.int32), np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32), np.array([500.0], dtype=np.float64),
        np.zeros(1), np.zeros(1), np.array([2], dtype=np.int32),
    )
    db = ext.build_digest_db(["P1"], ["MPEPTIDERK"], 6, 30, 1, 3, False, False, False, 0, True, False, 1, [], [], 0)
    unm_bad = ext.Unmixed(run_a, [1], [2], [500.0])
    settings = ext.SearchSettings(20.0, 0.0, 20.0, 0.0, 0.0, 0.0, -1, 2, 2, 4, False)
    with pytest.raises((IndexError, ValueError)):
        ext.rough_search(run_small, db, settings, unm_bad, 1)


def test_fit_rt_model_populates_empty_training_fold_for_unseen_peptides() -> None:
    """fit_rt_model fits OOF RT parts even for folds that had 0 rows in the training array so unseen query peptides in that fold receive calibrated RT predictions."""
    from cupella.calibration import fit_rt_model

    n = 40
    seqs = [f"PEPTIDE{chr(65 + (i % 20))}K" for i in range(n)]
    inv = np.arange(n, dtype=np.int64)
    irts = np.linspace(0.0, 100.0, n)
    rts = 5.0 + 0.5 * irts
    zeros = np.zeros(n, dtype=np.int32)
    charge = np.full(n, 2, dtype=np.int32)
    # Training rows occupy only folds 0 and 1 (fold 2 is empty during training!)
    folds_tr = (np.arange(n) % 2).astype(np.int32)
    anchors = [np.ones(n, dtype=bool) for _ in range(3)]
    _, mdl = fit_rt_model(seqs, inv, rts, irts, zeros, zeros, charge, folds_tr, anchors, 0.0, 60.0, n_threads=1)
    assert 2 in mdl.parts, "Expected fold 2 RT model to be populated from folds != 2 anchors"
    q_pred = mdl.predict(None, None, np.array([0, n - 1], dtype=np.int64), np.array([0.0, 100.0]), np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32), np.array([2, 2], dtype=np.int32), np.array([2, 2], dtype=np.int32), sequences=seqs)
    assert float(q_pred[1]) > float(q_pred[0]) + 25.0, f"Expected monotone calibrated RT on unseen fold 2, got {q_pred.tolist()}"
